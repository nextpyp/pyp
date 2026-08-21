"""Launching MPI programs from inside the pyp container, on one node or many.

A multi-node job reserves one SLURM task per node, holding that node's whole
core count. The MPI ranks are then created as a job step inside that
reservation, which may hold more tasks than the job itself as long as it fits
in the allocated cores.

Only the host's srun can reach the other nodes, so it is bound into the
container for jobs that ask for more than one node, and every rank it starts
re-enters the container.
"""

import functools
import os
import shlex
import shutil
import subprocess
import logging

logger = logging.getLogger(__name__)


_SRUN_CANDIDATES = (
    "/opt/nextpyp-host/bin/srun",
    "srun",
    "/opt/slurm/bin/srun",
    "/usr/bin/srun",
)


def slurm_node_allocation(parameters, prefix="slurm_"):
    """Split Threads over Nodes, reserving one whole node per SLURM task.

    Threads is the total core count across every node, so each node holds
    ``Threads / Nodes`` cores.

    ``prefix`` selects which Resources section owns the job, e.g. ``slurm_relion_``
    for the Relion section.
    """
    nodes = int(parameters.get(f"{prefix}nodes") or 1)
    if nodes < 1:
        nodes = 1
    total_cpus = int(parameters.get(f"{prefix}tasks") or 1)
    if total_cpus < 1:
        total_cpus = 1
    mem_per_cpu = int(parameters.get(f"{prefix}memory_per_task") or 4)
    if mem_per_cpu < 0:
        mem_per_cpu = 0

    if total_cpus % nodes != 0:
        logger.warning(
            "Threads (%s) is not divisible by Nodes (%s); using %s cores per node",
            total_cpus,
            nodes,
            max(1, total_cpus // nodes),
        )
    cores_per_node = max(1, total_cpus // nodes)

    return {
        "nodes": nodes,
        "ntasks": nodes,
        "ntasks_per_node": 1,
        "cpus_per_task": cores_per_node,
        "mem_gb": cores_per_node * mem_per_cpu,
        "cores_per_node": cores_per_node,
        "total_cpus": cores_per_node * nodes,
    }


def srun_executable():
    for path in _SRUN_CANDIDATES:
        if os.path.sep in path:
            if os.path.isfile(path) and os.access(path, os.X_OK):
                return path
        else:
            which = shutil.which(path)
            if which:
                return which
    return None


def expand_slurm_hostlist(hostlist):
    """Expand a SLURM compact hostlist (``node[1-2,5]``) into hostnames."""
    if not hostlist:
        return []
    parts = []
    buf = []
    depth = 0
    for ch in hostlist:
        if ch == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        buf.append(ch)
    if buf:
        parts.append("".join(buf))

    hosts = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if "[" not in part:
            hosts.append(part)
            continue
        prefix, rest = part.split("[", 1)
        inner, suffix = rest.split("]", 1)
        for item in inner.split(","):
            item = item.strip()
            if "-" in item:
                start, end = item.split("-", 1)
                width = len(start)
                for i in range(int(start), int(end) + 1):
                    hosts.append(f"{prefix}{i:0{width}d}{suffix}")
            else:
                hosts.append(f"{prefix}{item}{suffix}")
    return hosts


def slurm_allocated_hosts():
    raw = os.environ.get("SLURM_JOB_NODELIST") or os.environ.get("SLURM_NODELIST") or ""
    scontrol = shutil.which("scontrol") or "/usr/bin/scontrol"
    if raw and os.path.isfile(scontrol) and os.access(scontrol, os.X_OK):
        try:
            out = subprocess.check_output(
                [scontrol, "show", "hostnames", raw],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            names = [line.strip() for line in out.splitlines() if line.strip()]
            if names:
                return names
        except (OSError, subprocess.CalledProcessError):
            pass
    return expand_slurm_hostlist(raw)


def is_multi_node():
    """True when SLURM gave this job more than one node."""
    if not os.environ.get("SLURM_JOB_ID"):
        return False
    return len(slurm_allocated_hosts()) > 1


def mpi_list_has_pmi2(output):
    """Look for the pmi2 plugin in ``srun --mpi=list`` output.

    The listing is a heading followed by one plugin per line, but the framing
    varies by SLURM version: older releases prefix every line with ``srun: ``,
    newer ones indent instead. Read the plugin name off each line rather than
    matching the line as a whole, or a version difference reads as "this
    cluster cannot do MPI".
    """
    for line in output.splitlines():
        line = line.strip()
        if line.startswith("srun:"):
            line = line[len("srun:"):].strip()
        if line.split(" ")[0:1] == ["pmi2"]:
            return True
    return False


@functools.lru_cache(maxsize=None)
def srun_supports_pmi2(srun):
    try:
        out = subprocess.check_output(
            [srun, "--mpi=list"], text=True, stderr=subprocess.STDOUT
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    return mpi_list_has_pmi2(out)


def srun_mpi_launcher(parameters, mpi_n, binary, gpu=False, prefix="slurm_"):
    """Start ``mpi_n`` ranks as a SLURM job step spanning the allocated nodes.

    Each rank is a task launched by srun, so SLURM places and pins them and the
    MPI library wires them together through PMI2. Arguments for ``binary`` can
    be appended to the returned string.
    """
    srun = srun_executable()
    containerize = os.environ.get("NEXTPYP_CONTAINERIZE")
    if not srun or not containerize:
        raise RuntimeError(
            "This job was given more than one node, but the container has no host "
            "srun to start ranks on the other nodes. Set Nodes to 1, or ask an "
            "administrator to check the SLURM installation nextPYP binds in."
        )
    if not srun_supports_pmi2(srun):
        raise RuntimeError(
            "This job was given more than one node, but this cluster's SLURM has no "
            "pmi2 MPI plugin, so it cannot start MPI ranks. Set Nodes to 1."
        )

    allocation = slurm_node_allocation(parameters, prefix=prefix)
    # a step may not ask for more cpus per task than the job reserved per task
    cpus_per_rank = min(
        allocation["cores_per_node"], max(1, allocation["total_cpus"] // mpi_n)
    )
    nv = " --nv" if gpu else ""
    pwd = os.getcwd()
    logger.info(
        "Launching with srun --mpi=pmi2 (%s ranks of %s cores over %s nodes)",
        mpi_n,
        cpus_per_rank,
        allocation["nodes"],
    )
    # The job reserves one task per node, and srun reads that back out of
    # SLURM_NTASKS_PER_NODE as if it had been asked for on the step too. It then
    # warns that it cannot honour one task per node while placing many ranks, and
    # ignores it. Drop the variable so the step is described only by its own
    # arguments; srun spreads the ranks over the nodes either way.
    return (
        f"env -u SLURM_NTASKS_PER_NODE {shlex.quote(srun)} "
        f"--mpi=pmi2 --overlap --kill-on-bad-exit=1 "
        f"--ntasks={mpi_n} --cpus-per-task={cpus_per_rank} "
        f"{shlex.quote(containerize)} --id pyp --pwd {shlex.quote(pwd)}{nv} -- "
        f"{binary}"
    )
