"""Relion SLURM allocation and MPI launch helpers.

Relion jobs are sized by the Relion section of the Resources tab, i.e. the
``slurm_relion_*`` parameters. Threads is the total number of CPU cores, Nodes is
SLURM ``--nodes``, and MPI ranks are derived as
``floor((threads / nodes) / threads per rank)``, then forced odd and >= 3 for
gold-standard auto-refine.

The generic side of this -- how a node-shaped reservation is turned into MPI
ranks -- lives in :mod:`pyp.system.slurm_mpi`.
"""

import functools
import math
import os
import subprocess
import logging

from pyp.system.slurm_mpi import (
    is_multi_node,
    slurm_node_allocation,
    srun_mpi_launcher,
)
from pyp.system.utils import relion_wants_gpu

logger = logging.getLogger(__name__)

# Resources-tab section that owns every Relion job
RELION_SLURM_PREFIX = "slurm_relion_"


def relion_refine_uses_random_halves(parameters):
    """Gold-standard FSC (auto-refine or explicit split) needs odd MPI >= 3."""
    block = parameters.get("micromon_block") or ""
    if block in (
        "sp-relion-class3d",
        "spr_relion_class3d",
        "tomo-relion-class3d",
        "tomo_relion_class3d",
        "sp-relion-ctfrefine",
        "spr_relion_ctfrefine",
        "sp-relion-polish",
        "spr_relion_polish",
    ):
        return False
    if parameters.get("relion_refine_general_split_random_halves"):
        return True
    if parameters.get("relion_refine_orientations_auto_refine"):
        return True
    try:
        return int(parameters.get("relion_refine_general_k") or 1) <= 1
    except (TypeError, ValueError):
        return True


def relion_slurm_allocation(parameters):
    """Map the Relion Resources section onto sbatch knobs.

    Adds the MPI rank count to the generic node-shaped reservation.
    """
    allocation = slurm_node_allocation(parameters, prefix=RELION_SLURM_PREFIX)

    threads_per_rank = int(parameters.get("slurm_relion_j") or 1)
    if threads_per_rank <= 0:
        threads_per_rank = 1
    ranks_per_node = max(
        1, math.floor(allocation["cores_per_node"] / threads_per_rank)
    )
    mpi_ranks = int(ranks_per_node * allocation["nodes"])
    if relion_refine_uses_random_halves(parameters):
        mpi_ranks = max(3, mpi_ranks)
        if mpi_ranks % 2 == 0:
            mpi_ranks -= 1

    allocation["mpi_ranks"] = mpi_ranks
    return allocation


@functools.lru_cache(maxsize=None)
def _container_mpi_has_pmi2():
    """True when the container's Open MPI carries SLURM's PMI2 client.

    Debian's openmpi packages are configured --with-pmix only. Without the
    ``s2`` component, ranks started by ``srun --mpi=pmi2`` abort in MPI_Init.
    """
    try:
        out = subprocess.check_output(
            ["ompi_info"], text=True, stderr=subprocess.DEVNULL
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    return "MCA pmix: s2" in out


def relion_mpi_command(parameters, mpi_n, binary):
    """Prefix ``binary`` with an MPI launcher sized to ``mpi_n`` ranks.

    On one node Open MPI forks the ranks itself, which needs nothing from
    SLURM. Across nodes only SLURM can reach the other machines, so the ranks
    are launched as a job step with ``srun --mpi=pmi2``.
    """
    try:
        mpi_n = int(mpi_n)
    except (TypeError, ValueError):
        mpi_n = 1
    if mpi_n < 1:
        mpi_n = 1

    if is_multi_node():
        if not _container_mpi_has_pmi2():
            raise RuntimeError(
                "Relion was given more than one node, but the pyp container's Open "
                "MPI has no PMI2 client, so SLURM cannot start its ranks. Rebuild "
                "the container from a pyp.def that configures Open MPI --with-pmi, "
                "or set Nodes to 1."
            )
        gpu = relion_wants_gpu(parameters)
        return srun_mpi_launcher(
            parameters, mpi_n, binary, gpu=gpu, prefix=RELION_SLURM_PREFIX
        )

    if os.environ.get("SLURM_JOB_ID"):
        return (
            f"OMPI_MCA_plm=isolated PRTE_MCA_plm=isolated "
            f"mpirun --oversubscribe -n {mpi_n} {binary}"
        )
    return f"mpirun --oversubscribe -n {mpi_n} {binary}"
