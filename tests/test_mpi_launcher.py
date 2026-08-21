import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.system import slurm_mpi


def _parameters(**overrides):
    parameters = {
        "slurm_tasks": 200,
        "slurm_nodes": 2,
        "slurm_memory_per_task": 4,
    }
    parameters.update(overrides)
    return parameters


def _multi_node(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1-2]")
    monkeypatch.setenv("NEXTPYP_CONTAINERIZE", "/tmp/containerize.sh")
    monkeypatch.setattr(slurm_mpi, "srun_executable", lambda: "/usr/bin/srun")
    monkeypatch.setattr(slurm_mpi, "slurm_allocated_hosts", lambda: ["node1", "node2"])
    monkeypatch.setattr(slurm_mpi, "srun_supports_pmi2", lambda srun: True)


def test_allocation_reserves_whole_nodes():
    allocation = slurm_mpi.slurm_node_allocation(_parameters())
    assert allocation["nodes"] == 2
    assert allocation["cores_per_node"] == 100
    assert allocation["ntasks"] == 2
    assert allocation["ntasks_per_node"] == 1
    assert allocation["cpus_per_task"] == 100
    assert allocation["mem_gb"] == 400
    assert allocation["total_cpus"] == 200


def test_single_node_allocation_is_unchanged():
    allocation = slurm_mpi.slurm_node_allocation(
        _parameters(slurm_nodes=1, slurm_tasks=100)
    )
    assert allocation["nodes"] == 1
    assert allocation["ntasks"] == 1
    assert allocation["cpus_per_task"] == 100
    assert allocation["mem_gb"] == 400


def test_mpi_list_parsing_survives_slurm_version_differences():
    # 25.11 indents the plugin names under a heading
    assert slurm_mpi.mpi_list_has_pmi2(
        "MPI plugin types are...\n\tnone\n\tcray_shasta\n\tpmi2\n"
    )
    # older releases prefix every line with the program name instead
    assert slurm_mpi.mpi_list_has_pmi2(
        "srun: MPI types are...\nsrun: none\nsrun: pmi2\nsrun: pmix\n"
    )
    # a cluster offering only PMIx really has no pmi2
    assert not slurm_mpi.mpi_list_has_pmi2(
        "srun: MPI types are...\nsrun: none\nsrun: pmix\nsrun: pmix_v4\n"
    )
    # and pmix_v2 must not be mistaken for pmi2
    assert not slurm_mpi.mpi_list_has_pmi2("\tpmix_v2\n")


def test_is_multi_node_needs_a_slurm_job(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1-2]")
    assert not slurm_mpi.is_multi_node()


def test_srun_launcher_shape(monkeypatch):
    _multi_node(monkeypatch)
    cmd = slurm_mpi.srun_mpi_launcher(
        _parameters(), 200, "/opt/pyp/external/TOMO/MPI_Classification"
    )
    assert "/usr/bin/srun --mpi=pmi2" in cmd
    assert "--ntasks=200" in cmd
    # one rank per core
    assert "--cpus-per-task=1" in cmd
    # the job's one-task-per-node shape must not leak into the step, or srun
    # warns that it cannot honour it
    assert cmd.startswith("env -u SLURM_NTASKS_PER_NODE ")
    assert cmd.endswith("-- /opt/pyp/external/TOMO/MPI_Classification")


def test_srun_launcher_without_host_srun_fails_loudly(monkeypatch):
    _multi_node(monkeypatch)
    monkeypatch.setattr(slurm_mpi, "srun_executable", lambda: None)
    with pytest.raises(RuntimeError, match="host srun"):
        slurm_mpi.srun_mpi_launcher(_parameters(), 4, "/bin/true")


EXECUTABLE = "/opt/pyp/external/TOMO/MPI_Classification"


def test_mpi_classification_on_one_node_forks_locally(monkeypatch):
    from pyp.refine.tomo_avg import sub_tomo_avg

    monkeypatch.setattr(slurm_mpi, "is_multi_node", lambda: False)
    cmd = sub_tomo_avg.mpi_classification_launcher(_parameters(), 200, EXECUTABLE)

    assert "HYDRA_LAUNCHER=fork" in cmd
    assert "unset SLURM_JOB_ID" in cmd
    assert "-np 200" in cmd
    assert cmd.endswith(EXECUTABLE)


def test_mpi_classification_across_nodes_is_a_job_step(monkeypatch):
    from pyp.refine.tomo_avg import sub_tomo_avg

    # MPICH's PMI client talks to SLURM's pmi2 plugin without any special build
    # options, so the ranks need nothing beyond the step
    _multi_node(monkeypatch)
    cmd = sub_tomo_avg.mpi_classification_launcher(_parameters(), 200, EXECUTABLE)

    assert "--mpi=pmi2" in cmd
    assert "--ntasks=200" in cmd
    assert "HYDRA_LAUNCHER" not in cmd
    assert cmd.endswith(f"-- {EXECUTABLE}")
