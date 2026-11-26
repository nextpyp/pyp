import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.relion import resources
from pyp.system import slurm_mpi


def _parameters(**overrides):
    parameters = {
        "slurm_relion_tasks": 200,
        "slurm_relion_nodes": 2,
        "slurm_relion_memory_per_task": 4,
        "slurm_relion_j": 2,
        "relion_refine_orientations_auto_refine": True,
    }
    parameters.update(overrides)
    return parameters


def test_allocation_reserves_whole_nodes_not_ranks():
    allocation = resources.relion_slurm_allocation(_parameters())
    assert allocation["nodes"] == 2
    assert allocation["cores_per_node"] == 100
    # one task per node holding every core, so remote job steps are not starved
    assert allocation["ntasks"] == 2
    assert allocation["ntasks_per_node"] == 1
    assert allocation["cpus_per_task"] == 100
    assert allocation["mem_gb"] == 400
    # floor(100 / 2) * 2 = 100 ranks, forced odd for gold-standard halves
    assert allocation["mpi_ranks"] == 99


def test_single_node_allocation_matches_plain_threads():
    allocation = resources.relion_slurm_allocation(
        _parameters(slurm_relion_nodes=1, slurm_relion_tasks=100)
    )
    assert allocation["nodes"] == 1
    assert allocation["ntasks"] == 1
    assert allocation["cpus_per_task"] == 100
    assert allocation["mpi_ranks"] == 49


def test_classification_keeps_even_rank_counts():
    allocation = resources.relion_slurm_allocation(
        _parameters(
            slurm_relion_nodes=1,
            slurm_relion_tasks=64,
            slurm_relion_j=4,
            relion_refine_general_k=5,
            relion_refine_orientations_auto_refine=False,
        )
    )
    assert allocation["mpi_ranks"] == 16


def test_expand_slurm_hostlist():
    assert slurm_mpi.expand_slurm_hostlist("node1") == ["node1"]
    assert slurm_mpi.expand_slurm_hostlist("n[01-03]") == ["n01", "n02", "n03"]
    assert slurm_mpi.expand_slurm_hostlist("a[1,3],b2") == ["a1", "a3", "b2"]


def test_single_node_uses_isolated_mpirun(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node1")
    cmd = resources.relion_mpi_command(_parameters(), 3, "/usr/local/bin/relion_refine_mpi")
    assert "OMPI_MCA_plm=isolated" in cmd
    assert "mpirun --oversubscribe -n 3" in cmd
    assert "srun" not in cmd


def _multi_node(monkeypatch, has_pmi2=True):
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1-2]")
    monkeypatch.setenv("NEXTPYP_CONTAINERIZE", "/tmp/containerize.sh")
    monkeypatch.setattr(slurm_mpi, "srun_executable", lambda: "/usr/bin/srun")
    monkeypatch.setattr(slurm_mpi, "slurm_allocated_hosts", lambda: ["node1", "node2"])
    monkeypatch.setattr(slurm_mpi, "srun_supports_pmi2", lambda srun: True)
    monkeypatch.setattr(resources, "_container_mpi_has_pmi2", lambda: has_pmi2)


def test_multi_node_launches_ranks_with_srun_pmi2(monkeypatch):
    _multi_node(monkeypatch)

    cmd = resources.relion_mpi_command(_parameters(), 3, "/usr/local/bin/relion_refine_mpi")

    assert "/usr/bin/srun --mpi=pmi2" in cmd
    assert "--ntasks=3" in cmd
    assert "--overlap" in cmd
    # each rank re-enters the container, and the binary comes last so callers
    # can keep appending relion arguments
    assert "/tmp/containerize.sh --id pyp" in cmd
    assert cmd.endswith("-- /usr/local/bin/relion_refine_mpi")
    assert "mpirun" not in cmd
    assert "--hostfile" not in cmd


def test_step_cpus_per_task_stays_within_the_job(monkeypatch):
    _multi_node(monkeypatch)

    # 200 cores over 3 ranks would be 66 each
    cmd = resources.relion_mpi_command(_parameters(), 3, "/bin/true")
    assert "--cpus-per-task=66" in cmd

    # a single rank must not ask for more than the 100 cores reserved per task,
    # which SLURM rejects as exceeding the job's own --cpus-per-task
    cmd = resources.relion_mpi_command(_parameters(), 1, "/bin/true")
    assert "--cpus-per-task=100" in cmd

    # one rank per core asks for one core each
    cmd = resources.relion_mpi_command(_parameters(), 200, "/bin/true")
    assert "--cpus-per-task=1" in cmd


def test_multi_node_without_container_pmi2_fails_loudly(monkeypatch):
    _multi_node(monkeypatch, has_pmi2=False)

    with pytest.raises(RuntimeError, match="PMI2"):
        resources.relion_mpi_command(_parameters(), 3, "/bin/true")


def _class2d_parameters(**overrides):
    parameters = {
        "slurm_relion_tasks": 6,
        "slurm_relion_nodes": 4,
        "slurm_relion_memory_per_task": 4,
        "slurm_relion_j": 2,
        "relion_classify_optimize_optimizer": "em",
    }
    parameters.update(overrides)
    return parameters


def test_class2d_em_honors_relion_nodes():
    allocation = resources.class2d_relion_allocation(_class2d_parameters())
    assert allocation["nodes"] == 4
    assert allocation["cpus_per_task"] == 1
    assert resources.class2d_refine_mpi_ranks(_class2d_parameters()) == 4


def test_class2d_em_single_node_packs_ranks_from_j():
    parameters = _class2d_parameters(slurm_relion_nodes=1)
    allocation = resources.class2d_relion_allocation(parameters)
    assert allocation["nodes"] == 1
    assert allocation["cpus_per_task"] == 6
    # floor(6 / 2) ranks, matching Refine3D packing
    assert resources.class2d_refine_mpi_ranks(parameters) == 3


def test_class2d_em_does_not_force_odd_gold_standard_ranks():
    parameters = _class2d_parameters(slurm_relion_nodes=1, slurm_relion_tasks=8, slurm_relion_j=2)
    assert resources.class2d_refine_mpi_ranks(parameters) == 4


def test_class2d_missing_optimizer_honors_relion_nodes():
    # nextPYP strips the EM default, so the params file has no optimizer key.
    parameters = _class2d_parameters()
    del parameters["relion_classify_optimize_optimizer"]
    allocation = resources.class2d_relion_allocation(parameters)
    assert allocation["nodes"] == 4
    assert allocation["ntasks"] == 4
    assert resources.class2d_uses_em(parameters)


def test_class_selection_takes_one_node_share_of_the_thread_total():
    parameters = {
        "slurm_relion_tasks": 350,
        "slurm_relion_nodes": 5,
        "slurm_relion_memory_per_task": 6,
    }
    reservation = resources.class_selection_relion_reservation(parameters)
    assert reservation["threads"] == 70
    assert reservation["memory"] == 420
    assert "nodes" not in reservation


def test_class_selection_without_nodes_uses_threads_as_set():
    parameters = {
        "slurm_relion_tasks": 8,
        "slurm_relion_memory_per_task": 6,
    }
    reservation = resources.class_selection_relion_reservation(parameters)
    assert reservation["threads"] == 8
    assert reservation["memory"] == 48


def test_class2d_vdam_ignores_relion_nodes():
    parameters = _class2d_parameters(relion_classify_optimize_optimizer="vdam")
    allocation = resources.class2d_relion_allocation(parameters)
    assert allocation["nodes"] == 1
    assert allocation["ntasks"] == 1
    assert allocation["cpus_per_task"] == 6
    launcher = resources.class2d_refine_launcher(parameters, "/opt/relion/bin")
    assert launcher == "/opt/relion/bin/relion_refine"
    assert "mpirun" not in launcher
    assert "srun" not in launcher


def test_refine3d_with_inherited_em_default_still_forces_odd_ranks():
    # Loaded parameters carry the Class2D optimizer default into Refine3D.
    allocation = resources.relion_slurm_allocation(
        _parameters(
            micromon_block="sp-relion-refinement",
            slurm_relion_nodes=1,
            slurm_relion_tasks=12,
            slurm_relion_j=2,
            relion_refine_general_k=1,
            relion_refine_orientations_auto_refine=False,
            relion_classify_optimize_optimizer="em",
        )
    )
    assert allocation["mpi_ranks"] == 5
