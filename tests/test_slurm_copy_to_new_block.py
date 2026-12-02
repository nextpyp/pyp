"""
The website copies an argument from a block's ancestors into a new block unless the argument says
copyToNewBlock = false (next: JobInfo.newArgValues, default true). A new block inherits the Split
thread count and memory per thread of its parent. Gres and the node count are not copied, so a
block does not inherit a GPU request or a multi-node MPI layout meant for its parent.
"""
from pathlib import Path

import tomllib

CONFIG = Path(__file__).resolve().parents[1] / "config" / "pyp_config.toml"


def _slurm_tab():
    with open(CONFIG, "rb") as f:
        return tomllib.load(f)["tabs"]["slurm"]


def test_split_threads_and_memory_are_copied_to_new_blocks():
    slurm = _slurm_tab()
    for arg in ("tasks", "memory_per_task"):
        assert slurm[arg].get("copyToNewBlock", True) is True, arg


def test_split_gres_and_nodes_are_not_copied_to_new_blocks():
    slurm = _slurm_tab()
    for arg in ("gres", "nodes"):
        assert slurm[arg].get("copyToNewBlock", True) is False, arg


def test_split_defaults_unchanged():
    slurm = _slurm_tab()
    assert slurm["tasks"]["default"] == 3
    assert slurm["memory_per_task"]["default"] == 4
