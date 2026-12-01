"""
The website copies an argument from a block's ancestors into a new block unless the argument says
copyToNewBlock = false (next: JobInfo.newArgValues, default true). The Split thread count and memory
per thread must not be copied: a GPU block below a 128-thread CPU block would ask its GPU node for
128 threads, which sbatch refuses (issue 173).
"""
from pathlib import Path

import tomllib

CONFIG = Path(__file__).resolve().parents[1] / "config" / "pyp_config.toml"


def _slurm_tab():
    with open(CONFIG, "rb") as f:
        return tomllib.load(f)["tabs"]["slurm"]


def test_split_threads_and_memory_are_not_copied_to_new_blocks():
    slurm = _slurm_tab()
    for arg in ("tasks", "memory_per_task", "gres"):
        assert slurm[arg].get("copyToNewBlock", True) is False, arg


def test_split_defaults_unchanged():
    slurm = _slurm_tab()
    assert slurm["tasks"]["default"] == 3
    assert slurm["memory_per_task"]["default"] == 4
