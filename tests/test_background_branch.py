import os
import subprocess
import time

import pytest

from pyp.system import background
from pyp.utils import cuda_info


def _write(path, text):
    with open(path, "w") as handle:
        handle.write(text)


def _record_cwd_and_env(out):
    _write(out, f"{os.getcwd()}\n{os.environ.get('SLURM_CPUS_PER_TASK')}\n")
    os.environ["BRANCH_ONLY"] = "1"


def _fail():
    raise RuntimeError("IsoNet2 crashed")


def _launch_sleep_and_wait(pid_file):
    proc = subprocess.Popen(["sleep", "120"])
    _write(pid_file, str(proc.pid))
    proc.wait()


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # a zombie still answers kill(0); check its state
    with open(f"/proc/{pid}/stat") as handle:
        return handle.read().split()[2] != "Z"


def test_branch_runs_in_its_own_folder_and_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "72")
    branch_dir = tmp_path / "denoise_segment"
    branch_dir.mkdir()
    out = tmp_path / "out.txt"
    parent_cwd = os.getcwd()

    proc = background.start(_record_cwd_and_env, (str(out),), branch_dir, "test")
    background.join(proc, "test")

    cwd, cpus = out.read_text().splitlines()
    assert cwd == str(branch_dir)
    # the parent's worker pool does not survive the fork: pool work runs serially in the branch
    assert cpus == "1"
    # nothing leaks back into the parent
    assert os.getcwd() == parent_cwd
    assert os.environ["SLURM_CPUS_PER_TASK"] == "72"
    assert "BRANCH_ONLY" not in os.environ


def test_failed_branch_fails_the_join(tmp_path):
    proc = background.start(_fail, (), tmp_path, "denoise/segment")
    with pytest.raises(Exception, match=r"denoise/segment failed"):
        background.join(proc, "denoise/segment")


def test_stop_kills_the_tools_the_branch_launched(tmp_path):
    pid_file = tmp_path / "sleep.pid"
    proc = background.start(_launch_sleep_and_wait, (str(pid_file),), tmp_path, "test")

    deadline = time.time() + 30
    while not pid_file.exists() or not pid_file.read_text():
        assert time.time() < deadline, "branch never started its tool"
        time.sleep(0.1)
    sleep_pid = int(pid_file.read_text())

    background.stop(proc)

    assert proc.exitcode is not None
    deadline = time.time() + 10
    while _alive(sleep_pid) and time.time() < deadline:
        time.sleep(0.1)
    assert not _alive(sleep_pid), "the branch's subprocess was left running"


def test_stop_on_finished_branch_is_harmless(tmp_path):
    out = tmp_path / "out.txt"
    proc = background.start(_record_cwd_and_env, (str(out),), tmp_path, "test")
    background.join(proc, "test")
    background.stop(proc)


def test_gpu_type_lookup_is_cached_for_the_forked_branch():
    # the branch must reuse the parent's answer instead of calling CUDA after fork
    assert hasattr(cuda_info.get_compute_capability, "cache_info")
