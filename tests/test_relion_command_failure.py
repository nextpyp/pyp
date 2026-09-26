import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.relion import relion5
from pyp.system import local_run


class _Proc:
    def __init__(self, returncode):
        self.returncode = returncode


def test_require_shell_success_raises_on_nonzero():
    with pytest.raises(RuntimeError, match="Command failed"):
        local_run.require_shell_success(_Proc(1), "relion_refine --o Refine3D/job001/run")


def test_require_shell_success_accepts_zero():
    proc = _Proc(0)
    assert local_run.require_shell_success(proc, "relion_refine") is proc


def test_require_relion_success_raises_on_exit_failure_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    control = Path("Refine3D/job001")
    control.mkdir(parents=True)
    (control / "RELION_JOB_EXIT_FAILURE").write_text("", encoding="utf-8")
    with pytest.raises(RuntimeError, match="RELION_JOB_EXIT_FAILURE"):
        relion5._require_relion_success(
            _Proc(0),
            "relion_refine --pipeline_control Refine3D/job001/",
        )


def test_require_relion_success_ok_without_failure_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("Refine3D/job001").mkdir(parents=True)
    relion5._require_relion_success(
        _Proc(0),
        "relion_refine --pipeline_control Refine3D/job001/",
    )


def test_stream_relion_shell_command_raises_when_relion_exits_nonzero(monkeypatch):
    monkeypatch.setattr(
        relion5.local_run,
        "stream_shell_command",
        lambda *args, **kwargs: _Proc(1),
    )
    with pytest.raises(RuntimeError, match="Command failed"):
        relion5._stream_relion_shell_command(
            "relion_refine --o Refine3D/job001/run",
            lambda line: None,
            relion5._new_relion_resolution_tracker(),
            {"iteration_lines": {}, "current": None},
        )
