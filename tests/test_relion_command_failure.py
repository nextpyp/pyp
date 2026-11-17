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


def test_require_relion_success_ok_when_success_and_failure_both_exist(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    control = Path("HelixInimodel2d")
    control.mkdir(parents=True)
    (control / "RELION_JOB_EXIT_FAILURE").write_text("", encoding="utf-8")
    (control / "RELION_JOB_EXIT_SUCCESS").write_text("", encoding="utf-8")
    relion5._require_relion_success(
        _Proc(0),
        "relion_helix_inimodel2d --pipeline_control HelixInimodel2d/",
    )


def test_clear_relion_pipeline_control_removes_exit_markers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    control = Path("HelixInimodel2d")
    control.mkdir(parents=True)
    (control / "RELION_JOB_EXIT_FAILURE").write_text("", encoding="utf-8")
    (control / "RELION_JOB_EXIT_SUCCESS").write_text("", encoding="utf-8")
    (control / "run_it000.star").write_text("data_\n", encoding="utf-8")
    relion5._clear_relion_pipeline_control(control)
    assert not (control / "RELION_JOB_EXIT_FAILURE").exists()
    assert not (control / "RELION_JOB_EXIT_SUCCESS").exists()
    assert (control / "run_it000.star").is_file()


def test_incomplete_select_dir_is_cleared_but_finished_output_stays(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    select = Path("relion/Select")
    select.mkdir(parents=True)
    (select / "selected_classes.txt").write_text("1\n2\n")
    (select / "note.txt").write_text("partial")
    (select / "RELION_JOB_EXIT_FAILURE").write_text("")
    (select / "particles.star").write_text("data_\n")

    relion5._clear_incomplete_class_selection()

    assert (select / "selected_classes.txt").read_text() == "1\n2\n"
    assert not (select / "note.txt").exists()
    assert not (select / "RELION_JOB_EXIT_FAILURE").exists()
    assert not (select / "particles.star").exists()

    (select / "particles.star").write_text("data_\n")
    (select / "rank.txt").write_text("keep")
    relion5._clear_incomplete_class_selection()
    assert (select / "particles.star").read_text() == "data_\n"
    assert (select / "rank.txt").read_text() == "keep"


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
