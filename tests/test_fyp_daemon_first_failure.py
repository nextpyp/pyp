"""Session 2D classification daemon after a failed first classification (issue 172).

fyp_daemon imports pyp_main, which cannot be imported on its own (circular import; pyp runs it as a
script), so the helper is loaded from the source and the daemon loop is checked by its source.
"""

import ast
import glob
import logging
import os
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "pyp" / "stream" / "fyp_daemon.py"


def _source():
    return SRC.read_text()


def _helper():
    tree = ast.parse(_source())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "first_classification_failed")
    namespace = {"os": os, "glob": glob, "logger": logging.getLogger("test")}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SRC), "exec"), namespace)
    return namespace["first_classification_failed"]


def test_first_failure_goes_back_and_resets(tmp_path, monkeypatch):
    class2d = tmp_path / "class2d"
    scratch = tmp_path / "scratch"
    class2d.mkdir()
    scratch.mkdir()
    (scratch / "cycle_000.par").write_text("x")
    (scratch / "keep.txt").write_text("x")
    monkeypatch.chdir(scratch)  # run_refinement leaves the cwd in scratch

    status, left_over, failures = _helper()(class2d, scratch, 0)

    assert Path.cwd() == class2d
    assert status == {"ab-initio": 0}
    assert left_over == 0
    assert failures == 1
    assert not (scratch / "cycle_000.par").exists()
    assert (scratch / "keep.txt").exists()


def test_second_failure_counts_up(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, _, failures = _helper()(tmp_path, tmp_path, 1)
    assert failures == 2


def test_first_classification_retries_once_then_waits():
    src = _source()
    body = src[src.index("def fyp_daemon("):src.index("def detect_flags(")]
    # the first-classification block runs while there has been at most one failure
    assert "if global_start and first_failures <= 1:" in body
    # an empty particle list is never classified
    assert "if len(boxes_lists) == 0:" in body
    assert body.index("if len(boxes_lists) == 0:") < body.index("# Run initial 2D classification")
    # both the inner and the outer except reset through the helper
    assert body.count("first_classification_failed(") == 2
    # Restart and Clear give the first classification a fresh start
    assert body.count("first_failures = 0") >= 3
    ast.parse(src)


# --- behaviour of the daemon loop, with pyp_main stubbed (it cannot be imported on its own) ---

import importlib
import sys
import types


def _daemon(monkeypatch, tmp_path, params):
    stub = types.ModuleType("pyp_main")
    stub.__getattr__ = lambda name: (lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "pyp_main", stub)
    sys.modules.pop("pyp.stream.fyp_daemon", None)
    d = importlib.import_module("pyp.stream.fyp_daemon")
    sess = tmp_path / "sess"
    class2d = sess / "class2d"
    scratch = tmp_path / "scratch"
    for p in (class2d, scratch, sess / "pkl", sess / "webp"):
        p.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("PYP_SCRATCH", str(scratch))
    monkeypatch.chdir(class2d)
    monkeypatch.setattr(d.project_params, "load_parameters", lambda *a, **k: dict(params))
    return d, sess, class2d, scratch


BASE = dict(class2d_enable=True, class2d_box=64, class2d_bin=1, class2d_inc=100, data_mode="tomo", tomo_spk_rad=50, data_set="x")


def test_failed_first_classification_retries_once_from_class2d_then_polls(monkeypatch, tmp_path):
    d, sess, class2d, scratch = _daemon(monkeypatch, tmp_path, dict(BASE, class2d_min=10))
    counts, refinements, sleeps = [], [], []

    def count(**kw):
        counts.append((os.getcwd(), kw["particles_over_current_threshold"]))
        kw["boxes_lists"]["t1"] = [1]
        return 20, {"type": "None"}

    def refine(**kw):
        os.chdir(scratch)
        (scratch / "cycle_1.par").write_text("x")
        refinements.append((dict(kw["classification_status"]), len(kw["boxes_lists"])))
        kw["classification_status"]["ab-initio"] += 1
        raise RuntimeError("all classes are empty")

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 6:
            (sess / "fypd.stop").touch()

    monkeypatch.setattr(d, "get_positions_and_new_particle_count_from_box_files", count)
    monkeypatch.setattr(d, "run_refinement", refine)
    monkeypatch.setattr(d.time, "sleep", sleep)

    d.fyp_daemon(None, dict())

    # one retry only, each from the class2d folder with a fresh count, a reset status and a non-empty list
    assert len(refinements) == 2
    assert all(cwd == str(class2d) and left_over == 0 for cwd, left_over in counts)
    assert all(status == {"ab-initio": 0} and n > 0 for status, n in refinements)
    assert not list(scratch.glob("cycle_*"))
    # then it only polls, sleeping each pass, until Stop
    assert len(sleeps) >= 3


def test_restart_is_handled_when_no_particles_are_needed(monkeypatch, tmp_path):
    # class2d_min = 0: the counter collects nothing; the pass must still reach the flag checks
    d, sess, class2d, scratch = _daemon(monkeypatch, tmp_path, dict(BASE, class2d_min=0))
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 2:
            (sess / "fypd.restart").write_text("")
        if len(sleeps) == 8:
            (sess / "fypd.stop").touch()

    def refine(**kw):
        raise AssertionError("an empty particle list must never be classified")

    monkeypatch.setattr(d.time, "sleep", sleep)
    monkeypatch.setattr(d, "run_refinement", refine)

    d.fyp_daemon(None, dict())

    assert not (sess / "fypd.restart").exists()
