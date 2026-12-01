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
