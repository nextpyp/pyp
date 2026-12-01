"""Session 2D classification with Refine2D (issues 156 and 191).

- Tomography particles have defocus 0, so Refine2D gets amplitude contrast 1.0 (SPA keeps scope_wgh).
- A failed Refine2D split gives one clear error naming the splits and the exit code.
- Collapsed (all ~0) class averages stop the classification with a clear error.
"""

import importlib
import os
import stat
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.inout.image import mrc  # noqa: E402
from pyp.refine.frealign import frealign  # noqa: E402

PARAMS = dict(
    scope_pixel=1.35,
    class2d_bin=4,
    scope_voltage=300.0,
    scope_cs=2.7,
    scope_wgh=0.07,
    class2d_rad=200.0,
    class2d_box=94,
    slurm_class2d_tasks=3,
)

# Refine2D's prompts, in the order pyp answers them (see the transcript in frealign.refine2d_mpi)
AMPLITUDE_CONTRAST = 12
INVERT_CONTRAST = 22

FAKE_REFINE2D = """#!/bin/bash
mapfile -t L
printf '%s\\n' "${L[@]}" > "${L[3]}.stdin"
if [ -e "crash_${L[6]}" ]; then
    kill -SEGV $$
fi
printf 'C header\\n      1  0.00  0.00  0.00  0.00  0.00  1  0  0  0  0  0  0  0  0\\n' > "${L[3]}"
"""


def test_amplitude_contrast_tomo_vs_spr():
    assert frealign.refine2d_amplitude_contrast(dict(PARAMS, data_mode="tomo")) == 1.0
    assert frealign.refine2d_amplitude_contrast(dict(PARAMS, data_mode="spr")) == 0.07
    assert frealign.refine2d_amplitude_contrast(dict(PARAMS)) == 0.07


def _run_splits(monkeypatch, tmp_path, data_mode, crash=()):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake = bindir / "refine2d"
    fake.write_text(FAKE_REFINE2D)
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    for first in crash:
        (work / f"crash_{first}").touch()

    monkeypatch.setattr(frealign, "get_frealign_paths", lambda: {"frealignx": str(bindir)})
    monkeypatch.setattr(
        frealign.frealign_parfile.Parameters,
        "from_file",
        staticmethod(lambda f: types.SimpleNamespace(data=np.zeros((30, 16)))),
    )
    # run the commands serially in a shell, as pyp does without SLURM
    monkeypatch.setattr(frealign.mpi, "get_process_information", lambda: 1)

    result = frealign.refine2d_mpi(
        "stack.mrc", "in.par", "classes.mrc", "out",
        dict(PARAMS, data_mode=data_mode), classes=0, high_res_limit=22,
    )
    return work, result


@pytest.mark.parametrize("data_mode,expected", [("tomo", "1.0"), ("spr", "0.07")])
def test_refine2d_stdin_amplitude_contrast(monkeypatch, tmp_path, data_mode, expected):
    work, (parfiles, dumpfiles) = _run_splits(monkeypatch, tmp_path, data_mode)
    assert len(parfiles) == 3
    for parfile in parfiles:
        stdin = (work / f"{parfile}.stdin").read_text().split("\n")
        assert stdin[AMPLITUDE_CONTRAST] == expected
        assert stdin[INVERT_CONTRAST] == "No"  # never invert: that collapses the classes too
    # success: no exit-code files left, only the first split's log kept
    assert not list(work.glob("*_refine2d.rc"))
    assert [p.name for p in work.glob("*_refine2d.log")] == ["0000001_0000011_refine2d.log"]


def test_failed_split_gives_clear_error(monkeypatch, tmp_path):
    # splits are 1-11, 12-22, 23-30: the last two segfault
    with pytest.raises(RuntimeError) as err:
        _run_splits(monkeypatch, tmp_path, "tomo", crash=("12", "23"))
    message = str(err.value)
    assert "Refine2D failed in 2 of 3 splits (exit code 139 = segmentation fault)" in message
    assert message.endswith(os.path.join(str(tmp_path / "work"), "0000012_0000022_refine2d.log"))
    # the failed splits keep their logs
    assert (tmp_path / "work" / "0000023_0000030_refine2d.log").exists()


def test_split_without_particles_or_exit_code(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a_refine2d.rc").write_text("0\n")
    (tmp_path / "a.par").write_text("C only a header\n")
    (tmp_path / "b.par").write_text("C header\n 1 2 3\n")  # no .rc: the worker never finished
    with pytest.raises(RuntimeError, match=r"failed in 2 of 2 splits \(no particles written in 1, no exit code in 1\)|failed in 2 of 2 splits \(no exit code in 1, no particles written in 1\)"):
        frealign.check_refine2d_splits(["a", "b"], ["a.par", "b.par"])


def _stack(path, data):
    mrc.write(np.asarray(data, dtype=np.float32), str(path))
    return str(path)


def test_collapsed_class_stack_is_detected(tmp_path):
    rng = np.random.default_rng(0)
    collapsed = _stack(tmp_path / "collapsed.mrc", np.full((5, 32, 32), 4.233e-16) + 1e-23 * rng.standard_normal((5, 32, 32)))
    with pytest.raises(RuntimeError, match="2D classes have collapsed"):
        frealign.check_class_averages(collapsed)

    nan = _stack(tmp_path / "nan.mrc", np.full((5, 32, 32), np.nan))
    with pytest.raises(RuntimeError, match="2D classes have collapsed"):
        frealign.check_class_averages(nan)


def test_healthy_class_stack_passes(tmp_path):
    rng = np.random.default_rng(0)
    data = np.zeros((5, 32, 32))
    data[2] = 0.01 * rng.standard_normal((32, 32))  # empty classes are fine if one class has signal
    frealign.check_class_averages(_stack(tmp_path / "ok.mrc", data))


def test_daemon_checks_class_averages_after_merge2d(monkeypatch, tmp_path):
    # fyp_daemon imports pyp_main, which cannot be imported on its own: stub it (as in issue 172's tests)
    stub = types.ModuleType("pyp_main")
    stub.__getattr__ = lambda name: (lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "pyp_main", stub)
    sys.modules.pop("pyp.stream.fyp_daemon", None)
    d = importlib.import_module("pyp.stream.fyp_daemon")
    monkeypatch.chdir(tmp_path)

    calls = []
    monkeypatch.setattr(d.frealign, "refine2d_mpi", lambda *a, **k: ([], []))
    monkeypatch.setattr(d.frealign_parfile.Parameters, "merge_parameters", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(d.frealign, "merge2d", lambda *a, **k: calls.append("merge2d") or {})
    collapsed = _stack(tmp_path / "cycle_3.mrc", np.zeros((5, 16, 16)))

    def counted(*a, **k):
        raise AssertionError("collapsed classes must not be used")

    monkeypatch.setattr(d, "get_num_particles_classes", counted)
    with pytest.raises(RuntimeError, match="2D classes have collapsed"):
        d.refine2d_and_merge2d(
            "x", "stack.mrc", "in.par", "classes.mrc", dict(PARAMS, data_mode="tomo", class2d_num=5),
            None, "out.par", collapsed, tmp_path, 2, 0, 1.0, 300, 22,
        )
    assert calls == ["merge2d"]
