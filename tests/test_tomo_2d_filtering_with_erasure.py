"""Issue 168: tomogram 2D filtering still applies when Erase fiducials is ON.

tomoswarm filters the aligned stack in its first reconstruct_tomo pass and erases gold in a
second pass on that same (already filtered) .ali, so the erasure pass must not filter again.
The half-tomogram and cryoCARE paths regenerate the .ali and go straight to erase_gold_beads,
so they must ask for the filter themselves.
"""

import ast
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

SRC = os.path.join(os.path.dirname(__file__), "..", "src")

PARAMETERS = {
    "tomo_rec_2d_filtering_method": "lowpass",
    "tomo_rec_mtfilter_cutoff": 0.15,
    "tomo_rec_mtfilter_falloff": 0.05,
    "tomo_rec_force": False,
    "tomo_rec_erase_fiducials": True,
    "tomo_rec_erase_factor": 1.0,
    "tomo_rec_erase_order": "noise",
    "tomo_rec_erase_iterations": 1,
    "tomo_ali_fiducial": 50.0,
    "scope_pixel": 2.0,
    "tomo_ali_force": False,
    "tomo_rec_thickness": 256,
    "tomo_rec_method": "imod",
    "tomo_ali_method": "imod_gold",
}


@pytest.fixture
def commands(tmp_path, monkeypatch):
    from pyp.merge import core as merge_core

    ran = []

    def fake_run(command, *args, **kwargs):
        ran.append(command)
        if "model2point" in command:
            # one projected gold bead, so ccderaser runs
            (tmp_path / "ts_gold_ccderaser.txt").write_text("10.0 20.0 0.0\n")
        return ["", ""]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(merge_core, "run_shell_command", fake_run)
    (tmp_path / "ts_gold.mod").write_text("")
    return ran


def _run(merge_core, **kwargs):
    merge_core.reconstruct_tomo(dict(PARAMETERS), "ts", 1000, 1000, 2, "", "", force=True, **kwargs)


def _index(ran, tool):
    found = [i for i, c in enumerate(ran) if f"/bin/{tool} " in c]
    return found


def test_no_erasure_filters(commands):
    from pyp.merge import core as merge_core
    _run(merge_core)
    assert len(_index(commands, "mtffilter")) == 1
    assert _index(commands, "ccderaser") == []


def test_erasure_pass_does_not_filter_twice_by_default(commands):
    from pyp.merge import core as merge_core
    _run(merge_core, erase_fiducials=True)
    assert _index(commands, "mtffilter") == []
    assert len(_index(commands, "ccderaser")) == 1


def test_erasure_with_filter_filters_before_erasing(commands):
    from pyp.merge import core as merge_core
    _run(merge_core, erase_fiducials=True, filter_2d=True)
    mtf, erase = _index(commands, "mtffilter"), _index(commands, "ccderaser")
    assert len(mtf) == 1 and len(erase) == 1
    assert mtf[0] < erase[0]
    assert "-lowpass 0.15,0.05" in commands[mtf[0]]


def test_filter_none_stays_unfiltered(commands):
    from pyp.merge import core as merge_core
    merge_core.reconstruct_tomo(
        dict(PARAMETERS, tomo_rec_2d_filtering_method="none"), "ts", 1000, 1000, 2, "", "",
        force=True, erase_fiducials=True, filter_2d=True,
    )
    assert _index(commands, "mtffilter") == []
    assert _index(commands, "densmatch") == []


def test_erase_gold_beads_passes_filter_through(monkeypatch):
    from pyp.preprocess import core as preprocess_core

    seen = {}

    def fake_reconstruct(*args, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(preprocess_core.merge, "reconstruct_tomo", fake_reconstruct)
    parameters = dict(PARAMETERS, tomo_rec_force=False)
    preprocess_core.erase_gold_beads("ts", parameters, "", 2, "", 1000, 1000, filter_2d=True)
    assert seen == {"force": True, "erase_fiducials": True, "filter_2d": True}
    seen.clear()
    preprocess_core.erase_gold_beads("ts", parameters, "", 2, "", 1000, 1000)
    assert seen["filter_2d"] is False


def _calls(path, name):
    tree = ast.parse(open(os.path.join(SRC, path)).read())
    return [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith(name)
    ]


def _keyword(call, name):
    return next((ast.unparse(k.value) for k in call.keywords if k.arg == name), None)


def test_callers_that_regenerate_the_stack_ask_for_the_filter():
    calls = _calls("pyp/merge/core.py", "erase_gold_beads") + _calls("pyp/detect/cryocare.py", "erase_gold_beads")
    assert len(calls) == 3
    assert all(_keyword(c, "filter_2d") == "True" for c in calls)


def test_tomoswarm_erasure_pass_relies_on_its_first_filtered_pass():
    calls = [
        c for c in _calls("pyp_main.py", "reconstruct_tomo")
        if _keyword(c, "erase_fiducials") == "True"
    ]
    assert calls and all(_keyword(c, "filter_2d") is None for c in calls)
