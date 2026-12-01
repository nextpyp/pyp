"""Issue 164: switches that a block cannot honour are not offered on its form.

tomo_extract_coordinates applies Skip gold fiducials, Invert CTF handedness and the tilt limits
only when it builds projections from 3D coordinates (*.txt). With a *.bz2 input the projections,
their defocus and gold exclusion come from the block that wrote the file, so:
- 3D refinement / 3D classification (always *.bz2) hide Skip gold fiducials (handedness was
  already hidden there);
- Calculate reconstruction hides both when "Import from" is nextPYP (*.bz2).
Min tilt-angle stays: it is applied again when the reconstruction is shaped (occupancy 0), which
these tests check too.
"""

import ast
import json
import os
import sys

import numpy as np
import pytest

try:
    import tomllib
except ModuleNotFoundError:  # python < 3.11
    import tomli as tomllib

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

CONFIG = os.path.join(HERE, "..", "config", "pyp_config.toml")
SRC = os.path.join(HERE, "..", "src")


@pytest.fixture(scope="module")
def tabs():
    with open(CONFIG, "rb") as f:
        return tomllib.load(f)["tabs"]


@pytest.mark.parametrize("arg", ["gold", "ctf_handedness"])
@pytest.mark.parametrize("block", ["tomo_new_coarse_refine", "tomo_new_coarse_classification"])
def test_hidden_on_bz2_only_refinement_blocks(tabs, arg, block):
    assert block in tabs["extract"][arg]["hidden"]


@pytest.mark.parametrize("arg", ["gold", "ctf_handedness"])
@pytest.mark.parametrize("block", ["tomo_initial_reconstruct", "tomo_initial_refine", "tomo_reference_refine", "tomo_stack_extract"])
def test_still_offered_where_coordinates_are_used(tabs, arg, block):
    assert block not in tabs["extract"][arg].get("hidden", [])


@pytest.mark.parametrize("arg", ["gold", "ctf_handedness"])
def test_calculate_reconstruction_hides_them_for_bz2_import(tabs, arg):
    condition = tabs["extract"][arg]["condition"]
    assert condition["tab"] == "csp_tomo_free" and condition["arg"] == "format"
    values = set(condition["value"])
    assert values == {"none", "txt"}
    assert set(tabs["csp_tomo_free"]["format"]["enum"]) - values == {"bz2"}
    # every other block lacks the Import from field, so the condition must not apply there
    assert condition["skip_if_hidden"] is True
    assert tabs["csp_tomo_free"]["format"]["visible"] == ["tomo_initial_reconstruct"]


def _branches_of_tomo_extract_coordinates():
    tree = ast.parse(open(os.path.join(SRC, "pyp", "inout", "metadata", "core.py")).read())
    func = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "tomo_extract_coordinates")
    top = next(n for n in func.body if isinstance(n, ast.If) and "refinement.endswith" in ast.unparse(n.test))
    branches = {}
    node = top
    while isinstance(node, ast.If):
        branches[ast.unparse(node.test)] = ast.unparse(node.body)
        node = node.orelse[0] if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If) else None
    return branches


def test_only_the_txt_branch_reads_the_switches():
    branches = _branches_of_tomo_extract_coordinates()
    txt = next(body for test, body in branches.items() if "txt" in test)
    bz2 = next(body for test, body in branches.items() if ".bz2" in test)
    for name in ("extract_gold", "csp_ctf_handedness", "min_tilt"):
        assert name in txt
        assert name not in bz2


def test_min_tilt_is_applied_when_shaping_the_reconstruction(tmp_path, monkeypatch):
    from pyp.analysis.scores import call_shape_phase_residuals
    from pyp.inout.metadata.cistem_star_file import Parameters

    monkeypatch.chdir(tmp_path)
    angles = np.arange(-60, 61, 3, dtype=float)
    data = np.zeros((angles.size, len(Parameters.HEADERS)))
    data[:, 0] = np.arange(1, angles.size + 1)  # position in stack
    data[:, 6] = data[:, 7] = 20000.0           # defocus
    data[:, 11] = 100.0                         # occupancy
    data[:, 14] = 10.0                          # score
    data[:, 27] = np.arange(angles.size)        # tilt index
    par = Parameters()
    par.set_data(data)
    par.to_binary(str(tmp_path / "ts_r01.cistem"))
    (tmp_path / "ts_r01.json").write_text(json.dumps({"0": {str(i): a for i, a in enumerate(angles)}}))

    fp = dict(
        reconstruct_mindef=0.0, reconstruct_maxdef=100000.0, reconstruct_firstframe=0,
        reconstruct_lastframe=-1, reconstruct_mintilt=-40.0, reconstruct_maxtilt=90.0,
        reconstruct_minazh=0.0, reconstruct_maxazh=180.0, reconstruct_minscore=0.0,
        reconstruct_maxscore=1.0, reconstruct_shapr="", class_num=1, reconstruct_cutoff="1",
        reconstruct_agroups=1, reconstruct_dgroups=1,
    )
    call_shape_phase_residuals("ts_r01.cistem", "ts_r01_used.cistem", fp, 2)

    occ = Parameters.from_file(str(tmp_path / "ts_r01_used.cistem")).get_data()[:, 11]
    assert np.all(occ[angles < -40] == 0)
    assert np.all(occ[angles >= -40] > 0)
