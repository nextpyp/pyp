"""Particle Picking (sp-picking) must pick on a retry and must not run without a radius.

The merge step re-submits failed items. The re-submitted items read the force flags from
the saved parameters, and sp-picking only picks when detect_force is set, so the merge
must not clear the flags while items are waiting to be re-run.
"""
import ast
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pyp.align  # noqa: F401  loads pyp_main through its existing import cycle; importing pyp_main first fails
import pyp_main
from pyp.system import project_params

PYP_MAIN = os.path.join(os.path.dirname(__file__), "..", "src", "pyp_main.py")


@pytest.fixture
def merge_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sp-picking-x.micrographs").write_text("a\nb\n")
    return tmp_path


def test_spr_merge_reports_a_resubmit(merge_folder, monkeypatch):
    submitted = []
    monkeypatch.setattr(project_params, "get_missing_files", lambda parameters, inputlist: ["a", "b"])
    monkeypatch.setattr(pyp_main, "split", lambda parameters: submitted.append(parameters))
    parameters = {"data_set": "sp-picking-x", "slurm_merge_retries": 1, "detect_force": True}

    assert pyp_main.spr_merge(parameters) is True
    assert len(submitted) == 1
    assert (merge_folder / "sp-picking-x.micrographs_missing").read_text() == "a\nb"


def test_spr_merge_gives_up_after_the_retries(merge_folder, monkeypatch):
    monkeypatch.setattr(project_params, "get_missing_files", lambda parameters, inputlist: ["a"])
    monkeypatch.setattr(pyp_main, "split", lambda parameters: pytest.fail("must not re-submit"))
    (merge_folder / "sp-picking-x.retries").write_text("1")
    with pytest.raises(Exception, match="maximum number of retries"):
        pyp_main.spr_merge({"data_set": "sp-picking-x", "slurm_merge_retries": 1})


def sprmerge_flag_reset():
    """The statements of the sprmerge branch that call spr_merge and reset the flags."""
    tree = ast.parse(open(PYP_MAIN).read())
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.UnaryOp)
            and isinstance(node.test.operand, ast.Call)
            and getattr(node.test.operand.func, "id", None) == "spr_merge"
        ):
            return compile(ast.Module(body=[node], type_ignores=[]), "sprmerge", "exec")
    pytest.fail("sprmerge branch no longer guards the flag reset with spr_merge's result")


@pytest.mark.parametrize("resubmitted, cleared", [(True, False), (None, True), (False, True)])
def test_sprmerge_keeps_flags_while_items_are_resubmitted(resubmitted, cleared):
    saved = []
    parameters = {"movie_force": True, "ctf_force": True, "detect_force": True}
    namespace = {
        "spr_merge": lambda parameters: resubmitted,
        "parameters": parameters,
        "project_params": type("P", (), {"save_pyp_parameters": staticmethod(lambda p: saved.append(dict(p)))}),
    }
    exec(sprmerge_flag_reset(), namespace)
    if cleared:
        assert saved == [{"movie_force": False, "ctf_force": False, "detect_force": False}]
    else:
        assert saved == []
        assert parameters["detect_force"] is True


@pytest.mark.parametrize("radius", [None, 0, 0.0, -5, "", "abc"])
def test_picking_needs_a_radius(radius):
    parameters = {"micromon_block": "sp-picking", "detect_method": "auto"}
    if radius is not None:
        parameters["detect_rad"] = radius
    with pytest.raises(Exception, match="particle radius"):
        project_params.check_picking_radius(parameters)


@pytest.mark.parametrize("method", ["auto", "all", "manual", "import", "amyloid"])
def test_picking_with_a_radius_runs(method):
    project_params.check_picking_radius({"detect_method": method, "detect_rad": 80.0})


def test_no_picking_method_needs_no_radius():
    project_params.check_picking_radius({"detect_method": "none"})


def test_sync_parameters_checks_the_radius():
    parameters = {"micromon_block": "sp-picking", "data_mode": "spr", "detect2d_method": "auto", "detect_method": "none"}
    with pytest.raises(Exception, match="particle radius"):
        pyp_main.sync_parameters(parameters)
    parameters["detect2d_rad"] = 80.0
    synced = pyp_main.sync_parameters(parameters)
    assert synced["detect_rad"] == 80.0 and synced["detect_method"] == "auto"


def b221_like(**extra):
    # the saved config of a picking block whose first run had no radius (B221 after Run 102)
    parameters = {
        "micromon_block": "sp-picking",
        "data_mode": "spr",
        "data_set": "sp-picking-x",
        "detect_method": "auto",
        "detect2d_method": "auto",
        "detect_force": False,
        "movie_force": False,
        "ctf_force": False,
    }
    parameters.update(extra)
    return parameters


def test_setting_a_missing_radius_forces_picking(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    previous = b221_like()
    new = b221_like(detect_rad=80.0, detect2d_rad=80.0)
    assert project_params.parameter_force_check(previous, new)["detect_force"] is True


def test_unchanged_radius_does_not_force(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    previous = b221_like(detect_rad=80.0, detect2d_rad=80.0)
    new = b221_like(detect_rad=80.0, detect2d_rad=80.0)
    assert project_params.parameter_force_check(previous, new)["detect_force"] is False


def test_new_radius_key_in_other_blocks_is_still_ignored(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    previous = b221_like(micromon_block="sp-coarse-refinement")
    new = b221_like(micromon_block="sp-coarse-refinement", detect_rad=80.0)
    assert project_params.parameter_force_check(previous, new)["detect_force"] is False


def test_radius_is_required_only_on_the_website():
    import toml

    specifications = toml.load(os.path.join(os.path.dirname(__file__), "..", "config", "pyp_config.toml"))
    assert specifications["tabs"]["detect2d"]["rad"]["required"] == ["spr_picking"]
    assert "spr_picking" in specifications["blocks"]


def test_command_line_parses_without_a_radius(monkeypatch):
    # a required list must leave the command line optional (parse_from_groups)
    monkeypatch.setattr(sys, "argv", ["pyp", "-data_set", "x", "-data_path", "x", "-data_mode", "spr", "-scope_pixel", "1.0", "-scope_voltage", "300"])
    parameters = project_params.parse_parameters(0, "pre_process", "spr")
    assert parameters.get("detect2d_rad") is None
