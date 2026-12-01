"""Issue 181: an External weights file the user chose is not replaced by Global weights.

Global weights' computed file (or the file found for "auto") is kept in the runtime key
reconstruct_dose_weighting_global_file; pyp never writes it into the user's External weights field
(reconstruct_dose_weighting_weights). Reconstruction reads the user's file if set, else that key.
"""

import ast
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.system import project_params
from pyp.system.project_params import (
    DOSE_WEIGHTING_GLOBAL_FILE,
    dose_weighting_weights_file,
    inherit_from_parent,
    user_external_weights,
)

OWN = "/proj/block/frealign/weights/global_weight.txt"
PARENT = "/proj/parent/frealign/weights/global_weight.txt"
SRC = os.path.join(os.path.dirname(__file__), "..", "src")


def test_user_file_is_returned():
    chosen = "/proj/other/frealign/weights/global_weight.txt"
    assert user_external_weights({"reconstruct_dose_weighting_weights": chosen}, OWN) == chosen


def test_parent_global_file_picked_by_the_user_is_kept():
    params = {"reconstruct_dose_weighting_weights": PARENT, "data_parent": "/proj/parent"}
    assert user_external_weights(params, OWN) == PARENT
    params[DOSE_WEIGHTING_GLOBAL_FILE] = OWN
    assert dose_weighting_weights_file(params) == PARENT


def test_pathlib_repr_is_unwrapped():
    value = f"PosixPath('{PARENT}')"
    assert user_external_weights({"reconstruct_dose_weighting_weights": value}, OWN) == PARENT


def test_empty_auto_and_missing_are_not_user_files():
    for value in (None, "", "None", "auto"):
        assert user_external_weights({"reconstruct_dose_weighting_weights": value}, OWN) is None
    assert user_external_weights({}, OWN) is None


def test_old_style_own_file_still_triggers_recompute():
    # pyp versions before the fix wrote Global weights' own file into the user's field
    assert user_external_weights({"reconstruct_dose_weighting_weights": OWN}, OWN) is None


def test_reader_uses_computed_file_when_no_user_file():
    assert dose_weighting_weights_file({DOSE_WEIGHTING_GLOBAL_FILE: OWN}) == OWN
    assert dose_weighting_weights_file({"reconstruct_dose_weighting_weights": "auto", DOSE_WEIGHTING_GLOBAL_FILE: PARENT}) == PARENT
    assert dose_weighting_weights_file({"reconstruct_dose_weighting_weights": OWN, DOSE_WEIGHTING_GLOBAL_FILE: OWN}) == OWN
    assert dose_weighting_weights_file({}) == ""


def test_runtime_key_is_not_a_form_parameter():
    # not declared in pyp_config.toml: never sent to the website, never shown or copied by the form
    import toml
    spec = toml.load(os.path.join(SRC, "..", "config", "pyp_config.toml"))["tabs"]
    assert "dose_weighting_global_file" not in spec["reconstruct"]


def _csp_split():
    tree = ast.parse(open(os.path.join(SRC, "pyp_main.py")).read())
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "csp_split")


def test_csp_split_never_writes_the_user_field():
    for node in ast.walk(_csp_split()):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                assert "reconstruct_dose_weighting_weights" not in ast.unparse(target)


def test_csp_split_clears_a_stale_runtime_key_and_checks_the_user_file_first():
    body = ast.unparse(_csp_split())
    assert "parameters.pop(project_params.DOSE_WEIGHTING_GLOBAL_FILE, None)" in body
    first = next(
        n for n in ast.walk(_csp_split())
        if isinstance(n, ast.If) and "reconstruct_dose_weighting_global" in ast.unparse(n.test)
    )
    assert "external_weights" in ast.unparse(first.test)
    assert "logger.warning" in ast.unparse(first.body)
    assert "compute_global_weights" in ast.unparse(first.orelse)


def test_frealign_reads_through_the_helper():
    src = open(os.path.join(SRC, "pyp", "refine", "frealign", "frealign.py")).read()
    assert "dose_weighting_weights_file(mp)" in src
    assert 'mp["reconstruct_dose_weighting_weights"]' not in src


def test_cli_child_does_not_inherit_a_computed_path(tmp_path, monkeypatch):
    # parent ran with Global weights ON: its config holds the runtime key, the user field stays empty
    parent = {"reconstruct_dose_weighting_enable": True, "reconstruct_dose_weighting_global": True,
              DOSE_WEIGHTING_GLOBAL_FILE: PARENT}
    child_file = tmp_path / "child.toml"
    child_file.write_text('reconstruct_dose_weighting_global = false\n')
    import toml
    real_load = toml.load
    config = os.path.join(SRC, "..", "config", "pyp_config.toml")
    monkeypatch.setattr(toml, "load", lambda *a, **k: real_load(config))
    child = inherit_from_parent(parent, child_file)
    assert not child.get("reconstruct_dose_weighting_weights")
    assert user_external_weights(child, "/proj/child/frealign/weights/global_weight.txt") is None
    # csp_split pops the inherited runtime key before deciding, so it cannot reach the reader
    child.pop(DOSE_WEIGHTING_GLOBAL_FILE, None)
    assert dose_weighting_weights_file(child) == ""
