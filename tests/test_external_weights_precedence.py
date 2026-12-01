"""Issue 181: an External weights file the user chose is not replaced by Global weights.

pyp_main.csp_split asks project_params.user_external_weights whether such a file is set; if it
is, Global weights does not compute (and overwrite the parameter with) the block's own file.
"""

import ast
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.system.project_params import user_external_weights

OWN = "/proj/block/frealign/weights/global_weight.txt"


def test_user_file_is_returned():
    chosen = "/proj/parent/frealign/weights/global_weight.txt"
    assert user_external_weights({"reconstruct_dose_weighting_weights": chosen}, OWN) == chosen


def test_pathlib_repr_is_unwrapped():
    chosen = "/proj/parent/frealign/weights/global_weight.txt"
    value = f"PosixPath('{chosen}')"
    assert user_external_weights({"reconstruct_dose_weighting_weights": value}, OWN) == chosen


def test_empty_auto_and_missing_are_not_user_files():
    for value in (None, "", "None", "auto"):
        assert user_external_weights({"reconstruct_dose_weighting_weights": value}, OWN) is None
    assert user_external_weights({}, OWN) is None


def test_own_global_file_from_an_earlier_iteration_is_not_a_user_file():
    # Global weights stores its own file in the parameters; the next iteration must recompute it
    assert user_external_weights({"reconstruct_dose_weighting_weights": OWN}, OWN) is None


def test_parent_global_file_inherited_by_a_command_line_child_is_not_a_user_file():
    # a -data_parent child copies the parent's config, including Global weights' own file
    inherited = "/proj/parent/frealign/weights/global_weight.txt"
    params = {"reconstruct_dose_weighting_weights": inherited, "data_parent": "/proj/parent"}
    assert user_external_weights(params, OWN) is None


def test_own_global_file_under_another_mount_is_not_a_user_file():
    other_mount = "/nfs/lab/proj/block/frealign/weights/global_weight.txt"
    assert user_external_weights({"reconstruct_dose_weighting_weights": other_mount}, OWN) is None


def test_another_blocks_global_file_is_still_a_user_file():
    chosen = "/proj/other/frealign/weights/global_weight.txt"
    params = {"reconstruct_dose_weighting_weights": chosen, "data_parent": "/proj/parent"}
    assert user_external_weights(params, OWN) == chosen


def _weights_branches():
    src = os.path.join(os.path.dirname(__file__), "..", "src", "pyp_main.py")
    tree = ast.parse(open(src).read())
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "reconstruct_dose_weighting_global" in ast.unparse(node.test):
            return node
    raise AssertionError("Global weights branch not found in pyp_main.py")


def test_global_branch_checks_external_file_first():
    first = _weights_branches()
    test = ast.unparse(first.test)
    assert "external_weights" in test and "reconstruct_dose_weighting_global" in test
    # the user's file is left alone: no assignment to reconstruct_dose_weighting_weights here
    assert "reconstruct_dose_weighting_weights" not in ast.unparse(first.body)
    # global weights are computed only in the elif that follows
    assert "compute_global_weights" in ast.unparse(first.orelse)
