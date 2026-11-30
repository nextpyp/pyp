"""The Refine Phi/Theta/Psi switches of the refine tab reach Refine3D as the matching angle.

The mask is built inside align.core.postprocess_after_refinement and read inside
frealign.mrefine_version (and refine_ctf), which cannot be called in isolation, so the
relevant statements are taken from the source and run on their own.
"""

import ast
import os

import pytest

SRC = os.path.join(os.path.dirname(__file__), "..", "src", "pyp")


def _function(path, name):
    tree = ast.parse(open(os.path.join(SRC, path)).read())
    return next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _build_mask(switches):
    """Run the user branch of postprocess_after_refinement that builds refine_mask."""
    func = _function("align/core.py", "postprocess_after_refinement")
    for node in ast.walk(func):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "refine_mask" for t in node.targets
        ):
            branch = next(
                parent for parent in ast.walk(func)
                if isinstance(parent, ast.If) and node in parent.orelse
            )
            break
    code = ast.Module(body=branch.orelse, type_ignores=[])
    scope = {"mp_local": dict(switches)}
    exec(compile(code, "<mask>", "exec"), scope)
    return scope["mp_local"]["refine_mask"]


def _read_mask(function, mask):
    """Run the statements of a frealign function that turn my_mask into the yes/no answers."""
    func = _function("refine/frealign/frealign.py", function)
    body = [
        node for node in func.body
        if isinstance(node, ast.If) and "my_mask" in ast.unparse(node.test)
    ]
    scope = {"my_mask": mask.split(",")}
    exec(compile(ast.Module(body=body, type_ignores=[]), "<read>", "exec"), scope)
    return {k: scope[k] for k in ("psib", "thetab", "phib", "shxb", "shyb")}


SWITCHES = {
    "refine_refine_angle_psi": "psib",
    "refine_refine_angle_theta": "thetab",
    "refine_refine_angle_phi": "phib",
    "refine_refine_shiftx": "shxb",
    "refine_refine_shifty": "shyb",
}


@pytest.mark.parametrize("reader", ["mrefine_version", "refine_ctf"])
@pytest.mark.parametrize("off", [None] + list(SWITCHES))
def test_each_switch_turns_off_only_its_parameter(reader, off):
    switches = {name: name != off for name in SWITCHES}
    answers = _read_mask(reader, _build_mask(switches))
    assert answers == {
        answer: "no" if name == off else "yes" for name, answer in SWITCHES.items()
    }


def test_mask_order_is_psi_theta_phi_shx_shy():
    switches = {name: name == "refine_refine_angle_psi" for name in SWITCHES}
    assert _build_mask(switches) == "1,0,0,0,0"
