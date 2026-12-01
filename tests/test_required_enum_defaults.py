"""An enum whose default is one of its choices always has a value, so it must not be
`required`: the website treats a required field left at its default as missing and
keeps Run off (issue 179, Helix toolbox "Operation" = "Impose helical symmetry")."""

import os

import toml


def _config():
    path = os.path.join(os.path.dirname(__file__), "..", "config", "pyp_config.toml")
    with open(path) as f:
        return toml.load(f)


def test_no_required_enum_has_a_valid_default():
    bad = []
    for tab_id, tab in _config()["tabs"].items():
        if not isinstance(tab, dict):
            continue
        for arg_id, arg in tab.items():
            if not isinstance(arg, dict) or arg.get("type") != "enum":
                continue
            if arg.get("required") and arg.get("default") in (arg.get("enum") or {}):
                bad.append(f"{tab_id}.{arg_id}")
    assert bad == []


def test_helix_toolbox_operation_defaults_to_impose_and_is_optional():
    arg = _config()["tabs"]["helix_toolbox"]["operation"]
    assert arg["default"] == "impose"
    assert not arg.get("required", False)
