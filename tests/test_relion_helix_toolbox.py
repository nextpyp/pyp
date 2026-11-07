import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.relion import relion5


def _binary(parameters):
    return os.path.join(relion5.get_relion_path(parameters), "relion_helix_toolbox")


def _impose(**overrides):
    parameters = {
        "helix_toolbox_operation": "impose",
        "helix_toolbox_rise": 1.408,
        "helix_toolbox_twist": 22.03,
        "helix_toolbox_cyl_outer_diameter": 200,
        "helix_toolbox_angpix": -1,
        "helix_toolbox_cyl_inner_diameter": -1,
        "helix_toolbox_z_percentage": 0.3,
        "helix_toolbox_sphere_percentage": 0.9,
        "helix_toolbox_width": 5,
    }
    parameters.update(overrides)
    return parameters


def _search(**overrides):
    parameters = {
        "helix_toolbox_operation": "search",
        "helix_toolbox_rise_min": 1.3,
        "helix_toolbox_rise_max": 1.5,
        "helix_toolbox_twist_min": 20,
        "helix_toolbox_twist_max": 24,
        "helix_toolbox_cyl_outer_diameter": 200,
        "helix_toolbox_angpix": -1,
        "helix_toolbox_cyl_inner_diameter": -1,
        "helix_toolbox_z_percentage": 0.3,
        "helix_toolbox_rise_inistep": -1,
        "helix_toolbox_twist_inistep": -1,
        "helix_toolbox_verb": False,
    }
    parameters.update(overrides)
    return parameters


def test_impose_omits_relion_defaults():
    parameters = _impose()
    argv = relion5.helix_toolbox_argv(parameters, "in.mrc", "out.mrc")
    assert argv == [
        _binary(parameters),
        "--impose",
        "--i",
        "in.mrc",
        "--o",
        "out.mrc",
        "--cyl_outer_diameter",
        "200",
        "--rise",
        "1.408",
        "--twist",
        "22.03",
    ]
    for excluded in (
        "--angpix",
        "--cyl_inner_diameter",
        "--z_percentage",
        "--sphere_percentage",
        "--width",
        "--search",
        "--verb",
    ):
        assert excluded not in argv


def test_impose_includes_changed_flags():
    parameters = _impose(
        helix_toolbox_angpix=1.126,
        helix_toolbox_cyl_inner_diameter=20,
        helix_toolbox_z_percentage=0.4,
        helix_toolbox_sphere_percentage=0.8,
        helix_toolbox_width=8,
    )
    argv = relion5.helix_toolbox_argv(parameters, "in.mrc", "out.mrc")
    assert argv == [
        _binary(parameters),
        "--impose",
        "--i",
        "in.mrc",
        "--o",
        "out.mrc",
        "--cyl_outer_diameter",
        "200",
        "--angpix",
        "1.126",
        "--cyl_inner_diameter",
        "20",
        "--z_percentage",
        "0.4",
        "--rise",
        "1.408",
        "--twist",
        "22.03",
        "--sphere_percentage",
        "0.8",
        "--width",
        "8",
    ]


def test_search_omits_defaults_and_output():
    parameters = _search()
    argv = relion5.helix_toolbox_argv(parameters, "in.mrc")
    assert argv == [
        _binary(parameters),
        "--search",
        "--i",
        "in.mrc",
        "--cyl_outer_diameter",
        "200",
        "--rise_min",
        "1.3",
        "--rise_max",
        "1.5",
        "--twist_min",
        "20",
        "--twist_max",
        "24",
    ]
    for excluded in ("--o", "--rise_inistep", "--twist_inistep", "--verb", "--angpix", "--impose"):
        assert excluded not in argv


def test_search_includes_step_and_verbose():
    parameters = _search(
        helix_toolbox_rise_inistep=0.01,
        helix_toolbox_twist_inistep=0.5,
        helix_toolbox_verb=True,
    )
    argv = relion5.helix_toolbox_argv(parameters, "in.mrc")
    assert argv[-5:] == [
        "--rise_inistep",
        "0.01",
        "--twist_inistep",
        "0.5",
        "--verb",
    ]


def test_required_diameter_and_symmetry():
    with pytest.raises(ValueError, match="cyl_outer_diameter"):
        relion5.helix_toolbox_argv(_impose(helix_toolbox_cyl_outer_diameter=""), "in.mrc", "out.mrc")
    with pytest.raises(ValueError, match="helix_toolbox_rise"):
        relion5.helix_toolbox_argv(_impose(helix_toolbox_rise=None), "in.mrc", "out.mrc")
    with pytest.raises(ValueError, match="output path"):
        relion5.helix_toolbox_argv(_impose(), "in.mrc")
    with pytest.raises(ValueError, match="impose or search"):
        relion5.helix_toolbox_argv(_impose(helix_toolbox_operation="cylinder"), "in.mrc", "out.mrc")


def test_parse_search_stdout():
    text = " Done! Refined helical rise = 1.42 Angstroms, twist = 22.1 degrees.\n"
    assert relion5.parse_helix_toolbox_search(text) == (1.42, 22.1)
    assert relion5.parse_helix_toolbox_search("no result") is None


def test_helix_toolbox_skips_parent_file_links():
    import pyp_main

    assert pyp_main.job_skips_parent_file_links("sp-helix-toolbox", "spr_helix_toolbox") is True
    assert pyp_main.block_skips_parent_file_links("spr_helix_toolbox") is True
