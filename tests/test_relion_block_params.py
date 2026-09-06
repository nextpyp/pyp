import argparse
import os
import sys

import toml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.relion import relion5
from pyp.streampyp.params import ParamsConfig, parse_params_from_str
from pyp.system.project_params import parse_from_groups


def _pyp_config_path():
    return os.path.join(os.path.dirname(__file__), "..", "config", "pyp_config.toml")


def test_parse_from_groups_keeps_file_value_130():
    groups = {
        "_help": "h",
        "relion_initial_optimize": {
            "_name": "Optimization",
            "_description": "opt",
            "particle_diameter": {
                "name": "Mask diameter",
                "description": "d",
                "type": "float",
                "default": 200,
            },
        },
    }
    my = {"relion_initial_optimize_particle_diameter": 130.0}
    parser = parse_from_groups(groups, my)
    ns = parser.parse_args([], namespace=argparse.Namespace(**my))
    assert ns.relion_initial_optimize_particle_diameter == 130.0


def test_initial_model_load_does_not_inject_other_diameter_keys():
    config = ParamsConfig.from_file(_pyp_config_path())
    params = parse_params_from_str(
        config,
        "\n".join(
            [
                'micromon_block = "tomo_initial_refine_relion"',
                "relion_initial_optimize_particle_diameter = 130.0",
                "",
            ]
        ),
    )
    assert params["relion_initial_optimize_particle_diameter"] == 130.0
    assert "relion_gui_optim_particle_diameter" not in params
    assert "relion_classify_optimize_particle_diameter" not in params


def test_class2d_and_refine_defaults_when_no_parent():
    class2d = {"micromon_block": "spr_class_refine"}
    refine = {"micromon_block": "tomo_relion_refine"}
    assert relion5.relion_schema_default(class2d, "--particle_diameter") == 100
    assert relion5.relion_schema_default(refine, "--particle_diameter") == 200


def test_initial_model_cli_contains_particle_diameter_130():
    params = {
        "micromon_block": "tomo-initial-refine-relion",
        "relion_initial_optimize_particle_diameter": 130.0,
        "relion_initial_optimize_iter": 200,
        "relion_initial_optimize_k": 1,
        "relion_initial_optimize_tau2_fudge": 4,
        "relion_initial_optimize_sym": "C1",
        "relion_initial_optimize_run_c1": True,
        "relion_initial_ctf_ctf": True,
        "relion_initial_optimize_flatten_solvent": True,
        "relion_initial_compute_pool": 3,
        "slurm_relion_j": 1,
    }
    schema = relion5.relion_flags_from_schema(params)
    assert "--particle_diameter 130" in schema
    assert "--particle_diameter 200" not in schema
    command = relion5._initial_refine_relion_command(params, spa=False)
    assert "--particle_diameter 130" in command
    assert "--particle_diameter 200" not in command
    assert "--grad" in command
    assert "--denovo_3dref" in command


def test_tomo_initial_model_cli_passes_form_symmetry():
    params = {
        "micromon_block": "tomo-initial-refine-relion",
        "relion_initial_optimize_particle_diameter": 130.0,
        "relion_initial_optimize_iter": 200,
        "relion_initial_optimize_k": 1,
        "relion_initial_optimize_tau2_fudge": 4,
        "relion_initial_optimize_sym": "D7",
        "relion_initial_optimize_run_c1": True,
        "relion_initial_ctf_ctf": True,
        "relion_initial_optimize_flatten_solvent": True,
        "relion_initial_compute_pool": 3,
        "slurm_relion_j": 1,
    }
    command = relion5._initial_refine_relion_command(params, spa=False)
    assert "--sym D7" in command


def test_inherit_unset_child_takes_parent_130(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / ".pyp_config.toml").write_text(
        'micromon_block = "tomo-initial-refine-relion"\n'
        "relion_initial_optimize_particle_diameter = 130.0\n"
    )
    monkeypatch.setattr(
        "pyp.system.project_params.iter_data_ancestor_roots",
        lambda *a, **k: [str(parent)],
    )
    child = {"micromon_block": "tomo-relion-class3d"}
    relion5.inherit_upstream_relion_gui_params(child)
    assert child["relion_gui_optim_particle_diameter"] == 130.0


def test_inherit_child_override_150_kept(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / ".pyp_config.toml").write_text(
        'micromon_block = "tomo-initial-refine-relion"\n'
        "relion_initial_optimize_particle_diameter = 130.0\n"
    )
    monkeypatch.setattr(
        "pyp.system.project_params.iter_data_ancestor_roots",
        lambda *a, **k: [str(parent)],
    )
    child = {
        "micromon_block": "tomo-relion-class3d",
        "relion_gui_optim_particle_diameter": 150.0,
    }
    relion5.inherit_upstream_relion_gui_params(child)
    assert child["relion_gui_optim_particle_diameter"] == 150.0


def test_inherit_skips_parent_schema_default(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / ".pyp_config.toml").write_text(
        'micromon_block = "tomo-initial-refine-relion"\n'
        "relion_initial_optimize_particle_diameter = 200\n"
    )
    monkeypatch.setattr(
        "pyp.system.project_params.iter_data_ancestor_roots",
        lambda *a, **k: [str(parent)],
    )
    child = {"micromon_block": "spr_class_refine"}
    relion5.inherit_upstream_relion_gui_params(child)
    assert "relion_classify_optimize_particle_diameter" not in child


def test_relion_block_tabs_unchanged():
    specs = toml.load(_pyp_config_path())
    blocks = specs["blocks"]
    assert blocks["spr_initial_refine_relion"]["tabs"] == [
        "relion_initial_ctf",
        "relion_initial_optimize",
        "relion_initial_compute",
        "slurm",
    ]
    assert blocks["tomo_initial_refine_relion"]["tabs"] == [
        "relion_initial_ctf",
        "relion_initial_optimize",
        "relion_initial_compute",
        "slurm",
    ]
    assert blocks["spr_relion_refine"]["tabs"] == [
        "relion_gui_io",
        "relion_gui_ref",
        "relion_gui_ctf",
        "relion_gui_optim",
        "relion_gui_autosampling",
        "relion_gui_helix",
        "relion_gui_compute",
        "slurm",
    ]
    assert blocks["spr_relion_class3d"]["tabs"] == [
        "relion_gui_io",
        "relion_gui_ref",
        "relion_gui_ctf",
        "relion_gui_optim",
        "relion_gui_sampling",
        "relion_gui_helix",
        "relion_gui_compute",
        "slurm",
    ]
    assert blocks["spr_class_refine"]["tabs"] == [
        "extract",
        "relion_classify_ctf",
        "relion_classify_optimize",
        "relion_classify_sampling",
        "relion_classify_helix",
        "relion_gui_compute",
        "slurm",
    ]
    tabs = specs["tabs"]
    assert tabs["relion_classify_optimize"]["particle_diameter"]["default"] == 100
    assert tabs["relion_initial_optimize"]["particle_diameter"]["default"] == 200
    assert tabs["relion_gui_optim"]["particle_diameter"]["default"] == 200
    assert tabs["relion_initial_optimize"]["sigma_tilt"]["visible"] == [
        "tomo_initial_refine_relion"
    ]
    assert tabs["relion_classify_optimize"]["blush"]["hidden"] is True
    initial_sampling = tabs["relion_gui_autosampling"]["healpix_order"]
    interval = tabs["relion_gui_sampling"]["healpix_order"]
    assert initial_sampling["type"] == "enum"
    assert initial_sampling["enum"] == interval["enum"]
    assert initial_sampling["default"] == "7_5"
    assert list(initial_sampling["enum"].values()) == [
        "0.1", "0.2", "0.5", "0.9", "1.8", "3.7", "7.5", "15", "30"
    ]
