import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.streampyp.params import ParamsConfig, inherit_unspecified_parent_parameters


def _pyp_config_path():
    return os.path.join(os.path.dirname(__file__), "..", "config", "pyp_config.toml")


def _parent():
    return {
        "micromon_block": "tomo-merge",
        "data_mode": "tomo",
        "data_set": "tomo-merge",
        "tomo_ali_method": "imod_patch",
        "tomo_ali_patches_x": 10,
        "tomo_ali_patches_size_x": 512,
        "tomo_rec_binning": 4.0,
        "movie_pattern": "TILTSERIES_SCANORD[ANGLE]_*.eer",
        "movie_eer_frames": 50,
        "movie_save_averages": True,
        "ctf_max_res": 5.0,
        "movie_force": False,
        "ctf_force": False,
        "tomo_ali_force": False,
        "tomo_rec_force": False,
        "tomo_pick_method": "none",
        "tomo_pick_rad": 0.0,
        "slurm_tasks": 4,
    }


def _picking_with_schema_defaults():
    return {
        "micromon_block": "tomo-picking",
        "data_parent": "/proj/merge",
        "data_mode": "tomo",
        "data_import": False,
        "data_set": "tomo-picking",
        "tomo_pick_method": "auto",
        "tomo_pick_rad": 140.0,
        "tomo_ali_method": "imod_gold",
        "tomo_ali_patches_x": 1,
        "tomo_ali_patches_size_x": 0,
        "tomo_rec_binning": 8.0,
        "movie_pattern": "TILTSERIES_SCANORD_ANGLE.tif",
        "movie_eer_frames": 1,
        "movie_save_averages": False,
        "ctf_max_res": 3.5,
        "movie_force": True,
        "ctf_force": True,
        "tomo_ali_force": True,
        "tomo_rec_force": True,
        "slurm_tasks": 1,
    }


def _explicit():
    return {
        "micromon_block",
        "data_parent",
        "data_mode",
        "tomo_pick_method",
        "tomo_pick_rad",
    }


def test_picking_keeps_imported_alignment_and_reconstruction():
    config = ParamsConfig.from_file(_pyp_config_path())
    parameters = _picking_with_schema_defaults()
    inherit_unspecified_parent_parameters(parameters, _parent(), _explicit(), config)

    assert parameters["tomo_ali_method"] == "imod_patch"
    assert parameters["tomo_ali_patches_x"] == 10
    assert parameters["tomo_ali_patches_size_x"] == 512
    assert parameters["tomo_rec_binning"] == 4.0
    assert parameters["movie_pattern"] == "TILTSERIES_SCANORD[ANGLE]_*.eer"
    assert parameters["movie_eer_frames"] == 50
    assert parameters["movie_save_averages"] is True
    assert parameters["ctf_max_res"] == 5.0
    assert parameters["movie_force"] is False
    assert parameters["ctf_force"] is False
    assert parameters["tomo_ali_force"] is False
    assert parameters["tomo_rec_force"] is False
    assert parameters["tomo_pick_method"] == "auto"
    assert parameters["tomo_pick_rad"] == 140.0
    assert parameters["slurm_tasks"] == 1
    assert parameters["micromon_block"] == "tomo-picking"
    assert parameters["data_parent"] == "/proj/merge"
    assert parameters["data_set"] == "tomo-picking"


def test_explicit_alignment_override_is_kept():
    config = ParamsConfig.from_file(_pyp_config_path())
    parameters = _picking_with_schema_defaults()
    parameters["tomo_ali_method"] = "aretomo"
    explicit = _explicit() | {"tomo_ali_method"}
    inherit_unspecified_parent_parameters(parameters, _parent(), explicit, config)
    assert parameters["tomo_ali_method"] == "aretomo"
    assert parameters["tomo_rec_binning"] == 4.0


def test_import_block_does_not_inherit():
    config = ParamsConfig.from_file(_pyp_config_path())
    parameters = _picking_with_schema_defaults()
    parameters["data_import"] = True
    parameters["micromon_block"] = "tomo-merge"
    inherit_unspecified_parent_parameters(parameters, _parent(), _explicit(), config)
    assert parameters["tomo_ali_method"] == "imod_gold"
    assert parameters["tomo_rec_binning"] == 8.0


def test_session_parent_does_not_inherit():
    config = ParamsConfig.from_file(_pyp_config_path())
    parameters = _picking_with_schema_defaults()
    parent = _parent()
    parent["micromon_block"] = "tomo-session"
    inherit_unspecified_parent_parameters(parameters, parent, _explicit(), config)
    assert parameters["tomo_ali_method"] == "imod_gold"
