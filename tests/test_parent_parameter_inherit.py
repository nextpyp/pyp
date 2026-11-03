import os
import sys

import pytest
import toml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.streampyp.params import (
    ParamsConfig,
    inherit_unspecified_parent_parameters,
    parse_params_from_str,
)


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


def test_csp_wrapper_flag_is_not_replaced_by_parent():
    config = ParamsConfig.from_file(_pyp_config_path())
    parent = {
        "micromon_block": "sp-preprocessing",
        "csp_no_stacks": False,
        "movie_pattern": "parent.tif",
        "csp_refine_ctf": True,
    }
    parameters = {
        "micromon_block": "sp-coarse-refinement",
        "data_parent": "/proj/preprocess",
        "data_mode": "spr",
        "data_import": False,
        "data_set": "coarse",
        "csp_no_stacks": True,
        "movie_pattern": "child.tif",
        "csp_refine_ctf": False,
    }
    inherit_unspecified_parent_parameters(
        parameters,
        parent,
        {"micromon_block", "data_parent", "data_mode"},
        config,
    )
    assert parameters["csp_no_stacks"] is True
    assert parameters["csp_refine_ctf"] is False
    assert parameters["movie_pattern"] == "parent.tif"


def test_fine_refinement_keeps_csp_wrapper_flag():
    config = ParamsConfig.from_file(_pyp_config_path())
    parameters = {
        "micromon_block": "sp-fine-refinement",
        "data_parent": "/proj/coarse",
        "data_mode": "spr",
        "data_import": False,
        "csp_no_stacks": True,
    }
    parent = {"micromon_block": "sp-coarse-refinement", "csp_no_stacks": False}
    inherit_unspecified_parent_parameters(
        parameters, parent, {"micromon_block", "data_parent", "data_mode"}, config,
    )
    assert parameters["csp_no_stacks"] is True


def test_session_parent_does_not_inherit():
    config = ParamsConfig.from_file(_pyp_config_path())
    parameters = _picking_with_schema_defaults()
    parent = _parent()
    parent["micromon_block"] = "tomo-session"
    inherit_unspecified_parent_parameters(parameters, parent, _explicit(), config)
    assert parameters["tomo_ali_method"] == "imod_gold"


@pytest.mark.parametrize("resume", [True, False])
@pytest.mark.parametrize("local_iteration", [None, 3, 5])
@pytest.mark.parametrize("local_maxiter", [None, 5])
@pytest.mark.parametrize("parent_iteration", [4, 7])
def test_coarse_refinement_keeps_local_progress_and_last_iteration(
    resume, local_iteration, local_maxiter, parent_iteration
):
    config = ParamsConfig.from_file(_pyp_config_path())
    explicit = {
        "micromon_block": "tomo-new-coarse-refinement",
        "data_parent": "/proj/parent",
        "csp_tomo_coarse_resume": resume,
        "reconstruct_denoise_method": "noise2map",
    }
    if local_maxiter is not None:
        explicit["csp_tomo_coarse_maxiter"] = local_maxiter
        explicit["refine_maxiter"] = local_maxiter

    parameters = parse_params_from_str(config, toml.dumps(explicit))
    if local_iteration is not None:
        parameters["refine_iter"] = local_iteration

    parent = {
        **_parent(),
        "micromon_block": "tomo-new-coarse-refinement",
        "refine_iter": parent_iteration,
        "refine_maxiter": parent_iteration - 1,
        "csp_tomo_coarse_maxiter": parent_iteration - 1,
        "csp_tomo_coarse_resume": True,
        "reconstruct_denoise_method": "bm4d",
        "csp_tomo_coarse_refine_ctf": True,
        "metric_rhref": "6:5:4.5",
    }

    inherit_unspecified_parent_parameters(parameters, parent, set(explicit), config)

    expected = {
        "refine_iter": 2 if local_iteration is None else local_iteration,
        "refine_maxiter": 2 if local_maxiter is None else local_maxiter,
        "csp_tomo_coarse_maxiter": 2 if local_maxiter is None else local_maxiter,
        "csp_tomo_coarse_resume": resume,
        "reconstruct_denoise_method": "noise2map",
        "csp_tomo_coarse_refine_ctf": False,
        "metric_rhref": config.arg("metric_rhref").default_value(),
        "tomo_ali_method": "imod_patch",
    }
    assert {key: parameters[key] for key in expected} == expected


def test_reference_refinement_keeps_default_split_threads():
    """A Split, Threads value put back to 1 is omitted from the website file.

    That default must stay 1. The upstream picking block's thread count is not
    an edit of this block.
    """
    config = ParamsConfig.from_str("""
[blocks.tomo_reference_refine]
tabs = ["slurm"]
[tabs.slurm.tasks]
type = "int"
default = 1
""")
    explicit = {
        "micromon_block": "tomo-reference-refinement",
        "data_parent": "/proj/picking",
        "data_mode": "tomo",
    }
    parameters = parse_params_from_str(config, toml.dumps(explicit))
    inherit_unspecified_parent_parameters(
        parameters,
        {"micromon_block": "tomo-picking", "slurm_tasks": 11},
        set(explicit),
        config,
    )
    assert parameters["slurm_tasks"] == 1


def test_relion_extract_keeps_default_binning():
    """Image binning left at 1 is omitted from the website file.

    Particle extraction owns that control. The upstream value of 4 must not
    replace the default just because the website id is sp-relion-extract.
    """
    config = ParamsConfig.from_file(_pyp_config_path())
    explicit = {
        "micromon_block": "sp-relion-extract",
        "data_parent": "/proj/class-selection",
        "data_mode": "spr",
        "extract_box": 256,
    }
    parameters = parse_params_from_str(config, toml.dumps(explicit))
    parent = {
        "micromon_block": "sp-class-selection",
        "extract_bin": 4,
        "extract_box": 128,
        "movie_pattern": "parent.tif",
        "slurm_tasks": 7,
    }
    inherit_unspecified_parent_parameters(parameters, parent, set(explicit), config)
    assert parameters["extract_bin"] == 1
    assert parameters["extract_box"] == 256
    assert parameters["slurm_tasks"] == 1
    assert parameters["movie_pattern"] == "parent.tif"


def test_inheritance_respects_copy_to_new_block_outside_owned_tabs():
    config = ParamsConfig.from_str("""
[blocks.child]
tabs = ["child"]
[tabs.upstream.progress]
type = "int"
default = 2
copyToNewBlock = false
""")
    parameters = {
        "micromon_block": "child",
        "data_parent": "/proj/parent",
        "upstream_progress": 4,
    }
    inherit_unspecified_parent_parameters(
        parameters, {"upstream_progress": 7}, set(), config,
    )
    assert parameters["upstream_progress"] == 4
