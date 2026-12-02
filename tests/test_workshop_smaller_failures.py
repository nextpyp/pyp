"""Failures seen at the Stockholm 2026 workshop (research-bartesaghilab-10, 2026-12-02)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.detect import joint
from pyp.inout.image import core as image_core
from pyp.merge import half_tomograms_missing
from pyp.system import project_params


# half tomograms in a block downstream of pre-processing


def _halves(**overrides):
    parameters = {"tomo_rec_generate_halves": True, "micromon_block": "tomo-picking"}
    parameters.update(overrides)
    return parameters


def test_halves_missing_in_parent_need_the_tilt_series(tmp_path):
    (tmp_path / "mrc").mkdir()
    assert half_tomograms_missing("TS_01", _halves(), str(tmp_path))


def test_halves_present_need_nothing(tmp_path):
    (tmp_path / "mrc").mkdir()
    (tmp_path / "mrc" / "TS_01_half1.rec").write_bytes(b"rec")
    assert not half_tomograms_missing("TS_01", _halves(), str(tmp_path))


def test_halves_not_requested_or_merge_block(tmp_path):
    assert not half_tomograms_missing("TS_01", _halves(tomo_rec_generate_halves=False), str(tmp_path))
    assert not half_tomograms_missing("TS_01", _halves(micromon_block="tomo-merge"), str(tmp_path))


def test_image_size_of_missing_file_says_which_file(monkeypatch):
    monkeypatch.setattr(image_core, "get_imod_path", lambda: "/opt/IMOD")
    monkeypatch.setattr(
        image_core,
        "run_shell_command",
        lambda command, log_level=None: (
            "ERROR: iiOpen - Opening file TS_01.mrc (No such file or directory)\n"
            "ERROR: iiuOpen - Could not open 'TS_01.mrc'\n",
            "",
        ),
    )
    with pytest.raises(Exception, match=r"Cannot read the size of TS_01\.mrc: ERROR: iiOpen"):
        image_core.get_image_dimensions("TS_01.mrc")


# Particle picking (eval) model


def _eval(tmp_path, ref):
    parent = tmp_path / "tomo-particles-train"
    (parent / "train").mkdir(parents=True)
    parameters = {"data_parent": str(parent)}
    if ref is not None:
        parameters["detect_nn3d_ref"] = ref
    return parent, parameters


@pytest.mark.parametrize("ref", [None, "", "auto"])
def test_eval_without_model_takes_newest_training_run(tmp_path, ref):
    parent, parameters = _eval(tmp_path, ref)
    older = parent / "train" / "20261202_083238"
    older.mkdir()
    for name in ("model_1.pth", "model_best_contrastive.pth", "model_last.pth"):
        (older / name).write_bytes(b"pth")
    assert joint.resolve_tomo_eval_model(parameters) == str(older / "model_last.pth")


def test_eval_skips_a_training_run_stopped_before_saving(tmp_path):
    parent, parameters = _eval(tmp_path, "auto")
    older = parent / "train" / "20261202_083238"
    older.mkdir()
    (older / "model_last.pth").write_bytes(b"pth")
    (parent / "train" / "20261202_101600").mkdir()  # cancelled run, no model
    assert joint.resolve_tomo_eval_model(parameters) == str(older / "model_last.pth")


def test_eval_reads_models_kept_directly_in_train(tmp_path):
    parent, parameters = _eval(tmp_path, "auto")
    (parent / "train" / "model_last.pth").write_bytes(b"pth")
    assert joint.resolve_tomo_eval_model(parameters) == str(parent / "train" / "model_last.pth")


def test_eval_without_any_model_says_what_to_do(tmp_path):
    parent, parameters = _eval(tmp_path, "auto")
    (parent / "train" / "20261202_084223").mkdir()
    with pytest.raises(Exception, match="No trained model found .*Run the training to the end"):
        joint.check_tomo_eval_inputs(parameters)
    assert parameters["detect_nn3d_ref"] == "auto"


def test_eval_with_a_missing_model_file(tmp_path):
    _, parameters = _eval(tmp_path, str(tmp_path / "gone.pth"))
    with pytest.raises(Exception, match="Trained model not found"):
        joint.resolve_tomo_eval_model(parameters)


def test_eval_with_a_chosen_model(tmp_path):
    model = tmp_path / "20261201_052817_model_last.pth"
    model.write_bytes(b"pth")
    _, parameters = _eval(tmp_path, str(model))
    assert joint.resolve_tomo_eval_model(parameters) == str(model)


# importing particle coordinates


def _import(folder, block="tomo-picking"):
    key = "tomo_pick" if block == "tomo-picking" else "tomo_spk"
    return {
        "data_mode": "tomo",
        "micromon_block": block,
        f"{key}_method": "import",
        f"{key}_files": str(folder),
    }


def test_import_folder_for_other_tilt_series_stops_at_launch(tmp_path):
    for name in ("TS_01", "TS_43", "TS_45"):
        (tmp_path / f"{name}.spk").write_bytes(b"spk")
    with pytest.raises(Exception, match=r"no \.spk file for any of the 2 tilt-series .*TS_01\.spk"):
        project_params.check_imported_coordinates(_import(tmp_path), ["TS_045", "TS_050"])


def test_import_folder_without_spk_files(tmp_path):
    (tmp_path / "TS_01_000_0.0.tif").write_bytes(b"tif")
    with pytest.raises(Exception, match="It has no .spk files"):
        project_params.check_imported_coordinates(_import(tmp_path), ["TS_01"])


def test_import_folder_that_does_not_exist(tmp_path):
    with pytest.raises(Exception, match="does not exist"):
        project_params.check_imported_coordinates(_import(tmp_path / "gone"), ["TS_01"])


def test_import_with_some_files_launches(tmp_path):
    (tmp_path / "TS_01.spk").write_bytes(b"spk")
    project_params.check_imported_coordinates(_import(tmp_path), ["TS_01", "TS_43"])
    project_params.check_imported_coordinates(_import(tmp_path, "tomo-preprocessing"), ["TS_01"])


def test_import_check_ignores_inherited_method(tmp_path):
    parameters = _import(tmp_path / "gone", "tomo-preprocessing")
    parameters["micromon_block"] = "tomo-sva-refine"
    project_params.check_imported_coordinates(parameters, ["TS_01"])
    other = _import(tmp_path / "gone")
    other["tomo_pick_method"] = "auto"
    project_params.check_imported_coordinates(other, ["TS_01"])
