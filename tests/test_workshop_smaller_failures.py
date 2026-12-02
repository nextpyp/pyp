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
