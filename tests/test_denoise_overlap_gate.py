import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pyp.align  # noqa: F401  loads pyp_main through its existing import cycle; importing pyp_main first fails
from pyp_main import denoising_can_overlap_detection, prepare_denoise_segment_dir

NAME = "TS_01"


@pytest.fixture
def models(tmp_path):
    isonet2 = tmp_path / "isonet2-n2n_unet-medium_128_full_10A.pt"
    membrain = tmp_path / "MemBrain_seg_v10_alpha.ckpt"
    isonet2.write_bytes(b"pt")
    membrain.write_bytes(b"ckpt")
    return str(isonet2), str(membrain)


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    work = tmp_path / "scratch"
    work.mkdir()
    monkeypatch.chdir(work)
    return work


def _session(models, **overrides):
    isonet2, membrain = models
    parameters = {
        "micromon_block": "",
        "tomo_denoise_method": "isonet2",
        "tomo_denoise_isonet2_predict_model": isonet2,
        "tomo_mem_method": "membrain",
        "tomo_mem_model": membrain,
        "tomo_spk_method": "none",
    }
    parameters.update(overrides)
    return parameters


def test_session_with_isonet2_and_membrain_overlaps(models, scratch):
    assert denoising_can_overlap_detection(NAME, _session(models)) == (True, "")


def test_nothing_to_do_does_not_overlap(models, scratch):
    (scratch / f"{NAME}_den.rec").write_bytes(b"")
    (scratch / f"{NAME}_seg.rec").write_bytes(b"")
    assert denoising_can_overlap_detection(NAME, _session(models)) == (False, "")


def test_missing_models_mean_nothing_to_do(models, scratch):
    parameters = _session(models, tomo_denoise_isonet2_predict_model="/missing.pt", tomo_mem_model="/missing.ckpt")
    assert denoising_can_overlap_detection(NAME, parameters) == (False, "")


def test_gpu_picker_runs_sequentially(models, scratch):
    overlap, reason = denoising_can_overlap_detection(NAME, _session(models, tomo_spk_method="pyp-eval"))
    assert not overlap and "GPU" in reason


@pytest.mark.parametrize("method", ["topaz", "noise2map", "easymode"])
def test_unsupported_denoisers_run_sequentially(models, scratch, method):
    overlap, reason = denoising_can_overlap_detection(NAME, _session(models, tomo_denoise_method=method))
    assert not overlap and method in reason


def test_unsupported_segmentation_runs_sequentially(models, scratch):
    overlap, reason = denoising_can_overlap_detection(NAME, _session(models, tomo_mem_method="tardis"))
    assert not overlap and "tardis" in reason


def test_only_segmentation_pending_with_other_denoiser_overlaps(models, scratch):
    # denoising already done, so its method doesn't matter
    (scratch / f"{NAME}_den.rec").write_bytes(b"")
    assert denoising_can_overlap_detection(NAME, _session(models, tomo_denoise_method="topaz")) == (True, "")


def test_branch_folder_links_only_existing_inputs(scratch):
    for suffix in (".rec", "_half1.rec", "_half2.rec", ".pkl"):
        (scratch / f"{NAME}{suffix}").write_bytes(b"data")
    (scratch / f"{NAME}.webp").write_bytes(b"preview")  # an output: must not be linked

    branch = prepare_denoise_segment_dir(NAME, scratch)

    linked = sorted(p.name for p in branch.iterdir())
    assert linked == sorted(f"{NAME}{s}" for s in (".rec", "_half1.rec", "_half2.rec", ".pkl"))
    assert all((branch / name).is_symlink() for name in linked)

    # a second call starts clean
    (branch / "leftover.png").write_bytes(b"")
    branch = prepare_denoise_segment_dir(NAME, scratch)
    assert not (branch / "leftover.png").exists()
