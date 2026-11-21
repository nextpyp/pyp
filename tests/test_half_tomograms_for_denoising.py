import pytest

from pyp.system.project_params import check_half_tomograms_for_denoising


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"pt")
    return str(path)


def _session(**overrides):
    parameters = {
        "data_mode": "tomo",
        "micromon_block": "",
        "tomo_rec_generate_halves": False,
        "tomo_denoise_method": "isonet2",
        "tomo_denoise_isonet2_predict_model": "",
        "tomo_denoise_cryocare_model": "",
    }
    parameters.update(overrides)
    return parameters


def test_n2n_model_without_halves_fails(tmp_path):
    model = _touch(tmp_path / "isonet2-n2n_unet-medium_128_full_10A.pt")

    with pytest.raises(Exception, match="requires half-tomograms"):
        check_half_tomograms_for_denoising(_session(tomo_denoise_isonet2_predict_model=model))


def test_n2n_model_with_halves_passes(tmp_path):
    model = _touch(tmp_path / "isonet2-n2n_unet-medium_128_full_10A.pt")

    check_half_tomograms_for_denoising(
        _session(tomo_denoise_isonet2_predict_model=model, tomo_rec_generate_halves=True)
    )


def test_single_map_isonet2_model_needs_no_halves(tmp_path):
    model = _touch(tmp_path / "isonet_network_isonet2_unet-medium_96_full.pt")

    check_half_tomograms_for_denoising(_session(tomo_denoise_isonet2_predict_model=model))


def test_missing_model_is_skipped_by_denoising_so_no_check(tmp_path):
    # tomo_swarm skips denoising when the model file does not exist
    missing = str(tmp_path / "isonet2-n2n_missing.pt")

    check_half_tomograms_for_denoising(_session(tomo_denoise_isonet2_predict_model=missing))


def test_pre_processing_block_is_checked(tmp_path):
    model = _touch(tmp_path / "isonet2-n2n_unet-medium_128_full_10A.pt")

    with pytest.raises(Exception, match="requires half-tomograms"):
        check_half_tomograms_for_denoising(
            _session(micromon_block="tomo-preprocessing", tomo_denoise_isonet2_predict_model=model)
        )


def test_other_blocks_are_not_checked(tmp_path):
    # denoising blocks read half-tomograms from their parent block, not from this setting
    model = _touch(tmp_path / "isonet2-n2n_unet-medium_128_full_10A.pt")

    check_half_tomograms_for_denoising(
        _session(micromon_block="tomo-denoising-eval", tomo_denoise_isonet2_predict_model=model)
    )


def test_cryocare_without_halves_fails(tmp_path):
    model = _touch(tmp_path / "cryocare_model.tar.gz")

    with pytest.raises(Exception, match="cryoCARE"):
        check_half_tomograms_for_denoising(
            _session(tomo_denoise_method="cryocare", tomo_denoise_cryocare_model=model)
        )


def test_noise2map_without_halves_fails():
    with pytest.raises(Exception, match="Noise2Map"):
        check_half_tomograms_for_denoising(_session(tomo_denoise_method="noise2map"))


def test_methods_without_halves_pass():
    for method in ("none", "topaz", "easymode", "isonet"):
        check_half_tomograms_for_denoising(_session(tomo_denoise_method=method))


def test_single_particle_is_not_checked():
    check_half_tomograms_for_denoising(_session(data_mode="spr", tomo_denoise_method="noise2map"))
