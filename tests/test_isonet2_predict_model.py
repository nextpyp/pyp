import os

from pyp.detect.isonet_tools import resolve_isonet2_predict_model


def _touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(b"pt")
    return path


def test_auto_resolves_to_last_parent_checkpoint(tmp_path):
    parent = tmp_path / "train-block"
    epoch = _touch(str(parent / "train" / "isonet2" / "isonet_network_isonet2-n2n_unet-medium_96_epoch1_full.pt"))
    full = _touch(str(parent / "train" / "isonet2" / "isonet_network_isonet2-n2n_unet-medium_96_full.pt"))
    parameters = {
        "tomo_denoise_isonet2_predict_model": "auto",
        "data_parent": str(parent),
    }

    model = resolve_isonet2_predict_model(parameters, tmp_path / "eval-block")

    assert model == full
    assert model != epoch
    assert parameters["tomo_denoise_isonet2_predict_model"] == full
    assert "n2n_" in os.path.basename(model)


def test_explicit_checkpoint_is_used_as_given(tmp_path):
    checkpoint = _touch(str(tmp_path / "models" / "isonet_network_isonet2_unet-medium_96_full.pt"))
    parameters = {
        "tomo_denoise_isonet2_predict_model": checkpoint,
        "data_parent": str(tmp_path / "missing-parent"),
    }

    model = resolve_isonet2_predict_model(parameters, tmp_path / "eval-block")

    assert model == checkpoint
    assert "n2n_" not in os.path.basename(model)
