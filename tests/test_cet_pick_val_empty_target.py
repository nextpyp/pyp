import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "external", "cet_pick"))

from cet_pick.datasets import tomo_moco


def _opt(image_path, coord_path, use_masking=False):
    return SimpleNamespace(
        data_dir="",
        val_img_txt=image_path,
        val_coord_txt=coord_path,
        train_img_txt=image_path,
        train_coord_txt=coord_path,
        patch_size=64,
        patch_height=7,
        down_ratio=2,
        hm_down_ratio=2,
        order="xyz",
        compress=False,
        gauss=0,
        use_masking=use_masking,
        segmentation_dir="/segmentations",
        mask_radius=10,
        mask_segmentation=False,
        impute_tomograms=False,
        bbox=16,
        hm_fullres=False,
        fiber=False,
        pn=False,
        equal_tomogram_sampling=False,
    )


def _write_tables(tmp_path, coords):
    images = tmp_path / "images.txt"
    labels = tmp_path / "coords.txt"
    images.write_text(
        "image_name\trec_path\n"
        "labeled\t/data/labeled.rec\n"
        "unlabeled\t/data/unlabeled.rec\n",
        encoding="utf-8",
    )
    lines = ["image_name\tx_coord\ty_coord\tz_coord"]
    lines.extend(f"{name}\t{x}\t{y}\t{z}" for name, x, y, z in coords)
    labels.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(images), str(labels)


def _install_volumes(monkeypatch, segmentation=None):
    shape = (16, 64, 64)
    tomos = {
        "labeled": np.zeros(shape, dtype=np.float32),
        "unlabeled": np.zeros(shape, dtype=np.float32),
    }
    segs = {
        "labeled": np.zeros(shape, dtype=np.float32) if segmentation is None else segmentation,
        "unlabeled": np.zeros(shape, dtype=np.float32),
    }

    def load_tomos_from_list(names, paths, **kwargs):
        source = segs if any(str(path).endswith("_seg.rec") for path in paths) else tomos
        return {name: source[name] for name in names}

    monkeypatch.setattr(tomo_moco, "load_tomos_from_list", load_tomos_from_list)


def test_validation_skips_tomogram_with_no_labels(tmp_path, monkeypatch):
    _install_volumes(monkeypatch)
    image_path, coord_path = _write_tables(tmp_path, [("labeled", 32, 32, 8)])

    dataset = tomo_moco.TOMOMoco(_opt(image_path, coord_path), "val")

    assert dataset.names == ["labeled"]
    assert len(dataset) == 1
    assert np.any(dataset.hms[0] == 1)


def test_training_keeps_unlabeled_tomogram_out_of_the_sample_list(tmp_path, monkeypatch):
    _install_volumes(monkeypatch)
    image_path, coord_path = _write_tables(tmp_path, [("labeled", 32, 32, 8)])

    dataset = tomo_moco.TOMOMoco(_opt(image_path, coord_path), "train")

    assert dataset.names == ["labeled", "unlabeled"]
    assert len(dataset) == 1
    assert int(dataset.all_anns[0][-1]) == 0


def test_validation_skips_only_the_tomogram_the_mask_empties(tmp_path, monkeypatch):
    segmentation = np.zeros((16, 64, 64), dtype=np.float32)
    segmentation[8, 28:36, 28:36] = 1
    _install_volumes(monkeypatch, segmentation=segmentation)
    image_path, coord_path = _write_tables(
        tmp_path,
        [("labeled", 32, 32, 6), ("unlabeled", 8, 8, 2)],
    )

    dataset = tomo_moco.TOMOMoco(_opt(image_path, coord_path, use_masking=True), "val")

    assert dataset.names == ["labeled"]
    assert np.any(dataset.hms[0] == 1)


def test_validation_raises_when_the_mask_removes_every_label(tmp_path, monkeypatch):
    _install_volumes(monkeypatch)
    image_path, coord_path = _write_tables(
        tmp_path,
        [("labeled", 32, 32, 8), ("unlabeled", 10, 10, 4)],
    )

    with pytest.raises(ValueError, match="empty target heatmap"):
        tomo_moco.TOMOMoco(_opt(image_path, coord_path, use_masking=True), "val")
