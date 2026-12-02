"""The segmentation parameters accept a segmentation block, its mrc/ folder, or auto."""

from pathlib import Path

import pytest

from pyp.extract import tomo_extract
from pyp.system import project_params


def _write_config(path, values):
    lines = []
    for key, value in values.items():
        if isinstance(value, bool):
            lines.append(f"{key} = {'true' if value else 'false'}")
        elif isinstance(value, str):
            lines.append(f"{key} = '{value}'")
        else:
            lines.append(f"{key} = {value}")
    Path(path).write_text("\n".join(lines) + "\n")


def _block(root, name, values=None, segmentations=False):
    block = root / name
    (block / "mrc").mkdir(parents=True)
    if segmentations:
        (block / "mrc" / "TS_01_seg.rec").write_bytes(b"")
    _write_config(block / ".pyp_config.toml", values or {})
    return block


def test_mrc_folder_is_used_as_is(tmp_path):
    seg = _block(tmp_path, "seg", segmentations=True)
    params = {"detect_milo_segmentation_dir": str(seg / "mrc")}
    assert project_params.resolve_segmentation_folder(params, "detect_milo_segmentation_dir") == str(seg / "mrc")


def test_block_folder_resolves_to_its_mrc(tmp_path):
    seg = _block(tmp_path, "seg", segmentations=True)
    params = {"detect_milo_segmentation_dir": str(seg)}
    assert project_params.resolve_segmentation_folder(params, "detect_milo_segmentation_dir") == str(seg / "mrc")


def test_folder_without_segmentations_names_both_places(tmp_path):
    empty = _block(tmp_path, "pre")
    params = {"detect_nn3d_segmentation_dir": str(empty)}
    with pytest.raises(ValueError, match=r"No segmentations \(\*_seg\.rec\) found in .*pre"):
        project_params.resolve_segmentation_folder(params, "detect_nn3d_segmentation_dir")


def test_auto_uses_another_segmentation_key_of_the_same_block(tmp_path):
    seg = _block(tmp_path, "seg", segmentations=True)
    params = {
        "detect_milo_segmentation_dir": str(seg),
        "detect_milo_segmentation_path": "auto",
    }
    assert project_params.resolve_segmentation_folder(params, "detect_milo_segmentation_path") == str(seg / "mrc")


def test_auto_inherits_the_segmentation_chosen_upstream(tmp_path):
    # sibling segmentation block, as in the surface MiLoPYP tutorial
    pre1 = _block(tmp_path, "pre1")
    seg = _block(tmp_path, "seg", {"data_parent": str(pre1)}, segmentations=True)
    pre2 = _block(tmp_path, "pre2")
    train = _block(tmp_path, "milo_train", {"data_parent": str(pre2), "detect_milo_segmentation_dir": str(seg)})
    evaluate = _block(tmp_path, "milo_eval", {"data_parent": str(train), "detect_milo_segmentation_dir": "auto"})
    particles = {"data_parent": str(evaluate), "detect_nn3d_segmentation_dir": "auto"}
    resolved = project_params.resolve_segmentation_folder(particles, "detect_nn3d_segmentation_dir")
    assert Path(resolved) == seg / "mrc"


def test_auto_finds_a_segmentation_block_upstream(tmp_path):
    seg = _block(tmp_path, "seg", segmentations=True)
    params = {"data_parent": str(seg), "detect_nn3d_segmentation_path": "auto"}
    resolved = project_params.resolve_segmentation_folder(params, "detect_nn3d_segmentation_path")
    assert Path(resolved) == seg / "mrc"


def test_auto_without_segmentation_upstream_says_what_to_do(tmp_path):
    pre = _block(tmp_path, "pre")
    params = {"data_parent": str(pre), "detect_nn3d_segmentation_dir": "auto"}
    with pytest.raises(ValueError, match="Choose the segmentation block"):
        project_params.resolve_segmentation_folder(params, "detect_nn3d_segmentation_dir")


def test_auto_survives_a_parent_loop(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    _block(tmp_path, "a", {"data_parent": str(b)})
    _block(tmp_path, "b", {"data_parent": str(a)})
    params = {"data_parent": str(a), "detect_nn3d_segmentation_dir": "auto"}
    with pytest.raises(ValueError):
        project_params.resolve_segmentation_folder(params, "detect_nn3d_segmentation_dir")


def test_orientation_policy_resolves_auto_from_the_picking_block(tmp_path):
    seg = _block(tmp_path, "seg", segmentations=True)
    pick = _block(tmp_path, "eval", {
        "micromon_block": "tomo-particles-eval",
        "data_parent": str(seg),
        "detect_nn3d_normals": "surface",
        "detect_nn3d_segmentation_path": "auto",
        "detect_nn3d_use_vector_normals": False,
        "detect_nn3d_rand": True,
        "detect_nn3d_rad": 100,
    })
    params = {
        "micromon_block": "tomo-subvol-extract",
        "data_parent": str(pick),
        "tomo_pick_normals": "none",
        "tomo_spk_rad": 100,
        "tomo_pick_rad": 0,
    }
    policy = tomo_extract.resolve_initial_orientation(params)
    assert policy.mode == "surface"
    assert Path(policy.segmentation_path) == seg / "mrc"
