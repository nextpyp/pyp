import pytest

from pyp.detect import joint


@pytest.fixture
def parent_train(tmp_path):
    train = tmp_path / "parent block" / "train"
    train.mkdir(parents=True)
    return train


def test_training_auto_uses_parent_patches_and_coordinates(parent_train, tmp_path, monkeypatch):
    for filename in ("3d_patch_info_train.npz", "interactive_info_parquet.gzip"):
        (parent_train / filename).touch()
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    args = {
        "data_parent": str(parent_train.parent),
        "detect_milo_read_patches": "auto",
        "detect_milo_patch_coordinates": "auto",
        "detect_milo_use_iterative": True,
    }

    joint._resolve_milo_auto_inputs(args)

    assert args["detect_milo_read_patches"] == str(parent_train / "3d_patch_info_train.npz")
    assert args["detect_milo_patch_coordinates"] == str(parent_train / "interactive_info_parquet.gzip")


def test_eval_auto_selects_highest_numeric_checkpoint(parent_train):
    for filename in ("model_9.pth", "model_10.pth", "model_100.pth", "model_last.pth", "other_999.pth"):
        (parent_train / filename).touch()
    (parent_train / "model_1000.pth").mkdir()
    dated = parent_train / "20261123_120000"
    dated.mkdir()
    (dated / "model_999.pth").touch()
    args = {"data_parent": str(parent_train.parent), "detect_milo_model": "auto"}

    joint._resolve_milo_auto_inputs(args, include_model=True)

    assert args["detect_milo_model"] == str(parent_train / "model_100.pth")


def test_eval_auto_preserves_dated_training_folder_support(parent_train):
    older = parent_train / "20261122_120000"
    older.mkdir()
    (older / "model_999.pth").touch()
    latest = parent_train / "20261123_120000"
    latest.mkdir()
    (latest / "model_9.pth").touch()
    (latest / "model_10.pth").touch()
    args = {"data_parent": str(parent_train.parent), "detect_milo_model": "auto"}

    joint._resolve_milo_auto_inputs(args, include_model=True)

    assert args["detect_milo_model"] == str(latest / "model_10.pth")


def test_explicit_paths_are_preserved_without_a_parent():
    args = {
        "detect_milo_read_patches": "/custom/patches.npz",
        "detect_milo_patch_coordinates": "/custom/coordinates.gzip",
        "detect_milo_model": "/custom/model_5.pth",
        "detect_milo_use_iterative": True,
    }
    original = args.copy()

    joint._resolve_milo_auto_inputs(args, include_model=True)

    assert args == original


def test_unused_iterative_coordinates_do_not_require_parent_outputs():
    args = {"detect_milo_patch_coordinates": "auto", "detect_milo_use_iterative": False}
    joint._resolve_milo_auto_inputs(args)
    assert args["detect_milo_patch_coordinates"] == "auto"


@pytest.mark.parametrize("key, filename, include_model", [
    ("detect_milo_read_patches", "3d_patch_info_train.npz", False),
    ("detect_milo_patch_coordinates", "interactive_info_parquet.gzip", False),
    ("detect_milo_model", "model_<number>.pth", True),
])
def test_missing_auto_outputs_give_a_useful_error(parent_train, key, filename, include_model):
    args = {"data_parent": str(parent_train.parent), key: "auto", "detect_milo_use_iterative": True}
    with pytest.raises(FileNotFoundError) as error:
        joint._resolve_milo_auto_inputs(args, include_model=include_model)
    assert key in str(error.value)
    assert filename in str(error.value)
    assert str(parent_train) in str(error.value)


def test_auto_requires_a_parent_block():
    with pytest.raises(ValueError, match="parent block"):
        joint._resolve_milo_auto_inputs({"detect_milo_read_patches": "auto"})


@pytest.mark.parametrize("entrypoint", [joint.milotrain, joint.miloeval])
def test_entrypoints_resolve_auto_before_preparing_inputs(monkeypatch, entrypoint):
    class Resolved(Exception):
        pass

    def resolve(args, *, include_model=False):
        assert include_model == (entrypoint is joint.miloeval)
        raise Resolved

    monkeypatch.setattr(joint, "_resolve_milo_auto_inputs", resolve)
    with pytest.raises(Resolved):
        entrypoint({})
