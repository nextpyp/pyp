"""Tomography Relion refinement / 3D classification refuse a missing reference at launch (issue 153)."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.relion import relion5

ROOT = Path(__file__).resolve().parents[1]


def _write_map(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"mrc")
    return path


def _block(tmp_path, name, block):
    folder = tmp_path / name
    folder.mkdir()
    (folder / ".pyp_config.toml").write_text(f'micromon_block = "{block}"\n', encoding="utf-8")
    return folder


def _params(parent, ref="auto", **extra):
    params = {
        "micromon_block": "tomo-relion-refinement",
        "data_mode": "tomo",
        "relion_gui_io_ref": ref,
        "data_parent": str(parent),
    }
    params.update(extra)
    return params


@pytest.fixture
def child(tmp_path, monkeypatch):
    folder = tmp_path / "tomo-relion-refinement-child"
    folder.mkdir()
    monkeypatch.chdir(folder)
    return folder


def test_auto_without_relion_upstream_is_refused(tmp_path, child):
    parent = _block(tmp_path, "tomo-stack-extract-abc", "tomo-stack-extract")
    with pytest.raises(FileNotFoundError, match="No reference map for Relion refinement: choose"):
        relion5.require_tomo_launch_reference(_params(parent), "Relion refinement")


def test_class3d_message_names_the_block(tmp_path, child):
    parent = _block(tmp_path, "tomo-stack-extract-abc", "tomo-stack-extract")
    params = _params(parent, micromon_block="tomo-relion-class3d")
    with pytest.raises(FileNotFoundError, match="Relion 3D classification"):
        relion5.require_tomo_launch_reference(params, "Relion 3D classification")


def test_auto_with_initial_model_upstream_resolves(tmp_path, child):
    parent = _block(tmp_path, "tomo-initial-refine-relion-abc", "tomo-initial-refine-relion")
    _write_map(parent / "relion/InitialReference/job001/run_it010_class001.mrc")
    last = _write_map(parent / "relion/InitialReference/job001/run_it020_class001.mrc")
    resolved = relion5.require_tomo_launch_reference(_params(parent), "Relion refinement")
    assert Path(resolved).resolve() == last.resolve()


def test_explicit_existing_reference_is_kept(tmp_path, child):
    parent = _block(tmp_path, "tomo-stack-extract-abc", "tomo-stack-extract")
    chosen = _write_map(tmp_path / "maps/chosen_r01_20.mrc")
    resolved = relion5.require_tomo_launch_reference(_params(parent, ref=str(chosen)), "Relion refinement")
    assert resolved == str(chosen)


def test_explicit_symlink_reference_is_kept(tmp_path, child):
    parent = _block(tmp_path, "tomo-stack-extract-abc", "tomo-stack-extract")
    target = _write_map(tmp_path / "relion/run_it020_class001.mrc")
    link = tmp_path / "maps/chosen_r01_20.mrc"
    link.parent.mkdir()
    link.symlink_to(target)
    resolved = relion5.require_tomo_launch_reference(_params(parent, ref=str(link)), "Relion refinement")
    assert resolved == str(link)


def test_explicit_missing_reference_is_refused(tmp_path, child):
    parent = _block(tmp_path, "tomo-stack-extract-abc", "tomo-stack-extract")
    missing = tmp_path / "maps/gone.mrc"
    with pytest.raises(FileNotFoundError, match="gone.mrc not found"):
        relion5.require_tomo_launch_reference(_params(parent, ref=str(missing)), "Relion refinement")


def test_continue_needs_no_reference(tmp_path, child, monkeypatch):
    parent = _block(tmp_path, "tomo-stack-extract-abc", "tomo-stack-extract")

    def unexpected(*args, **kwargs):
        raise AssertionError("Continue must not resolve a reference")

    monkeypatch.setattr(relion5, "_relion_reference_map", unexpected)
    params = _params(parent, **{relion5.RELION_CONTINUE_ARG: "Refine3D/job001/run_it005_optimiser.star"})
    assert relion5.require_tomo_launch_reference(params, "Relion refinement") is None


def test_launch_uses_the_check_for_both_tomo_blocks():
    source = (ROOT / "src/pyp_main.py").read_text(encoding="utf-8")
    assert 'require_tomo_launch_reference(parameters, "Relion refinement")' in source
    assert 'require_tomo_launch_reference(parameters, "Relion 3D classification")' in source
