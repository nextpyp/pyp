import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.relion import relion5


def _write_iteration(folder, iteration, complete=True):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"run_it{iteration:03d}"
    optimiser = folder / f"{stem}_optimiser.star"
    optimiser.write_text("data_optimiser\n", encoding="utf-8")
    if complete:
        for suffix in ("_data.star", "_model.star", "_sampling.star"):
            (folder / f"{stem}{suffix}").write_text("data_\n", encoding="utf-8")
    return optimiser


def test_empty_continue_leaves_command_unchanged():
    command = (
        "relion_refine_mpi --o Refine3D/job001/run --i particles.star "
        "--ref ref.mrc --gpu --pipeline_control Refine3D/job001/"
    )
    assert relion5.relion_continue_requested({}) is False
    assert relion5.prepare_relion_continue({}, "Refine3D/job001") is None
    assert relion5.with_relion_continue(command, None) == command


def test_continue_rewrites_refine_command_and_drops_later_files(tmp_path, monkeypatch):
    relion = tmp_path / "relion"
    job = relion / "Refine3D" / "job001"
    chosen = _write_iteration(job, 3)
    _write_iteration(job, 4)
    (job / "run_it004_class001.mrc").write_bytes(b"mrc")
    (job / "run_half1_class001_unfil.mrc").write_bytes(b"keep")
    monkeypatch.chdir(relion)

    command = (
        "relion_refine_mpi --o Refine3D/job001/run --i particles.star "
        "--ref ref.mrc --ios tomo.star --gpu --pipeline_control Refine3D/job001/"
    )
    params = {relion5.RELION_CONTINUE_ARG: str(chosen)}
    optimiser = relion5.prepare_relion_continue(params, "Refine3D/job001")
    rewritten = relion5.with_relion_continue(command, optimiser)

    assert "--continue" in rewritten
    assert "Refine3D/job001/run_it003_optimiser.star" in rewritten
    assert "--o Refine3D/job001/run" in rewritten
    assert "--gpu" in rewritten
    assert "--i " not in rewritten
    assert "--ref " not in rewritten
    assert "--ios " not in rewritten
    assert chosen.is_file()
    assert not (job / "run_it004_optimiser.star").exists()
    assert not (job / "run_it004_data.star").exists()
    assert not (job / "run_it004_class001.mrc").exists()
    assert (job / "run_half1_class001_unfil.mrc").is_file()


def test_continue_rejects_path_outside_relion_dir(tmp_path, monkeypatch):
    relion = tmp_path / "relion"
    outside = tmp_path / "elsewhere"
    chosen = _write_iteration(outside, 2)
    relion.mkdir()
    monkeypatch.chdir(relion)
    with pytest.raises(ValueError, match="relion directory"):
        relion5.validate_relion_continue(chosen)


def test_continue_rejects_data_star(tmp_path, monkeypatch):
    relion = tmp_path / "relion" / "Class3D" / "job001"
    _write_iteration(relion, 1)
    data = relion / "run_it001_data.star"
    monkeypatch.chdir(tmp_path / "relion")
    with pytest.raises(ValueError, match="optimiser.star"):
        relion5.validate_relion_continue(data)


def test_continue_rejects_incomplete_iteration(tmp_path, monkeypatch):
    relion = tmp_path / "relion" / "InitialModel" / "job001"
    optimiser = _write_iteration(relion, 5, complete=False)
    monkeypatch.chdir(tmp_path / "relion")
    with pytest.raises(ValueError, match="did not finish"):
        relion5.validate_relion_continue(optimiser)


def test_continue_skips_sibling_class2d_split(tmp_path, monkeypatch):
    relion = tmp_path / "relion"
    split2 = relion / "Class2D" / "split2"
    chosen = _write_iteration(split2, 8)
    _write_iteration(split2, 9)
    other = relion / "Class2D" / "split1"
    kept = _write_iteration(other, 9)
    monkeypatch.chdir(relion)

    params = {relion5.RELION_CONTINUE_ARG: str(chosen)}
    assert relion5.prepare_relion_continue(params, "Class2D/split1") is relion5._CONTINUE_SKIP
    assert kept.is_file()
    assert (split2 / "run_it009_optimiser.star").is_file()

    optimiser = relion5.prepare_relion_continue(params, "Class2D/split2")
    command = relion5.with_relion_continue(
        "relion_refine --o Class2D/split2/run --i particles.star --pipeline_control Class2D/split2/",
        optimiser,
    )
    assert "--continue" in command
    assert "--i " not in command
    assert "Class2D/split2/run_it008_optimiser.star" in command
    assert not (split2 / "run_it009_optimiser.star").exists()
    assert kept.is_file()
