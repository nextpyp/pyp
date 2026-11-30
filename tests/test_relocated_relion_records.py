"""Blocks brought in by project import or block copy (issue 151)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.relion import initial_model, refinement_state


def _refine_record(job):
    return {"version": refinement_state.VERSION, "status": "ready", "request": {"a": 1},
            "attempt": str(job / "refinement_attempts" / "abc"), "outputs": []}


def test_refine3d_record_from_another_folder_is_absent(tmp_path):
    source = (tmp_path / "old" / "relion" / "Refine3D" / "job001").resolve()
    copy = (tmp_path / "new" / "relion" / "Refine3D" / "job001").resolve()
    for job in (source, copy):
        job.mkdir(parents=True)
        (job / refinement_state.STATE).write_text(json.dumps(_refine_record(source)))
    assert refinement_state.load(source)["status"] == "ready"
    assert refinement_state.load(copy) is None
    # A rerun of the copy asks for a fresh block instead of comparing source inodes.
    (copy / "run_data.star").write_text("data_\n")
    with pytest.raises(ValueError, match="Create a fresh Refine3D block"):
        refinement_state.check_request(copy, {"a": 1}, continuing=False)


def _initial_model_block(root):
    job = (root / "relion" / "InitialModel" / "job001").resolve()
    for name in ("run_it020_optimisation_set.star", "derived/run_it020_class001.mrc",
                 "derived/run_it020_optimisation_set.star", "particle_input/optimisation_set.star"):
        (job / name).parent.mkdir(parents=True, exist_ok=True)
        (job / name).write_text(name)
    return job


def _initial_model_record(job, source_block):
    return {
        "version": initial_model.VERSION, "status": "ready", "settings": {"iteration": 20},
        "raw_ios": str(job / "run_it020_optimisation_set.star"),
        "map": str(job / "derived/run_it020_class001.mrc"),
        "ios": str(job / "derived/run_it020_optimisation_set.star"),
        "input_ios": str(job / "particle_input/optimisation_set.star"),
        "particle_policy": "reference_only",
        # fingerprints of the source project's files, which a copy cannot match
        "sources": [{"path": str(source_block / "tomograms.star"), "sha256": "0" * 64}],
        "outputs": [{"path": str(job / "derived/run_it020_class001.mrc"), "sha256": "0" * 64}],
    }


def test_copied_initial_model_uses_its_own_products(tmp_path):
    source = _initial_model_block(tmp_path / "old")
    copy = _initial_model_block(tmp_path / "new")
    (copy / initial_model.STATE).write_text(json.dumps(_initial_model_record(source, tmp_path / "x")))

    raw = copy / "run_it020_optimisation_set.star"
    assert initial_model.particle_input(copy, raw) == copy / "particle_input/optimisation_set.star"
    assert initial_model.resolve(copy, raw) == (
        copy / "derived/run_it020_class001.mrc", copy / "derived/run_it020_optimisation_set.star")
    with pytest.raises(ValueError, match="settings changed"):
        initial_model.particle_input(copy, raw, {"iteration": 10})

    # The source copy itself still checks its fingerprints.
    (source / initial_model.STATE).write_text(json.dumps(_initial_model_record(source, tmp_path / "x")))
    with pytest.raises((ValueError, OSError)):
        initial_model.particle_input(source, source / "run_it020_optimisation_set.star")


def test_copied_initial_model_needs_its_products(tmp_path):
    source = _initial_model_block(tmp_path / "old")
    copy = _initial_model_block(tmp_path / "new")
    (copy / "derived/run_it020_class001.mrc").unlink()
    (copy / initial_model.STATE).write_text(json.dumps(_initial_model_record(source, tmp_path / "x")))
    with pytest.raises(ValueError, match="product is missing"):
        initial_model.particle_input(copy, copy / "run_it020_optimisation_set.star")


@pytest.mark.skipif(shutil.which("pbzip2") is None, reason="needs pbzip2 (run in the pyp container)")
def test_renamed_parameter_archive_unpacks_under_its_name(tmp_path, monkeypatch):
    from pyp.inout.metadata.frealign_parfile import Parameters

    maps = tmp_path / "frealign" / "maps"
    (maps / "block-OLD_r01_01").mkdir(parents=True)
    (maps / "block-OLD_r01_01" / "tilt10_r01.cistem").write_text("cistem")
    monkeypatch.chdir(maps)
    Parameters.compress_parameter_file("block-OLD_r01_01", "block-OLD_r01_01.bz2")
    shutil.rmtree(maps / "block-OLD_r01_01")
    (maps / "block-OLD_r01_01.bz2").rename(maps / "block-NEW_r01_01.bz2")

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("PYP_SCRATCH", str(scratch))
    out = Parameters.decompress_parameter_file(str(maps / "block-NEW_r01_01.bz2"))
    assert Path(out) == scratch / "block-NEW_r01_01"
    assert (Path(out) / "tilt10_r01.cistem").read_text() == "cistem"
    assert not (scratch / "block-OLD_r01_01").exists()
