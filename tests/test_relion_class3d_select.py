"""3D class selection filtering and Relion-parent re-extract helpers."""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.extract import tomo_extract
from pyp.inout.metadata import cistem_star_file
from pyp.refine.relion import relion5


def _particles_star(rows):
    body = "\n".join(rows)
    return f"""data_optics

loop_
_rlnOpticsGroup #1
_rlnImagePixelSize #2
1 1.5

data_particles

loop_
_rlnMicrographName #1
_rlnCoordinateX #2
_rlnCoordinateY #3
_rlnCoordinateZ #4
_rlnOriginXAngst #5
_rlnOriginYAngst #6
_rlnOriginZAngst #7
_rlnAngleRot #8
_rlnAngleTilt #9
_rlnAnglePsi #10
_rlnClassNumber #11
_rlnTomoName #12
{body}
"""


def _write_parent(root, name, text):
    dest = root / "relion" / "Class3D" / "job001" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    (root / ".pyp_config.toml").write_text('data_mode = "spr"\n', encoding="utf-8")


def test_class3d_selection_filters_the_requested_iteration(tmp_path, monkeypatch):
    parent = tmp_path / "class3d"
    early = _particles_star([
        "mic.mrc 10 20 30 1.5 0 0 1 2 3 1 seriesA.mrc",
        "mic.mrc 11 21 31 0 0 0 1 2 3 2 seriesA.mrc",
    ])
    later = _particles_star([
        "mic.mrc 1 1 1 0 0 0 0 0 0 9 seriesA.mrc",
    ])
    _write_parent(parent, "run_it003_data.star", early)
    _write_parent(parent, "run_it004_data.star", later)

    job = tmp_path / "select"
    select_dir = job / "relion" / "Select3D"
    select_dir.mkdir(parents=True)
    (select_dir / "selected_iteration.txt").write_text("3\n", encoding="utf-8")
    (select_dir / "selected_classes.txt").write_text("1\n", encoding="utf-8")
    (job / ".pyp_config.toml").write_text(
        f'data_parent = "{parent}"\ndata_mode = "spr"\nmicromon_block = "sp-class3d-selection"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(job)

    kept = relion5.run_class3d_selection({
        "data_parent": str(parent),
        "micromon_block": "sp-class3d-selection",
        "data_mode": "spr",
    })

    assert kept == 1
    text = (select_dir / "particles.star").read_text(encoding="utf-8")
    assert "seriesA.mrc" in text
    assert text.strip().endswith("1 seriesA.mrc") or " 1 seriesA.mrc" in text
    assert " 9 seriesA.mrc" not in text


def test_select3d_particles_are_nearer_than_an_older_class3d_star(tmp_path, monkeypatch):
    parent = tmp_path / "class3d"
    _write_parent(parent, "run_it010_data.star", _particles_star([
        "mic.mrc 1 1 1 0 0 0 0 0 0 1 seriesA.mrc",
        "mic.mrc 1 1 1 0 0 0 0 0 0 2 seriesA.mrc",
    ]))
    select = tmp_path / "select"
    star = select / "relion" / "Select3D" / "particles.star"
    star.parent.mkdir(parents=True)
    star.write_text(_particles_star([
        "mic.mrc 1 1 1 0 0 0 0 0 0 1 seriesA.mrc",
    ]), encoding="utf-8")
    (select / ".pyp_config.toml").write_text(
        f'data_parent = "{parent}"\n',
        encoding="utf-8",
    )
    job = tmp_path / "refine"
    job.mkdir()
    (job / ".pyp_config.toml").write_text(
        f'data_parent = "{select}"\ndata_mode = "spr"\nmicromon_block = "sp-relion-refinement"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(job)

    chosen = relion5._materialize_spa_particles_star({
        "data_parent": str(select),
        "micromon_block": "sp-relion-refinement",
        "data_mode": "spr",
    })

    assert chosen is not None
    assert "Select3D" in Path(chosen).as_posix()


def test_reextract_particles_are_nearer_than_select3d(tmp_path, monkeypatch):
    """Re-extraction renumbers stack slots. Refinement must not keep the old indexes."""
    class3d = tmp_path / "class3d"
    _write_parent(class3d, "run_it025_data.star", _particles_star([
        "mic.mrc 1 1 1 0 0 0 0 0 0 1 seriesA.mrc",
    ]))
    select = tmp_path / "select"
    selected = select / "relion" / "Select3D" / "particles.star"
    selected.parent.mkdir(parents=True)
    selected.write_text(_particles_star([
        "00000052@Extract/Micrographs/mic.mrcs 1 1 1 0 0 0 0 0 0 1 seriesA.mrc",
    ]), encoding="utf-8")
    (select / ".pyp_config.toml").write_text(
        f'data_parent = "{class3d}"\n',
        encoding="utf-8",
    )
    extract = tmp_path / "extract"
    (extract / "relion" / "Select3D").mkdir(parents=True)
    os.symlink(selected, extract / "relion" / "Select3D" / "particles.star")
    rewritten = extract / "relion" / "Extract" / "particles.star"
    rewritten.parent.mkdir(parents=True)
    rewritten.write_text(_particles_star([
        "00000001@Extract/Micrographs/mic.mrcs 1 1 1 0 0 0 0 0 0 1 seriesA.mrc",
    ]), encoding="utf-8")
    (extract / ".pyp_config.toml").write_text(
        f'data_parent = "{select}"\n',
        encoding="utf-8",
    )
    job = tmp_path / "refine"
    job.mkdir()
    (job / ".pyp_config.toml").write_text(
        f'data_parent = "{extract}"\ndata_mode = "spr"\nmicromon_block = "sp-relion-refinement"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(job)

    chosen = relion5._materialize_spa_particles_star({
        "data_parent": str(extract),
        "micromon_block": "sp-relion-refinement",
        "data_mode": "spr",
    })

    assert chosen is not None
    assert Path(chosen).resolve() == rewritten.resolve()


def test_extract_recenter_flags_default_on_and_can_be_disabled():
    assert "--recenter" in relion5._extract_recenter_flags({})
    assert relion5._extract_recenter_flags({"extract_recenter": False}) == ""
    flags = relion5._extract_recenter_flags({
        "extract_recenter": True,
        "extract_recenter_x": 4,
        "extract_recenter_y": 0,
        "extract_recenter_z": -2,
    })
    assert "--recenter_x 4" in flags
    assert "--recenter_y" not in flags
    assert "--recenter_z -2" in flags


def test_reextract_source_is_the_parent_refine_star(tmp_path, monkeypatch):
    parent = tmp_path / "refine"
    star = parent / "relion" / "Refine3D" / "job001" / "run_data.star"
    star.parent.mkdir(parents=True)
    star.write_text(_particles_star([
        "mic.mrc 10 20 30 0 0 0 0 0 0 1 seriesA.mrc",
    ]), encoding="utf-8")
    (parent / ".pyp_config.toml").write_text(
        'micromon_block = "sp-relion-refinement"\ndata_mode = "spr"\n',
        encoding="utf-8",
    )
    job = tmp_path / "extract"
    job.mkdir()
    (job / ".pyp_config.toml").write_text(
        f'data_parent = "{parent}"\nmicromon_block = "sp-relion-extract"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(job)

    found = relion5._extract_reextract_source({
        "data_parent": str(parent),
        "micromon_block": "sp-relion-extract",
    })

    assert found is not None
    assert found.name == "run_data.star"


def test_tomo_reextract_recenters_coordinates_into_the_parfile(tmp_path, monkeypatch):
    parent = tmp_path / "refine"
    star = parent / "relion" / "Refine3D" / "job001" / "run_data.star"
    star.parent.mkdir(parents=True)
    star.write_text(_particles_star([
        "mic.mrc 10 20 30 3 0 1.5 9 8 7 1 seriesA.mrc",
    ]), encoding="utf-8")
    (parent / ".pyp_config.toml").write_text(
        'micromon_block = "tomo-relion-refinement"\ndata_mode = "tomo"\n',
        encoding="utf-8",
    )
    job = tmp_path / "extract"
    job.mkdir()
    (job / ".pyp_config.toml").write_text(
        f'data_parent = "{parent}"\ndata_mode = "tomo"\ndata_set = "sample"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(job)

    archive = tomo_extract.stage_relion_parent_parfile({
        "data_parent": str(parent),
        "data_mode": "tomo",
        "data_set": "sample",
        "extract_recenter": True,
        "slurm_tasks": 1,
    })

    assert archive
    par = cistem_star_file.Parameters(str(job / "frealign" / "maps" / "sample_r01_01" / "seriesA_r01.cistem"))
    extended = par.get_extended_data().get_particles()
    particle = extended[1]
    # origin 3 A / 1.5 A/pix = 2 px added to X; 1.5 A / 1.5 = 1 px added to Z
    assert particle.x_position_3d == 12
    assert particle.z_position_3d == 31
    assert particle.shift_x == 0
