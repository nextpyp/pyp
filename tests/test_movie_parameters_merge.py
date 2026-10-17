import os
import sys
from pathlib import Path

import toml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.system.project_params import (
    apply_movie_parameters_for_series,
    load_movie_parameter_map,
    merge_parent_movie_parameters,
)


def _write_config(directory, values):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / ".pyp_config.toml").write_text(toml.dumps(values))


def _write_micrographs(directory, dataset, names):
    (directory / f"{dataset}.micrographs").write_text("\n".join(names) + "\n")


def test_merge_keeps_each_parents_pattern_and_eer_frames(tmp_path, monkeypatch):
    parent_a = tmp_path / "parent_a"
    _write_config(parent_a, {
        "data_set": "parent_a",
        "movie_pattern": "TILTSERIES_SCANORD_ANGLE.tif",
        "movie_source": "pattern",
        "movie_no_frames": False,
        "movie_eer_frames": 1,
        "movie_eer_reduce": 1,
        "movie_ali": "unblur",
    })
    _write_micrographs(parent_a, "parent_a", ["series_a"])

    parent_b = tmp_path / "parent_b"
    _write_config(parent_b, {
        "data_set": "parent_b",
        "movie_pattern": "TILTSERIES_SCANORD_ANGLE_EER.eer",
        "movie_source": "pattern",
        "movie_no_frames": False,
        "movie_eer_frames": 10,
        "movie_eer_reduce": 2,
    })
    _write_micrographs(parent_b, "parent_b", ["series_b"])

    merged = tmp_path / "merged"
    merged.mkdir()
    monkeypatch.chdir(merged)

    mapping = merge_parent_movie_parameters(
        [str(parent_a), str(parent_b)],
        "merged",
        {"series_b": "series_b_1"},
    )

    assert mapping["series_a"]["movie_pattern"] == "TILTSERIES_SCANORD_ANGLE.tif"
    assert mapping["series_a"]["movie_eer_frames"] == 1
    assert "movie_ali" not in mapping["series_a"]
    assert mapping["series_b_1"]["movie_pattern"] == "TILTSERIES_SCANORD_ANGLE_EER.eer"
    assert mapping["series_b_1"]["movie_eer_frames"] == 10
    assert mapping["series_b_1"]["movie_eer_reduce"] == 2
    assert "series_b" not in mapping

    stored = load_movie_parameter_map("merged", merged)
    assert stored["series_b_1"]["movie_eer_frames"] == 10

    parameters = {
        "data_set": "merged",
        "movie_pattern": "TILTSERIES_SCANORD_ANGLE.tif",
        "movie_eer_frames": 1,
        "movie_eer_reduce": 1,
        "movie_ali": "motioncor",
    }
    apply_movie_parameters_for_series("series_b_1", parameters, project_dir=merged)
    assert parameters["movie_pattern"] == "TILTSERIES_SCANORD_ANGLE_EER.eer"
    assert parameters["movie_eer_frames"] == 10
    assert parameters["movie_eer_reduce"] == 2
    assert parameters["movie_ali"] == "motioncor"

    untouched = dict(parameters)
    untouched["movie_pattern"] = "TILTSERIES_SCANORD_ANGLE.tif"
    untouched["movie_eer_frames"] = 1
    apply_movie_parameters_for_series("missing_series", untouched, project_dir=merged)
    assert untouched["movie_pattern"] == "TILTSERIES_SCANORD_ANGLE.tif"
    assert untouched["movie_eer_frames"] == 1


def test_nested_parent_map_is_remapped_not_resnapshotted(tmp_path, monkeypatch):
    parent = tmp_path / "already_merged"
    _write_config(parent, {
        "data_set": "already_merged",
        "movie_pattern": "SHOULD_NOT_USE.tif",
        "movie_eer_frames": 99,
    })
    _write_micrographs(parent, "already_merged", ["from_map", "also_global"])
    (parent / "already_merged.movie_parameters").write_text(
        'from_map\t{"movie_pattern":"FROM_MAP.eer","movie_eer_frames":10,"movie_source":"pattern"}\n'
    )

    merged = tmp_path / "merged"
    merged.mkdir()
    monkeypatch.chdir(merged)

    mapping = merge_parent_movie_parameters(
        [str(parent)],
        "merged",
        {"from_map": "from_map_renamed"},
    )

    assert mapping["from_map_renamed"]["movie_pattern"] == "FROM_MAP.eer"
    assert mapping["from_map_renamed"]["movie_eer_frames"] == 10
    assert "from_map" not in mapping
    assert "also_global" not in mapping
    assert "SHOULD_NOT_USE.tif" not in {
        bundle.get("movie_pattern") for bundle in mapping.values()
    }


def test_pkl_names_used_when_micrographs_list_is_missing(tmp_path, monkeypatch):
    parent = tmp_path / "pkl_parent"
    _write_config(parent, {
        "data_set": "pkl_parent",
        "movie_pattern": "*.mrc",
        "movie_eer_frames": 4,
    })
    pkl_dir = parent / "pkl"
    pkl_dir.mkdir(parents=True)
    (pkl_dir / "only_pkl.pkl").write_text("x")

    merged = tmp_path / "merged"
    merged.mkdir()
    monkeypatch.chdir(merged)

    mapping = merge_parent_movie_parameters([str(parent)], "merged", None)
    assert mapping["only_pkl"]["movie_pattern"] == "*.mrc"
    assert mapping["only_pkl"]["movie_eer_frames"] == 4


def test_downstream_block_reads_ancestor_map(tmp_path):
    merged = tmp_path / "merged"
    merged.mkdir()
    _write_config(merged, {"data_set": "merged", "data_mode": "tomo"})
    (merged / "merged.movie_parameters").write_text(
        'series_b\t{"movie_pattern":"SERIES_B.eer","movie_eer_frames":10}\n'
    )

    child = tmp_path / "preprocess"
    _write_config(child, {
        "data_set": "preprocess",
        "data_mode": "tomo",
        "data_parent": str(merged),
        "movie_pattern": "TILTSERIES_SCANORD_ANGLE.tif",
        "movie_eer_frames": 1,
    })
    parameters = toml.loads((child / ".pyp_config.toml").read_text())

    apply_movie_parameters_for_series("series_b", parameters, project_dir=child)
    assert parameters["movie_pattern"] == "SERIES_B.eer"
    assert parameters["movie_eer_frames"] == 10


def test_extract_reads_merge_eer_frames_through_picking(tmp_path):
    merged = tmp_path / "merged"
    merged.mkdir()
    _write_config(merged, {"data_set": "merged", "data_mode": "tomo", "movie_eer_frames": 50})
    (merged / "merged.movie_parameters").write_text(
        'series_b\t{"movie_pattern":"SERIES_B.eer","movie_eer_frames":51,"movie_eer_reduce":1}\n'
    )

    picking = tmp_path / "picking"
    _write_config(picking, {
        "data_set": "picking",
        "data_mode": "tomo",
        "data_parent": str(merged),
        "movie_eer_frames": 50,
    })

    extract = tmp_path / "extract"
    _write_config(extract, {
        "data_set": "extract",
        "data_mode": "tomo",
        "data_parent": str(picking),
        "movie_pattern": "TILTSERIES_SCANORD[ANGLE]_*.eer",
        "movie_eer_frames": 50,
        "movie_eer_reduce": 1,
    })
    parameters = toml.loads((extract / ".pyp_config.toml").read_text())

    # regenerate_average_quick is given the picking directory as project_dir.
    apply_movie_parameters_for_series("series_b", parameters, project_dir=picking)
    assert parameters["movie_eer_frames"] == 51
    assert parameters["movie_pattern"] == "SERIES_B.eer"
