import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.system import parent_micrographs as pm


def _write_list(path, names):
    Path(path).write_text("\n".join(names) + "\n")


def _touch(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x")
    return path


def test_parent_stems_prefer_micrographs_over_pkl(tmp_path):
    parent = tmp_path / "parent_proj"
    (parent / "pkl").mkdir(parents=True)
    _touch(parent / "pkl" / "keep.pkl")
    _touch(parent / "pkl" / "drop.pkl")
    _write_list(parent / "parent_proj.micrographs", ["keep"])

    stems = pm.load_parent_micrograph_stems([str(parent)])
    assert stems[str(parent.resolve())] == {"keep"}


def test_parent_stems_fall_back_to_films_then_pkl(tmp_path):
    parent = tmp_path / "films_proj"
    (parent / "pkl").mkdir(parents=True)
    _touch(parent / "pkl" / "from_pkl.pkl")
    _write_list(parent / "films_proj.films", ["from_films"])

    stems = pm.load_parent_micrograph_stems([str(parent)])
    assert stems[str(parent.resolve())] == {"from_films"}

    other = tmp_path / "pkl_proj"
    (other / "pkl").mkdir(parents=True)
    _touch(other / "pkl" / "only_pkl.pkl")
    stems = pm.load_parent_micrograph_stems([str(other)])
    assert stems[str(other.resolve())] == {"only_pkl"}


def test_local_micrographs_used_for_single_parent(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    _write_list(parent / "parent.micrographs", ["keep", "drop"])

    child = tmp_path / "child"
    child.mkdir()
    _write_list(child / "child.micrographs", ["keep"])
    monkeypatch.chdir(child)

    allowed = pm.resolve_allowed_micrograph_stems_by_part(
        [str(parent)], {"data_set": "child"},
    )
    assert allowed[str(parent.resolve())] == {"keep"}


def test_local_symlink_micrographs_is_ignored(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    parent_list = parent / "parent.micrographs"
    _write_list(parent_list, ["keep", "drop"])

    child = tmp_path / "child"
    child.mkdir()
    (child / "child.micrographs").symlink_to(parent_list)
    monkeypatch.chdir(child)

    allowed = pm.resolve_allowed_micrograph_stems_by_part(
        [str(parent)], {"data_set": "child"},
    )
    assert allowed[str(parent.resolve())] == {"keep", "drop"}


def test_merge_keeps_existing_micrographs_list(tmp_path, monkeypatch):
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    _write_list(child / "child.micrographs", ["keep"])

    pm.merge_parent_list_files([], "child")
    assert Path("child.micrographs").read_text().strip() == "keep"
    assert Path("child.films").read_text().strip() == "keep"


def test_merge_builds_from_pkl_when_no_local_list(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    (parent / "pkl").mkdir(parents=True)
    _touch(parent / "pkl" / "ts_a.pkl")
    _touch(parent / "pkl" / "ts_b.pkl")

    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)

    pm.merge_parent_list_files([str(parent)], "child")
    assert Path("child.micrographs").read_text().split() == ["ts_a", "ts_b"]
    assert Path("child.films").read_text().split() == ["ts_a", "ts_b"]


def test_raw_filter_keeps_series_and_tilts_from_micrographs():
    stems = {"keep"}
    assert pm.raw_file_allowed_for_micrographs("keep.mrc", stems)
    assert pm.raw_file_allowed_for_micrographs("keep_001.tif", stems)
    assert pm.raw_file_allowed_for_micrographs("keep.xml", stems)
    assert not pm.raw_file_allowed_for_micrographs("drop.mrc", stems)
    assert not pm.raw_file_allowed_for_micrographs("drop_001.tif", stems)
    assert not pm.raw_file_allowed_for_micrographs("drop.xml", stems)


def test_multi_parent_local_list_matches_renamed_series(tmp_path, monkeypatch):
    parent_a = tmp_path / "parent_a"
    parent_b = tmp_path / "parent_b"
    parent_a.mkdir()
    parent_b.mkdir()
    _write_list(parent_a / "parent_a.micrographs", ["TS_01"])
    _write_list(parent_b / "parent_b.micrographs", ["TS_01"])

    child = tmp_path / "child"
    child.mkdir()
    _write_list(child / "child.micrographs", ["TS_01_1"])
    monkeypatch.chdir(child)

    allowed = pm.resolve_allowed_micrograph_stems_by_part(
        [str(parent_a), str(parent_b)], {"data_set": "child"},
    )
    assert allowed[str(parent_a.resolve())] == set()
    assert allowed[str(parent_b.resolve())] == {"TS_01"}
