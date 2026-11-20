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


def _link(path, target):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target)


def test_films_rewritten_from_real_micrographs_without_touching_raw(tmp_path, monkeypatch):
    child = tmp_path / "child"
    raw = child / "raw"
    raw.mkdir(parents=True)
    sentinel = tmp_path / "sentinel"
    _touch(sentinel)
    _link(raw / "keep.mrc", sentinel)
    _link(raw / "drop.mrc", sentinel)
    before = {name: os.readlink(raw / name) for name in ("keep.mrc", "drop.mrc")}
    _write_list(child / "child.micrographs", ["keep"])
    _write_list(child / "child.films", ["keep", "drop"])
    monkeypatch.chdir(child)

    assert pm.sync_films_to_local_micrographs("child") is True
    assert Path("child.films").read_text().split() == ["keep"]
    assert {name: os.readlink(raw / name) for name in before} == before


def test_shorter_list_leaves_extra_raw_links(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    (parent / "raw").mkdir(parents=True)
    _touch(parent / "raw" / "keep.mrc")
    _touch(parent / "raw" / "drop.mrc")
    child = tmp_path / "child"
    raw = child / "raw"
    raw.mkdir(parents=True)
    sentinel = tmp_path / "already"
    _touch(sentinel)
    _link(raw / "keep.mrc", sentinel)
    _link(raw / "drop.mrc", sentinel)
    _write_list(child / "child.micrographs", ["keep"])
    _write_list(child / "child.films", ["keep", "drop"])
    monkeypatch.chdir(child)

    created = pm.finish_incomplete_parent_links(
        [str(parent)], {"data_set": "child"},
    )
    assert created == 0
    assert Path("child.films").read_text().split() == ["keep"]
    assert (raw / "drop.mrc").is_symlink()
    assert os.readlink(raw / "keep.mrc") == os.readlink(raw / "drop.mrc")


def test_partial_raw_creates_only_missing_links(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    (parent / "raw").mkdir(parents=True)
    _touch(parent / "raw" / "keep.mrc")
    _touch(parent / "raw" / "other.mrc")
    child = tmp_path / "child"
    raw = child / "raw"
    raw.mkdir(parents=True)
    sentinel = tmp_path / "sentinel"
    _touch(sentinel)
    _link(raw / "keep.mrc", sentinel)
    before = os.readlink(raw / "keep.mrc")
    monkeypatch.chdir(child)

    created = pm.fill_missing_symlinks(parent / "raw", raw)
    assert created == 1
    assert os.readlink(raw / "keep.mrc") == before
    assert (raw / "other.mrc").is_symlink()
    assert Path(os.path.realpath(raw / "other.mrc")) == (parent / "raw" / "other.mrc").resolve()


def test_complete_raw_creates_no_links(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    (parent / "raw").mkdir(parents=True)
    _touch(parent / "raw" / "keep.mrc")
    child = tmp_path / "child"
    raw = child / "raw"
    raw.mkdir(parents=True)
    _link(raw / "keep.mrc", parent / "raw" / "keep.mrc")
    monkeypatch.chdir(child)

    def boom(*_args, **_kwargs):
        raise AssertionError("complete raw/ must not create links")

    monkeypatch.setattr(pm.os, "symlink", boom)
    assert pm.fill_missing_symlinks(parent / "raw", raw) == 0


def test_fill_missing_symlinks_tolerates_create_race(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    (parent / "raw").mkdir(parents=True)
    _touch(parent / "raw" / "a.mrc")
    _touch(parent / "raw" / "b.mrc")
    child = tmp_path / "child"
    raw = child / "raw"
    raw.mkdir(parents=True)
    monkeypatch.chdir(child)

    real_symlink = os.symlink
    calls = {"n": 0}

    def racey_symlink(src, dst, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            # Another worker created the same destination first.
            real_symlink(src, dst, *args, **kwargs)
            raise FileExistsError(17, "File exists", src, dst)
        return real_symlink(src, dst, *args, **kwargs)

    monkeypatch.setattr(pm.os, "symlink", racey_symlink)
    created = pm.fill_missing_symlinks(parent / "raw", raw)
    assert created == 1
    assert (raw / "a.mrc").is_symlink()
    assert (raw / "b.mrc").is_symlink()


def test_symlink_micrographs_list_is_not_rewritten(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    parent_list = parent / "parent.micrographs"
    _write_list(parent_list, ["keep", "drop"])
    child = tmp_path / "child"
    child.mkdir()
    (child / "child.micrographs").symlink_to(parent_list)
    _write_list(child / "child.films", ["keep"])
    monkeypatch.chdir(child)

    assert pm.sync_films_to_local_micrographs("child") is False
    assert Path("child.films").read_text().split() == ["keep"]
    assert Path("child.micrographs").is_symlink()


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
