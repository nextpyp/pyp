import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.inout.metadata.pyp_metadata import LocalMetadata, tilt_profile_index


SERIES = "Jake_37580_g2_TS12"
LONGER = "Jake_37580_g2_TS12_2"


def _profile(value):
    return pd.DataFrame([[float(value), 0, 0, 0, 0, 0]])


def _tilt(value):
    # Nine columns, so the ctffind4-to-ctffind5 backfill does not add dict keys.
    return pd.DataFrame([[float(value), 0, 0, 0, 0, 0, 0, 0, 0]])


def test_tilt_profile_index_rejects_wildcard_and_longer_series():
    suffix = "_ctffind4_avrot.txt"
    assert tilt_profile_index(f"{SERIES}_0007{suffix}", SERIES, suffix) == 7
    assert tilt_profile_index(f"{SERIES}_*{suffix}", SERIES, suffix) is None
    assert tilt_profile_index(f"{LONGER}_0000{suffix}", SERIES, suffix) is None
    assert tilt_profile_index(f"{SERIES}_????.txt", SERIES, ".txt") is None
    assert tilt_profile_index(f"{SERIES}_0003.txt", SERIES, ".txt") == 3


def test_meta2pyp_numbers_ctf_files_without_project_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    meta = LocalMetadata(str(tmp_path / f"{SERIES}.pkl"), is_spr=False)
    meta.parameters = None
    meta.data["ctf_avrot"] = {0: _profile(0), 1: _profile(1)}
    meta.data["ctf_tilt"] = {0: _tilt(0), 1: _tilt(1)}

    meta.meta2PYP(path=str(tmp_path))

    names = [path.name for path in tmp_path.iterdir()]
    assert f"{SERIES}_0000_ctffind4_avrot.txt" in names
    assert f"{SERIES}_0001_ctffind4_avrot.txt" in names
    assert f"{SERIES}_0000.txt" in names
    assert f"{SERIES}_0001.txt" in names
    assert not any("*" in name or "?" in name for name in names)


def test_loadfiles_skips_literal_wildcard_and_longer_series(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    meta = LocalMetadata(str(tmp_path / f"{SERIES}.pkl"), is_spr=False)
    meta.parameters = None
    meta.data["ctf_avrot"] = {0: _profile(0), 1: _profile(1)}
    meta.meta2PYP(path=str(tmp_path))

    suffix = "_ctffind4_avrot.txt"
    (tmp_path / f"{SERIES}_*{suffix}").write_text("not a tilt index\n")
    (tmp_path / f"{LONGER}_0000{suffix}").write_text("99 0 0 0 0 0\n")

    meta.loadFiles(write=False)

    loaded = meta.data["ctf_avrot"]
    assert loaded[0].iloc[0, 0] == 0
    assert loaded[1].iloc[0, 0] == 1
    assert 99 not in loaded[0].to_numpy()
    assert 99 not in loaded[1].to_numpy()


def test_write_text_file_refuses_a_wildcard_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    meta = LocalMetadata(str(tmp_path / f"{SERIES}.pkl"), is_spr=False)

    with pytest.raises(ValueError, match="wildcard"):
        meta.writeTextFile(_profile(0), "%s_*_ctffind4_avrot.txt")

    assert not any("*" in path.name for path in tmp_path.iterdir())
