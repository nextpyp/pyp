import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.utils.mdoc_frames import (
    as_bool,
    mdoc_prefixed_basename,
    mdoc_series_name_from_path,
    resolve_mdoc_frame_path,
)


def test_mdoc_prefixed_basename_overlap():
    assert mdoc_prefixed_basename("1_ts11", "ts11_000.tif") == "1_ts11_000.tif"


def test_mdoc_prefixed_basename_no_overlap():
    assert mdoc_prefixed_basename("TS_54", "00001.tif") == "TS_54_00001.tif"


def test_mdoc_prefixed_basename_already_prefixed():
    assert mdoc_prefixed_basename("TS_54", "TS_54_00001.tif") == "TS_54_00001.tif"


def test_mdoc_prefixed_basename_custom_separator():
    assert mdoc_prefixed_basename("TS_54", "00001.tif", separator="-") == "TS_54-00001.tif"


def test_mdoc_series_name_from_path_double_stem():
    assert mdoc_series_name_from_path("/data/TS_54.mrc.mdoc") == "TS_54"
    assert mdoc_series_name_from_path("1_ts11.mdoc") == "1_ts11"


def test_as_bool_coercion():
    assert as_bool(True) is True
    assert as_bool(False) is False
    assert as_bool("true") is True
    assert as_bool("false") is False
    assert as_bool("0") is False
    assert as_bool(1) is True


def test_resolve_without_prefix_uses_basename(tmp_path):
    movie = tmp_path / "ts11_000.tif"
    movie.write_bytes(b"x")
    found = resolve_mdoc_frame_path(
        r"C:\SerialEM\ts11_000.tif",
        tmp_path,
        series_name="1_ts11",
        parameters={"movie_mdoc_prefix": False},
    )
    assert found == movie


def test_resolve_with_prefix_uses_overlap_name(tmp_path):
    movie = tmp_path / "1_ts11_000.tif"
    movie.write_bytes(b"x")
    found = resolve_mdoc_frame_path(
        "ts11_000.tif",
        tmp_path,
        series_name="1_ts11",
        parameters={"movie_mdoc_prefix": True},
    )
    assert found == movie


def test_resolve_with_prefix_string_true(tmp_path):
    movie = tmp_path / "1_ts11_000.tif"
    movie.write_bytes(b"x")
    found = resolve_mdoc_frame_path(
        "ts11_000.tif",
        tmp_path,
        series_name="1_ts11",
        parameters={"movie_mdoc_prefix": "true"},
    )
    assert found == movie


def test_resolve_with_prefix_unique_suffix(tmp_path):
    movie = tmp_path / "runA_ts11_000.tif"
    movie.write_bytes(b"x")
    found = resolve_mdoc_frame_path(
        "ts11_000.tif",
        tmp_path,
        series_name="other",
        parameters={"movie_mdoc_prefix": True},
    )
    assert found == movie


def test_resolve_searches_data_path_dir(tmp_path):
    raw = tmp_path / "raw"
    data = tmp_path / "movies"
    raw.mkdir()
    data.mkdir()
    movie = data / "1_ts11_000.tif"
    movie.write_bytes(b"x")
    found = resolve_mdoc_frame_path(
        "ts11_000.tif",
        raw,
        data,
        series_name="1_ts11",
        parameters={"movie_mdoc_prefix": True},
    )
    assert found == movie
