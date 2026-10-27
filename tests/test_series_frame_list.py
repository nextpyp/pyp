import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.detect.joint import generate_3d_plots, series_work_directory
from pyp.inout.metadata.pyp_metadata import LocalMetadata, foreign_frame_names


def _metadata(frames):
    return SimpleNamespace(
        micrograph="Square7A_tomo10_ts_011",
        files={
            "drift": {
                "path": "TILTSERIES_SCANORD_ANGLE.xf",
                "format": "text",
                "header": ["m00", "m01", "m02", "m03", "dx", "dy"],
                "index": None,
            },
            "frames": {
                "path": "frame_list.txt",
                "format": "text-str",
                "header": ["filename"],
                "index": None,
            },
        },
        data={"frames": list(frames), "drift": "original", "mode": "tomo"},
        counter=0,
    )


def test_foreign_frame_names_rejects_other_series():
    listed = ["Square7A_tomo10_ts_008_tilt_024_angle_001_-33.0_Sep25.tif"]
    assert foreign_frame_names(listed, "Square7A_tomo10_ts_011") == listed


def test_foreign_frame_names_accepts_own_tilts_and_blank_lines():
    listed = [
        "Square7A_tomo10_ts_011_tilt_001.tif",
        "",
        "Square7A_tomo10_ts_011.tif",
    ]
    assert foreign_frame_names(listed, "Square7A_tomo10_ts_011") == []


def test_foreign_frame_names_does_not_treat_longer_stem_as_same_series():
    listed = ["Square7A_tomo10_ts_0110_tilt_001.tif"]
    assert foreign_frame_names(listed, "Square7A_tomo10_ts_011") == listed


def test_loadfiles_fails_when_list_belongs_to_another_series(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    foreign = "Square7A_tomo10_ts_008_tilt_024_angle_001_-33.0_Sep25.tif\n"
    (tmp_path / "frame_list.txt").write_text(foreign)
    meta = _metadata(["Square7A_tomo10_ts_011_tilt_001.tif"])

    with pytest.raises(Exception, match="belongs to another tilt-series"):
        LocalMetadata.loadFiles(meta, write=False)

    assert meta.data["frames"] == ["Square7A_tomo10_ts_011_tilt_001.tif"]
    assert meta.data["drift"] == "original"


def test_loadfiles_reads_frame_list_for_this_series(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "frame_list.txt").write_text("Square7A_tomo10_ts_011_tilt_001.tif\n")
    meta = _metadata(["previous.tif"])
    meta.loadTextStr = lambda key, path: LocalMetadata.loadTextStr(meta, key, path)

    LocalMetadata.loadFiles(meta, write=False)

    assert meta.data["frames"][0] == "Square7A_tomo10_ts_011_tilt_001.tif"
    assert meta.data["drift"] == "original"


def test_series_work_directory_restores_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with series_work_directory("Square7A_tomo10_ts_011") as series_dir:
        assert os.getcwd() == str(series_dir)
        assert series_dir == tmp_path / "Square7A_tomo10_ts_011"
        (series_dir / "frame_list.txt").write_text("own\n")
    assert os.getcwd() == str(tmp_path)
    assert (tmp_path / "Square7A_tomo10_ts_011" / "frame_list.txt").is_file()


def test_generate_3d_plots_runs_inside_series_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = {}

    def fake_generate(rec_file, train_folder, args, project_dir, coordinates):
        seen["cwd"] = os.getcwd()

    monkeypatch.setattr(
        "pyp.detect.joint._generate_3d_plots",
        fake_generate,
    )
    generate_3d_plots(
        str(tmp_path / "Square7A_tomo10_ts_011_rec3d.npy"),
        str(tmp_path),
        {},
        str(tmp_path),
        None,
    )
    assert seen["cwd"] == str(tmp_path / "Square7A_tomo10_ts_011")
    assert os.getcwd() == str(tmp_path)
