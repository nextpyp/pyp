import os
import sys
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.postprocess import warptools


def _write_fake_mrc(path, nx=8, ny=8, nz=1, map_tag=True):
    header = bytearray(1024)
    header[0:4] = int(nx).to_bytes(4, "little", signed=True)
    header[4:8] = int(ny).to_bytes(4, "little", signed=True)
    header[8:12] = int(nz).to_bytes(4, "little", signed=True)
    if map_tag:
        header[208:212] = b"MAP "
    path = Path(path)
    path.write_bytes(bytes(header) + b"\x00" * (nx * ny * nz * 4))
    return path


def _write_fake_tiff(path):
    path = Path(path)
    path.write_bytes(b"II*\x00" + b"\x00" * 32)
    return path


class _DummyMetadata:
    def __init__(self, frames=None):
        self.data = {}
        if frames is not None:
            self.data["frames"] = frames


def test_single_file_tilt_series_uses_mrc_names():
    parameters = {"movie_no_frames": True, "data_path": "/data/*.tif"}
    assert warptools._uses_single_file_tilt_series(parameters)
    assert warptools._movie_data_extension(parameters) == ".mrc"
    names = warptools._frame_names_for_tilts(
        _DummyMetadata(["unused.tif"]), "TS_001", 3, parameters
    )
    assert names == ["TS_001_tilt_000.mrc", "TS_001_tilt_001.mrc", "TS_001_tilt_002.mrc"]


def test_frame_names_prefer_metadata_when_movies_exist():
    parameters = {"movie_no_frames": False, "data_path": "/data/*.eer"}
    names = warptools._frame_names_for_tilts(
        _DummyMetadata(["a.eer", "b.eer", "c.eer"]), "TS_001", 3, parameters
    )
    assert names == ["a.eer", "b.eer", "c.eer"]


def test_extracted_tilt_movie_name_forces_mrc():
    assert warptools._extracted_tilt_movie_name("TS_001_tilt_000.tif") == "TS_001_tilt_000.mrc"
    assert warptools._extracted_tilt_movie_name("dir/foo.mrcs") == "foo.mrc"


def test_warp_frame_movie_accepts_mrc_and_tiff(tmp_path):
    mrc = _write_fake_mrc(tmp_path / "tilt.mrc")
    tif = _write_fake_tiff(tmp_path / "tilt.tif")
    disguised = _write_fake_mrc(tmp_path / "tilt.tif")

    assert warptools._is_mrc_image(mrc)
    assert warptools._mrc_section_count(mrc) == 1
    assert warptools._is_warp_frame_movie(mrc)
    assert warptools._is_warp_frame_movie(tif)
    assert not warptools._is_warp_frame_movie(disguised)


def test_reuse_average_only_for_single_section_mrc(tmp_path):
    movie = _write_fake_mrc(tmp_path / "movie.mrc", nz=1)
    stack = _write_fake_mrc(tmp_path / "stack.mrc", nz=5)
    average = tmp_path / "average.mrc"

    assert warptools._reuse_single_frame_movie_as_average(movie, average)
    assert average.is_file()
    assert not warptools._reuse_single_frame_movie_as_average(stack, tmp_path / "nope.mrc")
    assert not (tmp_path / "nope.mrc").exists()


def test_warp_perdevice_uses_job_resource_threads():
    assert warptools._warp_perdevice({}) == 1
    assert warptools._warp_perdevice({"slurm_tasks": 8}, "slurm_tasks") == 8
    assert warptools._warp_perdevice({"slurm_warp_tasks": 4}, "slurm_warp_tasks") == 4
    assert (
        warptools._warp_perdevice(
            {"slurm_warp_tasks": 4, "slurm_tasks": 8}, "slurm_warp_tasks"
        )
        == 4
    )
    assert (
        warptools._warp_perdevice(
            {"slurm_warp_tasks": 4, "slurm_tasks": 8}, "slurm_tasks"
        )
        == 8
    )
    assert warptools._warp_perdevice({"slurm_warp_tasks": 0}) == 1


def test_warp_export_output_angpix_uses_extract_bin():
    parameters = {
        "scope_pixel": 1.05,
        "data_bin": 1,
        "extract_bin": 2,
        "extract_box": 64,
        "particle_rad": 65,
    }
    assert warptools._warp_export_output_angpix(parameters) == 2.1


def test_warp_export_output_angpix_ignores_diameter_and_box():
    parameters = {
        "scope_pixel": 1.0,
        "extract_bin": 2,
        "extract_box": 64,
        "particle_rad": 65,
    }
    # Old heuristic was 2 * diameter / box = 4.0625
    assert warptools._warp_export_output_angpix(parameters) == 2.0


def test_warp_export_output_angpix_defaults_missing_binning_to_one():
    parameters = {"scope_pixel": 1.2, "extract_bin": 0, "data_bin": 0}
    assert warptools._warp_export_output_angpix(parameters) == 1.2
