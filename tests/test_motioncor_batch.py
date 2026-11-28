"""Tests for aligning all the tilts of a tilt-series in a single MotionCor3 run."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pyp.align  # noqa: F401
from pyp.align import core

SERIES = ["TS_01_000_0.0", "TS_01_001_3.0", "TS_01_002_-3.0"]

# shifts MotionCor3 would log for a movie of 4 frames
SHIFTS = np.array([[1.25, -0.5], [0.75, -0.25], [0.0, 0.0], [-0.5, 0.25]])


def _parameters(**overrides):
    parameters = {
        "movie_ali": "motioncor",
        "scope_pixel": 2.0,
        "data_bin": 1,
        "scope_voltage": 300,
        "scope_init_dose": 0,
        "scope_dose_rate": 4.0,
        "scope_mag_major": 1,
        "scope_mag_minor": 1,
        "scope_distort_ang": 0,
        "movie_eer_frames": 1,
        "movie_eer_reduce": 1,
        "movie_first": 0,
        "movie_last": -1,
        "movie_group": 1,
        "movie_motioncor_bfactor_global": 500.0,
        "movie_motioncor_bfactor_local": 150.0,
        "movie_motioncor_tol": 0.1,
        "movie_motioncor_iter": 7,
        "movie_motioncor_sumrange_min": 3.0,
        "movie_motioncor_sumrange_max": 25.0,
        "movie_motioncor_frameref": 0,
        "movie_motioncor_patch_x": 1,
        "movie_motioncor_patch_y": 1,
        "movie_weights": True,
        "movie_magcorr": False,
        "tomo_rec_generate_halves": False,
    }
    parameters.update(overrides)
    return parameters


def _write_log(log, kind):
    header = {
        "-Full": "# full frame alignment\n",
        "-Patch-Full": "# Patch based alignment\n# Initial alignment based upon full frames\n\n",
    }[kind]
    with open(log, "w") as f:
        f.write(header)
        for frame, (x, y) in enumerate(SHIFTS):
            f.write("%4d  %8.2f  %8.2f\n" % (frame + 1, x, y))


class FakeMotionCor3:
    """Stands in for run_shell_command(): writes what MotionCor3 -Serial 1 writes for each movie it is given."""

    def __init__(self, average="_DWS", log="-Full", halves=False, skip=()):
        self.commands = []
        self.average = average
        self.log = log
        self.halves = halves
        self.skip = skip

    def __call__(self, command, **kwargs):
        self.commands.append(command)
        words = command.split()
        movies = words[words.index("-InTiff" if "-InTiff" in words else "-InEer") + 1]
        suffix = words[words.index("-InSuffix") + 1]
        results = words[words.index("-OutMrc") + 1]
        assert results == words[words.index("-LogDir") + 1]
        for movie in sorted(os.listdir(movies)):
            # the links have to lead to the movies from the folder MotionCor3 runs in
            assert os.path.exists(os.path.join(movies, movie))
            name = movie[: -len(suffix)]
            if name in self.skip:
                continue
            Path(results, name + self.average + ".mrc").write_text("average of " + name)
            if self.halves:
                Path(results, name + "_ODD.mrc").write_text("odd frames of " + name)
                Path(results, name + "_EVN.mrc").write_text("even frames of " + name)
            _write_log(os.path.join(results, name + self.log + ".log"), self.log)
        return "", ""


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(core, "require_cuda_program", lambda program: None)
    monkeypatch.setattr(core, "get_motioncor3_path", lambda: "MotionCor3")
    monkeypatch.setattr(core, "get_gpu_ids", lambda *args, **kwargs: "0")
    monkeypatch.setattr(core, "get_image_mode", lambda movie: 0)
    return tmp_path


def _stage(monkeypatch, suffix=".tif", frames=None, names=SERIES):
    """Put empty movies in the current folder and say how many frames each one has."""
    frames = frames or {}
    for name in names:
        Path(name + suffix).write_text("movie")
    monkeypatch.setattr(
        core, "get_image_dimensions",
        lambda movie: [64, 64, frames.get(Path(movie).name[: -len(suffix)], 4)],
    )


def _one_at_a_time(monkeypatch):
    """Record the tilts handed to align_movie_frames() in place of running it."""
    calls = []
    monkeypatch.setattr(
        core, "align_movie_frames",
        lambda parameters, name, suffix, isfirst=False: calls.append(name),
    )
    return calls


def test_one_run_for_the_whole_tilt_series(scratch, monkeypatch):
    _stage(monkeypatch)
    motioncor = FakeMotionCor3()
    monkeypatch.setattr(core, "run_shell_command", motioncor)
    one_at_a_time = _one_at_a_time(monkeypatch)
    parameters = _parameters()

    core.align_tilt_movies_motioncor3(parameters, SERIES, ".tif")

    assert len(motioncor.commands) == 1
    words = motioncor.commands[0].split()
    assert words[words.index("-Serial") + 1] == "1"
    assert words[words.index("-InSuffix") + 1] == ".tif"
    assert "-InTiff" in words and "-LogDir" in words
    assert "-OutAln" not in words
    # the options of a run on one movie, unchanged
    assert core._motioncor3_options(parameters, 4, ".tif").split() == words[-len(core._motioncor3_options(parameters, 4, ".tif").split()):]
    assert words[words.index("-FmDose") + 1] == "1.0"
    assert one_at_a_time == []

    for name in SERIES:
        assert Path(name + ".avg").read_text() == "average of " + name
        assert not os.path.exists(name + ".tif")
        np.testing.assert_allclose(np.loadtxt(name + "_shifts.txt"), SHIFTS)
        xf = np.loadtxt(name + ".xf")
        np.testing.assert_allclose(xf[:, :4], np.tile([1, 0, 0, 1], (4, 1)))
        np.testing.assert_allclose(xf[:, 4:], SHIFTS / 2.0)
    assert not os.path.exists("motioncor3_batch")


@pytest.mark.parametrize(
    "overrides, average",
    [
        ({"movie_weights": False}, ""),
        ({"movie_motioncor_sumrange_min": 0, "movie_motioncor_sumrange_max": 0}, "_DW"),
        ({}, "_DWS"),
    ],
)
def test_average_kept_follows_dose_weighting(scratch, monkeypatch, overrides, average):
    _stage(monkeypatch)
    monkeypatch.setattr(core, "run_shell_command", FakeMotionCor3(average=average))
    one_at_a_time = _one_at_a_time(monkeypatch)

    core.align_tilt_movies_motioncor3(_parameters(**overrides), SERIES, ".tif")

    assert one_at_a_time == []
    assert all(os.path.exists(name + ".avg") for name in SERIES)


def test_patches_and_half_averages(scratch, monkeypatch):
    _stage(monkeypatch)
    motioncor = FakeMotionCor3(log="-Patch-Full", halves=True)
    monkeypatch.setattr(core, "run_shell_command", motioncor)
    one_at_a_time = _one_at_a_time(monkeypatch)
    parameters = _parameters(
        movie_motioncor_patch_x=5, movie_motioncor_patch_y=5, tomo_rec_generate_halves=True
    )

    core.align_tilt_movies_motioncor3(parameters, SERIES, ".tif")

    words = motioncor.commands[0].split()
    assert words[words.index("-Patch") + 1: words.index("-Patch") + 3] == ["5", "5"]
    assert words[words.index("-SplitSum") + 1] == "1"
    assert one_at_a_time == []
    for name in SERIES:
        assert Path(name + "_half1.avg").read_text() == "odd frames of " + name
        assert Path(name + "_half2.avg").read_text() == "even frames of " + name
        np.testing.assert_allclose(np.loadtxt(name + "_shifts.txt"), SHIFTS)


def test_tilts_with_different_frame_counts_get_their_own_run(scratch, monkeypatch):
    _stage(monkeypatch, frames={SERIES[0]: 8})
    motioncor = FakeMotionCor3()
    monkeypatch.setattr(core, "run_shell_command", motioncor)
    one_at_a_time = _one_at_a_time(monkeypatch)

    core.align_tilt_movies_motioncor3(_parameters(), SERIES, ".tif")

    assert len(motioncor.commands) == 2
    doses = sorted(
        command.split()[command.split().index("-FmDose") + 1] for command in motioncor.commands
    )
    assert doses == ["0.5", "1.0"]
    assert one_at_a_time == []
    assert all(os.path.exists(name + ".xf") for name in SERIES)


def test_tilt_left_out_by_motioncor_is_aligned_on_its_own(scratch, monkeypatch):
    _stage(monkeypatch)
    monkeypatch.setattr(core, "run_shell_command", FakeMotionCor3(skip=[SERIES[1]]))
    one_at_a_time = _one_at_a_time(monkeypatch)

    core.align_tilt_movies_motioncor3(_parameters(), SERIES, ".tif")

    assert one_at_a_time == [SERIES[1]]
    # its movie is still there for align_movie_frames() to read
    assert os.path.exists(SERIES[1] + ".tif")
    assert not os.path.exists(SERIES[1] + ".avg")
    assert os.path.exists(SERIES[0] + ".xf") and os.path.exists(SERIES[2] + ".xf")


def test_mrc_movies_are_aligned_one_at_a_time(scratch, monkeypatch):
    _stage(monkeypatch, suffix=".mrc")
    motioncor = FakeMotionCor3()
    monkeypatch.setattr(core, "run_shell_command", motioncor)
    one_at_a_time = _one_at_a_time(monkeypatch)

    core.align_tilt_movies_motioncor3(_parameters(), SERIES, ".mrc")

    assert motioncor.commands == []
    assert one_at_a_time == SERIES
    assert not os.path.exists("motioncor3_batch")


def test_eer_shifts_keep_one_row_per_integrated_frame(scratch, monkeypatch):
    _stage(monkeypatch, suffix=".eer")
    motioncor = FakeMotionCor3()
    monkeypatch.setattr(core, "run_shell_command", motioncor)
    one_at_a_time = _one_at_a_time(monkeypatch)

    core.align_tilt_movies_motioncor3(_parameters(movie_eer_frames=2), SERIES, ".eer")

    words = motioncor.commands[0].split()
    assert "-InEer" in words
    assert words[words.index("-Group") + 1] == "2"
    assert one_at_a_time == []
    np.testing.assert_allclose(np.loadtxt(SERIES[0] + "_shifts.txt"), SHIFTS[::2])


def test_a_crash_is_reported_and_the_work_folder_removed(scratch, monkeypatch):
    _stage(monkeypatch)
    monkeypatch.setattr(core, "run_shell_command", lambda command, **kwargs: ("", "Segmentation fault"))
    _one_at_a_time(monkeypatch)

    with pytest.raises(Exception, match="Segmentation fault"):
        core.align_tilt_movies_motioncor3(_parameters(), SERIES, ".tif")

    assert Path.cwd() == scratch
    assert not os.path.exists("motioncor3_batch")
    assert all(os.path.exists(name + ".tif") for name in SERIES)


def test_one_movie_run_still_reads_the_aln_file(scratch, monkeypatch):
    """The run on a single movie goes through the same helpers and has to come out as before."""
    name = SERIES[0]
    _stage(monkeypatch, names=[name])
    commands = []

    def motioncor(command, **kwargs):
        commands.append(command)
        Path(name + "_DWS.mrc").write_text("average of " + name)
        with open(name + ".aln", "w") as f:
            f.write("setting\n   stackSize: 64 64 4 1\n   patches: 0 0 0\n   throw: 0 0\n")
            f.write("#    Global Shift\n#---------------------\nglobalShift\n   stackID 0\n")
            for frame, (x, y) in enumerate(SHIFTS):
                f.write("%6d  %+8.3f  %+8.3f\n" % (frame, x, y))
        return "", ""

    monkeypatch.setattr(core, "run_shell_command", motioncor)
    monkeypatch.setattr(core.mrc, "read", lambda average: Path(average).read_text())

    assert core.align_movie_frames(_parameters(), name, ".tif") == "average of " + name

    words = commands[0].split()
    assert words[words.index("-InTiff") + 1] == f"../{name}.tif"
    assert words[words.index("-OutMrc") + 1] == f"{name}.mrc"
    assert "-OutAln" in words and "-Serial" not in words and "-LogDir" not in words
    assert words[words.index("-FmDose") + 1] == "1.0"
    np.testing.assert_allclose(np.loadtxt(name + ".xf")[:, 4:], SHIFTS / 2.0)
    assert not os.path.exists(name + ".tif") and not os.path.exists(name)


def test_option_is_on_by_default():
    import toml

    config = toml.load(Path(__file__).parent.parent / "config" / "pyp_config.toml")
    option = config["tabs"]["movie"]["motioncor_batch"]
    assert option["type"] == "bool"
    assert option["default"] is True


def test_pre_processing_can_reach_the_single_run_function():
    # read_tilt_series calls it as align.align_tilt_movies_motioncor3, so the package has to export it
    assert pyp.align.align_tilt_movies_motioncor3 is core.align_tilt_movies_motioncor3
    source = (Path(core.__file__).parents[1] / "preprocess" / "core.py").read_text()
    assert "align.align_tilt_movies_motioncor3(" in source


def _write_mrc(path, nx=8, ny=8, truncate=False):
    """A float MRC image, or one cut short as if the program writing it had been killed."""
    header = np.zeros(256, dtype=np.int32)
    header[:4] = [nx, ny, 1, 2]
    data = np.zeros(nx * ny, dtype=np.float32).tobytes()
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(data[: len(data) // 2] if truncate else data)


def test_tilts_are_split_over_runs_that_fit_in_memory(scratch, monkeypatch):
    names = [f"TS_01_{i:03d}_0.0" for i in range(7)]
    _stage(monkeypatch, suffix=".eer", names=names)
    # IMOD gives EER movies at 4x super-resolution; 4096 x 4096 x 343 frames take 5.75 GB once
    # loaded by MotionCor3, so half of 24 GB fits 2 of them
    monkeypatch.setattr(core, "get_image_dimensions", lambda movie: [16384, 16384, 343])
    monkeypatch.setenv("SLURM_MEM_PER_NODE", str(24 * 1024))
    motioncor = FakeMotionCor3()
    monkeypatch.setattr(core, "run_shell_command", motioncor)
    one_at_a_time = _one_at_a_time(monkeypatch)

    core.align_tilt_movies_motioncor3(_parameters(movie_eer_frames=1), names, ".eer")

    assert len(motioncor.commands) == 4
    assert one_at_a_time == []
    assert all(os.path.exists(name + ".avg") and not os.path.exists(name + ".eer") for name in names)


@pytest.mark.parametrize("sampling, gigabytes", [(1, 5.36), (2, 21.44), (3, 85.75)])
def test_loaded_eer_movie_follows_the_sampling(sampling, gigabytes):
    movie_bytes = core._motioncor3_loaded_movie_bytes(
        {"movie_eer_reduce": sampling}, [16384, 16384, 343], "movie.eer", ".eer"
    )
    assert movie_bytes / 1024**3 == pytest.approx(gigabytes, abs=0.01)


def test_movies_per_run():
    gigabyte = 1024**3
    assert core._motioncor3_movies_per_run(6 * gigabyte, 48 * gigabyte) == 4
    assert core._motioncor3_movies_per_run(60 * gigabyte, 48 * gigabyte) == 1
    assert core._motioncor3_movies_per_run(6 * gigabyte, None) is None


def test_job_memory_comes_from_slurm(monkeypatch):
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "49152")
    assert core._job_memory() == 48 * 1024**3
    monkeypatch.delenv("SLURM_MEM_PER_NODE")
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "4096")
    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "12")
    assert core._job_memory() == 48 * 1024**3


def test_a_killed_run_keeps_the_finished_tilts(scratch, monkeypatch):
    _stage(monkeypatch)
    one_at_a_time = _one_at_a_time(monkeypatch)

    def killed(command, **kwargs):
        words = command.split()
        results = words[words.index("-OutMrc") + 1]
        # the first tilt was saved, the second was being saved when the run was killed
        _write_mrc(os.path.join(results, SERIES[0] + "_DWS.mrc"))
        _write_log(os.path.join(results, SERIES[0] + "-Full.log"), "-Full")
        _write_mrc(os.path.join(results, SERIES[1] + "_DWS.mrc"), truncate=True)
        _write_log(os.path.join(results, SERIES[1] + "-Full.log"), "-Full")
        return "", "TIFFReadDirectory: Warning, Unknown field with tag 65001 (0xfde9) encountered.\nKilled\n"

    monkeypatch.setattr(core, "run_shell_command", killed)

    core.align_tilt_movies_motioncor3(_parameters(), SERIES, ".tif")

    assert one_at_a_time == SERIES[1:]
    assert os.path.exists(SERIES[0] + ".avg") and os.path.exists(SERIES[0] + ".xf")
    assert not os.path.exists(SERIES[0] + ".tif")
    assert all(os.path.exists(name + ".tif") for name in SERIES[1:])
    assert not os.path.exists("motioncor3_batch")


def test_libtiff_warnings_are_left_out_of_the_error():
    error = "TIFFReadDirectory: Warning, Unknown field with tag 65002 (0xfdea) encountered.\n" * 3 + "Segmentation fault\n"
    assert core._motioncor3_error(error) == "Segmentation fault"
