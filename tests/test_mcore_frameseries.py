import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# warptools <-> frealign import cycle: frealign must load first.
import pyp.refine.frealign.frealign  # noqa: F401,E402
from pyp.postprocess import warptools as wt  # noqa: E402
from pyp.postprocess import warptools_fs as fs  # noqa: E402


PARTICLES = """\
# version 50001

data_optics

loop_
_rlnOpticsGroup #1
_rlnMicrographOriginalPixelSize #2
_rlnImagePixelSize #3
_rlnImageSize #4
1  1.000000  2.000000  128

# version 50001

data_particles

loop_
_rlnMicrographName #1
_rlnCoordinateX #2
_rlnCoordinateY #3
_rlnAngleRot #4
_rlnAngleTilt #5
_rlnAnglePsi #6
_rlnOriginXAngst #7
_rlnOriginYAngst #8
_rlnRandomSubset #9
_rlnOpticsGroup #10
Micrographs/mov_a.mrc  100.000000  200.000000  10.0  20.0  30.0  4.0  -2.0  1  1
Micrographs/mov_b.mrc  300.000000  400.000000  11.0  21.0  31.0  0.0  0.0  2  1
"""


def test_native_frame_shifts_convert_xf_to_warp_angstrom():
    drift = pd.DataFrame(
        [[1, 0, 0, 1, 2.0, -1.0], [1, 0, 0, 1, 0.0, 0.0], [1, 0, 0, 1, -3.0, 4.0]],
        columns=["m00", "m01", "m02", "m03", "dx", "dy"],
    )
    shifts = fs.native_frame_shifts(drift, pixel_size=0.5)
    # M boxes a particle at (coordinate - GridMovement); the specimen sits at
    # (average - drift), so GridMovement is +drift on both axes.
    np.testing.assert_allclose(shifts, [[1.0, -0.5], [0.0, 0.0], [-1.5, 2.0]])


def test_native_frame_shifts_require_drift():
    with pytest.raises(ValueError):
        fs.native_frame_shifts(None, 1.0)


def test_native_ctf_uses_warp_mean_and_full_delta():
    ctf = pd.DataFrame(
        {"ctf": [0, 0, 21000.0, 19000.0, 45.0, 0, 0, 0, 0, 1, 300, 1, 3.5, 0]},
        index=["mean_df", "cc", "DF1", "DF2", "ANGAST", "ccc", "x", "y", "z",
               "pixel_size", "voltage", "magnification", "cccc", "counts"],
    )
    values = fs.native_ctf({"ctf": ctf})
    assert values["defocus"] == pytest.approx(2.0)
    assert values["delta"] == pytest.approx(0.2)
    assert values["angle"] == pytest.approx(45.0)
    assert values["resolution"] == pytest.approx(3.5)


def test_write_movie_xml_round_trip(tmp_path):
    shifts = np.array([[1.0, -1.0], [0.0, 0.0], [-1.0, 1.0]])
    ctf = {"defocus": 2.0, "delta": 0.2, "angle": 45.0, "resolution": 3.5}
    params = {"scope_pixel": 0.8, "scope_voltage": 300, "scope_cs": 2.7, "scope_wgh": 0.07}
    path = fs.write_movie_xml(tmp_path / "mov.xml", tmp_path / "frames", shifts, ctf, params)
    root = ET.parse(path).getroot()
    assert root.tag == "Movie"
    assert root.get("DataDirectory") == str(tmp_path / "frames")
    grid = root.find("GridMovementX")
    assert grid.get("Depth") == "3"
    assert [float(node.get("Value")) for node in grid] == [1.0, 0.0, -1.0]
    params_ctf = {node.get("Name"): node.get("Value") for node in root.find("CTF")}
    assert float(params_ctf["Defocus"]) == 2.0
    assert float(params_ctf["DefocusDelta"]) == 0.2
    assert float(params_ctf["PixelSize"]) == 0.8
    assert float(root.find("GridCTF/Node").get("Value")) == 2.0


def test_particle_sidecar_maps_movies_and_absorbs_origins(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "warp/frames").mkdir(parents=True)
    for name in ("mov_a.tif", "mov_b.tif"):
        (tmp_path / "warp/frames" / name).write_bytes(b"")
    star = tmp_path / "run_data.star"
    star.write_text(PARTICLES)
    path, angpix_coords, angpix_shifts = fs.mtools_particle_inputs(
        {"scope_pixel": 1.0, "data_bin": 2}, star)
    assert angpix_coords == 2.0
    assert angpix_shifts is None
    columns, rows = wt._read_star_loop_rows(path, "particles")
    first = dict(zip(columns, rows[0]))
    assert first["rlnMicrographName"] == "mov_a.tif"
    # center = coordinate - origin(A) / coordinate pixel
    assert float(first["rlnCoordinateX"]) == pytest.approx(98.0)
    assert float(first["rlnCoordinateY"]) == pytest.approx(201.0)
    assert float(first["rlnOriginXAngst"]) == 0.0
    # Original table untouched.
    assert "Micrographs/mov_a.mrc" in star.read_text()


def test_particle_sidecar_rejects_unknown_movie(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "warp/frames").mkdir(parents=True)
    (tmp_path / "warp/frames/mov_a.tif").write_bytes(b"")
    star = tmp_path / "run_data.star"
    star.write_text(PARTICLES)
    with pytest.raises(ValueError, match="mov_b"):
        fs.mtools_particle_inputs({"scope_pixel": 1.0}, star)


def test_spa_particles_need_both_halves(tmp_path):
    star = tmp_path / "run_data.star"
    star.write_text(PARTICLES.replace("0.0  0.0  2  1", "0.0  0.0  1  1"))
    with pytest.raises(ValueError, match="both"):
        fs.validate_spa_particles(star)


def test_import_counts_by_micrograph_and_half(tmp_path):
    star = tmp_path / "run_data.star"
    star.write_text(PARTICLES)
    assert fs.import_counts(star) == {"mov_a/1": 1, "mov_b/2": 1}


def test_mcore_iterate_frame_series_flags(monkeypatch):
    commands = []
    monkeypatch.setattr(wt, "_run_mcore_with_publishing", lambda p, command: commands.append(command))
    monkeypatch.setattr(wt, "_mcore_resource_options", lambda p: "")
    monkeypatch.setattr(wt, "_population_path", lambda p: "m/test.population")
    params = {
        "micromon_block": "sp-mcore-refine",
        "mcore_refine_iter": 3,
        "mcore_refine_doming": True,
        "mcore_refine_stageangles": True,
        "mcore_refine_volumewarp": "1x1x1x20",
        "mcore_refine_tiltmovies": True,
        "mcore_refine_particles": True,
    }
    wt.mcore_iterate(params)
    command = commands[0]
    assert "--refine_doming" in command and "--refine_particles" in command
    for flag in ("--refine_stageangles", "--refine_volumewarp", "--refine_tiltmovies"):
        assert flag not in command


def test_frame_series_mode_detection():
    assert wt.mcore_frame_series({"micromon_block": "sp-mcore-refine"})
    assert not wt.mcore_frame_series({"micromon_block": "tomo-mcore-refine", "data_mode": "spr"})
    assert wt.mcore_frame_series({"data_mode": "spr"})
    assert wt._chained_mcore_source_rel("ds", wt._mcore_series_dir({"micromon_block": "sp-mcore-refine"})) \
        == "../warp/warp_frameseries/ds.source"
    assert wt._chained_mcore_source_rel("ds") == "../warp/warp_tiltseries/ds.source"


def _exposure(command):
    return command.split("--exposure ", 1)[1].split()[0]


def test_frameseries_settings_pass_dose_per_frame_when_frames_known(monkeypatch):
    monkeypatch.setattr(wt, "_warp_import_options", lambda parameters: "")
    params = {"scope_pixel": 0.66, "scope_dose_rate": 38.0}
    command = wt.frameseries_settings_command(params, "warp/frames", "out.settings", "*.tif", frames=38)
    # Negative --exposure is the dose per frame; Warp then stores DosePerAngstromFrame = +1.
    assert float(_exposure(command)) == pytest.approx(-1.0)


def test_frameseries_settings_keep_overall_exposure_without_frames(monkeypatch):
    monkeypatch.setattr(wt, "_warp_import_options", lambda parameters: "")
    params = {"scope_pixel": 0.66, "scope_dose_rate": 50.0}
    command = wt.frameseries_settings_command(params, "warp/frames", "out.settings", "*.tif")
    assert float(_exposure(command)) == pytest.approx(50.0)


@pytest.mark.parametrize("dose", [None, 0, 0.0])
def test_frameseries_settings_keep_unset_dose(monkeypatch, dose):
    monkeypatch.setattr(wt, "_warp_import_options", lambda parameters: "")
    params = {"scope_pixel": 0.66, "scope_dose_rate": dose}
    command = wt.frameseries_settings_command(params, "warp/frames", "out.settings", "*.tif", frames=38)
    assert _exposure(command) == str(dose)
