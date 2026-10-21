import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.postprocess.warptools import (
    _centered_angst_to_tomo_pixels,
    _mtools_coords_angpix,
    _mtools_particle_inputs,
    _mtools_particles_star,
    _read_star_loop_rows,
)

# Warp ts_export_particles table: rlnCoordinateX is in rlnImagePixelSize
# (subtomogram) pixels, and MTools' default scaling already matches that.
WARP_EXPORT = """\
data_optics

loop_
_rlnOpticsGroup #1
_rlnTomoTiltSeriesPixelSize #2
_rlnImagePixelSize #3
1  0.789400  4.062500

data_particles

loop_
_rlnTomoName #1
_rlnCoordinateX #2
_rlnCoordinateY #3
_rlnCoordinateZ #4
2Dvs3D_53-23.tomostar  503.661000  886.071000  52.853000
"""


PARTICLES = """\
data_optics

loop_
_rlnOpticsGroup #1
_rlnTomoTiltSeriesPixelSize #2
1  2.100000

data_particles

loop_
_rlnTomoName #1
_rlnCenteredCoordinateXAngst #2
_rlnCenteredCoordinateYAngst #3
_rlnCenteredCoordinateZAngst #4
_rlnAngleRot #5
_rlnAngleTilt #6
_rlnAnglePsi #7
_rlnOriginXAngst #8
tilt1.tomostar  -2652.30000  4554.900000  -100.80000  -52.31249  122.399767  90.886278  9.785727
"""

TOMOGRAMS = """\
data_global

loop_
_rlnTomoName #1
_rlnTomoSizeX #2
_rlnTomoSizeY #3
_rlnTomoSizeZ #4
_rlnTomoHand #5
_rlnTomoTiltSeriesPixelSize #6
tilt1.tomostar  4080  5760  3072  -1.000000  2.10000
"""


def test_centered_angst_round_trip():
    assert _centered_angst_to_tomo_pixels(-2652.3, 4080, 2.1) == 777.0


def test_mtools_sidecar_adds_pixel_coordinates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    relion = tmp_path / "relion"
    relion.mkdir()
    source = relion / "run_data.star"
    source.write_text(PARTICLES)
    (relion / "dataset_tomograms.star").write_text(TOMOGRAMS)
    original = source.read_text()

    dest = _mtools_particles_star({}, source)

    assert dest == "m/particles_mtools.star"
    assert source.read_text() == original
    columns, rows = _read_star_loop_rows(dest, "particles")
    assert columns.index("rlnCoordinateX") == columns.index("rlnTomoName") + 1
    row = dict(zip(columns, rows[0]))
    assert float(row["rlnCoordinateX"]) == 777.0
    assert float(row["rlnCoordinateY"]) == _centered_angst_to_tomo_pixels(4554.9, 5760, 2.1)
    assert float(row["rlnCoordinateZ"]) == _centered_angst_to_tomo_pixels(-100.8, 3072, 2.1)
    assert row["rlnOriginXAngst"] == "9.785727"
    assert "rlnCenteredCoordinateXAngst" in columns
    optics, _ = _read_star_loop_rows(dest, "optics")
    assert "rlnTomoTiltSeriesPixelSize" in optics


def test_existing_pixel_coordinates_are_not_rewritten(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "run_data.star"
    source.write_text(
        "data_particles\n\nloop_\n_rlnCoordinateX #1\n_rlnCoordinateY #2\n_rlnTomoName #3\n"
        "10  20  tilt1.tomostar\n"
    )
    assert _mtools_particles_star({}, source) == str(source)
    assert not Path("m/particles_mtools.star").exists()


def test_warp_export_table_keeps_mtools_default_coordinate_scaling(tmp_path, monkeypatch):
    # Regression: passing --angpix_coords 0.7894 for this table shrank every
    # coordinate by the subtomogram binning and turned a 6 A map into 22 A.
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "run_data.star"
    source.write_text(WARP_EXPORT)
    star_path, angpix_coords = _mtools_particle_inputs({"scope_pixel": 0.7894}, source)
    assert star_path == str(source)
    assert angpix_coords is None


def test_sidecar_gets_tilt_series_coordinate_scaling(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    relion = tmp_path / "relion"
    relion.mkdir()
    source = relion / "run_data.star"
    source.write_text(PARTICLES)
    (relion / "dataset_tomograms.star").write_text(TOMOGRAMS)
    star_path, angpix_coords = _mtools_particle_inputs({}, source)
    assert star_path == "m/particles_mtools.star"
    assert angpix_coords == 2.1


def test_coords_angpix_is_tilt_series_pixel_not_subtomogram_pixel(tmp_path):
    # Binned subtomograms: rlnImagePixelSize 8.4 but coordinates are in 2.1 A pixels.
    source = tmp_path / "run_data.star"
    source.write_text(
        "data_optics\n\nloop_\n_rlnOpticsGroup #1\n_rlnTomoTiltSeriesPixelSize #2\n"
        "_rlnImagePixelSize #3\n1  2.100000  8.400000\n2  2.100000  8.400000\n\n"
        "data_particles\n\nloop_\n_rlnCoordinateX #1\n_rlnTomoName #2\n10  tilt1.tomostar\n"
    )
    assert _mtools_coords_angpix({}, source) == 2.1


def test_coords_angpix_falls_back_to_scope_pixel(tmp_path):
    source = tmp_path / "run_data.star"
    source.write_text("data_particles\n\nloop_\n_rlnCoordinateX #1\n10\n")
    assert _mtools_coords_angpix({"scope_pixel": 1.35}, source) == 1.35
    assert _mtools_coords_angpix({}, source) is None


def test_coords_angpix_refuses_mixed_pixel_sizes(tmp_path):
    source = tmp_path / "run_data.star"
    source.write_text(
        "data_optics\n\nloop_\n_rlnOpticsGroup #1\n_rlnTomoTiltSeriesPixelSize #2\n"
        "1  2.100000\n2  1.350000\n\ndata_particles\n\nloop_\n_rlnCoordinateX #1\n10\n"
    )
    assert _mtools_coords_angpix({}, source) is None
