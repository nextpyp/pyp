import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.analysis.geometry import relion_rotation_matrix
from pyp.postprocess.warptools import (
    _centered_angst_to_tomo_pixels,
    _mtools_coords_angpix,
    _mtools_particle_inputs,
    _mtools_particles_star,
    _read_star_loop_rows,
)

# Pixel-only Warp output is not an authoritative refined RELION first-M pose.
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
_rlnImagePixelSize #3
1  2.100000  8.400000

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
_rlnOriginYAngst #9
_rlnOriginZAngst #10
_rlnTomoSubtomogramRot #11
_rlnTomoSubtomogramTilt #12
_rlnTomoSubtomogramPsi #13
_rlnRandomSubset #14
_rlnOpticsGroup #15
_rlnTomoParticleId #16
tilt1.tomostar -2652.3 4554.9 -100.8 0 90 0 9.785727 0 0 {sub_rot} 0 0 {half} 1 7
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


@pytest.fixture
def first_import(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("relion").mkdir()
    source = Path("relion/run_data.star")
    source.write_text(PARTICLES.format(sub_rot=0, half=1))
    Path("relion/dataset_tomograms.star").write_text(TOMOGRAMS)
    Path("warp").mkdir()
    Path("warp/warp_tiltseries.settings").write_text(
        '<Settings><Import><Param Name="PixelSize" Value="2.1"/></Import><Tomo>'
        '<Param Name="DimensionsX" Value="4080"/>'
        '<Param Name="DimensionsY" Value="5760"/>'
        '<Param Name="DimensionsZ" Value="3072"/></Tomo></Settings>'
    )
    return source


def test_centered_angst_round_trip():
    assert _centered_angst_to_tomo_pixels(-2652.3, 4080, 2.1) == 777.0


@pytest.mark.parametrize("sub_rot, half, expected_center, expected_basis", [
    (0, 1, [-2652.3 - 9.785727, 4554.9, -100.8],
     [[0, 0, -1], [0, 1, 0], [1, 0, 0]]),
    (90, 2, [-2652.3, 4554.9 + 9.785727, -100.8],
     [[0, 1, 0], [0, 0, 1], [1, 0, 0]]),
])
def test_mtools_sidecar_absorbs_origin_and_full_basis(
    first_import, sub_rot, half, expected_center, expected_basis
):
    # RELION A=(0,90,0); S=(90,0,0) turns +X origin toward -Y.
    # The explicit matrices distinguish S @ A from A @ S.
    source = first_import
    source.write_text(PARTICLES.format(sub_rot=sub_rot, half=half))
    original = source.read_bytes()

    dest = _mtools_particles_star({}, source)

    assert dest == "m/particles_mtools.star"
    assert source.read_bytes() == original
    columns, rows = _read_star_loop_rows(dest, "particles")
    assert len(rows) == 1
    row = dict(zip(columns, rows[0]))
    expected_pixels = np.array(expected_center) / 2.1 + np.array([2040, 2880, 1536])
    np.testing.assert_allclose(
        [float(row["rlnCoordinate" + axis]) for axis in "XYZ"], expected_pixels,
        atol=1e-8, rtol=0,
    )
    np.testing.assert_allclose(
        [float(row["rlnCenteredCoordinate" + axis + "Angst"]) for axis in "XYZ"],
        expected_center, atol=1e-8, rtol=0,
    )
    for axis in "XYZ":
        assert float(row["rlnOrigin" + axis + "Angst"]) == 0
    for axis in ("Rot", "Tilt", "Psi"):
        assert float(row["rlnTomoSubtomogram" + axis]) == 0
    actual_basis = relion_rotation_matrix(*[float(row["rlnAngle" + axis])
                                           for axis in ("Rot", "Tilt", "Psi")])
    np.testing.assert_allclose(actual_basis, expected_basis, atol=1e-9, rtol=0)
    assert row["rlnRandomSubset"] == str(half)
    assert row["rlnTomoParticleId"] == "7"
    assert row["rlnTomoName"] == "tilt1.tomostar"
    assert row["rlnOpticsGroup"] == "1"
    assert _read_star_loop_rows(dest, "optics") == _read_star_loop_rows(source, "optics")


def test_existing_pixel_coordinates_require_a_complete_refined_pose(first_import):
    source = first_import
    source.write_text(
        "data_particles\n\nloop_\n_rlnCoordinateX #1\n_rlnCoordinateY #2\n"
        "_rlnCoordinateZ #3\n_rlnTomoName #4\n10 20 30 tilt1.tomostar\n"
    )
    original = source.read_bytes()
    with pytest.raises(RuntimeError, match="missing rlnCenteredCoordinateXAngst"):
        _mtools_particles_star({}, source)
    assert source.read_bytes() == original
    assert not Path("m/particles_mtools.star").exists()


def test_existing_pixel_coordinates_are_rebuilt_from_refined_pose(first_import):
    source = first_import
    source.write_text(source.read_text().replace(
        "_rlnTomoParticleId #16\n",
        "_rlnTomoParticleId #16\n_rlnCoordinateX #17\n"
        "_rlnCoordinateY #18\n_rlnCoordinateZ #19\n",
    ).rstrip() + " 10 20 30\n")
    original = source.read_bytes()

    dest = _mtools_particles_star({}, source)

    columns, rows = _read_star_loop_rows(dest, "particles")
    row = dict(zip(columns, rows[0]))
    expected = np.array([-2652.3 - 9.785727, 4554.9, -100.8]) / 2.1 + [2040, 2880, 1536]
    np.testing.assert_allclose([float(row["rlnCoordinate" + axis]) for axis in "XYZ"],
                               expected, atol=1e-8, rtol=0)
    assert all(columns.count("rlnCoordinate" + axis) == 1 for axis in "XYZ")
    assert source.read_bytes() == original


def test_raw_warp_export_is_not_a_refined_first_m_pose(first_import):
    source = first_import
    source.write_text(WARP_EXPORT.replace("2Dvs3D_53-23", "tilt1"))
    original = source.read_bytes()
    with pytest.raises(RuntimeError, match="missing rlnCenteredCoordinateXAngst"):
        _mtools_particle_inputs({"scope_pixel": 0.7894}, source)
    assert source.read_bytes() == original
    assert not Path("m/particles_mtools.star").exists()


def test_sidecar_gets_explicit_coordinate_not_image_sampling(first_import):
    # Actual referenced coordinates use 2.1 Å; images use 8.4 Å. Neither the
    # detector scope_pixel nor MTools' default may rescale this physical point.
    star_path, angpix_coords = _mtools_particle_inputs({"scope_pixel": 0.7894}, first_import)
    assert star_path == "m/particles_mtools.star"
    assert angpix_coords == 2.1
    columns, rows = _read_star_loop_rows(star_path, "particles")
    row = dict(zip(columns, rows[0]))
    assert float(row["rlnCoordinateX"]) == pytest.approx((-2652.3 - 9.785727) / 2.1 + 2040)


@pytest.mark.parametrize("old, new", [('Value="4080"', 'Value="4081"'),
                                     ('Value="2.1"', 'Value="2.2"')])
def test_sidecar_rejects_mismatched_fresh_m_grid(first_import, old, new):
    settings = Path("warp/warp_tiltseries.settings")
    settings.write_text(settings.read_text().replace(old, new))
    original = first_import.read_bytes()
    with pytest.raises(ValueError, match="RELION coordinate grid disagrees.*tilt1"):
        _mtools_particle_inputs({}, first_import)
    assert first_import.read_bytes() == original
    assert not Path("m/particles_mtools.star").exists()


def test_coords_angpix_uses_referenced_grid_not_image_pixel(first_import):
    # An unrelated tomogram must not influence this collection's coordinate scale.
    Path("relion/dataset_tomograms.star").write_text(
        TOMOGRAMS + "unused.tomostar 4080 5760 3072 -1 1.35\n"
    )
    assert _mtools_coords_angpix({"scope_pixel": 0.7894}, first_import) == 2.1


@pytest.mark.parametrize("parameters", [{}, {"scope_pixel": 1.35}])
def test_coords_angpix_requires_matching_tomograms(first_import, parameters):
    Path("relion/dataset_tomograms.star").unlink()
    with pytest.raises(ValueError, match="First M import requires its matching tomogram STAR"):
        _mtools_coords_angpix(parameters, first_import)


def test_coords_angpix_refuses_mixed_referenced_pixel_sizes(first_import):
    original = first_import.read_text()
    first_import.write_text(original + original.splitlines()[-1].replace("tilt1", "tilt2") + "\n")
    Path("relion/dataset_tomograms.star").write_text(
        TOMOGRAMS + "tilt2.tomostar 4080 5760 3072 -1 1.35\n"
    )
    with pytest.raises(ValueError, match="one positive coordinate pixel size per collection"):
        _mtools_coords_angpix({}, first_import)
