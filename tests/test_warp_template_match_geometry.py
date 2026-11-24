"""Geometry of importing WarpTools template-matching picks into nextPYP."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.analysis.geometry import relion_rotation_matrix
from pyp.postprocess.tomo_geometry import (
    SWAP_YZ,
    WARP_REFLECTION,
    WARP_TEMPLATE_FLIP,
    centered_native_position,
    warp_hand_matches_rec,
    warp_to_rec_file_matrix,
    warp_matching_coords_are_normalized,
    warp_matching_to_native_pick,
    warp_matching_to_rec_file_angles,
    warp_volume_to_rec_file,
)

def _forward(picks, tomo, binning, native_angpix, warp_dims, warp_px):
    """The transform write_native_picks_to_warp_matching applies (pixels at pick_angpix)."""
    pick_angpix = native_angpix * binning
    native_dims = np.asarray(tomo, dtype=float) * binning
    centered = centered_native_position(picks, pick_angpix, native_dims, native_angpix)
    return (np.asarray(warp_dims) * warp_px / 2 + centered * [1, 1, -1]) / pick_angpix


@pytest.mark.parametrize("tomo", [(512, 720, 150), (511, 719, 151), (400, 400, 97)])
@pytest.mark.parametrize("binning", [4, 8, 6.5])
def test_inverse_of_export_transform(tomo, binning):
    rng = np.random.default_rng(0)
    native_angpix, warp_px = 1.5788, 0.7894
    pick_angpix = native_angpix * binning
    warp_dims = np.ceil(np.asarray(tomo) * binning * native_angpix / warp_px)
    picks = rng.uniform(0, 1, (50, 3)) * tomo

    matching = _forward(picks, tomo, binning, native_angpix, warp_dims, warp_px)
    back = warp_matching_to_native_pick(matching, warp_dims, warp_px, tomo, pick_angpix,
                                        coords_angpix=pick_angpix)
    assert back == pytest.approx(picks, abs=1e-9)

    normalized = matching * pick_angpix / (warp_dims * warp_px)
    assert warp_matching_coords_are_normalized(normalized)
    back = warp_matching_to_native_pick(normalized, warp_dims, warp_px, tomo, pick_angpix)
    assert back == pytest.approx(picks, abs=1e-9)


def test_normalized_detection():
    assert warp_matching_coords_are_normalized([[0.0, 0.5, 1.0]])
    assert not warp_matching_coords_are_normalized([[12.0, 0.5, 0.2]])
    assert not warp_matching_coords_are_normalized(np.empty((0, 3)))


def test_frames_and_hands():
    assert warp_to_rec_file_matrix(True) == pytest.approx(SWAP_YZ @ WARP_REFLECTION)
    assert warp_to_rec_file_matrix(False) == pytest.approx(SWAP_YZ)
    assert warp_hand_matches_rec(True) and not warp_hand_matches_rec(False)


@pytest.mark.parametrize("mirrored", [True, False])
def test_positions_follow_volume_frame(mirrored):
    # A Warp voxel and the pyp box pick of the same point: file = M warp, box = S file.
    tomo, pick_angpix = np.array([50.0, 70.0, 20.0]), 10.0
    rng = np.random.default_rng(3)
    centered_warp = rng.uniform(-15, 15, (10, 3))
    normalized = (centered_warp + tomo / 2) / tomo
    box = warp_matching_to_native_pick(normalized, tomo, pick_angpix, tomo, pick_angpix,
                                       mirrored=mirrored)
    expected = (SWAP_YZ @ warp_to_rec_file_matrix(mirrored) @ centered_warp.T).T + tomo / 2
    assert box == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("mirrored", [True, False])
def test_angles_place_template_like_density(mirrored):
    # Warp matched template T (flipped along X when hands differ); the pyp pose must
    # map the user's template vector v where Warp's pose put the matched one.
    rng = np.random.default_rng(1)
    angles = np.column_stack([rng.uniform(-180, 180, 20), rng.uniform(0, 180, 20),
                              rng.uniform(-180, 180, 20)])
    converted = warp_matching_to_rec_file_angles(angles, mirrored=mirrored)
    matrix = warp_to_rec_file_matrix(mirrored)
    flip = np.eye(3) if warp_hand_matches_rec(mirrored) else WARP_TEMPLATE_FLIP
    vector = np.array([0.3, -0.7, 0.65])
    for warp, rec in zip(angles, converted):
        # point v of the user's template sits at flip v in the template Warp matched
        expected = matrix @ (relion_rotation_matrix(*warp) @ (flip @ vector))
        assert relion_rotation_matrix(*rec) @ vector == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("mirrored", [True, False])
@pytest.mark.parametrize("shape", [(5, 6, 7), (6, 4, 3)])
def test_volume_resampling_matches_point_transform(shape, mirrored):
    rng = np.random.default_rng(2)
    warp = rng.normal(size=shape)
    rec = warp_volume_to_rec_file(warp, mirrored)
    nz, ny, nx = shape
    assert rec.shape == (ny, nz, nx)
    center_w = (np.array([nx, ny, nz]) - 1) / 2
    center_f = (np.array([nx, nz, ny]) - 1) / 2
    for wz, wy, wx in np.ndindex(shape):
        # rec array index is (fz, fy, fx); positions are centered (x, y, z)
        f = warp_to_rec_file_matrix(mirrored) @ (np.array([wx, wy, wz]) - center_w) + center_f
        fx, fy, fz = np.rint(f).astype(int)
        assert rec[fz, fy, fx] == warp[wz, wy, wx]


def test_select_and_read_star(tmp_path):
    from pyp.detect.warp_tm import read_warp_matching_star, select_picks

    star = tmp_path / "TS_1_10.00Apx_nextpyp.star"
    star.write_text(
        "\ndata_\n\nloop_\n_rlnCoordinateX #1\n_rlnCoordinateY #2\n_rlnCoordinateZ #3\n"
        "_rlnAngleRot #4\n_rlnAngleTilt #5\n_rlnAnglePsi #6\n_rlnMicrographName #7\n"
        "_rlnAutopickFigureOfMerit #8\n"
        "  0.1  0.2  0.3  10  20  30  TS_1.tomostar  2.5\n"
        "  0.4  0.5  0.6  40  50  60  TS_1.tomostar  7.0\n"
        "  0.7  0.8  0.9  70  80  90  TS_1.tomostar  3.0\n"
    )
    columns, rows = read_warp_matching_star(star)
    assert columns[0] == "rlnCoordinateX" and columns[-1] == "rlnAutopickFigureOfMerit"
    assert len(rows) == 3
    scores = [float(row[-1]) for row in rows]
    assert list(select_picks(scores, 3.0, 0)) == [1, 2]
    assert list(select_picks(scores, 0.0, 2)) == [1, 2]
    assert list(select_picks(scores, 10.0, 0)) == []


@pytest.mark.parametrize("user_flip,hand_matches,expected", [
    (False, True, False), (False, False, True), (True, True, True), (True, False, False),
])
def test_template_flip_follows_hand(tmp_path, user_flip, hand_matches, expected):
    from pyp.detect.warp_tm import template_match_options

    parameters = {"tomo_pick_rad": 65.0, "tomo_pick_warp_template_flip": user_flip}
    options = template_match_options(parameters, 10.0, tmp_path / "t.mrc", 1.0, hand_matches=hand_matches)
    assert ("--template_flip" in options) == expected
    assert "--template_diameter 130" in options


@pytest.mark.parametrize("mirrored", [True, False])
def test_rec_file_to_warp_volume_is_inverse(mirrored):
    from pyp.postprocess.tomo_geometry import rec_file_to_warp_volume

    rec = np.random.default_rng(4).normal(size=(6, 5, 7))
    warp = rec_file_to_warp_volume(rec, mirrored)
    assert warp.shape == (5, 6, 7)
    assert warp_volume_to_rec_file(warp, mirrored) == pytest.approx(rec)


def test_sparse_placeholder_mrc(tmp_path):
    import struct

    from pyp.detect.warp_tm import write_sparse_mrc

    path = tmp_path / "avg.mrc"
    write_sparse_mrc(path, 64, 48, 3, 1.5)
    raw = path.read_bytes()
    nx, ny, nz, mode, _, _, _, mx = struct.unpack("<8i", raw[:32])
    xlen = struct.unpack("<f", raw[40:44])[0]
    assert (nx, ny, nz, mode) == (64, 48, 3, 2)
    assert xlen / mx == pytest.approx(1.5)
    assert raw[208:211] == b"MAP"
    assert len(raw) == 1024 + 64 * 48 * 3 * 4
    assert not any(raw[1024:])
