import os
import sys
from pathlib import Path

import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pyp.detect  # noqa: F401  (break the warptools <-> refine circular import)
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
    # An MRC wearing a .tif name has to be rejected, so it needs its own path;
    # writing it over tilt.tif would clobber the real TIFF above.
    disguised = _write_fake_mrc(tmp_path / "disguised.tif")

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


def test_warp_export_diameter_uses_particle_rad():
    assert warptools._warp_export_diameter({"particle_rad": 65}) == 130


def test_warp_export_diameter_falls_back_to_pick_radius():
    assert warptools._warp_export_diameter({"tomo_pick_rad": 80.0}) == 160.0
    assert warptools._warp_export_diameter({"tomo_spk_rad": 50}) == 100


def test_warp_export_diameter_prefers_particle_rad_over_pick():
    assert warptools._warp_export_diameter(
        {"particle_rad": 65, "tomo_pick_rad": 80}
    ) == 130


def test_native_tomo_dimensions_describe_the_reconstruction_not_the_images(
    tmp_path, monkeypatch
):
    # A 4092 px wide tilt image reconstructs to 340 binned voxels, so the frame
    # the picks live in is 4080 px wide. Reporting the image width instead puts
    # every crop 6 px off in every tilt.
    class _Metadata:
        def __init__(self, *args, **kwargs):
            self.data = {
                "tomo": [[340, 480, 256]],
                "global_ctf": [[0] * 6 + [4092, 5760, 3072]],
                "image": None,
            }

    monkeypatch.setattr(warptools, "LocalMetadata", _Metadata)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pkl").mkdir()
    (tmp_path / "pkl" / "tilt1.pkl").touch()

    parameters = {"tomo_rec_binning": 12, "tomo_rec_thickness": 3072}
    assert warptools._native_tomo_dimensions(parameters, ["tilt1"]) == "4080x5760x3072"


def _correction_parameters(monkeypatch):
    monkeypatch.setattr(
        warptools, "_native_tomo_dimensions", lambda *args: "4080x5760x3072"
    )
    return {
        "scope_pixel": 2.1,
        "tomo_rec_binning": 12,
        "extract_bin": 4,
        "data_bin": 1,
    }


def test_pick_frame_correction_spans_one_output_pixel(monkeypatch):
    # 4080 tilt-image pixels are 1020 output pixels; Warp spreads the pick range
    # over 1019 of them, so a pick at the edge of the tomogram has to move half an
    # output pixel to be cropped where the native extraction crops it.
    monkeypatch.setattr(warptools, "WARP_PICK_CROP_OFFSET_OUTPUT_PX", (0.0, 0.0, 0.0))
    parameters = _correction_parameters(monkeypatch)

    correction = warptools._native_pick_frame_correction(parameters, ["tilt1"])
    centres = [centre for centre, _, _ in correction]
    assert centres == [170.0, 240.0, 128.0]

    edge = [{"x": 340.0, "y": 480.0, "z": 256.0}]
    warptools._apply_native_pick_frame_correction(edge, correction)
    # One third of an output pixel per binned voxel, so half an output pixel is 1/6.
    assert edge[0]["x"] == pytest.approx(340.0 - 1.0 / 6.0, abs=1e-6)
    assert edge[0]["y"] == pytest.approx(480.0 - 1.0 / 6.0, abs=1e-6)
    assert edge[0]["z"] == pytest.approx(256.0 - 1.0 / 6.0, abs=1e-6)


def test_pick_frame_correction_leaves_the_tomogram_centre_alone(monkeypatch):
    monkeypatch.setattr(warptools, "WARP_PICK_CROP_OFFSET_OUTPUT_PX", (0.0, 0.0, 0.0))
    parameters = _correction_parameters(monkeypatch)

    correction = warptools._native_pick_frame_correction(parameters, ["tilt1"])
    centre = [{"x": 170.0, "y": 240.0, "z": 128.0}]
    warptools._apply_native_pick_frame_correction(centre, correction)
    assert centre[0] == pytest.approx({"x": 170.0, "y": 240.0, "z": 128.0})


def test_pick_frame_correction_applies_a_configured_crop_offset(monkeypatch):
    monkeypatch.setattr(warptools, "WARP_PICK_CROP_OFFSET_OUTPUT_PX", (0.6, 0.3, 0.0))
    parameters = _correction_parameters(monkeypatch)

    correction = warptools._native_pick_frame_correction(parameters, ["tilt1"])
    centre = [{"x": 170.0, "y": 240.0, "z": 128.0}]
    warptools._apply_native_pick_frame_correction(centre, correction)
    # Three output pixels to a binned voxel.
    assert centre[0]["x"] == pytest.approx(170.0 + 0.2)
    assert centre[0]["y"] == pytest.approx(240.0 + 0.1)
    assert centre[0]["z"] == pytest.approx(128.0)


def _particle(x, y, z):
    from pyp.inout.metadata.cistem_star_file import Particle

    return Particle(
        particle_index=0,
        shift_x=0.0,
        shift_y=0.0,
        shift_z=0.0,
        psi=0.0,
        theta=0.0,
        phi=0.0,
        x_position_3d=x,
        y_position_3d=y,
        z_position_3d=z,
        score=1.0,
        occ=1.0,
    )


_PARTICLES_STAR_HEADER = [
    "data_particles",
    "",
    "loop_",
    "_rlnTomoName #1",
    "_rlnTomoParticleId #2",
    "_rlnCoordinateX #3",
    "_rlnCoordinateY #4",
    "_rlnCoordinateZ #5",
    "_rlnAngleRot #6",
    "_rlnAngleTilt #7",
    "_rlnAnglePsi #8",
    "_rlnOriginXAngst #9",
    "_rlnOriginYAngst #10",
    "_rlnOriginZAngst #11",
]


def _write_particles_star(path, rows):
    """Write a data_particles loop from (particle_id, x, y, z) rows."""
    lines = list(_PARTICLES_STAR_HEADER)
    for particle_id, x, y, z in rows:
        lines.append(f"  TS_01.tomostar  {particle_id}  {x}  {y}  {z}  0  90  0  0  0  0")
    lines.append("")
    path.write_text("\n".join(lines))
    return path


def _particles_star(path, x, y, z):
    return _write_particles_star(path, [(1, x, y, z)])


_POSE_JOIN_PARAMETERS = {
    "scope_pixel": 1.35,
    "tomo_rec_binning": 8,
    "extract_bin": 2,
    "data_bin": 1,
}

# Four output pixels to a reconstructed voxel under _POSE_JOIN_PARAMETERS.
_POSE_JOIN_COORD_SCALE = 4


def _pose_join_star(path, picks):
    """Write a particles STAR from picks given in reconstructed voxels."""
    return _write_particles_star(
        path,
        [
            (index + 1, *(coord * _POSE_JOIN_COORD_SCALE for coord in pick))
            for index, pick in enumerate(picks)
        ],
    )


def _pose_join_refined(positions):
    """Build the parfile records for positions given in reconstructed voxels."""
    return {
        "TS_01": {
            index: _particle(*(coord * 8 for coord in position))
            for index, position in enumerate(positions)
        }
    }


# Picks spread over a tomogram, enough of them for the join statistics to apply.
_POSE_JOIN_PICKS = [
    (347, 253, 183),
    (400, 300, 150),
    (250, 400, 120),
    (500, 200, 90),
    (150, 150, 60),
    (600, 450, 170),
    (300, 100, 100),
    (450, 380, 140),
    (200, 320, 75),
    (520, 260, 160),
    (120, 420, 110),
    (380, 180, 130),
]

# Kelly Oct18-b4g1-TS-123, whose parfile comes from a subvolume-averaging
# parent: the 3D positions have been refined away from the picks and the Z frame
# is mirrored about the ~192 voxel thickness.
_KELLY_PICKS = [
    (270.63, 440.11, 36.31),
    (250.67, 370.21, 36.31),
    (252.67, 394.18, 44.27),
    (258.66, 320.28, 46.26),
    (360.46, 354.23, 48.25),
    (57.05, 346.25, 50.24),
    (238.69, 370.21, 52.23),
    (366.44, 344.25, 56.21),
]
_KELLY_REFINED = [
    (257.235, 437.929, 171.125),
    (254.589, 379.276, 139.300),
    (256.639, 401.679, 130.780),
    (266.085, 329.110, 140.555),
    (365.955, 364.597, 159.724),
    (71.453, 351.621, 146.316),
    (238.622, 373.432, 120.485),
    (369.406, 359.605, 124.130),
]


def test_pose_join_accepts_pick_quantization(tmp_path, monkeypatch):
    # The parfile keeps the unbinned position while the pick is the floored
    # reconstructed voxel, so the two disagree by a fraction of a voxel. nysbc
    # TS_01 particle 0 is 0.125 off in X and 0.750 in Y.
    monkeypatch.chdir(tmp_path)
    star = _pose_join_star(tmp_path / "particles.star", _POSE_JOIN_PICKS)
    refined = _pose_join_refined(
        [(x + 0.125, y + 0.750, z) for x, y, z in _POSE_JOIN_PICKS]
    )

    updated = warptools._apply_native_poses_to_particles_star(
        star, refined, _POSE_JOIN_PARAMETERS
    )
    assert updated == len(_POSE_JOIN_PICKS)


def test_pose_join_accepts_refined_positions_many_voxels_from_the_pick(tmp_path, monkeypatch):
    # Particle 5 sits 14 voxels from its pick in X, which is further than the
    # picks here are spaced apart, yet the order is correct and the export has to
    # go through. This is the join that the old exact-coordinate guard rejected.
    monkeypatch.chdir(tmp_path)
    star = _pose_join_star(tmp_path / "particles.star", _KELLY_PICKS)
    refined = _pose_join_refined(_KELLY_REFINED)

    updated = warptools._apply_native_poses_to_particles_star(
        star, refined, _POSE_JOIN_PARAMETERS
    )
    assert updated == len(_KELLY_PICKS)


def test_pose_join_rejects_a_reordered_parfile(tmp_path, monkeypatch):
    # The same picks, but each parfile record shifted onto a different particle,
    # which scatters the poses across the field instead of leaving them on their
    # own pick.
    monkeypatch.chdir(tmp_path)
    star = _pose_join_star(tmp_path / "particles.star", _POSE_JOIN_PICKS)
    half = len(_POSE_JOIN_PICKS) // 2
    refined = _pose_join_refined(_POSE_JOIN_PICKS[half:] + _POSE_JOIN_PICKS[:half])

    with pytest.raises(ValueError, match="not in the same order"):
        warptools._apply_native_poses_to_particles_star(
            star, refined, _POSE_JOIN_PARAMETERS
        )


def test_pose_join_rejects_a_reordered_parfile_on_dense_picks(tmp_path, monkeypatch):
    # A reorder has to be caught even when the picks are packed closer together
    # than refinement moves them, which is the regime the Kelly series are in.
    monkeypatch.chdir(tmp_path)
    star = _pose_join_star(tmp_path / "particles.star", _KELLY_PICKS)
    refined = _pose_join_refined(_KELLY_REFINED[4:] + _KELLY_REFINED[:4])

    with pytest.raises(ValueError, match="not in the same order"):
        warptools._apply_native_poses_to_particles_star(
            star, refined, _POSE_JOIN_PARAMETERS
        )


def _origin_of(star_path, row=0):
    """Read (OriginXAngst, OriginYAngst, OriginZAngst) from a data row."""
    rows = [
        line.split()
        for line in star_path.read_text().splitlines()
        if line.strip().startswith("TS_01")
    ]
    tokens = rows[row]
    return tuple(float(value) for value in tokens[8:11])


def test_pose_join_origin_absorbs_the_pick_quantization(tmp_path, monkeypatch):
    # Warp centres its crop on the whole voxel it was handed, so the origin has to
    # make up the fraction of a voxel refinement added, or the particle sits off by
    # up to half a pick voxel. Here that is 0.125 voxels in x and 0.750 in y, and a
    # reconstructed voxel is 8 * 1.35 = 10.8 A.
    monkeypatch.chdir(tmp_path)
    # Pinned, because the two halves would otherwise resolve the grid differently:
    # the shifted positions hold sub-pixel information and the exact ones do not.
    monkeypatch.setattr(warptools, "WARP_CROP_CENTRE_GRID", "none")
    star = _pose_join_star(tmp_path / "particles.star", _POSE_JOIN_PICKS)
    refined = _pose_join_refined(
        [(x + 0.125, y + 0.750, z) for x, y, z in _POSE_JOIN_PICKS]
    )
    warptools._apply_native_poses_to_particles_star(
        star, refined, _POSE_JOIN_PARAMETERS
    )
    shifted = _origin_of(star)

    exact = _pose_join_star(tmp_path / "exact.star", _POSE_JOIN_PICKS)
    warptools._apply_native_poses_to_particles_star(
        exact, _pose_join_refined(_POSE_JOIN_PICKS), _POSE_JOIN_PARAMETERS
    )
    unshifted = _origin_of(exact)

    sign = warptools.WARP_POSE_PICK_RESIDUAL_SIGN
    assert shifted[0] - unshifted[0] == pytest.approx(sign * 0.125 * 10.8, abs=1e-6)
    assert shifted[1] - unshifted[1] == pytest.approx(sign * 0.750 * 10.8, abs=1e-6)


def test_pose_join_origin_accounts_for_the_steered_crop(tmp_path, monkeypatch):
    # The STAR reports the native pick, but Warp cropped at the steered one, so a
    # refined position sitting exactly on its pick still needs an origin: the gap
    # between the two, which reaches about an output pixel at the tomogram edge.
    monkeypatch.chdir(tmp_path)
    # Pinned: these positions are all on the grid, so "auto" would snap the crop
    # centre and there would be no gap left to measure.
    monkeypatch.setattr(warptools, "WARP_CROP_CENTRE_GRID", "none")
    refined = _pose_join_refined(_POSE_JOIN_PICKS)
    correction = warptools._native_pick_frame_correction(_POSE_JOIN_PARAMETERS, [])

    steered = _pose_join_star(tmp_path / "steered.star", _POSE_JOIN_PICKS)
    warptools._apply_native_poses_to_particles_star(
        steered, refined, _POSE_JOIN_PARAMETERS
    )

    monkeypatch.setattr(
        warptools, "_native_pick_frame_correction", lambda *_: [(0.0, 1.0, 0.0)] * 3
    )
    plain = _pose_join_star(tmp_path / "plain.star", _POSE_JOIN_PICKS)
    warptools._apply_native_poses_to_particles_star(
        plain, refined, _POSE_JOIN_PARAMETERS
    )

    sign = warptools.WARP_POSE_PICK_RESIDUAL_SIGN
    for row, pick in enumerate(_POSE_JOIN_PICKS):
        for axis in range(2):
            centre, scale, offset = correction[axis]
            moved = centre + (pick[axis] - centre) * scale + offset - pick[axis]
            assert _origin_of(steered, row)[axis] - _origin_of(plain, row)[axis] == (
                pytest.approx(-sign * moved * 10.8, abs=1e-4)
            )


def test_auto_grid_sees_quantized_positions_as_having_no_sub_pixel():
    # 10304: every refined coordinate is a whole exported pixel, so the refinement
    # never moved a particle within one and there is no sub-pixel gap to carry.
    refined = _pose_join_refined(_POSE_JOIN_PICKS)
    assert warptools._positions_are_output_grid_quantized(
        refined, 8, _POSE_JOIN_COORD_SCALE
    )


def test_auto_grid_sees_refined_positions_as_having_sub_pixel():
    # nysbc: positions land between exported pixels, so the gap is real.
    refined = _pose_join_refined(
        [(x + 0.125, y + 0.125, z) for x, y, z in _POSE_JOIN_PICKS]
    )
    assert not warptools._positions_are_output_grid_quantized(
        refined, 8, _POSE_JOIN_COORD_SCALE
    )


def test_auto_grid_is_not_fooled_by_a_mostly_quantized_parfile():
    # A single genuinely refined particle in a quantized parfile still counts as
    # sub-pixel, so a real refinement is never mistaken for a quantized one.
    positions = list(_POSE_JOIN_PICKS)
    positions[0] = (positions[0][0] + 0.125, positions[0][1], positions[0][2])
    refined = _pose_join_refined(positions)
    assert not warptools._positions_are_output_grid_quantized(
        refined, 8, _POSE_JOIN_COORD_SCALE
    )


def test_auto_grid_must_be_resolved_before_snapping():
    with pytest.raises(ValueError, match="resolved by the caller"):
        warptools._snap_crop_centre(1.5, 4, "auto")


def test_pose_join_drops_picks_that_were_not_refined(tmp_path, monkeypatch):
    # nysbc: Warp exported every box pick, including ones the parfile dropped.
    monkeypatch.chdir(tmp_path)
    star = _write_particles_star(
        tmp_path / "particles.star",
        [(1, 1388, 1012, 732), (4194, 400, 400, 400)],
    )
    refined = {"TS_01": {0: _particle(347.125 * 8, 253.000 * 8, 183.000 * 8)}}

    updated = warptools._apply_native_poses_to_particles_star(
        star, refined, _POSE_JOIN_PARAMETERS
    )
    assert updated == 1
    text = star.read_text()
    assert "4194" not in text
    assert "1  1388" in text


def _write_stack(path, depth, nx=4, ny=4):
    """A float32 MRC stack whose slice k is filled with the value k."""
    header = bytearray(1024)
    header[0:4] = int(nx).to_bytes(4, "little", signed=True)
    header[4:8] = int(ny).to_bytes(4, "little", signed=True)
    header[8:12] = int(depth).to_bytes(4, "little", signed=True)
    header[12:16] = (2).to_bytes(4, "little", signed=True)  # mode 2, float32
    header[36:40] = int(depth).to_bytes(4, "little", signed=True)  # mz
    header[48:52] = np.asarray(float(depth), dtype="<f4").tobytes()  # cella z
    header[208:212] = b"MAP "
    planes = [
        np.full((ny, nx), float(index), dtype="<f4").tobytes() for index in range(depth)
    ]
    path = Path(path)
    path.write_bytes(bytes(header) + b"".join(planes))
    return path


def _visible_frames_star(path, mask, image="stacks/p1.mrcs"):
    lines = [
        "data_particles",
        "",
        "loop_",
        "_rlnTomoName #1",
        "_rlnTomoParticleId #2",
        "_rlnImageName #3",
        "_rlnTomoVisibleFrames #4",
        f"  TS_01.tomostar  1  {image}  [{','.join(str(int(flag)) for flag in mask)}]",
        "",
    ]
    path = Path(path)
    path.write_text("\n".join(lines))
    return path


def _slice_values(path):
    data = np.fromfile(path, dtype="<f4", offset=1024)
    return sorted(set(data.tolist()))


def test_visible_frames_trims_a_full_length_warp_stack(tmp_path):
    # Warp writes every frame but clears the ones the particle misses, so Relion
    # would pair slices with the wrong tilts from the first cleared frame on.
    (tmp_path / "stacks").mkdir()
    stack = _write_stack(tmp_path / "stacks" / "p1.mrcs", 5)
    star = _visible_frames_star(tmp_path / "particles.star", [1, 0, 1, 1, 1])

    warptools._reconcile_warp_visible_frames(star)

    assert warptools._mrc_stack_depth(stack) == 4
    # Frame 1 is gone and the survivors keep their own pixels, in order.
    assert _slice_values(stack) == [0.0, 2.0, 3.0, 4.0]


def test_visible_frames_leaves_a_consistent_stack_alone(tmp_path):
    (tmp_path / "stacks").mkdir()
    stack = _write_stack(tmp_path / "stacks" / "p1.mrcs", 3)
    star = _visible_frames_star(tmp_path / "particles.star", [1, 0, 1, 1, 0])
    before = stack.read_bytes()

    warptools._reconcile_warp_visible_frames(star)

    assert stack.read_bytes() == before


def test_visible_frames_trim_is_idempotent(tmp_path):
    (tmp_path / "stacks").mkdir()
    stack = _write_stack(tmp_path / "stacks" / "p1.mrcs", 5)
    star = _visible_frames_star(tmp_path / "particles.star", [0, 1, 1, 0, 1])

    warptools._reconcile_warp_visible_frames(star)
    once = stack.read_bytes()
    warptools._reconcile_warp_visible_frames(star)

    assert stack.read_bytes() == once
    assert _slice_values(stack) == [1.0, 2.0, 4.0]


def test_visible_frames_rejects_a_stack_it_cannot_pair(tmp_path):
    # Three slices is neither the four visible frames nor the five in the series.
    (tmp_path / "stacks").mkdir()
    _write_stack(tmp_path / "stacks" / "p1.mrcs", 3)
    star = _visible_frames_star(tmp_path / "particles.star", [1, 0, 1, 1, 1])

    with pytest.raises(ValueError, match="neither"):
        warptools._reconcile_warp_visible_frames(star)


def test_warp_export_parfile_uses_upstream_bz2(tmp_path, monkeypatch):
    maps = tmp_path / "frealign" / "maps"
    maps.mkdir(parents=True)
    upstream = maps / "parent_r01_02.bz2"
    upstream.write_bytes(b"bz2")
    identity = maps / "set_r01_01.bz2"
    identity.write_bytes(b"identity")
    monkeypatch.chdir(tmp_path)

    def boom(parameters):
        raise AssertionError("must not build a volumes list when an upstream bz2 exists")

    monkeypatch.setattr(
        "pyp.extract.tomo_extract.write_extract_parfile_from_volumes", boom
    )
    found = warptools._warp_export_parfile(
        {
            "data_set": "set",
            "micromon_block": "tomo-stack-extract",
        }
    )
    assert Path(found) == upstream.resolve()


def test_warp_export_parfile_builds_from_volumes_on_extract(tmp_path, monkeypatch):
    archive = tmp_path / "frealign" / "maps" / "set_r01_01.bz2"
    archive.parent.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    called = {}

    def fake_write(parameters):
        called["yes"] = True
        archive.write_bytes(b"bz2")
        return archive

    monkeypatch.setattr(
        "pyp.extract.tomo_extract.write_extract_parfile_from_volumes", fake_write
    )
    found = warptools._warp_export_parfile(
        {
            "data_set": "set",
            "micromon_block": "tomo-stack-extract",
        }
    )
    assert called["yes"] is True
    assert found == archive


def _relion_euler_matrix(rot, tilt, psi):
    """Relion's Euler_angles2matrix: Rz(psi) Ry(tilt) Rz(rot)."""
    def rz(angle):
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])

    def ry(angle):
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])

    return rz(psi) @ ry(tilt) @ rz(rot)


@pytest.mark.parametrize(
    "rot, tilt, psi",
    [(0.0, 0.0, 0.0), (37.5, 64.0, -121.0), (-170.0, 12.0, 175.0), (90.0, 179.0, -90.0)],
)
def test_native_pose_to_warp_frame_conjugates_by_the_z_mirror(rot, tilt, psi):
    mirror = np.diag([1.0, 1.0, -1.0])
    new_rot, new_tilt, new_psi, origin = warptools._native_pose_to_warp_frame(
        rot, tilt, psi, [1.5, -2.0, 3.25]
    )

    assert _relion_euler_matrix(new_rot, new_tilt, new_psi) == pytest.approx(
        mirror @ _relion_euler_matrix(rot, tilt, psi) @ mirror, abs=1e-9
    )
    assert -180.0 < new_rot <= 180.0 and -180.0 < new_psi <= 180.0
    assert origin == [1.5, -2.0, -3.25]


def _posed_particle(x, y, z):
    from pyp.inout.metadata.cistem_star_file import Particle

    return Particle(
        particle_index=0,
        shift_x=4.0,
        shift_y=-3.0,
        shift_z=7.5,
        psi=33.0,
        theta=58.0,
        phi=-102.0,
        x_position_3d=x,
        y_position_3d=y,
        z_position_3d=z,
        score=1.0,
        occ=1.0,
    )


def _poses_of(star_path):
    """(rot, tilt, psi) and (ox, oy, oz) for every data row."""
    rows = [
        line.split()
        for line in star_path.read_text().splitlines()
        if line.strip().startswith("TS_01")
    ]
    return [
        (
            tuple(float(value) for value in tokens[5:8]),
            tuple(float(value) for value in tokens[8:11]),
        )
        for tokens in rows
    ]


def test_warp_frame_export_differs_from_the_mirrored_one_by_the_z_mirror(
    tmp_path, monkeypatch
):
    # With Warp's frame kept, M-core (which reads Warp's XMLs, not the tomograms
    # STAR) sees the same geometry Relion refined against, so the poses have to be
    # conjugated by diag(1, 1, -1) rather than the projection matrices.
    monkeypatch.chdir(tmp_path)
    refined = {
        "TS_01": {
            index: _posed_particle(*(coord * 8 for coord in pick))
            for index, pick in enumerate(_POSE_JOIN_PICKS)
        }
    }

    monkeypatch.setattr(warptools, "WARP_EXPORT_MIRROR_TOMO_FRAME", True)
    mirrored = _pose_join_star(tmp_path / "mirrored.star", _POSE_JOIN_PICKS)
    warptools._apply_native_poses_to_particles_star(
        mirrored, refined, _POSE_JOIN_PARAMETERS
    )

    monkeypatch.setattr(warptools, "WARP_EXPORT_MIRROR_TOMO_FRAME", False)
    warp = _pose_join_star(tmp_path / "warp.star", _POSE_JOIN_PICKS)
    warptools._apply_native_poses_to_particles_star(warp, refined, _POSE_JOIN_PARAMETERS)

    mirror = np.diag([1.0, 1.0, -1.0])
    for (native_angles, native_origin), (warp_angles, warp_origin) in zip(
        _poses_of(mirrored), _poses_of(warp)
    ):
        assert _relion_euler_matrix(*warp_angles) == pytest.approx(
            mirror @ _relion_euler_matrix(*native_angles) @ mirror, abs=1e-5
        )
        assert warp_origin[0] == pytest.approx(native_origin[0], abs=1e-6)
        assert warp_origin[1] == pytest.approx(native_origin[1], abs=1e-6)
        assert warp_origin[2] == pytest.approx(-native_origin[2], abs=1e-6)
        assert native_origin[2] != 0.0


def test_warp_export_keeps_warps_tomogram_frame_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert warptools.WARP_EXPORT_MIRROR_TOMO_FRAME is False

    calls = []
    monkeypatch.setattr(warptools, "_read_refined_particles", lambda parameters: {})
    monkeypatch.setattr(
        warptools, "_apply_native_poses_to_particles_star", lambda *args: 1
    )
    monkeypatch.setattr(
        warptools, "_mirror_warp_tomogram_frame", lambda path: calls.append(path)
    )
    warptools.apply_native_poses_to_warp_export({"data_set": "set"})

    assert calls == []


def test_visible_frames_keeps_the_z_sampling_consistent(tmp_path):
    (tmp_path / "stacks").mkdir()
    stack = _write_stack(tmp_path / "stacks" / "p1.mrcs", 5)
    star = _visible_frames_star(tmp_path / "particles.star", [1, 1, 0, 0, 1])

    warptools._reconcile_warp_visible_frames(star)

    header = stack.read_bytes()[:1024]
    assert int.from_bytes(header[36:40], "little", signed=True) == 3
    assert np.frombuffer(header[48:52], dtype="<f4")[0] == pytest.approx(3.0)

def test_relion_rotation_roundtrip():
    from pyp.analysis.geometry import relion_rotation_matrix, relion_angles_from_matrix

    for angles in [(0, 0, 0), (37.5, 64.0, -121.0), (-170.0, 12.0, 175.0)]:
        matrix = relion_rotation_matrix(*angles)
        got = relion_angles_from_matrix(matrix)
        # Rebuild and compare matrices (Euler angles are not unique).
        assert relion_rotation_matrix(*got) == pytest.approx(matrix, abs=1e-8)
