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


def test_stack_extract_warp_perdevice_uses_resources_field():
    assert warptools._warp_export_perdevice(
        {
            "micromon_block": "tomo-stack-extract",
            "slurm_warp_perdevice": 3,
            "slurm_warp_tasks": 8,
        }
    ) == 3


def test_stack_extract_warp_perdevice_defaults_to_one():
    assert warptools._warp_export_perdevice(
        {"micromon_block": "tomo-stack-extract", "slurm_warp_tasks": 8}
    ) == 1


def test_other_warp_export_perdevice_keeps_thread_count():
    assert warptools._warp_export_perdevice(
        {"slurm_warp_perdevice": 3, "slurm_warp_tasks": 4}
    ) == 4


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


def test_warp_export_diameter_uses_extract_particle_diameter():
    assert warptools._warp_export_diameter(
        {
            "micromon_block": "tomo-stack-extract",
            "extract_particle_diameter": 180,
            "particle_rad": 65,
        }
    ) == 180


def test_warp_export_diameter_requires_value_on_stack_extract():
    with pytest.raises(ValueError, match="Particle diameter"):
        warptools._warp_export_diameter(
            {"micromon_block": "tomo-stack-extract", "particle_rad": 65}
        )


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

    # The thickness must be the reconstructed volume's too: an inherited .rec of
    # 256 * 12 voxels wins over a block parameter that says otherwise, since pyp
    # centred its crops on the volume it actually reconstructed.
    parameters = {"tomo_rec_binning": 12, "tomo_rec_thickness": 4096}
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





_POSE_JOIN_COORD_SCALE = 4.0  # pick_angpix / output_angpix = 10.8 / 2.7
_POSE_JOIN_PARAMETERS = {
    "scope_pixel": 1.35,
    "tomo_rec_binning": 8,
    "extract_bin": 2,
    "data_bin": 1,
    "data_set": "set",
}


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


def _write_particles_star(path, rows):
    """rows: list of (particle_id, x, y, z) in output pixels."""
    lines = [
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
        "_rlnTomoParticleName #12",
        "_rlnOpticsGroup #13",
        "_rlnImageName #14",
        "_rlnTomoVisibleFrames #15",
    ]
    for particle_id, x, y, z in rows:
        lines.append(
            f"  TS_01.tomostar  {particle_id}  {x}  {y}  {z}  "
            f"0.0  90.0  0.0  0.0  0.0  0.0  "
            f"TS_01/{particle_id}  1  stacks/p{particle_id}.mrcs  [1,1,1]"
        )
    lines.append("")
    path = Path(path)
    path.write_text("\n".join(lines))
    return path


def _pose_join_star(path, picks):
    """Write a particles STAR whose coordinates are pick voxels * coord_scale."""
    rows = [
        (
            index + 1,
            x * _POSE_JOIN_COORD_SCALE,
            y * _POSE_JOIN_COORD_SCALE,
            z * _POSE_JOIN_COORD_SCALE,
        )
        for index, (x, y, z) in enumerate(picks)
    ]
    return _write_particles_star(path, rows)


def _pose_join_refined(positions):
    return {
        "TS_01": {
            index: _particle(*(coord * 8 for coord in position))
            for index, position in enumerate(positions)
        }
    }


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


def test_refined_pick_voxels_bake_shifts():
    particle = _particle(800.0, 400.0, 200.0)
    # Override shifts: Particle defaults are 0 in _particle helper.
    particle.shift_x = 10.8
    particle.shift_y = -5.4
    particle.shift_z = 0.0
    x, y, z = warptools._refined_position_pick_voxels(particle, 8.0, 10.8, include_shifts=True)
    # The particle sits at position - shift (cisTEM shift centres the particle).
    assert (x, y, z) == pytest.approx((100.0 - 1.0, 50.0 + 0.5, 25.0))


def test_orientation_from_image_rows_recovers_constant_pose():
    """P_f^T R_f is constant when R_f = P_f A for a fixed particle orientation A."""
    from types import SimpleNamespace
    import numpy as np
    from pyp.analysis.geometry import relion_rotation_matrix, relion_angles_from_matrix

    a_rot, a_tilt, a_psi = 20.0, 55.0, -40.0
    a = relion_rotation_matrix(a_rot, a_tilt, a_psi)
    # Two projection matrices (identity and a mild rotation).
    p0 = np.eye(3)
    p1 = relion_rotation_matrix(0.0, 30.0, 0.0)
    r0 = p0 @ a
    r1 = p1 @ a
    angles0 = relion_angles_from_matrix(r0)
    angles1 = relion_angles_from_matrix(r1)

    # Fake Parameters-like object.
    class Images:
        def get_index_of_column(self, code):
            from pyp.inout.metadata import cistem_star_file as cs
            return {cs.PSI: 0, cs.THETA: 1, cs.PHI: 2, cs.TIND: 3}[code]

    rows = [
        # PHI, THETA, PSI stored as rot/tilt/psi in Relion mapping: row[PHI]=rot etc.
        # columns: PSI, THETA, PHI, TIND  -- but our reader uses PHI->rot, THETA->tilt, PSI->psi
        [angles0[2], angles0[1], angles0[0], 0],
        [angles1[2], angles1[1], angles1[0], 1],
    ]
    mean, spread = warptools._orientation_from_image_rows(
        rows, Images(), [p0, p1], warp_angles=[0.0, 30.0]
    )
    assert spread == pytest.approx(0.0, abs=1e-5)
    got = relion_angles_from_matrix(mean)
    assert got == pytest.approx((a_rot, a_tilt, a_psi), abs=1e-4)


def test_apply_poses_writes_centered_coords_and_zero_origins(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    picks = _POSE_JOIN_PICKS[:4]
    star = _pose_join_star(tmp_path / "particles.star", picks)
    refined = _pose_join_refined(picks)
    # Minimal tomograms STAR with identity projections and sizes matching the
    # unrebinned tomogram (pick * binning).
    tomo = tmp_path / "tomograms.star"
    tomo.write_text(
        "\n".join(
            [
                "data_global",
                "",
                "loop_",
                "_rlnTomoName #1",
                "_rlnTomoSizeX #2",
                "_rlnTomoSizeY #3",
                "_rlnTomoSizeZ #4",
                "_rlnTomoTiltSeriesPixelSize #5",
                "_rlnTomoHand #6",
                "  TS_01.tomostar  5760  4096  2048  1.35000  -1.0",
                "",
                "data_TS_01.tomostar",
                "",
                "loop_",
                "_rlnTomoProjX #1",
                "_rlnTomoProjY #2",
                "_rlnTomoProjZ #3",
                "  [1,0,0,0]  [0,1,0,0]  [0,0,1,0]",
                "",
            ]
        )
    )
    updated = warptools._apply_native_poses_to_particles_star(
        star, refined, _POSE_JOIN_PARAMETERS, tomograms_star=tomo
    )
    assert updated == len(picks)
    text = star.read_text()
    assert "rlnCenteredCoordinateXAngst" in text
    assert "rlnCoordinateX" not in text
    # Parse origins via columns
    cols = []
    rows = []
    in_loop = False
    for line in text.splitlines():
        s = line.strip()
        if s == "loop_":
            in_loop = True
            cols = []
            continue
        if in_loop and s.startswith("_"):
            cols.append(s.split()[0][1:])
            continue
        if in_loop and s.startswith("TS_01"):
            rows.append(s.split())
    ox = cols.index("rlnOriginXAngst")
    oy = cols.index("rlnOriginYAngst")
    oz = cols.index("rlnOriginZAngst")
    for row in rows:
        assert float(row[ox]) == pytest.approx(0.0)
        assert float(row[oy]) == pytest.approx(0.0)
        assert float(row[oz]) == pytest.approx(0.0)


def test_apply_poses_drops_unrefined_picks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    star = _write_particles_star(
        tmp_path / "particles.star",
        [(1, 1388, 1012, 732), (4194, 400, 400, 400)],
    )
    refined = {"TS_01": {0: _particle(347.125 * 8, 253.000 * 8, 183.000 * 8)}}
    tomo = tmp_path / "tomograms.star"
    tomo.write_text(
        "data_global\n\nloop_\n_rlnTomoName #1\n_rlnTomoSizeX #2\n_rlnTomoSizeY #3\n"
        "_rlnTomoSizeZ #4\n_rlnTomoTiltSeriesPixelSize #5\n_rlnTomoHand #6\n"
        "  TS_01.tomostar  1000  1000  1000  1.35  -1.0\n"
    )
    updated = warptools._apply_native_poses_to_particles_star(
        star, refined, _POSE_JOIN_PARAMETERS, tomograms_star=tomo
    )
    assert updated == 1
    text = star.read_text()
    assert "4194" not in text


def test_relion_rotation_roundtrip():
    from pyp.analysis.geometry import relion_rotation_matrix, relion_angles_from_matrix

    for angles in [(0, 0, 0), (37.5, 64.0, -121.0), (-170.0, 12.0, 175.0)]:
        matrix = relion_rotation_matrix(*angles)
        got = relion_angles_from_matrix(matrix)
        # Rebuild and compare matrices (Euler angles are not unique).
        assert relion_rotation_matrix(*got) == pytest.approx(matrix, abs=1e-8)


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


def test_intersect_visible_frames_matches_dose_symmetric_tilts_by_angle(
    tmp_path, monkeypatch
):
    """cisTEM TIND is acquisition order; Warp frames are angle order.

    Five frames at -20,-10,0,10,20 acquired dose-symmetrically (TIND 4,2,0,1,3).
    cisTEM kept TINDs {0,1,2} = angles {0,10,-10} = Warp frames {1,2,3}; Warp
    already dropped frame 4 (20 deg). The mask must become [0,1,1,1,0] and the
    4-slice stack must shrink to the 3 slices that pair with frames 1,2,3.
    """
    from types import SimpleNamespace
    from pyp.inout.metadata import cistem_star_file as cs

    (tmp_path / "stacks").mkdir()
    stack = _write_stack(tmp_path / "stacks" / "p1.mrcs", 4)  # frames 0..3
    star = _visible_frames_star(tmp_path / "particles.star", [1, 1, 1, 1, 0])

    warp_angles = [-20.0, -10.0, 0.0, 10.0, 20.0]
    monkeypatch.setattr(warptools, "_warp_xml_tilt_angles", lambda series: warp_angles)

    class Images:
        columns = {cs.TIND: 0, cs.PIND: 1}

        def get_index_of_column(self, code):
            return self.columns[code]

        def get_data(self):
            # TIND, PIND -- particle 0 used TINDs 0,1,2
            return [[0, 0], [1, 0], [2, 0]]

    tind_angles = {4: -20.0, 2: -10.0, 0: 0.0, 1: 10.0, 3: 20.0}
    tilts = {
        tind: {0: SimpleNamespace(angle=angle, shift_x=0.0, shift_y=0.0)}
        for tind, angle in tind_angles.items()
    }

    warptools._intersect_visible_frames_with_cistem(
        star, {"TS_01": Images()}, {"TS_01": tilts}
    )

    text = star.read_text()
    assert "[0,1,1,1,0]" in text
    assert warptools._mrc_stack_depth(stack) == 3
    assert _slice_values(stack) == [1.0, 2.0, 3.0]
    # A second pass is a no-op and reconcile agrees with the trimmed stack.
    warptools._intersect_visible_frames_with_cistem(
        star, {"TS_01": Images()}, {"TS_01": tilts}
    )
    warptools._reconcile_warp_visible_frames(star)
    assert _slice_values(stack) == [1.0, 2.0, 3.0]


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


def _crop_model_forward(point, ali_row, tilt_deg, tomo_centre, image_half):
    """pyp ``tomo_extract_coordinates`` crop position for one tilt (unbinned px)."""
    m = np.array([[ali_row[0], ali_row[1]], [ali_row[2], ali_row[3]]])
    m_inv = np.linalg.inv(m)
    shift = -m_inv @ np.array([ali_row[4], ali_row[5]])
    t = np.radians(tilt_deg)
    tilt_x = (point[0] - tomo_centre[0]) * np.cos(t) + (point[2] - tomo_centre[2]) * np.sin(t)
    tilt_y = point[1] - tomo_centre[1]
    uv = m_inv @ np.array([tilt_x, tilt_y]) + shift + np.array(image_half)
    return uv


def test_backproject_particle_positions_recovers_crop_centre_from_rows():
    """The inverse of pyp's crop model, with 2D shifts removed, gives the 3D point
    reconstruct3d was centred on, regardless of what x_position_3d holds."""
    from pyp.inout.metadata import cistem_star_file as cs

    rng = np.random.default_rng(3)
    pixel, binning = 1.329, 8.0
    tomo = np.array([512.0, 720.0, 192.0])
    tomo_centre = tomo * binning / 2.0
    image = (5760, 4092)
    image_half = (image[0] / 2.0, image[1] / 2.0)

    tilts = np.arange(-60.0, 60.1, 3.0)
    n = len(tilts)
    # Dose-symmetric acquisition: TIND of each angle-ordered frame follows
    # |tilt| (positive side first), so TIND != frame index.
    order = np.argsort(np.argsort(np.abs(tilts) + 0.1 * (tilts < 0))).astype(int)
    assert not np.array_equal(order, np.arange(n))
    theta = np.radians(84.5)
    ali = np.zeros((n, 6))
    ali[:, 0] = np.cos(theta)
    ali[:, 1] = np.sin(theta)
    ali[:, 2] = -np.sin(theta)
    ali[:, 3] = np.cos(theta)
    ali[:, 4:6] = rng.normal(scale=25.0, size=(n, 2))

    class Meta:
        data = {"ali": ali, "tlt": tilts, "order": order, "tomo": tomo, "image": np.array(image)}

    class Images:
        columns = {cs.PIND: 0, cs.TIND: 1, cs.ORIGINAL_X_POSITION: 2, cs.ORIGINAL_Y_POSITION: 3, cs.X_SHIFT: 4, cs.Y_SHIFT: 5}

        def __init__(self, rows):
            self.rows = np.asarray(rows, dtype=float)

        def get_data(self):
            return self.rows

        def get_index_of_column(self, code):
            return self.columns[code]

    truth = {0: np.array([2777.5, 2421.2, 955.9]), 1: np.array([900.0, 4800.0, 700.0])}
    shifts_2d = {0: np.array([-31.0, 12.0]), 1: np.array([8.0, -20.0])}  # Angstrom
    rows = []
    for pind, point in truth.items():
        for frame in range(n):
            if pind == 1 and frame % 2:
                continue  # particle 1 only has half of its tilts
            uv = _crop_model_forward(point, ali[frame], tilts[frame], tomo_centre, image_half)
            # cisTEM: the crop sits at the pick and the refined 2D shift is the
            # translation that centres the particle, so the particle (uv) is at
            # crop + shift and the crop at uv - shift.
            crop = np.round(uv - shifts_2d[pind] / pixel)
            rows.append([pind, order[frame], crop[0], crop[1], shifts_2d[pind][0], shifts_2d[pind][1]])

    parameters = {"scope_pixel": pixel, "data_bin": 1, "tomo_rec_binning": binning}
    positions = warptools._backproject_particle_positions(
        parameters, "TS_1", Images(rows), meta=Meta()
    )
    assert set(positions) == {0, 1}
    for pind, point in truth.items():
        got = np.array(positions[pind][:3])
        assert np.abs(got - point).max() < 0.6  # integer crop rounding
        assert positions[pind][3] < 0.6


def test_refined_pick_position_prefers_backprojection_when_baking_shifts():
    class Particle:
        x_position_3d, y_position_3d, z_position_3d = 800.0, 1600.0, 400.0
        shift_x, shift_y, shift_z = 10.0, -10.0, 5.0

    backprojected = {3: (880.0, 1520.0, 440.0, 0.3)}
    assert warptools._refined_pick_position(Particle(), 3, backprojected, 8.0, 10.632) == (
        110.0,
        190.0,
        55.0,
    )
    # Without baking the shifts the extended-parfile pick is returned unchanged.
    assert warptools._refined_pick_position(
        Particle(), 3, backprojected, 8.0, 10.632, include_shifts=False
    ) == (100.0, 200.0, 50.0)
    # Unknown particle falls back to x_position_3d - shift (pyp's own
    # "position with shift" convention, analysis/scores.py).
    x, y, z = warptools._refined_pick_position(Particle(), 7, backprojected, 8.0, 10.632)
    assert (x, y, z) == pytest.approx((100.0 - 10.0 / 10.632, 200.0 + 10.0 / 10.632, 50.0 - 5.0 / 10.632))


def test_warp_matching_z_mirrors_about_the_tomogram_centre():
    # nysbc-like: 2048 unbinned px thick, picks at binning 8 -> 256 voxels.
    assert warptools._warp_matching_z(67.894201, "4096x4096x2048", 8) == pytest.approx(
        256 - 67.894201
    )
    # The centre voxel maps onto itself and the mirror is an involution.
    assert warptools._warp_matching_z(128.0, "4096x4096x2048", 8) == 128.0
    z = warptools._warp_matching_z(1787.67 / 12, "4080x5760x3072", 12)
    assert warptools._warp_matching_z(z, "4080x5760x3072", 12) == pytest.approx(1787.67 / 12)
    # Matches what the validated (pre-rewrite) 10304 export wrote: D_z - Z.
    assert z * 12 == pytest.approx(3072 - 1787.67)


def test_matching_star_coords_reads_rows_in_pind_order(tmp_path):
    from pyp.postprocess import relion_export_check

    matching = tmp_path / "warp" / "warp_tiltseries" / "matching"
    matching.mkdir(parents=True)
    (matching / "TS_1_native_clean.star").write_text(
        "\n".join(
            [
                "",
                "data_",
                "",
                "loop_",
                "_rlnCoordinateX #1",
                "_rlnCoordinateY #2",
                "_rlnCoordinateZ #3",
                "_rlnAngleRot #4",
                "_rlnAngleTilt #5",
                "_rlnAnglePsi #6",
                "_rlnMicrographName #7",
                "_rlnAutopickFigureOfMerit #8",
                "  343.70142  250.43821  188.105799  0  90  0  TS_1.tomostar  5.72",
                "  -1.5  262.38938  67.961328  0  90  0  TS_1.tomostar  5.82",
                "",
            ]
        )
    )
    coords = relion_export_check._matching_star_coords(tmp_path, "TS_1")
    assert coords == {
        0: (343.70142, 250.43821, 188.105799),
        1: (-1.5, 262.38938, 67.961328),
    }
    assert relion_export_check._matching_star_coords(tmp_path, "TS_2") == {}


def test_sync_warp_settings_dimensions_rewrites_stale_volume(tmp_path, monkeypatch):
    """Settings inherited with another thickness must be rewritten to pyp's volume."""
    settings = tmp_path / "warp_tiltseries.settings"
    settings.write_text(
        "\n".join(
            [
                "<Settings>",
                '\t<Param Name="DimensionsX" Value="4096" />',
                '\t<Param Name="DimensionsY" Value="5760" />',
                '\t<Param Name="DimensionsZ" Value="2048" />',
                '\t<Param Name="Other" Value="keep" />',
                "</Settings>",
            ]
        )
    )
    assert warptools._warp_settings_tomo_dimensions(settings) == "4096x5760x2048"
    monkeypatch.setattr(
        warptools, "_native_tomo_dimensions", lambda parameters, imagelist: "4096x5760x1536"
    )
    parameters = {}
    dims = warptools._sync_warp_settings_tomo_dimensions(parameters, ["TS_1"], settings)
    assert dims == "4096x5760x1536"
    assert warptools._warp_settings_tomo_dimensions(settings) == "4096x5760x1536"
    assert parameters["mcore_warp_tomo_dimensions"] == "4096x5760x1536"
    assert '<Param Name="Other" Value="keep" />' in settings.read_text()
    # Already in step: nothing rewritten, same answer.
    before = settings.stat().st_mtime_ns
    assert warptools._sync_warp_settings_tomo_dimensions({}, ["TS_1"], settings) == "4096x5760x1536"
    assert settings.stat().st_mtime_ns == before
    # No settings yet: fall back to pyp's own volume.
    assert warptools._warp_settings_tomo_dimensions(tmp_path / "missing.settings") is None
    assert (
        warptools._sync_warp_settings_tomo_dimensions({}, ["TS_1"], tmp_path / "missing.settings")
        == "4096x5760x1536"
    )


def test_relion_tomo_hand_follows_pyp_ctf_handedness():
    """Relion hand and Warp's AreAnglesInverted follow the handedness pyp refined with."""
    assert warptools._relion_tomo_hand({"extract_ctf_handedness": True}) == 1.0
    assert warptools._relion_tomo_hand({"extract_ctf_handedness": False}) == -1.0
    # Same default as the native meta2Star export when nothing is set.
    assert warptools._relion_tomo_hand({}) == -1.0
    # The refinement-side key is accepted when the UI key is absent.
    assert warptools._relion_tomo_hand({"csp_ctf_handedness": True}) == 1.0
    # Conflicting inherited choices must stop before CTF-premultiplied export.
    with pytest.raises(ValueError, match="Conflicting"):
        warptools._relion_tomo_hand(
            {"extract_ctf_handedness": False, "csp_ctf_handedness": True}
        )


def test_set_warp_defocus_hand_uses_ctf_handedness(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path(warptools.WARP_EXPORT_SETTINGS).parent.mkdir(parents=True, exist_ok=True)
    Path(warptools.WARP_EXPORT_SETTINGS).write_text("<Settings />")
    modes = []
    monkeypatch.setattr(
        warptools, "ts_defocus_hand", lambda parameters, mode="check": modes.append(mode)
    )
    warptools._maybe_set_warp_defocus_hand_for_export({"extract_ctf_handedness": True})
    warptools._maybe_set_warp_defocus_hand_for_export({"extract_ctf_handedness": False})
    warptools._maybe_set_warp_defocus_hand_for_export({})
    assert modes == ["set_flip", "set_noflip", "set_noflip"]


def test_write_tomograms_star_hand_rewrites_global_rows_only(tmp_path):
    tomo = tmp_path / "tomograms.star"
    tomo.write_text(
        "data_global\n\nloop_\n_rlnTomoName #1\n_rlnTomoSizeX #2\n_rlnTomoHand #3\n"
        "_rlnOpticsGroupName #4\n"
        "  TS_01.tomostar  1000  -1.000000  opticsGroup1\n"
        "  TS_02.tomostar  1000  -1.000000  opticsGroup2\n"
        "\n\ndata_TS_01.tomostar\n\nloop_\n_rlnTomoProjX #1\n_rlnDefocusU #2\n"
        "  [1,0,0,0]  -1.0\n"
    )
    warptools._write_tomograms_star_hand(tomo, 1.0)
    columns, rows = warptools._read_star_loop_rows(tomo, "global")
    assert [row[columns.index("rlnTomoHand")] for row in rows] == ["1.000000", "1.000000"]
    assert [row[columns.index("rlnOpticsGroupName")] for row in rows] == [
        "opticsGroup1",
        "opticsGroup2",
    ]
    # Tilt blocks are left alone.
    assert "  [1,0,0,0]  -1.0" in tomo.read_text()
    warptools._write_tomograms_star_hand(tomo, -1.0)
    columns, rows = warptools._read_star_loop_rows(tomo, "global")
    assert [row[columns.index("rlnTomoHand")] for row in rows] == ["-1.000000", "-1.000000"]


@pytest.mark.parametrize(
    "image_size, extract_bin, expected",
    [
        # Values measured by cross-correlating `newstack -ftreduce B` output
        # against the raw K3 (4092x5760) and Falcon (3710x3838) tilt images.
        ((4092, 5760), 4, (3.5, 1.5)),
        ((5760, 4092), 4, (1.5, 3.5)),
        ((3710, 3838), 2, (1.5, 1.5)),
        ((4092, 5760), 2, (0.5, 0.5)),
        ((4092, 5760), 8, (3.5, 3.5)),
        ((4092, 5760), 3, (1.0, 1.0)),
        ((3710, 3838), 4, (1.5, 1.5)),
        ((4096, 4096), 4, (1.5, 1.5)),
        ((4092, 5760), 1, (0.0, 0.0)),
    ],
)
def test_native_crop_frame_offset_matches_imod_ftreduce(image_size, extract_bin, expected):
    """pyp crops from IMOD's Fourier-reduced tilt series: binned pixel j holds raw
    index B*j + (B-1)/2, plus B/2 when the reduced size is odd."""
    assert warptools._native_crop_frame_offset(
        {"extract_bin": extract_bin}, image_size
    ) == pytest.approx(expected)


def test_native_crop_frame_offset_without_image_size_is_zero():
    assert warptools._native_crop_frame_offset({"extract_bin": 4}, None) == (0.0, 0.0)


def test_shift_warp_axis_offsets_adds_constant_to_every_tilt(tmp_path):
    xml = tmp_path / "TS_01.xml"
    xml.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<TiltSeries AreAnglesInverted="True">\n'
        "  <Angles>-60\n-57\n-54</Angles>\n"
        "  <AxisOffsetX>-600.5\n10\n996.25</AxisOffsetX>\n"
        "  <AxisOffsetY>430\n-3\n-170.5</AxisOffsetY>\n"
        "</TiltSeries>\n"
    )
    assert warptools._shift_warp_axis_offsets(xml, 7.35, 3.15) == 3
    import xml.etree.ElementTree as ET

    root = ET.parse(xml).getroot()
    got_x = [float(v) for v in root.find("AxisOffsetX").text.split()]
    got_y = [float(v) for v in root.find("AxisOffsetY").text.split()]
    assert got_x == pytest.approx([-593.15, 17.35, 1003.6])
    assert got_y == pytest.approx([433.15, 0.15, -167.35])
    # Untouched entries and attributes survive the rewrite.
    assert root.attrib["AreAnglesInverted"] == "True"
    assert root.find("Angles").text.split() == ["-60", "-57", "-54"]


def test_apply_native_crop_frame_offset_moves_axis_offsets(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    xml_dir = Path(warptools.WARP_TILTSERIES_DIR)
    xml_dir.mkdir(parents=True, exist_ok=True)
    (xml_dir / "TS_01.xml").write_text(
        "<TiltSeries><AxisOffsetX>0\n100</AxisOffsetX><AxisOffsetY>0\n-100</AxisOffsetY></TiltSeries>"
    )
    monkeypatch.setattr(warptools, "_read_native_imagelist", lambda parameters: ["TS_01"])
    monkeypatch.setattr(
        warptools, "_load_native_tilt_series_metadata", lambda parameters, name: object()
    )
    monkeypatch.setattr(
        warptools, "_native_image_size", lambda parameters, name, meta: (4092, 5760)
    )
    warptools._apply_native_crop_frame_offset_to_warp(
        {"scope_pixel": 2.0, "extract_bin": 4}
    )
    import xml.etree.ElementTree as ET

    root = ET.parse(xml_dir / "TS_01.xml").getroot()
    # (3.5, 1.5) px * 2 Å/px
    assert [float(v) for v in root.find("AxisOffsetX").text.split()] == pytest.approx([7.0, 107.0])
    assert [float(v) for v in root.find("AxisOffsetY").text.split()] == pytest.approx([3.0, -97.0])


def test_warp_crop_positions_follow_get_position_in_all_tilts():
    """Untilted frame with a 90° axis: a point +x of the volume centre lands +y in the image."""
    from pyp.postprocess import relion_export_check as chk

    meta = {
        "angles": [0.0, 30.0],
        "axis_angle": [90.0, 90.0],
        "axis_offset_x": [10.0, 0.0],
        "axis_offset_y": [0.0, 0.0],
    }
    volume = np.array([1000.0, 1000.0, 400.0])
    image = np.array([2000.0, 3000.0])
    # Matching-STAR Z is mirrored by Warp: pass the volume centre so Z plays no role.
    coords = np.array([600.0, 500.0, 200.0])
    positions = chk._warp_crop_positions_px(meta, coords, volume, image, tilt_pix=2.0)
    assert positions[0] == pytest.approx([(0 + 10 + 1000) / 2.0, (100 + 1500) / 2.0])
    # At 30° the x offset shrinks by cos(30°) before the axis rotation.
    assert positions[1] == pytest.approx([1000 / 2.0, (100 * np.cos(np.radians(30)) + 1500) / 2.0])
