import os
from pathlib import Path

import numpy as np

from pyp.extract import tomo_extract


class _FakeMetadata:
    def __init__(self):
        self.data = {
            "tomo": type("T", (), {"to_numpy": lambda self: np.array([[512, 512]])})(),
            "tlt": type("T", (), {"to_numpy": lambda self: np.array([-30.0, 0.0, 30.0])})(),
            "global_ctf": type(
                "T",
                (),
                {
                    "to_numpy": lambda self: np.array(
                        [[0], [0], [0], [0], [0], [0], [4096], [4096], [2000], [0], [0], [8], [0], [1]],
                        dtype=int,
                    )
                },
            )(),
        }

    def meta2PYP(self, path, data_path):
        return None


def test_tilt_series_xy_uses_global_ctf_not_tomo():
    x, y = tomo_extract.tilt_series_xy(_FakeMetadata(), "tilt7")
    assert (x, y) == (4096, 4096)


def test_apply_extract_reconstruction_settings_copies_ext_to_rec():
    params = {
        "tomo_ext_filtering_method": "gaussian",
        "tomo_ext_lpradial_cutoff": 0.35,
        "tomo_rec_filtering_method": "none",
        "tomo_rec_lpradial_cutoff": 0.1,
        "tomo_ext_default": False,
    }
    tomo_extract.apply_extract_reconstruction_settings(params)
    assert params["tomo_rec_filtering_method"] == "gaussian"
    assert params["tomo_rec_lpradial_cutoff"] == 0.35


def test_run_subvol_split_writes_spk_rec_to_sva(tmp_path, monkeypatch):
    project = tmp_path / "extract"
    picking = tmp_path / "picking"
    project.mkdir()
    (picking / "pkl").mkdir(parents=True)
    (picking / "mrc").mkdir()
    (picking / "mod").mkdir()
    (picking / "pkl" / "tilt7.pkl").write_bytes(b"pkl")
    (picking / "mrc" / "tilt7.rec").write_bytes(b"rec")
    (picking / "mrc" / "tilt7.ali").write_bytes(b"ali")
    (picking / "mod" / "tilt7.spk").write_bytes(b"spk")
    monkeypatch.chdir(project)

    seen = {}

    def extract_spk_direct(**kwargs):
        seen.update(kwargs)
        name = kwargs["name"]
        open(f"{name}_spk0001.rec", "wb").write(b"volume")
        open(f"{name}_spk0002.rec", "wb").write(b"volume")
        open(f"{name}_vir0000.txt", "w").write("1\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\n")

    monkeypatch.setattr(tomo_extract, "extract_micrograph_name_from_argv", lambda: "tilt7")
    monkeypatch.setattr(tomo_extract, "ensure_unbinned_ali", lambda *a, **k: "tilt7.ali")
    monkeypatch.setattr(tomo_extract, "write_spk_like_picking", lambda *a, **k: True)
    monkeypatch.setattr(
        tomo_extract,
        "unbinned_spike_coordinates",
        lambda *a, **k: np.array([[780.0, 5052.0, 1488.0, 38.0]]),
    )
    monkeypatch.setattr(
        "pyp.inout.metadata.core._upstream_particle_export_root", lambda params: str(picking)
    )
    monkeypatch.setattr(
        "pyp.inout.metadata.core._merge_project_params",
        lambda params, root: dict(params),
    )
    monkeypatch.setattr(
        "pyp.inout.metadata.pyp_metadata.LocalMetadata", lambda *a, **k: _FakeMetadata()
    )
    monkeypatch.setattr("pyp.merge.get_tilt_options", lambda *a, **k: "")
    monkeypatch.setattr("pyp.merge.do_exclude_views", lambda name: "")
    monkeypatch.setattr(
        "pyp.detect.tomo.extract_spk_direct", extract_spk_direct
    )
    monkeypatch.setenv("PYP_SCRATCH", str(tmp_path / "scratch"))

    written = tomo_extract.run_subvol_split(
        {
            "micromon_block": "tomo-subvol-extract",
            "tomo_ext_fmt": "3DAVG",
            "tomo_ext_size": 64,
            "tomo_rec_binning": 8,
            "data_set": "demo",
        }
    )
    assert written
    assert seen["x"] == 4096
    assert seen["y"] == 4096
    assert seen["binning"] == 8
    recs = sorted((project / "sva").glob("tilt7_spk????.rec"))
    assert [p.name for p in recs] == ["tilt7_spk0001.rec", "tilt7_spk0002.rec"]
    assert (project / "sva" / "tilt7_vir0000.txt").is_file()
    assert not (project / "sva" / "tilt7_stack.mrc").exists()


def test_subvol_ready_requires_spk_rec(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sva = tmp_path / "sva"
    sva.mkdir()
    log = tmp_path / "log"
    log.mkdir()
    (sva / "tilt7_stack.mrc").write_bytes(b"stack")
    (log / "tilt7.log").write_text("nextPYP (tomo_subvol_extract) finished successfully\n")
    assert tomo_extract.subvol_ready("tilt7") is False
    (sva / "tilt7_spk0001.rec").write_bytes(b"volume")
    assert tomo_extract.subvol_ready("tilt7") is True
    (log / "tilt7.log").write_text("nextPYP (tomo_subvol_extract) failed\n")
    assert tomo_extract.subvol_ready("tilt7") is False


def test_subvol_ready_accepts_tilt_series_with_no_picks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "log"
    log.mkdir()
    (log / "tilt7.log").write_text(
        "No particle coordinates available for tilt7\n"
        "nextPYP (tomo_subvol_extract) finished successfully\n"
    )
    assert tomo_extract.subvol_ready("tilt7") is True
    (log / "tilt7.log").write_text(
        "Sub-volume extraction produced no tilt7_spk????.rec files\n"
        "nextPYP (tomo_subvol_extract) finished successfully\n"
    )
    assert tomo_extract.subvol_ready("tilt7") is False
    (log / "tilt7.log").write_text(
        "No particle coordinates available for tilt7\n"
        "nextPYP (tomo_subvol_extract) failed\n"
    )
    assert tomo_extract.subvol_ready("tilt7") is False


def test_find_upstream_mrc_accepts_path_glob(tmp_path):
    src = tmp_path / "class" / "tilt1.mrc"
    src.parent.mkdir()
    src.write_bytes(b"mrc")
    found = tomo_extract._find_upstream_mrc(
        {"data_path": src.parent / "tilt*.mrc", "movie_no_frames": True},
        str(tmp_path / "missing"),
        "tilt1",
    )
    assert found == str(src)


def test_find_upstream_mrc_from_picking_raw(tmp_path):
    picking = tmp_path / "picking"
    (picking / "raw").mkdir(parents=True)
    src = picking / "raw" / "tilt1.mrc"
    src.write_bytes(b"mrc")
    found = tomo_extract._find_upstream_mrc(
        {"data_parent": str(picking), "movie_no_frames": True},
        str(picking),
        "tilt1",
    )
    assert found == str(src)


def test_write_spk_from_box_keeps_binned_pickle_coords(tmp_path, monkeypatch):
    from pyp.inout.metadata import core as metadata_core

    monkeypatch.chdir(tmp_path)
    captured = {}

    def fake_model(coords, filename, radius=50):
        captured["coords"] = np.asarray(coords)
        captured["filename"] = filename
        open(filename, "wb").write(b"spk")

    monkeypatch.setattr(
        "pyp.inout.utils.pyp_edit_box_files.coordinates_to_model_file", fake_model
    )

    class BoxMetadata:
        def __init__(self):
            self.data = {
                "box": type(
                    "T",
                    (),
                    {"to_numpy": lambda self: np.array([[65.0, 421.0, 124.0, 3.17]])},
                )()
            }

    assert metadata_core._write_spk_from_box(
        BoxMetadata(),
        "tilt1",
        {"scope_pixel": 2.1, "data_bin": 1, "tomo_pick_rad": 80},
        12,
    )
    # pickle box is already binned (65 on a 340-pixel tomogram). Do not / 12.
    # writeModelFile / coordinates_to_model_file still get the Y/Z swap.
    np.testing.assert_allclose(captured["coords"][0, :3], [65.0, 124.0, 421.0])
    assert captured["filename"] == "tilt1.spk"


def test_stage_spike_model_uses_local_spk_without_rewrite(tmp_path, monkeypatch):
    from pyp.inout.metadata import core as metadata_core

    monkeypatch.chdir(tmp_path)
    (tmp_path / "tilt1.spk").write_bytes(b"from-meta2pyp")
    called = {"write": False}

    def fail_write(*args, **kwargs):
        called["write"] = True
        raise AssertionError("must not rewrite an existing .spk")

    monkeypatch.setattr(metadata_core, "_write_spk_from_box", fail_write)
    assert metadata_core._stage_spike_model(
        type("M", (), {"data": {}})(),
        "tilt1",
        {},
        12,
        picking_root=str(tmp_path / "missing"),
    )
    assert called["write"] is False
    assert (tmp_path / "tilt1.spk").read_bytes() == b"from-meta2pyp"


def test_write_spk_like_picking_uses_unbinned_web_coords(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    captured = {}

    def fake_model(coords, filename, radius=50):
        captured["coords"] = np.asarray(coords)
        open(filename, "wb").write(b"spk")

    monkeypatch.setattr(
        "pyp.inout.utils.pyp_edit_box_files.coordinates_to_model_file", fake_model
    )
    web = np.array([[780.0, 5052.0, 1488.0, 38.0]])
    assert tomo_extract.write_spk_like_picking(
        "tilt1",
        web,
        {"scope_pixel": 2.1, "data_bin": 1, "tomo_pick_rad": 80},
        12,
    )
    # detect_and_extract_particles: spike[:, [0, 2, 1, 3]] / binning
    np.testing.assert_allclose(captured["coords"][0, :3], [65.0, 124.0, 421.0])


def test_unbinned_spike_coordinates_prefers_web():
    class Meta:
        data = {
            "web": {"spike_coordinates": np.array([[780.0, 5052.0, 1488.0, 38.0]])},
            "box": type(
                "T",
                (),
                {"to_numpy": lambda self: np.array([[65.0, 421.0, 124.0, 3.17]])},
            )(),
        }

    coords = tomo_extract.unbinned_spike_coordinates(Meta(), 12)
    np.testing.assert_allclose(coords[0, :3], [780.0, 5052.0, 1488.0])


def test_run_subvol_split_uses_meta2pyp_spk(tmp_path, monkeypatch):
    project = tmp_path / "extract"
    picking = tmp_path / "picking"
    project.mkdir()
    (picking / "pkl").mkdir(parents=True)
    (picking / "mrc").mkdir()
    (picking / "pkl" / "tilt7.pkl").write_bytes(b"pkl")
    (picking / "mrc" / "tilt7.rec").write_bytes(b"rec")
    monkeypatch.chdir(project)

    class Meta2PypMetadata(_FakeMetadata):
        def meta2PYP(self, path, data_path):
            open(os.path.join(path, "tilt7.spk"), "wb").write(b"from-meta2pyp")

    def extract_spk_direct(**kwargs):
        assert Path("tilt7.spk").read_bytes() == b"from-meta2pyp"
        open("tilt7_spk0001.rec", "wb").write(b"volume")
        open("tilt7_vir0000.txt", "w").write("1\n")

    monkeypatch.setattr(tomo_extract, "extract_micrograph_name_from_argv", lambda: "tilt7")
    monkeypatch.setattr(tomo_extract, "ensure_unbinned_ali", lambda *a, **k: "tilt7.ali")
    monkeypatch.setattr(
        "pyp.inout.metadata.core._upstream_particle_export_root", lambda params: str(picking)
    )
    monkeypatch.setattr(
        "pyp.inout.metadata.core._merge_project_params",
        lambda params, root: dict(params),
    )
    monkeypatch.setattr(
        "pyp.inout.metadata.pyp_metadata.LocalMetadata",
        lambda *a, **k: Meta2PypMetadata(),
    )
    monkeypatch.setattr("pyp.merge.get_tilt_options", lambda *a, **k: "")
    monkeypatch.setattr("pyp.merge.do_exclude_views", lambda name: "")
    monkeypatch.setattr("pyp.detect.tomo.extract_spk_direct", extract_spk_direct)
    monkeypatch.setenv("PYP_SCRATCH", str(tmp_path / "scratch"))

    written = tomo_extract.run_subvol_split(
        {
            "micromon_block": "tomo-subvol-extract",
            "tomo_ext_fmt": "3DAVG",
            "tomo_ext_size": 64,
            "tomo_rec_binning": 12,
            "data_set": "demo",
        }
    )
    assert written


def test_ensure_unbinned_ali_uses_mrc_when_no_frames(tmp_path, monkeypatch):
    picking = tmp_path / "picking"
    (picking / "raw").mkdir(parents=True)
    (picking / "raw" / "tilt1.mrc").write_bytes(b"mrc")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tilt1.xf").write_text("1 0 0 1 0 0\n")

    called = {}

    def fake_squares(*args, **kwargs):
        called["squares"] = True

    def fake_generate(name, parameters, x, y):
        called["generate"] = (name, x, y)
        open(f"{name}.ali", "wb").write(b"ali")

    monkeypatch.setattr(
        "pyp.inout.image.core.get_image_dimensions", lambda path: (4096, 4096, 41)
    )
    monkeypatch.setattr("pyp.inout.image.tiltseries_to_squares", fake_squares)
    monkeypatch.setattr(
        "pyp.inout.image.core.generate_aligned_tiltseries", fake_generate
    )

    ali = tomo_extract.ensure_unbinned_ali(
        "tilt1",
        {"movie_no_frames": True, "tomo_ali_format": False},
        4096,
        4096,
        str(picking),
    )
    assert ali == "tilt1.ali"
    assert called.get("squares")
    assert called.get("generate") == ("tilt1", 4096, 4096)
    assert (tmp_path / "tilt1.mrc").exists()


def test_ensure_unbinned_ali_uses_saved_averages_instead_of_frame_shifts(tmp_path, monkeypatch):
    picking = tmp_path / "picking"
    (picking / "mrc").mkdir(parents=True)
    (picking / "mrc" / "tilt1.mrc").write_bytes(b"mrc")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tilt1.xf").write_text("1 0 0 1 0 0\n")
    (tmp_path / "frame_list.txt").write_text("tilt1_001.eer\n")

    called = {}

    def fail_regenerate(*args, **kwargs):
        called["regenerate"] = True
        raise AssertionError("saved frame averages should not be recomputed")

    def fake_squares(*args, **kwargs):
        called["squares"] = True

    def fake_generate(name, parameters, x, y):
        called["generate"] = (name, x, y)
        open(f"{name}.ali", "wb").write(b"ali")

    monkeypatch.setattr(
        "pyp.inout.image.core.get_image_dimensions", lambda path: (4096, 4096, 41)
    )
    monkeypatch.setattr("pyp.preprocess.regenerate_average_quick", fail_regenerate)
    monkeypatch.setattr("pyp.inout.image.tiltseries_to_squares", fake_squares)
    monkeypatch.setattr(
        "pyp.inout.image.core.generate_aligned_tiltseries", fake_generate
    )

    ali = tomo_extract.ensure_unbinned_ali(
        "tilt1",
        {"movie_no_frames": False, "tomo_ali_format": False, "data_parent": ""},
        4096,
        4096,
        str(picking),
    )
    assert ali == "tilt1.ali"
    assert "regenerate" not in called
    assert called.get("squares")
    assert called.get("generate") == ("tilt1", 4096, 4096)


def _write_config(path, values):
    lines = []
    for key, value in values.items():
        if isinstance(value, bool):
            lines.append(f"{key} = {'true' if value else 'false'}")
        elif isinstance(value, str):
            lines.append(f"{key} = '{value}'")
        else:
            lines.append(f"{key} = {value}")
    path.write_text("\n".join(lines) + "\n")


def _extract_over_parent(tmp_path, parent_name, parent_values):
    parent = tmp_path / parent_name
    parent.mkdir()
    _write_config(parent / ".pyp_config.toml", parent_values)
    return {
        "micromon_block": "tomo-subvol-extract",
        "data_parent": str(parent),
        "tomo_pick_normals": "none",
        "detect_nn3d_use_vector_normals": False,
        "detect_milo_use_vector_normals": False,
        "tomo_pick_use_vector_normals": False,
        "tomo_spk_rad": 100,
        "tomo_spk_rand": True,
        "tomo_pick_rad": 0,
    }


def test_resolve_orientation_from_nn_parent(tmp_path):
    params = _extract_over_parent(
        tmp_path,
        "eval",
        {
            "micromon_block": "tomo-particles-eval",
            "detect_nn3d_normals": "surface",
            "detect_nn3d_segmentation_path": "/seg/mrc",
            "detect_nn3d_use_vector_normals": True,
            "detect_nn3d_rand": True,
            "detect_nn3d_rad": 100,
        },
    )
    policy = tomo_extract.resolve_initial_orientation(params)
    assert policy.block == "tomo-particles-eval"
    assert policy.mode == "surface"
    assert policy.segmentation_path == "/seg/mrc"
    assert policy.use_vector_normals is True
    assert policy.in_plane is True
    assert policy.radius == 100
    assert tomo_extract.uses_random_out_of_plane(params, policy) is False


def test_resolve_orientation_from_milo_parent(tmp_path):
    params = _extract_over_parent(
        tmp_path,
        "milo",
        {
            "micromon_block": "tomo-milo",
            "detect_milo_normals": "surface",
            "detect_milo_segmentation_path": "/milo/mrc",
            "detect_milo_use_vector_normals": True,
            "detect_milo_rand": False,
            "particle_rad": 80,
        },
    )
    policy = tomo_extract.resolve_initial_orientation(params)
    assert policy.block == "tomo-milo"
    assert policy.mode == "surface"
    assert policy.segmentation_path == "/milo/mrc"
    assert policy.use_vector_normals is True
    assert policy.in_plane is False
    assert policy.radius == 80


def test_resolve_orientation_from_picking_parent(tmp_path):
    params = _extract_over_parent(
        tmp_path,
        "pick",
        {
            "micromon_block": "tomo-picking",
            "tomo_pick_normals": "random",
            "tomo_pick_segmentation_path": "/unused",
            "tomo_pick_use_vector_normals": False,
            "tomo_pick_rand": True,
            "tomo_pick_rad": 40,
        },
    )
    policy = tomo_extract.resolve_initial_orientation(params)
    assert policy.block == "tomo-picking"
    assert policy.mode == "random"
    assert policy.use_vector_normals is False
    assert policy.radius == 40
    assert tomo_extract.uses_random_out_of_plane(params, policy) is True


def test_resolve_orientation_from_fulltilt_parent(tmp_path):
    params = _extract_over_parent(
        tmp_path,
        "fulltilt",
        {
            "micromon_block": "tomo-fulltilt-eval",
            "detect_fulltilt_normals": "surface",
            "detect_fulltilt_segmentation_path": "/fulltilt/seg",
            "detect_fulltilt_use_vector_normals": True,
            "detect_fulltilt_rand": True,
            "detect_fulltilt_rad": 90,
        },
    )
    policy = tomo_extract.resolve_initial_orientation(params)
    assert policy.block == "tomo-fulltilt-eval"
    assert policy.mode == "surface"
    assert policy.segmentation_path == "/fulltilt/seg"
    assert policy.use_vector_normals is True
    assert policy.in_plane is True
    assert policy.radius == 90
    assert tomo_extract.uses_random_out_of_plane(params, policy) is False


def test_fulltilt_out_of_plane_follows_normals_not_spike_rand():
    base = {
        "micromon_block": "tomo-fulltilt-eval",
        "detect_fulltilt_rad": 80,
        "tomo_spk_rad": 80,
        "tomo_spk_rand": True,
        "tomo_pick_rad": 80,
        "tomo_pick_normals": "random",
    }
    assert tomo_extract.uses_random_out_of_plane({**base, "detect_fulltilt_normals": "random"}) is True
    assert tomo_extract.uses_random_out_of_plane({**base, "detect_fulltilt_normals": "none"}) is False
    assert tomo_extract.uses_random_out_of_plane({**base, "detect_fulltilt_normals": "surface"}) is False
    zero_radius = {
        **base,
        "detect_fulltilt_normals": "random",
        "detect_fulltilt_rad": 0,
        "tomo_spk_rad": 0,
        "tomo_pick_rad": 0,
    }
    assert tomo_extract.uses_random_out_of_plane(zero_radius) is False


def test_none_orientation_ignores_legacy_spike_random(tmp_path):
    params = _extract_over_parent(
        tmp_path,
        "eval",
        {
            "micromon_block": "tomo-particles-eval",
            "detect_nn3d_normals": "none",
            "detect_nn3d_rand": False,
            "detect_nn3d_rad": 100,
        },
    )
    policy = tomo_extract.resolve_initial_orientation(params)
    assert policy.mode == "none"
    assert tomo_extract.uses_random_out_of_plane(params, policy) is False


def _vir_line():
    return (
        "1\t-60\t60\t64\t64\t64\t128\t128\t128\t0\t0\t0\t"
        "1\t0\t0\t0\t0\t1\t0\t0\t0\t0\t1\t0\t0\t0\t0\t1\t1\t1\t1\t0\t"
        "tilt1_spk0000.rec\n"
    )


def _inplane_from_parent(tmp_path, monkeypatch, rand):
    parent = tmp_path / "eval"
    parent.mkdir()
    _write_config(
        parent / ".pyp_config.toml",
        {
            "micromon_block": "tomo-particles-eval",
            "detect_nn3d_normals": "surface",
            "detect_nn3d_rand": rand,
            "detect_nn3d_rad": 100,
        },
    )
    monkeypatch.chdir(tmp_path)
    (tmp_path / "frealign").mkdir()
    (tmp_path / "sva").mkdir()
    (tmp_path / "sva" / "tilt1_vir0000.txt").write_text("number\n" + _vir_line())
    monkeypatch.setattr("pyp_main.random.random", lambda: 0.75)

    from pyp_main import generate_list_of_all_subvolumes

    written = generate_list_of_all_subvolumes(
        {
            "data_set": "extract",
            "micromon_block": "tomo-subvol-extract",
            "data_parent": str(parent),
            "tomo_spk_rad": 0,
            "tomo_pick_rad": 0,
            "tomo_pick_method": "none",
            "tomo_vir_rad": 0,
            "tomo_spk_rand": True,
        }
    )
    row = [
        line
        for line in Path(written).read_text().splitlines()
        if line and not line.startswith("number")
    ][0]
    return float(row.split("\t")[10])


def test_subvol_merge_randomizes_in_plane_from_parent(tmp_path, monkeypatch):
    assert _inplane_from_parent(tmp_path, monkeypatch, True) == 90.0


def test_subvol_merge_leaves_in_plane_when_parent_flag_off(tmp_path, monkeypatch):
    assert _inplane_from_parent(tmp_path, monkeypatch, False) == 0.0


def test_fulltilt_merge_in_plane_ignores_spike_rand(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "frealign").mkdir()
    (tmp_path / "sva").mkdir()
    (tmp_path / "sva" / "tilt1_vir0000.txt").write_text("number\n" + _vir_line())
    monkeypatch.setattr("pyp_main.random.random", lambda: 0.75)

    from pyp_main import generate_list_of_all_subvolumes

    written = generate_list_of_all_subvolumes(
        {
            "data_set": "fulltilt",
            "micromon_block": "tomo-fulltilt-eval",
            "detect_fulltilt_rand": False,
            "detect_fulltilt_rad": 80,
            "tomo_spk_rad": 80,
            "tomo_spk_rand": True,
            "tomo_pick_rad": 80,
            "tomo_pick_method": "pyp-eval",
            "tomo_vir_rad": 0,
        }
    )
    row = [
        line
        for line in Path(written).read_text().splitlines()
        if line and not line.startswith("number")
    ][0]
    assert float(row.split("\t")[10]) == 0.0


def test_closed_surface_defaults_to_virion_center(tmp_path):
    params = _extract_over_parent(
        tmp_path,
        "closed",
        {
            "micromon_block": "tomo-picking-closed",
            "tomo_srf_detect_rad": 40,
        },
    )
    policy = tomo_extract.resolve_initial_orientation(params)
    assert policy.block == "tomo-picking-closed"
    assert policy.mode == "virion"
    assert tomo_extract.virion_coordinates_use_radial(policy) is True
    assert tomo_extract.uses_random_out_of_plane(params, policy) is False


def test_virion_detection_does_not_override_radial_orientation(tmp_path):
    params = _extract_over_parent(
        tmp_path,
        "pick",
        {
            "micromon_block": "tomo-picking",
            "tomo_pick_method": "virions",
            "tomo_pick_normals": "none",
            "tomo_pick_rad": 0,
        },
    )
    policy = tomo_extract.resolve_initial_orientation(params)
    assert policy.block == "tomo-picking"
    assert policy.mode == "none"
    assert tomo_extract.virion_coordinates_use_radial(policy) is True


def test_closed_surface_honors_explicit_orientation(tmp_path):
    base = {
        "micromon_block": "tomo-picking-closed",
        "tomo_srf_detect_rad": 40,
    }
    parallel = _extract_over_parent(
        tmp_path, "closedz", {**base, "tomo_srf_normals": "none"}
    )
    policy = tomo_extract.resolve_initial_orientation(parallel)
    assert policy.mode == "none"
    assert tomo_extract.virion_coordinates_use_radial(policy) is False
    assert tomo_extract.uses_random_out_of_plane(parallel, policy) is False

    random = _extract_over_parent(
        tmp_path, "closedr", {**base, "tomo_srf_normals": "random"}
    )
    policy = tomo_extract.resolve_initial_orientation(random)
    assert policy.mode == "random"
    assert tomo_extract.virion_coordinates_use_radial(policy) is False
    assert tomo_extract.uses_random_out_of_plane(random, policy) is True

    surface = _extract_over_parent(
        tmp_path,
        "closeds",
        {
            **base,
            "tomo_srf_normals": "surface",
            "tomo_srf_segmentation_path": "/vir/seg",
            "tomo_srf_use_vector_normals": True,
        },
    )
    policy = tomo_extract.resolve_initial_orientation(surface)
    assert policy.mode == "surface"
    assert policy.segmentation_path == "/vir/seg"
    assert policy.use_vector_normals is True
    assert tomo_extract.virion_coordinates_use_radial(policy) is True


def _parent_volume_line(number, particle, normal_y):
    return (
        f"{number}\t-60\t60\t10\t20\t30\t128\t128\t128\t1.5\t{normal_y}\t-2.5\t"
        f"1\t0\t0\t0\t0\t1\t0\t0\t0\t0\t1\t0\t0\t0\t0\t1\t1\t1\t1\t0\t"
        f"/parent/sva/{particle}\n"
    )


def test_subvol_volumes_keep_parent_rows_for_extracted_particles(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parent = tmp_path / "picking"
    (parent / "frealign").mkdir(parents=True)
    (parent / "frealign" / "pick_original_volumes.txt").write_text(
        "number\tlwedge\tuwedge\tfilename\n"
        + _parent_volume_line(4, "tilt1_spk0000.rec", "12.5")
        + _parent_volume_line(9, "tilt2_spk0000.rec", "99")
    )
    (tmp_path / "sva").mkdir()
    (tmp_path / "sva" / "tilt1_spk0000.rec").write_bytes(b"rec")
    (tmp_path / "sva" / "tilt1_vir0000.txt").write_text("keep me\n")

    dest = tomo_extract.write_subvol_volumes_from_parent(
        {
            "data_set": "extract",
            "data_parent": str(parent),
            "micromon_block": "tomo-subvol-extract",
        }
    )
    text = Path(dest).read_text()
    assert Path(dest).name == "extract_original_volumes.txt"
    assert "tilt1_spk0000.rec" in text
    assert "tilt2_spk0000.rec" not in text
    assert "12.5" in text
    assert "99" not in text
    row = [line for line in text.splitlines() if "tilt1_spk0000.rec" in line][0]
    assert row.split("\t")[0] == "1"
    assert row.split("\t")[-1] == str((tmp_path / "sva" / "tilt1_spk0000.rec").resolve())
    assert (tmp_path / "sva" / "tilt1_vir0000.txt").is_file()


def test_subvol_volumes_copy_parent_orientations_for_virion_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parent = tmp_path / "picking"
    (parent / "frealign").mkdir(parents=True)
    (parent / "frealign" / "pick_original_volumes.txt").write_text(
        "number\tlwedge\tuwedge\tfilename\n"
        + _parent_volume_line(1, "TS_03_vir0000_spk0000.mrc", "132.4966")
        + _parent_volume_line(2, "TS_03_vir0000_spk0001.mrc", "26.7666")
        + _parent_volume_line(3, "TS_01_vir0000_spk0000.mrc", "9")
    )
    (tmp_path / "sva").mkdir()
    (tmp_path / "sva" / "TS_03_spk0000.rec").write_bytes(b"rec")
    (tmp_path / "sva" / "TS_03_spk0001.rec").write_bytes(b"rec")
    (tmp_path / "sva" / "TS_03_vir0000.txt").write_text(
        "1\t-60\t59.95\t32\t32\t32\t64\t64\t64\t0\t0\t0\t"
        "1\t0\t0\t0\t0\t1\t0\t0\t0\t0\t1\t0\t0\t0\t0\t1\t1\t1\t1\t0\tTS_03_spk0000.rec\n"
        "2\t-60\t59.95\t32\t32\t32\t64\t64\t64\t0\t-17.1434\t0\t"
        "1\t0\t0\t0\t0\t1\t0\t0\t0\t0\t1\t0\t0\t0\t0\t1\t1\t1\t1\t0\tTS_03_spk0001.rec\n"
    )
    (tmp_path / "extract.films").write_text("TS_03\n")

    dest = tomo_extract.write_subvol_volumes_from_parent(
        {
            "data_set": "extract",
            "data_parent": str(parent),
            "micromon_block": "tomo-subvol-extract",
        }
    )
    rows = [line.split("\t") for line in Path(dest).read_text().splitlines() if line and not line.lower().startswith("number")]
    assert [row[-1].endswith("TS_03_spk0000.rec") for row in rows] == [True, False]
    assert len(rows) == 2
    assert rows[0][3] == "32"
    assert rows[0][9] == "1.5"
    assert rows[0][10] == "132.4966"
    assert rows[0][11] == "-2.5"
    assert rows[1][10] == "26.7666"
    assert rows[1][-1].endswith("TS_03_spk0001.rec")
    assert "TS_01" not in Path(dest).read_text()
    assert (tmp_path / "sva" / "TS_03_vir0000.txt").is_file()


def test_merge_subvol_extract_does_not_rebuild_volumes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parent = tmp_path / "picking"
    (parent / "frealign").mkdir(parents=True)
    (parent / "frealign" / "pick_original_volumes.txt").write_text(
        "number\tlwedge\tuwedge\tfilename\n"
        + _parent_volume_line(1, "tilt1_spk0000.rec", "12.5")
    )
    (tmp_path / "sva").mkdir()
    (tmp_path / "sva" / "tilt1_spk0000.rec").write_bytes(b"rec")
    (tmp_path / "extract.films").write_text("tilt1\n")

    def fail_rebuild(parameters):
        raise AssertionError("sub-volume extraction rebuilt volumes from scratch")

    monkeypatch.setattr(
        "pyp_main.generate_list_of_all_subvolumes", fail_rebuild
    )
    monkeypatch.setattr(tomo_extract, "missing_names", lambda names, ready: [])
    monkeypatch.setattr(tomo_extract, "write_subvol_gallery", lambda **kwargs: None)

    assert (
        tomo_extract.merge_subvol_extract(
            {
                "data_set": "extract",
                "data_parent": str(parent),
                "micromon_block": "tomo-subvol-extract",
            }
        )
        is None
    )
    text = (tmp_path / "frealign" / "extract_original_volumes.txt").read_text()
    assert "12.5" in text
    assert "tilt1_spk0000.rec" in text
