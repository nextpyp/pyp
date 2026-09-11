import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.relion import relion5


def test_unresolved_reference_sentinels():
    assert relion5._is_unresolved_relion_reference(None)
    assert relion5._is_unresolved_relion_reference("")
    assert relion5._is_unresolved_relion_reference("auto")
    assert relion5._is_unresolved_relion_reference("AUTO")
    assert relion5._is_unresolved_relion_reference(" none ")
    assert not relion5._is_unresolved_relion_reference("/tmp/ref.mrc")


def test_ref_family_from_block_and_dirname():
    assert relion5._relion_ref_family_for_block("tomo-relion-refinement") == "Refine3D"
    assert relion5._relion_ref_family_for_block("tomo-initial-refine-relion") == "InitialModel"
    assert relion5._relion_ref_family_for_block("tomo-relion-class3d") == "Class3D"
    assert relion5._relion_ref_family_for_block("sp-helix-inimodel2d") == "HelixInimodel2d"
    assert relion5._relion_ref_family_from_dirname("tomo-relion-refinement-abc") == "Refine3D"
    assert relion5._relion_ref_family_from_dirname("sp-initial-refine-relion-xyz") == "InitialModel"
    assert relion5._relion_ref_family_from_dirname("tomo-relion-class3d-1") == "Class3D"
    assert relion5._relion_ref_family_from_dirname("sp-helix-inimodel2d-abc") == "HelixInimodel2d"


def _write_map(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"mrc")
    return path


def _write_parent(tmp_path, name, block, relative_map):
    parent = tmp_path / name
    parent.mkdir()
    (parent / ".pyp_config.toml").write_text(f'micromon_block = "{block}"\n', encoding="utf-8")
    return parent, _write_map(parent / relative_map)


def test_reference_map_uses_explicit_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    explicit = _write_map(tmp_path / "user_ref.mrc")
    _write_map(tmp_path / "relion/InitialModel/job001/initial_model.mrc")

    resolved = relion5._relion_reference_map(
        {
            "relion_gui_io_ref": str(explicit),
            "refine_model": str(explicit),
            "relion_refine_general_iter": 200,
        }
    )
    assert resolved == str(explicit)


def test_tomo_auto_ref_uses_last_initial_model_iteration(tmp_path, monkeypatch):
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    parent, _ = _write_parent(
        tmp_path,
        "tomo-initial-refine-relion-abc",
        "tomo-initial-refine-relion",
        "relion/InitialModel/job001/run_it010_class001.mrc",
    )
    last = _write_map(parent / "relion/InitialModel/job001/run_it100_class001.mrc")
    _write_map(parent / "relion/InitialModel/job001/run_it050_class001.mrc")
    _write_map(parent / "relion/InitialModel/job001/initial_model.mrc")
    frealign = _write_map(
        parent / "frealign/maps/tomo-initial-refine-relion-abc_r01_100.mrc"
    )

    resolved = relion5._relion_reference_map(
        {
            "micromon_block": "tomo-relion-refinement",
            "data_mode": "tomo",
            "relion_gui_io_ref": "auto",
            "refine_model": str(frealign),
            "data_parent": str(parent),
        }
    )
    assert Path(resolved).resolve() == last.resolve()


def test_tomo_auto_ref_uses_initial_reference_folder(tmp_path, monkeypatch):
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    parent, last = _write_parent(
        tmp_path,
        "tomo-initial-refine-relion-abc",
        "tomo-initial-refine-relion",
        "relion/InitialReference/job001/run_it100_class001.mrc",
    )
    _write_map(parent / "relion/InitialReference/job001/run_it010_class001.mrc")

    resolved = relion5._relion_reference_map(
        {
            "micromon_block": "tomo-relion-refinement",
            "data_mode": "tomo",
            "relion_gui_io_ref": "auto",
            "data_parent": str(parent),
        }
    )
    assert Path(resolved).resolve() == last.resolve()


def test_reference_map_prefers_upstream_refine3d(tmp_path, monkeypatch):
    (tmp_path / "child").mkdir()
    monkeypatch.chdir(tmp_path / "child")
    _write_map(tmp_path / "child/relion/InitialModel/job001/initial_model.mrc")
    parent, refine_map = _write_parent(
        tmp_path,
        "parent",
        "tomo-relion-refinement",
        "relion/Refine3D/job001/run_class001.mrc",
    )
    _write_map(parent / "relion/InitialModel/job001/initial_model.mrc")

    resolved = relion5._relion_reference_map(
        {"relion_gui_io_ref": "auto", "data_parent": str(parent)}
    )
    assert resolved == str(refine_map)


def test_reference_map_prefers_upstream_initial_model(tmp_path, monkeypatch):
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    parent, initial = _write_parent(
        tmp_path,
        "parent",
        "tomo-initial-refine-relion",
        "relion/InitialModel/job001/initial_model.mrc",
    )
    _write_map(parent / "relion/Refine3D/job001/run_class001.mrc")

    resolved = relion5._relion_reference_map(
        {"refine_model": "auto", "data_parent": str(parent)}
    )
    assert resolved == str(initial)


def test_reference_map_prefers_upstream_class3d(tmp_path, monkeypatch):
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    parent, class_map = _write_parent(
        tmp_path,
        "parent",
        "tomo-relion-class3d",
        "relion/Class3D/job001/run_it025_class001.mrc",
    )
    _write_map(parent / "relion/InitialModel/job001/initial_model.mrc")
    _write_map(parent / "relion/Class3D/job001/run_it010_class001.mrc")

    resolved = relion5._relion_reference_map(
        {"relion_gui_io_ref": "none", "data_parent": str(parent)}
    )
    assert resolved == str(class_map)


def test_reference_map_auto_discovers_initial_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = _write_map(tmp_path / "relion/InitialModel/job001/initial_model.mrc")

    resolved = relion5._relion_reference_map(
        {
            "relion_gui_io_ref": "auto",
            "relion_refine_init_ref": "auto",
            "refine_model": "auto",
            "relion_refine_general_iter": 200,
        }
    )
    assert resolved == str(model)


def test_reference_map_empty_falls_through_to_refine3d(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = _write_map(tmp_path / "relion/Refine3D/job001/run_class001.mrc")

    resolved = relion5._relion_reference_map({})
    assert resolved == str(model)


def test_refine3d_keeps_explicit_ref_after_class3d(tmp_path, monkeypatch):
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    class3d, class_map = _write_parent(
        tmp_path,
        "tomo-relion-class3d-abc",
        "tomo-relion-class3d",
        "relion/Class3D/job001/run_it001_class001.mrc",
    )
    explicit = _write_map(
        tmp_path / "tomo-new-coarse-refinement-xyz/frealign/maps/"
        "tomo-new-coarse-refinement-xyz_r01_02.mrc"
    )

    resolved = relion5._relion_reference_map(
        {
            "micromon_block": "tomo-relion-refinement",
            "data_mode": "tomo",
            "relion_gui_io_ref": str(explicit),
            "refine_model": str(class_map),
            "data_parent": str(class3d),
        }
    )
    assert Path(resolved).resolve() == explicit.resolve()


def test_tomo_frealign_ref_ignores_it000_class3d(tmp_path, monkeypatch):
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    parent, frealign = _write_parent(
        tmp_path,
        "tomo-new-coarse-refinement-abc",
        "tomo-new-coarse-refinement",
        "frealign/maps/tomo-new-coarse-refinement-abc_r01_02.mrc",
    )
    _write_map(parent / "relion/Class3D/job002/run_it000_class001.mrc")

    resolved = relion5._relion_reference_map(
        {
            "micromon_block": "tomo-relion-class3d",
            "data_mode": "tomo",
            "relion_gui_io_ref": str(frealign),
            "refine_model": str(frealign),
            "data_parent": str(parent),
        }
    )
    assert Path(resolved).resolve() == frealign.resolve()


def test_reference_map_prefers_upstream_helix_inimodel2d(tmp_path, monkeypatch):
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    parent, helix_map = _write_parent(
        tmp_path,
        "sp-helix-inimodel2d-abc",
        "sp-helix-inimodel2d",
        "relion/HelixInimodel2d/run_class001_rec3d.mrc",
    )

    resolved = relion5._relion_reference_map(
        {"relion_gui_io_ref": "auto", "data_parent": str(parent)}
    )
    assert resolved == str(helix_map)


def test_prepare_spa_refine_uses_upstream_helix_map(tmp_path, monkeypatch):
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    parent, helix_map = _write_parent(
        tmp_path,
        "sp-helix-inimodel2d-abc",
        "sp-helix-inimodel2d",
        "relion/HelixInimodel2d/run_class001_rec3d.mrc",
    )
    particles = parent / "relion/Select/particles.star"
    particles.parent.mkdir(parents=True, exist_ok=True)
    particles.write_text(
        "data_particles\n\nloop_\n_rlnImageName\n000001@particles.mrcs\n",
        encoding="utf-8",
    )

    params = relion5.prepare_spa_relion_refine_upstream(
        {
            "micromon_block": "sp-relion-refinement",
            "relion_gui_io_ref": "auto",
            "data_parent": str(parent),
            "particle_rad": 50.0,
            "extract_box": 256,
            "scope_pixel": 1.08,
        }
    )
    assert params["relion_refine_init_ref"] == str(helix_map)
    assert params["relion_gui_io_ref"] == str(helix_map)


def test_relion_cli_relpath_keeps_relative_halfmap(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    half = Path("PostProcess/job001/run_half1_class001_unfil.mrc")
    half.parent.mkdir(parents=True)
    target = tmp_path / "users" / "ab690@duke.edu" / "run_half1_class001_unfil.mrc"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"mrc")
    half.symlink_to(target)
    assert relion5._relion_cli_relpath(half) == "PostProcess/job001/run_half1_class001_unfil.mrc"


def test_ensure_postprocess_passes_half1_filename(tmp_path, monkeypatch):
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    parent = tmp_path / "sp-relion-refinement-abc"
    half1 = parent / "relion/Refine3D/job001/run_half1_class001_unfil.mrc"
    half2 = parent / "relion/Refine3D/job001/run_half2_class001_unfil.mrc"
    half1.parent.mkdir(parents=True)
    half1.write_bytes(b"h1")
    half2.write_bytes(b"h2")
    mask = parent / "mask.mrc"
    mask.write_bytes(b"mask")

    captured = {}

    def fake_run(command):
        captured["command"] = command
        Path("PostProcess/job001/postprocess.star").write_text(
            "data_general\n_rlnUnfilteredMapHalf1 a\n_rlnUnfilteredMapHalf2 b\n_rlnMaskName c\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(relion5.local_run, "stream_shell_command", fake_run)
    post = relion5._ensure_spa_postprocess_star(
        {"data_parent": str(parent), "relion_gui_io_solvent_mask": str(mask)}
    )
    command = captured["command"]
    assert "run_half1_class001_unfil.mrc" in command
    assert "run_half2_class001_unfil.mrc" in command
    assert "--mask" in command
    assert "/run --o" not in command
    assert "half1" in Path(command.split("--i ", 1)[1].split()[0]).name
    assert post.name == "postprocess.star"


def test_postprocess_star_usable_requires_mask_and_halves(tmp_path):
    star = tmp_path / "postprocess.star"
    star.write_text(
        "_rlnUnfilteredMapHalf1 a\n_rlnUnfilteredMapHalf2 b\n",
        encoding="utf-8",
    )
    assert not relion5._spa_postprocess_star_usable(star)
    star.write_text(
        "_rlnUnfilteredMapHalf1 a\n_rlnUnfilteredMapHalf2 b\n_rlnMaskName c\n",
        encoding="utf-8",
    )
    assert relion5._spa_postprocess_star_usable(star)


def _write_motion_pkl(path, dx, dy, size_x=64, size_y=48, pixel=1.08):
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(
        {
            "mode": "spr",
            "image": pd.DataFrame({"x": [size_x], "y": [size_y], "z": [1]}),
            "drift": pd.DataFrame(
                {
                    "m00": [1.0] * len(dx),
                    "m01": [0.0] * len(dx),
                    "m02": [0.0] * len(dx),
                    "m03": [1.0] * len(dx),
                    "dx": list(dx),
                    "dy": list(dy),
                }
            ),
            "ctf": pd.DataFrame({"ctf": [pixel, 300.0]}, index=["pixel_size", "voltage"]),
        },
        path,
    )


def test_relion_safe_external_path_avoids_at_user_dir(tmp_path):
    real = tmp_path / "movies" / "mic.tif"
    real.parent.mkdir()
    real.write_bytes(b"tif")
    alias = tmp_path / "users" / "ab690@duke.edu" / "raw" / "mic.tif"
    alias.parent.mkdir(parents=True)
    alias.symlink_to(real)
    safe = relion5._relion_safe_external_path(alias)
    assert "@" not in str(safe)
    assert Path(safe).resolve() == real.resolve()


def test_star_micrograph_basenames(tmp_path):
    star = tmp_path / "particles.star"
    star.write_text(
        "data_optics\n\nloop_\n_rlnOpticsGroupName\nopticsGroup1\n\n"
        "data_particles\n\nloop_\n_rlnImageName #1\n_rlnMicrographName #2\n"
        "000001@Extract/a.mrcs Micrographs/mic_a.mrc\n"
        "000002@Extract/a.mrcs Micrographs/mic_a.mrc\n"
        "000001@Extract/b.mrcs Micrographs/mic_b.mrc\n",
        encoding="utf-8",
    )
    assert relion5._star_micrograph_basenames(star) == ["mic_a", "mic_b"]
    assert relion5._star_micrograph_name_for(star, "mic_b") == "Micrographs/mic_b.mrc"


def test_ensure_motioncorr_uses_existing_star(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    existing = tmp_path / "MotionCorr" / "job002" / "corrected_micrographs.star"
    existing.parent.mkdir(parents=True)
    existing.write_text("data_micrographs\n", encoding="utf-8")
    found = relion5._ensure_spa_motioncorr_star({})
    assert Path(found).resolve() == existing.resolve()


def test_export_motioncorr_follows_raw_symlink_without_at(tmp_path, monkeypatch):
    preprocess = tmp_path / "sp-pure-preprocessing-abc"
    _write_motion_pkl(preprocess / "pkl" / "mic1.pkl", dx=[0.0, 0.5], dy=[0.0, 0.25])
    real_movie = tmp_path / "fastrs" / "movies" / "mic1.tif"
    real_movie.parent.mkdir(parents=True)
    real_movie.write_bytes(b"tif")
    raw = preprocess / "raw" / "mic1.tif"
    raw.parent.mkdir(parents=True)
    raw.symlink_to(real_movie)

    child = tmp_path / "sp-relion-polish-xyz" / "relion"
    child.mkdir(parents=True)
    monkeypatch.chdir(child)
    star = relion5._export_spa_motioncorr_from_pyp(
        {"data_parent": str(preprocess), "scope_pixel": 1.08},
        particles_star=None,
    )
    meta = (child / "MotionCorr/job001/Micrographs/mic1.star").read_text(encoding="utf-8")
    assert "@" not in meta
    assert "mic1.tif" in meta
    assert star is not None


def test_export_motioncorr_from_pyp_pkl(tmp_path, monkeypatch):
    preprocess = tmp_path / "sp-pure-preprocessing-abc"
    _write_motion_pkl(
        preprocess / "pkl" / "mic1.pkl",
        dx=[0.0, 1.5, 2.0],
        dy=[0.0, -0.5, -1.0],
        size_x=64,
        size_y=48,
    )
    movie = preprocess / "raw" / "mic1.tif"
    movie.parent.mkdir(parents=True)
    movie.write_bytes(b"tif")
    (preprocess / "mrc").mkdir()
    (preprocess / "mrc" / "mic1.mrc").write_bytes(b"mrc")

    child = tmp_path / "sp-relion-polish-xyz"
    relion = child / "relion"
    relion.mkdir(parents=True)
    particles = relion / "Refine3D" / "job001" / "run_data.star"
    particles.parent.mkdir(parents=True)
    particles.write_text(
        "data_particles\n\nloop_\n_rlnMicrographName #1\n"
        "Micrographs/mic1.mrc\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(relion)
    star = relion5._ensure_spa_motioncorr_star(
        {
            "data_parent": str(preprocess),
            "scope_pixel": 1.08,
            "scope_voltage": 300.0,
            "scope_cs": 2.7,
            "scope_wgh": 0.1,
        },
        particles_star=str(particles),
    )
    assert star.name == "corrected_micrographs.star"
    text = star.read_text(encoding="utf-8")
    assert "Micrographs/mic1.mrc" in text
    assert "MotionCorr/job001/Micrographs/mic1.star" in text
    assert "@" not in text
    meta = (relion / "MotionCorr" / "job001" / "Micrographs" / "mic1.star").read_text(
        encoding="utf-8"
    )
    assert "_rlnMicrographMovieName" in meta
    assert str(movie.resolve()) in meta or "mic1.tif" in meta
    assert "1.500000" in meta
    assert "-0.500000" in meta
    assert "_rlnImageSizeZ                                3" in meta
    assert "_rlnMicrographDoseRate" not in meta


def test_publish_spa_polish_plots_skips_missing_job(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    relion5._publish_spa_polish_plots()


def test_ensure_motioncorr_missing_pkl_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    try:
        relion5._ensure_spa_motioncorr_star({"data_parent": str(tmp_path / "missing")})
    except FileNotFoundError as exc:
        assert "nextPYP preprocess drift" in str(exc)
    else:
        raise AssertionError("expected FileNotFoundError")
