import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.relion import relion5


OPT_SET = """
# version 50001

data_

_rlnTomoParticlesFile               {particles}
_rlnTomoTomogramsFile               tomograms.star
_rlnTomoTrajectoriesFile            ""
"""


def _write_opt_set(path, particles):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(OPT_SET.format(particles=particles), encoding="utf-8")
    return path


def _write_particles(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("data_particles\n\nloop_\n_rlnCoordinateX #1\n1.0\n", encoding="utf-8")
    return path


def test_optimisation_set_iteration_prefers_final():
    assert relion5._optimisation_set_iteration("run_it019_optimisation_set.star") == 19
    assert relion5._optimisation_set_iteration("run_it100_optimisation_set.star") == 100
    assert relion5._optimisation_set_iteration("run_optimisation_set.star") > 100


def test_latest_optimisation_set_in_family(tmp_path):
    _write_opt_set(tmp_path / "InitialModel/job001/run_it010_optimisation_set.star", "x")
    latest = _write_opt_set(tmp_path / "InitialModel/job001/run_it100_optimisation_set.star", "x")
    _write_opt_set(tmp_path / "InitialModel/job001/run_it050_optimisation_set.star", "x")
    assert relion5._latest_optimisation_set_in_family(tmp_path, "InitialModel") == latest

    refine = _write_opt_set(tmp_path / "Refine3D/job001/run_optimisation_set.star", "y")
    _write_opt_set(tmp_path / "Refine3D/job001/run_it019_optimisation_set.star", "y")
    assert relion5._latest_optimisation_set_in_family(tmp_path, "Refine3D") == refine


def test_choose_prefers_initial_model_over_matching_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    opt = _write_opt_set(
        tmp_path / "InitialModel/job001/run_it100_optimisation_set.star",
        "InitialModel/job001/run_it100_data.star",
    )
    _write_particles(tmp_path / "InitialModel/job001/run_it100_data.star")
    chosen = relion5._choose_class3d_optimisation_set([opt])
    assert chosen == opt


def test_choose_prefers_refine3d_over_initial_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    initial = _write_opt_set(
        tmp_path / "InitialModel/job001/run_it100_optimisation_set.star",
        "InitialModel/job001/run_it100_data.star",
    )
    _write_particles(tmp_path / "InitialModel/job001/run_it100_data.star")
    refine = _write_opt_set(
        tmp_path / "Refine3D/job001/run_optimisation_set.star",
        "Refine3D/job001/run_data.star",
    )
    _write_particles(tmp_path / "Refine3D/job001/run_data.star")
    chosen = relion5._choose_class3d_optimisation_set([initial, refine])
    assert chosen == refine


def test_choose_skips_local_class3d_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    local = _write_opt_set(
        tmp_path / "Class3D/job001/run_it001_optimisation_set.star",
        "Class3D/job001/run_it001_data.star",
    )
    _write_particles(tmp_path / "Class3D/job001/run_it001_data.star")
    initial = _write_opt_set(
        tmp_path / "InitialModel/job001/run_it100_optimisation_set.star",
        "InitialModel/job001/run_it100_data.star",
    )
    _write_particles(tmp_path / "InitialModel/job001/run_it100_data.star")
    chosen = relion5._choose_class3d_optimisation_set([local, initial])
    assert chosen == initial


def test_tomo_ios_uses_initial_model_relative_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_opt_set(
        tmp_path / "InitialModel/job001/run_it100_optimisation_set.star",
        "InitialModel/job001/run_it100_data.star",
    )
    _write_particles(tmp_path / "InitialModel/job001/run_it100_data.star")
    Path(tmp_path / "matching_optimisation_set.star").write_text("data_\n", encoding="utf-8")
    ios = relion5._tomo_class3d_ios_arg({"data_parent": str(tmp_path / "missing-parent")})
    assert ios == "InitialModel/job001/run_it100_optimisation_set.star"


def test_tomo_ios_falls_back_to_matching_set(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path(tmp_path / "matching_optimisation_set.star").write_text("data_\n", encoding="utf-8")
    ios = relion5._tomo_class3d_ios_arg({"data_parent": str(tmp_path / "missing-parent")})
    assert ios == "matching_optimisation_set.star"


def test_resolve_optimisation_set_member_falls_back_to_basename(tmp_path):
    particles = _write_particles(tmp_path / "set_particles.star")
    stale = tmp_path / "scratch" / "gone" / "set_particles.star"
    resolved = relion5._resolve_optimisation_set_member(tmp_path, str(stale))
    assert resolved == particles


def test_sanitize_optimisation_set_rewrites_stale_scratch_path(tmp_path):
    particles = _write_particles(tmp_path / "set_particles.star")
    opt = _write_opt_set(
        tmp_path / "matching_optimisation_set.star",
        str(tmp_path / "scratch" / "oldjob" / "set_particles.star"),
    )
    relion5._sanitize_optimisation_set(opt, tmp_path)
    assert relion5._star_scalar(opt, ("_rlnTomoParticlesFile",)) == particles.name


def test_tomo_ios_prefers_valid_working_set(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    particles = _write_particles(tmp_path / "set_particles.star")
    Path(tmp_path / "matching_optimisation_set.star").write_text("data_\n", encoding="utf-8")
    (tmp_path / relion5._WORKING_OPT_SET_NAME).write_text(
        f"data_\n\n_rlnTomoParticlesFile   {particles}\n",
        encoding="utf-8",
    )
    ios = relion5._tomo_class3d_ios_arg({"data_parent": str(tmp_path / "missing-parent")})
    assert ios == relion5._WORKING_OPT_SET_NAME


def test_tomo_ios_ignores_stale_working_set(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path(tmp_path / "matching_optimisation_set.star").write_text("data_\n", encoding="utf-8")
    (tmp_path / relion5._WORKING_OPT_SET_NAME).write_text(
        "data_\n\n_rlnTomoParticlesFile   /scratch/gone/set_particles.star\n",
        encoding="utf-8",
    )
    ios = relion5._tomo_class3d_ios_arg({"data_parent": str(tmp_path / "missing-parent")})
    assert ios == "matching_optimisation_set.star"


def test_tomo_ios_skips_it000_class3d_and_uses_matching(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    opt = _write_opt_set(
        tmp_path / "Class3D/job002/run_it000_optimisation_set.star",
        "Class3D/job002/run_it000_data.star",
    )
    _write_particles(tmp_path / "Class3D/job002/run_it000_data.star")
    Path(tmp_path / "matching_optimisation_set.star").write_text("data_\n", encoding="utf-8")
    ios = relion5._tomo_class3d_ios_arg({"data_parent": str(tmp_path / "missing-parent")})
    assert ios == "matching_optimisation_set.star"
    assert relion5._choose_class3d_optimisation_set([opt]) is None


def test_choose_skips_it000_but_keeps_completed_class3d(tmp_path):
    it000 = _write_opt_set(
        tmp_path / "Class3D/job002/run_it000_optimisation_set.star",
        "Class3D/job002/run_it000_data.star",
    )
    _write_particles(tmp_path / "Class3D/job002/run_it000_data.star")
    completed = _write_opt_set(
        tmp_path / "Class3D/job003/run_it025_optimisation_set.star",
        "Class3D/job003/run_it025_data.star",
    )
    _write_particles(tmp_path / "Class3D/job003/run_it025_data.star")
    assert relion5._choose_class3d_optimisation_set([it000, completed]) == completed


def test_relion_ctf_scalefactor_is_cos_tilt():
    import math
    from pyp.inout.metadata.pyp_metadata import _relion_ctf_scalefactor

    assert _relion_ctf_scalefactor(0) == 1.0
    assert abs(_relion_ctf_scalefactor(60) - 0.5) < 1e-12
    assert abs(_relion_ctf_scalefactor(-60) - 0.5) < 1e-12
    assert abs(_relion_ctf_scalefactor(45) - math.cos(math.radians(45))) < 1e-12


def test_relion5_particle_image_size_prefers_extract_box():
    from pyp.inout.metadata.pyp_metadata import _relion5_particle_image_size

    class _Col:
        def __init__(self, value):
            self.values = [value]

    class _DF(dict):
        def __getitem__(self, key):
            return _Col(dict.__getitem__(self, key))

    assert _relion5_particle_image_size(_DF(box_size=64), _DF(tomo_ext_size=128)) == 64
    assert _relion5_particle_image_size(_DF(box_size=0), _DF(tomo_ext_size=128)) == 128


def test_relion5_compact_2d_stack_keeps_visible_frames_only():
    import numpy as np
    from pyp.inout.metadata.pyp_metadata import _relion5_compact_2d_stack

    visible = np.arange(3 * 4 * 4, dtype=np.float32).reshape(3, 4, 4)
    compact = _relion5_compact_2d_stack(visible)
    assert compact.shape == (3, 4, 4)
    np.testing.assert_array_equal(compact, visible)

    single = np.ones((4, 4), dtype=np.float32)
    assert _relion5_compact_2d_stack(single).shape == (1, 4, 4)


def test_relion5_centered_coords_angst_uses_unbinned_pixels():
    from pyp.inout.metadata.pyp_metadata import _relion5_centered_coords_angst

    cx, cy, cz = _relion5_centered_coords_angst(2040, 2880, 1536, 4080, 5760, 3072, 2.1)
    assert (cx, cy, cz) == (0.0, 0.0, 0.0)
    cx, cy, cz = _relion5_centered_coords_angst(2044, 2880, 1536, 4080, 5760, 3072, 2.1)
    assert (cx, cy, cz) == ((2044 - 2040) * 2.1, 0.0, 0.0)


def test_relion5_cistem_residuals_are_written_as_origins_not_baked():
    from pyp.inout.metadata.pyp_metadata import (
        _relion5_centered_coords_angst,
        _relion5_origin_angst_from_cistem,
    )

    cx, cy, cz = _relion5_centered_coords_angst(2040, 2880, 1536, 4080, 5760, 3072, 2.1)
    assert (cx, cy, cz) == (0.0, 0.0, 0.0)
    dx, dy, dz = -22.05, 7.10, -20.91
    assert _relion5_origin_angst_from_cistem(dx, dy, dz) == (22.05, -7.10, 20.91)


def test_sidecar_rewrites_class3d_particles(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parent = tmp_path / "parent" / "relion"
    opt = _write_opt_set(
        parent / "Class3D/job001/run_it025_optimisation_set.star",
        "Class3D/job001/run_it025_data.star",
    )
    particles = _write_particles(parent / "Class3D/job001/run_it025_data.star")
    ios = relion5._materialize_class3d_ios_sidecar(opt)
    assert ios == "class3d_input_optimisation_set.star"
    text = Path(ios).read_text(encoding="utf-8")
    assert "_rlnTomoParticlesFile               class3d_input_particles.star" in text
    assert Path("class3d_input_particles.star").resolve() == particles.resolve()


def _write_movies_tomograms(relion, name="tilt7"):
    (relion / f"{name}_tomograms.star").write_text(
        "data_global\n\nloop_ \n"
        "_rlnTomoName #1 \n_rlnTomoTiltSeriesName #2 \n"
        f"{name}\tMovies/{name}.mrc\n"
    )
    (relion / "matching_optimisation_set.star").write_text(
        "data_\n\n"
        f"_rlnTomoParticlesFile   {name}_particles.star\n"
        f"_rlnTomoTomogramsFile   {name}_tomograms.star\n"
    )
    (relion / f"{name}_particles.star").write_text(
        "data_particles\n\nloop_\n_rlnTomoName #1\n_rlnImageName #2\n"
        f"{name}\tstacks/{name}_stack.mrcs\n"
    )


def test_link_relion_tomo_movies_from_ancestor_mrc(tmp_path, monkeypatch):
    job = tmp_path / "job"
    parent = tmp_path / "preprocess"
    (parent / "mrc").mkdir(parents=True)
    (parent / "mrc" / "tilt7.mrc").write_bytes(b"mrc")
    relion = job / "relion"
    relion.mkdir(parents=True)
    _write_movies_tomograms(relion)
    monkeypatch.chdir(job)

    linked = relion5.link_relion_tomo_movies(
        {"data_parent": str(parent)}, relion
    )
    dest = relion / "Movies" / "tilt7.mrc"
    assert linked == 1
    assert dest.is_symlink()
    assert dest.resolve() == (parent / "mrc" / "tilt7.mrc").resolve()
    assert relion5.link_relion_tomo_movies({"data_parent": str(parent)}, relion) == 0


def test_link_relion_tomo_movies_skips_warp_dummy(tmp_path, monkeypatch):
    job = tmp_path / "job"
    relion = job / "relion"
    relion.mkdir(parents=True)
    (relion / "set_tomograms.star").write_text(
        "data_global\n\nloop_ \n"
        "_rlnTomoName #1 \n_rlnTomoTiltSeriesName #2 \n"
        "tilt1.tomostar\tdummy_tiltseries.mrc\n"
    )
    (relion / "matching_optimisation_set.star").write_text(
        "data_\n\n"
        "_rlnTomoParticlesFile   set_particles.star\n"
        "_rlnTomoTomogramsFile   set_tomograms.star\n"
    )
    monkeypatch.chdir(job)
    assert relion5.link_relion_tomo_movies({}, relion) == 0
    assert not (relion / "dummy_tiltseries.mrc").exists()


def test_prepare_relion_tomo_star_links_movies(tmp_path, monkeypatch):
    job = tmp_path / "job"
    parent = tmp_path / "preprocess"
    (parent / "mrc").mkdir(parents=True)
    (parent / "mrc" / "tilt7.mrc").write_bytes(b"mrc")
    relion = job / "relion"
    relion.mkdir(parents=True)
    _write_movies_tomograms(relion)
    monkeypatch.chdir(job)
    monkeypatch.setattr(relion5, "inherit_upstream_tomo_relion_params", lambda p: None)
    monkeypatch.setattr(relion5, "_link_upstream_warp_assets_for_relion_export", lambda *a, **k: None)
    relion5.prepare_relion_tomo_star({"data_parent": str(parent), "data_set": "job"})
    dest = relion / "Movies" / "tilt7.mrc"
    assert dest.is_symlink()
    assert dest.resolve() == (parent / "mrc" / "tilt7.mrc").resolve()


def _class3d_params_with_legacy_placeholders(**overrides):
    params = {
        "micromon_block": "tomo-relion-class3d",
        "relion_refine_general_iter": -1,
        "relion_refine_init_ini_high": -1.0,
        "relion_gui_io_ini_high": 60.0,
    }
    params.update(overrides)
    relion5.apply_relion_gui_aliases(params)
    return params


def test_class3d_iter_and_ini_high_ignore_legacy_placeholders():
    params = _class3d_params_with_legacy_placeholders(
        relion_gui_optim_iter=1, relion_gui_ref_ini_high=4.0
    )
    assert relion5._first_positive_param(
        params, relion5.RELION_ITER_KEYS, 25, cast=int
    ) == 1
    assert relion5._first_positive_param(
        params, relion5.RELION_INI_HIGH_KEYS, 60
    ) == 4.0


def test_class3d_iter_and_ini_high_fall_back_to_defaults():
    params = _class3d_params_with_legacy_placeholders(relion_gui_io_ini_high=None)
    assert relion5._first_positive_param(
        params, relion5.RELION_ITER_KEYS, 25, cast=int
    ) == 25
    assert relion5._first_positive_param(
        params, relion5.RELION_INI_HIGH_KEYS, 60
    ) == 60


def test_class3d_negative_particle_diameter_passes_through():
    params = _class3d_params_with_legacy_placeholders(
        relion_gui_optim_particle_diameter=-1,
        relion_classify_optimize_particle_diameter=-1.0,
        particle_rad=210.0,
    )
    assert relion5._relion_particle_diameter(params) == -1.0
    assert params["particle_rad"] == 210.0


def test_class3d_empty_particle_diameter_uses_particle_rad():
    params = _class3d_params_with_legacy_placeholders(particle_rad=210.0)
    assert relion5._relion_particle_diameter(params) == 420.0


def test_class3d_legacy_iter_still_used_without_gui_value():
    params = _class3d_params_with_legacy_placeholders(relion_refine_general_iter=7)
    assert relion5._first_positive_param(
        params, relion5.RELION_ITER_KEYS, 25, cast=int
    ) == 7


def _block(path, data_parent=None, relion_export=False, warp=False):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    config = f'data_parent = "{data_parent}"\n' if data_parent else ""
    (path / ".pyp_config.toml").write_text(config, encoding="utf-8")
    if relion_export:
        _write_opt_set(path / "relion" / "matching_optimisation_set.star", f"{path.name}_particles.star")
        _write_particles(path / "relion" / f"{path.name}_particles.star")
    if warp:
        (path / "warp" / "warp_tiltseries" / "particleseries").mkdir(parents=True)
    return path


def _export_chain(tmp_path):
    """job -> stack-extract (export) -> import -> foreign reconstruct (older export)."""
    foreign = _block(tmp_path / "foreign", relion_export=True, warp=True)
    imported = _block(tmp_path / "import", data_parent=foreign)
    extract = _block(tmp_path / "extract", data_parent=imported, relion_export=True, warp=True)
    job = _block(tmp_path / "job", data_parent=extract)
    return job, extract


def test_link_upstream_relion_tomo_prefers_nearest_export(tmp_path, monkeypatch):
    job, extract = _export_chain(tmp_path)
    monkeypatch.chdir(job)

    relion5.link_upstream_relion_tomo({"data_parent": str(extract)})

    linked = job / "relion" / "matching_optimisation_set.star"
    assert linked.resolve() == (extract / "relion" / "matching_optimisation_set.star").resolve()
    assert (job / "relion" / "extract_particles.star").is_symlink()
    assert not (job / "relion" / "foreign_particles.star").exists()


def test_upstream_warp_assets_prefer_nearest_export(tmp_path, monkeypatch):
    from pyp.postprocess import warptools

    job, extract = _export_chain(tmp_path)
    monkeypatch.chdir(job)
    relion5.link_upstream_relion_tomo({"data_parent": str(extract)})

    warptools.link_upstream_warp_assets_for_relion({"data_parent": str(extract)})

    assert (job / "warp").resolve() == (extract / "warp").resolve()
