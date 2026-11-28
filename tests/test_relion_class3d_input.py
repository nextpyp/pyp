import os
import sys
from pathlib import Path

import pytest
import toml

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


def test_latest_upstream_family_iteration(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    _producer(parent, "InitialModel", 10)
    latest, _ = _producer(parent, "InitialModel", 100)
    _producer(parent, "InitialModel", 50)
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    assert relion5._tomo_particle_optimisation_set({"data_parent": str(parent)}) == latest

    final, _ = _producer(parent, "Refine3D", None)
    _producer(parent, "Refine3D", 19)
    assert relion5._tomo_particle_optimisation_set({"data_parent": str(parent)}) == final


def test_initial_model_producer_owns_particles(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    opt, _ = _producer(parent, "InitialModel", 100)
    _write_opt_set(parent / "relion/matching_optimisation_set.star", "missing.star")
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    assert relion5._tomo_particle_optimisation_set({"data_parent": str(parent)}) == opt


def test_nearer_refine3d_owns_latest_particles(tmp_path, monkeypatch):
    initial = tmp_path / "initial"
    _producer(initial, "InitialModel", 100)
    refined = tmp_path / "refined"
    opt, _ = _producer(refined, "Refine3D", None, parent=initial)
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    assert relion5._tomo_particle_optimisation_set({"data_parent": str(refined)}) == opt


def test_running_class3d_output_is_not_an_input(tmp_path, monkeypatch):
    initial = tmp_path / "initial"
    opt, _ = _producer(initial, "InitialModel", 100)
    child = tmp_path / "child"
    _producer(child, "Class3D", 1, parent=initial)
    monkeypatch.chdir(child / "relion")
    assert relion5._tomo_particle_optimisation_set({"data_parent": str(initial)}) == opt


def test_tomo_ios_materializes_upstream_initial_model_members(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    opt, data = _producer(parent, "InitialModel", 100)
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    ios = relion5._tomo_class3d_ios_arg({"data_parent": str(parent)})
    members = relion5._resolved_tomo_ios_members(ios)
    assert members["_rlnTomoParticlesFile"] == data.resolve()
    assert members["_rlnTomoTomogramsFile"] == parent / "relion/tomograms.star"


def test_tomo_ios_materializes_complete_local_matching_set(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    opt = _write_opt_set(tmp_path / "matching_optimisation_set.star", "set_particles.star")
    particles = _write_particles(tmp_path / "set_particles.star")
    (tmp_path / "tomograms.star").write_text("data_global\n")
    ios = relion5._tomo_class3d_ios_arg({"data_parent": str(tmp_path / "missing-parent")})
    assert relion5._resolved_tomo_ios_members(ios)["_rlnTomoParticlesFile"] == particles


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


def test_newest_producer_overrides_old_working_set(tmp_path, monkeypatch):
    # The newest ancestor's input now wins over an older local working sidecar.
    parent = tmp_path / "parent"
    _, latest = _producer(parent, "Refine3D", None)
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    stale = _write_particles(child / "old_particles.star")
    _write_opt_set(child / relion5._WORKING_OPT_SET_NAME, str(stale))
    (child / "tomograms.star").write_text("data_global\n")
    ios = relion5._tomo_class3d_ios_arg({"data_parent": str(parent)})
    assert relion5._resolved_tomo_ios_members(ios)["_rlnTomoParticlesFile"] == latest


def test_tomo_ios_ignores_stale_working_sidecar(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_opt_set(tmp_path / "matching_optimisation_set.star", "set_particles.star")
    particles = _write_particles(tmp_path / "set_particles.star")
    (tmp_path / "tomograms.star").write_text("data_global\n")
    _write_opt_set(tmp_path / relion5._WORKING_OPT_SET_NAME, "/scratch/gone/missing.star")
    ios = relion5._tomo_class3d_ios_arg({"data_parent": str(tmp_path / "missing-parent")})
    assert relion5._resolved_tomo_ios_members(ios)["_rlnTomoParticlesFile"] == particles


def test_running_it000_does_not_hide_upstream_matching(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    _, particles = _producer(parent, None)
    child = tmp_path / "child"
    _producer(child, "Class3D", 0, parent=parent)
    monkeypatch.chdir(child)
    ios = relion5._tomo_class3d_ios_arg({"data_parent": str(parent)})
    assert relion5._resolved_tomo_ios_members(ios)["_rlnTomoParticlesFile"] == particles


def test_latest_producer_skips_iteration_zero(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    _producer(parent, "Class3D", 0)
    completed, _ = _producer(parent, "Class3D", 25)
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    assert relion5._tomo_particle_optimisation_set({"data_parent": str(parent)}) == completed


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


def test_tomo_sidecar_links_exact_source_members(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    opt, particles = _producer(parent, "Class3D", 25)
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    ios = relion5._materialize_tomo_ios(opt)
    members = relion5._resolved_tomo_ios_members(ios)
    assert members["_rlnTomoParticlesFile"] == particles
    assert Path("class3d_input_particles.star").resolve() == particles
    assert members["_rlnTomoTomogramsFile"] == parent / "relion/tomograms.star"


def test_tomo_sidecar_names_members_without_project_path(tmp_path, monkeypatch):
    # Relion reads a name containing '@' as index@stack, and project paths
    # hold the user's e-mail address.
    project = tmp_path / "users/someone@duke.edu/projects/p"
    parent = project / "tomo-stack-extract-a"
    opt, particles = _producer(parent, None)
    child = project / "tomo-initial-refine-relion-b/relion"
    child.mkdir(parents=True)
    monkeypatch.chdir(child)
    ios = relion5._materialize_tomo_ios(opt)
    text = Path(ios).read_text()
    assert "@" not in text
    assert "   ../../tomo-stack-extract-a/relion/particles.star\n" in text
    assert "   ../../tomo-stack-extract-a/relion/tomograms.star\n" in text
    members = relion5._resolved_tomo_ios_members(ios)
    assert members["_rlnTomoParticlesFile"] == particles.resolve()
    assert members["_rlnTomoTomogramsFile"] == (parent / "relion/tomograms.star").resolve()


def test_tomo_sidecar_replaces_inherited_link_with_relative_members(tmp_path, monkeypatch):
    # A new block links its parent's files, including the parent's own input
    # set; the link must not make the child's set use absolute names.
    project = tmp_path / "users/someone@duke.edu/projects/p"
    parent = project / "tomo-initial-refine-relion-a"
    opt, particles = _producer(parent, "InitialModel", 100)
    inherited = parent / "relion" / relion5._CLASS3D_IOS_NAME
    inherited.write_text("parent set\n")
    child = project / "tomo-relion-refinement-b/relion"
    child.mkdir(parents=True)
    (child / relion5._CLASS3D_IOS_NAME).symlink_to(inherited)
    monkeypatch.chdir(child)
    ios = relion5._materialize_tomo_ios(opt)
    text = Path(ios).read_text()
    assert "@" not in text
    assert not Path(ios).is_symlink()
    assert inherited.read_text() == "parent set\n"
    members = relion5._resolved_tomo_ios_members(ios)
    assert members["_rlnTomoParticlesFile"] == particles.resolve()


def test_tomo_ios_outside_working_directory_keeps_absolute_members(tmp_path, monkeypatch):
    # A set whose relion directory is not Relion's working directory keeps
    # absolute names, which both readers resolve the same way.
    opt, particles = _producer(tmp_path / "parent", "Class3D", 25)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    destination = tmp_path / "parent/relion/Select3D/optimisation_set.star"
    destination.parent.mkdir(parents=True)
    members = relion5._resolved_tomo_ios_members(opt)
    relion5._write_tomo_ios(opt, destination, members)
    assert str(particles.resolve()) in destination.read_text()
    assert relion5._resolved_tomo_ios_members(destination) == members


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


def _producer(root, family, iteration=7, parent=None):
    root.mkdir(parents=True, exist_ok=True)
    blocks = {"InitialModel": "tomo-initial-refine-relion",
              "Refine3D": "tomo-relion-refinement", "Class3D": "tomo-relion-class3d"}
    (root / ".pyp_config.toml").write_text(toml.dumps({
        "data_parent": str(parent or ""), "micromon_block": blocks.get(family, "tomo-stack-extract"),
        "data_mode": "tomo",
    }))
    relion = root / "relion"
    if family:
        stem = "run" if iteration is None else f"run_it{iteration:03d}"
        data = relion / family / "job001" / (stem + "_data.star")
        opt = data.with_name(stem + "_optimisation_set.star")
    else:
        data, opt = relion / "particles.star", relion / "matching_optimisation_set.star"
    _write_particles(data)
    _write_opt_set(opt, str(data.relative_to(relion)))
    (relion / "tomograms.star").write_text("data_global\n")
    return opt, data


@pytest.mark.parametrize("label", ["_rlnTomoParticlesFile", "_rlnTomoTomogramsFile"])
@pytest.mark.parametrize("state", ["missing_label", "missing_file", "empty_file"])
def test_newest_ios_requires_nonempty_members(tmp_path, monkeypatch, label, state):
    old = tmp_path / "old"
    _producer(old, "InitialModel", 100)
    parent = tmp_path / "new"
    opt, data = _producer(parent, "Refine3D", None, parent=old)
    target = data if label == "_rlnTomoParticlesFile" else parent / "relion/tomograms.star"
    if state == "missing_label":
        opt.write_text("".join(line for line in opt.read_text().splitlines(True)
                               if not line.startswith(label)))
    elif state == "missing_file":
        target.unlink()
    else:
        target.write_bytes(b"")
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    with pytest.raises(FileNotFoundError, match=label):
        relion5._tomo_class3d_ios_arg({"data_parent": str(parent)})
