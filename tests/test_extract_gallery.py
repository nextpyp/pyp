import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.inout.image import extract_gallery


def _write_success_log(root, name, message="nextPYP (tomo_stack_extract) finished successfully"):
    log_dir = root / "log"
    log_dir.mkdir(exist_ok=True)
    (log_dir / f"{name}.log").write_text(f"[INFO] {message}\n")


def _write_mrcs(path, n=3, size=8):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"mrcs")


def _skip_relion_star(monkeypatch):
    from pyp.extract import tomo_extract

    monkeypatch.setattr(tomo_extract, "write_stack_extract_relion_star", lambda *a, **k: None)


def test_gallery_writes_ten_and_keeps_list_on_retry(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(extract_gallery, "_write_webp", lambda image, dest: dest.write_text("webp"))
    monkeypatch.setattr(extract_gallery, "_stack_mean", lambda path: np.ones((8, 8)))
    for i in range(12):
        _write_mrcs(tmp_path / "relion" / "Extract" / "Micrographs" / f"mg{i:02d}.mrcs")

    written = extract_gallery.write_spa_extract_gallery(keep_existing=False)
    assert len(written) == 10
    first = extract_gallery.read_gallery_names()
    assert first == written
    assert (tmp_path / "webp" / extract_gallery.MONTAGE_NAME).is_file()

    written_retry = extract_gallery.write_spa_extract_gallery(keep_existing=True)
    assert written_retry == first


def test_gallery_writes_n_when_fewer_than_ten(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(extract_gallery, "_write_webp", lambda image, dest: dest.write_text("webp"))
    monkeypatch.setattr(extract_gallery, "_avgstack_mean", lambda path: np.ones((8, 8)))
    for i in range(3):
        _write_mrcs(tmp_path / "relion" / "stacks" / f"tilt{i}_stack.mrcs")

    written = extract_gallery.write_tomo_stack_gallery()
    assert len(written) == 3
    assert (tmp_path / "webp" / extract_gallery.MONTAGE_NAME).is_file()


def test_new_launch_without_list_resamples(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(extract_gallery, "_write_webp", lambda image, dest: dest.write_text("webp"))
    monkeypatch.setattr(extract_gallery, "_stack_mean", lambda path: np.ones((8, 8)))
    for i in range(12):
        _write_mrcs(tmp_path / "relion" / "Extract" / "Micrographs" / f"mg{i:02d}.mrcs")

    extract_gallery.write_spa_extract_gallery()
    extract_gallery.delete_gallery_list()
    assert extract_gallery.read_gallery_names() == []
    written = extract_gallery.write_spa_extract_gallery()
    assert len(written) == 10


def test_missing_stacks_are_skipped(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(extract_gallery, "_write_webp", lambda image, dest: dest.write_text("webp"))
    monkeypatch.setattr(extract_gallery, "_stack_mean", lambda path: None)
    (tmp_path / "relion" / "Extract" / "Micrographs").mkdir(parents=True)
    (tmp_path / "relion" / "Extract" / "Micrographs" / "missing.mrcs").write_bytes(b"not-a-stack")
    written = extract_gallery.write_spa_extract_gallery()
    assert written == []
    assert not (tmp_path / "webp" / extract_gallery.MONTAGE_NAME).exists()


def test_write_montage_is_2x3(tmp_path, monkeypatch):
    captured = {}

    def fake_write(image, dest):
        captured["image"] = np.asarray(image)
        dest.write_text("webp")

    monkeypatch.setattr(extract_gallery, "_write_webp", fake_write)
    tiles = [np.linspace(0, 1, 16).reshape(4, 4) + i for i in range(10)]
    extract_gallery._write_montage(tiles, tmp_path / extract_gallery.MONTAGE_NAME)
    montage = captured["image"]
    assert montage.shape == (8, 12)


def test_subvolume_extract_gate():
    from pyp.detect.core import tomo_subvolume_extract_is_required

    assert tomo_subvolume_extract_is_required(
        {"tomo_ext_size": 128, "tomo_ext_fmt": "3DAVG", "micromon_block": "tomo-subvol-extract"}
    )
    assert tomo_subvolume_extract_is_required(
        {"tomo_ext_size": 128, "tomo_ext_fmt": "3DAVG", "micromon_block": "tomo-picking"}
    )
    assert not tomo_subvolume_extract_is_required(
        {"tomo_ext_size": 128, "tomo_ext_fmt": "none", "micromon_block": "tomo-picking"}
    )
    assert not tomo_subvolume_extract_is_required(
        {"tomo_ext_size": 128, "tomo_ext_fmt": "3DAVG", "micromon_block": "tomo-initial-reconstruct"}
    )


def test_stack_extract_merge_uses_log_plus_artifact(tmp_path, monkeypatch):
    from pyp.extract import tomo_extract
    from pyp.inout.metadata import core as metadata_core

    monkeypatch.chdir(tmp_path)
    (tmp_path / "set.films").write_text("good\nbad\nleftover\n")
    stacks = tmp_path / "relion" / "stacks"
    stacks.mkdir(parents=True)
    (stacks / "good_stack.mrcs").write_bytes(b"mrcs")
    (stacks / "leftover_stack.mrcs").write_bytes(b"mrcs")
    _write_success_log(tmp_path, "good")
    (tmp_path / "log").mkdir(exist_ok=True)
    (tmp_path / "log" / "leftover.log").write_text("[ERROR] nextPYP (tomo_stack_extract) failed\n")

    def boom(*args, **kwargs):
        raise AssertionError("merge must not re-parse particle metadata")

    monkeypatch.setattr(metadata_core, "export_picking_relion_star", boom)
    monkeypatch.setattr(metadata_core, "tomo_extract_coordinates", boom)
    monkeypatch.setattr(tomo_extract, "write_tomo_stack_gallery", lambda keep_existing=False: [])
    _skip_relion_star(monkeypatch)

    missing = tomo_extract.merge_stack_extract({"data_set": "set"})
    assert missing == ["bad", "leftover"]

    (stacks / "bad_stack.mrcs").write_bytes(b"mrcs")
    _write_success_log(tmp_path, "bad")
    _write_success_log(tmp_path, "leftover")
    assert tomo_extract.merge_stack_extract({"data_set": "set"}) is None


def test_stack_extract_merge_writes_volumes_from_upstream(tmp_path, monkeypatch):
    from pyp.extract import tomo_extract

    monkeypatch.chdir(tmp_path)
    (tmp_path / "set.films").write_text("tiltA\n")
    stacks = tmp_path / "relion" / "stacks"
    stacks.mkdir(parents=True)
    (stacks / "tiltA_stack.mrcs").write_bytes(b"mrcs")
    _write_success_log(tmp_path, "tiltA")
    parent = tmp_path / "picking" / "frealign"
    parent.mkdir(parents=True)
    source = parent / "picking_original_volumes.txt"
    source.write_text(
        "number\tlwedge\n"
        "1\t-60\t60\t64\t64\t64\t128\t128\t128\t0\t0\t0\t1\t0\t0\t0\t0\t1\t0\t0\t0\t0\t1\t0\t0\t0\t0\t1\t1\t1\t1\t0\ttiltA_spk0001.rec\n"
    )
    monkeypatch.setattr(tomo_extract, "write_tomo_stack_gallery", lambda keep_existing=False: [])
    _skip_relion_star(monkeypatch)
    monkeypatch.setattr(
        tomo_extract,
        "_find_picking_volumes_file",
        lambda parameters: str(source),
    )
    monkeypatch.setattr(tomo_extract, "_load_series_coordinates", lambda *a, **k: None)

    missing = tomo_extract.merge_stack_extract(
        {"data_set": "set", "micromon_block": "tomo-stack-extract", "data_parent": str(tmp_path / "picking")}
    )
    assert missing is None
    dest = tmp_path / "frealign" / "set_original_volumes.txt"
    assert dest.is_file()
    assert "tiltA_spk0001.rec" in dest.read_text()


def test_stack_extract_skips_volumes_when_upstream_bz2_exists(tmp_path, monkeypatch):
    from pyp.extract import tomo_extract

    monkeypatch.chdir(tmp_path)
    parent = tmp_path / "parent" / "frealign" / "maps"
    parent.mkdir(parents=True)
    (parent / "parent_r01_02.bz2").write_bytes(b"archive")
    (tmp_path / "frealign").mkdir()
    leftover = tmp_path / "frealign" / "set_original_volumes.txt"
    leftover.write_text("identity\n")
    maps = tmp_path / "frealign" / "maps"
    maps.mkdir()
    (maps / "set_r01_01.bz2").write_bytes(b"identity-archive")
    (maps / "set_r01_01").mkdir()

    written = tomo_extract.write_stack_extract_volumes(
        {
            "data_set": "set",
            "micromon_block": "tomo-stack-extract",
            "data_parent": str(tmp_path / "parent"),
        }
    )
    assert written is None
    assert not leftover.exists()
    assert not (maps / "set_r01_01.bz2").exists()
    assert not (maps / "set_r01_01").exists()
    assert (maps / "parent_r01_02.bz2").is_file()


def test_stack_extract_merge_writes_volumes_from_coordinates(tmp_path, monkeypatch):
    from pyp.extract import tomo_extract
    import numpy as np

    monkeypatch.chdir(tmp_path)
    (tmp_path / "set.films").write_text("tiltA\n")
    stacks = tmp_path / "relion" / "stacks"
    stacks.mkdir(parents=True)
    (stacks / "tiltA_stack.mrcs").write_bytes(b"mrcs")
    _write_success_log(tmp_path, "tiltA")
    monkeypatch.setattr(tomo_extract, "write_tomo_stack_gallery", lambda keep_existing=False: [])
    _skip_relion_star(monkeypatch)
    monkeypatch.setattr(tomo_extract, "_find_picking_volumes_file", lambda parameters: None)
    monkeypatch.setattr(tomo_extract, "_find_upstream_volumes_file", lambda parameters: None)
    monkeypatch.setattr(
        tomo_extract,
        "_load_series_coordinates",
        lambda name, parameters: np.array([[10.0, 20.0, 30.0], [11.0, 21.0, 31.0]]),
    )
    monkeypatch.setattr(tomo_extract, "_tilt_range", lambda name, parameters: (-45.0, 45.0))

    missing = tomo_extract.merge_stack_extract(
        {"data_set": "set", "micromon_block": "tomo-stack-extract", "extract_box": 96}
    )
    assert missing is None
    dest = tmp_path / "frealign" / "set_original_volumes.txt"
    assert dest.is_file()
    text = dest.read_text()
    assert "tiltA_spk0000.rec" in text
    assert "tiltA_spk0001.rec" in text


def test_warp_export_only_on_stack_extract_block():
    from pyp.extract.tomo_extract import should_launch_warp_export

    stack = {"micromon_block": "tomo-stack-extract", "extract_particle_export": "warp"}
    refine = {"micromon_block": "tomo-new-coarse-refine", "extract_particle_export": "warp"}
    picking = {"micromon_block": "tomo-picking", "extract_particle_export": "warp"}

    assert should_launch_warp_export(stack)
    assert not should_launch_warp_export(refine)
    assert not should_launch_warp_export(picking)
    assert not should_launch_warp_export(
        {"micromon_block": "tomo-stack-extract", "extract_particle_export": "native"}
    )


def test_warp_export_skips_merge_job():
    from pyp.extract.tomo_extract import should_launch_warp_export

    warp = {"micromon_block": "tomo-stack-extract", "extract_particle_export": "warp"}
    native = {"micromon_block": "tomo-stack-extract", "extract_particle_export": "native"}
    assert should_launch_warp_export(warp)
    assert not should_launch_warp_export(native)


def test_stack_extract_merge_writes_relion_star(tmp_path, monkeypatch):
    from pyp.extract import tomo_extract

    monkeypatch.chdir(tmp_path)
    (tmp_path / "set.films").write_text("tiltA\n")
    stacks = tmp_path / "relion" / "stacks"
    stacks.mkdir(parents=True)
    (stacks / "tiltA_stack.mrcs").write_bytes(b"mrcs")
    _write_success_log(tmp_path, "tiltA")
    monkeypatch.setattr(tomo_extract, "write_tomo_stack_gallery", lambda keep_existing=False: [])
    monkeypatch.setattr(tomo_extract, "write_stack_extract_volumes", lambda parameters: None)
    called = {}

    def fake_star(parameters, names=None):
        called["names"] = list(names or [])
        dest = Path("relion") / "matching_optimisation_set.star"
        dest.write_text("data_\n")
        return dest

    monkeypatch.setattr(tomo_extract, "write_stack_extract_relion_star", fake_star)
    assert tomo_extract.merge_stack_extract({"data_set": "set"}) is None
    assert called["names"] == ["tiltA"]
    assert (tmp_path / "relion" / "matching_optimisation_set.star").is_file()


def test_write_stack_extract_relion_star_reuses_existing_opt_set(tmp_path, monkeypatch):
    from pyp.extract import tomo_extract

    monkeypatch.chdir(tmp_path)
    dest = tmp_path / "relion" / "matching_optimisation_set.star"
    dest.parent.mkdir(parents=True)
    dest.write_text("already\n")

    def boom(*args, **kwargs):
        raise AssertionError("must not rebuild Relion STAR when Warp already wrote it")

    monkeypatch.setattr("pyp.inout.metadata.core.export_picking_relion_star", boom)
    written = tomo_extract.write_stack_extract_relion_star({"data_set": "set"})
    assert Path(written).resolve() == dest.resolve()
    assert dest.read_text() == "already\n"


def test_write_stack_extract_relion_star_exports_without_rebuild(tmp_path, monkeypatch):
    from pyp.extract import tomo_extract

    monkeypatch.chdir(tmp_path)
    (tmp_path / "set.films").write_text("tiltA\n")
    called = {}

    def fake_export(parameters, imagelist, rebuild_stacks=True):
        called["names"] = list(imagelist)
        called["rebuild"] = rebuild_stacks
        dest = Path("relion") / "matching_optimisation_set.star"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            "data_\n\n"
            "_rlnTomoParticlesFile   set_particles.star\n"
            "_rlnTomoTomogramsFile   set_tomograms.star\n"
        )

    monkeypatch.setattr("pyp.inout.metadata.core.export_picking_relion_star", fake_export)
    dest = tomo_extract.write_stack_extract_relion_star(
        {"data_set": "set", "micromon_block": "tomo-stack-extract", "extract_box": 64}
    )
    assert called["names"] == ["tiltA"]
    assert called["rebuild"] is False
    assert dest.is_file()


def _write_series_star_fragments(root, name, optics_group=1, particle_id=1):
    relion = root / "relion"
    relion.mkdir(parents=True, exist_ok=True)
    (relion / f"{name}_tomograms.star").write_text(
        "data_global\n\nloop_ \n"
        "_rlnTomoName #1 \n_rlnTomoTiltSeriesName #2 \n_rlnOpticsGroupName #3 \n"
        f"{name}\tMovies/{name}.mrc\topticsGroup{optics_group}\n"
        f"\ndata_{name}\n\nloop_ \n_rlnDefocusU #1 \n1.0\n"
    )
    (relion / f"{name}_particles.star").write_text(
        "data_general\n\n_rlnTomoSubTomosAre2DStacks   1\n\n"
        "data_optics\n\nloop_ \n"
        "_rlnOpticsGroup #1 \n_rlnOpticsGroupName #2 \n"
        f"{optics_group}\topticsGroup{optics_group}\n"
        "data_particles\n\nloop_ \n"
        "_rlnTomoName #1 \n_rlnTomoParticleId #2 \n_rlnOpticsGroup #3 \n"
        f"{name}\t{particle_id}\t{optics_group}\n"
    )


def test_combine_series_relion_stars_merges_fragments(tmp_path, monkeypatch):
    from pyp.extract import tomo_extract

    monkeypatch.chdir(tmp_path)
    _write_series_star_fragments(tmp_path, "tiltA", optics_group=1, particle_id=1)
    _write_series_star_fragments(tmp_path, "tiltB", optics_group=1, particle_id=1)
    dest = tomo_extract.combine_series_relion_stars(
        {"data_set": "set"}, ["tiltA", "tiltB"]
    )
    assert dest == Path("relion") / "matching_optimisation_set.star"
    opt = dest.read_text()
    assert "set_particles.star" in opt
    assert "set_tomograms.star" in opt
    tomograms = (tmp_path / "relion" / "set_tomograms.star").read_text()
    assert "tiltA" in tomograms and "tiltB" in tomograms
    assert "opticsGroup1" in tomograms and "opticsGroup2" in tomograms
    particles = (tmp_path / "relion" / "set_particles.star").read_text()
    assert "tiltA" in particles and "tiltB" in particles
    assert particles.count("opticsGroup2") >= 1


def test_write_stack_extract_relion_star_combines_series_fragments(tmp_path, monkeypatch):
    from pyp.extract import tomo_extract

    monkeypatch.chdir(tmp_path)
    (tmp_path / "set.films").write_text("tiltA\ntiltB\n")
    _write_series_star_fragments(tmp_path, "tiltA")
    _write_series_star_fragments(tmp_path, "tiltB")

    def boom(*args, **kwargs):
        raise AssertionError("must combine per-series STAR fragments, not rebuild")

    monkeypatch.setattr("pyp.inout.metadata.core.export_picking_relion_star", boom)
    monkeypatch.setattr("pyp.inout.metadata.core.export_refinement_relion_star", boom)
    dest = tomo_extract.write_stack_extract_relion_star({"data_set": "set"})
    assert dest.is_file()
    assert (tmp_path / "relion" / "set_particles.star").is_file()


def test_write_stack_extract_relion_star_links_movies(tmp_path, monkeypatch):
    from pyp.extract import tomo_extract

    parent = tmp_path / "preprocess"
    (parent / "mrc").mkdir(parents=True)
    (parent / "mrc" / "tiltA.mrc").write_bytes(b"mrc")
    job = tmp_path / "extract"
    job.mkdir()
    monkeypatch.chdir(job)
    (job / "set.films").write_text("tiltA\n")
    _write_series_star_fragments(job, "tiltA")
    dest = tomo_extract.write_stack_extract_relion_star(
        {"data_set": "set", "data_parent": str(parent)}
    )
    assert dest.is_file()
    movie = job / "relion" / "Movies" / "tiltA.mrc"
    assert movie.is_symlink()
    assert movie.resolve() == (parent / "mrc" / "tiltA.mrc").resolve()


def test_write_stack_extract_relion_star_uses_refined_parfile(tmp_path, monkeypatch):
    from pyp.extract import tomo_extract

    monkeypatch.chdir(tmp_path)
    (tmp_path / "set.films").write_text("tiltA\n")
    maps = tmp_path / "frealign" / "maps"
    maps.mkdir(parents=True)
    (maps / "set_r01_02.bz2").write_bytes(b"bz2")
    called = {}

    def fake_refine(parameters, imagelist=None):
        called["names"] = list(imagelist or [])
        dest = Path("relion") / "matching_optimisation_set.star"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("refined\n")
        return dest

    def boom(*args, **kwargs):
        raise AssertionError("must use refined parfile STAR export, not picking")

    monkeypatch.setattr("pyp.inout.metadata.core.export_refinement_relion_star", fake_refine)
    monkeypatch.setattr("pyp.inout.metadata.core.export_picking_relion_star", boom)
    dest = tomo_extract.write_stack_extract_relion_star(
        {"data_set": "set", "micromon_block": "tomo-stack-extract", "extract_box": 64}
    )
    assert called["names"] == ["tiltA"]
    assert dest.read_text() == "refined\n"


def test_decompress_parameter_file_uses_absolute_path_when_scratch_differs(tmp_path, monkeypatch):
    from pyp.inout.metadata import frealign_parfile

    project = tmp_path / "project"
    scratch = tmp_path / "scratch"
    maps = project / "frealign" / "maps"
    maps.mkdir(parents=True)
    scratch.mkdir()
    bz2 = maps / "set_r01_02.bz2"
    bz2.write_bytes(b"archive")
    seen = {}

    def fake_decompress(input, threads=1, top=None):
        seen["cwd"] = os.getcwd()
        seen["input"] = input
        dest = Path(os.getcwd()) / (top or Path(input).name[:-4])
        dest.mkdir()
        (dest / "tilt1_r01.cistem").write_text("cistem")

    monkeypatch.chdir(project)
    monkeypatch.setenv("PYP_SCRATCH", str(scratch))
    monkeypatch.setattr(frealign_parfile.Parameters, "decompress_file", fake_decompress)

    out = frealign_parfile.Parameters.decompress_parameter_file(
        "frealign/maps/set_r01_02.bz2", threads=1
    )
    assert Path(seen["input"]).is_absolute()
    assert Path(seen["input"]) == bz2.resolve()
    assert seen["cwd"] == str(scratch)
    assert Path(out).is_dir()
    assert (Path(out) / "tilt1_r01.cistem").is_file()


def test_stage_refinement_parfile_decompresses_copied_bz2_in_scratch(tmp_path, monkeypatch):
    from pyp.inout.metadata import core as metadata_core
    from pyp.inout.metadata import frealign_parfile

    parent = tmp_path / "parent" / "frealign" / "maps"
    project = tmp_path / "project"
    scratch = tmp_path / "scratch"
    parent.mkdir(parents=True)
    project.mkdir()
    scratch.mkdir()
    src = parent / "parent_r01_02.bz2"
    src.write_bytes(b"archive")

    def fake_decompress(input, threads=1, top=None):
        assert Path(input).is_absolute()
        dest = Path(os.getcwd()) / (top or Path(input).name[:-4])
        dest.mkdir()
        (dest / "tilt1_r01.cistem").write_text("cistem")

    monkeypatch.chdir(project)
    monkeypatch.setenv("PYP_SCRATCH", str(scratch))
    monkeypatch.setattr(frealign_parfile.Parameters, "decompress_file", fake_decompress)
    monkeypatch.setattr(
        "pyp.system.mpi.submit_function_to_workers",
        lambda fn, arguments, log_level=None: [fn(*a) for a in arguments],
    )

    staged = metadata_core._stage_refinement_parfile(str(src), {"slurm_tasks": 1})
    dest = project / "frealign" / "maps" / "parent_r01_02"
    assert Path(staged) == dest
    assert (dest / "tilt1_r01.cistem").is_file()
    assert src.is_file()


def test_find_upstream_refinement_parfile_skips_volumes_txt(tmp_path, monkeypatch):
    from pyp.inout.metadata import core as metadata_core

    monkeypatch.chdir(tmp_path)
    volumes = tmp_path / "frealign" / "set_original_volumes.txt"
    volumes.parent.mkdir(parents=True)
    volumes.write_text("1 tiltA_spk0000.rec\n")
    assert metadata_core.find_upstream_refinement_parfile({"data_set": "set"}) is None

    maps = tmp_path / "frealign" / "maps"
    maps.mkdir(parents=True)
    par = maps / "set_r01_03.bz2"
    par.write_bytes(b"bz2")
    found = metadata_core.find_upstream_refinement_parfile({"data_set": "set"})
    assert Path(found).resolve() == par.resolve()


def test_export_picking_relion_star_skips_recrop_when_stack_exists(tmp_path, monkeypatch):
    from pyp.inout.metadata import core as metadata_core

    monkeypatch.chdir(tmp_path)
    (tmp_path / "relion" / "stacks").mkdir(parents=True)
    (tmp_path / "relion" / "stacks" / "tiltA_stack.mrcs").write_bytes(b"mrcs")
    volumes = tmp_path / "frealign" / "set_original_volumes.txt"
    volumes.parent.mkdir(parents=True)
    volumes.write_text("1 tiltA_spk0000.rec\n")

    class _Alignment:
        def to_binary(self, *args, **kwargs):
            return None

    monkeypatch.setattr(metadata_core, "_find_picking_volumes_file", lambda parameters: str(volumes))
    monkeypatch.setattr(metadata_core, "_upstream_particle_export_root", lambda parameters: None)
    monkeypatch.setattr(metadata_core, "_symlink_upstream_tilt_series_assets", lambda *a, **k: None)
    monkeypatch.setattr(metadata_core, "tomo_extract_coordinates", lambda *a, **k: [_Alignment()])

    def boom(*args, **kwargs):
        raise AssertionError("must not recrop stacks during stack-extract STAR export")

    monkeypatch.setattr(metadata_core, "_build_relion_tomo_stack_from_parfile", boom)
    monkeypatch.setattr(metadata_core, "_ensure_particle_stack", boom)

    class _Meta:
        def __init__(self, *args, **kwargs):
            pass

        def meta2Star(self, filename, imagelist, **kwargs):
            relion = Path("relion")
            relion.mkdir(exist_ok=True)
            (relion / "matching_optimisation_set.star").write_text("data_\n")
            (relion / f"{filename.replace('.star', '')}_particles.star").write_text("data_particles\n")
            (relion / f"{filename.replace('.star', '')}_tomograms.star").write_text("data_global\n")

    monkeypatch.setattr(metadata_core.pyp_metadata, "GlobalMetadata", _Meta)
    metadata_core.export_picking_relion_star(
        {"data_set": "set", "extract_box": 64, "scope_pixel": 1.0},
        ["tiltA"],
        rebuild_stacks=False,
    )
    assert (tmp_path / "relion" / "matching_optimisation_set.star").is_file()


def test_empty_picking_volumes_are_ignored(tmp_path):
    from pyp.extract import tomo_extract

    empty = tmp_path / "picking_original_volumes.txt"
    empty.write_text("number\tlwedge\tuwedge\tfilename\n")
    assert tomo_extract._volumes_has_particles(str(empty)) is False
    assert tomo_extract._volumes_lists_series(str(empty), "tilt1") is False

    populated = tmp_path / "populated.txt"
    populated.write_text(
        "1\t-60\t60\t64\t64\t64\t128\t128\t128\t0\t0\t0\t1\t0\t0\t0\t0\t1\t0\t0\t0\t0\t1\t0\t0\t0\t0\t1\t1\t1\t1\t0\ttilt1_spk0000.rec\n"
    )
    assert tomo_extract._volumes_lists_series(str(populated), "tilt1") is True
    assert tomo_extract._volumes_lists_series(str(populated), "tilt2") is False


def test_extract_parfile_is_built_from_volumes(tmp_path, monkeypatch):
    from pyp.extract import tomo_extract
    from pyp.inout.metadata import frealign_parfile

    class FakeParx:
        def get_num_rows(self):
            return 2

        def to_binary(self, par, extended_output=None):
            Path(par).write_text("cistem")
            if extended_output:
                Path(extended_output).write_text("extended")

    monkeypatch.chdir(tmp_path)
    (tmp_path / "set.films").write_text("tiltA\n")
    (tmp_path / "frealign").mkdir()
    volumes = tmp_path / "frealign" / "set_original_volumes.txt"
    volumes.write_text("1\ttiltA_spk0000.rec\n")
    monkeypatch.setattr(
        tomo_extract, "write_stack_extract_volumes", lambda parameters: str(volumes)
    )
    monkeypatch.setattr(
        tomo_extract,
        "_symlink_upstream_tilt_series_assets",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "pyp.inout.metadata.core.tomo_extract_coordinates",
        lambda *a, **k: [FakeParx()],
    )

    def fake_compress(input_name, output, threads=1):
        Path(output).write_bytes(b"bz2")

    monkeypatch.setattr(
        frealign_parfile.Parameters, "compress_parameter_file", fake_compress
    )

    archive = tomo_extract.write_extract_parfile_from_volumes(
        {
            "data_set": "set",
            "micromon_block": "tomo-stack-extract",
            "extract_box": 64,
        }
    )
    assert archive.name == "set_r01_01.bz2"
    assert archive.is_file()
    assert (tmp_path / "frealign" / "maps" / "set_r01_01" / "tiltA_r01.cistem").is_file()
    assert (
        tmp_path / "frealign" / "maps" / "set_r01_01" / "tiltA_r01_extended.cistem"
    ).is_file()


def test_identity_volumes_use_zero_based_spk_names(tmp_path, monkeypatch):
    from pyp.extract import tomo_extract

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        tomo_extract,
        "_load_series_coordinates",
        lambda name, parameters: np.array([[10.0, 20.0, 30.0], [11.0, 21.0, 31.0]]),
    )
    monkeypatch.setattr(tomo_extract, "_tilt_range", lambda name, parameters: (-45.0, 45.0))

    dest = tmp_path / "frealign" / "tilt1_volumes.txt"
    written = tomo_extract.write_identity_volumes_for_series(
        "tilt1", {"extract_box": 64}, dest
    )
    text = Path(written).read_text()
    assert "tilt1_spk0000.rec" in text
    assert "tilt1_spk0001.rec" in text
    assert "tilt1_spk0002.rec" not in text


def test_run_stack_split_uses_csp_extract_path(tmp_path, monkeypatch):
    from pyp.extract import tomo_extract

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYP_SCRATCH", str(tmp_path / "scratch"))
    (tmp_path / "mrc").mkdir()
    (tmp_path / "pkl").mkdir()
    (tmp_path / "mrc" / "tilt1.mrc").write_bytes(b"mrc")
    (tmp_path / "pkl" / "tilt1.pkl").write_bytes(b"pkl")
    (tmp_path / "set.films").write_text("tilt1\n")

    called = {}

    class _Parx:
        def get_num_rows(self):
            return 3

    def fake_coords(*args, **kwargs):
        called["coords"] = True
        called["volumes"] = args[1].get("refine_parfile_tomo")
        return [_Parx()]

    def fake_frames(*args, **kwargs):
        called["frames"] = True
        stackfile = args[4]
        Path(stackfile).parent.mkdir(parents=True, exist_ok=True)
        Path(stackfile).write_bytes(b"stack")
        return 3

    def boom(*args, **kwargs):
        raise AssertionError("stack extract must not fall back to 3D extract_spk_direct")

    monkeypatch.setattr(tomo_extract, "extract_micrograph_name_from_argv", lambda: "tilt1")
    monkeypatch.setattr(
        tomo_extract, "_upstream_particle_export_root", lambda parameters: None
    )
    monkeypatch.setattr(
        tomo_extract, "_symlink_upstream_tilt_series_assets", lambda *a, **k: None
    )
    monkeypatch.setattr(
        tomo_extract,
        "_load_series_coordinates",
        lambda name, parameters: np.array([[1.0, 2.0, 3.0]]),
    )
    monkeypatch.setattr(tomo_extract, "_tilt_range", lambda name, parameters: (-60.0, 60.0))
    monkeypatch.setattr(
        "pyp.system.db_comm.load_csp_results", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "pyp.system.db_comm.load_config_files", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "pyp.inout.metadata.core.csp_extract_coordinates", fake_coords
    )
    monkeypatch.setattr("pyp_main.csp_extract_frames", fake_frames)
    monkeypatch.setattr(
        "pyp.inout.metadata.core._extract_particle_stack", boom
    )
    monkeypatch.setattr(
        "pyp.inout.metadata.core._ensure_particle_stack", boom
    )
    monkeypatch.setattr(
        "pyp.inout.metadata.core._build_relion_tomo_stack_from_parfile", boom
    )
    monkeypatch.setattr(tomo_extract, "write_series_relion_star", lambda *a, **k: None)
    monkeypatch.setattr(tomo_extract, "_run_csp_particle_extract", lambda *a, **k: None)
    monkeypatch.setattr(tomo_extract, "_write_dummy_csp_reference", lambda *a, **k: None)

    dest = tomo_extract.run_stack_split(
        {
            "micromon_block": "tomo-stack-extract",
            "data_set": "set",
            "extract_box": 64,
            "extract_bin": 4,
            "scope_pixel": 1.0,
        }
    )
    assert called.get("coords")
    assert called.get("frames")
    assert called.get("volumes")
    assert Path(called["volumes"]).is_file()
    assert "tilt1_spk0000.rec" in Path(called["volumes"]).read_text()
    assert Path(called["volumes"]).is_relative_to(tmp_path / "scratch")
    assert not (tmp_path / "frealign" / "tilt1_volumes.txt").exists()
    assert dest and Path(dest).is_file()
    assert dest.endswith("relion/stacks/tilt1_stack.mrcs")


def test_run_stack_split_extracts_from_refined_parfile(tmp_path, monkeypatch):
    """Below a refinement, the split must crop and write the STAR from the refined
    rows, not from the picking volumes (which carry the initial orientations)."""
    from pyp.extract import tomo_extract

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYP_SCRATCH", str(tmp_path / "scratch"))
    (tmp_path / "mrc").mkdir()
    (tmp_path / "pkl").mkdir()
    (tmp_path / "mrc" / "tilt1.mrc").write_bytes(b"mrc")
    (tmp_path / "pkl" / "tilt1.pkl").write_bytes(b"pkl")
    (tmp_path / "set.films").write_text("tilt1\n")
    # What _stage_refined_parfile_for_extract leaves in the block at launch.
    staged = tmp_path / "frealign" / "maps" / "parent_r01_02"
    staged.mkdir(parents=True)
    (staged / "tilt1_r01.cistem").write_bytes(b"refined")
    (staged / "tilt1_r01_extended.cistem").write_bytes(b"refined-ext")
    (staged / "tilt10_r01.cistem").write_bytes(b"other series")
    upstream = str(tmp_path / "parent" / "frealign" / "maps" / "parent_r01_02.bz2")
    monkeypatch.setattr(
        "pyp.inout.metadata.core.find_upstream_refinement_parfile", lambda p: upstream
    )

    seen = {}

    class _Parx:
        def get_num_rows(self):
            return 3

    def fake_coords(name, parameters, working_path, *args, **kwargs):
        seeded = Path(working_path) / "frealign" / "maps" / "set_r01_01"
        seen["cistem"] = (seeded / "tilt1_r01.cistem").read_bytes()
        seen["extended"] = (seeded / "tilt1_r01_extended.cistem").read_bytes()
        seen["refine_parfile_tomo"] = parameters.get("refine_parfile_tomo")
        return [_Parx()]

    def fake_frames(*args, **kwargs):
        Path(args[4]).parent.mkdir(parents=True, exist_ok=True)
        Path(args[4]).write_bytes(b"stack")

    def no_volumes(*args, **kwargs):
        raise AssertionError("refined parfile available: picking volumes must not be used")

    monkeypatch.setattr(tomo_extract, "extract_micrograph_name_from_argv", lambda: "tilt1")
    monkeypatch.setattr(tomo_extract, "_upstream_particle_export_root", lambda parameters: None)
    monkeypatch.setattr(tomo_extract, "_symlink_upstream_tilt_series_assets", lambda *a, **k: None)
    monkeypatch.setattr(tomo_extract, "_ensure_stack_extract_volumes", no_volumes)
    monkeypatch.setattr("pyp.system.db_comm.load_csp_results", lambda *a, **k: None)
    monkeypatch.setattr("pyp.system.db_comm.load_config_files", lambda *a, **k: None)
    monkeypatch.setattr("pyp.inout.metadata.core.csp_extract_coordinates", fake_coords)
    monkeypatch.setattr("pyp_main.csp_extract_frames", fake_frames)
    monkeypatch.setattr(tomo_extract, "write_series_relion_star", lambda *a, **k: None)
    monkeypatch.setattr(tomo_extract, "_run_csp_particle_extract", lambda *a, **k: None)
    monkeypatch.setattr(tomo_extract, "_write_dummy_csp_reference", lambda *a, **k: None)

    dest = tomo_extract.run_stack_split(
        {
            "micromon_block": "tomo-stack-extract",
            "data_set": "set",
            "extract_box": 64,
            "extract_bin": 4,
            "scope_pixel": 1.0,
            "refine_parfile_tomo": upstream,
        }
    )
    assert seen["cistem"] == b"refined"
    assert seen["extended"] == b"refined-ext"
    assert seen["refine_parfile_tomo"] == upstream
    assert dest and dest.endswith("relion/stacks/tilt1_stack.mrcs")


def test_write_stack_from_parx_crops_raw_tilt_series(tmp_path, monkeypatch):
    from pyp.extract import tomo_extract
    from pyp.inout.metadata.cistem_star_file import (
        IMIND,
        ORIGINAL_X_POSITION,
        ORIGINAL_Y_POSITION,
        POSITION_IN_STACK,
    )

    class _Parx:
        def get_data(self):
            return np.array(
                [
                    [1, 40.0, 80.0, 0],
                    [2, 48.0, 88.0, 1],
                ],
                dtype=float,
            )

        def get_index_of_column(self, col):
            return {
                POSITION_IN_STACK: 0,
                ORIGINAL_X_POSITION: 1,
                ORIGINAL_Y_POSITION: 2,
                IMIND: 3,
            }[col]

    cropped = []

    def fake_readframe(path, idx):
        return np.ones((32, 32), dtype=np.float32) * (idx + 1)

    def fake_crop(frame, x, y, boxsize):
        cropped.append((x, y, boxsize, float(frame[0, 0])))
        return np.ones((boxsize, boxsize), dtype=np.float32)

    written = []

    monkeypatch.setattr("pyp.inout.image.mrc.readframe", fake_readframe)
    monkeypatch.setattr(
        "pyp.inout.metadata.core._crop_particle_from_frame", fake_crop
    )
    monkeypatch.setattr("pyp.inout.image.mrc.write", lambda img, dest: written.append(dest))
    monkeypatch.setattr("pyp.inout.image.mrc.append", lambda img, dest: written.append(dest))

    image = tmp_path / "frealign" / "tilt1.mrc"
    image.parent.mkdir()
    image.write_bytes(b"mrc")
    dest = tmp_path / "relion" / "stacks" / "tilt1_stack.mrcs"
    result = tomo_extract._write_stack_from_parx(_Parx(), str(image), dest, 8, 4)
    assert result == str(dest)
    assert cropped == [(10.0, 20.0, 8, 1.0), (12.0, 22.0, 8, 2.0)]
    assert written[0] == str(dest)


def test_write_stack_from_parx_keeps_failed_crops(tmp_path, monkeypatch):
    from pyp.extract import tomo_extract
    from pyp.inout.metadata.cistem_star_file import (
        IMIND,
        ORIGINAL_X_POSITION,
        ORIGINAL_Y_POSITION,
        POSITION_IN_STACK,
    )

    class _Parx:
        def get_data(self):
            return np.array(
                [
                    [1, 40.0, 80.0, 0],
                    [2, 48.0, 88.0, 1],
                ],
                dtype=float,
            )

        def get_index_of_column(self, col):
            return {
                POSITION_IN_STACK: 0,
                ORIGINAL_X_POSITION: 1,
                ORIGINAL_Y_POSITION: 2,
                IMIND: 3,
            }[col]

    written = []

    def fake_crop(frame, x, y, boxsize):
        if float(frame[0, 0]) > 1:
            return None
        return np.ones((boxsize, boxsize), dtype=np.float32)

    monkeypatch.setattr(
        "pyp.inout.image.mrc.readframe",
        lambda path, idx: np.ones((32, 32), dtype=np.float32) * (idx + 1),
    )
    monkeypatch.setattr("pyp.inout.metadata.core._crop_particle_from_frame", fake_crop)
    monkeypatch.setattr("pyp.inout.image.mrc.write", lambda img, dest: written.append(("write", img.shape)))
    monkeypatch.setattr("pyp.inout.image.mrc.append", lambda img, dest: written.append(("append", img.shape)))

    image = tmp_path / "frealign" / "tilt1.mrc"
    image.parent.mkdir()
    image.write_bytes(b"mrc")
    dest = tmp_path / "relion" / "stacks" / "tilt1_stack.mrcs"
    result = tomo_extract._write_stack_from_parx(_Parx(), str(image), dest, 8, 4)
    assert result == str(dest)
    assert written == [("write", (8, 8)), ("append", (8, 8))]


def test_collect_tomo_stack_candidates_skips_per_particle(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stacks = tmp_path / "relion" / "stacks"
    stacks.mkdir(parents=True)
    (stacks / "tilt1_stack.mrcs").write_bytes(b"mrcs")
    (stacks / "tilt1_p00001_stack.mrcs").write_bytes(b"mrcs")
    (stacks / "tilt2_stack.mrcs").write_bytes(b"mrcs")
    found = extract_gallery.collect_tomo_stack_candidates()
    assert [name for name, _ in found] == ["tilt1", "tilt2"]


def test_collect_warp_candidates_are_tilt_series_directories(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    series = tmp_path / "warp" / "warp_tiltseries" / "particleseries" / "tilt1"
    series.mkdir(parents=True)
    (series / "tilt1_000001.mrcs").write_bytes(b"a")
    (series / "tilt1_000002.mrcs").write_bytes(b"b")
    (series / "notes.txt").write_text("ignore")
    found = extract_gallery.collect_tomo_stack_candidates()
    assert [name for name, _ in found] == ["tilt1"]
    assert Path(found[0][1]).resolve() == series.resolve()


def test_warp_series_projection_averages_every_particle(tmp_path, monkeypatch):
    series = tmp_path / "tilt1"
    series.mkdir()
    first = series / "tilt1_000001.mrcs"
    second = series / "tilt1_000002.mrcs"
    (series / "other.mrcs").write_bytes(b"skip")
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    images = {
        str(first): np.ones((4, 4)),
        str(second): np.full((4, 4), 3.0),
    }
    monkeypatch.setattr(extract_gallery, "_stack_mean", lambda path: images[str(path)])
    image = extract_gallery._warp_series_projection(series)
    np.testing.assert_allclose(image, np.full((4, 4), 2.0))


def test_warp_gallery_writes_series_average(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    series = tmp_path / "warp" / "warp_tiltseries" / "particleseries" / "tilt1"
    series.mkdir(parents=True)
    (series / "tilt1_000001.mrcs").write_bytes(b"a")
    (series / "tilt1_000002.mrcs").write_bytes(b"b")
    seen = []

    def fake_projection(path):
        seen.append(Path(path))
        return np.ones((4, 4))

    monkeypatch.setattr(extract_gallery, "_write_webp", lambda image, dest: Path(dest).write_text("webp"))
    monkeypatch.setattr(extract_gallery, "_warp_series_projection", fake_projection)
    written = extract_gallery.write_tomo_stack_gallery()
    assert written == ["tilt1"]
    assert seen == [series]
    assert (tmp_path / "webp" / "tilt1_stack_avg.webp").is_file()


def test_avgstack_section_range_uses_whole_stack():
    assert extract_gallery._avgstack_section_range("stack.mrcs") == "/"


def test_avgstack_mean_uses_imod_and_cleans_up(tmp_path, monkeypatch):
    stack = tmp_path / "tilt1_stack.mrcs"
    stack.write_bytes(b"mrcs")
    written = {}

    def fake_avgstack(inp, out, sections="/"):
        written["in"] = inp
        written["out"] = out
        written["sections"] = sections
        Path(out).write_bytes(b"avg")
        return "ok", None

    monkeypatch.setattr(extract_gallery, "_avgstack_section_range", lambda path: "0,249")
    monkeypatch.setattr(extract_gallery, "avgstack", fake_avgstack)
    monkeypatch.setattr(extract_gallery, "_stack_mean", lambda path: np.ones((8, 8)))
    image = extract_gallery._avgstack_mean(stack)
    assert np.array_equal(image, np.ones((8, 8)))
    assert written["in"] == str(stack)
    assert written["sections"] == "0,249"
    assert written["out"].endswith("_gallery_avg.mrc")
    assert not Path(written["out"]).exists()


def test_parfile_dir_for_series_isolates_cistem(tmp_path, monkeypatch):
    from pyp.extract import tomo_extract

    monkeypatch.chdir(tmp_path)

    class _Par:
        def get_num_rows(self):
            return 1

        def to_binary(self, dest, extended_output=None):
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).write_text("cistem")
            if extended_output:
                Path(extended_output).write_text("extended")

    dest = tomo_extract._parfile_dir_for_series({"data_set": "set"}, "tilt8", [_Par()])
    isolated = tmp_path / "frealign" / "maps" / "tilt8"
    assert Path(dest).resolve() == isolated.resolve()
    assert (isolated / "tilt8_r01.cistem").read_text() == "cistem"
    assert not (tmp_path / "frealign" / "maps" / "tilt8_r01.cistem").exists()


def test_read_global_parfile_keeps_only_imagelist_series(tmp_path, monkeypatch):
    from pyp.inout.metadata import cistem_star_file, pyp_metadata

    maps = tmp_path / "frealign" / "maps"
    maps.mkdir(parents=True)
    (maps / "tilt8_r01.cistem").write_text("keep")
    (maps / "tilt9_r01.cistem").write_text("drop")
    called = {}

    def fake_merge(binary_list, **kwargs):
        called["files"] = sorted(Path(path).name for path in binary_list)
        called["imagelist"] = kwargs.get("imagelist")
        return np.zeros((1, len(cistem_star_file.Parameters.HEADER_STRS))), {}, {}

    monkeypatch.setattr(
        cistem_star_file, "merge_all_binary_with_filmid", fake_merge
    )
    meta = pyp_metadata.GlobalMetadata.__new__(pyp_metadata.GlobalMetadata)
    meta.Read_GlobalParfile(str(maps), imagelist=["tilt8"])
    assert called["files"] == ["tilt8_r01.cistem"]
    assert called["imagelist"] == ["tilt8"]


def test_ensure_first_iter_csp_volumes_keeps_populated_parent(tmp_path, monkeypatch):
    from pyp.extract import tomo_extract

    monkeypatch.chdir(tmp_path)
    (tmp_path / "frealign").mkdir()
    parent = tmp_path / "frealign" / "picking_original_volumes.txt"
    parent.write_text(
        "1\t-60\t60\t64\t64\t64\t128\t128\t128\t0\t0\t0\t1\t0\t0\t0\t0\t1\t0\t0\t0\t0\t1\t0\t0\t0\t0\t1\t1\t1\t1\t0\ttilt1_spk0000.rec\n"
    )
    dest = tomo_extract.ensure_first_iter_csp_volumes(
        {
            "refine_parfile_tomo": str(parent),
            "micromon_block": "tomo-initial-reconstruct",
            "data_set": "recon",
            "extract_box": 64,
        }
    )
    assert Path(dest).resolve() == parent.resolve()


def test_ensure_first_iter_csp_volumes_writes_identity_when_parent_empty(
    tmp_path, monkeypatch
):
    from pyp.extract import tomo_extract

    monkeypatch.chdir(tmp_path)
    (tmp_path / "frealign").mkdir()
    empty = tmp_path / "frealign" / "picking_original_volumes.txt"
    empty.write_text("number\tlwedge\tuwedge\tfilename\n")
    monkeypatch.setattr(
        tomo_extract,
        "_load_series_coordinates",
        lambda name, parameters: np.array([[10.0, 20.0, 30.0]]),
    )
    monkeypatch.setattr(tomo_extract, "_tilt_range", lambda name, parameters: (-60.0, 60.0))

    dest = tomo_extract.ensure_first_iter_csp_volumes(
        {
            "refine_parfile_tomo": str(empty),
            "micromon_block": "tomo-initial-reconstruct",
            "data_set": "recon",
            "extract_box": 64,
        },
        name="tilt1",
    )
    assert dest
    text = Path(dest).read_text()
    assert "tilt1_spk0000.rec" in text
    assert Path(dest).name == "tilt1_volumes.txt"


def test_generate_list_of_all_subvolumes_runs_for_reconstruct(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "frealign").mkdir()
    (tmp_path / "sva").mkdir()
    (tmp_path / "sva" / "tilt1_vir0000.txt").write_text(
        "number\n1\t-60\t60\t64\t64\t64\t128\t128\t128\t0\t0\t0\t1\t0\t0\t0\t0\t1\t0\t0\t0\t0\t1\t0\t0\t0\t0\t1\t1\t1\t1\t0\ttilt1_spk0000.rec\n"
    )

    from pyp_main import generate_list_of_all_subvolumes

    written = generate_list_of_all_subvolumes(
        {
            "data_set": "recon",
            "micromon_block": "tomo-initial-reconstruct",
            "tomo_spk_rad": 0,
            "tomo_vir_detect_method": "none",
            "tomo_pick_rad": 0,
            "tomo_pick_method": "auto",
            "tomo_vir_rad": 0,
        }
    )
    assert written
    assert "tilt1_spk0000.rec" in Path(written).read_text()


def test_publish_stack_extract_keeps_only_merged_series_stack(tmp_path):
    from pyp.extract import tomo_extract

    work = tmp_path / "scratch"
    project = tmp_path / "project"
    (work / "relion" / "stacks").mkdir(parents=True)
    (work / "frealign").mkdir(parents=True)
    merged = work / "frealign" / "tilt8_stack.mrc"
    merged.write_bytes(b"merged")
    (work / "relion" / "tilt8_particles.star").write_text("particles\n")
    (work / "relion" / "tilt8_tomograms.star").write_text("tomograms\n")
    (work / "relion" / "stacks" / "tilt8_p00001_stack.mrcs").write_bytes(b"particle")

    dest = tomo_extract._publish_stack_extract_finals(
        "tilt8", work, project, merged
    )
    stacks = project / "relion" / "stacks"
    assert Path(dest).resolve() == (stacks / "tilt8_stack.mrcs").resolve()
    assert (stacks / "tilt8_stack.mrcs").read_bytes() == b"merged"
    assert not (stacks / "tilt8_p00001_stack.mrcs").exists()
    assert (project / "relion" / "tilt8_particles.star").is_file()


def _write_section_range_project(relion):
    from pyp.inout.image import mrc

    stack_dir = relion / "stacks"
    stack_dir.mkdir(parents=True, exist_ok=True)
    sections = np.stack([np.full((4, 4), k, dtype=np.float32) for k in range(5)])
    mrc.write(sections, str(stack_dir / "tilt8_stack.mrcs"))
    particles = relion / "set_particles.star"
    particles.write_text(
        "data_particles\n\nloop_\n_rlnTomoName #1\n_rlnImageName #2\n"
        "_rlnTomoVisibleFrames #3\n"
        "tilt8\t000001@stacks/tilt8_stack.mrcs\t[1,0,1,0]\n"
        "tilt8\t000003@stacks/tilt8_stack.mrcs\t[0,1,1,1]\n"
    )
    (relion / "matching_optimisation_set.star").write_text(
        "data_\n\n"
        "_rlnTomoParticlesFile   set_particles.star\n"
        "_rlnTomoTomogramsFile   set_tomograms.star\n"
    )
    return particles


def test_relion_splits_section_ranges_into_negated_particle_stacks(tmp_path):
    import mrcfile
    from pyp.refine.relion import relion5

    relion = tmp_path / "relion"
    particles = _write_section_range_project(relion)

    relion5.materialize_relion5_particle_stacks(relion)

    text = particles.read_text()
    assert "@stacks/" not in text
    assert "particle_stacks/tilt8_s000001.mrcs" in text
    assert "particle_stacks/tilt8_s000003.mrcs" in text
    with mrcfile.open(relion / "particle_stacks" / "tilt8_s000001.mrcs", permissive=True) as m:
        assert m.data.shape == (2, 4, 4)
        assert [float(s[0, 0]) for s in m.data] == [-0.0, -1.0]
    with mrcfile.open(relion / "particle_stacks" / "tilt8_s000003.mrcs", permissive=True) as m:
        assert [float(s[0, 0]) for s in m.data] == [-2.0, -3.0, -4.0]

    before = particles.read_text()
    relion5.materialize_relion5_particle_stacks(relion)
    assert particles.read_text() == before
    assert relion5._visible_frame_count("[1,0,1,1]") == 3


def test_relion_section_range_past_stack_end_fails(tmp_path):
    from pyp.refine.relion import relion5

    relion = tmp_path / "relion"
    particles = _write_section_range_project(relion)
    particles.write_text(particles.read_text().replace("000003@", "000004@"))
    with pytest.raises(ValueError, match="sections 4-6"):
        relion5.materialize_relion5_particle_stacks(relion)


def test_relion_particle_stacks_stay_out_of_upstream_folder(tmp_path):
    from pyp.refine.relion import relion5

    upstream = tmp_path / "upstream" / "particle_stacks"
    upstream.mkdir(parents=True)
    (upstream / "old_s000001.mrcs").write_bytes(b"old")
    relion = tmp_path / "relion"
    relion.mkdir()
    (relion / "particle_stacks").symlink_to(upstream)
    _write_section_range_project(relion)

    relion5.materialize_relion5_particle_stacks(relion)

    local = relion / "particle_stacks"
    assert not local.is_symlink()
    assert (local / "old_s000001.mrcs").read_bytes() == b"old"
    assert (local / "tilt8_s000001.mrcs").is_file()
    assert sorted(p.name for p in upstream.iterdir()) == ["old_s000001.mrcs"]


def test_stack_extract_presplits_particle_stacks_for_downstream(tmp_path, monkeypatch):
    import mrcfile
    from pyp.extract import tomo_extract
    from pyp.refine.relion import relion5

    working = tmp_path / "scratch"
    particles = _write_section_range_project(working / "relion")
    particles.rename(working / "relion" / "tilt8_particles.star")
    project = tmp_path / "project"
    stale = project / "relion" / "particle_stacks" / "tilt8_s000009.mrcs"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"stale")
    (stale.parent / "tilt80_s000001.mrcs").write_bytes(b"other")

    assert tomo_extract._publish_relion_particle_stacks("tilt8", working, project) == 2
    split = project / "relion" / "particle_stacks"
    assert sorted(p.name for p in split.iterdir()) == [
        "tilt80_s000001.mrcs", "tilt8_s000001.mrcs", "tilt8_s000003.mrcs",
    ]
    with mrcfile.open(split / "tilt8_s000003.mrcs", permissive=True) as m:
        assert [float(s[0, 0]) for s in m.data] == [-2.0, -3.0, -4.0]

    downstream = tmp_path / "downstream" / "relion"
    downstream.mkdir(parents=True)
    (downstream / "particle_stacks").symlink_to(split)
    star = _write_section_range_project(downstream)
    (downstream / "stacks" / "tilt8_stack.mrcs").unlink()

    def no_write(*args, **kwargs):
        raise AssertionError("downstream re-split particle stacks")

    monkeypatch.setattr(relion5.mrc, "write", no_write)
    relion5.materialize_relion5_particle_stacks(downstream)
    assert (downstream / "particle_stacks").is_symlink()
    assert "particle_stacks/tilt8_s000003.mrcs" in star.read_text()


def test_relion_leaves_whole_file_image_names_alone(tmp_path):
    from pyp.refine.relion import relion5

    relion = tmp_path / "relion"
    relion.mkdir()
    star = relion / "already_split.star"
    star.write_text(
        "data_particles\n\nloop_\n_rlnTomoName #1\n_rlnImageName #2\n"
        "tilt8\tstacks/tilt8_p00001_stack.mrcs\n"
        "tilt8\tparticle_stacks/tilt8_s000001.mrcs\n"
    )
    (relion / "matching_optimisation_set.star").write_text(
        "data_\n\n"
        "_rlnTomoParticlesFile   already_split.star\n"
        "_rlnTomoTomogramsFile   set_tomograms.star\n"
    )
    before = star.read_text()
    relion5.materialize_relion5_particle_stacks(relion)
    assert star.read_text() == before
