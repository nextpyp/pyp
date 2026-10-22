import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.relion import relion5


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"mrc")
    return path


def test_refine3d_links_only_final_unfiltered_half_maps(tmp_path, monkeypatch):
    monkeypatch.setattr(
        relion5, "_mrc_volume_is_complete", lambda path: Path(path).is_file()
    )
    block = tmp_path / "tomo-relion-refinement-example"
    job = block / "relion" / "Refine3D" / "job001"
    maps = block / "frealign" / "maps"
    _touch(job / "run_it019_half1_class001.mrc")
    _touch(job / "run_it019_half2_class001.mrc")
    unfil1 = _touch(job / "run_half1_class001_unfil.mrc")
    unfil2 = _touch(job / "run_half2_class001_unfil.mrc")

    cwd = Path.cwd()
    os.chdir(block / "relion")
    try:
        relion5._link_existing_refine3d_half_maps(job, maps_dir=maps)
    finally:
        os.chdir(cwd)

    current_half1 = maps / "tomo-relion-refinement-example_r01_half1.mrc"
    current_half2 = maps / "tomo-relion-refinement-example_r01_half2.mrc"
    final_half1 = maps / "run_half1_class001_unfil.mrc"
    final_half2 = maps / "run_half2_class001_unfil.mrc"

    assert not (maps / "tomo-relion-refinement-example_r01_19_half1.mrc").exists()
    assert not (maps / "tomo-relion-refinement-example_r01_19_half2.mrc").exists()
    assert current_half1.resolve() == unfil1.resolve()
    assert current_half2.resolve() == unfil2.resolve()
    assert final_half1.resolve() == unfil1.resolve()
    assert final_half2.resolve() == unfil2.resolve()
    for link in (current_half1, current_half2, final_half1, final_half2):
        assert link.is_symlink()
        assert not os.readlink(link).startswith("/")
