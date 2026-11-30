"""Particle filtering without reconstruction or removal keeps its filtered parameter file (issue 135)."""

import os
from pathlib import Path

import pytest

from pyp.analysis import scores
from pyp.inout.metadata import frealign_parfile


def _filtered_folder(root: Path) -> Path:
    folder = root / "frealign" / "maps" / "tomo_r01_01"
    folder.mkdir(parents=True)
    (folder / "tilt10_r01.cistem").write_bytes(b"\x00\x01binary-parameters")
    (folder / "tilt10_r01_extended.cistem").write_text("extended")
    return folder


def test_compress_filtered_parameters_writes_bz2_next_to_folder(tmp_path, monkeypatch):
    folder = _filtered_folder(tmp_path)
    monkeypatch.chdir(tmp_path)

    scores.compress_filtered_parameters(str(Path("frealign", "maps", "tomo_r01_01")), threads=1)

    archive = tmp_path / "frealign" / "maps" / "tomo_r01_01.bz2"
    assert archive.is_file() and archive.stat().st_size > 0
    # the working directory is restored
    assert Path.cwd() == tmp_path
    # the website's picker looks for *.bz2 in frealign/maps
    assert [p.name for p in (tmp_path / "frealign" / "maps").glob("*.bz2")] == ["tomo_r01_01.bz2"]

    # pyp's own unpacking gives back the same files
    out = tmp_path / "unpack"
    out.mkdir()
    monkeypatch.setenv("PYP_SCRATCH", str(out))
    unpacked = Path(frealign_parfile.Parameters.decompress_parameter_file(str(archive), threads=1))
    assert unpacked.name == "tomo_r01_01"
    assert (unpacked / "tilt10_r01.cistem").read_bytes() == (folder / "tilt10_r01.cistem").read_bytes()
    assert (unpacked / "tilt10_r01_extended.cistem").read_text() == "extended"


def test_compress_filtered_parameters_restores_cwd_on_error(tmp_path, monkeypatch):
    _filtered_folder(tmp_path)
    monkeypatch.chdir(tmp_path)

    def boom(*args, **kwargs):
        raise RuntimeError("compress failed")

    monkeypatch.setattr(frealign_parfile.Parameters, "compress_parameter_file", staticmethod(boom))
    with pytest.raises(RuntimeError):
        scores.compress_filtered_parameters(str(Path("frealign", "maps", "tomo_r01_01")))
    assert Path.cwd() == tmp_path


def test_cleanup_branch_compresses_only_own_folder_when_nothing_else_writes_one():
    """The cleanup branch packs the folder before deleting it, only with both switches OFF
    and only for the block's own frealign/maps/<data_set>_r01_01 folder."""
    source = Path(scores.__file__).read_text()
    branch = source[source.index("# cleanup, if needed"):source.index("def compress_filtered_parameters")]
    assert 'if not parameters["clean_check_reconstruction"]:' in branch
    assert 'not parameters["clean_discard"]' in branch
    assert "parameter_folder_current.resolve()" in branch
    assert branch.index("compress_filtered_parameters(") < branch.index("shutil.rmtree(parameter_folder")
