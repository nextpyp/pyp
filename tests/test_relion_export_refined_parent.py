"""Relion 3D initial reference after a native parent (issue 165).

Calculate reconstruction / 3D refinement write no Relion STAR, and the picking
volumes table is header-only. The export must use the parent's refined parfile.
"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

HEADER = "number  lwedge  uwedge  posX    posY    posZ  filename\n"


def _stub_star(monkeypatch, metadata_core, seen):
    class _Meta:
        def __init__(self, *args, **kwargs):
            seen["imagelist"] = kwargs.get("imagelist")
            seen["parfile"] = kwargs.get("parfile")

        def meta2Star(self, filename, imagelist, **kwargs):
            relion = Path("relion")
            relion.mkdir(exist_ok=True)
            (relion / "matching_optimisation_set.star").write_text("data_\n")

    monkeypatch.setattr(metadata_core.pyp_metadata, "GlobalMetadata", _Meta)


def _common_stubs(monkeypatch, metadata_core, volumes):
    monkeypatch.setattr(metadata_core, "_find_picking_volumes_file", lambda parameters: volumes)
    monkeypatch.setattr(metadata_core, "_upstream_particle_export_root", lambda parameters: None)
    monkeypatch.setattr(metadata_core, "_symlink_upstream_tilt_series_assets", lambda *a, **k: None)

    def fake_stack(micrograph, par_binary, extended_binary, export_parameters):
        assert Path(par_binary).is_file() and Path(extended_binary).is_file()
        dest = Path("relion") / "stacks" / f"{micrograph}_stack.mrcs"
        dest.write_text(Path(par_binary).read_text())
        return str(dest)

    monkeypatch.setattr(metadata_core, "_build_relion_tomo_stack_from_parfile", fake_stack)


def test_export_uses_refined_parfile_of_parent(tmp_path, monkeypatch):
    from pyp.inout.metadata import core as metadata_core

    monkeypatch.chdir(tmp_path)
    volumes = tmp_path / "picking" / "frealign" / "picking_original_volumes.txt"
    volumes.parent.mkdir(parents=True)
    volumes.write_text(HEADER)

    refined = tmp_path / "staged" / "calc_r01_02"
    refined.mkdir(parents=True)
    for name in ("tilt10", "tilt11"):
        (refined / f"{name}_r01.cistem").write_text(f"{name} binary")
        (refined / f"{name}_r01_extended.cistem").write_text(f"{name} extended")

    _common_stubs(monkeypatch, metadata_core, str(volumes))
    monkeypatch.setattr(
        metadata_core, "find_upstream_refinement_parfile", lambda parameters, **k: "calc_r01_02.bz2"
    )
    monkeypatch.setattr(metadata_core, "_stage_refinement_parfile", lambda par, parameters, **k: str(refined))

    def boom(*args, **kwargs):
        raise AssertionError("header-only volumes must not be used when a refined parfile exists")

    monkeypatch.setattr(metadata_core, "tomo_extract_coordinates", boom)
    seen = {}
    _stub_star(monkeypatch, metadata_core, seen)

    metadata_core.export_picking_relion_star(
        {"data_set": "relion", "extract_box": 64, "scope_pixel": 1.0}, ["tilt11", "tilt10"]
    )

    maps = tmp_path / "frealign" / "maps" / "relion_r01_01"
    assert (maps / "tilt10_r01.cistem").read_text() == "tilt10 binary"
    assert (maps / "tilt11_r01_extended.cistem").read_text() == "tilt11 extended"
    assert seen["imagelist"] == ["tilt10", "tilt11"]
    assert (tmp_path / "relion" / "stacks" / "tilt10_stack.mrcs").is_file()


def test_export_without_refined_parfile_keeps_volumes_path(tmp_path, monkeypatch):
    from pyp.inout.metadata import core as metadata_core

    monkeypatch.chdir(tmp_path)
    volumes = tmp_path / "frealign" / "set_original_volumes.txt"
    volumes.parent.mkdir(parents=True)
    volumes.write_text("1 tiltA_spk0000.rec\n")

    class _Alignment:
        def to_binary(self, par, extended_output=None):
            Path(par).write_text("from volumes")
            Path(extended_output).write_text("ext")

    _common_stubs(monkeypatch, metadata_core, str(volumes))
    monkeypatch.setattr(metadata_core, "find_upstream_refinement_parfile", lambda parameters, **k: None)
    monkeypatch.setattr(metadata_core, "tomo_extract_coordinates", lambda *a, **k: [_Alignment()])
    _stub_star(monkeypatch, metadata_core, {})

    metadata_core.export_picking_relion_star(
        {"data_set": "set", "extract_box": 64, "scope_pixel": 1.0}, ["tiltA"]
    )
    par = tmp_path / "frealign" / "maps" / "set_r01_01" / "tiltA_r01.cistem"
    assert par.read_text() == "from volumes"


def test_export_without_any_alignments_still_raises(tmp_path, monkeypatch):
    from pyp.inout.metadata import core as metadata_core

    monkeypatch.chdir(tmp_path)
    _common_stubs(monkeypatch, metadata_core, None)
    monkeypatch.setattr(metadata_core, "find_upstream_refinement_parfile", lambda parameters, **k: None)
    with pytest.raises(FileNotFoundError):
        metadata_core.export_picking_relion_star({"data_set": "set"}, ["tiltA"])


def _block(root, name, parent=None, block="tomo-picking"):
    path = root / name
    path.mkdir()
    text = f'micromon_block = "{block}"\ndata_set = "{name}"\n'
    if parent:
        text += f'data_parent = "{parent}"\n'
    (path / "pyp_params.toml").write_text(text)
    (path / ".pyp_config.toml").write_text(text)
    return path


def test_validate_rejects_header_only_volumes(tmp_path, monkeypatch):
    from pyp.refine.relion import relion5

    picking = _block(tmp_path, "picking")
    (picking / "frealign").mkdir()
    (picking / "frealign" / "picking_original_volumes.txt").write_text(HEADER)
    child = _block(tmp_path, "child", parent=str(picking), block="tomo-initial-refine-relion")
    monkeypatch.chdir(child)

    params = {"data_set": "child", "data_parent": str(picking), "particle_rad": 150, "extract_box": 64}
    with pytest.raises(Exception, match="Cannot find particle alignments upstream"):
        relion5.validate_tomo_relion_upstream(params)


def test_validate_accepts_refined_parfile_of_parent(tmp_path, monkeypatch):
    from pyp.refine.relion import relion5

    picking = _block(tmp_path, "picking")
    (picking / "frealign").mkdir()
    (picking / "frealign" / "picking_original_volumes.txt").write_text(HEADER)
    calc = _block(tmp_path, "calc", parent=str(picking), block="tomo-initial-reconstruct")
    (calc / "frealign" / "maps").mkdir(parents=True)
    (calc / "frealign" / "maps" / "calc_r01_02.bz2").write_bytes(b"bz2")
    child = _block(tmp_path, "child", parent=str(calc), block="tomo-initial-refine-relion")
    monkeypatch.chdir(child)

    params = {"data_set": "child", "data_parent": str(calc), "particle_rad": 150, "extract_box": 64}
    relion5.validate_tomo_relion_upstream(params)


def test_validate_accepts_populated_volumes(tmp_path, monkeypatch):
    from pyp.refine.relion import relion5

    picking = _block(tmp_path, "picking")
    (picking / "frealign").mkdir()
    (picking / "frealign" / "picking_original_volumes.txt").write_text(
        HEADER + "1 -60 60 1 1 1 tilt1_spk0000.rec\n"
    )
    child = _block(tmp_path, "child", parent=str(picking), block="tomo-initial-refine-relion")
    monkeypatch.chdir(child)

    params = {"data_set": "child", "data_parent": str(picking), "particle_rad": 150, "extract_box": 64}
    relion5.validate_tomo_relion_upstream(params)


def _fake_parameters(monkeypatch, metadata_core, rows):
    from pyp.inout.metadata import cistem_star_file as c

    columns = [c.POSITION_IN_STACK, c.IMIND, c.ORIGINAL_X_POSITION, c.ORIGINAL_Y_POSITION]

    class _Params:
        def __init__(self, *args, **kwargs):
            pass

        def get_data(self):
            return rows

        def get_index_of_column(self, column):
            return columns.index(column)

    monkeypatch.setattr(metadata_core.cistem_star_file, "Parameters", _Params)


def test_stack_is_cropped_from_raw_tilt_series_at_extract_bin(tmp_path, monkeypatch):
    """Coordinates are raw-image x/y; frames are [y, x]; one section per row; normalized."""
    import numpy as np
    from pyp.inout.image import mrc
    from pyp.inout.metadata import core as metadata_core

    monkeypatch.chdir(tmp_path)
    (tmp_path / "mrc").mkdir()
    rng = np.random.default_rng(0)
    raw = (5.0 + 3.0 * rng.standard_normal((2, 128, 192))).astype(np.float32)  # ny=128, nx=192
    raw[1, 40:48, 140:148] = 60.0  # bright spot at x=144, y=44 on tilt 1
    mrc.write(raw, str(tmp_path / "mrc" / "tiltA.mrc"))

    rows = np.array(
        [
            [2, 1, 144.0, 44.0],  # on the spot
            [1, 0, 144.0, 44.0],  # same place, tilt without the spot
            [3, 1, 5000.0, 5000.0],  # outside the image: empty section kept
        ]
    )
    _fake_parameters(monkeypatch, metadata_core, rows)
    par = tmp_path / "tiltA_r01.cistem"
    par.write_text("x")

    stack = metadata_core._build_relion_tomo_stack_from_parfile(
        "tiltA",
        str(par),
        str(par),
        # radius 12 A at 1 A/px, bin 2: background is outside 6 binned pixels
        {"extract_box": 32, "extract_bin": 2, "particle_rad": 12.0, "scope_pixel": 1.0},
    )
    sections = mrc.read(stack)
    assert sections.shape == (3, 32, 32)

    yy, xx = np.mgrid[:32, :32] - 16
    background = np.hypot(yy, xx) > 6
    for section in sections[:2]:  # normalized like CSP: background mean 0, std 1
        assert abs(section[background].mean()) < 1e-3
        assert abs(section[background].std() - 1.0) < 1e-3
    assert sections[1][14:18, 14:18].min() > 5  # spot centred: rows are y, columns are x
    assert np.abs(sections[0][14:18, 14:18]).max() < 5
    assert not sections[2].any()  # empty section stays zeros


def test_stack_needs_raw_tilt_series(tmp_path, monkeypatch):
    import numpy as np
    from pyp.inout.metadata import core as metadata_core

    monkeypatch.chdir(tmp_path)
    _fake_parameters(monkeypatch, metadata_core, np.array([[1, 0, 10.0, 10.0]]))
    par = tmp_path / "tiltA_r01.cistem"
    par.write_text("x")
    with pytest.raises(FileNotFoundError, match="Save frame averages"):
        metadata_core._build_relion_tomo_stack_from_parfile(
            "tiltA", str(par), str(par), {"extract_box": 8, "extract_bin": 1}
        )


def test_export_does_not_fall_back_to_other_stacks(tmp_path, monkeypatch):
    from pyp.inout.metadata import core as metadata_core

    monkeypatch.chdir(tmp_path)
    refined = tmp_path / "staged"
    refined.mkdir()
    (refined / "tiltA_r01.cistem").write_text("b")
    (refined / "tiltA_r01_extended.cistem").write_text("e")
    monkeypatch.setattr(metadata_core, "_find_picking_volumes_file", lambda parameters: None)
    monkeypatch.setattr(metadata_core, "_upstream_particle_export_root", lambda parameters: None)
    monkeypatch.setattr(metadata_core, "_symlink_upstream_tilt_series_assets", lambda *a, **k: None)
    monkeypatch.setattr(metadata_core, "find_upstream_refinement_parfile", lambda parameters, **k: "x.bz2")
    monkeypatch.setattr(metadata_core, "_stage_refinement_parfile", lambda *a, **k: str(refined))

    def boom(*args, **kwargs):
        raise AssertionError("must not fall back to _ensure_particle_stack")

    monkeypatch.setattr(metadata_core, "_ensure_particle_stack", boom)
    with pytest.raises(FileNotFoundError, match="mrc/tiltA.mrc"):
        metadata_core.export_picking_relion_star(
            {"data_set": "set", "extract_box": 8, "scope_pixel": 1.0}, ["tiltA"]
        )


def test_rerun_uses_parent_parfile_not_staged_copy(tmp_path, monkeypatch):
    """A rerun must read the parent's newest parfile and leave nothing in its own maps."""
    import subprocess
    from pyp.inout.metadata import core as metadata_core

    picking = _block(tmp_path, "picking")
    calc = _block(tmp_path, "calc", parent=str(picking), block="tomo-initial-reconstruct")
    child = _block(tmp_path, "child", parent=str(calc), block="tomo-initial-refine-relion")

    # stale copy from an earlier run of the child, newer-sorting name
    (child / "frealign" / "maps").mkdir(parents=True)
    (child / "frealign" / "maps" / "calc_r01_09.bz2").write_bytes(b"stale")

    def write_parent_parfile(tag):
        folder = tmp_path / "build" / "calc_r01_02"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "tiltA_r01.cistem").write_text(tag)
        (folder / "tiltA_r01_extended.cistem").write_text(tag + " ext")
        (calc / "frealign" / "maps").mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["tar", "cjf", str(calc / "frealign" / "maps" / "calc_r01_02.bz2"), "calc_r01_02"],
            cwd=tmp_path / "build",
            check=True,
        )

    params = {"data_set": "child", "data_parent": str(calc), "extract_box": 8, "scope_pixel": 1.0}
    found = metadata_core.find_upstream_refinement_parfile(params, parents_only=True)
    assert found is None  # parent has not run yet; the child's own stale copy is ignored

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("PYP_SCRATCH", str(scratch))
    monkeypatch.chdir(child)
    monkeypatch.setattr(metadata_core, "_find_picking_volumes_file", lambda parameters: None)
    monkeypatch.setattr(metadata_core, "_upstream_particle_export_root", lambda parameters: None)
    monkeypatch.setattr(metadata_core, "_symlink_upstream_tilt_series_assets", lambda *a, **k: None)
    seen = []

    def fake_stack(micrograph, par_binary, extended_binary, export_parameters):
        seen.append(Path(par_binary).read_text())
        dest = Path("relion") / "stacks" / f"{micrograph}_stack.mrcs"
        dest.write_text("s")
        return str(dest)

    monkeypatch.setattr(metadata_core, "_build_relion_tomo_stack_from_parfile", fake_stack)
    _stub_star(monkeypatch, metadata_core, {})

    for tag in ("first run", "second run"):
        write_parent_parfile(tag)
        monkeypatch.setenv("PYP_SCRATCH", str(scratch))
        metadata_core.export_picking_relion_star(dict(params), ["tiltA"])

    assert seen == ["first run", "second run"]
    own_maps = sorted(p.name for p in (child / "frealign" / "maps").iterdir())
    assert own_maps == ["calc_r01_09.bz2", "child_r01_01"]  # nothing staged in the block
