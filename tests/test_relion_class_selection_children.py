"""Relion 3D blocks after a 2D Class Selection (issue 106).

A child of a Class Selection gets the selected particles, not the whole
extraction, and never writes into the parent's relion/Select folder.
"""

import os
import sys
from pathlib import Path

import toml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.relion import relion5


# (image, class) rows of the Class2D data star; classes 1 and 3 are kept.
ROWS = [(1, 1), (2, 2), (3, 3), (4, 1), (5, 2), (6, 3)]
KEPT = [1, 3]


def _star(rows):
    lines = [
        "data_optics", "", "loop_", "_rlnOpticsGroup #1", "_rlnImagePixelSize #2", "1 1.5", "",
        "data_particles", "", "loop_", "_rlnImageName #1", "_rlnClassNumber #2",
    ]
    lines += [f"{image:06d}@Extract/stack.mrcs {klass}" for image, klass in rows]
    return "\n".join(lines) + "\n"


def _block(path, block, parent=None):
    path.mkdir(parents=True, exist_ok=True)
    (path / ".pyp_config.toml").write_text(
        toml.dumps({"micromon_block": block, "data_parent": str(parent or "")})
    )
    (path / "relion").mkdir(exist_ok=True)
    return path


def _link(target, link):
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(os.path.relpath(target, link.parent))


def _lineage(tmp_path, broken=False):
    """extract <- class2d <- selection, as in zz-test-t0-3 (B151 <- ... <- B158)."""
    extract = _block(tmp_path / "extract", "sp-relion-extract")
    (extract / "relion/Extract").mkdir()
    (extract / "relion/Extract/particles.star").write_text(_star([(i, 0) for i, _ in ROWS]))
    class2d = _block(tmp_path / "class2d", "sp-class2d-refinement", extract)
    _link(extract / "relion/Extract", class2d / "relion/Extract")
    (class2d / "relion/Class2D").mkdir()
    (class2d / "relion/Class2D/run_it005_data.star").write_text(_star(ROWS))
    selection = _block(tmp_path / "selection", "sp-class-selection", class2d)
    _link(class2d / "relion/Class2D", selection / "relion/Class2D")
    select = selection / "relion/Select"
    select.mkdir()
    (select / "selected_classes.txt").write_text("".join(f"{k}\n" for k in KEPT))
    if broken:
        _link(extract / "relion/Extract/particles.star", select / "particles.star")
    else:
        (select / "particles.star").write_text(_star([r for r in ROWS if r[1] in KEPT]))
    return extract, class2d, selection


def _child(tmp_path, parent, block="sp-relion-class3d"):
    """A child set up as prepare_spa_relion_refine_upstream leaves it."""
    child = _block(tmp_path / "child", block, parent)
    for sub in ("Class2D", "Extract", "Select"):
        src = (parent / "relion" / sub).resolve()
        if src.exists():
            _link(src, child / "relion" / sub)
    return child, {"micromon_block": block, "data_parent": str(parent)}


def _snapshot(folder):
    return {
        p.name: (p.is_symlink(), os.readlink(p) if p.is_symlink() else p.read_text())
        for p in sorted(Path(folder).iterdir())
    }


def test_class3d_child_uses_selected_particles(tmp_path, monkeypatch):
    _, _, selection = _lineage(tmp_path)
    child, params = _child(tmp_path, selection)
    monkeypatch.chdir(child)
    chosen = relion5._materialize_spa_particles_star(params)
    assert Path(chosen).resolve() == (selection / "relion/Select/particles.star").resolve()
    assert relion5._star_particle_count(chosen) == 4


def test_initial_child_rebuilds_selection_when_parent_links_to_extract(tmp_path, monkeypatch):
    _, _, selection = _lineage(tmp_path, broken=True)
    before = _snapshot(selection / "relion/Select")
    child, params = _child(tmp_path, selection, "sp-initial-refine-relion")
    monkeypatch.chdir(child)
    chosen = Path(relion5._materialize_spa_particles_star(params))
    assert chosen.resolve().parent == (child / "relion").resolve()
    assert relion5._star_particle_count(chosen) == 4
    assert _snapshot(selection / "relion/Select") == before


def test_particles_arg_never_writes_through_linked_select(tmp_path, monkeypatch):
    _, _, selection = _lineage(tmp_path, broken=True)
    before = _snapshot(selection / "relion/Select")
    child, params = _child(tmp_path, selection)
    monkeypatch.chdir(child / "relion")
    arg = relion5._spa_particles_arg(params)
    assert relion5._star_particle_count(arg) == 4
    assert Path(arg).resolve().parent == (child / "relion").resolve()
    assert _snapshot(selection / "relion/Select") == before


def test_linked_select_kept_when_input_is_extraction(tmp_path, monkeypatch):
    """No Class Selection upstream: the input stays the extraction (unchanged)."""
    extract = _block(tmp_path / "extract", "sp-relion-extract")
    (extract / "relion/Extract").mkdir()
    (extract / "relion/Extract/particles.star").write_text(_star(ROWS))
    initial = _block(tmp_path / "initial", "sp-initial-refine-relion", extract)
    _link(extract / "relion/Extract", initial / "relion/Extract")
    (initial / "relion/Select").mkdir()
    (initial / "relion/Select/particles.star").write_text(_star(ROWS[:2]))
    before = _snapshot(initial / "relion/Select")
    child, params = _child(tmp_path, initial)
    monkeypatch.chdir(child / "relion")
    arg = relion5._spa_particles_arg(params)
    assert Path(arg).resolve() == (extract / "relion/Extract/particles.star").resolve()
    assert _snapshot(initial / "relion/Select") == before


def test_reextraction_after_selection_wins(tmp_path, monkeypatch):
    _, _, selection = _lineage(tmp_path)
    reextract = _block(tmp_path / "reextract", "sp-relion-extract", selection)
    (reextract / "relion/Extract").mkdir()
    (reextract / "relion/Extract/particles.star").write_text(_star(ROWS[:4]))
    child, params = _child(tmp_path, reextract)
    monkeypatch.chdir(child)
    chosen = relion5._materialize_spa_particles_star(params)
    assert Path(chosen).resolve() == (reextract / "relion/Extract/particles.star").resolve()


def test_own_relion_subfolder_replaces_folder_link(tmp_path, monkeypatch):
    parent = tmp_path / "parent/relion/Select"
    parent.mkdir(parents=True)
    (parent / "particles.star").write_text("parent\n")
    monkeypatch.chdir(tmp_path)
    _link(parent, tmp_path / "child/relion/Select")
    own = relion5._own_relion_subfolder("child/relion/Select")
    assert own.is_dir() and not own.is_symlink()
    assert (own / "particles.star").is_symlink()
    assert (own / "particles.star").read_text() == "parent\n"


def test_fill_empty_select_particles_writes_own_file(tmp_path, monkeypatch):
    _, class2d, selection = _lineage(tmp_path)
    (selection / "relion/Select/particles.star").write_text("")
    before = _snapshot(selection / "relion/Select")
    child, params = _child(tmp_path, selection, "sp-class-selection")
    relion = child / "relion"
    monkeypatch.chdir(relion)
    relion5._fill_empty_select_particles(params)
    assert _snapshot(selection / "relion/Select") == before
    own = relion / "Select/particles.star"
    assert not own.is_symlink()
    assert relion5._star_particle_count(own) == 4


def test_restore_helix_selected_classes_writes_own_file(tmp_path, monkeypatch):
    _, _, selection = _lineage(tmp_path)
    # The parent's list is the 1..K website fallback; an older selection holds the real one.
    (selection / "relion/Select/selected_classes.txt").write_text("1\n2\n3\n")
    before = _snapshot(selection / "relion/Select")
    older = _block(tmp_path / "older", "sp-class-selection")
    (older / "relion/Select").mkdir()
    (older / "relion/Select/selected_classes.txt").write_text("1\n3\n")
    child, params = _child(tmp_path, selection, "sp-helix-inimodel2d")
    params["data_parent"] = f"{selection},{older}"
    monkeypatch.chdir(child)
    nums = relion5._restore_helix_selected_classes(params)
    assert nums == [1, 3]
    assert _snapshot(selection / "relion/Select") == before
    assert not (child / "relion/Select").is_symlink()
