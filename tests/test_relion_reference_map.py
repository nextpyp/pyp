import os
import sys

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
    assert relion5._relion_ref_family_from_dirname("tomo-relion-refinement-abc") == "Refine3D"
    assert relion5._relion_ref_family_from_dirname("sp-initial-refine-relion-xyz") == "InitialModel"
    assert relion5._relion_ref_family_from_dirname("tomo-relion-class3d-1") == "Class3D"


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
            "relion_gui_io_ref": "auto",
            "refine_model": str(explicit),
            "relion_refine_general_iter": 200,
        }
    )
    assert resolved == str(explicit)


def test_reference_map_prefers_upstream_refine3d(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path / "child")
    (tmp_path / "child").mkdir()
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
