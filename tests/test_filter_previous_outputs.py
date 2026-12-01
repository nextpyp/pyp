from pathlib import Path

from pyp.analysis.scores import remove_previous_filter_outputs

DS = "tomo-fine-refinement-abc"
OLD = [
    f"{DS}_r01_01.bz2", f"{DS}_r01_01_clean.bz2", f"{DS}_r01_02.bz2", f"{DS}_r01_02_clean.bz2",
    f"{DS}_r01_02.mrc", f"{DS}_r01_02_crop.mrc", f"{DS}_r01_02_map.webp", f"{DS}_r01_02_statistics.txt",
]
KEPT = [f"{DS}_r01_01.mrc", f"{DS}_r01_half1.mrc", f"{DS}_r01_fsc.txt", f"other-block_r01_02.bz2"]


def _make(root, names):
    maps = Path(root, "frealign", "maps")
    maps.mkdir(parents=True, exist_ok=True)
    for n in names:
        (maps / n).write_text("x")
    return maps


def test_removes_only_own_old_outputs(tmp_path, monkeypatch):
    maps = _make(tmp_path, OLD + KEPT)
    (maps / f"{DS}_r01_02_clean").mkdir()  # folders are left to particle_cleaning
    parent = _make(tmp_path / "parent", [f"{DS}_r01_02.bz2"])  # same name in another block
    monkeypatch.chdir(tmp_path)
    remove_previous_filter_outputs(DS, keep=str(parent / f"{DS}_r01_02.bz2"))
    left = sorted(p.name for p in maps.iterdir())
    assert left == sorted(KEPT + [f"{DS}_r01_02_clean"])
    assert (parent / f"{DS}_r01_02.bz2").exists()


def test_input_in_own_maps_folder_keeps_everything(tmp_path, monkeypatch):
    # a CLI rerun whose input is this block's own earlier output: its .mrc and class siblings stay
    maps = _make(tmp_path, OLD + [f"{DS}_r02_02.bz2"])
    monkeypatch.chdir(tmp_path)
    remove_previous_filter_outputs(DS, keep=str(maps / f"{DS}_r01_02.bz2"))
    assert sorted(p.name for p in maps.iterdir()) == sorted(OLD + [f"{DS}_r02_02.bz2"])


def test_symlink_to_parent_removes_link_only(tmp_path, monkeypatch):
    parent = _make(tmp_path / "parent", ["p_r01_02.bz2"])
    maps = _make(tmp_path, [])
    (maps / f"{DS}_r01_02.bz2").symlink_to(parent / "p_r01_02.bz2")
    monkeypatch.chdir(tmp_path)
    remove_previous_filter_outputs(DS, keep=None)
    assert not (maps / f"{DS}_r01_02.bz2").exists()
    assert (parent / "p_r01_02.bz2").exists()
