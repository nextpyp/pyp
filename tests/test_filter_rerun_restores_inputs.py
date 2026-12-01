"""A rerun of a particle filtering block starts from the parent's lists and metadata again."""
from pathlib import Path

from pyp.analysis.scores import (
    restore_original_film_lists,
    restore_parent_metadata,
    write_shortened_film_lists,
)

DS = "sp-fine-refinement-abc"


def test_shortened_lists_do_not_write_through_links(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "p.films").write_text("a\nb\nc\n")
    (parent / "p.micrographs").write_text("a\nb\nc\n")
    block = tmp_path / "block"
    block.mkdir()
    (block / f"{DS}.films").symlink_to(parent / "p.films")
    (block / f"{DS}.micrographs").symlink_to(parent / "p.micrographs")
    monkeypatch.chdir(block)

    write_shortened_film_lists(DS, ["a", "c"])

    assert (parent / "p.films").read_text() == "a\nb\nc\n"
    assert (parent / "p.micrographs").read_text() == "a\nb\nc\n"
    assert Path(f"{DS}.films").read_text().split() == ["a", "c"]
    assert Path(f"{DS}.micrographs").read_text().split() == ["a", "c"]
    assert Path(f"{DS}.films_original").is_symlink()

    # a second shortening keeps the first originals
    write_shortened_film_lists(DS, ["a"])
    assert Path(f"{DS}.films_original").resolve() == (parent / "p.films").resolve()

    restore_original_film_lists(DS)
    for ext in (".films", ".micrographs"):
        assert Path(f"{DS}{ext}").is_symlink()
        assert Path(f"{DS}{ext}").read_text() == "a\nb\nc\n"
        assert not Path(f"{DS}{ext}_original").exists()


def test_restore_without_previous_run_changes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path(f"{DS}.films").write_text("a\n")
    restore_original_film_lists(DS)
    assert Path(f"{DS}.films").read_text() == "a\n"


def test_rewritten_metadata_is_linked_back_to_parent(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    (parent / "pkl").mkdir(parents=True)
    for film in ("a", "b", "c"):
        (parent / "pkl" / f"{film}.pkl").write_text(f"parent {film}")
    block = tmp_path / "block"
    (block / "pkl").mkdir(parents=True)
    (block / "pkl" / "a.pkl").symlink_to(parent / "pkl" / "a.pkl")  # untouched by the last run
    (block / "pkl" / "b.pkl").write_text("rewritten b")  # rewritten by the last run
    (block / "pkl" / "d.pkl").write_text("own d")  # no parent file: left alone
    monkeypatch.chdir(block)

    restore_parent_metadata({"data_parent": str(parent)}, ["a", "b", "c", "d"])

    assert (block / "pkl" / "a.pkl").read_text() == "parent a"
    assert (block / "pkl" / "b.pkl").is_symlink()
    assert (block / "pkl" / "b.pkl").read_text() == "parent b"
    assert not (block / "pkl" / "c.pkl").exists()
    assert (block / "pkl" / "d.pkl").read_text() == "own d"


def test_metadata_in_own_folder_is_left_alone(tmp_path, monkeypatch):
    (tmp_path / "pkl").mkdir()
    (tmp_path / "pkl" / "a.pkl").write_text("own a")
    monkeypatch.chdir(tmp_path)
    restore_parent_metadata({"data_parent": str(tmp_path)}, ["a"])
    assert (tmp_path / "pkl" / "a.pkl").read_text() == "own a"


def test_extract_cls_comes_from_parent(tmp_path, monkeypatch):
    from pyp.analysis.scores import restore_parent_extract_cls

    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / ".pyp_config.toml").write_text("extract_cls = 0\n")
    block = tmp_path / "block"
    block.mkdir()
    monkeypatch.chdir(block)

    parameters = {"data_parent": str(parent), "extract_cls": 1}
    restore_parent_extract_cls(parameters)
    assert parameters["extract_cls"] == 0

    # no parent config: keep what we have
    parameters = {"data_parent": str(tmp_path / "missing"), "extract_cls": 1}
    restore_parent_extract_cls(parameters)
    assert parameters["extract_cls"] == 1
