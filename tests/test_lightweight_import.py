import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pyp.align  # noqa: F401  loads pyp_main through its existing import cycle; importing pyp_main first fails
import pyp_main
from pyp_main import associated_data_folders, is_lightweight_import, publish_imported_item


@pytest.mark.parametrize("block", ["sp-merge", "sp-merge-particles", "tomo-merge", "tomo-merge-particles"])
def test_import_blocks_link_metadata_but_not_logs(block):
    parameters = {"data_import": True, "micromon_block": block}
    assert is_lightweight_import(parameters)
    folders = associated_data_folders(parameters)
    assert "pkl" in folders
    assert "log" not in folders


def test_other_blocks_keep_their_folders():
    assert associated_data_folders({"micromon_block": "sp-preprocessing"}) == ["mrc", "webp"]
    # still lightweight after the merge step clears data_import for a retry
    assert is_lightweight_import({"data_import": False, "micromon_block": "tomo-merge-particles"})
    retrieve = associated_data_folders({"data_import": True, "micromon_block": "sp-merge", "data_retrieve": True})
    assert retrieve.count("pkl") == 1


class FakeMetadata:
    instances = []

    def __init__(self, path, is_spr):
        self.path = path
        self.is_spr = is_spr
        self.data = {} if is_spr else {"web": {"tilts": 41}}
        self.parameters = None
        self.meta2pyp_calls = []
        FakeMetadata.instances.append(self)

    def meta2PYP(self, path=".", data_path="."):
        # the tilt-series radial average is only written in website layout with parameters set
        assert self.parameters is not None
        self.meta2pyp_calls.append((str(path), data_path))


@pytest.fixture
def project(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / "pkl").mkdir(parents=True)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("PYP_SCRATCH", str(scratch))
    monkeypatch.setattr(pyp_main.pyp_metadata, "LocalMetadata", FakeMetadata)
    FakeMetadata.instances = []
    published = []
    monkeypatch.setattr(pyp_main, "save_micrograph_to_website", lambda name: published.append(("spr", name, None)))
    monkeypatch.setattr(
        pyp_main, "save_tiltseries_to_website", lambda name, meta: published.append(("tomo", name, meta))
    )

    def set_block(block, data_import=True):
        monkeypatch.setattr(
            pyp_main.project_params,
            "load_pyp_parameters",
            lambda path=None: {"data_import": data_import, "micromon_block": block},
        )

    return project, scratch, published, set_block


def test_spr_import_publishes_existing_metadata(project):
    root, scratch, published, set_block = project
    set_block("sp-merge-particles")
    (root / "pkl" / "mic1.pkl").write_bytes(b"x")

    assert publish_imported_item(str(root), "raw/mic1", is_spr=True)
    assert published == [("spr", "mic1", None)]
    assert FakeMetadata.instances[0].meta2pyp_calls[0][0] == str(scratch / "mic1")
    assert not (scratch / "mic1").exists()


def test_tomo_import_publishes_web_summary(project):
    root, scratch, published, set_block = project
    set_block("tomo-merge-particles")
    (root / "pkl" / "TS_01.pkl").write_bytes(b"x")

    assert publish_imported_item(str(root), "raw/TS_01", is_spr=False)
    assert published == [("tomo", "TS_01", {"tilts": 41})]
    assert FakeMetadata.instances[0].meta2pyp_calls[0][1] == str(root / "raw") + "/"


def test_missing_source_metadata_falls_back_to_processing(project):
    root, _, published, set_block = project
    set_block("sp-merge")
    assert not publish_imported_item(str(root), "raw/mic1", is_spr=True)
    assert published == []


def test_non_import_blocks_are_processed(project):
    root, _, published, set_block = project
    (root / "pkl" / "mic1.pkl").write_bytes(b"x")
    set_block("sp-preprocessing", data_import=False)
    assert not publish_imported_item(str(root), "raw/mic1", is_spr=True)
    assert published == []


def _membership(tmp_path, monkeypatch, rows, box_rows=3, closed_surface=None):
    import pandas as pd
    from pyp.extract import tomo_extract

    monkeypatch.setattr(
        tomo_extract, "_closed_surface_particle_coords", lambda root, name, parameters: closed_surface or {}
    )
    metadata = {
        "vir": pd.DataFrame([[10.0, 10.0, 10.0, 20.0]], columns=["x", "y", "z", "r"]),
        "box": pd.DataFrame([[1.0, 2.0, 3.0, 0.0]] * box_rows),
    }
    rows = [[f"sva/{name}.rec"] for name in rows]
    tomo_extract._validate_particle_orientation_membership("TS_01", rows, metadata, tmp_path, {})


def test_virion_session_spikes_validate_against_box(tmp_path, monkeypatch):
    # virions detected, spikes kept as plain picks, no per-virion cut tables
    _membership(tmp_path, monkeypatch, ["TS_01_spk0000", "TS_01_spk0001", "TS_01_spk0002"])


def test_virion_session_spikes_must_match_box(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="membership does not match"):
        _membership(tmp_path, monkeypatch, ["TS_01_spk0000", "TS_01_spk0001"])


def test_closed_surface_identities_still_required(tmp_path, monkeypatch):
    surface = {"TS_01_vir0000_spk0000.rec": None}
    _membership(tmp_path, monkeypatch, ["TS_01_vir0000_spk0000"], closed_surface=surface)
    with pytest.raises(ValueError, match="membership does not match"):
        _membership(tmp_path, monkeypatch, ["TS_01_spk0000", "TS_01_spk0001", "TS_01_spk0002"], closed_surface=surface)


def test_only_data_imports_drop_particles():
    from pyp.system import project_params

    assert project_params.imports_without_particles({"micromon_block": "sp-merge"})
    assert project_params.imports_without_particles({"micromon_block": "tomo-merge"})
    assert not project_params.imports_without_particles({"micromon_block": "sp-merge-particles"})
    assert not project_params.imports_without_particles({"micromon_block": "tomo-merge-particles"})


def test_data_imports_keep_items_without_particles():
    from pyp.inout.metadata.core import get_new_input_list

    # picking parameters inherited from the source would otherwise drop every micrograph
    parameters = {"micromon_block": "sp-merge", "data_mode": "spr", "detect_rad": 80, "detect_method": "all"}
    assert get_new_input_list(parameters, ["a", "b"]) == ["a", "b"]
