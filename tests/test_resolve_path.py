import os
import sys
from pathlib import Path, PosixPath

import toml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.system.project_params import (
    load_toml_document,
    parameters_for_storage,
    repair_posixpath_toml,
    resolve_path,
    resolve_path_list,
)


def test_resolve_path_plain_string():
    assert resolve_path("/nfs/data/session") == "/nfs/data/session"


def test_resolve_path_real_path_object():
    assert resolve_path(Path("/nfs/data/session")) == "/nfs/data/session"
    assert resolve_path(PosixPath("/nfs/data/session")) == "/nfs/data/session"


def test_resolve_path_toml_posixpath_string():
    assert (
        resolve_path("PosixPath('/nfs/data/session')")
        == "/nfs/data/session"
    )


def test_resolve_path_argparse_wrapped_posixpath():
    wrapped = Path("PosixPath('/nfs/data/session')")
    assert str(wrapped) == "PosixPath('/nfs/data/session')"
    assert resolve_path(wrapped) == "/nfs/data/session"


def test_resolve_path_double_quoted_repr():
    assert resolve_path('PosixPath("/nfs/data/session")') == "/nfs/data/session"
    assert resolve_path(Path('PosixPath("/nfs/data/session")')) == "/nfs/data/session"


def test_resolve_path_glob_pattern():
    dumped = "PosixPath('/nfs/data/workshop/10164/TS_*.tif')"
    assert resolve_path(dumped) == "/nfs/data/workshop/10164/TS_*.tif"
    assert resolve_path(Path(dumped)) == "/nfs/data/workshop/10164/TS_*.tif"


def test_resolve_path_empty_and_none():
    assert resolve_path("") == ""
    assert resolve_path(None) == "None"


def test_resolve_path_list_unwraps_posixpath_repr():
    assert resolve_path_list(
        ["PosixPath('/nfs/a')", Path("PosixPath('/nfs/b')")]
    ) == ["/nfs/a", "/nfs/b"]


def test_resolve_path_unwraps_nested_posixpath_repr():
    nested = "PosixPath(\"PosixPath('/nfs/bartesaghilab/nextpyp/spr/14*.tif')\")"
    assert resolve_path(nested) == "/nfs/bartesaghilab/nextpyp/spr/14*.tif"
    assert resolve_path(Path(nested)) == "/nfs/bartesaghilab/nextpyp/spr/14*.tif"


def test_repair_leaves_single_posixpath_repr_unchanged():
    text = "data_path = \"PosixPath('/nfs/bartesaghilab/nextpyp/spr/14*.tif')\"\n"
    repaired, changed = repair_posixpath_toml(text)
    assert changed is False
    assert repaired == text


def test_repair_nested_posixpath_repr_to_plain_path():
    text = "\n".join([
        'data_mode = "spr"',
        'data_path = "PosixPath("PosixPath(\'/nfs/bartesaghilab/nextpyp/spr/14*.tif\')")"',
        'gain_reference = "PosixPath("PosixPath(\'/nfs/bartesaghilab/nextpyp/spr/Gain.mrc\')")"',
        "slurm_tasks = 7",
        "",
    ])
    try:
        toml.loads(text)
        parsed = True
    except toml.TomlDecodeError:
        parsed = False
    assert parsed is False

    repaired, changed = repair_posixpath_toml(text)
    assert changed is True
    loaded = toml.loads(repaired)
    assert loaded["data_mode"] == "spr"
    assert loaded["data_path"] == "/nfs/bartesaghilab/nextpyp/spr/14*.tif"
    assert loaded["gain_reference"] == "/nfs/bartesaghilab/nextpyp/spr/Gain.mrc"
    assert loaded["slurm_tasks"] == 7


def test_load_toml_document_repairs_and_rewrites(tmp_path):
    configuration = tmp_path / ".pyp_config.toml"
    configuration.write_text(
        'data_path = "PosixPath("PosixPath(\'/nfs/bartesaghilab/nextpyp/spr/14*.tif\')")"\n'
        'gain_reference = "PosixPath("PosixPath(\'/nfs/bartesaghilab/nextpyp/spr/Gain.mrc\')")"\n'
    )
    loaded = load_toml_document(configuration)
    assert loaded["data_path"] == "/nfs/bartesaghilab/nextpyp/spr/14*.tif"
    assert loaded["gain_reference"] == "/nfs/bartesaghilab/nextpyp/spr/Gain.mrc"
    rewritten = toml.loads(configuration.read_text())
    assert rewritten == loaded


def test_parameters_for_storage_dumps_plain_paths():
    stored = parameters_for_storage({
        "data_path": Path("PosixPath('/nfs/bartesaghilab/nextpyp/spr/14*.tif')"),
        "gain_reference": "PosixPath('/nfs/bartesaghilab/nextpyp/spr/Gain.mrc')",
        "data_mode": "spr",
    })
    text = toml.dumps(stored)
    loaded = toml.loads(text)
    assert loaded["data_path"] == "/nfs/bartesaghilab/nextpyp/spr/14*.tif"
    assert loaded["gain_reference"] == "/nfs/bartesaghilab/nextpyp/spr/Gain.mrc"
    assert "PosixPath" not in text
