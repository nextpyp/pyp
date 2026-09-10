import os
import sys
from pathlib import Path, PosixPath

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.system.project_params import resolve_path, resolve_path_list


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
