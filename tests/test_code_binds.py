import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.system.singularity import CODE_PARTS, code_binds


def test_no_code_no_binds():
    assert code_binds({"container": "/c/pyp.sif"}) == ""


def test_sources_binds_the_whole_checkout():
    assert code_binds({"sources": "/dev/pyp"}) == " -B /dev/pyp:/opt/pyp"


def _code(tmp_path):
    (tmp_path / "pyp-code" / "src").mkdir(parents=True)
    return str(tmp_path / "pyp-code")


def test_code_binds_each_part_read_only(tmp_path):
    code = _code(tmp_path)
    assert code_binds({"code": code}).split() == [
        word
        for part in CODE_PARTS
        for word in ("-B", f"{code}/{part}:/opt/pyp/{part}:ro")
    ]


def test_code_beside_the_container_is_the_default(tmp_path):
    code = _code(tmp_path)
    binds = code_binds({"container": str(tmp_path / "pyp.sif")})
    assert binds.split()[1] == f"{code}/src:/opt/pyp/src:ro"


def test_a_code_folder_named_wins_over_the_default(tmp_path):
    _code(tmp_path)
    named = tmp_path / "elsewhere"
    (named / "src").mkdir(parents=True)
    binds = code_binds({"container": str(tmp_path / "pyp.sif"), "code": str(named)})
    assert binds.split()[1] == f"{named}/src:/opt/pyp/src:ro"


def test_a_missing_code_folder_is_skipped(tmp_path):
    assert code_binds({"code": str(tmp_path / "absent")}) == ""


def test_code_never_hides_external(tmp_path):
    assert "/opt/pyp/external" not in code_binds({"code": _code(tmp_path)})
    assert "external" not in CODE_PARTS


def test_sources_wins_over_code(tmp_path):
    assert code_binds({"sources": "/dev/pyp", "code": _code(tmp_path)}) == " -B /dev/pyp:/opt/pyp"
