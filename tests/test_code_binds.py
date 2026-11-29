import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.system.singularity import CODE_EXTRAS, CODE_PARTS, code_binds


def test_no_code_no_binds():
    assert code_binds({"container": "/c/pyp.sif"}) == ""


def _code(tmp_path, name="pyp-code"):
    (tmp_path / name / "src").mkdir(parents=True)
    return str(tmp_path / name)


def test_sources_binds_each_part_read_only(tmp_path):
    code = _code(tmp_path, "checkout")
    assert code_binds({"sources": code}).split() == [
        word
        for part in CODE_PARTS
        for word in ("-B", f"{code}/{part}:/opt/pyp/{part}:ro")
    ]


def test_code_beside_the_container_is_the_default(tmp_path):
    code = _code(tmp_path)
    binds = code_binds({"container": str(tmp_path / "pyp.sif")})
    assert binds.split()[1] == f"{code}/src:/opt/pyp/src:ro"


def test_sources_named_win_over_the_default(tmp_path):
    _code(tmp_path)
    named = _code(tmp_path, "elsewhere")
    binds = code_binds({"container": str(tmp_path / "pyp.sif"), "sources": named})
    assert binds.split()[1] == f"{named}/src:/opt/pyp/src:ro"


def test_sources_named_are_bound_even_when_not_seen_here(tmp_path):
    # the job then stops where the folder is missing, and no other code runs in its place
    absent = str(tmp_path / "absent")
    assert code_binds({"sources": absent}).split() == [
        word
        for part in CODE_PARTS
        for word in ("-B", f"{absent}/{part}:/opt/pyp/{part}:ro")
    ]


def test_the_default_folder_is_skipped_when_it_is_not_there(tmp_path):
    assert code_binds({"container": str(tmp_path / "pyp.sif")}) == ""


def test_sources_never_hide_external(tmp_path):
    binds = code_binds({"sources": _code(tmp_path, "checkout")})
    assert "/opt/pyp/external" not in binds
    assert ":/opt/pyp " not in binds + " "
    assert "external" not in CODE_PARTS + CODE_EXTRAS


def test_packages_developed_alongside_pyp_come_from_a_checkout_that_has_them(tmp_path):
    code = _code(tmp_path, "checkout")
    repo = tmp_path / "cet_pick-repo"
    repo.mkdir()
    for name in ("postprocessing", "models", "cistem2"):
        (tmp_path / "checkout" / "external" / name).mkdir(parents=True)
    # a link to its own repository, as on the development site
    (tmp_path / "checkout" / "external" / "cet_pick").symlink_to(repo)
    external = [w for w in code_binds({"sources": code}).split() if "/opt/pyp/external" in w]
    assert external == [
        f"{code}/external/cet_pick:/opt/pyp/external/cet_pick:ro",
        f"{code}/external/postprocessing:/opt/pyp/external/postprocessing:ro",
    ]
