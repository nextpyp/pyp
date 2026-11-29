import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.system.singularity import CODE_PARTS, code_binds


def test_no_code_no_binds():
    assert code_binds({"container": "/c/pyp.sif"}) == ""


def test_sources_binds_the_whole_checkout():
    assert code_binds({"sources": "/dev/pyp"}) == " -B /dev/pyp:/opt/pyp"


def test_code_binds_each_part_read_only():
    binds = code_binds({"code": "/x/pyp-code"})
    assert binds.split() == [
        word
        for part in CODE_PARTS
        for word in ("-B", f"/x/pyp-code/{part}:/opt/pyp/{part}:ro")
    ]


def test_code_never_hides_external():
    assert "/opt/pyp/external" not in code_binds({"code": "/x/pyp-code"})
    assert "external" not in CODE_PARTS


def test_sources_wins_over_code():
    assert code_binds({"sources": "/dev/pyp", "code": "/x/pyp-code"}) == " -B /dev/pyp:/opt/pyp"
