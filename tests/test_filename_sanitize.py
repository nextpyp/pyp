import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.utils import sanitize_filename_component


def test_sanitize_strips_quote_and_paren_from_copied_session_name():
    assert (
        sanitize_filename_component(
            "copy_of_BradwaySessionTutorial-2bdc8FHRdP0jxGuM00I0ybHInlUUGq')"
        )
        == "copy_of_BradwaySessionTutorial-2bdc8FHRdP0jxGuM00I0ybHInlUUGq"
    )


def test_sanitize_keeps_safe_characters():
    assert sanitize_filename_component("20260911_173900_session-name") == (
        "20260911_173900_session-name"
    )


def test_sanitize_empty_or_only_unsafe_characters():
    assert sanitize_filename_component("')") == "unnamed"
    assert sanitize_filename_component("") == "unnamed"
