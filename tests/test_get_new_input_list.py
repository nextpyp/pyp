import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.inout.metadata.core import get_new_input_list


def test_get_new_input_list_allows_none_detect_rad():
    """SPA picking stores detect2d_rad; detect_rad can still be None at spr_merge."""
    parameters = {
        "data_mode": "spr",
        "detect_rad": None,
        "detect_method": None,
    }
    names = ["mic1", "mic2"]
    assert get_new_input_list(parameters, names) == names
