import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pyp.system.project_params  # completes the db_comm import cycle
from pyp.system.db_comm import parameters_type_check


def test_retired_tomo_ext_fmt_none_becomes_default():
    updated = parameters_type_check({"tomo_ext_fmt": "none"})
    assert updated["tomo_ext_fmt"] == "3DAVG"


def test_current_tomo_ext_fmt_is_unchanged():
    updated = parameters_type_check({"tomo_ext_fmt": "eman"})
    assert updated["tomo_ext_fmt"] == "eman"
