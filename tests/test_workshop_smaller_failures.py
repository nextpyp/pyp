"""Failures seen at the Stockholm 2026 workshop (research-bartesaghilab-10, 2026-12-02)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.detect import joint
from pyp.inout.image import core as image_core
from pyp.merge import half_tomograms_missing
from pyp.system import project_params


# half tomograms in a block downstream of pre-processing


def _halves(**overrides):
    parameters = {"tomo_rec_generate_halves": True, "micromon_block": "tomo-picking"}
    parameters.update(overrides)
    return parameters


def test_halves_missing_in_parent_need_the_tilt_series(tmp_path):
    (tmp_path / "mrc").mkdir()
    assert half_tomograms_missing("TS_01", _halves(), str(tmp_path))


def test_halves_present_need_nothing(tmp_path):
    (tmp_path / "mrc").mkdir()
    (tmp_path / "mrc" / "TS_01_half1.rec").write_bytes(b"rec")
    assert not half_tomograms_missing("TS_01", _halves(), str(tmp_path))


def test_halves_not_requested_or_merge_block(tmp_path):
    assert not half_tomograms_missing("TS_01", _halves(tomo_rec_generate_halves=False), str(tmp_path))
    assert not half_tomograms_missing("TS_01", _halves(micromon_block="tomo-merge"), str(tmp_path))


def test_image_size_of_missing_file_says_which_file(monkeypatch):
    monkeypatch.setattr(image_core, "get_imod_path", lambda: "/opt/IMOD")
    monkeypatch.setattr(
        image_core,
        "run_shell_command",
        lambda command, log_level=None: (
            "ERROR: iiOpen - Opening file TS_01.mrc (No such file or directory)\n"
            "ERROR: iiuOpen - Could not open 'TS_01.mrc'\n",
            "",
        ),
    )
    with pytest.raises(Exception, match=r"Cannot read the size of TS_01\.mrc: ERROR: iiOpen"):
        image_core.get_image_dimensions("TS_01.mrc")
