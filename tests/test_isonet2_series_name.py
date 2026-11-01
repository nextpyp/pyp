import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.detect.isonet_tools import series_name_for_file


NAMES = ["Jake_37580_g2_TS12", "Jake_37580_g2_TS12_2"]


def test_shorter_series_name_does_not_claim_the_longer_one():
    assert series_name_for_file(
        "mask/_n2n_unet-medium_Jake_37580_g2_TS12_2_half1_mask.mrc",
        NAMES,
    ) == "Jake_37580_g2_TS12_2"
    assert series_name_for_file(
        "deconv/Jake_37580_g2_TS12_2.rec",
        NAMES,
    ) == "Jake_37580_g2_TS12_2"


def test_shorter_series_name_still_matches_its_own_file():
    assert series_name_for_file(
        "mask/_n2n_unet-medium_Jake_37580_g2_TS12_half1_mask.mrc",
        list(reversed(NAMES)),
    ) == "Jake_37580_g2_TS12"
    assert series_name_for_file(
        "corrected_tomos/_n2n_unet-medium_Jake_37580_g2_TS12_half1.mrc",
        NAMES,
    ) == "Jake_37580_g2_TS12"


def test_unmatched_file_is_rejected():
    with pytest.raises(Exception, match="No tilt series name matched"):
        series_name_for_file("mask/other_series_mask.mrc", NAMES)
