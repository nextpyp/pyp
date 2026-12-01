"""A picking block does not extract with Particle extraction settings it inherited.

A session saves tomo_ext_* and class2d_enable for 2D classification. Blocks downstream
inherit them, and on a picking block they made every tilt-series reload its movie frames
and rebuild the aligned tilt-series although the tomograms already existed.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.system.project_params import drop_inherited_extraction


def resolved(block="tomo-picking", **extra):
    parameters = {
        "data_mode": "tomo",
        "micromon_block": block,
        "tomo_ext_fmt": "3DAVG",
        "tomo_ext_size": 96,
        "class2d_enable": True,
    }
    parameters.update(extra)
    return parameters


def test_inherited_settings_are_dropped_on_picking():
    parameters = drop_inherited_extraction(resolved(), {"micromon_block", "tomo_pick_method"})
    assert parameters["tomo_ext_size"] == 0
    assert parameters["class2d_enable"] is False


def test_settings_saved_on_the_block_are_kept():
    explicit = {"micromon_block", "tomo_ext_fmt", "tomo_ext_size", "class2d_enable"}
    parameters = drop_inherited_extraction(resolved(), explicit)
    assert parameters["tomo_ext_size"] == 96
    assert parameters["class2d_enable"] is True


def test_other_blocks_are_untouched():
    for block in ("tomo-subvol-extract", "", "tomo-merge"):
        parameters = drop_inherited_extraction(resolved(block), {"micromon_block"})
        assert parameters["tomo_ext_size"] == 96
        assert parameters["class2d_enable"] is True


def test_single_particle_is_untouched():
    parameters = drop_inherited_extraction(resolved(data_mode="spr"), set())
    assert parameters["tomo_ext_size"] == 96


def test_underscore_block_names_match():
    parameters = drop_inherited_extraction(resolved("tomo_picking_closed"), set())
    assert parameters["tomo_ext_size"] == 0
