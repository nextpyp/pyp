import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pyp.detect  # noqa: F401
from pyp.inout.metadata.pyp_metadata import _tilt_from_extended


class _Tilt:
    def __init__(self, tilt_index, angle=0.0):
        self.tilt_index = tilt_index
        self.angle = angle
        self.shift_x = float(tilt_index)
        self.shift_y = 0.0


def test_tilt_lookup_uses_scan_order_not_stack_index():
    # nysbc dose-symmetric: stack slice 33 is acquisition 25, TIND 33 is slice 37.
    series = {25: {0: _Tilt(25, angle=-3.0)}, 33: {0: _Tilt(33, angle=9.0)}}

    found = _tilt_from_extended(series, scanord=25)
    assert found.tilt_index == 25
    assert found.angle == -3.0


def test_tilt_lookup_skips_a_tilt_the_parfile_dropped():
    series = {i: {0: _Tilt(i)} for i in range(33)}

    assert _tilt_from_extended(series, scanord=33) is None
    assert _tilt_from_extended(series, scanord=25).tilt_index == 25


def test_tilt_lookup_never_falls_back_to_the_stack_index():
    # nysbc TS_01 stack slice 0 is acquisition 39, which refinement dropped.
    # Falling back to the slice index would find acquisition 0 instead, the tilt
    # near zero degrees, and report its angle for a 60 degree image.
    series = {tind: {0: _Tilt(tind, angle=float(tind) / 10.0)} for tind in range(33)}

    assert _tilt_from_extended(series, scanord=39) is None
    assert _tilt_from_extended(series, scanord=38) is None


def test_tilt_lookup_accepts_float_tind_keys():
    series = {25.0: {0.0: _Tilt(25.0, angle=1.5)}}

    found = _tilt_from_extended(series, scanord=25)
    assert found.angle == 1.5
