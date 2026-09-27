import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.analysis.geometry import (
    mean_rotation_matrix,
    parse_relion_proj_rows,
    relion_angles_from_matrix,
    relion_rotation_matrix,
    rotation_geodesic_deg,
)


def test_relion_euler_roundtrip_matrix():
    for angles in [(0.0, 0.0, 0.0), (37.5, 64.0, -121.0), (90.0, 179.0, -90.0)]:
        m = relion_rotation_matrix(*angles)
        assert relion_rotation_matrix(*relion_angles_from_matrix(m)) == pytest.approx(
            m, abs=1e-8
        )


def test_mean_rotation_of_identical_is_itself():
    m = relion_rotation_matrix(10.0, 20.0, 30.0)
    assert mean_rotation_matrix([m, m, m]) == pytest.approx(m, abs=1e-8)


def test_geodesic_zero_for_same_matrix():
    m = relion_rotation_matrix(1.0, 2.0, 3.0)
    assert rotation_geodesic_deg(m, m) == pytest.approx(0.0, abs=1e-8)


def test_parse_proj_rows():
    p = parse_relion_proj_rows("[1,0,0,0]", "[0,1,0,0]", "[0,0,1,0]")
    assert p == pytest.approx(np.eye(3))
