"""The .aln written for an AreTomo2/AreTomo3 reconstruction numbers the sections 0..z-1 (issue 142).

SEC used to be the acquisition order from .order. A half tilt-series keeps every other value
(0, 2, ..., 40 for 21 sections), AreTomo2 indexed past its arrays and crashed on every half.
"""

import os

import numpy as np
import pytest

from pyp.inout.image import mrc
from pyp.merge.core import write_aretomo_aln

FULL_TILTS = np.arange(-60.0, 61.0, 3.0)  # 41 sections, like the T2C data


def _series(folder, name, tilts, order):
    np.savetxt(os.path.join(folder, f"{name}.tlt"), tilts, fmt="%.2f")
    np.savetxt(os.path.join(folder, f"{name}.order"), order, fmt="%d")
    mrc.write(np.zeros((len(tilts), 8, 6), dtype=np.float32), os.path.join(folder, f"{name}.ali"))


def _read_aln(path):
    lines = open(path).read().splitlines()
    header = [line for line in lines if line.startswith("#")]
    rows = np.array([line.split() for line in lines if not line.startswith("#")], dtype=float)
    return header, rows


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize("half", [1, 2])
def test_half_tiltseries_sections_are_row_indexes(workdir, half):
    subset = np.arange(half - 1, len(FULL_TILTS), 2)
    name = f"tilt10_half{half}"
    # the half .order keeps the acquisition order of the full series (0, 2, ..., 40 or 1, ..., 39)
    _series(workdir, name, FULL_TILTS[subset], subset)

    write_aretomo_aln(name)

    header, rows = _read_aln(workdir / f"{name}.aln")
    assert f"# RawSize = 6 8 {len(subset)}" in header
    assert rows[:, 0].astype(int).tolist() == list(range(len(subset)))
    assert rows[:, 0].max() < len(subset)
    np.testing.assert_allclose(rows[:, -1], FULL_TILTS[subset])


def test_full_tiltseries_unchanged(workdir):
    """With .order 0..N-1 in stack order the file is what the old code wrote."""
    _series(workdir, "tilt10", FULL_TILTS, np.arange(len(FULL_TILTS)))

    write_aretomo_aln("tilt10")

    expected = [
        "# AreTomo Alignment / Priims bprmMn)",
        f"# RawSize = 6 8 {len(FULL_TILTS)}",
        "# NumPatches = 0",
        "# SEC     ROT         GMAG       TX          TY      SMEAN     SFIT    SCALE     BASE     TILT",
    ] + [
        "%5d%11.4f%11.5f%11.3f%11.3f%9.2f%9.2f%9.2f%9.2f%9.2f" % (i, 0, 1, 0, 0, 1, 1, 1, 0, t)
        for i, t in enumerate(FULL_TILTS)
    ]
    assert open(workdir / "tilt10.aln").read().splitlines() == expected


def test_order_is_not_needed(workdir):
    """Dose-symmetric acquisition order does not leak into SEC, and .order is not read."""
    _series(workdir, "tilt11", FULL_TILTS, np.arange(len(FULL_TILTS))[::-1])
    os.remove(workdir / "tilt11.order")

    write_aretomo_aln("tilt11")

    _, rows = _read_aln(workdir / "tilt11.aln")
    assert rows[:, 0].astype(int).tolist() == list(range(len(FULL_TILTS)))
