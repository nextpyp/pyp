"""Surface picking with no position inside the equatorial band (issue 051)."""

import os
from pathlib import Path

import numpy as np

from pyp.detect.tomo import core


def test_load_surface_spikes_missing_file_gives_empty_table(tmp_path):
    spikes = core.load_surface_spikes(str(tmp_path / "tilt10_vir0000_cut.txt"))
    assert spikes.shape == (0, 32)
    # the mesh branch swaps columns on this table; it must not fail when empty
    spikes[:, [0, 2]] = spikes.copy()[:, [2, 0]]


def test_load_surface_spikes_reads_rows(tmp_path):
    f = tmp_path / "tilt11_vir0000_cut.txt"
    row = " ".join(str(float(i)) for i in range(32))
    f.write_text("number of spikes\n" + row + "\n" + row + "\n")
    spikes = core.load_surface_spikes(str(f))
    assert spikes.shape == (2, 32)
    assert spikes[0, 5] == 5.0


def test_detect_particles_from_surface_skips_when_no_cut_file(tmp_path, monkeypatch):
    """The early return comes before any extraction step reads _cut.txt."""
    source = Path(core.__file__).read_text()
    start = source.index("def detect_particles_from_surface")
    body = source[start:source.index("\ndef ", start + 10)]
    guard = body.index('if not os.path.exists(virion_name + "_cut.txt"):\n            logger.warning(')
    assert body.index("return", guard) < body.index("EXTRACT_USING_PYTHON = True")
    assert guard < body.index("CutVolumes3DFromPositions")
