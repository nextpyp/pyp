import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.inout.metadata.core import sva_alignment_keys


def test_series_wide_name_uses_particle_index_not_virion():
    """A virion with many spikes must not reuse particle 0's alignment."""
    virion_name, series_name = sva_alignment_keys("TS_03", 0, 12, 12)
    assert virion_name == "TS_03_vir0000_spk0012.mrc"
    assert series_name == "TS_03_spk0012.rec"

    _, later = sva_alignment_keys("TS_03", 4, 0, 334)
    assert later == "TS_03_spk0334.rec"
