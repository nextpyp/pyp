import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.utils import (
    SPIKE_REC_GLOB,
    glob_name,
    glob_spike_files,
    spike_index_from_name,
)


def test_spike_index_from_name_reads_four_and_five_digit_indices():
    assert spike_index_from_name("TS_spk0000.rec") == 0
    assert spike_index_from_name("TS_spk9999.rec") == 9999
    assert spike_index_from_name("TS_spk10000_proj.mrc") == 10000
    assert spike_index_from_name("TS_spk_coords.txt") is None


def test_glob_spike_files_sorts_numerically_past_9999(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    prefix = "TS"
    for index in (10000, 0, 9999):
        (tmp_path / f"{prefix}_spk{index:04d}.rec").write_text(str(index))
    (tmp_path / f"{prefix}_spk_coords.txt").write_text("ignore")

    files = glob_spike_files(prefix, SPIKE_REC_GLOB)
    assert [os.path.basename(f) for f in files] == [
        f"{prefix}_spk0000.rec",
        f"{prefix}_spk9999.rec",
        f"{prefix}_spk10000.rec",
    ]

    four_digit = {os.path.basename(f) for f in glob_name(prefix, "_spk????.rec")}
    assert four_digit == {f"{prefix}_spk0000.rec", f"{prefix}_spk9999.rec"}
