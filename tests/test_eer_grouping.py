"""Changing EER frames to average must not reuse alignments from the previous grouping."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.preprocess.core import (
    discard_stale_frame_alignments,
    eer_group_size,
    frame_alignment_rows,
    frames_after_eer_grouping,
)


def test_group_size_uses_the_nearest_factor():
    # 336 fractions, as in the EMPIAR-11306 movies. 10 does not divide 336; 8 does, giving 42 frames.
    assert eer_group_size(336, 10) == 8
    assert eer_group_size(336, 48) == 48
    assert eer_group_size(336, 49) == 48
    assert eer_group_size(336, 1) == 1


def test_frames_after_grouping_counts_eer_only():
    parameters = {"movie_eer_frames": 10}
    assert frames_after_eer_grouping("Position_48_001.eer", 336, parameters) == 42
    assert frames_after_eer_grouping("Position_48_001.tif", 40, parameters) == 40


def test_stale_alignments_are_dropped(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # seven rows: the alignment saved when 48 EER fractions were averaged
    for name in ("tilt_a.xf", "tilt_b.xf"):
        (tmp_path / name).write_text("\n".join(["1 0 0 1 0 0"] * 7) + "\n")
    assert frame_alignment_rows(tmp_path / "tilt_a.xf") == 7

    parameters = {"movie_eer_frames": 10}
    metadata = {"drift": {"0": [0]}, "ali": [0], "ctf": [0], "global_ctf": [0]}
    discard_stale_frame_alignments(
        "Position_48",
        [["tilt_a.eer"], ["tilt_b.eer"]],
        parameters,
        metadata,
        42,
    )

    assert not (tmp_path / "tilt_a.xf").exists()
    assert not (tmp_path / "tilt_b.xf").exists()
    assert parameters["tomo_rec_force"] is True
    assert parameters["tomo_ali_force"] is True
    assert parameters["ctf_force"] is True
    assert "drift" not in metadata
    assert "ali" not in metadata
    assert "ctf" not in metadata
