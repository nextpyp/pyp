import os
import sys
from pathlib import Path

import toml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.system.project_params import (
    gain_reference_for_micrograph,
    load_gain_reference_map,
    sync_gain_reference_map,
)


GAIN_A = "/tmp/gain_a/20220427_000718_EER_GainReference.gain"
GAIN_B = "/tmp/gain_b/20220717_000157_EER_GainReference.gain"


def _write_config(directory, values):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / ".pyp_config.toml").write_text(toml.dumps(values))


def _write_gain_map(directory, dataset, mapping):
    lines = [f"{stem}\t{path}" for stem, path in mapping.items()]
    (directory / f"{dataset}.gain_references").write_text("\n".join(lines) + "\n")


def test_merge_sync_keeps_both_parent_gains(tmp_path, monkeypatch):
    parent_a = tmp_path / "parent_a"
    _write_config(parent_a, {"data_set": "parent_a"})
    _write_gain_map(parent_a, "parent_a", {"series_a": GAIN_A, "series_a_tilt": GAIN_A})

    parent_b = tmp_path / "parent_b"
    _write_config(parent_b, {"data_set": "parent_b"})
    _write_gain_map(parent_b, "parent_b", {"series_b": GAIN_B, "series_b_tilt": GAIN_B})

    merged = tmp_path / "merged"
    _write_config(merged, {
        "data_set": "merged",
        "data_mode": "tomo",
        "data_parent": f"{parent_a},{parent_b}",
        "gain_reference": GAIN_A,
    })
    # A previous rebuild kept only the first parent's movies.
    _write_gain_map(merged, "merged", {"series_a_tilt": GAIN_A})
    monkeypatch.chdir(merged)

    sync_gain_reference_map(
        {
            "data_set": "merged",
            "data_mode": "tomo",
            "data_parent": f"{parent_a},{parent_b}",
            "gain_reference": GAIN_A,
        },
        extra_mapping={"series_b_tilt": GAIN_A, "series_new": GAIN_A},
        micrograph_list=["series_a", "series_b", "series_new"],
    )

    stored = load_gain_reference_map("merged", merged)
    assert stored["series_a"] == GAIN_A
    assert stored["series_a_tilt"] == GAIN_A
    assert stored["series_b"] == GAIN_B
    assert stored["series_b_tilt"] == GAIN_B
    assert stored["series_new"] == GAIN_A


def test_picking_sync_does_not_paint_first_gain_onto_every_series(tmp_path, monkeypatch):
    parent_b = tmp_path / "parent_b"
    _write_config(parent_b, {"data_set": "parent_b"})
    _write_gain_map(parent_b, "parent_b", {"series_b": GAIN_B})

    parent_a = tmp_path / "parent_a"
    _write_config(parent_a, {"data_set": "parent_a"})
    _write_gain_map(parent_a, "parent_a", {"series_a": GAIN_A})

    merged = tmp_path / "merged"
    _write_config(merged, {
        "data_set": "merged",
        "data_parent": f"{parent_a},{parent_b}",
        "gain_reference": GAIN_A,
    })
    # Merge map lost series_b, the same way the raw rebuild does.
    _write_gain_map(merged, "merged", {"series_a": GAIN_A})

    picking = tmp_path / "picking"
    _write_config(picking, {
        "data_set": "picking",
        "data_mode": "tomo",
        "data_parent": str(merged),
        "gain_reference": GAIN_A,
    })
    _write_gain_map(picking, "picking", {"series_a": GAIN_A, "series_b": GAIN_A})
    monkeypatch.chdir(picking)

    parameters = {
        "data_set": "picking",
        "data_mode": "tomo",
        "data_parent": str(merged),
        "gain_reference": GAIN_A,
    }
    sync_gain_reference_map(
        parameters,
        extra_mapping={"series_a": GAIN_A, "series_b": GAIN_A},
        micrograph_list=["series_a", "series_b"],
    )

    stored = load_gain_reference_map("picking", picking)
    assert stored["series_a"] == GAIN_A
    assert stored["series_b"] == GAIN_B

    assert gain_reference_for_micrograph("series_b", parameters, picking) == GAIN_B
    assert gain_reference_for_micrograph("series_a", parameters, picking) == GAIN_A
