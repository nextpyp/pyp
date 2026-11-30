import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pathlib import Path

import numpy as np
import pytest

from pyp.inout.image import mrc
from pyp.refine.relion import relion5


def _write_map(path, value=None):
    rng = np.random.default_rng(0)
    data = (rng.standard_normal((8, 8, 8)) * 0.02).astype(np.float32)
    if value is not None:
        data[3, 4, 5] = value
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    mrc.write(data, str(path))
    return Path(path)


def test_normal_map_has_no_problem(tmp_path):
    assert relion5._relion_map_value_problem(_write_map(tmp_path / "ok.mrc")) is None


@pytest.mark.parametrize("value", [5e22, -5e22, 1e11])
def test_huge_values_are_flagged(tmp_path, value):
    problem = relion5._relion_map_value_problem(_write_map(tmp_path / "bad.mrc", value))
    assert problem and "values reach" in problem


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_non_finite_values_are_flagged(tmp_path, value):
    problem = relion5._relion_map_value_problem(_write_map(tmp_path / "bad.mrc", value))
    assert problem and "NaN or infinite" in problem


def test_int16_map_has_no_problem(tmp_path):
    data = np.arange(-32768, 32768, 64, dtype=np.int16).reshape(8, 8, 16)
    path = tmp_path / "int16.mrc"
    mrc.write(data, str(path))
    with open(path, "rb") as handle:
        assert mrc.parseHeader(handle.read(1024))["dtype"] == "int16"
    assert relion5._relion_map_value_problem(path) is None


def test_large_but_valid_values_pass(tmp_path):
    rng = np.random.default_rng(1)
    data = (rng.standard_normal((8, 8, 8)) * 1e4).astype(np.float32)
    data[0, 0, 0] = -3e4
    path = tmp_path / "scaled.mrc"
    mrc.write(data, str(path))
    assert relion5._relion_map_value_problem(path) is None


def test_memory_error_is_not_swallowed(tmp_path, monkeypatch):
    def fail(path):
        raise MemoryError()

    monkeypatch.setattr(relion5.mrc, "read", fail)
    with pytest.raises(MemoryError):
        relion5._relion_map_value_problem(tmp_path / "big.mrc")


def test_unreadable_file_is_left_alone(tmp_path):
    path = tmp_path / "not-a-map.mrc"
    path.write_bytes(b"mrc")
    assert relion5._relion_map_value_problem(path) is None


def _helix_job(tmp_path, monkeypatch, value):
    monkeypatch.chdir(tmp_path)
    _write_map(tmp_path / "HelixInimodel2d" / "run_class001_rec3d.mrc", value)
    published = []
    monkeypatch.setattr(relion5, "_load_helix_inimodel2d_plots", lambda *a, **k: ({}, {}))
    monkeypatch.setattr(
        relion5, "_publish_initial_model_map", lambda path, *a, **k: published.append(path)
    )
    return published


def test_helix_producer_fails_on_diverged_map(tmp_path, monkeypatch):
    published = _helix_job(tmp_path, monkeypatch, 5e22)
    # While Relion still runs, a bad map is neither published nor fatal yet.
    relion5._publish_ready_helix_inimodel2d_maps({}, set(), final=False)
    assert published == []
    with pytest.raises(Exception, match="unusable map.*Search size"):
        relion5._publish_ready_helix_inimodel2d_maps({}, set(), final=True)
    assert published == []


def test_helix_producer_publishes_normal_map(tmp_path, monkeypatch):
    published = _helix_job(tmp_path, monkeypatch, None)
    relion5._publish_ready_helix_inimodel2d_maps({}, set(), final=True)
    assert len(published) == 1


def _prepare_refine(tmp_path, monkeypatch, reference):
    monkeypatch.chdir(tmp_path)
    particles = tmp_path / "particles.star"
    particles.write_text("data_\n")
    for name in (
        "inherit_upstream_tomo_relion_params",
        "_ensure_spa_refine_particle_params",
        "_link_relion_subfolder",
        "_ensure_local_relion_job_dir",
    ):
        monkeypatch.setattr(relion5, name, lambda *a, **k: None)
    monkeypatch.setattr(relion5, "_materialize_spa_particles_star", lambda p: particles)
    monkeypatch.setattr(relion5, "_star_particle_count", lambda p: 10)
    monkeypatch.setattr(relion5, "is_relion_class3d_block", lambda p: False)
    monkeypatch.setattr(relion5, "_default_auto_refine_initial_model", lambda p: str(reference))
    return relion5.prepare_spa_relion_refine_upstream({"micromon_block": "sp-relion-refinement"})


def test_refine_refuses_diverged_reference(tmp_path, monkeypatch):
    bad = _write_map(tmp_path / "up" / "run_class001_rec3d.mrc", 5e22)
    with pytest.raises(Exception, match="cannot be used: its values reach"):
        _prepare_refine(tmp_path, monkeypatch, bad)


def test_refine_accepts_normal_reference(tmp_path, monkeypatch):
    good = _write_map(tmp_path / "up" / "run_class001_rec3d.mrc")
    parameters = _prepare_refine(tmp_path, monkeypatch, good)
    assert parameters["relion_refine_init_ref"] == str(good)
