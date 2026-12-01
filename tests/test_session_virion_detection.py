"""Virion detection in a tomography session is not replaced by size-based picking (issue 171)."""

import numpy as np
import pytest

from pyp.detect.tomo import core
from pyp.detect.tomo import picker


class SizeBasedPickingRan(Exception):
    pass


class Parameters(dict):
    # the size-based picker's tuning options are only passed through to the (mocked) picker
    def __missing__(self, key):
        if key.startswith("tomo_spk_"):
            return 0
        raise KeyError(key)


def session_parameters(**changes):
    # a tomography session (no block name) with virion detection auto and size-based particle detection
    parameters = Parameters({
        "micromon_block": "",
        "tomo_vir_method": "auto",
        "tomo_vir_rad": 500.0,
        "tomo_vir_binn": 2,
        "tomo_vir_detect_method": "mesh",
        "tomo_vir_detect_rad": 50.0,
        "tomo_vir_force": False,
        "tomo_srf_detect_method": "none",
        "tomo_spk_method": "auto",
        "tomo_spk_rad": 50.0,
        "tomo_pick_method": "none",
        "tomo_rec_binning": 8,
        "tomo_ext_size": 0,
        "scope_pixel": 1.35,
        "data_bin": 1,
        "class2d_enable": False,
    })
    parameters.update(changes)
    return parameters


def run_detection(tmp_path, monkeypatch, parameters):
    monkeypatch.chdir(tmp_path)

    def pick(*args, **kwargs):
        raise SizeBasedPickingRan()

    calls = []

    def process_virions(name, *args, **kwargs):
        calls.append(name)

    monkeypatch.setattr(picker, "pick", pick)
    monkeypatch.setattr(core, "process_virions", process_virions)

    result = core.detect_and_extract_particles(
        "TS_43", parameters, str(tmp_path), str(tmp_path), 8, 512, 512, 1.0,
        np.zeros(41), "", np.array([]),
    )
    return result, calls


def test_requested_virion_detection():
    assert core.requested_virion_detection(session_parameters())
    assert not core.requested_virion_detection(session_parameters(tomo_vir_method="none"))
    assert not core.requested_virion_detection(session_parameters(tomo_vir_rad=0.0))
    assert not core.requested_virion_detection({})


def test_session_with_virion_detection_detects_virions(tmp_path, monkeypatch):
    (virions, spikes, virion_mode, spike_mode, surface_mode), calls = run_detection(
        tmp_path, monkeypatch, session_parameters()
    )
    # virion detection (and spike detection on the virions) ran, size-based picking did not
    assert calls == ["TS_43"]
    assert virion_mode and spike_mode and not surface_mode
    # no size-based .spk was written, so nothing is reported as virions
    assert not (tmp_path / "TS_43.spk").exists()
    assert not (tmp_path / "TS_43.vir").exists()
    assert virions.size == 0 and spikes.size == 0


def test_size_based_picking_still_runs_without_virion_detection(tmp_path, monkeypatch):
    with pytest.raises(SizeBasedPickingRan):
        run_detection(tmp_path, monkeypatch, session_parameters(tomo_vir_method="none"))


def test_closed_surface_picking_block_keeps_size_based_picking(tmp_path, monkeypatch):
    # virion_mode is on in this block without a virion detection method; picking is unchanged
    with pytest.raises(SizeBasedPickingRan):
        run_detection(
            tmp_path, monkeypatch,
            session_parameters(micromon_block="tomo-picking-closed", tomo_vir_method="none"),
        )


def test_new_picking_blocks_keep_size_based_picking(tmp_path, monkeypatch):
    with pytest.raises(SizeBasedPickingRan):
        run_detection(
            tmp_path, monkeypatch,
            session_parameters(micromon_block="tomo-picking", tomo_spk_method="none", tomo_pick_method="auto"),
        )
