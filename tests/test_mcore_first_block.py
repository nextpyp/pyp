"""A first M-core block refines after its setup check when refinement options are set."""
from pathlib import Path

import pytest

# warptools <-> frealign import cycle: frealign must load first.
import pyp.refine.frealign.frealign  # noqa: F401,E402
from pyp.postprocess import warptools as wt  # noqa: E402
from pyp.postprocess import warptools_fs as fs  # noqa: E402

TOMO = {"micromon_block": "tomo-mcore-refine", "data_mode": "tomo"}
SPA = {"micromon_block": "sp-mcore-refine", "data_mode": "spr"}


@pytest.mark.parametrize("options,expected", [
    ({}, False),
    ({"mcore_refine_iter": 3}, False),
    ({"mcore_refine_particles": True}, True),
    ({"mcore_refine_particles": True, "mcore_refine_iter": 0}, False),
    ({"mcore_refine_imagewarp": "6x4"}, True),
    ({"mcore_refine_imagewarp": ""}, False),
    ({"mcore_ctf_defocus": "true"}, True),
    ({"mcore_ctf_cs": True}, True),
    ({"mcore_refine_stageangles": True}, True),
    ({"mcore_refine_volumewarp": "1x1x1x20"}, True),
    ({"mcore_refine_doming": True}, False),
    ({"mcore_refine_resample_trajectories": True}, True),
    ({"mcore_estimate_weights_enable": True}, False),
])
def test_refinement_requested_tomo(options, expected):
    assert wt._mcore_refinement_requested({**TOMO, **options}) is expected


def test_refinement_requested_frame_series_uses_its_own_geometry():
    assert wt._mcore_refinement_requested({**SPA, "mcore_refine_doming": True})
    assert not wt._mcore_refinement_requested({**SPA, "mcore_refine_stageangles": True})
    assert not wt._mcore_refinement_requested({**SPA, "mcore_refine_volumewarp": "1x1x1x20"})


def _mock_first_block(monkeypatch, calls):
    record = lambda name: (lambda *a, **k: calls.append(name))
    for name in ("_enable_cuda_cache_disable", "_strip_inherited_mcore_versions",
                 "_clear_mcore_frealign_artifacts", "_prepare_mcore_relion_geometry",
                 "create_population", "create_source", "_require_mcore_mask_frame",
                 "_write_mcore_mask", "create_species", "_complete_pending_mcore_import",
                 "check_setup", "_update_mcore_species_settings", "_sync_population_guids",
                 "estimate_weights", "mcore_iterate"):
        monkeypatch.setattr(wt, name, record(name))
    monkeypatch.setattr(wt, "_population_path", lambda p: "m/block.population")
    monkeypatch.setattr(wt, "_population_has_species", lambda p: False)
    monkeypatch.setattr(wt, "_population_has_sources", lambda p: False)
    monkeypatch.setattr(wt, "_validate_mcore_staged_relion", lambda p: {"staged": 1})
    monkeypatch.setattr(wt, "_mcore_relion_import_inputs", lambda p, s: {"inputs": s})
    monkeypatch.setattr(wt, "_select_mcore_mask", lambda p: Path("relion_mask.mrc"))
    monkeypatch.setattr(wt, "_mcore_mask_grid", lambda path: ((8, 8, 8), 16.8))
    monkeypatch.setattr(wt, "_apply_mcore_mask_to_species",
                        lambda *a: pytest.fail("half-map grid mask applied to a new species"))


def _first_block(tmp_path, monkeypatch, **options):
    monkeypatch.chdir(tmp_path)
    calls = []
    _mock_first_block(monkeypatch, calls)
    wt.refinement({**TOMO, "data_set": "block", "mcore_refine_auto_mask": True,
                   "mcore_relion_half1": "half1.mrc", **options})
    assert not wt.MCORE_IMPORT_PENDING.exists()
    return calls


def test_first_block_defaults_run_setup_check_only(tmp_path, monkeypatch):
    calls = _first_block(tmp_path, monkeypatch)
    assert calls[-1] == "check_setup" and "mcore_iterate" not in calls


def test_first_block_with_options_refines_after_setup_check(tmp_path, monkeypatch):
    calls = _first_block(tmp_path, monkeypatch, mcore_refine_iter=1, mcore_refine_particles=True)
    setup = calls.index("check_setup")
    assert calls[setup + 1:] == ["_update_mcore_species_settings", "_sync_population_guids",
                                 "mcore_iterate"]


def test_first_block_refuses_estimate_weights_before_any_work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []
    _mock_first_block(monkeypatch, calls)
    with pytest.raises(ValueError, match="needs a previous M refinement"):
        wt.refinement({**TOMO, "data_set": "block", "mcore_refine_particles": True,
                       "mcore_estimate_weights_enable": True})
    assert calls == ["_enable_cuda_cache_disable"]


def test_existing_species_still_estimates_weights_and_applies_mask(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []
    _mock_first_block(monkeypatch, calls)
    monkeypatch.setattr(wt, "_population_has_species", lambda p: True)
    monkeypatch.setattr(wt, "_isolate_mcore_warp_state", lambda p: None)
    monkeypatch.setattr(wt, "_isolate_mcore_population_state", lambda p: None)
    monkeypatch.setattr(wt, "_apply_mcore_mask_to_species", lambda *a: calls.append("mask"))
    wt.refinement({**TOMO, "data_set": "block", "mcore_skip_mtools_setup": True,
                   "mcore_estimate_weights_enable": True})
    assert "check_setup" not in calls
    assert calls[-4:] == ["mask", "_sync_population_guids", "estimate_weights", "mcore_iterate"]


def _first_frame_series_block(tmp_path, monkeypatch, **options):
    monkeypatch.chdir(tmp_path)
    calls = []
    _mock_first_block(monkeypatch, calls)
    record = lambda name: (lambda *a, **k: calls.append(name))
    for name in ("link_movies_for_m", "validate_frameseries_state", "create_source",
                 "_complete_pending_import", "estimate_weights"):
        monkeypatch.setattr(fs, name, record(name))
    monkeypatch.setattr(fs, "import_counts", lambda path: {"mov/1": 1})
    fs.refinement({**SPA, "data_set": "block", "mcore_refine_auto_mask": True,
                   "mcore_relion_half1": "half1.mrc", "mcore_relion_particles": "p.star",
                   **options})
    return calls


def test_frame_series_first_block_defaults_run_setup_check_only(tmp_path, monkeypatch):
    calls = _first_frame_series_block(tmp_path, monkeypatch)
    assert calls[-1] == "check_setup"


def test_frame_series_first_block_with_options_refines(tmp_path, monkeypatch):
    calls = _first_frame_series_block(tmp_path, monkeypatch, mcore_refine_imagewarp="6x4")
    setup = calls.index("check_setup")
    assert calls[setup + 1:] == ["_update_mcore_species_settings", "_sync_population_guids",
                                 "mcore_iterate"]


def test_b244_options_reach_mcore_command(monkeypatch):
    commands = []
    monkeypatch.setattr(wt, "_run_mcore_with_publishing", lambda p, command: commands.append(command))
    monkeypatch.setattr(wt, "_mcore_resource_options", lambda p: "")
    monkeypatch.setattr(wt, "_population_path", lambda p: "m/test.population")
    monkeypatch.setattr(wt.mcore_weights, "producer_inventory", lambda *a: None)
    monkeypatch.setattr(wt.mcore_weights, "save_producer", lambda *a: None)
    wt.mcore_iterate({**TOMO, "mcore_refine_iter": 1, "mcore_refine_particles": True,
                      "mcore_refine_imagewarp": "6x4", "mcore_ctf_defocus": True,
                      "mcore_ctf_cs": True})
    command = commands[0]
    for flag in ("--iter 1", "--first_iteration_fraction 1", "--refine_particles",
                 "--refine_imagewarp 6x4", "--ctf_defocus", "--ctf_cs"):
        assert flag in command
