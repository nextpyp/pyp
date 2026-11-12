import os
import shlex
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import mrcfile
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# Match the application import order to avoid its existing package cycle.
from pyp.refine.frealign import frealign  # noqa: F401
from pyp.postprocess import warptools


def _write_mrc(path, shape, pixel=1.5, value=1):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = shape
    with mrcfile.new(path, overwrite=True) as image:
        image.set_data(np.full((nz, ny, nx), value, dtype=np.float32))
        image.voxel_size = pixel


def _population(root, species_name="apo"):
    species_rel = f"species/{species_name}_guid/{species_name}.species"
    species_dir = root / "m" / "species" / f"{species_name}_guid"
    species_dir.mkdir(parents=True, exist_ok=True)
    (species_dir / f"{species_name}.species").write_text(
        '<Species><Param Name="Name" Value="' + species_name + '" />'
        '<Param Name="GUID" Value="11111111-1111-1111-1111-111111111111" />'
        '<Param Name="MaskUseManual" Value="False" />'
        '<Param Name="ApplyDenoising" Value="True" />'
        '<Param Name="TemporalResolutionMovement" Value="3" />'
        '<Param Name="TemporalResolutionRotation" Value="3" /></Species>',
        encoding="utf-8",
    )
    _write_mrc(species_dir / f"{species_name}_mask.mrc", (8, 8, 8))
    _write_mrc(species_dir / f"{species_name}_filt.mrc", (8, 8, 8), value=2)
    source_dir = root / "warp" / "warp_tiltseries"
    source_dir.mkdir(parents=True)
    (source_dir / "source.source").write_text(
        '<DataSource><Param Name="GUID" Value="22222222-2222-2222-2222-222222222222" />'
        '<Param Name="Name" Value="source" />'
        '<Files><File Hash="00000" Name="item.tomostar" /></Files></DataSource>'
    )
    (source_dir / "item.tomostar").write_text(
        "data_\nloop_\n_wrpMovieName #1\n_wrpAngleTilt #2\nframe0.mrc 0\nframe1.mrc 10\n"
    )
    (source_dir / "item.xml").write_text("<TiltSeries><Angles>0 10</Angles></TiltSeries>")
    (root / "m" / "block.population").write_text(
        '<Population><Param Name="Name" Value="block" />'
        '<Species><Species GUID="11111111-1111-1111-1111-111111111111" Path="' + species_rel + '" /></Species>'
        '<Sources><Source GUID="22222222-2222-2222-2222-222222222222" '
        'Path="../warp/warp_tiltseries/source.source" /></Sources></Population>'
    )
    return species_dir


def _mask_runner(commands):
    def run(command):
        commands.append(command)
        args = shlex.split(command)
        assert args[0] == "relion_mask_create"
        with mrcfile.open(args[args.index("--i") + 1]) as reference:
            shape = reference.data.shape[::-1]
            pixel = float(reference.voxel_size.x)
        _write_mrc(args[args.index("--o") + 1], shape, pixel)
    return run


def _manual_mask(species_dir):
    return ET.parse(species_dir / "apo.species").find("Param[@Name='MaskUseManual']").get("Value")


def test_auto_mask_runs_relion_mask_create(tmp_path, monkeypatch):
    reference = tmp_path / "relion" / "Refine3D" / "job001" / "run_class001.mrc"
    _write_mrc(reference, (8, 8, 8))
    monkeypatch.chdir(tmp_path)
    commands = []
    monkeypatch.setattr(warptools, "_run_warptools_command", _mask_runner(commands))
    mask = warptools._select_mcore_mask(
        {"mcore_refine_auto_mask": True, "mcore_refine_mask_threshold": 0.04}
    )
    assert mask == Path("m/mask.mrc") and mask.is_file()
    assert len(commands) == 1
    assert commands[0].startswith("relion_mask_create ")
    assert "--ini_threshold 0.04" in commands[0]
    assert "run_class001.mrc" in commands[0]


def test_checked_string_true_still_runs_mask_create(tmp_path, monkeypatch):
    reference = tmp_path / "relion" / "Refine3D" / "job001" / "run_class001.mrc"
    _write_mrc(reference, (4, 4, 4))
    monkeypatch.chdir(tmp_path)
    commands = []
    monkeypatch.setattr(warptools, "_run_warptools_command", _mask_runner(commands))
    assert warptools._select_mcore_mask({"mcore_refine_auto_mask": "true"}).is_file()
    assert commands and "relion_mask_create" in commands[0]


@pytest.mark.parametrize("enabled", [False, "false"])
def test_auto_mask_off_keeps_inherited_mask(tmp_path, monkeypatch, enabled):
    species = _population(tmp_path)
    mask = species / "apo_mask.mrc"
    original = mask.read_bytes()
    _write_mrc(tmp_path / "m/mask.mrc", (16, 16, 16))
    monkeypatch.chdir(tmp_path)
    commands = []
    monkeypatch.setattr(warptools, "_run_warptools_command", commands.append)
    parameters = {"data_set": "block", "mcore_refine_auto_mask": enabled}
    selected = warptools._select_mcore_mask(parameters)
    warptools._apply_mcore_mask_to_species(parameters, selected)
    assert selected is None and commands == []
    assert mask.read_bytes() == original and _manual_mask(species) == "False"


def test_existing_species_receives_mask_from_full_active_reference(tmp_path, monkeypatch):
    species = _population(tmp_path)
    reference = tmp_path / "relion" / "Refine3D" / "job001" / "run_class001.mrc"
    _write_mrc(reference, (4, 4, 4))
    monkeypatch.chdir(tmp_path)
    commands = []
    monkeypatch.setattr(warptools, "_run_warptools_command", _mask_runner(commands))
    parameters = {"data_set": "block", "mcore_refine_auto_mask": True,
                  "mcore_refine_mask_threshold": 0.02}
    selected = warptools._select_mcore_mask(parameters)
    warptools._apply_mcore_mask_to_species(parameters, selected)
    args = shlex.split(commands[0])
    assert Path(args[args.index("--i") + 1]) == species / "apo_filt.mrc"
    assert _manual_mask(species) == "True"
    assert warptools._mcore_mask_grid(species / "apo_mask.mrc") == ((8, 8, 8), 1.5)


def test_refinement_builds_mask_when_species_already_exist(tmp_path, monkeypatch):
    species = _population(tmp_path)
    monkeypatch.chdir(tmp_path)
    commands = []
    monkeypatch.setattr(warptools, "_run_warptools_command", _mask_runner(commands))
    called = []
    monkeypatch.setattr(warptools, "mcore_iterate", lambda parameters: called.append("iterate"))
    monkeypatch.setattr(warptools, "create_species", lambda parameters: pytest.fail("recreated species"))
    monkeypatch.setattr(warptools, "_prepare_mcore_relion_geometry", lambda parameters: pytest.fail("reconverted learned state"))
    warptools.refinement({"data_set": "block", "mcore_refine_auto_mask": True,
                         "mcore_skip_mtools_setup": True})
    assert len(commands) == 1 and called == ["iterate"]
    assert _manual_mask(species) == "True"
    assert ET.parse(species / "apo.species").find("Param[@Name='TemporalResolutionMovement']").get("Value") == "3"


@pytest.mark.parametrize("shape,pixel", [((16, 16, 16), 1.5), ((8, 8, 8), 2.0)])
def test_requested_mismatched_mask_fails_without_replacing_active_mask(tmp_path, monkeypatch, shape, pixel):
    species = _population(tmp_path)
    active = species / "apo_mask.mrc"
    original = active.read_bytes()
    incoming = tmp_path / "incoming.mrc"
    _write_mrc(incoming, shape, pixel)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="must match the current M grid"):
        warptools._apply_mcore_mask_to_species({"data_set": "block"}, incoming)
    assert active.read_bytes() == original and _manual_mask(species) == "False"


def test_mcore_resource_options_use_current_cli():
    options = warptools._mcore_resource_options({
        "mcore_resources_port": 14300, "mcore_resources_devicelist": "0",
        "mcore_resources_perdevice_refine": 1, "mcore_resources_perdevice_postprocess": 1,
    })
    assert "--perdevice 1" in options
    assert "--perdevice_refine" not in options and "--perdevice_postprocess" not in options
    assert "--external_provisioner" not in options
    with_workers = warptools._mcore_resource_options({
        "mcore_resources_devicelist": "0", "mcore_resources_perdevice_refine": 1,
        "mcore_resources_workers_refine": "worker:14301",
    })
    assert "--external_provisioner" in with_workers and "--workers_refine" not in with_workers
