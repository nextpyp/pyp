import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.postprocess import warptools


def _write_mrc(path, shape):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = shape
    path.write_bytes(struct.pack("<3i", nx, ny, nz) + b"\0" * 4)


def _population(root, species_name="apo"):
    species_rel = f"species/{species_name}_guid/{species_name}.species"
    species_dir = root / "m" / "species" / f"{species_name}_guid"
    species_dir.mkdir(parents=True, exist_ok=True)
    (species_dir / f"{species_name}.species").write_text(
        "<?xml version=\"1.0\"?>\n"
        "<Species>\n"
        f'\t<Param Name="Name" Value="{species_name}" />\n'
        '\t<Param Name="MaskUseManual" Value="False" />\n'
        "</Species>\n",
        encoding="utf-8",
    )
    population = root / "m" / "block.population"
    population.parent.mkdir(parents=True, exist_ok=True)
    population.write_text(
        "<Population>\n"
        "\t<Species>\n"
        f'\t\t<Species GUID="guid" Path="{species_rel}" />\n'
        "\t</Species>\n"
        "</Population>\n",
        encoding="utf-8",
    )


def test_auto_mask_runs_relion_mask_create(tmp_path, monkeypatch):
    reference = tmp_path / "relion" / "Refine3D" / "job001" / "run_class001.mrc"
    _write_mrc(reference, (8, 8, 8))
    monkeypatch.chdir(tmp_path)
    commands = []
    monkeypatch.setattr(warptools, "_run_warptools_command", lambda command: commands.append(command))

    warptools.create_mask(
        {"mcore_refine_auto_mask": True, "mcore_refine_mask_threshold": 0.04}
    )

    assert len(commands) == 1
    assert commands[0].startswith("relion_mask_create ")
    assert "--ini_threshold 0.04" in commands[0]
    assert "run_class001.mrc" in commands[0]


def test_checked_string_true_still_runs_mask_create(tmp_path, monkeypatch):
    reference = tmp_path / "relion" / "Refine3D" / "job001" / "run_class001.mrc"
    _write_mrc(reference, (4, 4, 4))
    monkeypatch.chdir(tmp_path)
    commands = []
    monkeypatch.setattr(warptools, "_run_warptools_command", lambda command: commands.append(command))

    warptools.create_mask({"mcore_refine_auto_mask": "true"})

    assert commands and "relion_mask_create" in commands[0]


def test_auto_mask_off_does_not_run_relion(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    commands = []
    monkeypatch.setattr(warptools, "_run_warptools_command", lambda command: commands.append(command))

    warptools.create_mask({"mcore_refine_auto_mask": False})
    warptools.create_mask({"mcore_refine_auto_mask": "false"})

    assert commands == []


def test_existing_species_still_receives_auto_mask(tmp_path, monkeypatch):
    _population(tmp_path)
    reference = tmp_path / "relion" / "Refine3D" / "job001" / "run_class001.mrc"
    _write_mrc(reference, (8, 8, 8))
    species_mask = tmp_path / "m" / "species" / "apo_guid" / "apo_mask.mrc"
    _write_mrc(species_mask, (8, 8, 8))
    monkeypatch.chdir(tmp_path)
    commands = []
    monkeypatch.setattr(warptools, "_run_warptools_command", lambda command: commands.append(command))
    monkeypatch.setattr(
        warptools,
        "_population_path",
        lambda parameters: "m/block.population",
    )

    parameters = {
        "data_set": "block",
        "mcore_refine_auto_mask": True,
        "mcore_refine_mask_threshold": 0.02,
        "mcore_skip_mtools_setup": True,
    }
    assert warptools._population_has_species("m/block.population")

    warptools.create_mask(parameters)
    # The runner is mocked, so materialize the mask relion_mask_create would write.
    _write_mrc(tmp_path / "m" / "mask.mrc", (8, 8, 8))
    warptools._apply_mcore_mask_to_species(parameters)

    assert commands and "relion_mask_create" in commands[0]
    text = (tmp_path / "m" / "species" / "apo_guid" / "apo.species").read_text(encoding="utf-8")
    assert 'Name="MaskUseManual" Value="True"' in text
    assert species_mask.is_file() and not species_mask.is_symlink()


def test_refinement_builds_mask_when_species_already_exist(tmp_path, monkeypatch):
    _population(tmp_path)
    monkeypatch.chdir(tmp_path)
    called = []
    monkeypatch.setattr(warptools, "_strip_inherited_mcore_versions", lambda: None)
    monkeypatch.setattr(warptools, "_clear_mcore_frealign_artifacts", lambda parameters: None)
    monkeypatch.setattr(warptools, "_population_path", lambda parameters: "m/block.population")
    monkeypatch.setattr(
        warptools,
        "create_mask",
        lambda parameters, required=True: called.append(("create_mask", required)),
    )
    monkeypatch.setattr(
        warptools,
        "_apply_mcore_mask_to_species",
        lambda parameters: called.append("apply"),
    )
    monkeypatch.setattr(warptools, "_sync_population_guids", lambda population: None)
    monkeypatch.setattr(warptools, "_copy_upstream_refinement_temp", lambda parameters: None)
    monkeypatch.setattr(
        warptools,
        "_materialize_refinement_temp_source_if_linked",
        lambda source_name: None,
    )
    monkeypatch.setattr(warptools, "_resolve_mcore_source_name", lambda parameters: "src")
    monkeypatch.setattr(warptools, "mcore_iterate", lambda parameters: called.append("iterate"))
    monkeypatch.setattr(warptools, "create_species", lambda parameters: called.append("species"))

    warptools.refinement(
        {
            "data_set": "block",
            "mcore_refine_auto_mask": True,
            "mcore_skip_mtools_setup": True,
        }
    )

    assert called == [("create_mask", False), "apply", "iterate"]


def test_mismatched_species_mask_is_left_in_place(tmp_path, monkeypatch):
    _population(tmp_path)
    monkeypatch.chdir(tmp_path)
    _write_mrc("m/mask.mrc", (8, 8, 8))
    species_mask = tmp_path / "m" / "species" / "apo_guid" / "apo_mask.mrc"
    _write_mrc(species_mask, (16, 16, 16))
    original = species_mask.read_bytes()
    monkeypatch.setattr(
        warptools,
        "_population_path",
        lambda parameters: "m/block.population",
    )

    warptools._apply_mcore_mask_to_species({"data_set": "block"})

    assert species_mask.read_bytes() == original
    text = (tmp_path / "m" / "species" / "apo_guid" / "apo.species").read_text(encoding="utf-8")
    assert 'Value="False"' in text


def test_mcore_resource_options_use_current_cli():
    options = warptools._mcore_resource_options({
        "mcore_resources_port": 14300,
        "mcore_resources_devicelist": "0",
        "mcore_resources_perdevice_refine": 1,
        "mcore_resources_perdevice_postprocess": 1,
    })
    assert "--perdevice 1" in options
    assert "--perdevice_refine" not in options
    assert "--perdevice_postprocess" not in options
    assert "--external_provisioner" not in options

    with_workers = warptools._mcore_resource_options({
        "mcore_resources_devicelist": "0",
        "mcore_resources_perdevice_refine": 1,
        "mcore_resources_workers_refine": "worker:14301",
    })
    assert "--external_provisioner" in with_workers
    assert "--workers_refine" not in with_workers
