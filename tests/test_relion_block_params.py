import argparse
import os
import re
import sys

import toml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.relion import relion5
from pyp.streampyp.params import ParamsConfig, parse_params_from_str
from pyp.system.project_params import parse_from_groups


def _pyp_config_path():
    return os.path.join(os.path.dirname(__file__), "..", "config", "pyp_config.toml")


def test_parse_from_groups_keeps_file_value_130():
    groups = {
        "_help": "h",
        "relion_initial_optimize": {
            "_name": "Optimization",
            "_description": "opt",
            "particle_diameter": {
                "name": "Mask diameter",
                "description": "d",
                "type": "float",
                "default": 200,
            },
        },
    }
    my = {"relion_initial_optimize_particle_diameter": 130.0}
    parser = parse_from_groups(groups, my)
    ns = parser.parse_args([], namespace=argparse.Namespace(**my))
    assert ns.relion_initial_optimize_particle_diameter == 130.0


def test_initial_model_load_does_not_inject_other_diameter_keys():
    config = ParamsConfig.from_file(_pyp_config_path())
    params = parse_params_from_str(
        config,
        "\n".join(
            [
                'micromon_block = "tomo_initial_refine_relion"',
                "relion_initial_optimize_particle_diameter = 130.0",
                "",
            ]
        ),
    )
    assert params["relion_initial_optimize_particle_diameter"] == 130.0
    assert "relion_gui_optim_particle_diameter" not in params
    assert "relion_classify_optimize_particle_diameter" not in params


def test_class2d_and_refine_defaults_when_no_parent():
    class2d = {"micromon_block": "spr_class_refine"}
    refine = {"micromon_block": "tomo_relion_refine"}
    assert relion5.relion_schema_default(class2d, "--particle_diameter") == 100
    assert relion5.relion_schema_default(refine, "--particle_diameter") == 200


def test_initial_model_cli_contains_particle_diameter_130():
    params = {
        "micromon_block": "tomo-initial-refine-relion",
        "relion_initial_optimize_particle_diameter": 130.0,
        "relion_initial_optimize_iter": 200,
        "relion_initial_optimize_k": 1,
        "relion_initial_optimize_tau2_fudge": 4,
        "relion_initial_optimize_sym": "C1",
        "relion_initial_optimize_run_c1": True,
        "relion_initial_ctf_ctf": True,
        "relion_initial_optimize_flatten_solvent": True,
        "relion_initial_compute_pool": 3,
        "slurm_relion_j": 1,
    }
    schema = relion5.relion_flags_from_schema(params)
    assert "--particle_diameter 130" in schema
    assert "--particle_diameter 200" not in schema
    command = relion5._initial_refine_relion_command(params, spa=False)
    assert "--particle_diameter 130" in command
    assert "--particle_diameter 200" not in command
    assert "--grad" in command
    assert "--denovo_3dref" in command


def test_tomo_initial_model_cli_passes_form_symmetry():
    params = {
        "micromon_block": "tomo-initial-refine-relion",
        "relion_initial_optimize_particle_diameter": 130.0,
        "relion_initial_optimize_iter": 200,
        "relion_initial_optimize_k": 1,
        "relion_initial_optimize_tau2_fudge": 4,
        "relion_initial_optimize_sym": "D7",
        "relion_initial_optimize_run_c1": True,
        "relion_initial_ctf_ctf": True,
        "relion_initial_optimize_flatten_solvent": True,
        "relion_initial_compute_pool": 3,
        "slurm_relion_j": 1,
    }
    command = relion5._initial_refine_relion_command(params, spa=False)
    assert "--sym D7" in command


def test_inherit_unset_child_takes_parent_130(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / ".pyp_config.toml").write_text(
        'micromon_block = "tomo-initial-refine-relion"\n'
        "relion_initial_optimize_particle_diameter = 130.0\n"
    )
    monkeypatch.setattr(
        "pyp.system.project_params.iter_data_ancestor_roots",
        lambda *a, **k: [str(parent)],
    )
    child = {"micromon_block": "tomo-relion-class3d"}
    relion5.inherit_upstream_relion_gui_params(child)
    assert child["relion_gui_optim_particle_diameter"] == 130.0


def test_inherit_child_override_150_kept(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / ".pyp_config.toml").write_text(
        'micromon_block = "tomo-initial-refine-relion"\n'
        "relion_initial_optimize_particle_diameter = 130.0\n"
    )
    monkeypatch.setattr(
        "pyp.system.project_params.iter_data_ancestor_roots",
        lambda *a, **k: [str(parent)],
    )
    child = {
        "micromon_block": "tomo-relion-class3d",
        "relion_gui_optim_particle_diameter": 150.0,
    }
    relion5.inherit_upstream_relion_gui_params(child)
    assert child["relion_gui_optim_particle_diameter"] == 150.0


def test_inherit_skips_parent_schema_default(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / ".pyp_config.toml").write_text(
        'micromon_block = "tomo-initial-refine-relion"\n'
        "relion_initial_optimize_particle_diameter = 200\n"
    )
    monkeypatch.setattr(
        "pyp.system.project_params.iter_data_ancestor_roots",
        lambda *a, **k: [str(parent)],
    )
    child = {"micromon_block": "spr_class_refine"}
    relion5.inherit_upstream_relion_gui_params(child)
    assert "relion_classify_optimize_particle_diameter" not in child


def test_relion_block_tabs_unchanged():
    specs = toml.load(_pyp_config_path())
    blocks = specs["blocks"]
    assert blocks["spr_initial_refine_relion"]["tabs"] == [
        "relion_continue",
        "relion_initial_ctf",
        "relion_initial_optimize",
        "relion_initial_compute",
        "slurm",
    ]
    assert blocks["tomo_initial_refine_relion"]["tabs"] == [
        "relion_continue",
        "relion_initial_ctf",
        "relion_initial_optimize",
        "relion_initial_compute",
        "slurm",
    ]
    assert blocks["spr_relion_refine"]["tabs"] == [
        "relion_continue",
        "relion_gui_io",
        "relion_gui_ref",
        "relion_gui_ctf",
        "relion_gui_optim",
        "relion_gui_autosampling",
        "relion_gui_helix",
        "relion_gui_compute",
        "slurm",
    ]
    assert blocks["tomo_relion_refine"]["tabs"] == blocks["spr_relion_refine"]["tabs"]
    assert blocks["spr_relion_class3d"]["tabs"] == [
        "relion_continue",
        "relion_gui_io",
        "relion_gui_ref",
        "relion_gui_ctf",
        "relion_gui_optim",
        "relion_gui_sampling",
        "relion_gui_helix",
        "relion_gui_compute",
        "slurm",
    ]
    assert blocks["tomo_relion_class3d"]["tabs"] == blocks["spr_relion_class3d"]["tabs"]
    assert blocks["spr_class_refine"]["tabs"] == [
        "relion_continue",
        "relion_classify_ctf",
        "relion_classify_optimize",
        "relion_classify_sampling",
        "relion_classify_helix",
        "relion_gui_compute",
        "slurm",
    ]
    assert "helical_selection_by_dendrogram" not in specs["tabs"]["relion_classify_helix"]
    assert specs["tabs"]["select_filaments"]["enable"]["name"] == "Select filaments by dendrogram"
    continue_arg = specs["tabs"]["relion_continue"]["fn_cont"]
    assert continue_arg["copyToNewBlock"] is False
    assert continue_arg["input"]["type"] == "starfile"
    tabs = specs["tabs"]
    assert tabs["relion_classify_optimize"]["particle_diameter"]["default"] == 100
    assert tabs["relion_initial_optimize"]["particle_diameter"]["default"] == 200
    assert tabs["relion_gui_optim"]["particle_diameter"]["default"] == 200
    assert tabs["relion_initial_optimize"]["sigma_tilt"]["visible"] == [
        "tomo_initial_refine_relion"
    ]
    assert tabs["slurm"]["relion_j"]["visible"] == [
        "spr_relion_refine",
        "tomo_relion_refine",
        "spr_relion_class3d",
        "tomo_relion_class3d",
        "spr_relion_ctfrefine",
        "spr_relion_polish",
        "spr_class_refine",
    ]
    assert "spr_initial_refine_relion" not in tabs["slurm"]["relion_j"]["visible"]
    assert "tomo_initial_refine_relion" not in tabs["slurm"]["relion_j"]["visible"]
    assert tabs["relion_classify_optimize"]["blush"]["hidden"] is True
    initial_sampling = tabs["relion_gui_autosampling"]["healpix_order"]
    interval = tabs["relion_gui_sampling"]["healpix_order"]
    assert initial_sampling["type"] == "enum"
    assert initial_sampling["enum"] == interval["enum"]
    assert initial_sampling["default"] == "7_5"
    assert list(initial_sampling["enum"].values()) == [
        "0.1", "0.2", "0.5", "0.9", "1.8", "3.7", "7.5", "15", "30"
    ]


def _cli_flags(command):
    return set(re.findall(r"(--[A-Za-z0-9_]+)", command or ""))


def _refine_params(helix=False, local_search=False, **overrides):
    config = ParamsConfig.from_file(_pyp_config_path())
    lines = [
        'micromon_block = "spr_relion_refine"',
        f"relion_gui_helix_helix = {'true' if helix else 'false'}",
        f"relion_gui_helix_do_local_search_helical_symmetry = {'true' if local_search else 'false'}",
    ]
    params = parse_params_from_str(config, "\n".join(lines) + "\n")
    params.update(overrides)
    return params


def test_refine_schema_omits_helical_flags_when_helix_off():
    params = _refine_params(helix=False)
    schema = relion5.relion_flags_from_schema(params)
    flags = _cli_flags(schema)
    assert "--helix" not in flags
    assert not any(flag.startswith("--helical_") for flag in flags)


def test_refine_cli_omits_helical_flags_when_helix_off():
    params = _refine_params(helix=False)
    options = relion5._gui_auto_refine_options(params)
    flags = _cli_flags(options)
    assert "--helix" not in flags
    assert not any(flag.startswith("--helical_") for flag in flags)


def test_refine_cli_emits_helical_flags_when_helix_on():
    params = _refine_params(helix=True)
    options = relion5._gui_auto_refine_options(params)
    flags = _cli_flags(options)
    assert "--helix" in flags
    assert "--helical_nr_asu" in flags
    assert "--helical_twist_initial" in flags
    assert "--helical_rise_initial" in flags
    assert "--helical_z_percentage" in flags
    assert "--helical_keep_tilt_prior_fixed" in flags
    assert "--helical_symmetry_search" not in flags
    assert "--helical_twist_min" not in flags
    assert "--helical_rise_min" not in flags


def test_refine_cli_emits_symmetry_search_only_when_local_search_on():
    params = _refine_params(helix=True, local_search=True)
    options = relion5._gui_auto_refine_options(params)
    flags = _cli_flags(options)
    assert "--helix" in flags
    assert "--helical_symmetry_search" in flags
    assert "--helical_twist_min" in flags
    assert "--helical_rise_min" in flags


def test_refine_cli_omits_fast_subsets_even_when_set():
    params = _refine_params(
        relion_gui_optim_fast_subsets=True,
        relion_refine_computation_fast_subsets=True,
    )
    options = relion5._gui_auto_refine_options(params)
    flags = _cli_flags(options)
    assert "--auto_refine" in flags
    assert "--fast_subsets" not in flags


def test_refine_does_not_request_gpu_from_parent_initial_model():
    from pyp.system.utils import relion_wants_gpu

    assert relion_wants_gpu({
        "micromon_block": "spr_relion_refine",
        "relion_gui_compute_gpu": False,
        "relion_initial_compute_gpu": True,
    }) is False
    assert relion_wants_gpu({
        "micromon_block": "tomo_relion_refine",
        "relion_gui_compute_gpu": False,
        "relion_refine_computation_gpu": True,
        "relion_initial_compute_gpu": True,
    }) is False
    assert relion_wants_gpu({
        "micromon_block": "spr_relion_refine",
        "relion_gui_compute_gpu": True,
    }) is True
    assert relion_wants_gpu({
        "micromon_block": "spr_initial_refine_relion",
        "relion_initial_compute_gpu": True,
        "relion_gui_compute_gpu": False,
    }) is True
    assert relion_wants_gpu({
        "micromon_block": "spr_initial_refine_relion",
        "relion_initial_compute_gpu": False,
    }) is False


def test_inherit_skips_gpu_flag(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / ".pyp_config.toml").write_text(
        'micromon_block = "spr_initial_refine_relion"\n'
        "relion_initial_compute_gpu = true\n"
    )
    monkeypatch.setattr(
        "pyp.system.project_params.iter_data_ancestor_roots",
        lambda *a, **k: [str(parent)],
    )
    child = {"micromon_block": "spr_relion_refine"}
    relion5.inherit_upstream_relion_gui_params(child)
    assert "relion_gui_compute_gpu" not in child


def _install_relion_prefixes(monkeypatch, tmp_path):
    gpu = tmp_path / "gpu"
    cpu = tmp_path / "cpu"
    gpu.mkdir()
    cpu.mkdir()
    (gpu / "relion_refine").write_text("", encoding="utf-8")
    (cpu / "relion_refine").write_text("", encoding="utf-8")
    monkeypatch.setattr(relion5, "_RELION_GPU_BIN", str(gpu))
    monkeypatch.setattr(relion5, "_RELION_CPU_BIN", str(cpu))
    return gpu, cpu


def test_relion_path_follows_the_gpu_option(monkeypatch, tmp_path):
    gpu, cpu = _install_relion_prefixes(monkeypatch, tmp_path)
    assert relion5.get_relion_path({
        "micromon_block": "spr_relion_refine",
        "relion_gui_compute_gpu": True,
    }) == str(gpu)
    assert relion5.get_relion_path({
        "micromon_block": "spr_relion_refine",
        "relion_gui_compute_gpu": False,
    }) == str(cpu)
    assert relion5.get_relion_path({
        "micromon_block": "spr_initial_refine_relion",
        "relion_initial_compute_gpu": False,
        "relion_gui_compute_gpu": True,
    }) == str(cpu)


def test_relion_path_uses_gpu_build_for_amyloid_gpu(monkeypatch, tmp_path):
    gpu, _cpu = _install_relion_prefixes(monkeypatch, tmp_path)
    assert relion5.get_relion_path({
        "detect_method": "relion-amyloid",
        "detect_relion_find_amyloid_gpu": True,
    }) == str(gpu)


def test_relion_path_falls_back_when_the_preferred_build_is_missing(monkeypatch, tmp_path):
    gpu, cpu = _install_relion_prefixes(monkeypatch, tmp_path)
    (cpu / "relion_refine").unlink()
    assert relion5.get_relion_path({
        "micromon_block": "spr_relion_refine",
        "relion_gui_compute_gpu": False,
    }) == str(gpu)

    (gpu / "relion_refine").unlink()
    assert relion5.get_relion_path({
        "relion_gui_compute_gpu": False,
    }) == "/usr/local/bin"
