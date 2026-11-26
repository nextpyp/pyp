"""Prompt selection, input preparation, shell arguments, and error handling.
Exercise Fulltilt input preparation and command execution without model weights.
"""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from pyp.detect.tomo import core


class InferenceReady(Exception):
    """Stop at the external inference boundary after inputs have been prepared."""


@pytest.fixture
def picking_case(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    project = tmp_path / "project"
    (project / "train").mkdir(parents=True)
    installation = tmp_path / "installation"
    fulltilt = installation / "external/fulltilt"
    (fulltilt / "configs").mkdir(parents=True)
    (fulltilt / "weights").mkdir()
    (fulltilt / "configs/cfg_cryo.py").write_text("")
    monkeypatch.setenv("PYP_DIR", str(installation))

    case = SimpleNamespace(
        name="TS_01",
        project=project,
        fulltilt=fulltilt,
        angles=np.array([-30.0, 0.0, 30.0]),
        images={"TS_01_bin.ali": np.arange(12).reshape(3, 2, 2)},
        dimensions={"TS_01.rec": [480, 256, 464]},
        sources={},
        parameters={
            "micromon_block": "tomo-fulltilt-eval",
            "data_mode": "tomo",
            "data_bin": 1,
            "scope_pixel": 1.7,
            "tomo_vir_method": "none",
            "tomo_vir_rad": 0,
            "tomo_vir_binn": 1,
            "tomo_srf_detect_method": "none",
            "tomo_spk_method": "none",
            "tomo_spk_rad": 80,
            "tomo_spk_rand": False,
            "tomo_pick_method": "pyp-eval",
            "tomo_pick_rad": 80,
            "tomo_rec_binning": 8,
            "detect_fulltilt_num_queries": 900,
            "detect_fulltilt_nms_threshold": 0.2,
            "detect_fulltilt_confidence_score_threshold": 0.1,
            "detect_fulltilt_use_gpu": False,
        },
    )
    np.savetxt("TS_01.tlt", case.angles)
    monkeypatch.setattr(core.mrc, "read", lambda path: case.images[str(path)])
    monkeypatch.setattr(core, "get_image_dimensions", lambda path: case.dimensions[str(path)])
    monkeypatch.setattr(
        core, "_load_tilt_angles_and_excludes_for_series",
        lambda name, project_path: case.sources[name],
    )
    case.infer = Mock(side_effect=InferenceReady)
    monkeypatch.setattr(core.local_run, "stream_shell_command", case.infer)

    def run():
        return core.detect_and_extract_particles(
            case.name, case.parameters, str(project), str(project),
            8, 3838, 3710, "", case.angles, "EXCLUDELIST2 2", [],
        )

    def prepare():
        with pytest.raises(InferenceReady):
            run()

    def add_prompt(name, coordinates):
        np.save(project / "train" / f"{name}_prompts.npy", coordinates)

    case.run = run
    case.prepare = prepare
    case.add_prompt = add_prompt
    return case


def test_own_prompt_takes_priority_and_keeps_filtered_angles_aligned(picking_case):
    case = picking_case
    own_prompt = [[200, 200, 128]]
    case.add_prompt("TS_00", [[10, 20, 30]])
    case.add_prompt(case.name, own_prompt)
    case.prepare()

    np.testing.assert_array_equal(np.load("prompts.npy"), own_prompt)
    np.testing.assert_array_equal(np.load("TS_01_prompts.npy"), own_prompt)
    assert Path("TS_00_prompts.npy").is_file()
    np.testing.assert_array_equal(
        np.load("TS_01_tiltseries.npy"), case.images["TS_01_bin.ali"][[0, 2]],
    )
    np.testing.assert_array_equal(np.loadtxt("TS_01_fulltilt.tlt"), [-30, 30])
    np.testing.assert_array_equal(np.loadtxt("TS_01.tlt"), case.angles)


@pytest.mark.parametrize("discovery_order", [("TS_03", "TS_02"), ("TS_02", "TS_03")])
def test_cross_instance_prompt_selection_is_deterministic(
    picking_case, monkeypatch, discovery_order
):
    case = picking_case
    for index, name in enumerate(("TS_02", "TS_03")):
        case.add_prompt(name, [[100 + index, 200, 80]])
        case.images[str(case.project / "mrc" / f"{name}_bin.ali")] = (
            np.arange(24).reshape(4, 2, 3) + index
        )
        case.dimensions[str(case.project / "mrc" / f"{name}.rec")] = [600 + index, 192, 400]
        case.sources[name] = (np.array([-20.0, 0.0, 20.0, 40.0]), [1])
    source_files = list((case.project / "train").glob("*_prompts.npy"))
    original_contents = {path: path.read_bytes() for path in source_files}

    glob = core.glob.glob

    def discover(pattern):
        if pattern == "*_prompts.npy":
            return [f"{name}_prompts.npy" for name in discovery_order]
        return glob(pattern)

    monkeypatch.setattr(core.glob, "glob", discover)
    case.prepare()

    np.testing.assert_array_equal(np.load("prompts.npy"), [[100, 200, 80]])
    np.testing.assert_array_equal(np.load("prompts_dimensions.npy"), [600, 192, 400])
    np.testing.assert_array_equal(
        np.load("prompts_tiltseries.npy"), np.arange(24).reshape(4, 2, 3)[[0, 2, 3]],
    )
    np.testing.assert_array_equal(np.loadtxt("prompts_fulltilt.tlt"), [-20, 20, 40])
    assert not Path("TS_01_prompts.npy").exists()
    assert Path("TS_03_prompts.npy").is_file()
    # Copying/renaming a task's prompt must not modify the shared training files.
    assert {path: path.read_bytes() for path in source_files} == original_contents


@pytest.mark.parametrize("use_gpu", [False, True])
def test_shell_command_preserves_model_paths_and_device(picking_case, use_gpu):
    case = picking_case
    case.add_prompt(case.name, [[200, 200, 128]])
    case.parameters["detect_fulltilt_use_gpu"] = use_gpu
    model_dir = case.project / "models with spaces"
    model_dir.mkdir()
    checkpoint = model_dir / "user's weights.pth"
    config = model_dir / "user's config.py"
    checkpoint.touch()
    config.touch()
    case.parameters.update(detect_fulltilt_ref=str(checkpoint), detect_fulltilt_config=str(config))

    # Execute the real shell command with an argument recorder in the Fulltilt
    # environment's bin directory. No Fulltilt model or GPU is launched.
    python = case.fulltilt / ".pixi/envs/default/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open('fulltilt_args.json', 'w') as output:\n"
        "    json.dump({'argv': sys.argv[1:], 'pythonpath': os.environ['PYTHONPATH']}, output)\n"
    )
    python.chmod(0o755)

    def invoke(command):
        subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        raise InferenceReady

    case.infer.side_effect = invoke
    case.prepare()
    invocation = json.loads(Path("fulltilt_args.json").read_text())
    argv = invocation["argv"]
    assert Path(argv[0]).name == "atfulltilt.py"
    options = dict(zip(argv[1::2], argv[2::2]))
    assert options == {
        "--name": "TS_01",
        "--dimensions": "480,256,464",
        "--diameter": "11",
        "--num_queries": "900",
        "--nms_threshold": "0.2",
        "--confidence_score_threshold": "0.1",
        "--checkpoint_path": str(checkpoint),
        "--config_file": str(config),
        **({} if use_gpu else {"--device": "cpu"}),
    }
    assert invocation["pythonpath"].split(":")[0] == str(case.fulltilt)


def test_own_upstream_particles_become_binned_flipped_prompts(picking_case):
    case = picking_case
    # unbinned website coordinates (x, y, z=depth, r); binning is 8, binned depth is 256
    np.savetxt("TS_01.next", [[1600, 800, 400, 300], [800, 1600, 1200, 300]])
    case.prepare()

    np.testing.assert_array_equal(np.load("prompts.npy"), [[200, 100, 206], [100, 200, 106]])
    assert Path("TS_01_prompts.npy").is_file()


def test_other_series_upstream_particles_used_for_cross_instance(picking_case):
    case = picking_case
    (case.project / "next").mkdir()
    (case.project / "mrc").mkdir()
    np.savetxt(case.project / "next" / "TS_02.next", [[1600, 800, 400, 300]])
    (case.project / "next" / "TS_00.next").write_text("")  # no particles: skipped
    np.savetxt(case.project / "next" / "virion_thresholds.next", [[0, 0, 1]])
    (case.project / "mrc" / "TS_02.rec").write_text("")
    case.images[str(case.project / "mrc" / "TS_02_bin.ali")] = np.arange(12).reshape(3, 2, 2)
    case.dimensions[str(case.project / "mrc" / "TS_02.rec")] = [480, 192, 464]
    case.sources["TS_02"] = (case.angles, [])
    case.prepare()

    np.testing.assert_array_equal(np.load("prompts.npy"), [[200, 100, 142]])
    np.testing.assert_array_equal(np.load("prompts_dimensions.npy"), [480, 192, 464])


def test_train_prompts_take_priority_over_upstream_particles(picking_case):
    case = picking_case
    case.add_prompt(case.name, [[200, 200, 128]])
    np.savetxt("TS_01.next", [[1600, 800, 400, 300]])
    case.prepare()

    np.testing.assert_array_equal(np.load("prompts.npy"), [[200, 200, 128]])


def test_missing_prompts_raise_file_not_found(picking_case):
    case = picking_case
    with pytest.raises(FileNotFoundError, match="No Fulltilt prompt files.*TS_01"):
        case.run()
    case.infer.assert_not_called()


@pytest.mark.parametrize(
    "parameter, message",
    [("detect_fulltilt_ref", "Trained model not found"),
     ("detect_fulltilt_config", "Model configuration not found")],
)
def test_missing_model_inputs_raise_file_not_found(picking_case, parameter, message):
    case = picking_case
    case.add_prompt(case.name, [[200, 200, 128]])
    missing_path = str(case.project / "missing model input")
    case.parameters[parameter] = missing_path
    with pytest.raises(FileNotFoundError, match=message) as error:
        case.run()
    assert missing_path in str(error.value)
    case.infer.assert_not_called()


def test_missing_coordinate_output_raises_runtime_error(picking_case):
    case = picking_case
    case.add_prompt(case.name, [[200, 200, 128]])
    case.infer.side_effect = None
    with pytest.raises(RuntimeError, match="expected coordinate file: TS_01_coordinates.npy"):
        case.run()
    case.infer.assert_called_once()
