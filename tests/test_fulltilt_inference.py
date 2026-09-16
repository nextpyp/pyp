"""Inference branching, dimensions, angle loading, and CLI behavior using mocked inference.
Check Fulltilt source/target geometry without loading model weights or a GPU.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture
def fulltilt_wrapper(monkeypatch):
    prediction = (np.array([[1.0, 2.0, 3.0]]), [], [], [])
    inference = SimpleNamespace(
        init_model=Mock(return_value=(object(), object(), None)),
        pipeline=Mock(return_value=prediction),
        pipeline_get_prototypes=Mock(return_value=object()),
        pipeline_inference_with_prototypes=Mock(return_value=prediction),
    )
    package = ModuleType("fulltilt")
    util = ModuleType("fulltilt.util")
    util.inference = inference
    package.util = util
    monkeypatch.setitem(sys.modules, "fulltilt", package)
    monkeypatch.setitem(sys.modules, "fulltilt.util", util)

    path = Path(__file__).resolve().parents[1] / "src/pyp/detect/tomo/atfulltilt.py"
    spec = importlib.util.spec_from_file_location("atfulltilt_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, inference


@pytest.mark.parametrize("same_instance", [True, False])
def test_inference_uses_each_tomograms_geometry(
    tmp_path, monkeypatch, fulltilt_wrapper, same_instance
):
    monkeypatch.chdir(tmp_path)
    wrapper, inference = fulltilt_wrapper
    prompts = np.array([[1.0, 2.0, 3.0]])
    np.save("prompts.npy", prompts)
    np.save("TS_01_tiltseries.npy", np.arange(3 * 5 * 6).reshape(3, 5, 6))
    np.savetxt("TS_01_fulltilt.tlt", [-30, 0, 30])

    if same_instance:
        np.save("TS_01_prompts.npy", prompts)
    else:
        # Source and target differ in all dimensions and tilt count.
        np.save("prompts_dimensions.npy", [8, 7, 9])  # nx, depth, height
        np.save("prompts_tiltseries.npy", np.arange(2 * 9 * 8).reshape(2, 9, 8))
        np.savetxt("prompts_fulltilt.tlt", [-20, 20])

    coordinates = wrapper.fulltilt_predict(
        name="TS_01",
        dimensions=np.array([6, 40, 5]),
        diameter=2,
        num_queries=10,
        nms_threshold=0.2,
        confidence_score_threshold=0.1,
        device="cpu",
    )

    # Output z must be flipped using target depth, even for cross-instance picking.
    np.testing.assert_array_equal(coordinates, [[1, 2, 37]])
    if same_instance:
        inference.pipeline_get_prototypes.assert_not_called()
        inference.pipeline_inference_with_prototypes.assert_not_called()
        target_call = inference.pipeline.call_args.kwargs
        np.testing.assert_array_equal(target_call["prompts_xyz"], prompts)
    else:
        inference.pipeline.assert_not_called()
        source_call = inference.pipeline_get_prototypes.call_args.kwargs
        assert source_call["tomogram_whd"] == (8, 9, 7)
        assert source_call["tiltseries"].shape == (2, 9, 8)
        assert source_call["thetas"] == [-20, 20]
        np.testing.assert_array_equal(source_call["prompts_xyz"], prompts)
        target_call = inference.pipeline_inference_with_prototypes.call_args.kwargs
        assert target_call["prototypes_dict"] is inference.pipeline_get_prototypes.return_value

    assert target_call["tomogram_whd"] == (6, 5, 40)
    assert target_call["tiltseries"].shape == (3, 5, 6)
    assert target_call["thetas"] == [-30, 0, 30]


@pytest.mark.parametrize("angles", [[12.5], [-30.0, 0.0, 30.0]])
@pytest.mark.parametrize("prepared_angles_exist", [True, False])
def test_angle_file_priority_and_fallback_message(
    tmp_path, fulltilt_wrapper, capsys, angles, prepared_angles_exist
):
    wrapper, _ = fulltilt_wrapper
    stem = tmp_path / "TS_01"
    # Deliberately disagree so reading the wrong file cannot pass unnoticed.
    np.savetxt(f"{stem}.tlt", [99.0] if prepared_angles_exist else angles)
    if prepared_angles_exist:
        np.savetxt(f"{stem}_fulltilt.tlt", angles)

    loaded = wrapper.load_fulltilt_angles(stem)
    assert isinstance(loaded, list)
    assert all(isinstance(angle, float) for angle in loaded)
    assert loaded == angles
    output = capsys.readouterr().out
    if prepared_angles_exist:
        assert output == ""
    else:
        assert f"{stem}_fulltilt.tlt" in output
        assert f"falling back to {stem}.tlt" in output


def test_missing_angle_files_raise_file_not_found(tmp_path, fulltilt_wrapper):
    wrapper, _ = fulltilt_wrapper
    with pytest.raises(FileNotFoundError, match="TS_01.tlt"):
        wrapper.load_fulltilt_angles(tmp_path / "TS_01")


def test_cli_passes_options_and_saves_coordinates(tmp_path, monkeypatch, fulltilt_wrapper):
    monkeypatch.chdir(tmp_path)
    wrapper, _ = fulltilt_wrapper
    coordinates = np.array([[1.0, 2.0, 3.0]])
    predict = Mock(return_value=coordinates)
    monkeypatch.setattr(wrapper, "fulltilt_predict", predict)
    monkeypatch.setattr(sys, "argv", [
        "atfulltilt.py", "--name", "TS_01", "--dimensions", "480,256,464",
        "--diameter", "11", "--num_queries", "900", "--nms_threshold", "0.2",
        "--confidence_score_threshold", "0.1", "--device", "cpu",
        "--checkpoint_path", "custom weights.pth", "--config_file", "custom config.py",
    ])
    wrapper.main()

    predict.assert_called_once()
    args = predict.call_args.args
    assert args[0] == "TS_01"
    np.testing.assert_array_equal(args[1], [480, 256, 464])
    assert args[2:] == (11.0, 900, 0.2, 0.1, "cpu", "custom weights.pth", "custom config.py")
    np.testing.assert_array_equal(np.load("TS_01_coordinates.npy"), coordinates)
