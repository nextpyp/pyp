"""Integration tests using real IMOD to verify particle metadata and coordinate conversion.
Fulltilt must preserve the raw image dimensions when preparing refinement input.
"""

import shlex
from pathlib import Path

import numpy as np
import pytest

from pyp.detect.tomo import core


@pytest.mark.parametrize("same_instance", [True, False])
def test_fulltilt_keeps_particles_across_raw_image(tmp_path, monkeypatch, same_instance):
    imod_bin = Path(core.get_imod_path()) / "bin"
    if not all(
        (imod_bin / tool).is_file()
        for tool in ("point2model", "imodtrans", "imodinfo", "xfinverse")
    ):
        pytest.skip("requires IMOD coordinate and alignment tools")

    monkeypatch.chdir(tmp_path)
    name = "TS_01"
    raw_dimensions = (3838, 3710)
    tomo_dimensions = (480, 256, 464)  # MRC storage order: X, Z, Y
    prompt_dimensions = (600, 192, 400)
    tilts = np.array([-30.0, 0.0, 30.0])
    coordinates = np.array([[200.0, y, 128.0] for y in (20.0, 200.0, 430.0)])
    np.savetxt(f"{name}.tlt", tilts)
    np.savetxt(f"{name}.xf", np.tile([1, 0, 0, 1, 0, 0], (len(tilts), 1)))

    # Replace only Fulltilt inference and its large inputs; run real coordinate
    # conversion and metadata extraction, including their boundary checks.
    project = tmp_path / "project"
    (project / "train").mkdir(parents=True)
    prompt_name = name if same_instance else "TS_02"
    np.save(project / "train" / f"{prompt_name}_prompts.npy", coordinates[:1])
    installation = tmp_path / "installation"
    fulltilt = installation / "external" / "fulltilt"
    (fulltilt / "configs").mkdir(parents=True)
    (fulltilt / "weights").mkdir()
    (fulltilt / "configs" / "cfg_cryo.py").write_text("")
    monkeypatch.setenv("PYP_DIR", str(installation))
    monkeypatch.setattr(core.mrc, "read", lambda _: np.zeros((len(tilts), 2, 2)))

    def image_dimensions(path):
        if str(path) == f"{name}.rec":
            return tomo_dimensions
        assert Path(path) == project / "mrc" / f"{prompt_name}.rec"
        return prompt_dimensions

    monkeypatch.setattr(core, "get_image_dimensions", image_dimensions)
    monkeypatch.setattr(
        core, "_load_tilt_angles_and_excludes_for_series", lambda *args: (tilts, [])
    )
    commands = []

    def infer(command):
        commands.append(command)
        np.save(f"{name}_coordinates.npy", coordinates)

    monkeypatch.setattr(core.local_run, "stream_shell_command", infer)
    extraction_dimensions = []
    extract = core.extract_spk_direct

    def extract_with_dimensions(parameters, name, x, y, *args, **kwargs):
        extraction_dimensions.append((x, y))
        return extract(parameters, name, x, y, *args, **kwargs)

    monkeypatch.setattr(core, "extract_spk_direct", extract_with_dimensions)
    parameters = {
        "micromon_block": "tomo-fulltilt-eval",
        "data_mode": "tomo",
        "data_bin": 1,
        "data_invert": True,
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
        "tomo_pick_normals": "none",
        "tomo_rec_binning": 8,
        "tomo_ext_size": 128,
        "tomo_ext_fmt": "none",
        "detect_fulltilt_num_queries": 900,
        "detect_fulltilt_nms_threshold": 0.2,
        "detect_fulltilt_confidence_score_threshold": 0.1,
        "detect_fulltilt_use_gpu": False,
    }
    _, spike_coordinates, _, _, _ = core.detect_and_extract_particles(
        name, parameters, str(project), str(project), 8, *raw_dimensions, "", tilts, "", []
    )

    np.testing.assert_allclose(spike_coordinates[:, :3], coordinates * 8)
    # diameter=int(160 / 1.7 / 8)=11 binned pixels, so radius=44 raw pixels.
    np.testing.assert_allclose(spike_coordinates[:, 3], [44, 44, 44])
    metadata = Path(f"{name}_vir0000.txt").read_text().splitlines()
    assert [Path(line.split()[-1]).name for line in metadata] == [
        f"{name}_spk{index:04d}.rec" for index in range(len(coordinates))
    ]
    assert extraction_dimensions == [raw_dimensions]
    assert len(commands) == 1
    command = shlex.split(commands[0])
    assert command[command.index("--dimensions") + 1] == "480,256,464"
    if not same_instance:
        np.testing.assert_array_equal(np.load("prompts_dimensions.npy"), prompt_dimensions)
