import os
import shlex
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pyp.detect  # noqa: F401  (break the warptools <-> refine circular import)
from pyp.postprocess import warptools


def _noise2map_args(tmp_path, monkeypatch, tomogram=False, **overrides):
    """Run warptools_noise2map with Warp/M and IMOD stubbed out; return Noise2Map's arguments."""
    monkeypatch.chdir(tmp_path)
    half1 = tmp_path / "map_half1.mrc"
    half1.write_bytes(b"")
    (tmp_path / "denoised").mkdir()
    (tmp_path / "denoised" / "map_half1.mrc").write_bytes(b"")

    commands = []
    monkeypatch.setattr(warptools, "_run_warptools_command", lambda command, observer=None: commands.append(command))
    monkeypatch.setattr(warptools.local_run, "run_shell_command", lambda *args, **kwargs: None)

    parameters = {
        "scope_pixel": 2.1,
        "extract_bin": 1,
        "reconstruct_denoise_flatten_spectrum": True,
        "reconstruct_denoise_overflatten_factor": 1.0,
        "reconstruct_denoise_lowpass": -1,
        "reconstruct_denoise_window": 64,
        "tomo_denoise_lowpass": -1,
    }
    parameters.update(overrides)
    warptools.warptools_noise2map(str(half1), parameters, tomogram=tomogram)

    assert len(commands) == 1
    args = shlex.split(commands[0].split("Noise2Map", 1)[1])
    return args


def _value(args, flag):
    return args[args.index(flag) + 1]


def test_fine_pixel_flattens(tmp_path, monkeypatch):
    args = _noise2map_args(tmp_path, monkeypatch, extract_bin=2)  # 4.2 A
    assert "--dont_flatten_spectrum" not in args
    assert float(_value(args, "--angpix")) == pytest.approx(4.2)
    assert float(_value(args, "--overflatten_factor")) == 1.0


def test_coarse_pixel_skips_flattening(tmp_path, monkeypatch):
    # B249 (issue 140): 2.1 A x bin 4 = 8.4 A crashed Noise2Map's 10 A shell lookup
    args = _noise2map_args(tmp_path, monkeypatch, extract_bin=4)
    assert "--dont_flatten_spectrum" in args
    assert "--overflatten_factor" not in args
    assert float(_value(args, "--angpix")) == pytest.approx(8.4)


def test_exactly_five_angstrom_skips_flattening(tmp_path, monkeypatch):
    # (int)(5 * 2 / 10 * n) == n is already one past the end
    args = _noise2map_args(tmp_path, monkeypatch, scope_pixel=1.25, extract_bin=4)
    assert "--dont_flatten_spectrum" in args


def test_flattening_off(tmp_path, monkeypatch):
    args = _noise2map_args(tmp_path, monkeypatch, reconstruct_denoise_flatten_spectrum=False)
    assert "--dont_flatten_spectrum" in args
    assert "--overflatten_factor" not in args
    assert float(_value(args, "--angpix")) == pytest.approx(2.1)


@pytest.mark.parametrize("lowpass, expected", [(-1, 0), (0, 0), (12.0, 1)])
def test_lowpass_given_once(tmp_path, monkeypatch, lowpass, expected):
    args = _noise2map_args(tmp_path, monkeypatch, reconstruct_denoise_lowpass=lowpass)
    assert args.count("--lowpass") == expected
    if expected:
        assert float(_value(args, "--lowpass")) == 12.0


def test_tomogram_unchanged(tmp_path, monkeypatch):
    args = _noise2map_args(tmp_path, monkeypatch, tomogram=True, tomo_denoise_lowpass=20.0)
    assert args.count("--dont_flatten_spectrum") == 1
    assert "--angpix" not in args
    assert args.count("--lowpass") == 1
