import os
import shlex
import struct
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pyp.detect  # noqa: F401  (break the warptools <-> refine circular import)
from pyp.postprocess import warptools


def _write_map_header(path, box=64, pixel=8.4):
    header = bytearray(1024)
    struct.pack_into("<4i", header, 0, box, box, box, 2)
    struct.pack_into("<3i", header, 28, box, box, box)
    struct.pack_into("<3f", header, 40, box * pixel, box * pixel, box * pixel)
    header[208:212] = b"MAP "
    header[212:216] = b"\x44\x44\x00\x00"
    path.write_bytes(bytes(header) + b"\x00" * (box ** 3 * 4))


def _noise2map_args(tmp_path, monkeypatch, tomogram=False, header_pixel=None, **overrides):
    """Run warptools_noise2map with Warp/M and IMOD stubbed out; return Noise2Map's arguments.

    Without header_pixel the half map has no readable header, so the pixel comes from the parameters.
    """
    monkeypatch.chdir(tmp_path)
    half1 = tmp_path / "map_half1.mrc"
    if header_pixel is None:
        half1.write_bytes(b"")
    else:
        _write_map_header(half1, pixel=header_pixel)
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


def test_fallback_includes_data_bin(tmp_path, monkeypatch):
    # super-resolution: 1.05 A x data_bin 2 x extract_bin 2 = 4.2 A, so it flattens at 4.2 A
    args = _noise2map_args(tmp_path, monkeypatch, scope_pixel=1.05, data_bin=2, extract_bin=2)
    assert float(_value(args, "--angpix")) == pytest.approx(4.2)
    assert "--dont_flatten_spectrum" not in args


def test_fallback_data_bin_reaches_coarse_threshold(tmp_path, monkeypatch):
    # 1.3 x 2 x 2 = 5.2 A: coarse only once data_bin is counted
    args = _noise2map_args(tmp_path, monkeypatch, scope_pixel=1.3, data_bin=2, extract_bin=2)
    assert float(_value(args, "--angpix")) == pytest.approx(5.2)
    assert "--dont_flatten_spectrum" in args


def test_header_pixel_wins_over_parameters(tmp_path, monkeypatch):
    # B249's map header says 8.4 A; the parameters here would say 2.1 A
    args = _noise2map_args(tmp_path, monkeypatch, header_pixel=8.4, extract_bin=1)
    assert float(_value(args, "--angpix")) == pytest.approx(8.4, abs=1e-4)
    assert "--dont_flatten_spectrum" in args


def test_header_pixel_fine_flattens(tmp_path, monkeypatch):
    # the parameters would say 8.4 A (coarse); the header says 3.0 A, so it flattens
    args = _noise2map_args(tmp_path, monkeypatch, header_pixel=3.0, extract_bin=4)
    assert float(_value(args, "--angpix")) == pytest.approx(3.0, abs=1e-4)
    assert "--dont_flatten_spectrum" not in args
    assert "--overflatten_factor" in args


def test_header_pixel_used_for_lowpass(tmp_path, monkeypatch):
    # flattening off and a low-pass: --angpix still comes from the header (super-resolution case)
    args = _noise2map_args(
        tmp_path, monkeypatch, header_pixel=2.1, scope_pixel=1.05, data_bin=2, extract_bin=1,
        reconstruct_denoise_flatten_spectrum=False, reconstruct_denoise_lowpass=12.0,
    )
    assert float(_value(args, "--angpix")) == pytest.approx(2.1, abs=1e-4)
    assert args.count("--lowpass") == 1
