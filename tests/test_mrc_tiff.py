"""Single-frame TIFF must be converted to MRC before mrc.read()."""

import os
import struct
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from pyp.inout.image import mrc
from pyp.inout.image.core import is_mrc_like, stage_single_frame_average


def test_looks_like_tiff_detects_classic_magic():
    assert mrc.looks_like_tiff(b"II*\x00" + b"\x00" * 20)
    assert mrc.looks_like_tiff(b"MM\x00*" + b"\x00" * 20)
    assert not mrc.looks_like_tiff(b"\x00" * 24)


def test_parse_header_rejects_tiff_instead_of_unknown_mode():
    header = (b"II*\x00\x9a\x85_\x00\x80\x00@ \x08\x14\x0e\t" + b"\x00" * 1000)[:1024]
    with pytest.raises(ValueError, match="File is TIFF, not MRC"):
        mrc.parseHeader(header)


def test_is_mrc_like_by_extension():
    assert is_mrc_like("micrograph.mrc")
    assert is_mrc_like("stack.mrcs")
    assert is_mrc_like("volume.ccp4")
    assert not is_mrc_like("micrograph.tif")
    assert not is_mrc_like("micrograph.tiff")


def test_stage_single_frame_average_converts_tiff(tmp_path):
    src = tmp_path / "frame.tif"
    dest = tmp_path / "frame.avg"
    src.write_bytes(b"II*\x00")

    with patch("pyp.inout.image.core.convert_to_mrc") as convert, patch(
        "pyp.inout.image.core.get_image_mode", return_value=0
    ):
        stage_single_frame_average(str(src), str(dest))
        convert.assert_called_once_with(str(src), str(dest), mode=2)


def test_stage_single_frame_average_links_mrc(tmp_path):
    src = tmp_path / "frame.mrc"
    dest = tmp_path / "frame.avg"
    src.write_bytes(b"mrc")

    with patch("pyp.inout.image.core.convert_to_mrc") as convert, patch(
        "pyp.inout.image.core.get_image_mode", return_value=2
    ):
        stage_single_frame_average(str(src), str(dest))
        convert.assert_not_called()
        assert os.path.islink(dest)
        assert Path(dest).resolve() == src.resolve()


def test_stage_single_frame_average_converts_mode_12_mrc(tmp_path):
    src = tmp_path / "frame.mrc"
    dest = tmp_path / "frame.avg"
    src.write_bytes(b"mrc")

    with patch("pyp.inout.image.core.convert_to_mrc") as convert, patch(
        "pyp.inout.image.core.get_image_mode", return_value=12
    ):
        stage_single_frame_average(str(src), str(dest))
        convert.assert_called_once_with(str(src), str(dest), mode=2)


def _write_mode12_stack(path, values, nx, ny, nz):
    header = bytearray(1024)
    struct.pack_into("<4i", header, 0, nx, ny, nz, 12)
    path.write_bytes(bytes(header) + np.asarray(values, dtype=np.float16).tobytes())


def test_read_mode_12_float16_stack(tmp_path):
    nx = ny = 2
    nz = 2
    values = np.arange(1, nx * ny * nz + 1, dtype=np.float16)
    path = tmp_path / "particles.mrcs"
    _write_mode12_stack(path, values, nx, ny, nz)

    image = mrc.read(str(path))

    assert image.shape == (nz, ny, nx)
    assert image.dtype == np.float32
    np.testing.assert_allclose(image.reshape(-1), values.astype(np.float32))


def test_readframe_mode_12_float16(tmp_path):
    nx = ny = 2
    nz = 2
    values = np.arange(1, nx * ny * nz + 1, dtype=np.float16)
    path = tmp_path / "particles.mrcs"
    _write_mode12_stack(path, values, nx, ny, nz)

    frame = mrc.readframe(str(path), 1)

    assert frame.shape == (ny, nx)
    np.testing.assert_allclose(frame.reshape(-1), values.astype(np.float32)[nx * ny :])
