"""Cropped MRC maps keep the voxel size in the header."""

import numpy as np
import pytest

from pyp.inout.image import mrc


def _assert_voxels(header, voxels):
    for axis, voxel in zip("xyz", voxels):
        assert header[f"{axis}len"] / header[f"m{axis}"] == pytest.approx(voxel)


def test_cropped_map_header_keeps_isotropic_voxel_size(tmp_path):
    cropped = np.zeros((8, 8, 8), dtype=np.float32)[1:-1, 1:-1, 1:-1]
    path = tmp_path / "crop.mrc"

    mrc.write(cropped, path, header=mrc.voxel_size_header(cropped.shape, 2.7))

    header = mrc.readHeaderFromFile(path)
    assert (header["nx"], header["ny"], header["nz"]) == (6, 6, 6)
    _assert_voxels(header, (2.7, 2.7, 2.7))


def test_cropped_map_header_keeps_anisotropic_voxel_size(tmp_path):
    cropped = np.zeros((10, 8, 6), dtype=np.float32)[1:-1, 1:-1, 1:-1]
    path = tmp_path / "crop.mrc"
    voxels = (1.2, 2.4, 3.6)

    mrc.write(cropped, path, header=mrc.voxel_size_header(cropped.shape, voxels))

    header = mrc.readHeaderFromFile(path)
    assert (header["nx"], header["ny"], header["nz"]) == (4, 6, 8)
    _assert_voxels(header, voxels)
