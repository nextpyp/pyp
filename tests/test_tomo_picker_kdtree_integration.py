"""Opt-in equivalence test using a real tomogram and real IMOD commands.

From the repository root, in an environment with the project's dependencies:
    PYP_TEST_TOMOGRAM=/path/to/volume.rec IMOD_DIR=/opt/IMOD \
        python -m pytest tests/test_tomo_picker_kdtree_integration.py -v -rs

Unset PYP_TEST_TOMOGRAM skips the test. An invalid explicit path, missing IMOD,
or mismatched results fails it. IMOD_DIR defaults to /opt/IMOD, as in pyp.
Use a small tomogram: this runs both complete picking paths, including the slow
dense dilation. Particle and contamination dilation radii are 80 Angstroms;
pixel size comes from the MRC header and must be positive and isotropic.

The source is opened read-only and converted to a local float32 MRC (including
mode-12 input). All generated files stay in pytest's tmp_path. Picker is imported
through its normal package path and uses pyp's real MRC reader, timer and shell
command runner with real IMOD tools. All application modules are imported normally.
Outputs are compared exactly in the same environment.
"""

import hashlib
import os
import shlex
from pathlib import Path

import pytest


@pytest.fixture
def tomogram():
    value = os.environ.get('PYP_TEST_TOMOGRAM')
    if not value:
        pytest.skip('Set PYP_TEST_TOMOGRAM to run the real-tomogram integration test')
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        pytest.fail(f'PYP_TEST_TOMOGRAM is not a file: {path}')
    return path


def file_fingerprint(path):
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return stat.st_size, stat.st_mtime_ns, digest.hexdigest()


def test_real_tomogram_preserves_picker_outputs(tomogram, monkeypatch, tmp_path):
    # NOTE: Delay numerical imports until the opt-in fixture has checked the path.
    import mrcfile
    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'src'))
    from pyp.detect.tomo import picker
    from .tomo_picker_helpers import assert_traces_equal, observe_picker

    imod = Path(os.environ.get('IMOD_DIR', '/opt/IMOD')).expanduser().resolve()
    for tool in ('mtffilter', 'point2model', 'imodtrans'):
        executable = imod / 'bin' / tool
        if not executable.is_file() or not os.access(executable, os.X_OK):
            pytest.fail(f'Missing IMOD executable: {executable}; set IMOD_DIR')
    monkeypatch.setenv('IMOD_DIR', str(imod))
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    monkeypatch.setattr(picker, 'get_imod_path', lambda: shlex.quote(str(imod)))
    before = file_fingerprint(tomogram)

    try:
        staged = tmp_path / 'input.rec'
        with mrcfile.mmap(str(tomogram), mode='r') as source:
            assert source.data.ndim == 3, 'A 3D tomogram is required'
            pixel_sizes = np.array([source.voxel_size[axis] for axis in ('x', 'y', 'z')])
            assert np.isfinite(pixel_sizes).all() and (pixel_sizes > 0).all(), (
                'The MRC header must contain positive, finite pixel sizes'
            )
            # NOTE: assume isotropic pixels; the picker does not support anisotropic voxels.
            np.testing.assert_allclose(pixel_sizes, pixel_sizes[0], rtol=1e-5, atol=0)
            pixel_size = float(pixel_sizes[0])
            shape = source.data.shape
            with mrcfile.new(str(staged)) as output:
                output.set_data(np.asarray(source.data, dtype=np.float32))
                output.voxel_size = pixel_size

        # Use pyp's production reader and command runner. The input name is local
        # and fixed; quote the IMOD root for pyp's shell command construction.
        trace = observe_picker(picker, monkeypatch)
        results = []
        bandpass_hashes = []
        for use_kdtree in (False, True):
            directory = tmp_path / ('kdtree' if use_kdtree else 'dense')
            directory.mkdir()
            (directory / 'volume.rec').symlink_to(staged)
            monkeypatch.chdir(directory)
            trace.clear()
            mask = picker.pick(
                'volume',
                radius=80,
                pixelsize=pixel_size,
                auto_binning=1,
                contract_times=1,
                gaussian=False,
                stdtimes_cont=3.5,
                min_size=125,
                dilation=80,
                radius_times=3,
                inhibit=False,
                detection_width=shape[1] / 2,
                stdtimes_filt=0.5,
                remove_edge=False,
                show=False,
                use_kdtree=use_kdtree,
            )
            assert isinstance(mask, np.ndarray) and mask.dtype == np.bool_
            assert mask.shape == shape
            coordinates = (directory / 'boxs.txt').read_bytes()
            assert coordinates, 'Choose a tomogram that yields particles with an 80 A radius'
            for suffix in ('mod', 'spk'):
                assert (directory / f'volume.{suffix}').stat().st_size > 0
            # Compare FFT voxel bytes, not headers containing timestamps.
            with mrcfile.mmap('bp.mrc', mode='r') as bandpass:
                bandpass_hashes.append(hashlib.sha256(bandpass.data).hexdigest())
            results.append((mask, coordinates, list(trace)))

        assert bandpass_hashes[0] == bandpass_hashes[1], 'Bandpass inputs must match exactly'
        np.testing.assert_array_equal(results[0][0], results[1][0])
        assert results[0][1] == results[1][1]
        assert_traces_equal(results[0][2], results[1][2])
    finally:
        assert file_fingerprint(tomogram) == before, 'The source tomogram was modified'
