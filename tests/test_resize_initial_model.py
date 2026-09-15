"""Integration test for resizing an initial model with IMOD."""

import logging
from pathlib import Path

import numpy as np
import pytest

from pyp.inout.image import mrc
from pyp.preprocess.core import resize_initial_model
from pyp.system.utils import get_imod_path


IMOD_BIN = Path(get_imod_path()) / 'bin'


@pytest.mark.skipif(
    not all(
        (IMOD_BIN / program).is_file()
        for program in ('matchvol', 'mtffilter', 'alterheader')
    ),
    reason='requires IMOD matchvol, mtffilter, and alterheader',
)
def test_resize_initial_model_updates_output_pixel_size(tmp_path, caplog):
    source = tmp_path / 'source.mrc'
    resized = tmp_path / 'resized.mrc'

    # Bin an 8^3 model sampled at 4 A/pixel by two. The 32 A field of view
    # stays constant, so the resulting 4^3 model must be sampled at 8 A/pixel.
    mrc.write(
        np.zeros((8, 8, 8), dtype=np.float32),
        source,
        header={'xlen': 32.0, 'ylen': 32.0, 'zlen': 32.0},
    )
    with caplog.at_level(logging.INFO, logger='pyp_logger'):
        resize_initial_model(
            {
                'scope_pixel': 4.0,
                'data_bin': 2,
                'extract_bin': 1,
                'extract_box': 4,
            },
            str(source),
            str(resized),
        )

    header = mrc.readHeaderFromFile(resized)
    assert (header['nx'], header['ny'], header['nz']) == (4, 4, 4)
    assert header['xlen'] / header['nx'] == pytest.approx(8.0)
    assert header['ylen'] / header['ny'] == pytest.approx(8.0)
    assert header['zlen'] / header['nz'] == pytest.approx(8.0)
    assert (
        f'Rescaling reference {resized} 2.00x to 8.00 A/pix'
        in caplog.messages
    )
