import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.inout.image import mrc

from pyp.detect.isonet_tools import build_command_options
from pyp.streampyp.params import ParamsConfig
from pyp.system.utils import _spr_amyloid_wants_gpu, needs_gpu


def _pyp_config_path():
    return os.path.join(os.path.dirname(__file__), "..", "config", "pyp_config.toml")


def test_one_slice_volume_is_marked_as_a_2d_image(tmp_path):
    path = tmp_path / "mic.mrc"
    mrc.write(np.zeros((4, 6), np.float32), str(path))
    with open(path, "r+b") as handle:
        handle.seek(88)
        handle.write((1).to_bytes(4, sys.byteorder))
    assert int(mrc.readHeaderFromFile(str(path))["ispg"]) == 1

    mrc.mark_as_single_image(str(path))

    header = mrc.readHeaderFromFile(str(path))
    assert int(header["ispg"]) == 0
    assert int(header["nz"]) == 1
    assert int(header["nx"]) == 6
    assert int(header["ny"]) == 4


def test_picking_block_has_amyloid_gpu_field():
    config = ParamsConfig.from_file(_pyp_config_path())
    arg = config.arg("detect2d_relion_find_amyloid_gpu")
    assert arg is not None
    assert arg.type() == "bool"
    assert arg.default_value() is False


def test_find_amyloid_emits_gpu_flag():
    parameters = {"detect_relion_find_amyloid_gpu": True}
    opts = build_command_options(
        parameters, "detect_relion_find_amyloid", [], ["gpu"], [], style="_"
    )
    assert "--gpu" in opts

    opts_off = build_command_options(
        {"detect_relion_find_amyloid_gpu": False},
        "detect_relion_find_amyloid",
        [],
        ["gpu"],
        [],
        style="_",
    )
    assert "--gpu" not in opts_off


def test_needs_gpu_for_spa_amyloid_picking():
    base = {
        "micromon_block": "sp-picking",
        "data_mode": "spr",
        "detect_method": "amyloid",
        "detect_relion_find_amyloid_gpu": True,
        "movie_force": False,
        "tomo_ali_force": False,
        "tomo_rec_force": False,
    }
    assert _spr_amyloid_wants_gpu(base) is True
    assert needs_gpu(base) is True

    cpu = dict(base, detect_relion_find_amyloid_gpu=False)
    assert _spr_amyloid_wants_gpu(cpu) is False
    assert needs_gpu(cpu) is False

    detect2d = {
        "micromon_block": "sp-picking",
        "data_mode": "spr",
        "detect2d_method": "amyloid",
        "detect2d_relion_find_amyloid_gpu": True,
        "detect_method": "amyloid",
        "movie_force": False,
        "tomo_ali_force": False,
        "tomo_rec_force": False,
    }
    assert needs_gpu(detect2d) is True
