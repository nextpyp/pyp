"""Issue 176: turning on a Relion block's GPU switch must make its Slurm job ask for a GPU
whatever cluster template is chosen; the templates route such a job to a GPU partition."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.streampyp import jobs
from pyp.streampyp.web import Web
from pyp.system.utils import relion_wants_gpu


def _gres(monkeypatch, use_gpu, gres, web=True):
    monkeypatch.setattr(Web, "exists", web)
    return jobs.get_gres_option(use_gpu, gres)


def test_gpu_switch_requests_one_gpu(monkeypatch):
    assert _gres(monkeypatch, True, "") == "gpu:1"
    assert _gres(monkeypatch, True, "", web=False) == "--gres=gpu:1"


def test_gpu_switch_keeps_the_users_gres(monkeypatch):
    assert _gres(monkeypatch, True, "shrd=64") == "gpu:1,shrd=64"
    # a GPU already named in Relion, Gres is not doubled
    assert _gres(monkeypatch, True, "gpu:A6000:2") == "gpu:A6000:2"


def test_no_gpu_no_gres(monkeypatch):
    assert _gres(monkeypatch, False, "") == ""


def test_relion_blocks_read_their_own_gpu_switch():
    assert relion_wants_gpu({"micromon_block": "spr_relion_refine", "relion_gui_compute_gpu": True})
    assert not relion_wants_gpu({"micromon_block": "spr_relion_refine", "relion_gui_compute_gpu": False})
    # the Relion 3D initial reference of V24
    assert relion_wants_gpu({"micromon_block": "tomo_initial_refine_relion", "relion_initial_compute_gpu": True})
