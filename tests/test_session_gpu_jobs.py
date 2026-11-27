"""A session job asks for a GPU according to the movies it will process, not ones already done."""

import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.stream.pyp_daemon import needs_gpu_job


def _parameters(**overrides):
    parameters = {
        "data_mode": "spr",
        "micromon_block": "",
        "movie_no_frames": False,
        "movie_ali": "motioncor",
        "movie_force": False,
        "tomo_ali_method": "imod_gold",
        "tomo_rec_method": "imod",
        "tomo_ali_force": False,
        "tomo_rec_force": False,
        "tomo_mem_use_gpu": False,
        "detect_method": "all",
        "tomo_vir_method": "none",
        "tomo_spk_method": "none",
        "tomo_pick_method": "none",
        "detect_nn3d_use_gpu_train": False,
        "detect_nn3d_use_gpu_eval": False,
    }
    parameters.update(overrides)
    return parameters


def _session(tmp_path, **items):
    """A session folder with a pkl per item, holding the given metadata keys."""
    (tmp_path / "pkl").mkdir()
    for name, keys in items.items():
        metadata = {"mode": "spr"}
        metadata.update({key: [] for key in keys})
        with open(tmp_path / "pkl" / f"{name}.pkl", "wb") as f:
            pickle.dump(metadata, f)
    return str(tmp_path)


def test_first_movies_of_a_session_need_a_gpu(tmp_path):
    session = _session(tmp_path)
    assert needs_gpu_job(_parameters(), session, ["movie_1"])


def test_new_movie_needs_a_gpu_after_others_finished(tmp_path):
    # the fourth movie of a session used to go to a CPU node once the first was done
    session = _session(tmp_path, movie_1=["drift", "ctf"], movie_2=["drift"])
    assert needs_gpu_job(_parameters(), session, ["movie_3"])


def test_aligned_movie_needs_no_gpu_again(tmp_path):
    session = _session(tmp_path, movie_1=["drift", "ctf"])
    assert not needs_gpu_job(_parameters(), session, ["movie_1"])


def test_restart_needs_a_gpu_when_any_movie_lost_its_alignment(tmp_path):
    session = _session(tmp_path, movie_1=["drift"], movie_2=["ctf"])
    assert needs_gpu_job(_parameters(), session, ["movie_1", "movie_2"])
    assert not needs_gpu_job(_parameters(), session, ["movie_1"])


def test_no_gpu_without_a_gpu_program(tmp_path):
    session = _session(tmp_path, movie_1=[])
    parameters = _parameters(movie_ali="unblur")
    assert not needs_gpu_job(parameters, session, ["movie_1", "movie_2"])


def test_micrographs_without_frames_need_no_gpu(tmp_path):
    session = _session(tmp_path)
    parameters = _parameters(movie_no_frames=True)
    assert not needs_gpu_job(parameters, session, ["micrograph_1"])
