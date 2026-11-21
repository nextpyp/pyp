import os
import subprocess

import pytest

from pyp.system.utils import container_driver_libs_hidden

DRIVER = "/.singularity.d/libs"
INSIDE_CONTAINER = "/opt/conda/envs/pyp/lib:/lib/x86_64-linux-gnu:/usr/local/lib:/opt/openmpi/lib::" + DRIVER


@pytest.fixture
def ld_library_path(monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", INSIDE_CONTAINER)


def _child_ld_library_path():
    # what a later tool (e.g. MemBrain) launched through a shell would see
    return subprocess.run("echo $LD_LIBRARY_PATH", shell=True, text=True, capture_output=True).stdout.strip()


def test_hidden_inside_block(ld_library_path):
    with container_driver_libs_hidden():
        assert DRIVER not in os.environ["LD_LIBRARY_PATH"]
        assert DRIVER not in _child_ld_library_path()


def test_restored_after_block(ld_library_path):
    # the driver folder holds libcuda.so: later GPU programs need it back
    with container_driver_libs_hidden():
        pass
    assert os.environ["LD_LIBRARY_PATH"] == INSIDE_CONTAINER
    assert DRIVER in _child_ld_library_path()


def test_restored_after_exception(ld_library_path):
    with pytest.raises(RuntimeError):
        with container_driver_libs_hidden():
            raise RuntimeError("tool failed")
    assert os.environ["LD_LIBRARY_PATH"] == INSIDE_CONTAINER


def test_decorator_restores_after_call(ld_library_path):
    seen = []

    @container_driver_libs_hidden()
    def make_preview():
        seen.append(os.environ["LD_LIBRARY_PATH"])

    make_preview()
    make_preview()

    assert all(DRIVER not in value for value in seen)
    assert os.environ["LD_LIBRARY_PATH"] == INSIDE_CONTAINER


def test_no_driver_folder_is_left_alone(monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/local/lib")
    with container_driver_libs_hidden():
        assert os.environ["LD_LIBRARY_PATH"] == "/usr/local/lib"
    assert os.environ["LD_LIBRARY_PATH"] == "/usr/local/lib"


def test_unset_is_left_unset(monkeypatch):
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    with container_driver_libs_hidden():
        pass
    assert "LD_LIBRARY_PATH" not in os.environ
