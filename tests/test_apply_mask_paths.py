"""Shape masking with apply_mask.exe survives long paths and fails loudly (issue 111).

apply_mask.exe keeps only the first 200 characters of a file name; a longer mask path used to
be cut, the mask failed to open and refinement went on with the unmasked map.
"""

import os
import stat

import numpy as np
import pytest

from pyp.inout.image import core as image_core
from pyp.inout.image import mrc
from pyp.system.utils import get_frealign_paths

# Stand-in for apply_mask.exe: reads the answers from stdin, keeps 200 characters of each
# file name like the real program, and copies the map to the output when both inputs open.
FAKE_APPLY_MASK = """#!/bin/bash
mode=${FAKE_MODE:-ok}
mapfile -t answers
map=${answers[1]:0:200}
mask=${answers[3]:0:200}
out=${answers[-1]:0:200}
echo "${answers[*]}" > "$FAKE_LOG"
for f in "$map" "$mask"; do
  if [ ! -f "$f" ]; then echo "Cannot open file $f for reading..."; exit 1; fi
done
case $mode in
  ok) cp "$map" "$out"; echo "  NORMAL TERMINATION OF APPLY_MASK";;
  message) cp "$map" "$out"; echo "Cannot open file x for reading...";;
  nooutput) echo "  NORMAL TERMINATION OF APPLY_MASK";;
  exit) cp "$map" "$out"; exit 3;;
esac
"""


def _long_folder(root):
    folder = root
    while len(str(folder)) < 230:
        folder = folder / ("long-folder-name-" + "x" * 30)
    folder.mkdir(parents=True)
    return folder


def _maps(folder, size=16):
    model = np.random.default_rng(0).random((size, size, size)).astype(np.float32)
    mask = np.zeros_like(model)
    inside = slice(size // 4, 3 * size // 4)
    mask[inside, inside, inside] = 1
    mrc.write(model, str(folder / "model.mrc"))
    mrc.write(mask, str(folder / "shape_mask.mrc"))
    return str(folder / "model.mrc"), str(folder / "shape_mask.mrc"), model


@pytest.fixture
def fake_apply_mask(tmp_path, monkeypatch):
    frealign = tmp_path / "frealign"
    (frealign / "bin").mkdir(parents=True)
    exe = frealign / "bin" / "apply_mask.exe"
    exe.write_text(FAKE_APPLY_MASK)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(image_core, "get_frealign_paths", lambda: {"new": str(frealign)})
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "answers.txt"))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("PYP_SCRATCH", str(scratch))
    return tmp_path


def test_long_paths_reach_apply_mask_as_short_names(fake_apply_mask):
    folder = _long_folder(fake_apply_mask / "project")
    model, mask, data = _maps(folder)
    assert len(mask) > 200
    output = str(folder / "masked.mrc")

    image_core.run_apply_mask(model, mask, output, 3, 0.0)

    answers = (fake_apply_mask / "answers.txt").read_text().split()
    assert answers == ["M", "map.mrc", "*", "mask.mrc", "3", "0.0", "2", "10", "10", "out.mrc"]
    assert np.array_equal(mrc.read(output), data)
    # the temporary folder is removed from the scratch
    assert os.listdir(fake_apply_mask / "scratch") == []


def test_output_may_replace_the_input_map(fake_apply_mask):
    model, mask, data = _maps(_long_folder(fake_apply_mask / "project"))

    image_core.run_apply_mask(model, mask, model, 0, 0, outside_filter=(0,))

    answers = (fake_apply_mask / "answers.txt").read_text().split()
    assert answers[4:] == ["0", "0", "0", "out.mrc"]
    assert np.array_equal(mrc.read(model), data)


@pytest.mark.parametrize("mode", ["message", "nooutput", "exit"])
def test_apply_mask_failures_raise(fake_apply_mask, monkeypatch, mode):
    model, mask, _ = _maps(fake_apply_mask)
    monkeypatch.setenv("FAKE_MODE", mode)

    with pytest.raises(Exception, match="apply_mask.exe failed"):
        image_core.run_apply_mask(model, mask, str(fake_apply_mask / "masked.mrc"), 3, 0.0)


def test_missing_mask_raises(fake_apply_mask):
    model, _, _ = _maps(fake_apply_mask)

    with pytest.raises(Exception, match="does not exist"):
        image_core.run_apply_mask(model, str(fake_apply_mask / "nomask.mrc"),
                                  str(fake_apply_mask / "masked.mrc"), 3, 0.0)


def _real_apply_mask():
    try:
        exe = os.path.join(get_frealign_paths()["new"], "bin", "apply_mask.exe")
    except KeyError:
        return None
    return exe if os.access(exe, os.X_OK) else None


@pytest.mark.skipif(_real_apply_mask() is None, reason="apply_mask.exe not available (run in pyp.sif)")
def test_real_apply_mask_with_long_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("PYP_SCRATCH", str(tmp_path))
    folder = _long_folder(tmp_path / "project")
    model, mask, data = _maps(folder, size=32)
    output = str(folder / "masked.mrc")

    image_core.run_apply_mask(model, mask, output, 0, 0.0)

    masked = mrc.read(output)
    assert masked.shape == data.shape
    assert np.allclose(masked[0, 0, 0], 0.0)
    assert not np.allclose(masked[16, 16, 16], 0.0)
