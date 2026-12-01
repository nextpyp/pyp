import os
import subprocess

import numpy
import pytest

from pyp.inout.utils import pyp_edit_box_files
from pyp.inout.utils.pyp_edit_box_files import coordinates_from_mod_file
from pyp.system.utils import get_imod_path


def _old_coordinates_from_mod_file(filename):
    """The parser before the fix (re-split the contour for every point), kept as the reference."""
    try:
        modfile = subprocess.getoutput(
            "{0}/bin/imodinfo -a {1}".format(get_imod_path(), filename)
        ).split("contour")
        default_radius = (
            subprocess.getoutput("{0}/bin/imodinfo -a {1}".format(get_imod_path(), filename))
            .split("pointsize")[1]
            .split("\n")[0]
        )
        indexes = []
        if len(modfile) > 1:
            for c in range(1, len(modfile)):
                points_in_contour = int(modfile[c].split()[2])
                for point in range(points_in_contour):
                    coord = modfile[c].split("\n")[point + 1].split()
                    if ".vir" in filename and len(coord) == 3:
                        coord.append(default_radius)
                    indexes.append(numpy.array(coord, dtype=float))
        return numpy.absolute(numpy.array(indexes, ndmin=2))
    except:
        pass
    return numpy.array([])


# imodinfo -a output with two contours and a negative coordinate
IMODINFO_TEXT = """imod 1
max 340 480 256
offsets 0 0 0
angles 0 0 0
scale 1 1 1
mousemode 1
drawmode 1
b&w_level 0,255
resolution 3
threshold 128
pixsize 1
units pixel
refcurscale 1 1 1
refcurtrans 0 0 0
refcurrot 0 0 0
refoldtrans 0 0 0
object 0 2 0
name
color 0 0 1 0
linewidth 1
surfsize  0
pointsize 10
axis      0
drawmode  1
contour 0 0 3
10.5 20.25 30
-11 21 31
12 22 32
contour 1 0 2
40 50 60
41 51 61

"""


@pytest.mark.parametrize("filename,columns", [("tilt1.spk", 3), ("tilt1.vir", 4)])
def test_same_result_as_old_parser(monkeypatch, filename, columns):
    monkeypatch.setattr(pyp_edit_box_files.subprocess, "getoutput", lambda command: IMODINFO_TEXT)
    monkeypatch.setattr(subprocess, "getoutput", lambda command: IMODINFO_TEXT)
    new = coordinates_from_mod_file(filename)
    old = _old_coordinates_from_mod_file(filename)
    assert new.shape == old.shape == (5, columns)
    numpy.testing.assert_array_equal(new, old)


def test_same_result_on_a_real_model(tmp_path, monkeypatch):
    if not os.path.exists(os.path.join(get_imod_path(), "bin", "point2model")):
        pytest.skip("IMOD not available")
    monkeypatch.chdir(tmp_path)
    rng = numpy.random.default_rng(0)
    numpy.savetxt("points.txt", rng.uniform(0, 300, (500, 3)), fmt="%.3f")
    subprocess.run(
        f"{get_imod_path()}/bin/point2model -scat -sphere 10 -input points.txt -output points.spk",
        shell=True, check=True, stdout=subprocess.DEVNULL,
    )
    new = coordinates_from_mod_file("points.spk")
    old = _old_coordinates_from_mod_file("points.spk")
    assert new.shape[0] == 500
    numpy.testing.assert_array_equal(new, old)
