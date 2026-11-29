"""Particle Extraction after a native refinement keeps its poses, and cryoDRGN reads its stacks."""
import tarfile
from pathlib import Path

import numpy as np

from pyp.inout.metadata import cistem_star_file
from pyp.refine.heterogeneity import cryoDRGN
from pyp.refine.relion import relion5

PARENT = "sp-coarse-refinement-test"
MICROGRAPH = "mic_0001.frames"


def _write_parfile(path, rows):
    """rows: (pind, psi, theta, phi, shift_x, shift_y, x, y, occupancy)."""
    headers = cistem_star_file.Parameters.HEADERS
    col = {code: index for index, code in enumerate(headers)}
    data = np.zeros((len(rows), len(headers)))
    for index, (pind, psi, theta, phi, sx, sy, x, y, occ) in enumerate(rows):
        data[index, col[cistem_star_file.POSITION_IN_STACK]] = index + 1
        data[index, col[cistem_star_file.PSI]] = psi
        data[index, col[cistem_star_file.THETA]] = theta
        data[index, col[cistem_star_file.PHI]] = phi
        data[index, col[cistem_star_file.X_SHIFT]] = sx
        data[index, col[cistem_star_file.Y_SHIFT]] = sy
        data[index, col[cistem_star_file.DEFOCUS_1]] = 15000
        data[index, col[cistem_star_file.DEFOCUS_2]] = 14000
        data[index, col[cistem_star_file.DEFOCUS_ANGLE]] = 30
        data[index, col[cistem_star_file.IMAGE_IS_ACTIVE]] = 1
        data[index, col[cistem_star_file.OCCUPANCY]] = occ
        data[index, col[cistem_star_file.PIXEL_SIZE]] = 2.0
        data[index, col[cistem_star_file.ORIGINAL_X_POSITION]] = x
        data[index, col[cistem_star_file.ORIGINAL_Y_POSITION]] = y
        data[index, col[cistem_star_file.PIND]] = pind
    par = cistem_star_file.Parameters()
    par.set_data(data)
    par.to_binary(str(path))


def _native_parent(tmp_path):
    parent = tmp_path / PARENT
    maps = parent / "frealign" / "maps"
    folder = tmp_path / f"{PARENT}_r01_02"
    folder.mkdir(parents=True)
    maps.mkdir(parents=True)
    _write_parfile(
        folder / f"{MICROGRAPH}_r01.cistem",
        [
            (0, 10, 20, 30, 4.0, -2.0, 100, 200, 100),
            # frame refinement: two rows for particle 1, averaged
            (1, 40, 50, 60, 1.0, 3.0, 300, 400, 100),
            (1, 40, 50, 60, 3.0, 5.0, 302, 402, 100),
            # occupancy 0: dropped
            (2, 0, 0, 0, 0.0, 0.0, 500, 600, 0),
        ],
    )
    with tarfile.open(maps / f"{PARENT}_r01_02.bz2", "w:bz2") as tar:
        tar.add(folder, arcname=folder.name)
    return parent


PARAMETERS = {
    "scope_pixel": 0.5,
    "scope_voltage": 300,
    "scope_cs": 2.7,
    "scope_wgh": 0.07,
    "extract_box": 64,
    "extract_bin": 4,
}


def test_native_poses_star(tmp_path, monkeypatch):
    parent = _native_parent(tmp_path)
    job = tmp_path / "job"
    (job / "relion" / "Extract").mkdir(parents=True)
    monkeypatch.chdir(job)

    names = relion5.write_native_poses_star(dict(PARAMETERS), str(parent))

    assert names == [MICROGRAPH]
    star = Path("relion/Native/particles.star")
    labels, _rows, optics = relion5._read_star_loop(star, ("optics",))
    assert optics[0][labels.index("_rlnImagePixelSize")] == "0.500000"
    assert optics[0][labels.index("_rlnImageSize")] == "256"
    labels, _rows, values = relion5._read_star_loop(star, ("particles",))
    assert len(values) == 2
    get = lambda row, label: float(values[row][labels.index(label)])
    assert values[0][labels.index("_rlnMicrographName")] == f"Micrographs/{MICROGRAPH}.mrc"
    assert (get(0, "_rlnAngleRot"), get(0, "_rlnAngleTilt"), get(0, "_rlnAnglePsi")) == (30, 20, 10)
    # Relion origins are the opposite of cisTEM shifts
    assert (get(0, "_rlnOriginXAngst"), get(0, "_rlnOriginYAngst")) == (-4, 2)
    assert (get(1, "_rlnCoordinateX"), get(1, "_rlnCoordinateY")) == (301, 401)
    assert (get(1, "_rlnOriginXAngst"), get(1, "_rlnOriginYAngst")) == (-2, -4)
    assert get(0, "_rlnDefocusU") == 15000

    # the same file from job/relion, where Particle Extraction's split jobs run
    monkeypatch.chdir(job / "relion")
    Path("relion").mkdir()  # pyp leaves an empty relion/ in job/relion
    assert relion5._native_poses_star().resolve() == (job / star).resolve()


EXTRACT_STAR = """# version 50001

data_optics

loop_
_rlnOpticsGroupName #1
_rlnOpticsGroup #2
_rlnImagePixelSize #3
_rlnImageSize #4
opticsGroup1 1 2.000000 48

# version 50001

data_particles

loop_
_rlnMicrographName #1
_rlnAngleRot #2
_rlnImageName #3
Micrographs/a.mrc 10.0 00000001@Extract/Micrographs/a.mrcs
Micrographs/a.mrc 20.0 00000002@Extract/Micrographs/a.mrcs
Micrographs/b.mrc 30.0 00000001@Extract/Micrographs/b.mrcs
"""


def test_cryodrgn_stages_particle_extraction(tmp_path, monkeypatch):
    relion = tmp_path / "sp-relion-extract-test" / "relion"
    (relion / "Extract" / "Micrographs").mkdir(parents=True)
    (relion / "Extract" / "particles.star").write_text(EXTRACT_STAR)
    for name in ("a", "b"):
        (relion / "Extract" / "Micrographs" / f"{name}.mrcs").write_bytes(b"stack")

    def run_locally(tasks, **_kwargs):
        import subprocess
        for task in tasks:
            subprocess.run(task, shell=True, check=True)

    monkeypatch.setattr(cryoDRGN.mpi, "submit_jobs_to_workers", run_locally)
    parameters = {"data_parent": str(relion.parent), "extract_box": 64, "cryodrgn_data_invert": False}

    star = cryoDRGN.find_extract_star(parameters)
    assert Path(star) == relion / "Extract" / "particles.star"
    input_dir = tmp_path / "input_data"
    stacks, box, white = cryoDRGN.stage_input(parameters, star, input_dir, "x_particles.star")

    assert stacks == ["a.mrcs", "b.mrcs"]
    assert box == 48
    assert white
    assert (input_dir / "a.mrcs").read_bytes() == b"stack"
    labels, _rows, values = relion5._read_star_loop(input_dir / "x_particles.star", ("particles",))
    images = [row[labels.index("_rlnImageName")] for row in values]
    assert images == ["00000001@a.mrcs", "00000002@a.mrcs", "00000001@b.mrcs"]
    # white protein: the default "Invert data sign" (off) now inverts
    assert cryoDRGN.uninvert_option(parameters, white) == ""
    assert cryoDRGN.uninvert_option(parameters, False) == " --uninvert-data"
