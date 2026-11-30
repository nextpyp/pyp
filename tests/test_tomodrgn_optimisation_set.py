"""tomoDRGN reads Particle Stack Extraction's RELION 5 optimisation set."""
import subprocess
import sys
from pathlib import Path

import pytest

from pyp.refine.heterogeneity import tomoDRGN

TOMODRGN_SOURCE = Path(__file__).resolve().parents[1] / "external" / "tomodrgn"

SERIES = "TS_01"
TILTS = 3

# Layout of pyp_metadata.meta2Star's RELION 5 export, as combined by Particle Stack Extraction
PARTICLES = """
# version 30001

data_general

_rlnTomoSubTomosAre2DStacks   1

data_optics

loop_
_rlnOpticsGroup #1
_rlnOpticsGroupName #2
_rlnSphericalAberration #3
_rlnVoltage #4
_rlnTomoTiltSeriesPixelSize #5
_rlnImageDimensionality #6
_rlnTomoSubtomogramBinning #7
_rlnImagePixelSize #8
_rlnImageSize #9
_rlnAmplitudeContrast #10
1	opticsGroup1	2.7	300	1.0	2	2.0	2.0	8	0.07

data_particles

loop_
_rlnTomoName #1
_rlnTomoParticleId #2
_rlnCenteredCoordinateXAngst #3
_rlnCenteredCoordinateYAngst #4
_rlnCenteredCoordinateZAngst #5
_rlnOriginXAngst #6
_rlnOriginYAngst #7
_rlnOriginZAngst #8
_rlnAngleRot #9
_rlnAngleTilt #10
_rlnAnglePsi #11
_rlnTomoParticleName #12
_rlnOpticsGroup #13
_rlnImageName #14
_rlnTomoVisibleFrames #15
{rows}
"""

TOMOGRAMS = """
data_global

loop_
_rlnTomoName #1
_rlnTomoTiltSeriesName #2
_rlnTomoFrameCount #3
_rlnTomoSizeX #4
_rlnTomoSizeY #5
_rlnTomoSizeZ #6
_rlnTomoHand #7
_rlnOpticsGroupName #8
_rlnTomoTiltSeriesPixelSize #9
_rlnVoltage #10
_rlnSphericalAberration #11
_rlnAmplitudeContrast #12
_rlnTomoImportFractionalDose #13
{series}	{series}.tomostar	{tilts}	512	512	256	-1	opticsGroup1	1.0	300	2.7	0.07	3.0

data_{series}

loop_
_rlnTomoProjX #1
_rlnTomoProjY #2
_rlnTomoProjZ #3
_rlnTomoProjW #4
_rlnDefocusU #5
_rlnDefocusV #6
_rlnDefocusAngle #7
_rlnCtfScalefactor #8
_rlnMicrographPreExposure #9
{tilt_rows}
"""


def _particle_rows():
    rows = []
    for particle in range(2):
        start = 1 + particle * TILTS
        rows.append("\t".join([
            SERIES, str(particle + 1), "10.0", "-5.0", "3.0", "0.5", "-0.5", "0.0",
            "10.0", "20.0", "30.0", f"{SERIES}/{particle + 1}", "1",
            f"{start:06d}@stacks/{SERIES}_stack.mrcs", "[" + ",".join(["1"] * TILTS) + "]",
        ]))
    return "\n".join(rows)


def _tilt_rows():
    return "\n".join(
        "[1.0,0.0,0.0,0.0]\t[0.0,1.0,0.0,0.0]\t[0.0,0.0,1.0,0.0]\t[0.0,0.0,0.0,1.0]"
        f"\t20000.0\t20000.0\t0.0\t1.0\t{3.0 * tilt}"
        for tilt in range(TILTS)
    )


@pytest.fixture
def extraction(tmp_path, monkeypatch):
    """A Particle Stack Extraction relion/ folder with pre-split particle stacks."""
    relion = tmp_path / "tomo-stack-extract-abc" / "relion"
    (relion / "stacks").mkdir(parents=True)
    (relion / "particle_stacks").mkdir()
    (relion / "stacks" / f"{SERIES}_stack.mrcs").write_bytes(b"series")
    for particle in range(2):
        start = 1 + particle * TILTS
        (relion / "particle_stacks" / f"{SERIES}_s{start:06d}.mrcs").write_bytes(b"particle")
    (relion / "extract_particles.star").write_text(PARTICLES.format(rows=_particle_rows()))
    (relion / "extract_tomograms.star").write_text(
        TOMOGRAMS.format(series=SERIES, tilts=TILTS, tilt_rows=_tilt_rows())
    )
    (relion / "matching_optimisation_set.star").write_text(
        "\ndata_\n\n"
        "_rlnTomoParticlesFile   extract_particles.star\n"
        "_rlnTomoTomogramsFile   extract_tomograms.star\n"
    )

    def run_locally(commands, log_level=None):
        for command in commands:
            subprocess.run(command, shell=True, check=True)

    monkeypatch.setattr(tomoDRGN.mpi, "submit_jobs_to_workers", run_locally)
    return relion


def test_stage_optimisation_set_points_at_particle_stacks(extraction, tmp_path):
    input_dir = tmp_path / "scratch" / "input_data"
    assert tomoDRGN.is_optimisation_set(extraction / "matching_optimisation_set.star")

    staged = tomoDRGN.stage_input(
        {}, extraction / "matching_optimisation_set.star", input_dir, "tomodrgn-train-xyz"
    )

    assert staged == input_dir / tomoDRGN.OPTIMISATION_SET
    assert tomoDRGN.particles_input(input_dir, "tomodrgn-train-xyz") == (str(staged), "relion")
    particles = (input_dir / "particles.star").read_text()
    assert "@" not in particles
    assert f"particles/{SERIES}_s000001.mrcs" in particles
    assert f"particles/{SERIES}_s000004.mrcs" in particles
    assert "_rlnCtfDataAreCtfPremultiplied #11" in particles
    # tomoDRGN reads pixel coordinates; they are added next to the centered Angstroms
    assert "_rlnCoordinateX #16" in particles and "_rlnCoordinateZ #18" in particles
    assert (input_dir / "particles" / f"{SERIES}_s000004.mrcs").read_bytes() == b"particle"
    assert (input_dir / "tomograms.star").is_file()


def test_particles_star_is_staged_as_an_optimisation_set(extraction, tmp_path):
    """Picking the particles STAR of Particle Stack Extraction reads it with RELION 5's layout."""
    input_dir = tmp_path / "scratch" / "input_data"
    staged = tomoDRGN.stage_input({}, extraction / "extract_particles.star", input_dir, "x")

    assert staged == input_dir / tomoDRGN.OPTIMISATION_SET
    assert tomoDRGN.particles_input(input_dir, "x") == (str(staged), "relion")
    assert f"particles/{SERIES}_s000004.mrcs" in (input_dir / "particles.star").read_text()
    assert (input_dir / "tomograms.star").read_text() == (extraction / "extract_tomograms.star").read_text()


def test_particles_star_without_optimisation_set_uses_tomograms_star(extraction, tmp_path):
    (extraction / "matching_optimisation_set.star").unlink()
    input_dir = tmp_path / "in"
    staged = tomoDRGN.stage_input({}, extraction / "extract_particles.star", input_dir, "x")

    assert staged == input_dir / tomoDRGN.OPTIMISATION_SET
    assert (input_dir / "tomograms.star").is_file()


def test_invert_flips_for_relion_convention_stacks(extraction, tmp_path):
    input_dir = tmp_path / "input_data"
    input_dir.mkdir()
    key = "tomodrgn_vae_train_data_invert"
    # per-tilt STAR from a refinement block: dark protein, so the default inverts
    assert tomoDRGN.uninvert_option({key: True}, key, input_dir) == ""
    tomoDRGN.stage_input({}, extraction / "matching_optimisation_set.star", input_dir, "x")
    # RELION-convention stacks already have white protein
    assert tomoDRGN.uninvert_option({key: True}, key, input_dir) == " --uninvert-data"
    assert tomoDRGN.uninvert_option({key: False}, key, input_dir) == ""


def test_missing_particle_stack_is_reported(extraction, tmp_path):
    (extraction / "particle_stacks" / f"{SERIES}_s000004.mrcs").unlink()
    with pytest.raises(AssertionError, match="Re-run Particle Stack Extraction"):
        tomoDRGN.stage_input({}, extraction / "matching_optimisation_set.star", tmp_path / "in", "x")


def test_tomodrgn_reads_the_staged_set(extraction, tmp_path):
    """tomoDRGN's own reader accepts the staged set (needs tomoDRGN's dependencies)."""
    pytest.importorskip("pandas")
    sys.path.insert(0, str(TOMODRGN_SOURCE))
    try:
        starfile = pytest.importorskip("tomodrgn.starfile")
    finally:
        sys.path.remove(str(TOMODRGN_SOURCE))
    input_dir = tmp_path / "input_data"
    staged = tomoDRGN.stage_input({}, extraction / "matching_optimisation_set.star", input_dir, "x")

    star = starfile.TomoParticlesStarfile(str(staged), source_software="relion")

    assert len(star.df) == 2
    assert not star.image_ctf_premultiplied
    assert list(star.df["_rlnImageName"]) == [
        f"particles/{SERIES}_s000001.mrcs", f"particles/{SERIES}_s000004.mrcs",
    ]
