import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.postprocess.warptools import _mcore_species_symmetry


def test_relion_refine_symmetry_overrides_particle_default():
    # M-core injects particle_sym=C1 from the particle-tab schema even when
    # the Relion refinement that produced the half-maps used another group.
    assert _mcore_species_symmetry(
        {
            "particle_sym": "C1",
            "relion_gui_ref_sym": "O",
            "relion_initial_optimize_sym": "O",
        }
    ) == "O"


def test_explicit_c1_refine_symmetry_is_kept():
    assert _mcore_species_symmetry(
        {
            "particle_sym": "D7",
            "relion_gui_ref_sym": "C1",
            "relion_initial_optimize_sym": "O",
        }
    ) == "C1"


def test_particle_symmetry_used_when_relion_refine_sym_absent():
    assert _mcore_species_symmetry({"particle_sym": "D7"}) == "D7"


def test_initial_model_symmetry_used_when_refine_and_particle_unset():
    assert _mcore_species_symmetry(
        {"particle_sym": "C1", "relion_initial_optimize_sym": "I"}
    ) == "I"


def test_defaults_to_c1():
    assert _mcore_species_symmetry({}) == "C1"
