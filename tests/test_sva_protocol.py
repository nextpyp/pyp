import os
import sys
from xml.etree.ElementTree import parse

import pytest

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.tomo_avg.sva_protocol import (
    build_sva_protocol,
    required_xml_fields_present,
    volumes_filename,
    write_sva_protocol,
)


DATASET = "empiar_test"


def _mp(**overrides):
    params = {
        "data_set": DATASET,
        "tomo_ext_size": 64,
        "sva_mask_sigma": 4,
        "sva_centering_iterations": 2,
        "sva_centering_symmetry": True,
        "sva_pre_selection_fraction": 0.85,
        "sva_cluster_selection_fraction": 0.8,
        "sva_class_selection_fraction": 0.7,
        "sva_class_refinement_iterations": 5,
        "sva_pre_selection_fraction_centering": 0.95,
        "sva_use_mutual_correlation": True,
        "sva_peaks_to_search": 15,
        "sva_use_missing_wedge": True,
        "sva_use_missing_wedge_overlap_normalization": True,
        "sva_reset_alignments": True,
    }
    params.update(overrides)
    return params


def _sp(iter=1, mode=1, **overrides):
    params = {
        "dataset": DATASET,
        "iter": iter,
        "mode": mode,
        "zcorr": -4,
        "symmetry": 2,
        "classes": 8,
        "mask": "20,22,24",
        "highpass": "0.04,0.02",
        "lowpass": "0.2,0.03",
        "tol_angle": 12,
        "tol_shifts": 8,
    }
    params.update(overrides)
    return params


def test_mode0_iter1_uses_original_volumes_and_translation_search():
    protocol = build_sva_protocol(_mp(), _sp(iter=1, mode=0))
    assert protocol["iter"] == 1
    assert protocol["mode"] == 0
    assert protocol["general"]["current_iteration"] == 1
    assert protocol["general"]["volumes"] == f"{DATASET}_original_volumes.txt"
    assert protocol["general"]["metric"]["alignment_mode"] == 2
    assert protocol["mra"]["mra_image_window_x"] == 20
    assert protocol["mra"]["mra_use_symmetrization"] == 2
    assert protocol["center"]["loop_iterations"] == 2


def test_mode1_iter8_uses_previous_alignments():
    protocol = build_sva_protocol(_mp(), _sp(iter=8, mode=1))
    assert protocol["general"]["current_iteration"] == 8
    assert (
        protocol["general"]["volumes"]
        == f"{DATASET}_iteration_007_alignments_to_reference_0.txt"
    )
    assert protocol["class"]["class_number_of_classes"] == 8
    assert protocol["class"]["class_image_window_y"] == 22
    assert protocol["class"]["class_high_pass_cutoff"] == 0.04
    assert protocol["class"]["class_low_pass_cutoff"] == 0.2
    assert protocol["class"]["class_cutoff_percentage_pre"] == 0.85
    assert protocol["class"]["class_cutoff_percentage"] == 0.8
    assert protocol["class"]["class_cutoff_selection"] == 0.7


def test_mode2_and_mode3_apply_search_and_filters():
    refine = build_sva_protocol(_mp(), _sp(iter=3, mode=2))
    assert refine["refine"]["refine_image_window_z"] == 24
    assert refine["refine"]["refine_high_pass_decay"] == 0.02
    assert refine["refine"]["refine_low_pass_decay"] == 0.03
    assert refine["refine"]["refine_use_symmetrization"] == 2
    assert refine["refine"]["refine_out_of_plane_search_range"] == 12
    assert refine["refine"]["refine_shifts_tolerance"] == 8
    assert refine["refine"]["refinement_iterations"] == 5
    assert refine["general"]["metric"]["number_of_candidate_peaks_to_search"] == 15

    mra = build_sva_protocol(_mp(), _sp(iter=3, mode=3, mask="30,31,32"))
    assert mra["mra"]["mra_image_window_x"] == 30
    assert mra["mra"]["mra_out_of_plane_search_range"] == 12
    assert mra["mra"]["mra_shifts_tolerance"] == 8
    assert mra["class"]["class_cutoff_percentage"] == 0.95
    assert mra["class"]["class_number_of_classes"] == 8


def test_generated_xml_has_required_fields_and_iteration_8(tmp_path):
    protocol = build_sva_protocol(_mp(), _sp(iter=8, mode=1))
    xml_path = write_sva_protocol(protocol, dest_dir=str(tmp_path))
    assert os.path.basename(xml_path) == "iteration_008_mode_1.exe.xml"
    root = parse(xml_path).getroot()
    ok, found = required_xml_fields_present(root)
    assert ok, found
    assert root.find("general/current_iteration").text == "8"
    assert root.find("general/mode").text == "1"
    assert root.find("class/class_number_of_classes").text == "8"
    assert root.find("center/loop_iterations") is not None
    assert root.find("refine/refinement_iterations") is not None


def test_toml_snapshot_round_trips(tmp_path):
    protocol = build_sva_protocol(_mp(), _sp(iter=8, mode=2))
    write_sva_protocol(protocol, dest_dir=str(tmp_path))
    with open(tmp_path / "iteration_008_mode_2.toml", "rb") as handle:
        loaded = tomllib.load(handle)
    assert loaded == protocol


def test_volumes_override_and_filename_helper():
    assert volumes_filename(DATASET, 1, 0) == f"{DATASET}_original_volumes.txt"
    assert (
        volumes_filename(DATASET, 8, 1)
        == f"{DATASET}_iteration_007_alignments_to_reference_0.txt"
    )
    override = "custom_volumes.txt"
    protocol = build_sva_protocol(_mp(), _sp(iter=2, mode=1), volumes=override)
    assert protocol["general"]["volumes"] == override


def test_invalid_filters_raise():
    with pytest.raises(ValueError, match="low-pass cutoff"):
        build_sva_protocol(_mp(), _sp(highpass="0.3,0.01", lowpass="0.2,0.05"))
    with pytest.raises(ValueError, match="modes 0 - 3"):
        build_sva_protocol(_mp(), _sp(mode=4))
