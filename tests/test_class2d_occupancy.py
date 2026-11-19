import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pathlib import Path

from pyp.refine.relion import relion5


def test_class2d_publish_id_strips_classes_suffix():
    assert relion5._class2d_publish_id("", "Class2D/run_it012_classes.png") == "run_it012"
    assert relion5._class2d_publish_id("split2_", "Class2D/split2/run_it200_classes.png") == "split2_run_it200"
    assert relion5._class2d_publish_id("", "Class2D/run_it012.png") == "run_it012"


def test_soft_occupancy_when_data_star_has_no_class_column(tmp_path):
    model = tmp_path / "run_it012_model.star"
    data = tmp_path / "run_it012_data.star"
    model.write_text(
        """
        data_model_classes

        loop_
        _rlnReferenceImage #1
        _rlnClassDistribution #2
        000001@classes.mrcs 0.250000
        000002@classes.mrcs 0.750000
        """.strip()
        + "\n"
    )
    # Particle rows exist but without _rlnClassNumber — hard counts stay empty.
    data.write_text(
        """
        data_particles

        loop_
        _rlnCoordinateX #1
        1.0
        2.0
        3.0
        4.0
        """.strip()
        + "\n"
    )
    classes, labels = relion5._classes_from_model_star(model)
    assert "rlnClassDistribution" in labels
    assert [c["class_num"] for c in classes] == [1, 2]
    assert [c["num_particles"] for c in classes] == [1, 3]


def test_soft_occupancy_uses_significant_samples_without_data_star(tmp_path):
    model = tmp_path / "run_it001_model.star"
    model.write_text(
        """
        data_model_classes

        loop_
        _rlnReferenceImage #1
        _rlnClassDistribution #2
        _rlnNrOfSignificantSamples #3
        000001@classes.mrcs 0.400000 40
        000002@classes.mrcs 0.600000 60
        """.strip()
        + "\n"
    )
    classes, _ = relion5._classes_from_model_star(model)
    assert [c["num_particles"] for c in classes] == [40, 60]


def test_hard_counts_preferred_over_soft(tmp_path):
    model = tmp_path / "run_it025_model.star"
    data = tmp_path / "run_it025_data.star"
    model.write_text(
        """
        data_model_classes

        loop_
        _rlnReferenceImage #1
        _rlnClassDistribution #2
        000001@classes.mrcs 0.500000
        000002@classes.mrcs 0.500000
        """.strip()
        + "\n"
    )
    data.write_text(
        """
        data_particles

        loop_
        _rlnCoordinateX #1
        _rlnClassNumber #2
        1.0 1
        2.0 1
        3.0 2
        """.strip()
        + "\n"
    )
    classes, _ = relion5._classes_from_model_star(model)
    assert [c["num_particles"] for c in classes] == [2, 1]
