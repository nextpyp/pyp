import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.inout.metadata.cistem_star_file import (
    BEST_2D_CLASS,
    OCCUPANCY,
    SCORE,
    SIGMA,
    Parameters,
)
from pyp.refine.frealign.class2d_parameters import (
    class_table_from_parameter_file,
    website_classes_payload,
)


NEW_HEADER = """C FREALIGN NEW parameter file
C     1       2       3       4         5         6       7     8        9       10      11      12        13         14      15      16
C    NO     PSI   THETA     PHI       SHX       SHY     MAG  FILM      DF1      DF2  ANGAST     OCC      LOGP      SIGMA   SCORE  CHANGE
"""

FREALIGNX_HEADER = """C FREALIGNX parameter file
C     1       2       3       4         5         6       7     8        9       10      11      12      13        14         15      16      17
C    NO     PSI   THETA     PHI       SHX       SHY     MAG  FILM      DF1      DF2  ANGAST  PSHIFT     OCC      LOGP      SIGMA   SCORE  CHANGE
"""

PARX_NAMES = (
    "NO PSI THETA PHI SHX SHY MAG FILM DF1 DF2 ANGAST OCC LOGP SIGMA SCORE CHANGE "
    "PTLIND TILTAN DOSEXX SCANOR CNFDNC PTLCCX AXIS NORM0 NORM1 NORM2 "
    "MATRIX00 MATRIX01 MATRIX02 MATRIX03 MATRIX04 MATRIX05 MATRIX06 MATRIX07 MATRIX08 MATRIX09 "
    "MATRIX10 MATRIX11 MATRIX12 MATRIX13 MATRIX14 MATRIX15 PPSI PTHETA PPHI"
)


def _row(film, occ, sigma, score, extra=0):
    # NO PSI THETA PHI SHX SHY MAG FILM DF1 DF2 ANGAST OCC LOGP SIGMA SCORE CHANGE
    values = [1, 0, 0, 0, 0, 0, 1, film, 0, 0, 0, occ, 0, sigma, score, 0]
    values.extend([0] * extra)
    return " ".join(str(value) for value in values)


def _write_text(path, header, rows):
    path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def _assert_table(table):
    assert table[1]["num_particles"] == 2
    assert table[2]["num_particles"] == 1
    assert table[1]["occupancy"] == pytest.approx(200.0 / 3.0)
    assert table[2]["occupancy"] == pytest.approx(100.0 / 3.0)
    assert table[1]["score"] == pytest.approx(2.0)
    assert table[2]["score"] == pytest.approx(8.0)
    assert table[1]["sigma"] == pytest.approx(5.0)
    assert table[2]["sigma"] == pytest.approx(2.0)


def _assert_payload_and_no_extra_files(tmp_path, path, table):
    before = set(tmp_path.iterdir())
    classes, labels = website_classes_payload(table)
    after = set(tmp_path.iterdir())
    assert before == after
    assert labels == ["Occupancy", "Score", "Sigma"]
    by_class = {row["class_num"]: row for row in classes}
    assert by_class[1]["num_particles"] == 2
    assert by_class[1]["metadata"]["Score"] == pytest.approx(2.0)
    assert by_class[2]["metadata"]["Occupancy"] == pytest.approx(100.0 / 3.0)
    assert path.exists()


def test_occupancy_uses_particle_share_when_occ_column_is_zero(tmp_path):
    path = _write_text(
        tmp_path / "cycle_zero_occ.par",
        NEW_HEADER,
        [_row(1, 0, 4, 1), _row(1, 0, 6, 3), _row(2, 0, 2, 8)],
    )
    table = class_table_from_parameter_file(path, 2)
    assert table[1]["occupancy"] == pytest.approx(200.0 / 3.0)
    assert table[2]["occupancy"] == pytest.approx(100.0 / 3.0)
    assert table[1]["num_particles"] == 2


def test_new_par_aggregates_without_writing_metadata(tmp_path):
    path = _write_text(
        tmp_path / "cycle_1.par",
        NEW_HEADER,
        [
            _row(1, 10, 4, 1),
            _row(1, 30, 6, 3),
            _row(2, 40, 2, 8),
        ],
    )
    table = class_table_from_parameter_file(path, 2)
    _assert_table(table)
    _assert_payload_and_no_extra_files(tmp_path, path, table)


def test_frealignx_par_uses_header_names(tmp_path):
    def row(film, occ, sigma, score):
        # PSHIFT sits before OCC
        values = [1, 0, 0, 0, 0, 0, 1, film, 0, 0, 0, 0, occ, 0, sigma, score, 0]
        return " ".join(str(value) for value in values)

    path = _write_text(
        tmp_path / "cycle_1.par",
        FREALIGNX_HEADER,
        [row(1, 10, 4, 1), row(1, 30, 6, 3), row(2, 40, 2, 8)],
    )
    table = class_table_from_parameter_file(path, 2)
    _assert_table(table)


def test_parx_uses_film_column(tmp_path):
    header = "C FREALIGN EXTENDED NEW parameter file\nC " + PARX_NAMES + "\n"
    path = _write_text(
        tmp_path / "cycle_1.parx",
        header,
        [
            _row(1, 10, 4, 1, extra=29),
            _row(1, 30, 6, 3, extra=29),
            _row(2, 40, 2, 8, extra=29),
        ],
    )
    table = class_table_from_parameter_file(path, 2)
    _assert_table(table)
    assert not (tmp_path / "cycle_1_classes.json").exists()


def test_cistem_groups_by_best_2d_class(tmp_path):
    par = Parameters()
    par.HEADERS = [BEST_2D_CLASS, OCCUPANCY, SIGMA, SCORE]
    par.set_data(np.array([
        [1, 10.0, 4.0, 1.0],
        [1, 30.0, 6.0, 3.0],
        [2, 40.0, 2.0, 8.0],
    ], dtype=float))
    path = tmp_path / "cycle_1.cistem"
    par.to_binary(str(path))
    before = set(tmp_path.iterdir())
    table = class_table_from_parameter_file(path, 2)
    assert set(tmp_path.iterdir()) == before
    _assert_table(table)
