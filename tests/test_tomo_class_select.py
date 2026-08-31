import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.tomo_avg.class_select import (
    ensure_sva_layout,
    filter_rows,
    find_class_assigned_list,
    parent_is_sva_classify,
    parse_particle_table,
    render_table,
)


def test_filters_txt_table_with_class_header():
    text = (
        "particle\tx\ty\tz\tclass\n"
        "p1\t1\t2\t3\t1\n"
        "p2\t4\t5\t6\t2\n"
        "p3\t7\t8\t9\t1\n"
        "p4\t0\t0\t0\t3\n"
    )
    kind, preamble, rows, class_index, one_indexed = parse_particle_table(text)
    assert kind == "table"
    assert class_index == 4
    assert one_indexed is False
    kept = filter_rows(rows, class_index, one_indexed, [1, 3])
    out = render_table(preamble, kept)
    assert "p1\t1\t2\t3\t1" in out
    assert "p3\t7\t8\t9\t1" in out
    assert "p4\t0\t0\t0\t3" in out
    assert "p2\t4\t5\t6\t2" not in out


def test_converts_0_indexed_class_numbers():
    text = "name class\na 0\nb 1\nc 0\n"
    kind, preamble, rows, class_index, one_indexed = parse_particle_table(text)
    assert one_indexed is True
    kept = filter_rows(rows, class_index, one_indexed, [1])
    assert len(kept) == 2
    assert kept[0][0] == "a"
    assert kept[1][0] == "c"


def test_filters_relion_star_by_class_number():
    text = """
data_optics

loop_
_rlnOpticsGroup #1
1

data_particles

loop_
_rlnCoordinateX #1
_rlnClassNumber #2
10.0 1
20.0 2
30.0 1
""".strip()
    kind, preamble, rows, class_index, one_indexed = parse_particle_table(text)
    assert kind == "star"
    kept = filter_rows(rows, class_index, one_indexed, [1])
    out = render_table(preamble, kept, kind)
    assert "20.0 2" not in out
    assert "10.0" in out
    assert "data_optics" in out


def test_detects_extra_class_column_on_3davg_volumes():
    header = (
        "number\tlwedge\tuwedge\tposX\tposY\tposZ\tgeomX\tgeomY\tgeomZ\t"
        "normalX\tnormalY\tnormalZ\t"
        + "\t".join(f"matrix[{i}]" for i in range(16))
        + "\tmagnification[0]\tmagnification[1]\tmagnification[2]\tcutOffset\tclass\tfilename"
    )
    prefix = "1\t-60\t60\t" + "\t".join(["0"] * 28) + "\t"
    text = "\n".join(
        [
            header,
            prefix + "1\ta.rec",
            prefix + "2\tb.rec",
            prefix + "1\tc.rec",
        ]
    )
    kind, preamble, rows, class_index, one_indexed = parse_particle_table(text)
    assert class_index >= 0
    kept = filter_rows(rows, class_index, one_indexed, [1])
    assert len(kept) == 2
    out = render_table(preamble, kept)
    assert "a.rec" in out
    assert "c.rec" in out
    assert "b.rec" not in out


def test_uses_cutoffset_as_0_based_class_on_3davg_lists():
    header = (
        "number\tlwedge\tuwedge\tposX\tposY\tposZ\tgeomX\tgeomY\tgeomZ\t"
        "normalX\tnormalY\tnormalZ\t"
        + "\t".join(f"matrix[{i}]" for i in range(16))
        + "\tmagnification[0]\tmagnification[1]\tmagnification[2]\tcutOffset\tfilename"
    )
    prefix = "1\t-60\t60\t" + "\t".join(["0"] * 27) + "\t"
    text = "\n".join(
        [
            header,
            prefix + "0\ta.rec",
            prefix + "9\tb.rec",
            prefix + "1\tc.rec",
        ]
    )
    kind, preamble, rows, class_index, one_indexed = parse_particle_table(text)
    assert class_index >= 0
    assert one_indexed is True
    kept = filter_rows(rows, class_index, one_indexed, [10])
    assert len(kept) == 1
    assert kept[0][-1] == "b.rec"


def test_prefers_iteration_classes_over_refined_classes(tmp_path):
    header = "number\tcutOffset\tfilename\n"
    (tmp_path / "3DAVG").mkdir()
    (tmp_path / "3DAVG" / "job_iteration_001_refined_classes.txt").write_text(
        header + "1\t0\ta.rec\n1\t6\tb.rec\n"
    )
    (tmp_path / "3DAVG" / "job_iteration_001_classes.txt").write_text(
        header + "1\t0\ta.rec\n1\t9\tb.rec\n"
    )
    found = find_class_assigned_list(tmp_path, expected_classes=10)
    assert found is not None
    source, kind, preamble, rows, class_index, one_indexed = found
    assert source.name == "job_iteration_001_classes.txt"
    kept = filter_rows(rows, class_index, one_indexed, [10])
    assert len(kept) == 1
    assert kept[0][-1] == "b.rec"


def test_parent_is_sva_classify_uses_job_folder_name(tmp_path):
    classify = tmp_path / "tomo-sva-classify-abc123"
    classify.mkdir()
    assert parent_is_sva_classify({"data_parent": str(classify)}) is True
    other = tmp_path / "tomo-sva-center-abc123"
    other.mkdir()
    assert parent_is_sva_classify({"data_parent": str(other)}) is False
    assert parent_is_sva_classify({}) is False


def test_ensure_sva_layout_replaces_empty_frealign_with_symlink(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs("frealign")
    avg = ensure_sva_layout()
    assert avg.name == "3DAVG"
    assert os.path.isdir("3DAVG")
    assert os.path.islink("frealign")
    assert os.path.realpath("frealign") == os.path.realpath("3DAVG")
    volumes = avg / "job_original_volumes.txt"
    volumes.write_text("number\tclass\n")
    assert (tmp_path / "frealign" / "job_original_volumes.txt").is_file()
