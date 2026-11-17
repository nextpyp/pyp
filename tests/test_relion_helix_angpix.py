import os
import struct
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.relion import relion5


def _write_mrcs(path, nx, angpix, nimg=1):
    """Minimal MRC stack with cell length = angpix * nx."""
    path = os.fspath(path)
    header = bytearray(1024)
    struct.pack_into("<iii", header, 0, nx, nx, nimg)
    struct.pack_into("<i", header, 12, 2)  # mode float32
    struct.pack_into("<iii", header, 28, nx, nx, nimg)  # mx,my,mz
    struct.pack_into("<fff", header, 40, angpix * nx, angpix * nx, angpix * nimg)
    data = b"\x00" * (nx * nx * nimg * 4)
    with open(path, "wb") as handle:
        handle.write(header)
        handle.write(data)


def test_helix_angpix_explicit_override():
    assert relion5._helix_angpix({"helix_inimodel2d_angpix": 3.36}) == pytest.approx(3.36)


def test_helix_angpix_reads_class_average_stack_header(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    select = tmp_path / "relion" / "Select"
    select.mkdir(parents=True)
    stack = select / "run_it025_classes.mrcs"
    _write_mrcs(stack, 240, 3.36, nimg=2)
    (select / "class_averages.star").write_text(
        "\n".join(
            [
                "data_",
                "loop_",
                "_rlnImageName #1",
                "_rlnReferenceImage #2",
                "00000001@Select/run_it025_classes.mrcs 00000014@Class2D/run_it025_classes.mrcs",
                "",
            ]
        ),
        encoding="utf-8",
    )
    angpix = relion5._helix_angpix(
        {
            "helix_inimodel2d_angpix": -1,
            "scope_pixel": 1.08,
            "extract_bin": 4,
            "data_bin": 1,
        }
    )
    assert angpix == pytest.approx(3.36)


def test_helix_angpix_reads_extract_optics_when_no_stack(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    extract = tmp_path / "relion" / "Extract"
    extract.mkdir(parents=True)
    (extract / "particles.star").write_text(
        "\n".join(
            [
                "data_optics",
                "loop_",
                "_rlnOpticsGroup #1",
                "_rlnMicrographOriginalPixelSize #2",
                "_rlnImagePixelSize #3",
                "_rlnImageSize #4",
                "1 0.84 3.36 256",
                "",
                "data_particles",
                "loop_",
                "_rlnImageName #1",
                "000001@Extract/stack.mrcs",
                "",
            ]
        ),
        encoding="utf-8",
    )
    angpix = relion5._helix_angpix(
        {
            "helix_inimodel2d_angpix": -1,
            "scope_pixel": 1.08,
            "extract_bin": 4,
        }
    )
    assert angpix == pytest.approx(3.36)


def test_helix_angpix_falls_back_to_scope_times_bins(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    angpix = relion5._helix_angpix(
        {
            "helix_inimodel2d_angpix": -1,
            "scope_pixel": 1.08,
            "extract_bin": 4,
            "data_bin": 1,
        }
    )
    assert angpix == pytest.approx(4.32)


def test_helix_class_average_count_uses_selected_classes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    select = tmp_path / "relion" / "Select"
    select.mkdir(parents=True)
    (select / "selected_classes.txt").write_text("6\n41\n52\n", encoding="utf-8")
    assert relion5._helix_class_average_count({}) == 3


def test_helix_restores_selected_classes_through_stack_ops(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    selection = tmp_path / "class_selection"
    (selection / "relion" / "Select").mkdir(parents=True)
    (selection / "relion" / "Select" / "selected_classes.txt").write_text(
        "6\n41\n52\n", encoding="utf-8"
    )
    stack = tmp_path / "stack_ops"
    (stack / "relion" / "Select").mkdir(parents=True)
    (stack / "relion" / "Select" / "selected_classes.txt").write_text(
        "6\n41\n52\n", encoding="utf-8"
    )
    select = tmp_path / "relion" / "Select"
    select.mkdir(parents=True)
    # Website fallback when helix parent is Stack operations, not Class Selection.
    (select / "selected_classes.txt").write_text(
        "".join(f"{n}\n" for n in range(1, 101)), encoding="utf-8"
    )
    restored = relion5._restore_helix_selected_classes({"data_parent": str(stack)})
    assert restored == [6, 41, 52]
    assert (select / "selected_classes.txt").read_text(encoding="utf-8") == "6\n41\n52\n"
