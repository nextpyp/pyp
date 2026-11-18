import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.relion import relion5


def _argv(parameters, second=None):
    if second is not None:
        parameters = dict(parameters)
        parameters["image_handler_multiply"] = str(second)
    return relion5.image_handler_argv(parameters, "in.mrc", "out.mrc")


def test_argv_omits_identity_defaults(tmp_path):
    argv = relion5.image_handler_argv(
        {
            "image_handler_multiply_constant": 1,
            "image_handler_divide_constant": 1,
            "image_handler_add_constant": 0,
            "image_handler_subtract_constant": 0,
            "image_handler_threshold_above": 999,
            "image_handler_threshold_below": -999,
            "image_handler_bfactor": 0,
            "image_handler_lowpass": -1,
            "image_handler_highpass": -1,
            "image_handler_directional": "none",
            "image_handler_log": -1,
            "image_handler_filter_edge_width": 2,
            "image_handler_angpix": -1,
            "image_handler_rescale_angpix": -1,
            "image_handler_force_header_angpix": -1,
            "image_handler_new_box": -1,
            "image_handler_shift_x": 0,
            "image_handler_shift_y": 0,
            "image_handler_shift_z": 0,
            "image_handler_phase_randomise": -1,
            "image_handler_flip_x": False,
            "image_handler_flip_y": False,
            "image_handler_flip_z": False,
            "image_handler_invert_hand": False,
            "image_handler_shift_com": False,
            "image_handler_remove_nan": False,
            "image_handler_replace_nan": 4,
            "image_handler_sym": "",
            "image_handler_multiply": "",
            "image_handler_float16": False,
        },
        "in.mrc",
        "out.mrc",
    )
    assert argv == [
        "/usr/local/bin/relion_image_handler",
        "--i",
        "in.mrc",
        "--o",
        "out.mrc",
    ]
    for excluded in ("--stats", "--fsc", "--guinier", "--power", "--flipXY", "--angpix"):
        assert excluded not in argv


def test_argv_includes_only_changed_flags(tmp_path):
    second = tmp_path / "other.mrc"
    second.write_bytes(b"mrc")
    argv = _argv(
        {
            "image_handler_multiply_constant": 2,
            "image_handler_lowpass": 10,
            "image_handler_angpix": 1.5,
            "image_handler_new_box": 64,
            "image_handler_flip_z": True,
            "image_handler_sym": "C1",
            "image_handler_remove_nan": True,
            "image_handler_replace_nan": 0,
            "image_handler_float16": True,
            "image_handler_filter_edge_width": 6,
            "image_handler_directional": "X",
        },
        second,
    )
    assert "--multiply_constant" in argv
    assert argv[argv.index("--multiply_constant") + 1] == "2"
    assert "--angpix" in argv
    assert "--lowpass" in argv
    assert "--new_box" in argv
    assert "--flipZ" in argv
    assert "--flip_z" not in argv
    assert "--sym" in argv
    assert "--multiply" in argv
    assert "--remove_nan" in argv
    assert "--replace_nan" not in argv
    assert "--float16" in argv
    assert "--filter_edge_width" in argv
    assert "--directional" in argv
    assert "--divide_constant" not in argv
    assert "--stats" not in argv


def test_missing_second_image_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        relion5.image_handler_argv(
            {"image_handler_add": str(tmp_path / "missing.mrc")},
            "in.mrc",
            "out.mrc",
        )


def test_odd_new_box_is_rejected():
    with pytest.raises(Exception, match="even number"):
        relion5.image_handler_argv(
            {"image_handler_new_box": 247},
            "in.mrcs",
            "out.mrcs",
        )


def test_auto_picks_the_last_class_map_and_skips_crop_and_half(tmp_path):
    parent = tmp_path / "parent"
    maps = parent / "frealign" / "maps"
    maps.mkdir(parents=True)
    for name in (
        "job_r01_02.mrc",
        "job_r01_10.mrc",
        "job_r01_02_crop.mrc",
        "job_r01_02_half1.mrc",
        "job_r02_09.mrc",
    ):
        (maps / name).write_bytes(b"m")

    chosen = relion5.resolve_image_handler_input({
        "image_handler_input": "auto",
        "image_handler_class_num": 1,
        "data_parent": str(parent),
    })
    assert Path(chosen).name == "job_r01_10.mrc"

    class_two = relion5.resolve_image_handler_input({
        "image_handler_input": "auto",
        "image_handler_class_num": 2,
        "data_parent": str(parent),
    })
    assert Path(class_two).name == "job_r02_09.mrc"


def test_auto_fails_when_no_map_matches(tmp_path):
    parent = tmp_path / "parent"
    (parent / "frealign" / "maps").mkdir(parents=True)
    (parent / "frealign" / "maps" / "job_r01_02_crop.mrc").write_bytes(b"m")
    with pytest.raises(FileNotFoundError):
        relion5.resolve_image_handler_input({
            "image_handler_input": "auto",
            "data_parent": str(parent),
        })


def test_pasted_path_accepts_mrc_mrcs_and_star(tmp_path):
    parent = tmp_path / "parent"
    maps = parent / "frealign" / "maps"
    maps.mkdir(parents=True)
    (maps / "job_r01_02.mrc").write_bytes(b"m")

    for name in ("given.mrc", "stack.mrcs", "particles.star"):
        pasted = tmp_path / name
        pasted.write_bytes(b"m")
        chosen = relion5.resolve_image_handler_input({
            "image_handler_input": str(pasted),
            "data_parent": str(parent),
        })
        assert chosen == str(pasted)

    with pytest.raises(ValueError, match="MRC, MRCS, or STAR"):
        relion5.resolve_image_handler_input({
            "image_handler_input": str(tmp_path / "notes.txt"),
        })

    with pytest.raises(FileNotFoundError):
        relion5.resolve_image_handler_input({
            "image_handler_input": str(tmp_path / "missing.mrc"),
        })


def test_stack_stats_describe_2d_images():
    stack = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    stats = relion5.image_handler_stack_stats(stack)
    assert stats["map_size"] == "2 images, 4 × 3"
    assert stats["density_min"] == 0.0
    assert stats["density_max"] == 23.0
    canvas = relion5._image_handler_stack_canvas(stack)
    assert canvas.shape == (3, 8)
    # Preview always uses a fixed 2×3 grid (same size for 1–6 images).
    assert relion5._image_handler_preview_canvas(stack).shape == (6, 12)
    one = np.ones((1, 8, 8), dtype=np.float32)
    four = np.ones((4, 8, 8), dtype=np.float32)
    six = np.zeros((6, 8, 8), dtype=np.float32)
    assert relion5._image_handler_preview_canvas(one).shape == (16, 24)
    assert relion5._image_handler_preview_canvas(four).shape == (16, 24)
    assert relion5._image_handler_preview_canvas(six).shape == (16, 24)
    limited = np.zeros((40, 4, 4), dtype=np.float32)
    limited[:relion5._IMAGE_HANDLER_PREVIEW_LIMIT] = 1
    limited[relion5._IMAGE_HANDLER_PREVIEW_LIMIT:] = 5
    capped = relion5._image_handler_preview_canvas(limited)
    assert relion5._IMAGE_HANDLER_PREVIEW_LIMIT == 6
    assert capped.shape == (8, 12)
    assert capped.max() < 2


def test_map_stats_report_box_and_finite_density():
    volume = np.array([
        [[0.0, 1.5], [np.nan, -0.25]],
        [[2.0, 3.0], [4.0, -8.0]],
    ], dtype=np.float32)
    stats = relion5.image_handler_map_stats(volume)
    assert stats["map_size"] == "Size 2 × 2 × 2"
    assert stats["density_min"] == -8.0
    assert stats["density_max"] == 4.0


def test_class_averages_star_gets_absolute_image_names(tmp_path):
    relion = tmp_path / "relion"
    (relion / "Class2D").mkdir(parents=True)
    stack = relion / "Class2D" / "run_it200_classes.mrcs"
    stack.write_bytes(b"mrcs")
    star = relion / "Select" / "class_averages.star"
    star.parent.mkdir()
    star.write_text(
        "\n".join([
            "# version 50001",
            "data_",
            "loop_",
            "_rlnReferenceImage #1",
            "_rlnClassDistribution #2",
            "00000041@Class2D/run_it200_classes.mrcs 0.1",
            "",
        ]),
        encoding="utf-8",
    )
    dest = tmp_path / "prepared.star"
    relion5.prepare_image_handler_star(star, dest)
    text = dest.read_text(encoding="utf-8")
    assert "_rlnImageName" in text
    absolute = f"00000041@{stack.resolve()}"
    data_line = next(line for line in text.splitlines() if line.startswith("00000041@"))
    assert data_line.split()[0] == absolute
    assert data_line.split()[1] == absolute


def test_stack_input_is_written_as_mrcs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stem = tmp_path.name + "_r01_02"
    assert relion5.image_handler_result_path("class_averages.star").endswith(stem + ".mrcs")
    assert relion5.image_handler_result_path("stack.mrcs").endswith(stem + ".mrcs")
    assert relion5.image_handler_result_path("map.mrc").endswith(stem + ".mrc")


def test_stack_operations_writes_under_the_input_folder():
    parameters = {"micromon_block": "sp-stack-handler"}
    star = "/data/job/relion/Select/class_averages.star"
    assert relion5.image_handler_result_path(star, parameters) == os.path.join(
        "relion", "Select", "class_averages.star"
    )
    mrcs = "/data/job/relion/Class2D/job001/run_classes.mrcs"
    assert relion5.image_handler_result_path(mrcs, parameters) == os.path.join(
        "relion", "job001", "run_classes.mrcs"
    )


def test_stack_star_keeps_the_referenced_mrcs_name(tmp_path):
    star = tmp_path / "class_averages.star"
    star.write_text(
        "\n".join([
            "data_",
            "loop_",
            "_rlnReferenceImage #1",
            "00000041@Class2D/run_it200_classes.mrcs 0.1",
            "",
        ]),
        encoding="utf-8",
    )
    assert relion5.referenced_stack_basename(star) == "run_it200_classes.mrcs"
    assert relion5.relion_image_handler_star_output(
        "class_averages_input.star",
        "run_it200_classes.mrcs",
    ) == "class_averages_input_run_it200_classes.mrcs.star"


def test_stack_star_image_names_are_relative_to_relion(tmp_path):
    star = tmp_path / "relion" / "Select" / "class_averages.star"
    star.parent.mkdir(parents=True)
    star.write_text(
        "\n".join([
            "data_",
            "loop_",
            "_rlnImageName #1",
            "_rlnReferenceImage #2",
            "00000001@run_it200_classes.mrcs 00000006@/data/Class2D/run_it200_classes.mrcs",
            "00000002@run_it200_classes.mrcs 00000041@/data/Class2D/run_it200_classes.mrcs",
            "",
        ]),
        encoding="utf-8",
    )
    assert relion5.relion_relative_stack_path(star, "run_it200_classes.mrcs") == os.path.join(
        "Select", "run_it200_classes.mrcs"
    )
    relion5.rewrite_stack_star_image_names(star, "run_it200_classes.mrcs")
    text = star.read_text(encoding="utf-8")
    # Both columns must use the new-stack slice index (row order), not the
    # original Class2D class number left in rlnReferenceImage by Relion.
    assert "00000001@Select/run_it200_classes.mrcs 00000001@Select/run_it200_classes.mrcs" in text
    assert "00000002@Select/run_it200_classes.mrcs 00000002@Select/run_it200_classes.mrcs" in text
    assert "00000006@" not in text
    assert "00000041@" not in text
    assert "/data/Class2D/run_it200_classes.mrcs" not in text


def test_stack_operations_links_parent_relion_folders(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    (parent / "relion" / "Class2D").mkdir(parents=True)
    (parent / "relion" / "Extract").mkdir()
    select = parent / "relion" / "Select"
    select.mkdir()
    (select / "class_averages.star").write_text("star", encoding="utf-8")
    (parent / "relion" / "Class2D" / "run_it200_classes.mrcs").write_bytes(b"mrcs")

    def ancestors(_parameter):
        yield str(parent)

    monkeypatch.setattr(relion5.project_params, "iter_data_ancestor_roots", ancestors)
    job = tmp_path / "job"
    job.mkdir()
    monkeypatch.chdir(job)
    relion5.link_stack_parent_relion_folders(
        {"data_parent": str(parent)},
        "relion/Select",
    )
    assert (tmp_path / "job" / "relion" / "Class2D").is_symlink()
    assert (tmp_path / "job" / "relion" / "Extract").is_symlink()
    select_out = tmp_path / "job" / "relion" / "Select"
    assert select_out.is_dir() and not select_out.is_symlink()
    assert (select_out / "class_averages.star").is_symlink()


def test_each_block_accepts_only_its_input_type(tmp_path):
    mrc = tmp_path / "map.mrc"
    star = tmp_path / "classes.star"
    mrc.write_bytes(b"")
    star.write_bytes(b"")
    with pytest.raises(ValueError, match="MRC file"):
        relion5.resolve_image_handler_input({
            "micromon_block": "sp-image-handler",
            "image_handler_input": str(star),
        })
    with pytest.raises(ValueError, match="MRCS or STAR"):
        relion5.resolve_image_handler_input({
            "micromon_block": "sp-stack-handler",
            "image_handler_input": str(mrc),
        })
    with pytest.raises(FileNotFoundError, match="MRCS or STAR"):
        relion5.resolve_image_handler_input({
            "micromon_block": "sp-stack-handler",
            "image_handler_input": "auto",
        })


def test_stack_operations_links_parent_files_even_when_launched_as_image_handler():
    import pyp_main

    assert pyp_main.job_skips_parent_file_links(
        "sp-stack-handler", "spr_tomo_image_handler"
    ) is False
    assert pyp_main.job_skips_parent_file_links(
        "sp-image-handler", "spr_tomo_image_handler"
    ) is True
    assert pyp_main.job_skips_parent_file_links(
        "sp-class-selection", "spr_class_select"
    ) is False


def test_output_name_ignores_class_number(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert relion5.image_handler_output_stem() == tmp_path.name + "_r01_02"
    assert relion5.image_handler_class_number({"image_handler_class_num": 4}) == 4
