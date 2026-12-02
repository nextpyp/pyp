import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.tomo_avg.ettk_helper import subset_averages_bin_particles
from pyp.refine.tomo_avg.sva_chain import (
    apply_sva_mra_class_selection,
    mra_reference_is_ready,
    publish_mra_reference,
    apply_sva_refine_class_selection,
    detach_output_symlinks,
    force_sva_mode,
    link_mode0_parfile,
    prepare_mode2_reference,
    resolve_sva_class_selection,
    resolve_sva_iteration,
    resolve_volumes_source,
    stage_sva_list_files,
    stage_sva_parent_3davg,
    sva_filter_map_name,
    tilt_series_name_from_particle,
)


DATASET = "empiar_test"


def test_filter_map_for_each_mode():
    assert sva_filter_map_name(DATASET, "0", 1) == f"{DATASET}_global_average.mrc"
    assert sva_filter_map_name(DATASET, "1", 1) == f"{DATASET}_global_average.mrc"
    assert sva_filter_map_name(DATASET, "1", 2) == f"{DATASET}_iteration_001_refined_selected_average_0.mrc"
    assert sva_filter_map_name(DATASET, "2", 3, 10) == f"{DATASET}_iteration_003_level_10_average_000.mrc"
    assert sva_filter_map_name(DATASET, "3", 3, 10) == f"{DATASET}_iteration_003_refined_level_10_average_000.mrc"


def test_force_mode_from_new_block():
    params = {"micromon_block": "tomo-sva-classify", "sva_mode": "0"}
    assert force_sva_mode(params) == "1"
    assert params["sva_mode"] == "1"


def test_force_mode_from_command_overrides_block():
    params = {"micromon_block": "tomo_sva_center", "sva_mode": "0"}
    assert force_sva_mode(params, command="svr") == "2"
    assert params["sva_mode"] == "2"


def test_legacy_block_keeps_user_mode():
    params = {"micromon_block": "tomo-sva", "sva_mode": "3"}
    assert force_sva_mode(params) == "3"
    assert params["sva_mode"] == "3"


def test_mode0_iteration_is_always_one():
    params = {"micromon_block": "tomo_sva_center", "sva_mode": "0", "sva_refine_iter": 4}
    assert resolve_sva_iteration(params) == 1
    assert params["sva_refine_iter"] == 1


def test_mode1_after_mode0_is_iter_1(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / ".pyp_config.toml").write_text('sva_mode = "0"\nsva_refine_iter = 1\n')
    params = {
        "micromon_block": "tomo_sva_classify",
        "sva_mode": "1",
        "data_parent": str(parent),
        "data_set": DATASET,
    }
    monkeypatch.setattr(
        "pyp.system.project_params.primary_data_parent",
        lambda value: Path(value) if value else None,
    )
    monkeypatch.setattr(
        "pyp.system.project_params.load_parameters",
        lambda path: {"sva_mode": "0", "sva_refine_iter": 1, "micromon_block": "tomo-sva-center"},
    )
    assert resolve_sva_iteration(params) == 1


def test_hyphenated_refine_block_is_mode_2():
    params = {"micromon_block": "tomo-sva-align", "sva_mode": "0"}
    assert force_sva_mode(params) == "2"
    assert params["sva_mode"] == "2"


def test_mode1_after_iteration_2_alignment_becomes_3(monkeypatch):
    params = {
        "micromon_block": "tomo_sva_classify",
        "sva_mode": "1",
        "data_parent": "/tmp/parent",
        "data_set": DATASET,
        "sva_refine_iter": 2,
    }
    monkeypatch.setattr(
        "pyp.system.project_params.primary_data_parent",
        lambda value: Path(value) if value else None,
    )
    monkeypatch.setattr(
        "pyp.system.project_params.load_parameters",
        lambda path: {"sva_mode": "3", "sva_refine_iter": 2, "micromon_block": "tomo-sva-mra"},
    )
    monkeypatch.setattr("os.path.isdir", lambda path: True)
    assert resolve_sva_iteration(params) == 3
    assert params["sva_refine_iter"] == 3


def test_mode1_after_mode3_increments(monkeypatch):
    params = {
        "micromon_block": "tomo_sva_classify",
        "sva_mode": "1",
        "data_parent": "/tmp/parent",
        "data_set": DATASET,
    }
    monkeypatch.setattr(
        "pyp.system.project_params.primary_data_parent",
        lambda value: Path(value) if value else None,
    )
    monkeypatch.setattr(
        "pyp.system.project_params.load_parameters",
        lambda path: {"sva_mode": "3", "sva_refine_iter": 8, "micromon_block": "tomo-sva-mra"},
    )
    monkeypatch.setattr("os.path.isdir", lambda path: True)
    assert resolve_sva_iteration(params) == 9
    assert params["sva_refine_iter"] == 9


def test_mode2_and_mode3_copy_parent_iter(monkeypatch):
    monkeypatch.setattr(
        "pyp.system.project_params.primary_data_parent",
        lambda value: Path(value) if value else None,
    )
    monkeypatch.setattr(
        "pyp.system.project_params.load_parameters",
        lambda path: {"sva_mode": "1", "sva_refine_iter": 3, "micromon_block": "tomo-sva-classify"},
    )
    monkeypatch.setattr("os.path.isdir", lambda path: True)
    refine = {
        "micromon_block": "tomo_sva_align",
        "sva_mode": "2",
        "data_parent": "/tmp/parent",
    }
    assert resolve_sva_iteration(refine) == 3
    mra = {
        "micromon_block": "tomo_sva_mra",
        "sva_mode": "3",
        "data_parent": "/tmp/parent",
    }
    assert resolve_sva_iteration(mra) == 3


def test_legacy_iteration_not_overridden():
    params = {"micromon_block": "tomo-sva", "sva_mode": "2", "sva_refine_iter": 5}
    assert resolve_sva_iteration(params) == 5
    assert params["sva_refine_iter"] == 5


def test_stage_symlinks_maps_and_copies_averages(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent_avg = parent / "3DAVG"
    parent_avg.mkdir(parents=True)
    child = tmp_path / "child"
    child.mkdir()

    vol = parent_avg / f"{DATASET}_volumes_pre_centered_clean.txt"
    vol.write_text("number\tfile\n")
    averages = parent_avg / f"{DATASET}_iteration_002_averages.txt"
    averages.write_text("number\tkeep\tfile\n")
    mrc = parent_avg / f"{DATASET}_iteration_002_level_4_average_000.mrc"
    mrc.write_bytes(b"mrc")
    (parent_avg / "protocol").mkdir()
    (parent_avg / "protocol" / "skip.xml").write_text("<xml/>")

    monkeypatch.setattr(
        "pyp.system.project_params.primary_data_parent",
        lambda value: parent,
    )
    monkeypatch.setattr(
        "pyp.system.project_params.load_parameters",
        lambda path: {"sva_mode": "1", "sva_refine_iter": 2, "micromon_block": "tomo-sva-classify"},
    )

    params = {
        "micromon_block": "tomo_sva_align",
        "sva_mode": "2",
        "sva_refine_iter": 2,
        "sva_class_num": 4,
        "data_parent": str(parent),
        "data_set": DATASET,
    }
    stage_sva_parent_3davg(params, dest_root=child)

    child_avg = child / "3DAVG"
    dest_mrc = child_avg / mrc.name
    dest_avg = child_avg / averages.name
    dest_vol = child_avg / vol.name
    assert dest_mrc.is_symlink()
    assert dest_vol.is_symlink()
    assert dest_avg.is_file() and not dest_avg.is_symlink()
    assert dest_avg.read_text() == averages.read_text()
    assert not (child_avg / "protocol").exists()
    dest_avg.write_text("rewritten\n")
    assert averages.read_text() != "rewritten\n"


def test_resolve_volumes_falls_back_to_numbered_clean(tmp_path):
    avg = tmp_path / "3DAVG"
    avg.mkdir()
    numbered = avg / f"{DATASET}_volumes_pre_centered_clean_1.txt"
    numbered.write_text("number\tfile\n")
    found = resolve_volumes_source(avg, DATASET, 1, 1)
    assert found == numbered


def _averages_row(class_idx, flag, filename):
    cols = ["0"] * 31 + [str(flag), filename]
    cols[0] = str(class_idx)
    return "\t".join(cols) + "\n"


def test_resolve_class_selection_prefers_parameter():
    params = {"sva_class_selection": "5,1,3"}
    assert resolve_sva_class_selection(params) == [5, 1, 3]


def test_resolve_class_selection_reads_parent_file(tmp_path, monkeypatch):
    parent = tmp_path / "classify"
    parent.mkdir()
    (parent / "selected_classes.txt").write_text("2\n7\n4\n")
    monkeypatch.setattr(
        "pyp.system.project_params.primary_data_parent",
        lambda value: parent,
    )
    params = {"data_parent": str(parent), "sva_class_selection": ""}
    assert resolve_sva_class_selection(params) == [2, 7, 4]


def test_refine_remumbers_to_selected_class_count(tmp_path, monkeypatch):
    avg = tmp_path / "3DAVG"
    avg.mkdir()
    header = "number\t" + "\t".join(f"c{i}" for i in range(30)) + "\tcutOffset\tfilename\n"
    rows = "".join(
        _averages_row(
            i,
            0,
            f"{DATASET}_iteration_002_level_10_average_{i:03d}.mrc",
        )
        for i in range(10)
    )
    (avg / f"{DATASET}_iteration_002_averages.txt").write_text(header + rows)
    for i in range(10):
        (avg / f"{DATASET}_iteration_002_level_10_average_{i:03d}.mrc").write_bytes(b"mrc")
        (avg / f"{DATASET}_iteration_002_level_10_average_{i:03d}.webp").write_bytes(b"webp")

    params = {
        "micromon_block": "tomo_sva_align",
        "sva_mode": "2",
        "sva_class_num": 10,
        "sva_class_selection": "",
        "data_parent": str(tmp_path / "parent"),
    }
    (tmp_path / "parent").mkdir()
    (tmp_path / "parent" / "selected_classes.txt").write_text("5\n1\n3\n")

    monkeypatch.setattr(
        "pyp.system.project_params.primary_data_parent",
        lambda value: tmp_path / "parent",
    )
    selected = apply_sva_refine_class_selection(params, avg, DATASET, 2)

    assert selected == [5, 1, 3]
    assert params["sva_class_num"] == 3
    assert params["sva_class_selection"] == "1,2,3"
    for new_idx, old_idx in enumerate((4, 0, 2)):
        dst = avg / f"{DATASET}_iteration_002_level_3_average_{new_idx:03d}.mrc"
        src = avg / f"{DATASET}_iteration_002_level_10_average_{old_idx:03d}.mrc"
        assert dst.exists()
        assert dst.resolve() == src.resolve()
    averages = (avg / f"{DATASET}_iteration_002_averages.txt").read_text()
    assert averages.count("\n") == 4  # header + 3 rows
    assert "_level_3_average_000.mrc" in averages
    assert "_level_3_average_002.mrc" in averages
    assert "\t-1\t" in averages
    assert (tmp_path / "selected_classes.txt").read_text() == "1\n2\n3\n"


def test_legacy_refine_keeps_original_class_count(tmp_path):
    avg = tmp_path / "3DAVG"
    avg.mkdir()
    header = "number\t" + "\t".join(f"c{i}" for i in range(30)) + "\tcutOffset\tfilename\n"
    rows = "".join(
        _averages_row(
            i,
            0,
            f"{DATASET}_iteration_002_level_10_average_{i:03d}.mrc",
        )
        for i in range(10)
    )
    (avg / f"{DATASET}_iteration_002_averages.txt").write_text(header + rows)
    params = {
        "micromon_block": "tomo-sva",
        "sva_mode": "2",
        "sva_class_num": 10,
        "sva_class_selection": "5,1,3",
    }
    apply_sva_refine_class_selection(params, avg, DATASET, 2)
    assert params["sva_class_num"] == 10
    flags = [
        line.split("\t")[-2]
        for line in (avg / f"{DATASET}_iteration_002_averages.txt").read_text().splitlines()
        if line and not line.startswith("number")
    ]
    assert flags[4] == "-1"
    assert flags[0] == "1"
    assert flags[2] == "1"
    assert flags[1] == "0"


def test_stage_aliases_parent_dataset_to_child(tmp_path, monkeypatch):
    parent = tmp_path / "tomo-sva-center-parentJob"
    parent_avg = parent / "3DAVG"
    parent_avg.mkdir(parents=True)
    child = tmp_path / "tomo-sva-classify-childJob"
    child.mkdir()

    parent_dataset = parent.name
    child_dataset = child.name
    vol = parent_avg / f"{parent_dataset}_volumes_pre_centered_clean.txt"
    vol.write_text("number\tfile\n")
    (parent_avg / f"{parent_dataset}_global_average.mrc").write_bytes(b"mrc")
    (parent_avg / f"{parent_dataset}_test_metric_filtered.webp").write_bytes(b"webp")
    (parent_avg / f"{parent_dataset}_test_metric_filtered.mrc").write_bytes(b"filtered")

    monkeypatch.setattr(
        "pyp.system.project_params.primary_data_parent",
        lambda value: parent,
    )
    monkeypatch.setattr(
        "pyp.system.project_params.load_parameters",
        lambda path: {
            "sva_mode": "0",
            "sva_refine_iter": 1,
            "micromon_block": "tomo-sva-center",
            "data_set": parent_dataset,
        },
    )

    params = {
        "micromon_block": "tomo_sva_classify",
        "sva_mode": "1",
        "sva_refine_iter": 1,
        "data_parent": str(parent),
        "data_set": child_dataset,
    }
    stage_sva_parent_3davg(params, dest_root=child)

    child_avg = child / "3DAVG"
    child_vol = child_avg / f"{child_dataset}_volumes_pre_centered_clean.txt"
    assert child_vol.exists()
    assert child_vol.read_text() == "number\tfile\n"
    assert (child_avg / f"{child_dataset}_global_average.mrc").exists()
    assert (child_avg / f"{child_dataset}_test_metric_filtered.mrc").is_symlink()
    filtered_webp = child_avg / f"{child_dataset}_test_metric_filtered.webp"
    assert not filtered_webp.exists() and not filtered_webp.is_symlink()


def test_stage_list_files_from_parent(tmp_path, monkeypatch):
    parent = tmp_path / "tomo-sva-refine-parent"
    parent.mkdir()
    (parent / "tomo-sva-refine-parent.films").write_text("TS-001\nTS-002\n")
    (parent / "tomo-sva-refine-parent.micrographs").write_text("TS-001\nTS-002\n")
    child = tmp_path / "tomo-sva-mra-child"
    child.mkdir()

    monkeypatch.setattr(
        "pyp.system.project_params.iter_data_ancestor_roots",
        lambda parameter, start=None: [start or str(child), str(parent)],
    )
    monkeypatch.setattr(
        "pyp.system.project_params.load_parameters",
        lambda path: {"data_set": "tomo-sva-refine-parent"} if "refine" in str(path) else {},
    )

    params = {
        "data_parent": str(parent),
        "data_set": "tomo-sva-mra-child",
    }
    staged = stage_sva_list_files(params, dest_root=child)
    assert "tomo-sva-mra-child.films" in staged
    films = child / "tomo-sva-mra-child.films"
    assert films.is_symlink() or films.is_file()
    assert films.read_text() == "TS-001\nTS-002\n"


def _particle_row(index, class_0, filename):
    cols = ["0"] * 31 + [str(class_0), filename]
    cols[0] = str(index)
    return "\t".join(cols) + "\n"


def test_mra_remumbers_refined_subset(tmp_path, monkeypatch):
    avg = tmp_path / "3DAVG"
    avg.mkdir()
    header = "number\t" + "\t".join(f"c{i}" for i in range(30)) + "\tcutOffset\tfilename\n"
    rows = "".join(
        _averages_row(
            i,
            -1 if i == 0 else 1,
            f"{DATASET}_iteration_001_refined_level_10_average_{i:03d}.mrc",
        )
        for i in range(6)
    )
    (avg / f"{DATASET}_iteration_001_refined_averages.txt").write_text(header + rows)
    particles = header + "".join(
        _particle_row(i + 1, i % 6, f"part_{i:04d}.rec") for i in range(12)
    )
    (avg / f"{DATASET}_iteration_001_refined_classes.txt").write_text(particles)
    (avg / f"{DATASET}_iteration_001_refined_volumes.txt").write_text(particles)
    for i in range(6):
        (avg / f"{DATASET}_iteration_001_refined_level_10_average_{i:03d}.mrc").write_bytes(b"mrc")
        (avg / f"{DATASET}_iteration_001_refined_level_10_average_{i:03d}.webp").write_bytes(b"webp")

    params = {
        "micromon_block": "tomo_sva_mra",
        "sva_mode": "3",
        "sva_class_num": 10,
        "sva_class_selection": "1,2,3,5",
        "data_parent": str(tmp_path / "parent"),
    }
    monkeypatch.setattr(
        "pyp.system.project_params.primary_data_parent",
        lambda value: tmp_path / "parent",
    )
    selected = apply_sva_mra_class_selection(params, avg, DATASET, 1)

    assert selected == [1, 2, 3, 5]
    assert params["sva_class_num"] == 4
    assert params["sva_class_selection"] == "1,2,3,4"
    for new_idx, old_idx in enumerate((0, 1, 2, 4)):
        dst = avg / f"{DATASET}_iteration_001_refined_level_4_average_{new_idx:03d}.mrc"
        src = avg / f"{DATASET}_iteration_001_refined_level_10_average_{old_idx:03d}.mrc"
        assert dst.exists()
        assert dst.resolve() == src.resolve()
    averages = (avg / f"{DATASET}_iteration_001_refined_averages.txt").read_text()
    assert averages.count("\n") == 5
    assert "_refined_level_4_average_000.mrc" in averages
    assert "_refined_level_4_average_003.mrc" in averages
    classes = (avg / f"{DATASET}_iteration_001_refined_classes.txt").read_text()
    assert classes == particles
    volumes = (avg / f"{DATASET}_iteration_001_refined_volumes.txt").read_text()
    assert volumes == particles
    assert (tmp_path / "selected_classes.txt").read_text() == "1\n2\n3\n4\n"


def test_mra_aligns_every_volume_not_only_selected_classes(tmp_path, monkeypatch):
    avg = tmp_path / "3DAVG"
    avg.mkdir()
    header = "number\t" + "\t".join(f"c{i}" for i in range(30)) + "\tcutOffset\tfilename\n"
    classes = header + "".join(
        _particle_row(i + 1, i % 6, f"TS_03_spk{i:04d}.rec") for i in range(12)
    )
    volumes = header + "".join(
        _particle_row(i + 1, 0, f"TS_03_spk{i:04d}.rec") for i in range(12)
    )
    averages = "".join(
        _averages_row(
            i,
            -1 if i == 0 else 1,
            f"{DATASET}_iteration_001_refined_level_10_average_{i:03d}.mrc",
        )
        for i in range(6)
    )
    (avg / f"{DATASET}_iteration_001_refined_classes.txt").write_text(classes)
    (avg / f"{DATASET}_iteration_001_refined_volumes.txt").write_text(volumes)
    (avg / f"{DATASET}_iteration_001_refined_averages.txt").write_text(header + averages)
    for i in range(6):
        (avg / f"{DATASET}_iteration_001_refined_level_10_average_{i:03d}.mrc").write_bytes(b"mrc")

    params = {
        "micromon_block": "tomo_sva_mra",
        "sva_mode": "3",
        "sva_class_num": 10,
        "sva_class_selection": "1,2,3,5",
        "data_parent": str(tmp_path / "parent"),
    }
    monkeypatch.setattr(
        "pyp.system.project_params.primary_data_parent",
        lambda value: tmp_path / "parent",
    )
    apply_sva_mra_class_selection(params, avg, DATASET, 1)

    volume_text = (avg / f"{DATASET}_iteration_001_refined_volumes.txt").read_text()
    assert volume_text == volumes
    class_text = (avg / f"{DATASET}_iteration_001_refined_classes.txt").read_text()
    assert class_text == classes
    averages_text = (avg / f"{DATASET}_iteration_001_refined_averages.txt").read_text()
    assert averages_text.count("\n") == 5
    assert "_refined_level_4_average_000.mrc" in averages_text


def _empty_blitz(rank):
    one = "(0,-1)"
    return " x ".join([one] * rank) + "\n[ ]"


def _weights(values):
    n = len(values)
    if n == 0:
        return "(0,-1) x (0,0)\n[ ]"
    body = "\n  ".join(str(v) for v in values)
    return f"(0,{n - 1}) x (0,0)\n[ {body} ]"


def _alignments(values):
    n = len(values)
    if n == 0:
        return "(0,-1) x (0,0) x (0,0)\n[ ]"
    body = "\n  ".join(str(v) for v in values)
    return f"(0,{n - 1}) x (0,0) x (0,0)\n[ {body} ]"


def _reference(lwedge, volumes, weights, alignments):
    header = (
        f"{lwedge}\n60\n1\n0\n1\n1\n0\n"
        + "\n".join(_empty_blitz(3) for _ in range(4))
        + "\n"
        + "\n".join(_empty_blitz(2) for _ in range(2))
        + "\n"
    )
    vol_text = str(len(volumes)) + "\n" + "".join(line + "\n" for line in volumes)
    return header + vol_text + weights + "\n" + alignments + "\n"


def test_subset_averages_bin_matches_selected_particles(tmp_path):
    volumes = [f"vol{i}\tTS_03_spk{i:04d}.rec" for i in range(4)]
    text = "2" + _reference(-60, volumes, _weights([0, 1, 0, 1]), _alignments([10, 11, 12, 13]))
    text += _reference(-60, volumes, _weights([1, 0, 1, 0]), _alignments([20, 21, 22, 23]))
    path = tmp_path / "refined_averages.bin"
    path.write_text(text)

    subset_averages_bin_particles(path, [1, 3], keep_refs=1)

    out = path.read_text()
    assert out.startswith("1-60\n")
    assert "vol1\tTS_03_spk0001.rec" in out
    assert "vol3\tTS_03_spk0003.rec" in out
    assert "vol0\t" not in out
    assert "vol2\t" not in out
    assert "(0,1) x (0,0)\n[ 1 \n  1 ]" in out
    assert "(0,1) x (0,0) x (0,0)\n[ 11 \n  13 ]" in out
    assert "\n20\n" not in out and out.count("-60\n") == 1


def test_mra_reference_ready_line_is_mpi_classification():
    assert mra_reference_is_ready("Aligning 2088 volumes to 1 references:")
    assert not mra_reference_is_ready("### Aligning all volumes to new reference ###")
    assert not mra_reference_is_ready("Refining 2,088 particles from TS_03")


def test_mra_reference_publishes_when_mpi_says_alignment_started(tmp_path):
    src = tmp_path / "scratch"
    dest = tmp_path / "project" / "3DAVG"
    src.mkdir()
    dataset = "job"
    iteration = 1
    unfiltered, filtered = (
        src / f"{dataset}_iteration_001_refined_selected_average_0.mrc",
        src / f"{dataset}_iteration_001_refined_selected_average_0_filtered.mrc",
    )
    unfiltered.write_bytes(b"u" * 2048)
    filtered.write_bytes(b"f" * 4096)
    made = []

    def thumbnail(mrc_path, webp_path):
        made.append(Path(mrc_path).name)
        Path(webp_path).write_bytes(b"webp-" + Path(mrc_path).name.encode())

    assert not mra_reference_is_ready("writing reference")
    assert publish_mra_reference(
        src, dest, dataset, iteration, make_thumbnail=thumbnail
    ) == "published"
    assert made == [unfiltered.name, filtered.name]
    assert (dest / unfiltered.name).read_bytes() == unfiltered.read_bytes()
    assert (dest / filtered.name).read_bytes() == filtered.read_bytes()
    assert (dest / unfiltered.with_suffix(".webp").name).is_file()
    assert (dest / filtered.with_suffix(".webp").name).is_file()

    assert publish_mra_reference(
        src, dest, dataset, iteration, make_thumbnail=thumbnail
    ) == "already"
    assert made == [unfiltered.name, filtered.name]


def test_tilt_series_name_from_particle_suffix():
    assert tilt_series_name_from_particle("TS_03_spk0000.rec") == "TS_03"
    assert tilt_series_name_from_particle(
        "/data/sva/TS_001_vir0002_spk0010.mrc"
    ) == "TS_001"
    assert tilt_series_name_from_particle("TS_03_spk0000.mrcs") == "TS_03"


def _class_list(prefix, n, level):
    header = "number\t" + "\t".join(f"c{i}" for i in range(30)) + "\tcutOffset\tfilename\n"
    rows = "".join(
        _averages_row(i, 0, f"{prefix}_level_{level}_average_{i:03d}.mrc")
        for i in range(n)
    )
    return header + rows


def test_prepare_mode2_reference_uses_the_maps_classification(tmp_path):
    avg = tmp_path / "3DAVG"
    avg.mkdir()
    upstream = tmp_path / "older" / "3DAVG"
    upstream.mkdir(parents=True)
    dataset = "childjob"
    real_prefix = "older_iteration_002"
    real_mrc = upstream / f"{real_prefix}_level_40_average_033.mrc"
    real_mrc.write_bytes(b"mrc-bytes")
    (upstream / f"{real_prefix}_averages.bin").write_text("40\n")
    (upstream / f"{real_prefix}_averages.txt").write_text(_class_list(real_prefix, 40, 40))

    local_mrc = avg / f"{dataset}_iteration_002_level_40_average_033.mrc"
    local_mrc.symlink_to(real_mrc)
    short_bin = tmp_path / "short_averages.bin"
    short_bin.write_text("20\n")
    local_bin = avg / f"{dataset}_iteration_002_averages.bin"
    local_bin.symlink_to(short_bin)
    (avg / f"{dataset}_iteration_002_averages.txt").write_text(_class_list("short", 20, 40))

    mrc_out, bin_out = prepare_mode2_reference(
        avg, dataset, 2, 40, [34, 1, 2], keep_map=True
    )

    assert Path(mrc_out).is_file() and not Path(mrc_out).is_symlink()
    assert Path(mrc_out).read_bytes() == b"mrc-bytes"
    assert real_mrc.read_bytes() == b"mrc-bytes"
    upstream_txt = upstream / f"{real_prefix}_averages.txt"
    assert "\t-1\t" not in upstream_txt.read_text()
    assert Path(bin_out).is_file() and not Path(bin_out).is_symlink()
    assert Path(bin_out).read_text() == "40\n"
    assert short_bin.read_text() == "20\n"
    flags = [
        line.split("\t")[-2]
        for line in (avg / f"{dataset}_iteration_002_averages.txt").read_text().splitlines()
        if line and not line.startswith("number")
    ]
    assert len(flags) == 40
    assert flags[33] == "-1"
    assert flags[0] == "1"
    assert flags[1] == "1"
    assert flags[2] == "0"


def test_prepare_mode2_reference_rejects_a_short_bin(tmp_path):
    avg = tmp_path / "3DAVG"
    avg.mkdir()
    dataset = "childjob"
    mrc = avg / f"{dataset}_iteration_002_level_40_average_033.mrc"
    mrc.write_bytes(b"mrc")
    (avg / f"{dataset}_iteration_002_averages.bin").write_text("20\n")
    try:
        prepare_mode2_reference(avg, dataset, 2, 40, [34], keep_map=True)
    except ValueError as exc:
        assert "Class 34" in str(exc)
        assert "20" in str(exc)
    else:
        raise AssertionError("expected ValueError")
    assert mrc.read_bytes() == b"mrc"


def test_detach_output_symlinks_keeps_mode2_inputs(tmp_path):
    avg = tmp_path / "3DAVG"
    avg.mkdir()
    dataset = "childjob"
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    (upstream / "refined.bin").write_text("refined")
    (upstream / "averages.bin").write_text("40\n")
    (upstream / "class.mrc").write_bytes(b"mrc")
    refined = avg / f"{dataset}_iteration_002_refined_averages.bin"
    averages = avg / f"{dataset}_iteration_002_averages.bin"
    class_map = avg / f"{dataset}_iteration_002_level_40_average_000.mrc"
    refined.symlink_to(upstream / "refined.bin")
    averages.symlink_to(upstream / "averages.bin")
    class_map.symlink_to(upstream / "class.mrc")

    removed = detach_output_symlinks(avg, dataset, 2, "2")
    assert refined.name in removed
    assert not refined.exists() and not refined.is_symlink()
    assert averages.is_symlink()
    assert class_map.is_symlink()
    assert (upstream / "refined.bin").read_text() == "refined"

    removed = detach_output_symlinks(avg, dataset, 2, "1")
    assert averages.name in removed
    assert class_map.name in removed
    assert not averages.exists()
    assert (upstream / "averages.bin").read_text() == "40\n"


def _parent_with_volumes(tmp_path, name="tomo-subvol-extract-abc"):
    parent = tmp_path / name
    (parent / "frealign").mkdir(parents=True)
    sub_volume = parent / "sva" / "tilt_spk0001.rec"
    sub_volume.parent.mkdir()
    sub_volume.write_text("")
    volumes = parent / "frealign" / f"{name}_original_volumes.txt"
    volumes.write_text("number\tlwedge\tfilename\n1\t-60\t" + str(sub_volume) + "\n")
    return parent, volumes


def test_mode0_parfile_auto_uses_the_parents_volumes(tmp_path):
    parent, volumes = _parent_with_volumes(tmp_path)
    block = tmp_path / "tomo-sva-center-xyz"
    block.mkdir()
    for value in ("auto", "", None):
        params = {"data_set": "tomo-sva-center-xyz", "data_parent": str(parent), "sva_parfile": value}
        dest = link_mode0_parfile(params, dest_root=block)
        assert dest.resolve() == volumes.resolve()


def test_mode0_parfile_auto_without_parent_volumes_says_what_to_do(tmp_path):
    parent = tmp_path / "tomo-subvol-extract-abc"
    parent.mkdir()
    params = {"data_set": "center", "data_parent": str(parent), "sva_parfile": "auto"}
    try:
        link_mode0_parfile(params, dest_root=tmp_path / "center")
    except AssertionError as error:
        assert "original_volumes.txt" in str(error) and "auto" in str(error)
    else:
        raise AssertionError("expected an AssertionError")


def test_mode0_parfile_keeps_a_chosen_file(tmp_path):
    _, volumes = _parent_with_volumes(tmp_path, "chosen")
    params = {"data_set": "center", "data_parent": str(tmp_path / "elsewhere"), "sva_parfile": str(volumes)}
    dest = link_mode0_parfile(params, dest_root=tmp_path / "center")
    assert dest.resolve() == volumes.resolve()


def _stage_parent_for_rerun(tmp_path, monkeypatch, mode, parent_block):
    parent = tmp_path / "tomo-sva-parent"
    parent_avg = parent / "3DAVG"
    parent_avg.mkdir(parents=True)
    child = tmp_path / "tomo-sva-child"
    child.mkdir()
    header = "number\t" + "\t".join(f"c{i}" for i in range(30)) + "\tcutOffset\tfilename\n"
    kind = "refined_level" if mode == "3" else "level"
    table = "refined_averages" if mode == "3" else "averages"
    rows = "".join(
        _averages_row(i, -1 if i == 0 else 1, f"{parent.name}_iteration_001_{kind}_6_average_{i:03d}.mrc")
        for i in range(6)
    )
    (parent_avg / f"{parent.name}_iteration_001_{table}.txt").write_text(header + rows)
    particles = header + "".join(_particle_row(i + 1, i % 6, f"part_{i:04d}.rec") for i in range(12))
    for name in ("refined_classes", "refined_volumes", "volumes"):
        (parent_avg / f"{parent.name}_iteration_001_{name}.txt").write_text(particles)
    for i in range(6):
        (parent_avg / f"{parent.name}_iteration_001_{kind}_6_average_{i:03d}.mrc").write_bytes(b"mrc")

    monkeypatch.setattr("pyp.system.project_params.primary_data_parent", lambda value: parent)
    monkeypatch.setattr(
        "pyp.system.project_params.load_parameters",
        lambda path: {"micromon_block": parent_block, "sva_refine_iter": 1, "data_set": parent.name},
    )
    return parent, child


def _rerun_params(parent, child, mode, block):
    return {
        "micromon_block": block,
        "sva_mode": mode,
        "sva_refine_iter": 1,
        "sva_class_num": 6,
        "sva_class_selection": "2,4,5",
        "data_parent": str(parent),
        "data_set": child.name,
    }


def test_mra_rerun_starts_again_from_the_parent_classes(tmp_path, monkeypatch):
    # Stockholm 2026: an MRA block whose first runs stopped after the class selection
    # failed on the next run with "refined_averages.txt has no class 4 (only 3 classes)"
    parent, child = _stage_parent_for_rerun(tmp_path, monkeypatch, "3", "tomo-sva-refine")
    for _ in range(2):
        params = _rerun_params(parent, child, "3", "tomo-sva-mra")
        stage_sva_parent_3davg(params, dest_root=child)
        selected = apply_sva_mra_class_selection(params, child / "3DAVG", child.name, 1)
        assert selected == [2, 4, 5]
        assert params["sva_class_num"] == 3
        averages = (child / "3DAVG" / f"{child.name}_iteration_001_refined_averages.txt").read_text()
        assert averages.count("\n") == 4
    parent_averages = parent / "3DAVG" / f"{parent.name}_iteration_001_refined_averages.txt"
    assert parent_averages.read_text().count("\n") == 7


def test_refine_rerun_starts_again_from_the_parent_classes(tmp_path, monkeypatch):
    parent, child = _stage_parent_for_rerun(tmp_path, monkeypatch, "2", "tomo-sva-classify")
    for _ in range(2):
        params = _rerun_params(parent, child, "2", "tomo-sva-align")
        stage_sva_parent_3davg(params, dest_root=child)
        selected = apply_sva_refine_class_selection(params, child / "3DAVG", child.name, 1)
        assert selected == [2, 4, 5]
        assert params["sva_class_num"] == 3
        averages = (child / "3DAVG" / f"{child.name}_iteration_001_averages.txt").read_text()
        assert averages.count("\n") == 4
    parent_averages = parent / "3DAVG" / f"{parent.name}_iteration_001_averages.txt"
    assert parent_averages.read_text().count("\n") == 7
