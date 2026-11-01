import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.relion import relion5


def _particle_star(path, class_nums):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(f"img{i:03d}.mrcs {cls}" for i, cls in enumerate(class_nums, start=1))
    path.write_text(
        "data_particles\n\nloop_\n_rlnImageName #1\n_rlnClassNumber #2\n" + rows + "\n",
        encoding="utf-8",
    )


def test_class2d_nr_split_vdam_only():
    assert relion5.class2d_nr_split({"relion_classify_optimize_optimizer": "em", "relion_classify_optimize_nr_split": 3}) == 1
    assert relion5.class2d_nr_split({"relion_classify_optimize_optimizer": "vdam", "relion_classify_optimize_nr_split": 3}) == 3
    assert relion5.class2d_nr_split({"relion_classify_optimize_optimizer": "vdam"}) == 1
    assert relion5.class2d_nr_split({"relion_classify_optimize_optimizer": "vdam", "relion_classify_optimize_nr_split": 99}) == 16


def test_extract_bg_radius_uses_box_only():
    assert relion5._extract_bg_radius({"extract_box": 256, "relion_classify_optimize_particle_diameter": 999}) == 96
    with pytest.raises(Exception, match="box size"):
        relion5._extract_bg_radius({})


def test_class2d_refuses_to_extract_when_star_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(Exception, match="Particle Extraction"):
        relion5._class2d_input_particles({})


def test_class2d_split_particles_star_accepts_relion_padding(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("Select").mkdir()
    Path("Select/particles_split00002.star").write_text("data_\n", encoding="utf-8")
    assert relion5.class2d_split_particles_star(2) == "Select/particles_split00002.star"
    Path("Select/particles_split1.star").write_text("data_\n", encoding="utf-8")
    assert relion5.class2d_split_particles_star(1) == "Select/particles_split1.star"


def test_link_missing_relion_files_tolerates_create_race(tmp_path, monkeypatch):
    src = tmp_path / "src"
    dest = tmp_path / "dest"
    src.mkdir()
    dest.mkdir()
    (src / "autopick.star").write_text("data_\n", encoding="utf-8")

    def boom(*args, **kwargs):
        raise FileExistsError("File exists")

    monkeypatch.setattr(relion5, "symlink_relative", boom)
    relion5._link_missing_relion_files(src, dest)


def test_split_class2d_particles_prepares_workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    called = []
    monkeypatch.setattr(relion5, "prepare_class2d_workspace", lambda p: called.append("prep"))
    monkeypatch.setattr(relion5, "_link_relion_subfolder", lambda *a, **k: None)
    monkeypatch.setattr(relion5, "_class2d_input_particles", lambda p: "Extract/particles.star")
    monkeypatch.setattr(relion5, "get_relion_path", lambda *args, **kwargs: "/opt/relion/bin")
    monkeypatch.setattr(relion5.local_run, "stream_shell_command", lambda command: called.append(command))
    Path("relion/Select").mkdir(parents=True)
    relion5.split_class2d_particles({
        "relion_classify_optimize_optimizer": "vdam",
        "relion_classify_optimize_nr_split": 2,
    })
    assert called[0] == "prep"
    assert "relion_star_handler" in called[1]
    assert "--split" in called[1]


def test_class2d_split_index_from_argv(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pyp", "--file", "split4"])
    monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
    assert relion5.class2d_split_index_from_argv() == 4
    monkeypatch.setattr(sys, "argv", ["pyp"])
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    assert relion5.class2d_split_index_from_argv() == 2


def test_missing_class2d_splits_and_manifest(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parameters = {
        "relion_classify_optimize_optimizer": "vdam",
        "relion_classify_optimize_nr_split": 3,
    }
    Path("log").mkdir()
    Path("relion/Class2D/split1").mkdir(parents=True)
    Path("relion/Class2D/split2").mkdir(parents=True)
    Path("relion/Class2D/split1/run_it200_optimiser.star").write_text("data_\n", encoding="utf-8")
    Path("log/split1.log").write_text("nextPYP (relion_classify) finished successfully\n", encoding="utf-8")
    Path("log/split2.log").write_text("failed\n", encoding="utf-8")
    assert relion5.missing_class2d_splits(parameters) == [2, 3]
    relion5.write_class2d_splits_manifest(parameters)
    assert Path("relion/Class2D/splits.txt").read_text(encoding="utf-8") == "1\n2\n3\n"


def test_combine_selected_split_particles_runs_relion_star_handler(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    commands = []
    monkeypatch.setattr(relion5, "get_relion_path", lambda *args, **kwargs: "/opt/relion/bin")
    monkeypatch.setattr(relion5.local_run, "stream_shell_command", lambda command: commands.append(command))

    for split, classes in ((1, [1, 1, 2]), (2, [2, 3, 3]), (3, [1, 3])):
        _particle_star(f"relion/Class2D/split{split}/run_it200_data.star", classes)
        Path(f"relion/Select/selected_classes_split{split}.txt").parent.mkdir(parents=True, exist_ok=True)
        Path(f"relion/Select/selected_classes_split{split}.txt").write_text("1\n3\n", encoding="utf-8")

    Path("relion/JoinStar").mkdir(parents=True, exist_ok=True)
    Path("relion/JoinStar/join_particles.star").write_text(
        "data_particles\n\nloop_\n_rlnImageName #1\nimg001.mrcs\n",
        encoding="utf-8",
    )

    relion5.combine_selected_split_particles({}, 3)

    assert len(commands) == 1
    command = commands[0]
    assert "relion_star_handler --combine" in command
    assert "--check_duplicates rlnImageName" in command
    assert "Select/split1/particles.star" in command
    assert "Select/split2/particles.star" in command
    assert "Select/split3/particles.star" in command
    assert "--o JoinStar/join_particles.star" in command
    select = Path("relion/Select/particles.star")
    assert select.is_symlink() or select.is_file()
    assert relion5._star_particle_count(Path("relion/Select/split1/particles.star")) == 2
    assert relion5._star_particle_count(Path("relion/Select/split2/particles.star")) == 2
    assert relion5._star_particle_count(Path("relion/Select/split3/particles.star")) == 2


def test_filter_star_drops_unselected_classes(tmp_path):
    src = tmp_path / "in.star"
    dest = tmp_path / "out.star"
    _particle_star(src, [1, 2, 2, 3])
    kept = relion5._filter_star_by_class_numbers(src, dest, [2])
    assert kept == 2
    assert relion5._star_particle_count(dest) == 2


def test_extract_first_uses_coord_list(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYP_SCRATCH", raising=False)
    Path("AutoPick").mkdir()
    Path("AutoPick/micrographs_autopick.star").write_text(
        "data_micrographs\n\nloop_\n_rlnMicrographName #1\nMicrographs/micA.mrc\n",
        encoding="utf-8",
    )
    Path("AutoPick/autopick.star").write_text("data_\n", encoding="utf-8")
    commands = []
    monkeypatch.setattr(relion5, "_link_relion_subfolder_files_from_ancestors", lambda *a, **k: None)
    monkeypatch.setattr(relion5, "_extract_has_class_selection", lambda p: False)
    def fake_run(command):
        commands.append(command)
        Path("Extract/Micrographs").mkdir(parents=True, exist_ok=True)
        Path("Extract/Micrographs/micA_extract.star").write_text(
            "data_images\n\nloop_\n_rlnImageName #1\n", encoding="utf-8"
        )
    monkeypatch.setattr(relion5.local_run, "stream_shell_command", fake_run)
    relion5.extract({"extract_box": 256, "extract_bin": 4}, micrograph="micA")
    assert commands
    assert "--coord_list AutoPick/autopick.star" in commands[0]
    assert "--reextract_data_star" not in commands[0]
    assert "relion_preprocess_mpi" not in commands[0]
    assert Path("Extract").is_dir()


def test_extract_reextract_uses_select_star(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYP_SCRATCH", raising=False)
    Path("Select").mkdir()
    Path("AutoPick").mkdir()
    Path("AutoPick/micrographs_autopick.star").write_text(
        "data_micrographs\n\nloop_\n_rlnMicrographName #1\nMicrographs/micA.mrc\n",
        encoding="utf-8",
    )
    _particle_star("Select/particles.star", [1, 2])
    commands = []
    monkeypatch.setattr(relion5, "_link_relion_subfolder_files_from_ancestors", lambda *a, **k: None)
    monkeypatch.setattr(relion5, "_link_relion_subfolder", lambda *a, **k: Path("Select"))
    monkeypatch.setattr(relion5, "_extract_has_class_selection", lambda p: True)
    monkeypatch.setattr(relion5, "_find_select_particles_star", lambda p: Path("Select/particles.star"))
    def fake_run(command):
        commands.append(command)
        Path("Extract/Micrographs").mkdir(parents=True, exist_ok=True)
        Path("Extract/Micrographs/micA_extract.star").write_text(
            "data_images\n\nloop_\n_rlnImageName #1\n", encoding="utf-8"
        )
    monkeypatch.setattr(relion5.local_run, "stream_shell_command", fake_run)
    relion5.extract({"extract_box": 256, "extract_bin": 1}, micrograph="micA")
    assert "--reextract_data_star" in commands[0]


def test_class2d_split_swarm_file(tmp_path, monkeypatch):
    from pyp.system import slurm

    monkeypatch.chdir(tmp_path)
    Path("swarm").mkdir()
    monkeypatch.setattr(slurm, "relion_wants_gpu", lambda p: False)
    monkeypatch.setattr(slurm, "run_pyp", lambda **k: "pyp")
    name = slurm.create_class2d_split_swarm_file({"slurm_tasks": 1}, [1, 3])
    text = Path("swarm") / name
    lines = text.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "--file 'split1'" in lines[0]
    assert "--file 'split3'" in lines[1]
    assert f"cd '{tmp_path}'" in lines[0]
    assert "/swarm'" not in lines[0]
    assert "--path" not in lines[0]


def _class2d_optimiser(directory, iteration, stack_rel):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"run_it{iteration:03d}"
    (directory / f"{stem}_optimiser.star").write_text("data_\n", encoding="utf-8")
    (directory / f"{stem}_model.star").write_text(
        f"00000001@{stack_rel}\n",
        encoding="utf-8",
    )
    stack = directory / f"{stem}_classes.mrcs"
    stack.write_bytes(b"mrcs")
    return stack


def test_write_helix_class_averages_unsplit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _class2d_optimiser("relion/Class2D", 10, "Class2D/run_it010_classes.mrcs")
    Path("relion/Select").mkdir(parents=True)
    Path("relion/Select/selected_classes.txt").write_text("1\n3\n", encoding="utf-8")

    dest = relion5._write_helix_class_averages_star({}, Path("relion/HelixInimodel2d/class_averages.star"))
    text = dest.read_text(encoding="utf-8")
    assert "00000001@Class2D/run_it010_classes.mrcs" in text
    assert "00000003@Class2D/run_it010_classes.mrcs" in text
    assert "split" not in text


def test_write_helix_class_averages_uses_each_split(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("relion/Class2D").mkdir(parents=True)
    Path("relion/Class2D/splits.txt").write_text("1\n2\n", encoding="utf-8")
    _class2d_optimiser(
        "relion/Class2D/split1", 200, "Class2D/split1/run_it200_classes.mrcs"
    )
    _class2d_optimiser(
        "relion/Class2D/split2", 190, "Class2D/split2/run_it190_classes.mrcs"
    )
    _class2d_optimiser(
        "relion/Class2D/split2", 200, "Class2D/split2/run_it200_classes.mrcs"
    )
    Path("relion/Select").mkdir(parents=True)
    Path("relion/Select/selected_classes.txt").write_text("85\n86\n", encoding="utf-8")
    Path("relion/Select/selected_classes_split1.txt").write_text("85\n86\n", encoding="utf-8")
    Path("relion/Select/selected_classes_split2.txt").write_text("8\n17\n", encoding="utf-8")

    dest = relion5._write_helix_class_averages_star({}, Path("relion/HelixInimodel2d/class_averages.star"))
    text = dest.read_text(encoding="utf-8")
    assert "00000085@Class2D/split1/run_it200_classes.mrcs" in text
    assert "00000086@Class2D/split1/run_it200_classes.mrcs" in text
    assert "00000008@Class2D/split2/run_it200_classes.mrcs" in text
    assert "00000017@Class2D/split2/run_it200_classes.mrcs" in text
    assert "00000085@Class2D/split2/" not in text
    assert "run_it190_classes.mrcs" not in text


def test_write_helix_class_averages_keeps_split_through_symlink(tmp_path, monkeypatch):
    upstream = tmp_path / "upstream"
    block = tmp_path / "block"
    _class2d_optimiser(
        upstream / "relion/Class2D/split1", 200, "Class2D/split1/run_it200_classes.mrcs"
    )
    _class2d_optimiser(
        upstream / "relion/Class2D/split2", 200, "Class2D/split2/run_it200_classes.mrcs"
    )
    (upstream / "relion/Class2D/splits.txt").write_text("1\n2\n", encoding="utf-8")
    (block / "relion").mkdir(parents=True)
    (block / "relion/Class2D").symlink_to(upstream / "relion/Class2D")
    select = block / "relion/Select"
    select.mkdir()
    (select / "selected_classes.txt").write_text("85\n", encoding="utf-8")
    (select / "selected_classes_split1.txt").write_text("85\n", encoding="utf-8")
    (select / "selected_classes_split2.txt").write_text("8\n", encoding="utf-8")
    monkeypatch.chdir(block)

    dest = relion5._write_helix_class_averages_star({}, Path("relion/HelixInimodel2d/class_averages.star"))
    text = dest.read_text(encoding="utf-8")
    assert "00000085@Class2D/split1/run_it200_classes.mrcs" in text
    assert "00000008@Class2D/split2/run_it200_classes.mrcs" in text
    assert "upstream" not in text
    assert "00000085@Class2D/run_it200_classes.mrcs" not in text


def test_write_select_class_averages_uses_shared_list_for_each_split(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("relion/Class2D").mkdir(parents=True)
    Path("relion/Class2D/splits.txt").write_text("1\n2\n", encoding="utf-8")
    _class2d_optimiser(
        "relion/Class2D/split1", 200, "Class2D/split1/run_it200_classes.mrcs"
    )
    _class2d_optimiser(
        "relion/Class2D/split2", 200, "Class2D/split2/run_it200_classes.mrcs"
    )
    Path("relion/Select").mkdir(parents=True)
    Path("relion/Select/selected_classes.txt").write_text("6\n41\n", encoding="utf-8")
    Path("relion/Select/class_averages.star").write_text(
        "00000041@Class2D/run_it200_classes.mrcs\n",
        encoding="utf-8",
    )

    dest = relion5._write_select_class_averages_star({})
    text = dest.read_text(encoding="utf-8")
    assert dest == Path("relion/Select/class_averages.star")
    assert "00000006@Class2D/split1/run_it200_classes.mrcs" in text
    assert "00000041@Class2D/split1/run_it200_classes.mrcs" in text
    assert "00000006@Class2D/split2/run_it200_classes.mrcs" in text
    assert "00000041@Class2D/split2/run_it200_classes.mrcs" in text
    assert "00000041@Class2D/run_it200_classes.mrcs" not in text


def test_write_select_class_averages_prefers_per_split_lists(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("relion/Class2D").mkdir(parents=True)
    Path("relion/Class2D/splits.txt").write_text("1\n2\n", encoding="utf-8")
    _class2d_optimiser(
        "relion/Class2D/split1", 200, "Class2D/split1/run_it200_classes.mrcs"
    )
    _class2d_optimiser(
        "relion/Class2D/split2", 200, "Class2D/split2/run_it200_classes.mrcs"
    )
    Path("relion/Select").mkdir(parents=True)
    Path("relion/Select/selected_classes.txt").write_text("1\n2\n", encoding="utf-8")
    Path("relion/Select/selected_classes_split1.txt").write_text("85\n", encoding="utf-8")
    Path("relion/Select/selected_classes_split2.txt").write_text("8\n", encoding="utf-8")

    text = relion5._write_select_class_averages_star({}).read_text(encoding="utf-8")
    assert "00000085@Class2D/split1/run_it200_classes.mrcs" in text
    assert "00000008@Class2D/split2/run_it200_classes.mrcs" in text
    assert "00000001@Class2D/split1/" not in text


def test_write_helix_class_averages_requires_split_selections(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("relion/Class2D").mkdir(parents=True)
    Path("relion/Class2D/splits.txt").write_text("1\n2\n", encoding="utf-8")
    _class2d_optimiser(
        "relion/Class2D/split1", 200, "Class2D/split1/run_it200_classes.mrcs"
    )
    _class2d_optimiser(
        "relion/Class2D/split2", 200, "Class2D/split2/run_it200_classes.mrcs"
    )
    Path("relion/Select").mkdir(parents=True)
    Path("relion/Select/selected_classes.txt").write_text("85\n86\n", encoding="utf-8")

    with pytest.raises(Exception, match="selected_classes_split1.txt"):
        relion5._write_helix_class_averages_star({}, Path("relion/HelixInimodel2d/class_averages.star"))
