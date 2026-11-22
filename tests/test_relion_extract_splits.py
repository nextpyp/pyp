import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.relion import relion5


def _optics_micrographs_star(path, names, pixel=0.84):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(f"Micrographs/{name}.mrc 1" for name in names)
    path.write_text(
        f"""# version 50001

data_optics

loop_
_rlnOpticsGroupName #1
_rlnOpticsGroup #2
_rlnMicrographOriginalPixelSize #3
_rlnVoltage #4
_rlnSphericalAberration #5
_rlnAmplitudeContrast #6
_rlnMicrographPixelSize #7
opticsGroup1            1     {pixel:.6f}   300.000000     2.700000     0.100000     {pixel:.6f}

# version 50001

data_micrographs

loop_
_rlnMicrographName #1
_rlnOpticsGroup #2
{rows}
""",
        encoding="utf-8",
    )


def _particle_star(path, names_and_classes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(
        f"0000000{i}@Extract/Micrographs/{name}.mrcs Micrographs/{name}.mrc {cls}"
        for i, (name, cls) in enumerate(names_and_classes, start=1)
    )
    path.write_text(
        "data_particles\n\nloop_\n_rlnImageName #1\n_rlnMicrographName #2\n_rlnClassNumber #3\n"
        + rows
        + "\n",
        encoding="utf-8",
    )


def _extract_star(path, name, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(
        f" {x:.1f} {y:.1f} {i:08d}@Extract/Micrographs/{name}.mrcs Micrographs/{name}.mrc            1"
        for i, (x, y) in enumerate(rows, start=1)
    )
    path.write_text(
        f"""# version 50001

data_images

loop_
_rlnCoordinateX #1
_rlnCoordinateY #2
_rlnImageName #3
_rlnMicrographName #4
_rlnOpticsGroup #5
{body}
""",
        encoding="utf-8",
    )


def _write_empty_extract_star(name):
    Path("Extract/Micrographs").mkdir(parents=True, exist_ok=True)
    Path("Extract/Micrographs", f"{name}_extract.star").write_text(
        "data_images\n\nloop_\n_rlnImageName #1\n", encoding="utf-8"
    )


def _fake_extract_run(commands):
    def _run(command):
        commands.append(command)
        _write_empty_extract_star("micA")
    return _run


def _success_log(name):
    Path("log").mkdir(exist_ok=True)
    Path("log", f"{name}.log").write_text(
        "nextPYP (relion_extract) finished successfully\n", encoding="utf-8"
    )


def test_extract_first_uses_coord_list(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYP_SCRATCH", raising=False)
    _optics_micrographs_star("AutoPick/micrographs_autopick.star", ["micA", "micB"])
    Path("AutoPick/autopick.star").write_text("data_\n", encoding="utf-8")
    commands = []
    monkeypatch.setattr(relion5, "_link_relion_subfolder_files_from_ancestors", lambda *a, **k: None)
    monkeypatch.setattr(relion5, "_extract_has_class_selection", lambda p: False)
    monkeypatch.setattr(relion5.local_run, "stream_shell_command", _fake_extract_run(commands))
    relion5.extract({"extract_box": 256, "extract_bin": 4}, micrograph="micA")
    assert commands
    command = commands[0]
    assert "relion_preprocess " in command or command.endswith("relion_preprocess") or "/relion_preprocess " in command
    assert "relion_preprocess_mpi" not in command
    assert "--j" not in command
    assert "--coord_list AutoPick/autopick.star" in command
    assert "--reextract_data_star" not in command
    assert "--part_star Extract/Micrographs/micA_extract.star" in command
    assert "--i Extract/tmp/micA_mics.star" in command
    mics = Path("Extract/tmp/micA_mics.star").read_text(encoding="utf-8")
    assert "micA.mrc" in mics
    assert "micB.mrc" not in mics


def test_extract_reextract_subsets_select_star(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYP_SCRATCH", raising=False)
    _optics_micrographs_star("AutoPick/micrographs_autopick.star", ["micA", "micB"])
    _particle_star("Select/particles.star", [("micA", 1), ("micB", 2), ("micA", 1)])
    commands = []
    monkeypatch.setattr(relion5, "_link_relion_subfolder_files_from_ancestors", lambda *a, **k: None)
    monkeypatch.setattr(relion5, "_link_relion_subfolder", lambda *a, **k: Path("Select"))
    monkeypatch.setattr(relion5, "_extract_has_class_selection", lambda p: True)
    monkeypatch.setattr(relion5, "_find_select_particles_star", lambda p: Path("Select/particles.star"))
    monkeypatch.setattr(relion5.local_run, "stream_shell_command", _fake_extract_run(commands))
    relion5.extract({"extract_box": 256, "extract_bin": 1}, micrograph="micA")
    assert "--reextract_data_star Extract/tmp/micA_select.star" in commands[0]
    select = Path("Extract/tmp/micA_select.star").read_text(encoding="utf-8")
    assert "micA.mrc" in select
    assert "micB.mrc" not in select


def test_extract_copies_micrograph_to_local_scratch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("PYP_SCRATCH", str(scratch))
    _optics_micrographs_star("AutoPick/micrographs_autopick.star", ["micA"])
    Path("AutoPick/autopick.star").write_text("data_\n", encoding="utf-8")
    Path("Micrographs").mkdir()
    Path("Micrographs/micA.mrc").write_bytes(b"micrograph-bytes")
    copied = {}

    def fake_run(command):
        copied["cwd"] = Path.cwd()
        copied["local_mic"] = (Path.cwd() / "Micrographs" / "micA.mrc").read_bytes()
        Path("Extract/Micrographs").mkdir(parents=True, exist_ok=True)
        Path("Extract/Micrographs/micA.mrcs").write_bytes(b"stack")
        Path("Extract/Micrographs/micA_extract.star").write_text("data_images\n")

    monkeypatch.setattr(relion5, "_link_relion_subfolder_files_from_ancestors", lambda *a, **k: None)
    monkeypatch.setattr(relion5, "_extract_has_class_selection", lambda p: False)
    monkeypatch.setattr(relion5.local_run, "stream_shell_command", fake_run)
    relion5.extract({"extract_box": 256, "extract_bin": 4}, micrograph="micA")
    assert copied["cwd"] == scratch / "micA"
    assert copied["local_mic"] == b"micrograph-bytes"
    assert Path("Extract/Micrographs/micA.mrcs").read_bytes() == b"stack"
    assert Path("Extract/Micrographs/micA_extract.star").read_text() == "data_images\n"
    assert not (scratch / "micA").exists()


def test_extract_asserts_missing_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYP_SCRATCH", raising=False)
    _optics_micrographs_star("AutoPick/micrographs_autopick.star", ["micA"])
    Path("AutoPick/autopick.star").write_text("data_\n", encoding="utf-8")
    monkeypatch.setattr(relion5, "_link_relion_subfolder_files_from_ancestors", lambda *a, **k: None)
    monkeypatch.setattr(relion5, "_extract_has_class_selection", lambda p: False)
    monkeypatch.setattr(relion5.local_run, "stream_shell_command", lambda command: None)
    with pytest.raises(AssertionError, match="did not write"):
        relion5.extract({"extract_box": 256, "extract_bin": 4}, micrograph="micA")


def test_extract_requires_micrograph(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["pyp"])
    with pytest.raises(Exception, match="--file"):
        relion5.extract({"extract_box": 256})


def test_extract_micrograph_name_from_argv(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pyp", "--file", "raw/micA.mrc"])
    assert relion5.extract_micrograph_name_from_argv() == "micA"


def test_micrograph_basename_keeps_dots_in_timestamp():
    name = "2026-02-07_01.57.54_Fast2_2_01677_X+0Y-1-0"
    assert relion5._micrograph_basename(name) == name
    assert relion5._micrograph_basename(f"Micrographs/{name}.mrc") == name
    assert relion5._micrograph_basename(relion5._micrograph_basename(name)) == name


def test_extract_finds_dotted_micrograph_name(tmp_path, monkeypatch):
    name = "2026-02-07_01.57.54_Fast2_2_01677_X+0Y-1-0"
    monkeypatch.chdir(tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("PYP_SCRATCH", str(scratch))
    monkeypatch.setattr(sys, "argv", ["pyp", "--file", name])
    _optics_micrographs_star("AutoPick/micrographs_autopick.star", [name])
    Path("AutoPick/autopick.star").write_text("data_\n", encoding="utf-8")
    Path("Micrographs").mkdir()
    Path("Micrographs", f"{name}.mrc").write_bytes(b"micrograph-bytes")
    seen = {}

    def fake_run(command):
        seen["cwd"] = Path.cwd()
        seen["local_mic"] = (Path.cwd() / "Micrographs" / f"{name}.mrc").read_bytes()
        Path("Extract/Micrographs").mkdir(parents=True, exist_ok=True)
        Path("Extract/Micrographs", f"{name}_extract.star").write_text("data_images\n", encoding="utf-8")

    monkeypatch.setattr(relion5, "_link_relion_subfolder_files_from_ancestors", lambda *a, **k: None)
    monkeypatch.setattr(relion5, "_extract_has_class_selection", lambda p: False)
    monkeypatch.setattr(relion5.local_run, "stream_shell_command", fake_run)
    relion5.extract({"extract_box": 256, "extract_bin": 4})
    assert seen["cwd"] == scratch / name
    assert seen["local_mic"] == b"micrograph-bytes"
    assert not (scratch / name).exists()


def test_extract_swarm_file(tmp_path, monkeypatch):
    from pyp.system import slurm

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(slurm, "run_pyp", lambda **k: "pyp")
    name = slurm.create_relion_extract_swarm_file(["micA", "micB"])
    lines = Path("swarm", name).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "export relion_extract=relion_extract" in lines[0]
    assert "--file 'micA'" in lines[0]
    assert "--file 'micB'" in lines[1]
    assert f"cd '{tmp_path}'" in lines[0]
    assert "tee log/micA.log" in lines[0]


def test_prepare_extract_workspace_writes_autopick_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _optics_micrographs_star("relion/AutoPick/micrographs_autopick.star", ["micB", "micA"])
    monkeypatch.setattr(relion5, "_link_relion_subfolder_files_from_ancestors", lambda *a, **k: None)
    monkeypatch.setattr(relion5, "_extract_has_class_selection", lambda p: False)
    names = relion5.prepare_extract_workspace({"data_set": "dset"})
    assert names == ["micB", "micA"]
    assert Path("dset.micrographs").read_text(encoding="utf-8").split() == ["micB", "micA"]


def _metadata_pickle(path, centers, sizes=None, inside=None, selection=None, df1=12000.0, df2=11000.0):
    import pandas as pd

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sizes = sizes or [(0.0, 0.0)] * len(centers)
    inside = inside if inside is not None else [1.0] * len(centers)
    selection = selection if selection is not None else [0.0] * len(centers)
    box = pd.DataFrame(
        {
            "x": [c[0] for c in centers],
            "y": [c[1] for c in centers],
            "Xsize": [s[0] for s in sizes],
            "Ysize": [s[1] for s in sizes],
            "inside": inside,
            "selection": selection,
        }
    )
    ctf = pd.DataFrame(
        {
            "ctf": [
                df1,
                0.2,
                df1,
                df2,
                15.0,
                0.2,
                100.0,
                100.0,
                1.0,
                0.66,
                300.0,
                1.0,
                4.0,
                0.0,
            ]
        },
        index=[
            "mean_df",
            "cc",
            "DF1",
            "DF2",
            "ANGAST",
            "ccc",
            "x",
            "y",
            "z",
            "pixel_size",
            "voltage",
            "magnification",
            "cccc",
            "counts",
        ],
    )
    pd.to_pickle({"mode": "spr", "box": box, "ctf": ctf}, path)


def test_prepare_extract_workspace_builds_autopick_from_pkl(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(relion5, "_link_relion_subfolder_files_from_ancestors", lambda *a, **k: None)
    monkeypatch.setattr(relion5, "_extract_has_class_selection", lambda p: False)
    Path("dset.films").write_text("micA\nmicB\n", encoding="utf-8")
    Path("mrc").mkdir()
    Path("mrc/micA.mrc").write_bytes(b"average-a")
    Path("mrc/micB.mrc").write_bytes(b"average-b")
    _metadata_pickle(
        "pkl/micA.pkl",
        [(10.0, 30.0), (20.0, 40.0), (1.0, 1.0)],
        sizes=[(0.0, 0.0), (8.0, 6.0), (0.0, 0.0)],
        inside=[1.0, 1.0, 0.0],
        selection=[0.0, 0.0, 1.0],
    )
    _metadata_pickle("pkl/micB.pkl", [(5.0, 6.0)], df1=9000.0, df2=8000.0)
    names = relion5.prepare_extract_workspace(
        {
            "data_set": "dset",
            "scope_pixel": 0.66,
            "scope_voltage": 300.0,
            "scope_cs": 2.7,
            "scope_wgh": 0.07,
        }
    )
    assert names == ["micA", "micB"]
    coords = Path("relion/AutoPick/micA_autopick.star").read_text(encoding="utf-8")
    assert "10.000000 30.000000" in coords
    assert "24.000000 43.000000" in coords
    assert "1.000000 1.000000" not in coords
    index = Path("relion/AutoPick/autopick.star").read_text(encoding="utf-8")
    assert "AutoPick/micA_autopick.star" in index
    assert "AutoPick/micB_autopick.star" in index
    mics = Path("relion/AutoPick/micrographs_autopick.star").read_text(encoding="utf-8")
    assert "0.660000" in mics
    assert "12000.000000" in mics
    assert "9000.000000" in mics
    assert Path("relion/Micrographs/micA.mrc").is_symlink()
    assert Path("relion/Micrographs/micA.mrc").read_bytes() == b"average-a"
    assert Path("dset.micrographs").read_text(encoding="utf-8").split() == ["micA", "micB"]


def test_prepare_extract_workspace_keeps_existing_autopick_over_pkl(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _optics_micrographs_star("relion/AutoPick/micrographs_autopick.star", ["micB"])
    _metadata_pickle("pkl/micA.pkl", [(10.0, 30.0)])
    monkeypatch.setattr(relion5, "_link_relion_subfolder_files_from_ancestors", lambda *a, **k: None)
    monkeypatch.setattr(relion5, "_extract_has_class_selection", lambda p: False)
    names = relion5.prepare_extract_workspace({"data_set": "dset"})
    assert names == ["micB"]
    assert not Path("relion/AutoPick/micA_autopick.star").exists()


def test_combine_extract_stars_writes_optics_and_particles(tmp_path):
    os.chdir(tmp_path)
    _optics_micrographs_star("relion/AutoPick/micrographs_autopick.star", ["micA", "micB"])
    _extract_star("relion/Extract/Micrographs/micA_extract.star", "micA", [(1.0, 2.0), (3.0, 4.0)])
    _extract_star("relion/Extract/Micrographs/micB_extract.star", "micB", [(5.0, 6.0)])
    count = relion5.write_combined_particles_star(
        {"extract_box": 256, "extract_bin": 4},
        ["micA", "micB"],
    )
    dest = Path("relion/Extract/particles.star")
    text = dest.read_text(encoding="utf-8")
    assert count == 3
    assert "data_optics" in text
    assert "data_particles" in text
    assert "data_images" not in text
    assert "3.360000" in text
    assert "256" in text
    assert "micA.mrcs" in text
    assert "micB.mrcs" in text
    assert relion5._star_particle_count(dest) == 3
    # first-extract order: micA rows before micB
    assert text.index("micA.mrcs") < text.index("micB.mrcs")


def test_combine_reextract_keeps_select_optics_groups(tmp_path, monkeypatch):
    os.chdir(tmp_path)
    _optics_micrographs_star("relion/AutoPick/micrographs_autopick.star", ["micA"], pixel=0.84)
    Path("relion/Select").mkdir(parents=True, exist_ok=True)
    Path("relion/Select/particles.star").write_text(
        """# version 50001

data_optics

loop_
_rlnOpticsGroupName #1
_rlnOpticsGroup #2
_rlnVoltage #3
_rlnImagePixelSize #4
_rlnImageSize #5
_rlnParticleSelectionType #6
opticsGroup1            1   300.000000     3.360000          256            1

data_particles

loop_
_rlnImageName #1
_rlnMicrographName #2
00000001@Extract/Micrographs/micA.mrcs Micrographs/micA.mrc
""",
        encoding="utf-8",
    )
    _extract_star("relion/Extract/Micrographs/micA_extract.star", "micA", [(1.0, 2.0)])
    monkeypatch.setattr(relion5, "_extract_has_class_selection", lambda p: True)
    monkeypatch.setattr(
        relion5, "_find_select_particles_star", lambda p: Path("relion/Select/particles.star")
    )
    relion5.write_combined_particles_star(
        {"extract_box": 256, "extract_bin": 4},
        ["micA"],
    )
    text = Path("relion/Extract/particles.star").read_text(encoding="utf-8")
    assert "opticsGroup1" in text
    assert "3.360000" in text
    assert "13.440000" not in text
    assert "_rlnParticleSelectionType" not in text
    assert "_rlnMicrographPixelSize" not in text
    assert "data_particles" in text


def test_append_extract_stars_grows_existing_file(tmp_path):
    os.chdir(tmp_path)
    _optics_micrographs_star("relion/AutoPick/micrographs_autopick.star", ["micA", "micB"])
    _extract_star("relion/Extract/Micrographs/micA_extract.star", "micA", [(1.0, 2.0)])
    relion5.write_combined_particles_star({"extract_box": 256, "extract_bin": 4}, ["micA"])
    _extract_star("relion/Extract/Micrographs/micB_extract.star", "micB", [(5.0, 6.0)])
    relion5.append_extract_stars({"extract_box": 256, "extract_bin": 4}, ["micB"])
    dest = Path("relion/Extract/particles.star")
    assert relion5._star_particle_count(dest) == 2
    assert "micB.mrcs" in dest.read_text(encoding="utf-8")


def test_live_merge_extract_rewrites_in_autopick_order(tmp_path):
    os.chdir(tmp_path)
    _optics_micrographs_star("relion/AutoPick/micrographs_autopick.star", ["micA", "micB"])
    _extract_star("relion/Extract/Micrographs/micB_extract.star", "micB", [(9.0, 8.0)])
    _extract_star("relion/Extract/Micrographs/micA_extract.star", "micA", [(1.0, 2.0)])
    _success_log("micA")
    _success_log("micB")
    Path("job.micrographs").write_text("micA\nmicB\n", encoding="utf-8")
    missing = relion5.live_merge_extract(
        {"data_set": "job", "extract_box": 256, "extract_bin": 4},
        interval=0,
        timeout=5,
        sleep=lambda _s: None,
    )
    assert missing is None
    text = Path("relion/Extract/particles.star").read_text(encoding="utf-8")
    assert text.index("micA.mrcs") < text.index("micB.mrcs")
    assert relion5._star_particle_count(Path("relion/Extract/particles.star")) == 2


def test_live_merge_extract_returns_missing(tmp_path):
    os.chdir(tmp_path)
    _optics_micrographs_star("relion/AutoPick/micrographs_autopick.star", ["micA", "micB"])
    _extract_star("relion/Extract/Micrographs/micA_extract.star", "micA", [(1.0, 2.0)])
    _success_log("micA")
    Path("job.micrographs").write_text("micA\nmicB\n", encoding="utf-8")
    missing = relion5.live_merge_extract(
        {"data_set": "job", "extract_box": 256, "extract_bin": 1},
        interval=0,
        timeout=0,
        sleep=lambda _s: None,
    )
    assert missing == ["micB"]


def test_class2d_displayed_particle_count_prefers_extract_star(tmp_path, monkeypatch):
    os.chdir(tmp_path)
    extract = tmp_path / "relion" / "Extract"
    extract.mkdir(parents=True)
    (extract / "particles.star").write_text(
        """
data_particles

loop_
_rlnImageName #1
1@a.mrcs
2@b.mrcs
3@c.mrcs
""",
        encoding="utf-8",
    )
    huge = tmp_path / "relion" / "Class2D"
    huge.mkdir(parents=True)
    (huge / "run_it001_data.star").write_text(
        """
data_particles

loop_
_rlnImageName #1
1@ignored.mrcs
""",
        encoding="utf-8",
    )
    assert relion5.class2d_displayed_particle_count(tmp_path) == 3


def test_class2d_displayed_particle_count_after_class_selection_skips_extract(tmp_path, monkeypatch):
    os.chdir(tmp_path)
    extract = tmp_path / "relion" / "Extract"
    extract.mkdir(parents=True)
    (extract / "particles.star").write_text(
        """
data_particles

loop_
_rlnImageName #1
1@a.mrcs
2@b.mrcs
3@c.mrcs
4@d.mrcs
5@e.mrcs
""",
        encoding="utf-8",
    )
    select = tmp_path / "relion" / "Select"
    select.mkdir(parents=True)
    (select / "particles.star").write_text(
        """
data_particles

loop_
_rlnImageName #1
1@a.mrcs
2@b.mrcs
""",
        encoding="utf-8",
    )
    class2d = tmp_path / "relion" / "Class2D"
    class2d.mkdir(parents=True)
    (class2d / "run_it002_data.star").write_text(
        """
data_particles

loop_
_rlnImageName #1
1@a.mrcs
2@b.mrcs
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(relion5, "_class2d_has_class_selection", lambda parameters: True)
    assert relion5.class2d_displayed_particle_count(tmp_path, {"data_parent": "/parent"}) == 2
    sent = {}

    def _capture(count):
        sent["count"] = count

    monkeypatch.setattr(relion5, "save_particle_count_to_website", _capture, raising=False)
    # publish imports the saver lazily; patch the module it imports from
    import pyp.system.db_comm as db_comm
    monkeypatch.setattr(db_comm, "save_particle_count_to_website", _capture)
    assert relion5.publish_particle_count(3) == 3
    assert sent["count"] == 3
    assert relion5.publish_particle_count(0) == 0


def test_find_select_particles_star_accepts_filament_run_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _particle_star("relion/Select/run_data.star", [("micA", 1), ("micB", 2)])
    found = relion5._find_select_particles_star({})
    assert found == Path("relion/Select/run_data.star")
    assert relion5._star_particle_count(found) == 2


def test_find_select_particles_star_prefers_particles_star(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _particle_star("relion/Select/particles.star", [("micA", 1)])
    _particle_star("relion/Select/run_data.star", [("micA", 1), ("micB", 2)])
    found = relion5._find_select_particles_star({})
    assert found == Path("relion/Select/particles.star")


def test_restrict_select_particles_keeps_chosen_classes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _particle_star(
        "relion/Select/run_data.star",
        [("micA", 1), ("micB", 2), ("micC", 3), ("micD", 4), ("micE", 5)],
    )
    Path("relion/Select/particles.star").symlink_to("run_data.star")
    Path("relion/Select/selected_classes.txt").write_text("1\n2\n3\n", encoding="utf-8")
    class2d = Path("relion/Class2D")
    class2d.mkdir(parents=True)
    (class2d / "run_it010_optimiser.star").write_text("data_\n", encoding="utf-8")
    (class2d / "run_it010_model.star").write_text(
        "00000001@Class2D/run_it010_classes.mrcs\n",
        encoding="utf-8",
    )
    (class2d / "run_it010_classes.mrcs").write_bytes(b"mrcs")
    kept = relion5._restrict_select_particles_to_selected_classes({})
    particles = Path("relion/Select/particles.star")
    assert kept == 3
    assert not particles.is_symlink()
    assert relion5._star_particle_count(particles) == 3
    assert relion5._star_particle_count("relion/Select/run_data.star") == 5
    text = particles.read_text(encoding="utf-8")
    assert "micD.mrc" not in text
    assert "micE.mrc" not in text
    assert "micA.mrc" in text
    averages = Path("relion/Select/class_averages.star").read_text(encoding="utf-8")
    assert "00000001@Class2D/run_it010_classes.mrcs" in averages
    assert "00000002@Class2D/run_it010_classes.mrcs" in averages
    assert "00000003@Class2D/run_it010_classes.mrcs" in averages
    assert "00000004@Class2D/run_it010_classes.mrcs" not in averages


def test_publish_filament_particles_star_links_run_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _particle_star("Select/run_data.star", [("micA", 1)])
    relion5._publish_filament_particles_star(Path("Select"))
    particles = Path("Select/particles.star")
    assert particles.is_symlink()
    assert particles.resolve() == Path("Select/run_data.star").resolve()
    assert relion5._star_particle_count(particles) == 1

def test_heal_extract_autopick_optics_rewrites_stale_pixel(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _optics_micrographs_star("relion/AutoPick/micrographs_autopick.star", ["micA"], pixel=0.84)
    params = {
        "scope_pixel": 1.08,
        "scope_voltage": 300.0,
        "scope_cs": 2.7,
        "scope_wgh": 0.1,
    }
    assert relion5._heal_extract_autopick_optics(params)
    text = Path("relion/AutoPick/micrographs_autopick.star").read_text(encoding="utf-8")
    assert "1.080000" in text
    assert "0.840000" not in text


def test_heal_extract_autopick_optics_breaks_symlink_without_mutating_ancestor(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ancestor = tmp_path / "ancestor" / "relion" / "AutoPick"
    ancestor.mkdir(parents=True)
    _optics_micrographs_star(ancestor / "micrographs_autopick.star", ["micA"], pixel=0.84)
    local = Path("relion/AutoPick")
    local.mkdir(parents=True)
    local_star = local / "micrographs_autopick.star"
    local_star.symlink_to(ancestor / "micrographs_autopick.star")
    params = {
        "scope_pixel": 1.08,
        "scope_voltage": 300.0,
        "scope_cs": 2.7,
        "scope_wgh": 0.1,
    }
    assert relion5._heal_extract_autopick_optics(params)
    assert not local_star.is_symlink()
    assert "1.080000" in local_star.read_text(encoding="utf-8")
    assert "0.840000" in (ancestor / "micrographs_autopick.star").read_text(encoding="utf-8")


def test_prepare_extract_workspace_heals_stale_autopick_optics(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _optics_micrographs_star("relion/AutoPick/micrographs_autopick.star", ["micA"], pixel=0.84)
    monkeypatch.setattr(relion5, "_link_relion_subfolder_files_from_ancestors", lambda *a, **k: None)
    monkeypatch.setattr(relion5, "_extract_has_class_selection", lambda p: False)
    relion5.prepare_extract_workspace(
        {
            "data_set": "dset",
            "scope_pixel": 1.08,
            "scope_voltage": 300.0,
            "scope_cs": 2.7,
            "scope_wgh": 0.1,
        }
    )
    text = Path("relion/AutoPick/micrographs_autopick.star").read_text(encoding="utf-8")
    assert "1.080000" in text
    assert "0.840000" not in text


def test_combine_extract_stars_uses_scope_pixel_over_stale_autopick(tmp_path):
    import os

    os.chdir(tmp_path)
    _optics_micrographs_star("relion/AutoPick/micrographs_autopick.star", ["micA"], pixel=0.84)
    _extract_star("relion/Extract/Micrographs/micA_extract.star", "micA", [(1.0, 2.0)])
    count = relion5.write_combined_particles_star(
        {
            "extract_box": 256,
            "extract_bin": 4,
            "scope_pixel": 1.08,
            "scope_voltage": 300.0,
            "scope_cs": 2.7,
            "scope_wgh": 0.1,
        },
        ["micA"],
    )
    text = Path("relion/Extract/particles.star").read_text(encoding="utf-8")
    assert count == 1
    assert "1.080000" in text
    assert "4.320000" in text
    assert "3.360000" not in text
