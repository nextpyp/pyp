import os
import struct
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pyp.refine.relion import relion5
from pyp.system import local_run


def _write_mrcs(path, nx, angpix, nimg=1, amin=0.0, amax=0.0, amean=0.0, rms=0.0):
    """Minimal MRC stack with cell length = angpix * nx."""
    path = os.fspath(path)
    header = bytearray(1024)
    struct.pack_into("<iii", header, 0, nx, nx, nimg)
    struct.pack_into("<i", header, 12, 2)  # mode float32
    struct.pack_into("<iii", header, 28, nx, nx, nimg)  # mx,my,mz
    struct.pack_into("<fff", header, 40, angpix * nx, angpix * nx, angpix * nimg)
    struct.pack_into("<fff", header, 76, amin, amax, amean)
    struct.pack_into("<f", header, 216, rms)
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


def test_helix_output_problem_rejects_exploded_map(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    select = tmp_path / "relion" / "Select"
    select.mkdir(parents=True)
    stack = select / "classes.mrcs"
    _write_mrcs(
        stack,
        240,
        4.32,
        nimg=4,
        amin=-38.6,
        amax=89.7,
        rms=1.56,
    )
    averages = select / "class_averages.star"
    averages.write_text(
        "\n".join(
            [
                "data_",
                "loop_",
                "_rlnImageName #1",
                "00000001@Select/classes.mrcs",
                "",
            ]
        ),
        encoding="utf-8",
    )
    healthy = tmp_path / "healthy.mrc"
    _write_mrcs(healthy, 240, 4.32, nimg=240, amin=-0.02, amax=0.1, rms=0.005)
    assert relion5._helix_inimodel2d_output_problem(averages, [healthy]) is None

    exploded = tmp_path / "exploded.mrc"
    _write_mrcs(exploded, 240, 4.32, nimg=240, amin=-1343, amax=1328, rms=77)
    problem = relion5._helix_inimodel2d_output_problem(averages, [exploded])
    assert "implausible density range" in problem
    assert "RMS 77" in problem


def test_clear_helix_outputs_keeps_generated_input_star(tmp_path):
    job = tmp_path / "HelixInimodel2d"
    job.mkdir()
    keep = job / "class_averages.star"
    keep.write_text("data_\n", encoding="utf-8")
    for name in (
        "run_it001.star",
        "run_it001_reconstructed.mrcs",
        "run_class001_rec3d.mrc",
        "RELION_JOB_EXIT_SUCCESS",
    ):
        (job / name).write_bytes(b"old")

    relion5._clear_helix_inimodel2d_run_outputs(job)

    assert keep.is_file()
    assert sorted(path.name for path in job.iterdir()) == ["class_averages.star"]


def test_helix_retries_exploded_clock_seed_before_publishing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    select = tmp_path / "relion" / "Select"
    select.mkdir(parents=True)
    _write_mrcs(select / "classes.mrcs", 8, 4.32, nimg=2, amax=2, rms=1)
    (select / "class_averages.star").write_text(
        "\n".join(
            [
                "data_",
                "loop_",
                "_rlnImageName #1",
                "00000001@Select/classes.mrcs",
                "",
            ]
        ),
        encoding="utf-8",
    )

    commands = []

    def fake_stream(command, *_args, **_kwargs):
        commands.append(command)
        output = tmp_path / "relion" / "HelixInimodel2d" / "run_class001_rec3d.mrc"
        if len(commands) == 1:
            _write_mrcs(output, 2, 4.32, nimg=2, amin=-1200, amax=1300, rms=80)
        else:
            _write_mrcs(output, 2, 4.32, nimg=2, amin=-0.1, amax=0.2, rms=0.01)

    published = []
    monkeypatch.setattr(relion5, "_stream_relion_shell_command", fake_stream)
    monkeypatch.setattr(
        relion5,
        "_publish_ready_helix_inimodel2d_maps",
        lambda *_args, **_kwargs: published.append(True),
    )

    relion5.helix_inimodel2d(
        {
            "helix_inimodel2d_crossover_distance": 1200,
            "helix_inimodel2d_angpix": 4.32,
            "helix_inimodel2d_random_seed": -1,
            "slurm_relion_tasks": 1,
        }
    )

    assert len(commands) == 2
    assert "--random_seed -1" in commands[0]
    assert "--random_seed 0" in commands[1]
    assert published == [True]


def _helix_retry_setup(tmp_path, monkeypatch, outcomes):
    """Fake Relion: each outcome is "crash", "exploded" or "good"."""
    monkeypatch.chdir(tmp_path)
    select = tmp_path / "relion" / "Select"
    select.mkdir(parents=True)
    _write_mrcs(select / "classes.mrcs", 8, 4.32, nimg=2, amax=2, rms=1)
    (select / "class_averages.star").write_text(
        "data_\nloop_\n_rlnImageName #1\n00000001@Select/classes.mrcs\n",
        encoding="utf-8",
    )
    commands = []

    def fake_stream(command, *_args, **_kwargs):
        commands.append(command)
        outcome = outcomes[len(commands) - 1]
        output = tmp_path / "relion" / "HelixInimodel2d" / "run_class001_rec3d.mrc"
        if outcome in ("crash", "abort"):
            # A complete, good-looking map from a crashed run must never be accepted.
            _write_mrcs(output, 2, 4.32, nimg=2, amin=-0.1, amax=0.2, rms=0.01)
            code = 139 if outcome == "crash" else -6
            raise local_run.ShellCommandError(
                f"Command failed ({local_run._describe_exit(code)}): relion_helix_inimodel2d",
                code,
            )
        if outcome == "exit1":
            raise local_run.ShellCommandError(
                "Command failed (exit code 1): relion_helix_inimodel2d", 1
            )
        if outcome == "exploded":
            _write_mrcs(output, 2, 4.32, nimg=2, amin=-1200, amax=1300, rms=80)
        else:
            _write_mrcs(output, 2, 4.32, nimg=2, amin=-0.1, amax=0.2, rms=0.01)

    published = []
    monkeypatch.setattr(relion5, "_stream_relion_shell_command", fake_stream)
    monkeypatch.setattr(
        relion5,
        "_publish_ready_helix_inimodel2d_maps",
        lambda *_args, **_kwargs: published.append(True),
    )
    return commands, published


def _helix_retry_parameters(seed=-1):
    return {
        "helix_inimodel2d_crossover_distance": 200,
        "helix_inimodel2d_angpix": 4.32,
        "helix_inimodel2d_random_seed": seed,
        "slurm_relion_tasks": 1,
    }


def test_helix_retries_crashed_attempt(tmp_path, monkeypatch):
    commands, published = _helix_retry_setup(tmp_path, monkeypatch, ["crash", "good"])
    relion5.helix_inimodel2d(_helix_retry_parameters())
    assert len(commands) == 2
    assert "--random_seed 0" in commands[1]
    assert published == [True]


def test_helix_never_accepts_a_crashed_attempt_output(tmp_path, monkeypatch):
    commands, published = _helix_retry_setup(
        tmp_path, monkeypatch, ["crash", "abort", "crash", "abort"]
    )
    with pytest.raises(RuntimeError, match="4 attempts"):
        relion5.helix_inimodel2d(_helix_retry_parameters())
    assert len(commands) == 4
    assert published == []


def test_helix_does_not_retry_a_plain_failure(tmp_path, monkeypatch):
    commands, published = _helix_retry_setup(tmp_path, monkeypatch, ["exit1", "good"])
    with pytest.raises(local_run.ShellCommandError) as info:
        relion5.helix_inimodel2d(_helix_retry_parameters())
    assert len(commands) == 1
    assert str(info.value) == "Command failed (exit code 1): relion_helix_inimodel2d"
    assert "Search size" not in str(info.value)
    assert published == []


@pytest.mark.parametrize(
    "code, crashed",
    [
        (134, True), (135, True), (136, True), (139, True),
        (-6, True), (-7, True), (-8, True), (-11, True),
        (1, False), (2, False), (137, False), (-9, False), (143, False), (-15, False),
    ],
)
def test_shell_command_error_crashed(code, crashed):
    assert local_run.ShellCommandError("x", code).crashed is crashed


def test_require_shell_success_raises_shell_command_error():
    class Proc:
        returncode = 139

    with pytest.raises(local_run.ShellCommandError) as info:
        local_run.require_shell_success(Proc(), "relion_helix_inimodel2d")
    assert info.value.returncode == 139
    assert isinstance(info.value, RuntimeError)


def test_helix_fails_after_all_attempts_with_hint(tmp_path, monkeypatch):
    commands, published = _helix_retry_setup(
        tmp_path, monkeypatch, ["exploded", "crash", "exploded", "crash"]
    )
    with pytest.raises(RuntimeError) as info:
        relion5.helix_inimodel2d(_helix_retry_parameters())
    message = str(info.value)
    assert len(commands) == 4
    assert "4 attempts" in message
    assert "random seed -1, 0, 1, 2" in message
    assert "exit code 139" in message
    assert "Search size" in message and "Max resolution" in message
    assert published == []


def test_helix_explicit_seed_runs_once_with_hint(tmp_path, monkeypatch):
    commands, published = _helix_retry_setup(tmp_path, monkeypatch, ["exploded"])
    with pytest.raises(RuntimeError) as info:
        relion5.helix_inimodel2d(_helix_retry_parameters(seed=7))
    message = str(info.value)
    assert len(commands) == 1
    assert "--random_seed 7" in commands[0]
    assert "1 attempt " in message
    assert "random seed 7" in message
    assert "repeatedly" not in message
    assert "Search size" in message
    assert published == []


def test_helix_output_problem_checks_data_behind_a_small_header(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "stale_header.mrc"
    _write_mrcs(path, 2, 4.32, nimg=2, amin=-0.1, amax=0.2, rms=0.01)
    with open(path, "r+b") as handle:
        handle.seek(1024)
        handle.write(struct.pack("<f", 5e22))
    problem = relion5._helix_inimodel2d_output_problem(tmp_path / "missing.star", [path])
    assert problem is not None and "5e+22" in problem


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
