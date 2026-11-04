import subprocess

from pyp.system.local_run import bash_pipefail


def test_wrapper_uses_bash_and_keeps_quotes():
    command = bash_pipefail("python --train_img_txt '/data/a file.txt' 2>&1 | tee log")
    assert command.startswith("/bin/bash -c ")
    assert "set -o pipefail;" in command
    assert "a file.txt" in command


def test_failing_pipeline_is_visible_through_sh():
    proc = subprocess.run(
        ["/bin/sh", "-c", bash_pipefail("false | true")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0


def test_dash_rejects_raw_pipefail_but_accepts_the_wrapper():
    raw = subprocess.run(
        ["/bin/sh", "-c", "set -o pipefail; echo ok"],
        capture_output=True,
        text=True,
    )
    if raw.returncode == 0:
        return

    assert "Illegal option" in raw.stderr
    wrapped = subprocess.run(
        ["/bin/sh", "-c", bash_pipefail("echo ok")],
        capture_output=True,
        text=True,
    )
    assert wrapped.returncode == 0
    assert wrapped.stdout.strip() == "ok"
