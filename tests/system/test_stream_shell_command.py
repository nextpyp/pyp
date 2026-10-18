
import logging
import shlex

from pyp.system.local_run import stream_shell_command


class Logger:

    def __init__(self):
        self.f = lambda line: self.log(line)
        self.lines = []

    def log(self, line):
        self.lines.append(line)


def test_cmd():

    logger = Logger()
    proc = stream_shell_command('echo foo', log=logger.f)

    assert proc.returncode == 0
    assert logger.lines == ['foo']


def test_observer():

    logger = Logger()
    observed_lines = []

    def obs(line):
        observed_lines.append(line)

    proc = stream_shell_command('echo foo', log=logger.f, observer=obs)

    assert proc.returncode == 0
    assert observed_lines == ['foo']


def test_observer_stop():

    logger = Logger()
    observed_lines = []

    def obs(line):
        observed_lines.append(line)
        if line == 'foo':
            return False

    proc = stream_shell_command('echo foo; sleep 0.2; echo bar;', log=logger.f, observer=obs)

    assert proc.returncode == -15  # SIGTERM
    assert logger.lines == ['foo']
    assert observed_lines == ['foo']


def test_drains_stderr_after_exit():

    logger = Logger()
    observed_lines = []

    def obs(line):
        observed_lines.append(line)
        return True

    command = (
        "bash -c '"
        "echo MTools 2.0.0 >&2; "
        "echo Copyright >&2; "
        "sleep 0.1; "
        "echo \"ERROR(S):\" >&2; "
        "echo \"  Option bad is unknown.\" >&2; "
        "exit 1'"
    )
    proc = stream_shell_command(command, log=logger.f, observer=obs, report_failure=False)

    assert proc.returncode == 1
    assert "ERROR(S):" in observed_lines
    assert any("Option bad is unknown." in line for line in observed_lines)


def messages(caplog, level):
    return [r.message for r in caplog.records if r.levelno == level]


def test_stderr_is_more_serious_than_stdout(caplog):
    """
    The pipe a line came from is all we know about how serious it is, so we keep it: the website reads
    the level, and a crash a tool wrote to stderr should not arrive looking like ordinary progress.
    """

    with caplog.at_level(logging.INFO):
        proc = stream_shell_command("echo out; echo boom >&2")

    assert proc.returncode == 0
    assert messages(caplog, logging.INFO) == ["out"]
    assert messages(caplog, logging.WARNING) == ["boom"]


def test_reports_failure_once(caplog):

    with caplog.at_level(logging.INFO):
        proc = stream_shell_command("printf 'Aborted (core dumped)\\n' >&2; exit 3")

    assert proc.returncode == 3
    errors = messages(caplog, logging.ERROR)
    assert len(errors) == 1
    assert "exit code 3" in errors[0]

    # the output is in the log once, as a warning, and the error stays one short line rather than
    # carrying a copy of everything the command said
    assert messages(caplog, logging.WARNING) == ["Aborted (core dumped)"]
    assert "\n" not in errors[0]


def test_names_the_signal_that_killed_it(caplog):

    with caplog.at_level(logging.INFO):
        proc = stream_shell_command("kill -ABRT $$")

    assert proc.returncode == -6
    assert "killed by SIGABRT" in messages(caplog, logging.ERROR)[0]


def test_no_failure_reported_when_we_stopped_it(caplog):
    """Terminating the command ourselves is not the command failing."""

    def obs(line):
        return False

    with caplog.at_level(logging.INFO):
        proc = stream_shell_command("echo foo; sleep 10", observer=obs)

    assert proc.returncode == -15  # SIGTERM
    assert messages(caplog, logging.ERROR) == []


def test_no_failure_reported_when_caller_reports_it(caplog):

    with caplog.at_level(logging.INFO):
        proc = stream_shell_command("exit 1", report_failure=False)

    assert proc.returncode == 1
    assert messages(caplog, logging.ERROR) == []


def test_drops_known_chatter(caplog):
    """Output that is worth nobody's attention at any level."""

    with caplog.at_level(logging.INFO):
        proc = stream_shell_command("echo 'Fontconfig warning: ignoring UTF-8' >&2; echo real >&2")

    assert proc.returncode == 0
    assert messages(caplog, logging.WARNING) == ["real"]
    assert messages(caplog, logging.INFO) == []


def test_keeps_benign_stderr_at_ordinary_level(caplog):
    """
    Things a healthy tool says on stderr are still shown, just not as warnings: a progress bar or a
    library muttering about its version is not something anyone has to act on.
    """

    with caplog.at_level(logging.INFO):
        proc = stream_shell_command("echo 'libtiff.so.5: no version information available' >&2")

    assert proc.returncode == 0
    assert messages(caplog, logging.WARNING) == []
    assert messages(caplog, logging.INFO) == ["libtiff.so.5: no version information available"]


def test_tqdm_stderr_is_not_a_warning(caplog):
    """
    IsoNet2 (and tqdm in general) writes bars to stderr. Those are progress, not warnings, even
    when the unit is `batch/s` rather than `it/s` and the fill is unicode.
    """

    from pyp.system.local_run import _shell_stderr_level

    ascii_bar = "Epoch 1:  10%|#         | 10/100 [00:01<00:09, 10.00it/s]"
    isonet_bar = (
        "Epoch 20:   2%|\u258f         | 6/374 [00:01<01:53,  3.25 batch/s, "
        "Loss: 1.61203, Learning rate: 3.0000e-04]"
    )
    assert _shell_stderr_level(ascii_bar) == logging.INFO
    assert _shell_stderr_level(isonet_bar) == logging.INFO

    with caplog.at_level(logging.INFO):
        proc = stream_shell_command("printf '%s\\n' '{}' >&2".format(isonet_bar))

    assert proc.returncode == 0
    assert messages(caplog, logging.WARNING) == []


def test_relion_progress_read_in_two_chunks_is_one_line(caplog):
    """
    Relion reprints its bar with a carriage return and no newline. A non-blocking read returns the
    time prefix as soon as it arrives and the mouse on the next read. Those are one line.
    """

    mouse = '~~(,_,">'
    script = (
        "import sys, time\n"
        "sys.stdout.write('8/ 8 sec ..........')\n"
        "sys.stdout.flush()\n"
        "time.sleep(0.6)\n"
        "sys.stdout.write(%r)\n"
        "sys.stdout.flush()\n"
    ) % ("..............." + mouse + "oo]\r")
    command = "python -c " + shlex.quote(script)

    with caplog.at_level(logging.INFO):
        proc = stream_shell_command(command)

    assert proc.returncode == 0
    info = messages(caplog, logging.INFO)
    assert len(info) == 1
    assert "8/ 8 sec" in info[0]
    assert mouse in info[0]
    assert info[0].endswith("oo]")
