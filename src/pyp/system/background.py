"""Run one branch of a job in a forked child process while the parent carries on.

Used by tomo_swarm to overlap tomogram denoising + segmentation (mostly GPU) with particle
detection + extraction (CPU). A child process, not a thread, so the branch has its own working
directory and environment: both branches os.chdir, and some helpers briefly edit os.environ
(e.g. container_driver_libs_hidden), which in a thread would leak into the other branch.
"""

import logging
import multiprocessing
import os
import signal
import traceback

from pyp.system.logging import logger


class _PrefixFilter(logging.Filter):
    """Tag every message from the child so interleaved log lines can be told apart."""

    def __init__(self, label):
        super().__init__()
        self.prefix = f"[{label}] "

    def filter(self, record):
        message = record.getMessage()
        if not message.startswith(self.prefix):
            record.msg = self.prefix + message
            record.args = ()
        return True


def _child_main(target, args, work_dir, label):
    # own process group, so stop() also reaches the tools this branch launches
    os.setpgid(0, 0)
    # the parent's joblib worker pool does not survive a fork: run any pool work serially here
    os.environ["SLURM_CPUS_PER_TASK"] = "1"
    os.environ["SLURM_NTASKS"] = "1"
    logger.addFilter(_PrefixFilter(label))
    try:
        os.chdir(work_dir)
        target(*args)
    except BaseException:
        logger.error(f"{label} failed:\n{traceback.format_exc()}")
        logging.shutdown()
        os._exit(1)
    logging.shutdown()
    os._exit(0)


def start(target, args, work_dir, label):
    """Run ``target(*args)`` in a forked child whose working directory is ``work_dir``."""
    process = multiprocessing.get_context("fork").Process(
        target=_child_main, args=(target, args, str(work_dir), label), name=label, daemon=False
    )
    process.start()
    # also set the group from the parent, so stop() works even before the child gets to it
    try:
        os.setpgid(process.pid, process.pid)
    except (PermissionError, ProcessLookupError):
        pass  # the child already did it (or already exited)
    return process


def join(process, label):
    """Wait for the branch; raise if it failed."""
    if process.is_alive():
        logger.info(f"Waiting for {label} to finish")
    process.join()
    if process.exitcode != 0:
        raise Exception(f"{label} failed (exit code {process.exitcode}); see the [{label}] messages above")


def stop(process, timeout=10):
    """Terminate the branch and everything it launched. Safe to call on a finished process."""
    if process.exitcode is not None:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            try:
                os.kill(process.pid, sig)
            except ProcessLookupError:
                break
        process.join(timeout)
        if process.exitcode is not None:
            break
