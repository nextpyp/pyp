"""sva_merge's retry path used to call slurm.launch_sva, which does not exist.

pyp_main cannot be imported as a module (it cycles through pyp.align), so the
function is compiled on its own with a stub launcher.
"""
import ast
import os
from pathlib import Path

import pytest


DATASET = "empiar_test"
SRC = Path(__file__).resolve().parents[1] / "src" / "pyp_main.py"


class _Logger:
    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass


def _sva_merge(slurm):
    tree = ast.parse(SRC.read_text())
    fn = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "sva_merge"
    )
    module = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"os": os, "Path": Path, "logger": _Logger(), "slurm": slurm}
    exec(compile(module, str(SRC), "exec"), namespace)
    return namespace["sva_merge"]


def _project(tmp_path, retries=None):
    (tmp_path / f"{DATASET}.films").write_text("ok_series\nfailed_series\n")
    avg = tmp_path / "3DAVG"
    avg.mkdir()
    (tmp_path / "swarm").mkdir()
    (tmp_path / "log").mkdir()
    (avg / "ok_series_iteration_003_alignments_to_reference_0.txt").write_text(
        "number\tpsi\n1\t0.0\n"
    )
    (tmp_path / "log" / "failed_series_sva.log").write_text("alignment failed\n")
    if retries is not None:
        (avg / f"{DATASET}.retries").write_text(str(retries))


def _params(limit=2):
    return {
        "data_set": DATASET,
        "sva_refine_iter": 3,
        "slurm_merge_retries": limit,
    }


def test_sva_merge_resubmits_failed_series(tmp_path, monkeypatch):
    calls = []

    class Slurm:
        def launch_sva_mra(self, micrograph_list, parameters, swarm_folder):
            calls.append((list(micrograph_list), swarm_folder.name, parameters["sva_refine_iter"]))

        def launch_sva(self, *args, **kwargs):
            raise AssertionError("sva_merge must call launch_sva_mra, not launch_sva")

    _project(tmp_path)
    monkeypatch.chdir(tmp_path)

    _sva_merge(Slurm())(_params())

    assert calls == [(["failed_series"], "swarm", 3)]
    assert (tmp_path / "3DAVG" / f"{DATASET}.retries").read_text() == "1"
    assert not (tmp_path / "3DAVG" / f"{DATASET}_iteration_003_alignments_to_reference_0.txt").exists()


def test_sva_merge_stops_after_retry_limit(tmp_path, monkeypatch):
    calls = []

    class Slurm:
        def launch_sva_mra(self, *args, **kwargs):
            calls.append(args)

    _project(tmp_path, retries=2)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(Exception, match="maximum number of retries"):
        _sva_merge(Slurm())(_params(limit=2))

    assert calls == []
