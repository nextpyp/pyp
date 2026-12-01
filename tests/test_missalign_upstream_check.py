"""MissAlign must explain how to fix a Pre-processing block without saved tilt-series."""

import pytest

from pyp.postprocess import missalign_tools, warptools


def _upstream(tmp_path, monkeypatch, names, saved, upstream_parameters=None):
    root = tmp_path / 'preprocess'
    (root / 'mrc').mkdir(parents=True)
    for name in saved:
        (root / 'mrc' / f'{name}.mrc').touch()
    monkeypatch.setattr(warptools, '_find_native_preprocess_root', lambda parameters: root)
    monkeypatch.setattr(warptools, '_read_native_imagelist', lambda parameters: list(names))
    monkeypatch.setattr(
        missalign_tools.project_params, 'load_parameters',
        lambda path: dict(upstream_parameters or {}),
    )
    return root


def test_missing_tilt_series_points_to_save_frame_averages(tmp_path, monkeypatch):
    _upstream(tmp_path, monkeypatch, ['ts1', 'ts2'], saved=['ts1'])

    with pytest.raises(RuntimeError) as error:
        missalign_tools._require_upstream_tilt_stacks({})

    message = str(error.value)
    assert "Enable 'Save frame averages'" in message
    assert "1 of 2" in message
    assert "ts2" in message


def test_missing_tilt_series_with_averages_on_blames_unfinished_run(tmp_path, monkeypatch):
    _upstream(
        tmp_path, monkeypatch, ['ts1'], saved=[],
        upstream_parameters={'movie_save_averages': True},
    )

    with pytest.raises(RuntimeError) as error:
        missalign_tools._require_upstream_tilt_stacks({})

    message = str(error.value)
    assert "Enable 'Save frame averages'" not in message
    assert "already on" in message


def test_all_tilt_series_present_passes(tmp_path, monkeypatch):
    _upstream(tmp_path, monkeypatch, ['ts1', 'ts2'], saved=['ts1', 'ts2'])

    missalign_tools._require_upstream_tilt_stacks({})


def test_no_native_preprocess_root_is_left_to_existing_checks(monkeypatch):
    monkeypatch.setattr(warptools, '_find_native_preprocess_root', lambda parameters: None)

    missalign_tools._require_upstream_tilt_stacks({})
