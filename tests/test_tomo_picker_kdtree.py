"""Exact picker equivalence on small arrays.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage
from skimage.morphology import ball

# NOTE: the same trick used in test_mdoc_frame_resolve.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pyp.detect.tomo import picker as picker_module
from .tomo_picker_helpers import assert_traces_equal, observe_picker


@pytest.fixture
def picker(monkeypatch):
    monkeypatch.setattr(picker_module, 'run_shell_command', lambda *a, **k: None)
    return picker_module


@pytest.mark.parametrize('radius', [0, 1, 3, 9])
@pytest.mark.parametrize('kind', ['empty', 'sparse', 'full'])
def test_queries_and_full_mask_match_dense_dilation(picker, radius, kind):

    # Create a random sparse segmentation.
    segmentation = np.random.default_rng(71).random((12, 14, 16)) < 0.01
    if kind == 'empty':
        segmentation[:] = False
    elif kind == 'full':
        segmentation[:] = True
    else:
        segmentation[0, 0, 0] = segmentation[-1, -1, -1] = True
    
    # Compare the dense dilation to the KD-tree query and mask materialization.
    expected = ndimage.binary_dilation(segmentation, ball(radius))
    exclusion = picker._KDTreeExclusion(segmentation, radius)

    # Exhaustively check every voxel, including edges and corners.
    points = np.indices(segmentation.shape).reshape(3, -1).T
    np.testing.assert_array_equal(exclusion.query(points, 1), expected.ravel())
    np.testing.assert_array_equal(exclusion.to_mask(), expected)

    # Check that the mask is boolean and that the shape is correct if query is called with no
    # points.
    assert exclusion.to_mask().dtype == np.bool_
    assert exclusion.query([], 1).shape == (0,)


def test_exact_sphere_boundary_and_integer_contraction(picker):
    segmentation = np.zeros((17, 17, 17), dtype=bool)
    segmentation[8, 8, 8] = True
    exclusion = picker._KDTreeExclusion(segmentation, 5)
    centers = np.array([[8, 8, 8], [11, 12, 8], [11, 12, 9], [11, 11, 11]])
    # Distance 5 is included; sqrt(26) and sqrt(27) are excluded.
    # Nonmultiples of contract_times must truncate, not round.
    np.testing.assert_array_equal(
        exclusion.query(centers * 3 + 2, 3), [True, True, False, False]
    )


def test_mask_materialization_across_coordinate_batches(picker):
    segmentation = np.ones((41, 41, 41), dtype=bool)  # Over 65,536 sites.
    np.testing.assert_array_equal(
        picker._KDTreeExclusion(segmentation, 1).to_mask(), segmentation
    )


def fail_if_tree_constructed(*args, **kwargs):
    pytest.fail('The default/false path must not construct a KD-tree.')


@pytest.mark.parametrize('gaussian', [False, True])
def test_getcont_defaults_to_dense_and_keeps_integer_radius(picker, monkeypatch, gaussian):
    instance = picker.Picker.__new__(picker.Picker)
    instance.rec = np.random.default_rng(24).normal(size=(24, 24, 24)).astype(np.float32)
    instance.rec[8:16, 8:16, 8:16] -= 30
    instance.pixelsize, instance.auto_binning = 1.25, 2
    options = dict(
        contract_times=2,
        gaussian=gaussian,
        sigma=3,
        stdtimes=1.5,
        min_size=3,
        dilation=7.5,
    )
    sparse = instance.getcont(**options, use_kdtree=True)
    assert sparse.radius == 1  # int(7.5 / 2 / 1.25 / 2), not rounded to 2.

    monkeypatch.setattr(picker._KDTreeExclusion, '__init__', fail_if_tree_constructed)
    default = instance.getcont(**options)
    disabled = instance.getcont(**options, use_kdtree=False)
    assert isinstance(default, np.ndarray)
    np.testing.assert_array_equal(default, disabled)
    np.testing.assert_array_equal(default, sparse.to_mask())


@pytest.mark.parametrize('contract_times', [1, 2])
@pytest.mark.parametrize('inhibit', [False, True])
def test_complete_picker_preserves_scores_coordinates_and_preview(
    picker, monkeypatch, tmp_path, contract_times, inhibit
):
    rec = np.random.default_rng(12).normal(size=(32, 32, 32)).astype(np.float32)
    rec[12:20, 12:20, 12:20] -= 20
    lowres = ndimage.gaussian_filter(rec, 0.75)
    monkeypatch.setattr(
        picker.mrc, 'read', lambda name: rec.copy() if name.endswith('.rec') else lowres.copy()
    )
    displayed = []
    monkeypatch.setattr(
        picker.mrc, 'write', lambda array, name: displayed.append((name, np.array(array)))
    )
    trace = observe_picker(picker, monkeypatch)
    results = []
    for label, options in [
        ('default', {}), ('dense', {'use_kdtree': False}), ('kdtree', {'use_kdtree': True})
    ]:
        directory = tmp_path / label
        directory.mkdir()
        monkeypatch.chdir(directory)
        displayed.clear()
        trace.clear()
        with monkeypatch.context() as guard:
            if label != 'kdtree':
                guard.setattr(picker._KDTreeExclusion, '__init__', fail_if_tree_constructed)
            mask = picker.pick(
                'volume',
                radius=5,
                pixelsize=1.25,
                auto_binning=2,
                contract_times=contract_times,
                gaussian=False,
                stdtimes_cont=1.5,
                min_size=3,
                dilation=7.5,
                radius_times=3,
                inhibit=inhibit,
                detection_width=16,
                stdtimes_filt=0.5,
                show=True,
                **options,
            )
        assert isinstance(mask, np.ndarray) and mask.dtype == np.bool_
        assert mask.any() and not mask.all()
        preview = [data for name, data in displayed if name == 'area.mrc'][0]
        np.testing.assert_array_equal(preview, mask)
        assert sum(row[0] == 'detect' for row in trace) == (2 if inhibit else 1)
        coordinates = (directory / 'boxs.txt').read_bytes()
        assert coordinates, 'The synthetic volume must yield final particles'
        results.append((mask, coordinates, list(trace)))

    for mask, coordinates, actual_trace in results[1:]:
        np.testing.assert_array_equal(results[0][0], mask)
        assert results[0][1] == coordinates
        assert_traces_equal(results[0][2], actual_trace)


def test_detect_requeries_when_candidates_change(picker, monkeypatch):
    instance = picker.Picker.__new__(picker.Picker)
    instance.rec = instance.lowres = np.zeros((12, 12, 12))
    instance.tilesize = 2
    segmentation = np.zeros(instance.rec.shape, dtype=bool)
    segmentation[4, 4, 4] = True
    area = picker._KDTreeExclusion(segmentation, 1)
    monkeypatch.setattr(instance, 'minima_extract', lambda **kw: [[4, 4, 4], [8, 8, 8]])
    first, _ = instance.detect(area)
    monkeypatch.setattr(instance, 'minima_extract', lambda **kw: [[8, 8, 8], [4, 4, 4]])
    second, _ = instance.detect(area, inhibit=True)
    assert first == second == [[8, 8, 8]]
