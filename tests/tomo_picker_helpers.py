"""Record and compare picker outputs without replacing its algorithms.
Hook into the picker methods to capture intermediate results, then compare them to the same results
from a second run.
"""

import numpy as np


def observe_picker(picker, monkeypatch):
    """Capture intermediate outputs while still executing the original methods."""
    trace = []
    original_minima = picker.Picker.minima_extract
    original_detect = picker.Picker.detect
    original_prefilt = picker.Picker.prefilt
    original_filt = picker.Picker.filt
    latest_points = None

    def minima(self, *args, **kwargs):
        nonlocal latest_points
        result = original_minima(self, *args, **kwargs)
        latest_points = np.asarray(result).reshape(-1, 3).copy()
        trace.append(('minima', latest_points))
        return result

    def detect(self, area, contract_times=1, **kwargs):
        result = original_detect(self, area, contract_times=contract_times, **kwargs)
        if isinstance(area, np.ndarray):
            indices = (latest_points / contract_times).astype(np.intp)
            flags = area[tuple(indices.T)]
        else:
            flags = area.query(latest_points, contract_times)
        trace.append(('detect', np.asarray(result[0]).reshape(-1, 3), flags.copy()))
        return result

    def prefilt(self, *args, **kwargs):
        metrics, threshold = original_prefilt(self, *args, **kwargs)
        trace.append(('prefilt', metrics.copy(), threshold))
        return metrics, threshold

    def filt(self, boxes, metrics, threshold, remove_edge, show=False):
        trace.append(('filt', np.asarray(boxes).reshape(-1, 3), metrics.copy(), threshold))
        return original_filt(self, boxes, metrics, threshold, remove_edge, show)

    monkeypatch.setattr(picker.Picker, 'minima_extract', minima)
    monkeypatch.setattr(picker.Picker, 'detect', detect)
    monkeypatch.setattr(picker.Picker, 'prefilt', prefilt)
    monkeypatch.setattr(picker.Picker, 'filt', filt)
    return trace


def assert_traces_equal(expected, actual):
    # Compare key names.
    assert [row[0] for row in expected] == [row[0] for row in actual]

    # Compare array shapes and values.
    for before, after in zip(expected, actual):
        assert len(before) == len(after)
        for a, b in zip(before[1:], after[1:]):
            np.testing.assert_array_equal(a, b, err_msg=before[0])
