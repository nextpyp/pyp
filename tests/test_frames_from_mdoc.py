"""frames_from_mdoc accepts DateTime before or after SubFramePath."""

from pyp.preprocess import frames_from_mdoc


CLASSIC = """
PixelSpacing = 2.12
DateTime = 01-Jan-30  00:00:00

[ZValue = 0]
TiltAngle = -60.0
SubFramePath = X:\\data\\TS_54_001_-60.0.tif
DateTime = 15-Jan-23  14:32:01

[ZValue = 1]
TiltAngle = -57.0
SubFramePath = X:\\data\\TS_54_002_-57.0.tif
DateTime = 15-Jan-23  14:33:10
"""

# HeLa mitochondria mdocs put DateTime ahead of SubFramePath. Times are reversed
# relative to file order so a correct bind still sorts by timestamp.
REVERSED = """
PixelSpacing = 2.12
DateTime = 01-Jan-20  00:00:00

[ZValue = 0]
TiltAngle = -60.0
DateTime = 15-Jan-23  14:33:10
SubFramePath = X:\\data\\TS_54_001_-60.0.tif

[ZValue = 1]
TiltAngle = -57.0
DateTime = 15-Jan-23  14:32:01
SubFramePath = X:\\data\\TS_54_002_-57.0.tif
"""


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text.strip() + "\n")
    return str(path)


def test_frames_from_mdoc_datetime_after_subframe(tmp_path):
    path = _write(tmp_path, "TS_54.mdoc", CLASSIC)
    frames = frames_from_mdoc([path], {"scope_tilt_axis": 0.0})
    assert [frame[0] for frame in frames] == [
        "TS_54_001_-60.0.tif",
        "TS_54_002_-57.0.tif",
    ]
    assert [frame[1] for frame in frames] == [-60.0, -57.0]
    assert [frame[2] for frame in frames] == [0, 1]


def test_frames_from_mdoc_datetime_before_subframe(tmp_path):
    path = _write(tmp_path, "TS_54.mdoc", REVERSED)
    frames = frames_from_mdoc([path], {"scope_tilt_axis": 0.0})
    assert [frame[0] for frame in frames] == [
        "TS_54_002_-57.0.tif",
        "TS_54_001_-60.0.tif",
    ]
    assert [frame[1] for frame in frames] == [-57.0, -60.0]
    assert [frame[2] for frame in frames] == [0, 1]
