"""File previews for the website's file browser (src/pyp/inout/image/preview.py)."""

import importlib.util
import io
import json
import os
import struct
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "src" / "pyp" / "inout" / "image" / "preview.py"


def _load_preview():
    # the way bin/run/preview runs it: as a file, not as part of the pyp package
    spec = importlib.util.spec_from_file_location("preview_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pv = _load_preview()

MODES = {0: np.uint8, 1: np.int16, 2: np.float32, 6: np.uint16, 12: np.float16}
IMOD_STAMP = 1146047817


def write_mrc(path, data, mode, big_endian=False, extended=0, imod_flags=None, amin=0.0, pixel=None):
    """Write `data` (2D or 3D) as an MRC file with just enough header to be read."""
    data = np.asarray(data)
    if data.ndim == 2:
        data = data[np.newaxis]
    nz, ny, nx = data.shape
    order = ">" if big_endian else "<"
    header = bytearray(1024)
    struct.pack_into(order + "4i", header, 0, nx, ny, nz, mode)
    struct.pack_into(order + "3i", header, 28, nx, ny, nz)
    if pixel is not None:
        struct.pack_into(order + "3f", header, 40, nx * pixel, ny * pixel, nz * pixel)
    struct.pack_into(order + "f", header, 76, amin)
    struct.pack_into(order + "i", header, 92, extended)
    if imod_flags is not None:
        struct.pack_into(order + "2i", header, 152, IMOD_STAMP, imod_flags)
    header[208:212] = b"MAP "
    header[212:216] = b"\x11\x11\x00\x00" if big_endian else b"\x44\x44\x00\x00"
    Path(path).write_bytes(bytes(header) + b"\xff" * extended + data.astype(data.dtype.newbyteorder(order)).tobytes())


def budget():
    return pv.Budget(1000)


def decode(webp):
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(webp)).convert("L"))


@pytest.mark.parametrize(
    "fmt, extension, shape, expected",
    [
        ("mrc", "mrc", (4096, 4096, 1), "single"),
        ("mrc", "mrc", (4096, 4096, 40), "average"),
        ("mrc", "mrcs", (5760, 4092, 50), "average"),
        ("tiff", "tif", (11520, 8184, 60), "average"),
        ("eer", "eer", (4096, 4096, 434), "average"),
        # volumes: roughly cubic, or named as one
        ("mrc", "mrc", (256, 256, 256), "slice"),
        ("mrc", "mrc", (928, 928, 464), "slice"),
        ("mrc", "rec", (4096, 4096, 300), "slice"),
        ("mrc", "map", (512, 512, 40), "slice"),
        # aligned tilt series: shaped like a movie, but the middle tilt is the one to show
        ("mrc", "ali", (4096, 4096, 41), "slice"),
        # particle and class-average stacks: frames too small to be a movie
        ("mrc", "mrcs", (256, 256, 20), "slice"),
        ("mrc", "mrcs", (64, 64, 5), "slice"),
        ("mrc", "mrcs", (320, 320, 100000), "slice"),
    ],
)
def test_choose_mode(fmt, extension, shape, expected):
    assert pv.choose_mode(fmt, extension, *shape) == expected


def test_bin_factor_brings_long_side_within_size():
    assert pv.bin_factor(4096, 4096, 512) == 8
    assert pv.bin_factor(5760, 4092, 512) == 12
    assert pv.bin_factor(300, 200, 512) == 1
    # never bins a thin image away to nothing
    assert pv.bin_factor(4096, 4, 512) == 4


def test_bin2d_averages_blocks_and_drops_ragged_edge():
    a = np.arange(5 * 7, dtype=np.int16).reshape(5, 7)
    out = pv.bin2d(a, 2)
    assert out.dtype == np.float32
    assert out.shape == (2, 3)
    assert out[0, 0] == pytest.approx(np.mean([0, 1, 7, 8]))
    assert out[1, 2] == pytest.approx(np.mean([18, 19, 25, 26]))
    assert np.array_equal(pv.bin2d(a, 1), a.astype(np.float32))


def test_bin2d_takes_magnitude_of_complex_data():
    a = np.full((2, 2), 3 + 4j, dtype=np.complex64)
    assert pv.bin2d(a, 2)[0, 0] == pytest.approx(5.0)


@pytest.mark.parametrize("mode", sorted(MODES))
@pytest.mark.parametrize("big_endian", [False, True])
def test_mrc_section_reads_every_mode_in_either_byte_order(tmp_path, mode, big_endian):
    data = (np.arange(6 * 8).reshape(6, 8) % 100).astype(MODES[mode])
    path = tmp_path / "image.mrc"
    write_mrc(path, data, mode, big_endian=big_endian)
    source = pv.MrcSource(str(path))
    try:
        assert (source.nx, source.ny, source.nz) == (8, 6, 1)
        assert np.array_equal(source.section(0, 1, budget()), data.astype(np.float32))
    finally:
        source.close()


def test_mrc_section_skips_the_extended_header(tmp_path):
    data = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    path = tmp_path / "stack.mrc"
    write_mrc(path, data, 2, extended=200)
    source = pv.MrcSource(str(path))
    try:
        assert np.array_equal(source.section(2, 1, budget()), data[2])
    finally:
        source.close()


def test_mrc_section_is_read_in_strips(tmp_path, monkeypatch):
    data = np.random.default_rng(0).integers(0, 200, size=(64, 48)).astype(np.int16)
    path = tmp_path / "image.mrc"
    write_mrc(path, data, 1)
    monkeypatch.setattr(pv, "STRIP_PIXELS", 48 * 4 * 3)  # three binned rows at a time
    source = pv.MrcSource(str(path))
    calls = []
    read_rows = source.read_rows
    source.read_rows = lambda *a: calls.append(a) or read_rows(*a)
    try:
        out = source.section(0, 4, budget())
    finally:
        source.close()
    assert len(calls) > 1
    assert np.allclose(out, pv.bin2d(data, 4))


@pytest.mark.parametrize(
    "imod_flags, amin, expected",
    [
        (1, 0.0, np.int8),  # IMOD says signed
        (0, -5.0, np.uint8),  # IMOD says unsigned, whatever the minimum claims
        (None, -5.0, np.int8),  # no IMOD stamp: a negative minimum means signed
        (None, 0.0, np.uint8),  # pyp's default
    ],
)
def test_mode_0_signedness(tmp_path, imod_flags, amin, expected):
    data = np.array([[-3, -2], [1, 2]], dtype=np.int8)
    path = tmp_path / "bytes.mrc"
    write_mrc(path, data.view(np.uint8), 0, imod_flags=imod_flags, amin=amin)
    source = pv.MrcSource(str(path))
    try:
        assert source.dtype == str(np.dtype(expected))
        assert np.array_equal(source.section(0, 1, budget()), data.view(expected).astype(np.float32))
    finally:
        source.close()


def test_volume_shows_its_middle_slice(tmp_path):
    # each slice is a different gradient, so the picture says which one was read
    nz, n = 5, 32
    ramp = np.linspace(0, 1, n, dtype=np.float32)
    data = np.stack([np.tile(ramp * (z + 1), (n, 1)) for z in range(nz)])
    path = tmp_path / "volume.mrc"
    write_mrc(path, data, 2, pixel=1.5)
    info, webp = pv.make_preview(str(path), 512, budget())
    assert info["mode"] == "slice"
    assert info["section"] == 2
    assert (info["nx"], info["ny"], info["nz"]) == (n, n, nz)
    assert info["pixelA"] == pytest.approx(1.5)
    assert (info["width"], info["height"]) == (n, n)
    assert decode(webp).shape == (n, n)

    source = pv.MrcSource(str(path))
    try:
        assert np.array_equal(source.section(info["section"], 1, budget()), data[2])
    finally:
        source.close()


@pytest.mark.parametrize(
    "extension, shape, expected",
    [
        ("mrc", (256, 256, 256), "z"),
        ("mrc", (928, 928, 464), "z"),
        ("rec", (512, 124, 720), "y"),
        ("mrc", (124, 512, 720), "x"),
        ("map", (300, 200, 200), "z"),  # ties go to z
        ("mrc", (300, 200, 400), "y"),
        ("mrcs", (64, 64, 5000), "z"),  # particle stacks are never sliced across
        ("ali", (512, 124, 720), "z"),
    ],
)
def test_choose_axis_takes_the_thinnest_side(extension, shape, expected):
    assert pv.choose_axis(extension, *shape) == expected


def _labelled_volume(nx, ny, nz):
    """Every voxel holds its own coordinates, so any slice shows where it came from."""
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    return (x + 1000 * y + 1000000 * z).astype(np.float32)


@pytest.mark.parametrize(
    "shape, axis, expected_slice",
    [
        # (nx, ny, nz): the example from the request, Y the thinnest side
        ((40, 10, 60), "y", lambda v: v[:, 5, :]),
        ((10, 40, 60), "x", lambda v: v[:, :, 5]),
    ],
)
def test_volume_shows_its_largest_middle_plane(tmp_path, shape, axis, expected_slice):
    nx, ny, nz = shape
    data = _labelled_volume(nx, ny, nz)
    path = tmp_path / "tomogram.rec"
    write_mrc(path, data, 2)
    info, webp = pv.make_preview(str(path), 512, budget())
    assert info["mode"] == "slice"
    assert info["axis"] == axis
    assert info["section"] == 5
    wide = nx if axis == "y" else ny
    assert (info["width"], info["height"]) == (wide, nz)
    assert decode(webp).shape == (nz, wide)

    source = pv.MrcSource(str(path))
    try:
        assert np.array_equal(source.plane(axis, 5, 1, budget()), expected_slice(data))
    finally:
        source.close()


@pytest.mark.parametrize("axis", ["x", "y"])
def test_plane_is_binned_like_a_section(tmp_path, axis):
    data = _labelled_volume(16, 16, 8)
    path = tmp_path / "volume.mrc"
    write_mrc(path, data, 2)
    source = pv.MrcSource(str(path))
    try:
        plane = data[:, 3, :] if axis == "y" else data[:, :, 3]
        expected = plane.reshape(4, 2, 8, 2).mean(axis=(1, 3))
        assert np.allclose(source.plane(axis, 3, 2, budget()), expected)
    finally:
        source.close()


def test_large_plane_is_binned_to_the_preview_size(tmp_path):
    data = np.zeros((1200, 20, 600), dtype=np.uint8)  # nz, ny, nx
    path = tmp_path / "tall.mrc"
    write_mrc(path, data, 0)
    info, webp = pv.make_preview(str(path), 512, budget())
    assert info["axis"] == "y"
    assert max(info["width"], info["height"]) <= 512
    assert decode(webp).shape == (info["height"], info["width"])


@pytest.mark.parametrize(
    "nz, expected",
    [
        (2, (0, 1)),
        (4, (1, 1)),
        (20, (9, 1)),
        (40, (19, 2)),
        (60, (28, 3)),
        (100, (47, 5)),
        (434, (206, 22)),
    ],
)
def test_middle_frames_are_five_percent_from_the_middle(nz, expected):
    assert pv.middle_frames(nz) == expected


@pytest.mark.parametrize(
    "nz, size, expected",
    [
        # what IMOD 5 did with a 434-frame movie from EMPIAR-10424
        (434, 22, [(0, 21), (21, 21)]),
        (434, 5, [(0, 4), (4, 5), (9, 5)]),
        (434, 8, [(0, 7), (7, 7), (14, 7)]),
        (40, 2, [(0, 2), (2, 2), (4, 2)]),
    ],
)
def test_eer_groups_follow_imod(nz, size, expected):
    groups = pv.eer_groups(nz, size)
    assert groups[: len(expected)] == expected
    assert sum(count for _, count in groups) == nz
    assert all(first == prev + n for (prev, n), (first, _) in zip(groups, groups[1:]))


def test_middle_eer_group_is_the_one_nearest_the_middle():
    # IMOD sums frames 192-213 as group 9 of a 434-frame movie, and 214-235 as
    # group 10, whose middle is nearer the movie's (frame 217)
    assert pv.eer_groups(434, 22)[9] == (192, 22)
    assert pv.middle_eer_group(434, 22) == (10, 214, 22)
    assert pv.middle_eer_group(40, 2) == (9, 18, 2)


def test_movie_is_averaged_over_its_middle_frames(tmp_path):
    # every frame holds its own number, so the average says which were read
    nz, n = 40, 512
    data = np.stack([np.full((n, n), z, dtype=np.uint8) for z in range(nz)])
    path = tmp_path / "movie.mrc"
    write_mrc(path, data, 0)
    source = pv.MrcSource(str(path))
    try:
        assert pv.choose_mode("mrc", "mrc", source.nx, source.ny, source.nz) == "average"
        image, first, frames, partial = source.average(2, budget())
    finally:
        source.close()
    assert (first, frames, partial) == (19, 2, False)
    assert image.shape == (n // 2, n // 2)
    assert np.allclose(image, 19.5)

    info, _ = pv.make_preview(str(path), 256, budget())
    assert info["mode"] == "average"
    assert (info["firstFrame"], info["frames"]) == (19, 2)
    assert info["partial"] is False
    assert (info["width"], info["height"]) == (256, 256)


def test_average_settles_for_the_frames_read_when_time_runs_out(tmp_path):
    class SpentAfter(pv.Budget):
        def __init__(self, frames):
            super().__init__(1000)
            self.frames = frames
            self.read = 0

        def expired(self):
            return self.read >= self.frames

    nz, n = 60, 16  # averages frames 28, 29 and 30
    data = np.stack([np.full((n, n), float(z), dtype=np.float32) for z in range(nz)])
    path = tmp_path / "movie.mrc"
    write_mrc(path, data, 2)
    source = pv.MrcSource(str(path))
    spent = SpentAfter(2)
    section = source.section

    def counted(index, b, budget):
        frame = section(index, b, pv.Budget(1000))
        budget.read += 1
        return frame

    source.section = counted
    try:
        image, first, frames, partial = source.average(1, spent)
    finally:
        source.close()
    assert (first, frames, partial) == (28, 2, True)
    assert np.allclose(image, 28.5)


def test_no_time_at_all_is_an_error_not_an_empty_picture(tmp_path):
    path = tmp_path / "image.mrc"
    write_mrc(path, np.zeros((8, 8), dtype=np.float32), 2)
    with pytest.raises(pv.TooSlow):
        pv.make_preview(str(path), 512, pv.Budget(0))


def test_mrc_rows_run_bottom_up_and_tiff_rows_top_down():
    image = np.zeros((16, 16), dtype=np.float32)
    image[0] = 1.0  # row 0 bright
    top_down = decode(pv.to_webp(image, bottom_up=False))
    bottom_up = decode(pv.to_webp(image, bottom_up=True))
    assert top_down[0].mean() > 200 and top_down[-1].mean() < 50
    assert bottom_up[-1].mean() > 200 and bottom_up[0].mean() < 50
    assert pv.MrcSource.bottom_up and not pv.TiffSource.bottom_up and not pv.Dm4Source.bottom_up


def test_contrast_ignores_a_few_extreme_pixels():
    rng = np.random.default_rng(1)
    image = rng.normal(100, 10, size=(128, 128)).astype(np.float32)
    image[0, 0] = 1e9  # a hot pixel
    levels = decode(pv.to_webp(image, bottom_up=False))
    # without clipping, everything but the hot pixel would land on one level
    assert levels.std() > 20


def test_flat_and_non_finite_images_still_encode():
    assert decode(pv.to_webp(np.full((8, 8), 7.0, dtype=np.float32), False)).max() == 0
    image = np.full((8, 8), np.nan, dtype=np.float32)
    assert decode(pv.to_webp(image, False)).shape == (8, 8)


def test_tiff_stack_is_read_page_by_page(tmp_path):
    from PIL import Image

    n, pages = 520, 3
    frames = [np.full((n, n + 80), 10 * (i + 1), dtype=np.uint8) for i in range(pages)]
    frames[1][:10] = 250
    path = tmp_path / "movie.tif"
    Image.fromarray(frames[0]).save(
        path, save_all=True, append_images=[Image.fromarray(f) for f in frames[1:]], compression="tiff_lzw"
    )
    assert pv.sniff(str(path)) == "tiff"
    source = pv.TiffSource(str(path))
    try:
        assert (source.nx, source.ny, source.nz) == (n + 80, n, pages)
        assert np.array_equal(source.section(1, 1, budget()), frames[1].astype(np.float32))
        # three pages: the middle 5% is the middle page alone
        image, first, count, partial = source.average(1, budget())
    finally:
        source.close()
    assert (first, count) == (1, 1)
    assert np.array_equal(image, frames[1].astype(np.float32))

    info, _ = pv.make_preview(str(path), 512, budget())
    assert info["format"] == "tiff" and info["mode"] == "average"
    assert (info["firstFrame"], info["frames"]) == (1, 1)


def test_tiff_with_an_mrc_name_is_read_as_tiff(tmp_path):
    from PIL import Image

    path = tmp_path / "frame.mrc"
    Image.fromarray(np.arange(64, dtype=np.uint8).reshape(8, 8)).save(path, format="TIFF")
    assert pv.sniff(str(path)) == "tiff"
    info, webp = pv.make_preview(str(path), 512, budget())
    assert info["format"] == "tiff" and info["mode"] == "single"
    assert decode(webp).shape == (8, 8)


def test_dm4_frames_are_read_from_the_offset_the_tags_give(tmp_path, monkeypatch):
    nx, ny, nz, offset = 6, 4, 3, 123
    data = np.arange(nz * ny * nx, dtype=">i4").reshape(nz, ny, nx)
    path = tmp_path / "stack.dm4"
    path.write_bytes(b"\x00" * offset + data.tobytes())

    class FakeReader:
        def __init__(self, f):
            print("narration that must not reach stdout")

        def get_image_info(self):
            return [nx, ny, nz, offset, np.dtype(">i4")]

    load = pv._load_sibling
    monkeypatch.setattr(
        pv,
        "_load_sibling",
        lambda name: types.SimpleNamespace(DigitalMicrographReader=FakeReader)
        if name == "digital_micrograph"
        else load(name),
    )
    source = pv.Dm4Source(str(path))
    try:
        assert (source.nx, source.ny, source.nz) == (nx, ny, nz)
        assert np.array_equal(source.section(2, 1, budget()), data[2].astype(np.float32))
        assert np.array_equal(source.read_rows(1, 1, 2), data[1, 1:3])
    finally:
        source.close()


@pytest.mark.parametrize(
    "name, content, message",
    [
        ("notes.txt", b"hello", "not available"),
        ("short.mrc", b"\x00" * 100, "too short"),
        ("garbage.mrc", b"\x07" * 4096, "not in a readable MRC format"),
        ("fake.tif", b"not a tiff at all", "not a TIFF"),
        ("fake.eer", b"not an eer at all", "not an EER"),
    ],
)
def test_unreadable_files_are_reported_as_unsupported(tmp_path, name, content, message):
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(pv.Unsupported, match=message):
        pv.make_preview(str(path), 512, budget())


def test_truncated_mrc_is_unsupported(tmp_path):
    path = tmp_path / "cut.mrc"
    write_mrc(path, np.zeros((3, 16, 16), dtype=np.float32), 2)
    path.write_bytes(path.read_bytes()[: 1024 + 16 * 16 * 4])  # only the first section survives
    with pytest.raises(pv.Unsupported, match="ends before"):
        pv.make_preview(str(path), 512, budget())


def test_four_bit_mrc_is_unsupported(tmp_path):
    path = tmp_path / "packed.mrc"
    write_mrc(path, np.zeros((4, 4), dtype=np.uint8), 101)
    with pytest.raises(pv.Unsupported, match="4-bit"):
        pv.make_preview(str(path), 512, budget())


def test_missing_file_is_unsupported(tmp_path):
    with pytest.raises(pv.Unsupported, match="could not be read"):
        pv.make_preview(str(tmp_path / "gone.mrc"), 512, budget())


def run_script(*args, **kwargs):
    return subprocess.run([sys.executable, "-I", str(SCRIPT), *args], capture_output=True, **kwargs)


def parse_stream(stdout):
    assert stdout.startswith(pv.MARKER)
    start = len(pv.MARKER)
    json_length, image_length = struct.unpack(">II", stdout[start : start + 8])
    body = stdout[start + 8 :]
    assert len(body) == json_length + image_length
    return json.loads(body[:json_length]), body[json_length:]


def test_script_streams_description_and_image(tmp_path):
    data = np.random.default_rng(2).normal(size=(40, 60)).astype(np.float32)
    path = tmp_path / "image.mrc"
    write_mrc(path, data, 2)
    result = run_script("--size", "512", "--", str(path))
    assert result.returncode == 0, result.stderr.decode()
    info, webp = parse_stream(result.stdout)
    assert info["format"] == "mrc" and info["mode"] == "single"
    assert info["size"] == os.path.getsize(path)
    assert info["mtimeNs"] == os.stat(path).st_mtime_ns
    assert decode(webp).shape == (40, 60)


def test_script_reports_failures_in_the_same_stream(tmp_path):
    path = tmp_path / "garbage.mrc"
    path.write_bytes(b"\x07" * 4096)
    result = run_script("--", str(path))
    assert result.returncode == 3
    info, webp = parse_stream(result.stdout)
    assert info["kind"] == "unsupported"
    assert "not in a readable MRC format" in info["error"]
    assert webp == b""


def test_script_writes_image_to_a_file_when_asked(tmp_path):
    path = tmp_path / "image.mrc"
    write_mrc(path, np.eye(16, dtype=np.float32), 2)
    out = tmp_path / "preview.webp"
    result = run_script("--out", str(out), "--", str(path))
    assert result.returncode == 0, result.stderr.decode()
    assert json.loads(result.stdout)["format"] == "mrc"
    assert decode(out.read_bytes()).shape == (16, 16)


def test_script_stops_when_stdin_closes(tmp_path):
    # a movie slow enough to still be running when stdin is closed
    nz, n = 40, 1024
    path = tmp_path / "movie.mrc"
    write_mrc(path, np.zeros((1, n, n), dtype=np.float32), 2)
    with open(path, "r+b") as f:
        f.truncate(1024 + nz * n * n * 4)
        f.seek(8)
        f.write(struct.pack("<i", nz))
    process = subprocess.Popen(
        [sys.executable, "-I", str(SCRIPT), "--cancel-on-stdin-close", "--", str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    process.stdin.close()
    stdout = process.stdout.read()
    assert process.wait(timeout=60) == 130
    assert stdout == b""


def test_script_keeps_running_while_stdin_stays_open(tmp_path):
    path = tmp_path / "image.mrc"
    write_mrc(path, np.eye(16, dtype=np.float32), 2)
    process = subprocess.Popen(
        [sys.executable, "-I", str(SCRIPT), "--cancel-on-stdin-close", "--", str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    # stdin is still open here: the script has to finish on its own
    stdout = process.stdout.read()
    assert process.wait(timeout=60) == 0
    process.stdin.close()
    info, webp = parse_stream(stdout)
    assert info["format"] == "mrc" and webp


def test_mrc_module_still_exports_the_header_code():
    from pyp.inout.image import mrc, mrc_header

    assert mrc.parseHeader is mrc_header.parseHeader
    assert mrc.isSwapped is mrc_header.isSwapped
    assert mrc.looks_like_tiff is mrc_header.looks_like_tiff
    assert mrc.mrc2numpy is mrc_header.mrc2numpy
    assert mrc.header_fields is mrc_header.header_fields
    assert mrc.TIFF_MAGICS is mrc_header.TIFF_MAGICS
