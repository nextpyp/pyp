#!/usr/bin/env python3
"""Make a small preview image of an MRC, DM4, TIFF or EER file.

The website runs this when a file is clicked in its file browser, so it has to
answer quickly for files of any size:

  * It never holds a whole file. Single images and the middle slice of a volume
    are read in strips, the slice taken across the volume's thinnest side (a
    slice across X still has to read every section, so it costs the most). A
    movie shows the average of its middle 5% of frames, read one at a time.
  * It gives up on its own. Past --max-seconds a movie preview is finished from
    the frames read so far, and anything else stops with an error.
  * It starts fast, which means not importing the pyp package (about two
    seconds of imports). The two readers it shares with pyp are loaded straight
    from their files instead. Run it as a script, as bin/run/preview does.

Output with `--out -` (the default), on stdout:

    NXPV1\\n | uint32 length of JSON | uint32 length of image | JSON | WebP image

Both lengths are big-endian. The JSON describes the file and what the image
shows. When no preview could be made the image length is zero and the JSON has
"error" and "kind" ("unsupported", "timeout" or "failed") instead; the exit
status is then 3. Anything else this program or its helpers print goes to stderr.

With `--out FILE` the WebP is written to FILE and the JSON alone to stdout.
"""

import argparse
import importlib.util
import io
import json
import math
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

MARKER = b"NXPV1\n"

MRC_EXTENSIONS = ("mrc", "mrcs", "map", "ccp4", "rec", "ali")
# files that hold a 3D map or tomogram whatever their dimensions
VOLUME_EXTENSIONS = ("map", "ccp4", "rec")
# IMOD's aligned tilt series, sorted by angle: the middle section is the least
# tilted, which shows the sample far better than an average of every tilt
TILT_SERIES_EXTENSIONS = ("ali",)
# stacks of separate 2D images: slicing across them would mix unrelated pictures
STACK_EXTENSIONS = ("mrcs",) + TILT_SERIES_EXTENSIONS
EXTENSIONS = MRC_EXTENSIONS + ("dm4", "tif", "tiff", "eer")

TIFF_MAGICS = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")

IMOD_DIR = os.environ.get("IMOD_DIR") or "/opt/IMOD"

# how much of a section to hold at full resolution while binning it
STRIP_PIXELS = 16 * 1024 * 1024

# a movie is a thin stack of detector-sized frames
MOVIE_MIN_FRAME = 512
MOVIE_MAX_DEPTH_RATIO = 0.1
# a movie preview averages this share of the frames, from the middle of the movie
AVERAGED_FRACTION = 0.05


class PreviewError(Exception):
    kind = "failed"


class Unsupported(PreviewError):
    kind = "unsupported"


class TooSlow(PreviewError):
    kind = "timeout"


class Budget:
    """The time this run is allowed to take."""

    def __init__(self, seconds):
        self.deadline = time.monotonic() + seconds

    def remaining(self):
        return self.deadline - time.monotonic()

    def expired(self):
        return self.remaining() <= 0

    def check(self):
        if self.expired():
            raise TooSlow("The preview took too long")


def _load_sibling(name):
    """Load a module that sits next to this file without importing the pyp package."""
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(f"_preview_{name}", os.path.join(here, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def choose_mode(fmt, extension, nx, ny, nz):
    """What to show for a file: "single", "slice" (the middle one) or "average".

    Nothing in these formats says whether a stack is a movie or a volume, so
    this goes by shape, or by extension where that settles it. Movies are
    averaged; maps, tomograms, tilt series and particle stacks show their
    middle slice.
    """
    if nz <= 1:
        return "single"
    if fmt == "eer":
        return "average"
    if extension in VOLUME_EXTENSIONS or extension in TILT_SERIES_EXTENSIONS:
        return "slice"
    frame = min(nx, ny)
    if frame >= MOVIE_MIN_FRAME and nz < MOVIE_MAX_DEPTH_RATIO * frame:
        return "average"
    return "slice"


def choose_axis(extension, nx, ny, nz):
    """Which axis a slice of a volume is taken across: "x", "y" or "z".

    The thinnest one, so the picture is the volume's largest plane: a 512 x 124
    x 720 tomogram shows a 512 x 720 XZ slice. Z wins ties, and stacks of 2D
    images are always shown one image at a time.
    """
    if extension in STACK_EXTENSIONS or nz <= min(nx, ny):
        return "z"
    return "y" if ny <= nx else "x"


def middle_frames(nz):
    """The frames a movie preview averages: (first, count), the middle 5%, at least one."""
    count = max(1, min(nz, math.ceil(nz * AVERAGED_FRACTION)))
    return (nz - count) // 2, count


def eer_groups(nz, size):
    """How IMOD splits `nz` EER frames when asked to sum them `size` at a time.

    It makes ceil(nz / size) groups and spreads the frames evenly over them,
    the smaller groups first: 434 frames in sums of 22 are 6 groups of 21 then
    14 of 22. Returns the (first frame, frame count) of each group.
    """
    count = -(-nz // size)
    base, extra = divmod(nz, count)
    groups = []
    first = 0
    for group in range(count):
        frames = base + (1 if group >= count - extra else 0)
        groups.append((first, frames))
        first += frames
    return groups


def middle_eer_group(nz, size):
    """(index, first frame, frame count) of the group nearest the middle of the movie."""
    groups = eer_groups(nz, size)
    index = min(range(len(groups)), key=lambda g: abs(2 * groups[g][0] + groups[g][1] - nz))
    return (index,) + groups[index]


def bin_factor(nx, ny, size):
    """The whole-number binning that brings the longer side down to `size` or less."""
    b = -(-max(nx, ny) // size)
    return max(1, min(b, nx, ny))


def bin2d(a, b):
    """Average b x b blocks of a 2D array into float32, dropping any ragged edge."""
    if np.iscomplexobj(a):
        a = np.abs(a)
    if b == 1:
        return a.astype(np.float32)
    rows, cols = a.shape[0] // b, a.shape[1] // b
    # Add whole rows together first, then the columns of the much smaller
    # result: several times faster than reducing b x b blocks directly.
    by_row = a[: rows * b, : cols * b].reshape(rows, b, cols * b).sum(axis=1, dtype=np.float32)
    return by_row.reshape(rows, cols, b).sum(axis=2) / np.float32(b * b)


class Source:
    """An open image file: its dimensions, and how to read it binned."""

    fmt = None
    # True when row 0 is the bottom of the picture, as in MRC files
    bottom_up = False
    nx = ny = nz = 0
    dtype = None
    pixel_a = None

    # True when slices across X or Y can be read, see plane()
    planes = False

    def section(self, index, b, budget):
        raise NotImplementedError

    def plane(self, axis, index, b, budget):
        """The slice across `axis` at `index`, binned by `b`.

        Rows run along Z, so a "y" plane is (nz, nx) and an "x" plane (nz, ny).
        A "z" plane is just a section.
        """
        if axis == "z":
            return self.section(index, b, budget)
        raise NotImplementedError

    def average(self, b, budget):
        """Average the middle frames: (image, first frame, frames used, stopped early).

        Stops early once the budget is spent, as long as it has something to show.
        """
        first, wanted = middle_frames(self.nz)
        total = None
        count = 0
        for index in range(first, first + wanted):
            if count > 0 and budget.expired():
                break
            try:
                frame = self.section(index, b, budget)
            except TooSlow:
                if count == 0:
                    raise
                break
            if total is None:
                total = frame
            else:
                total += frame
            count += 1
        return total / np.float32(count), first, count, count < wanted

    def close(self):
        pass


class RawSource(Source):
    """Sections stored as plain arrays, read a strip at a time."""

    def read_rows(self, index, row_start, row_count):
        raise NotImplementedError

    def section(self, index, b, budget):
        rows, cols = self.ny // b, self.nx // b
        out = np.empty((rows, cols), dtype=np.float32)
        strip = max(1, STRIP_PIXELS // (self.nx * b)) * b
        for row in range(0, rows * b, strip):
            budget.check()
            count = min(strip, rows * b - row)
            out[row // b : (row + count) // b] = bin2d(self.read_rows(index, row, count), b)
        return out


class MrcSource(RawSource):
    fmt = "mrc"
    bottom_up = True

    def __init__(self, path):
        self.header_module = _load_sibling("mrc_header")
        self.f = open(path, "rb")
        headerbytes = self.f.read(1024)
        if len(headerbytes) < 1024:
            raise Unsupported("The file is too short to be an MRC file")
        try:
            self.header = self.header_module.parseHeader(headerbytes)
        except ValueError:
            # parseHeader's message tells a programmer how to convert the file,
            # which is no use to someone looking at a file browser
            raise Unsupported("The file is not in a readable MRC format")
        try:
            self.dtype = str(self.header_module.section_dtype(self.header))
        except ValueError as e:
            raise Unsupported(str(e))
        self.nx = int(self.header["nx"])
        self.ny = int(self.header["ny"])
        self.nz = max(1, int(self.header["nz"]))
        if self.nx <= 0 or self.ny <= 0:
            raise Unsupported("The MRC header describes no image data")
        mx, xlen = int(self.header["mx"]), float(self.header["xlen"])
        if mx > 0 and xlen > 0 and np.isfinite(xlen):
            self.pixel_a = xlen / mx

    planes = True

    def read_rows(self, index, row_start, row_count):
        try:
            return self.header_module.read_section(self.f, self.header, index, row_start, row_count)
        except ValueError as e:
            raise Unsupported(str(e))

    def plane(self, axis, index, b, budget):
        if axis == "z":
            return self.section(index, b, budget)
        if axis == "y":
            # one row of each section: a short read per section
            def line(z):
                return self.read_rows(z, index, 1)[0]
            width = self.nx
        elif axis == "x":
            # one column of each section, which takes the whole section to read;
            # sections are small when X is the thinnest side
            def line(z):
                rows = []
                strip = max(1, STRIP_PIXELS // self.nx)
                for row in range(0, self.ny, strip):
                    budget.check()
                    rows.append(self.read_rows(z, row, min(strip, self.ny - row))[:, index])
                return np.concatenate(rows)
            width = self.ny
        else:
            raise ValueError(f"no such axis: {axis}")
        rows = self.nz // b
        out = np.empty((rows, width // b), dtype=np.float32)
        for row in range(rows):
            budget.check()
            out[row] = bin2d(np.stack([line(row * b + i) for i in range(b)]), b)[0]
        return out

    def close(self):
        self.f.close()


class Dm4Source(RawSource):
    fmt = "dm4"

    def __init__(self, path):
        dm = _load_sibling("digital_micrograph")
        self.f = open(path, "rb")
        # the reader narrates as it parses
        with open(os.devnull, "w") as quiet:
            stdout, sys.stdout = sys.stdout, quiet
            try:
                self.nx, self.ny, self.nz, self.offset, self.np_dtype = dm.DigitalMicrographReader(
                    self.f
                ).get_image_info()
            finally:
                sys.stdout = stdout
        self.dtype = str(self.np_dtype)
        if self.nx <= 0 or self.ny <= 0 or self.nz <= 0:
            raise Unsupported("The DM4 file describes no image data")

    def read_rows(self, index, row_start, row_count):
        self.f.seek(self.offset + (index * self.ny + row_start) * self.nx * self.np_dtype.itemsize)
        data = np.fromfile(self.f, self.np_dtype, row_count * self.nx)
        if data.size != row_count * self.nx:
            raise Unsupported("The DM4 file ends before the data it describes")
        return data.reshape(row_count, self.nx)

    def close(self):
        self.f.close()


class TiffSource(Source):
    """TIFF pages decoded by Pillow, one page at a time."""

    fmt = "tiff"

    def __init__(self, path):
        from PIL import Image

        # detector frames are far larger than the size Pillow treats as a
        # decompression bomb
        Image.MAX_IMAGE_PIXELS = None
        self.image = Image.open(path)
        if self.image.format != "TIFF":
            raise Unsupported("The file is not a TIFF image")
        self.nx, self.ny = self.image.size
        self.nz = getattr(self.image, "n_frames", 1)
        self.dtype = self.image.mode

    def section(self, index, b, budget):
        budget.check()
        self.image.seek(index)
        a = np.asarray(self.image)
        if a.ndim == 3:
            a = a[..., :3].mean(axis=2)
        if a.ndim != 2:
            raise Unsupported("The TIFF pages are not images")
        return bin2d(a, b)

    def close(self):
        self.image.close()


# child processes and temporary folders to clean up if the run is cancelled
_children = set()
_temp_dirs = set()


def run_imod(program, args, budget, env=None, stdin=None):
    """Run an IMOD program within the time left, returning what it printed."""
    remaining = budget.remaining()
    if remaining <= 0:
        raise TooSlow("The preview took too long")
    environment = dict(os.environ, IMOD_DIR=IMOD_DIR)
    environment.update(env or {})
    try:
        process = subprocess.Popen(
            [os.path.join(IMOD_DIR, "bin", program)] + [str(a) for a in args],
            stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=environment,
        )
    except OSError as e:
        raise PreviewError(f"Could not run {program}: {e}")
    _children.add(process)
    try:
        output, _ = process.communicate(stdin.encode() if stdin is not None else None, timeout=remaining)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        raise TooSlow("The preview took too long")
    finally:
        _children.discard(process)
    text = output.decode(errors="replace")
    if process.returncode != 0 or "ERROR" in text:
        errors = [line.strip() for line in text.splitlines() if "ERROR" in line]
        raise Unsupported(errors[0] if errors else f"{program} failed")
    return text


def imod_dimensions(path, budget, env=None):
    words = run_imod("header", ["-size", path], budget, env=env).split()
    try:
        nx, ny, nz = (int(w) for w in words[-3:])
    except ValueError:
        raise Unsupported("Could not read the image dimensions")
    return nx, ny, nz


class ImodSource(Source):
    """A file only IMOD can read. IMOD converts what is needed into a temporary MRC."""

    fmt = "imod"

    def __init__(self, path, budget, fmt):
        self.path = path
        self.fmt = fmt
        self.bottom_up = True
        self.env = {}
        if fmt == "eer":
            # read frames at the detector's physical resolution; the default
            # can be super-resolution, at 4 or 16 times the pixels
            self.env["IMOD_READ_EER_SUPER_RES"] = "0"
        self.nx, self.ny, self.nz = imod_dimensions(path, budget, self.env)
        self.dtype = fmt

    def _reduced(self, b, budget, convert):
        tmp = tempfile.mkdtemp(prefix="nextpyp-preview-")
        _temp_dirs.add(tmp)
        try:
            reduced = os.path.join(tmp, "reduced.mrc")
            convert(reduced)
            source = MrcSource(reduced)
            try:
                return source.section(0, b, budget)
            finally:
                source.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            _temp_dirs.discard(tmp)

    def section(self, index, b, budget):
        return self._reduced(
            b,
            budget,
            lambda out: run_imod(
                "newstack", ["-quiet", "-mode", "2", "-secs", index, self.path, out], budget, env=self.env
            ),
        )

    def average(self, b, budget):
        first, count = middle_frames(self.nz)
        if self.fmt == "eer":
            # IMOD can sum EER frames in groups as it reads them, decoding only
            # the group asked for: far faster than reading the frames one by one.
            # Its groups don't fall exactly on the middle 5%; take the nearest.
            env = dict(self.env, IMOD_READ_EER_Z_SUMMING=str(count))
            group, first, count = middle_eer_group(self.nz, count)
            convert = lambda out: run_imod(
                "newstack", ["-quiet", "-mode", "2", "-secs", group, self.path, out], budget, env=env
            )
        else:
            # section numbers from 0, last one included
            last = first + count - 1
            convert = lambda out: run_imod(
                "avgstack", [], budget, env=self.env, stdin=f"{self.path}\n{out}\n{first},{last}\n"
            )
        return self._reduced(b, budget, convert), first, count, False


def file_extension(path):
    name = os.path.basename(path)
    return name.rsplit(".", 1)[-1].lower() if "." in name else ""


def sniff(path):
    """The format to read `path` as: "mrc", "dm4", "tiff" or "eer"."""
    extension = file_extension(path)
    if extension not in EXTENSIONS:
        raise Unsupported("Previews are not available for this type of file")
    with open(path, "rb") as f:
        is_tiff = f.read(4) in TIFF_MAGICS
    if extension == "eer":
        if not is_tiff:
            raise Unsupported("The file is not an EER movie")
        return "eer"
    if extension == "dm4":
        return "dm4"
    if extension in ("tif", "tiff"):
        if not is_tiff:
            raise Unsupported("The file is not a TIFF image")
        return "tiff"
    # TIFF images turn up with MRC names
    return "tiff" if is_tiff else "mrc"


def open_source(path, fmt, budget):
    if fmt == "mrc":
        return MrcSource(path)
    if fmt == "eer":
        return ImodSource(path, budget, "eer")
    try:
        return Dm4Source(path) if fmt == "dm4" else TiffSource(path)
    except PreviewError:
        raise
    except Exception as e:
        # a variant the reader here does not handle: let IMOD try
        print(f"preview: falling back to IMOD for {fmt}: {type(e).__name__}: {e}", file=sys.stderr)
        return ImodSource(path, budget, fmt)


def to_webp(image, bottom_up):
    """Stretch a float image to 8 bits and encode it."""
    from PIL import Image

    image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
    # Clip to the bulk of the values, as the import previews do: a few hot or
    # dead pixels would otherwise take the whole range for themselves.
    low, high = (float(v) for v in np.percentile(image, [0.1, 99.9]))
    if high <= low:
        low, high = float(image.min()), float(image.max())
    if high > low:
        levels = ((np.clip(image, low, high) - low) * (255.0 / (high - low)) + 0.5).astype(np.uint8)
    else:
        levels = np.zeros(image.shape, dtype=np.uint8)
    if bottom_up:
        levels = levels[::-1]
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(levels), "L").save(buffer, "WEBP", quality=85, method=4)
    return buffer.getvalue()


def make_preview(path, size, budget):
    """Returns (info, webp bytes) for the file at `path`."""
    try:
        stat = os.stat(path)
    except OSError as e:
        raise Unsupported(f"The file could not be read: {e.strerror}")
    info = {"size": stat.st_size, "mtimeNs": stat.st_mtime_ns}

    try:
        fmt = sniff(path)
        source = open_source(path, fmt, budget)
    except OSError as e:
        raise Unsupported(f"The file could not be read: {e.strerror or e}")
    try:
        nx, ny, nz = source.nx, source.ny, source.nz
        mode = choose_mode(fmt, file_extension(path), nx, ny, nz)
        b = bin_factor(nx, ny, size)
        info.update(format=fmt, nx=nx, ny=ny, nz=nz, mode=mode, dtype=source.dtype)
        if source.pixel_a is not None:
            info["pixelA"] = round(source.pixel_a, 4)

        if mode == "average":
            image, first, frames, partial = source.average(b, budget)
            info.update(firstFrame=first, frames=frames, partial=partial)
        elif mode == "slice":
            axis = choose_axis(file_extension(path), nx, ny, nz) if source.planes else "z"
            across = {"x": nx, "y": ny, "z": nz}[axis]
            index = across // 2
            if axis != "z":
                width = nx if axis == "y" else ny
                b = bin_factor(width, nz, size)
                info.update(axis=axis)
            image = source.plane(axis, index, b, budget)
            info.update(section=index)
        else:
            image = source.section(0, b, budget)
            info.update(section=0)

        webp = to_webp(image, source.bottom_up)
        info.update(width=int(image.shape[1]), height=int(image.shape[0]))
        return info, webp
    except OSError as e:
        raise Unsupported(f"The file could not be read: {e.strerror or e}")
    finally:
        source.close()


def _cancel():
    for process in list(_children):
        try:
            process.kill()
        except OSError:
            pass
    for tmp in list(_temp_dirs):
        shutil.rmtree(tmp, ignore_errors=True)
    os._exit(130)


def _cancel_when_stdin_closes():
    """Stop as soon as whoever started this run closes its end of stdin.

    The website cannot signal a process running as another user, but it can
    close a pipe.
    """

    def watch():
        try:
            while os.read(0, 4096):
                pass
        except OSError:
            pass
        _cancel()

    threading.Thread(target=watch, daemon=True).start()


def _on_alarm(signum, frame):
    raise TooSlow("The preview took too long")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Make a small preview image of an MRC, DM4, TIFF or EER file.")
    parser.add_argument("path")
    parser.add_argument("--size", type=int, default=512, help="longest side of the preview, in pixels")
    parser.add_argument("--max-seconds", type=float, default=30.0, help="give up, or settle for fewer frames, after this long")
    parser.add_argument("--out", default="-", help="where to write the image; - streams it to stdout with its description")
    parser.add_argument("--cancel-on-stdin-close", action="store_true", help="stop when stdin reaches end of file")
    args = parser.parse_args(argv)
    size = max(64, min(2048, args.size))

    # keep stdout for the result alone: whatever else prints goes to stderr
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)

    if args.cancel_on_stdin_close:
        _cancel_when_stdin_closes()

    budget = Budget(args.max_seconds)
    # a last resort for a read that hangs past the budget
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(int(args.max_seconds) + 5)

    try:
        info, webp = make_preview(args.path, size, budget)
        status = 0
    except PreviewError as e:
        info, webp, status = {"error": str(e), "kind": e.kind}, b"", 3
    except Exception as e:
        import traceback

        traceback.print_exc(file=sys.stderr)
        info, webp, status = {"error": f"{type(e).__name__}: {e}", "kind": "failed"}, b"", 3
    finally:
        signal.alarm(0)

    description = json.dumps(info).encode()
    if args.out == "-":
        out.write(MARKER + struct.pack(">II", len(description), len(webp)) + description + webp)
    else:
        if webp:
            with open(args.out, "wb") as f:
                f.write(webp)
        out.write(description + b"\n")
    out.flush()
    return status


if __name__ == "__main__":
    sys.exit(main())
