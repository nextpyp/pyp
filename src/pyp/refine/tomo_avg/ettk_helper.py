#!/usr/bin/env python3
"""
Patch the serialized `average` (Blitz Array<double,3>) for one reference in *_averages.bin
(nbfWedgedAverageImage3D::serialize output).

All fields except the chosen reference's `average` block are copied verbatim from the
source string (required: C++ writes references.size() without a separator before lwedge,
and wedge/flags must keep their original newlines and float spellings).

Empty Blitz extents (hi < lo) yield zero elements between `[` and `]`.

Default float_format `.6g` matches Blitz/std::ostream default precision (size-friendly).

Axis convention
---------------
The C++ side builds the Blitz `Array<double,3>` via `vtkToBlitzReference` with
`ColumnMajorArray<3>` storage and strides `(1, dim[0], dim[0]*dim[1])`. That means
Blitz indices `(i1, i2, i3)` physically map to `(x, y, z)`, with x = fastest in the
underlying VTK/MRC buffer. Blitz `operator<<` then writes i1 outermost / i3 innermost,
so the on-disk text is ordered **x outer, z inner**.

To match the standard ``mrcfile`` / ``np.frombuffer(..., '<f4').reshape((nz,ny,nx))``
convention, this module exposes/accepts the average as a ``(nz, ny, nx)`` array and
transposes to/from the bin's native ``(nx, ny, nz)`` Blitz layout internally.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Iterator

import numpy as np


class _Scan:
    """Whitespace-based scanner compatible with C++ >> for ints / floats."""

    __slots__ = ("s", "n", "i")

    def __init__(self, s: str) -> None:
        self.s = s
        self.n = len(s)
        self.i = 0

    def eof(self) -> bool:
        return self.i >= self.n

    def _ws(self) -> None:
        while self.i < self.n and self.s[self.i].isspace():
            self.i += 1

    def read_int(self) -> int:
        self._ws()
        j = self.i
        if j < self.n and self.s[j] in "+-":
            j += 1
        k = j
        while k < self.n and self.s[k].isdigit():
            k += 1
        if k == j:
            raise ValueError(f"expected int at offset {self.i}")
        v = int(self.s[self.i : k])
        self.i = k
        return v

    def read_float(self) -> float:
        self._ws()
        j = self.i
        if j < self.n and self.s[j] in "+-":
            j += 1
        seen_dot = False
        saw_digit = False
        k = j
        while k < self.n:
            ch = self.s[k]
            if ch.isdigit():
                saw_digit = True
                k += 1
                continue
            if ch == "." and not seen_dot:
                seen_dot = True
                k += 1
                continue
            break
        if not saw_digit:
            raise ValueError(f"expected float at offset {self.i}")
        if k < self.n and self.s[k] in "eE":
            k += 1
            if k < self.n and self.s[k] in "+-":
                k += 1
            dk = k
            while k < self.n and self.s[k].isdigit():
                k += 1
            if dk == k:
                raise ValueError(f"bad exponent at offset {self.i}")
        v = float(self.s[self.i : k])
        self.i = k
        return v

    def read_float_token(self) -> str:
        """Same span as :meth:`read_float`, returned as the original text."""
        self._ws()
        start = self.i
        self.read_float()
        return self.s[start : self.i]

    def expect_char(self, ch: str) -> None:
        self._ws()
        if self.eof() or self.s[self.i] != ch:
            raise ValueError(
                f"expected {ch!r} at offset {self.i}, got {self.s[self.i : self.i + 8]!r}"
            )
        self.i += 1

    def read_line(self) -> None:
        self._ws()
        while self.i < self.n and self.s[self.i] != "\n":
            self.i += 1
        if self.i < self.n and self.s[self.i] == "\n":
            self.i += 1


def _read_blitz_extents(scan: _Scan, rank: int) -> tuple[tuple[int, int], ...]:
    bounds: list[tuple[int, int]] = []
    for d in range(rank):
        scan.expect_char("(")
        lo = scan.read_int()
        scan.expect_char(",")
        hi = scan.read_int()
        scan.expect_char(")")
        bounds.append((lo, hi))
        if d != rank - 1:
            scan.expect_char("x")
    return tuple(bounds)


def _count_from_bounds(bounds: tuple[tuple[int, int], ...]) -> int:
    """Empty Blitz extents (hi < lo) yield 0 total elements."""
    n = 1
    for lo, hi in bounds:
        sz = hi - lo + 1
        if sz <= 0:
            return 0
        n *= sz
    return n


def _extent_line(bounds: tuple[tuple[int, int], ...]) -> str:
    return " x ".join(f"({lo},{hi})" for lo, hi in bounds)


def _skip_blitz_array(scan: _Scan, rank: int) -> None:
    bounds = _read_blitz_extents(scan, rank)
    n = _count_from_bounds(bounds)
    scan.expect_char("[")
    for _ in range(n):
        scan.read_float()
    scan.expect_char("]")


def _format_average_block(
    bounds: tuple[tuple[int, int], ...],
    avg_zyx: np.ndarray,
    float_format: str,
) -> str:
    """
    Emit `(l,u) x (l,u) x (l,u)\\n[ ... ]` in Blitz's exact layout (see
    external/blitz-0.9/blitz/array/io.cc):
      - opens with `[ ` (no newline after `[`)
      - each value followed by a single space (including the last value before `]`)
      - between (i1, i2) rows of `nz` values (i3 = z innermost): `\\n  `
      - closes with `]` (the trailing `\\n` after `]` is part of the verbatim tail
        slice taken from the source file)

    Input ``avg_zyx`` must be ``(nz, ny, nx)`` (MRC convention). It is transposed to
    ``(nx, ny, nz) = (i1, i2, i3)`` internally so that the on-disk order matches the
    C++ Blitz iteration (i1=x outermost, i3=z innermost).
    """
    # bounds are (i1, i2, i3) = (x, y, z) from the file
    nx = bounds[0][1] - bounds[0][0] + 1
    ny = bounds[1][1] - bounds[1][0] + 1
    nz = bounds[2][1] - bounds[2][0] + 1
    expected_shape = (nz, ny, nx)
    a = np.asarray(avg_zyx, dtype=np.float64)
    if a.shape != expected_shape:
        raise ValueError(
            f"new_average shape {a.shape} != expected (nz,ny,nx)={expected_shape} "
            f"derived from on-disk extents {bounds} (Blitz i1,i2,i3 = x,y,z)"
        )
    a_xyz = np.ascontiguousarray(a.transpose(2, 1, 0))  # (i1=x, i2=y, i3=z)
    parts: list[str] = ["[ "]
    for i1 in range(nx):
        for i2 in range(ny):
            row = a_xyz[i1, i2, :]
            parts.append(" ".join(format(float(v), float_format) for v in row))
            parts.append(" ")
            if not (i1 == nx - 1 and i2 == ny - 1):
                parts.append("\n  ")
    parts.append("]")
    return _extent_line(bounds) + "\n" + "".join(parts)


def averages_bin_count(src_path: str | Path) -> int:
    """Number of references stored in an ``*_averages.bin`` file.

    The serialized file begins with that integer. Only the first bytes are read.
    """
    with Path(src_path).open("r", encoding="utf-8", errors="replace") as handle:
        head = handle.read(64)
    if not head.strip():
        raise ValueError(f"{src_path} is empty")
    return _Scan(head).read_int()


def patch_averages_bin_average(
    src_path: str | Path,
    ref_index: int,
    new_average: np.ndarray,
    dst_path: str | Path,
    *,
    float_format: str = ".6g",
) -> None:
    """
    Write `dst_path`: same as `src_path`, but replace serialized `average` for
    reference `ref_index` (0-based). All other bytes are verbatim from the source.

    ``new_average``: ``(nz, ny, nx)`` float array in MRC / ``mrcfile`` convention.
    It is transposed to the bin's native Blitz ``(i1=x, i2=y, i3=z)`` layout
    internally before serialization.

    ``float_format``: per-voxel format (default `.6g`, matches Blitz/std::ostream
    default precision and typical file size). Use `.8g` / `.16g` / `.17g` for higher
    precision text (file grows accordingly).
    """
    src_path = Path(src_path)
    dst_path = Path(dst_path)
    text = src_path.read_text(encoding="utf-8", errors="replace")
    scan = _Scan(text)
    chunks: list[str] = []

    head = scan.i
    n_refs = scan.read_int()
    chunks.append(text[head : scan.i])

    if ref_index < 0 or ref_index >= n_refs:
        raise ValueError(f"ref_index {ref_index} out of range for file with {n_refs} reference(s)")

    for r in range(n_refs):
        wf0 = scan.i
        scan.read_float()
        scan.read_float()
        for _ in range(5):
            scan.read_int()
        chunks.append(text[wf0 : scan.i])

        av_start = scan.i
        # Leading whitespace/newlines before '(low,high) x …' belong to `average`; Blitz >>
        # skips them in _read_blitz_extents, so preserve them verbatim when rewriting.
        scan._ws()
        av_ws_prefix = text[av_start : scan.i]
        bounds = _read_blitz_extents(scan, 3)
        n = _count_from_bounds(bounds)
        scan.expect_char("[")
        for _ in range(n):
            scan.read_float()
        scan.expect_char("]")
        if r == ref_index:
            chunks.append(av_ws_prefix + _format_average_block(bounds, new_average, float_format))
        else:
            chunks.append(text[av_start : scan.i])

        rest_start = scan.i
        for _ in range(3):
            _skip_blitz_array(scan, 3)
        for _ in range(2):
            _skip_blitz_array(scan, 2)
        nvolumes = scan.read_int()
        for _ in range(nvolumes):
            scan.read_line()
        _skip_blitz_array(scan, 2)
        _skip_blitz_array(scan, 3)
        chunks.append(text[rest_start : scan.i])

    # Preserve any trailing bytes after the last reference (e.g. final '\n\n').
    chunks.append(text[scan.i :])

    out = "".join(chunks)
    parent = dst_path.parent
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmppath = tempfile.mkstemp(prefix=".averages_bin_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(out)
        os.replace(tmppath, dst_path)
    except BaseException:
        try:
            os.unlink(tmppath)
        except OSError:
            pass
        raise


def patch_averages_bin_from_mrc(
    src_path: str | Path,
    ref_index: int,
    mrc_path: str | Path,
    dst_path: str | Path,
    *,
    negate: bool = True,
    float_format: str = ".6g",
) -> None:
    """
    Replace the `average` field for `ref_index` in `src_path` using the volume from
    `mrc_path`, writing the result to `dst_path`.

    The C++ saveState pipeline writes:
        MRC = -1 * symmetrize( average )       (`getImage` may also normalize `average`)
    so by default we ``negate=True`` to undo the ``A *= -1`` step. Symmetrize cannot
    be inverted — the patched `.bin` will reflect whatever you put in the MRC,
    including any symmetry applied to it. This is fine for seeding a new reference,
    but it is **not** a lossless round-trip with a reference previously serialized
    by the C++ writer if `symmetryFactor > 1`. For a lossless read, use
    ``read_average`` instead.

    Requires `mrcfile`. The MRC `data` array is interpreted in its native NumPy
    ``(nz, ny, nx)`` C-order layout (which is also what ``patch_averages_bin_average``
    expects) and must match the bin's average extent for `ref_index`.
    """
    try:
        import mrcfile  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "mrcfile is required for patch_averages_bin_from_mrc; "
            "install with `pip install mrcfile` or load the MRC yourself and use "
            "patch_averages_bin_average directly."
        ) from exc

    with mrcfile.open(str(mrc_path), permissive=True) as m:
        arr = np.asarray(m.data, dtype=np.float64).copy()

    if negate:
        arr = -arr
    patch_averages_bin_average(src_path, ref_index, arr, dst_path, float_format=float_format)


def read_average(src_path: str | Path, ref_index: int) -> np.ndarray:
    """
    Return reference `ref_index`'s raw `average` field from `*_averages.bin` as a
    NumPy float64 array with shape ``(nz, ny, nx)`` (MRC / ``mrcfile``-compatible
    convention: z slowest, x fastest in the returned NumPy memory layout).

    The on-disk Blitz text is iterated x-outermost / z-innermost
    (``(i1, i2, i3) = (x, y, z)`` because ``vtkToBlitzReference`` uses
    ``ColumnMajorArray<3>`` with strides ``(1, dim[0], dim[0]*dim[1])``). We
    reshape to ``(nx, ny, nz)`` and then transpose to ``(nz, ny, nx)`` so the
    returned array can be compared / written directly with ``mrcfile``.

    This is the *exact* values serialized by ``nbfWedgedAverageImage3D::serialize``
    — not the filtered / symmetrized / negated content of the ``_average_*.mrc``
    companion files. Round-trips byte-perfectly through ``patch_averages_bin_average``.
    """
    text = Path(src_path).read_text(encoding="utf-8", errors="replace")
    scan = _Scan(text)
    n_refs = scan.read_int()
    if ref_index < 0 or ref_index >= n_refs:
        raise ValueError(f"ref_index {ref_index} out of range (file has {n_refs} reference(s))")
    for r in range(n_refs):
        scan.read_float()
        scan.read_float()
        for _ in range(5):
            scan.read_int()
        bounds = _read_blitz_extents(scan, 3)
        cnt = _count_from_bounds(bounds)
        scan.expect_char("[")
        if r == ref_index:
            arr = np.empty(cnt, dtype=np.float64)
            for k in range(cnt):
                arr[k] = scan.read_float()
            scan.expect_char("]")
            nx = bounds[0][1] - bounds[0][0] + 1
            ny = bounds[1][1] - bounds[1][0] + 1
            nz = bounds[2][1] - bounds[2][0] + 1
            xyz = arr.reshape((nx, ny, nz), order="C")
            return np.ascontiguousarray(xyz.transpose(2, 1, 0))  # (nz, ny, nx)
        for _ in range(cnt):
            scan.read_float()
        scan.expect_char("]")
        for _ in range(3):
            _skip_blitz_array(scan, 3)
        for _ in range(2):
            _skip_blitz_array(scan, 2)
        nv = scan.read_int()
        for _ in range(nv):
            scan.read_line()
        _skip_blitz_array(scan, 2)
        _skip_blitz_array(scan, 3)
    raise AssertionError("unreachable")


def _read_blitz_tokens(scan: _Scan, rank: int) -> tuple[tuple[tuple[int, int], ...], list[str]]:
    bounds = _read_blitz_extents(scan, rank)
    n = _count_from_bounds(bounds)
    scan.expect_char("[")
    tokens = [scan.read_float_token() for _ in range(n)]
    scan.expect_char("]")
    return bounds, tokens


def _emit_blitz(bounds: tuple[tuple[int, int], ...], tokens: list[str]) -> str:
    """Rewrite a Blitz array. ``operator>>`` only cares about extents and values."""
    sizes = [0 if hi < lo else hi - lo + 1 for lo, hi in bounds]
    extent = _extent_line(bounds)
    if any(size <= 0 for size in sizes):
        return extent + "\n[ ]"
    inner = sizes[-1]
    n_lines = 1
    for size in sizes[:-1]:
        n_lines *= size
    parts = ["[ "]
    idx = 0
    for line_i in range(n_lines):
        parts.append(" ".join(tokens[idx : idx + inner]))
        parts.append(" ")
        idx += inner
        if line_i != n_lines - 1:
            parts.append("\n  ")
    parts.append("]")
    return extent + "\n" + "".join(parts)


def _subset_blitz_rows(
    bounds: tuple[tuple[int, int], ...],
    tokens: list[str],
    keep_rows: list[int],
) -> tuple[tuple[tuple[int, int], ...], list[str]]:
    sizes = [0 if hi < lo else hi - lo + 1 for lo, hi in bounds]
    if not sizes or sizes[0] == 0 or any(size <= 0 for size in sizes[1:]):
        return bounds, tokens
    rest = 1
    for size in sizes[1:]:
        rest *= size
    if len(tokens) != sizes[0] * rest:
        raise ValueError(
            f"Blitz array has {len(tokens)} values, expected {sizes[0] * rest} from {bounds}"
        )
    kept: list[str] = []
    for row in keep_rows:
        if row < 0 or row >= sizes[0]:
            raise ValueError(f"particle row {row} outside 0..{sizes[0] - 1}")
        start = row * rest
        kept.extend(tokens[start : start + rest])
    if not keep_rows:
        new_bounds = ((0, -1),) + tuple(bounds[1:])
        return new_bounds, []
    new_bounds = ((0, len(keep_rows) - 1),) + tuple(bounds[1:])
    return new_bounds, kept


def _read_volume_line(scan: _Scan) -> str:
    scan._ws()
    start = scan.i
    while scan.i < scan.n and scan.s[scan.i] != "\n":
        scan.i += 1
    line = scan.s[start : scan.i]
    if scan.i < scan.n and scan.s[scan.i] == "\n":
        scan.i += 1
    return line


def read_classification_memberships(src_path: str | Path) -> dict[str, int | None]:
    """Read hard class memberships by full particle filename from native state.

    The supported mode-1 serialization has one binary weight per particle in
    every reference, with identical embedded particle populations. A particle
    with no nonzero weight is unassigned; it is not a member of native class 0.
    Other weight layouts or overlapping classes are ambiguous for particle
    export and are rejected. This leaves the native alignment population intact.
    """
    scan = _Scan(Path(src_path).read_text(encoding="utf-8"))
    n_refs = scan.read_int()
    if n_refs <= 0:
        raise ValueError("classification state has no references")
    population = None
    memberships = {}
    for class_index in range(n_refs):
        scan.read_float()
        scan.read_float()
        for _ in range(5):
            scan.read_int()
        for rank in (3, 3, 3, 3, 2, 2):
            _skip_blitz_array(scan, rank)
        n_volumes = scan.read_int()
        if n_volumes <= 0:
            raise ValueError("classification state has no embedded particles")
        filenames = []
        for _ in range(n_volumes):
            fields = _read_volume_line(scan).split()
            # Native embedded volumes omit only the table's leading number.
            if len(fields) != 32:
                raise ValueError("unsupported embedded classification volume format")
            filenames.append(fields[-1])
        if len(set(filenames)) != n_volumes:
            raise ValueError("classification state contains duplicate particle filenames")
        if population is None:
            population = filenames
            memberships = dict.fromkeys(filenames)
        elif filenames != population:
            raise ValueError("classification references contain different particle populations")
        bounds, weights = _read_blitz_tokens(scan, 2)
        if bounds != ((0, n_volumes - 1), (0, 0)):
            raise ValueError("unsupported classification weight layout; expected one weight per particle")
        for filename, token in zip(filenames, weights):
            weight = float(token)
            if weight not in (0.0, 1.0):
                raise ValueError("unsupported classification weights; expected binary membership")
            if weight == 1:
                if memberships[filename] is not None:
                    raise ValueError("particle belongs to multiple classification references")
                memberships[filename] = class_index
        align_bounds = _read_blitz_extents(scan, 3)
        if align_bounds != ((0, n_volumes - 1), (0, 15), (0, 0)):
            raise ValueError("unsupported classification alignment layout")
        scan.expect_char("[")
        for _ in range(_count_from_bounds(align_bounds)):
            scan.read_float()
        scan.expect_char("]")
    scan._ws()
    if not scan.eof():
        raise ValueError("unexpected data after serialized classification references")
    return memberships


def subset_averages_bin_particles(
    src_path: str | Path,
    keep_rows: list[int],
    keep_refs: int | None = None,
) -> None:
    """Keep one row per selected particle in ``*_averages.bin``.

    Mode 3 checks ``weights.rows()`` against the volume list. Classification
    stores one weight (and one embedded volume) per input particle, so a
    class subset has to trim that axis or 3DAVG reports
    ``volume list and reference memberships have different sizes``.
    ``keep_refs`` drops references past the remapped include set.
    """
    src_path = Path(src_path)
    text = src_path.read_text(encoding="utf-8", errors="replace")
    scan = _Scan(text)
    n_refs = scan.read_int()
    n_out = n_refs if keep_refs is None else max(0, min(int(keep_refs), n_refs))
    chunks = [str(n_out)]
    for ref_index in range(n_refs):
        body_start = scan.i
        scan.read_float()
        scan.read_float()
        for _ in range(5):
            scan.read_int()
        for rank in (3, 3, 3, 3, 2, 2):
            _skip_blitz_array(scan, rank)
        body_end = scan.i
        n_volumes = scan.read_int()
        volume_lines = [_read_volume_line(scan) for _ in range(n_volumes)]
        weight_bounds, weight_tokens = _read_blitz_tokens(scan, 2)
        align_bounds, align_tokens = _read_blitz_tokens(scan, 3)
        if ref_index >= n_out:
            continue
        chunks.append(text[body_start:body_end])
        kept_volumes = []
        for row in keep_rows:
            if row < 0 or row >= n_volumes:
                raise ValueError(f"particle row {row} outside 0..{n_volumes - 1}")
            kept_volumes.append(volume_lines[row])
        chunks.append(str(len(kept_volumes)) + "\n")
        chunks.append("".join(line + "\n" for line in kept_volumes))
        new_weights = _subset_blitz_rows(weight_bounds, weight_tokens, keep_rows)
        chunks.append(_emit_blitz(*new_weights))
        chunks.append("\n")
        new_align = _subset_blitz_rows(align_bounds, align_tokens, keep_rows)
        chunks.append(_emit_blitz(*new_align))
        chunks.append("\n")
    out = "".join(chunks)
    parent = src_path.parent
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmppath = tempfile.mkstemp(prefix=".averages_bin_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(out)
        os.replace(tmppath, src_path)
    except BaseException:
        try:
            os.unlink(tmppath)
        except OSError:
            pass
        raise


def iter_average_sums(src_path: str | Path) -> Iterator[tuple[int, float]]:
    """Debug: (ref_idx, sum of average voxels) per reference."""
    text = Path(src_path).read_text(encoding="utf-8", errors="replace")
    scan = _Scan(text)
    n_refs = scan.read_int()
    for r in range(n_refs):
        scan.read_float()
        scan.read_float()
        for _ in range(5):
            scan.read_int()
        bounds = _read_blitz_extents(scan, 3)
        cnt = _count_from_bounds(bounds)
        scan.expect_char("[")
        s = 0.0
        for _ in range(cnt):
            s += scan.read_float()
        scan.expect_char("]")
        yield r, s

        for _ in range(3):
            _skip_blitz_array(scan, 3)
        for _ in range(2):
            _skip_blitz_array(scan, 2)
        nv = scan.read_int()
        for _ in range(nv):
            scan.read_line()
        _skip_blitz_array(scan, 2)
        _skip_blitz_array(scan, 3)

    scan._ws()
    assert scan.eof()


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 7:
        print("Usage: patch_averages_bin.py SRC.bin REFINDEX OUT.bin NX NY NZ", file=sys.stderr)
        sys.exit(1)
    src, ref_s, dst = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    nx, ny, nz = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    # patch expects (nz, ny, nx) MRC convention
    arr = np.arange(nx * ny * nz, dtype=np.float64).reshape(nz, ny, nx)
    patch_averages_bin_average(src, ref_s, arr, dst)
    print("wrote", dst)
