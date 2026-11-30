"""Tilt angles and acquisition order of a tilt-series stack from its mdoc.

Used when a stack (``movie_no_frames``) comes without a ``.rawtlt``/``.order``
pair. Only the standard library is used, so the parsing can be checked without
the rest of pyp.
"""

import datetime
import struct
from pathlib import Path

MDOC_DATETIME_FORMATS = [
    "%y-%b-%d  %H:%M:%S",
    "%Y-%b-%d  %H:%M:%S",
    "%d-%b-%y  %H:%M:%S",
    "%d-%b-%Y  %H:%M:%S",
]

# angles closer than this (degrees) are taken as the same tilt
ANGLE_TOLERANCE = 0.5


def _parse_datetime(text):
    for pattern in MDOC_DATETIME_FORMATS:
        try:
            return datetime.datetime.strptime(text.strip(), pattern)
        except ValueError:
            continue
    return None


def read_mdoc_sections(mdoc_file):
    """Return the [ZValue] sections of an mdoc as dicts (zvalue, angle, time).

    ``time`` is None when the section has no readable DateTime.
    """
    sections = []
    current = None
    with open(mdoc_file, "r", errors="replace") as f:
        for number, line in enumerate(f, start=1):
            line = line.strip()
            try:
                if line.startswith("[ZValue"):
                    current = {"zvalue": int(line.split("=")[-1].strip(" ]")), "angle": None, "time": None}
                    sections.append(current)
                elif current is None:
                    continue
                elif line.startswith("TiltAngle"):
                    current["angle"] = float(line.split("=")[-1].strip())
                elif line.startswith("DateTime"):
                    current["time"] = _parse_datetime(line.split("=", 1)[-1])
            except ValueError:
                raise ValueError(
                    f"Cannot read line {number} of {mdoc_file} (\"{line}\"), so the tilt angles "
                    "cannot be taken from it. Provide a .rawtlt file with one tilt angle per section instead."
                ) from None
    return sections


def stack_header_tilt_angles(stack_file):
    """Tilt angles stored in the extended header of an MRC stack, or None.

    Reads FEI1/FEI2 (alpha tilt) and SERI/AGAR (tilt-angle flag) headers.
    """
    try:
        with open(stack_file, "rb") as f:
            header = f.read(1024)
            if len(header) < 1024:
                return None
            nz = struct.unpack("<i", header[8:12])[0]
            next_bytes = struct.unpack("<i", header[92:96])[0]
            exttyp = header[104:108]
            if nz <= 0 or next_bytes <= 0:
                return None
            ext = f.read(next_bytes)
    except OSError:
        return None

    angles = []
    if exttyp in (b"FEI1", b"FEI2"):
        block = struct.unpack("<i", ext[0:4])[0] if len(ext) >= 4 else 0  # "Metadata size"
        if block < 108 or block * nz > len(ext):
            return None
        for i in range(nz):
            angles.append(struct.unpack("<d", ext[i * block + 100 : i * block + 108])[0])
    elif exttyp in (b"SERI", b"AGAR"):
        nint, nreal = struct.unpack("<hh", header[128:132])
        # nreal holds flags; bit 1 = tilt angle (int16 x 100), stored first
        if not nreal & 1 or nint < 2 or nint * nz > len(ext):
            return None
        for i in range(nz):
            angles.append(struct.unpack("<h", ext[i * nint : i * nint + 2])[0] / 100.0)
    else:
        return None

    if max(angles) - min(angles) < 1.0:
        # header without real tilt angles (all zero)
        return None
    return angles


def _same_angles(a, b):
    return len(a) == len(b) and all(abs(x - y) <= ANGLE_TOLERANCE for x, y in zip(a, b))


def stack_tilts_from_mdoc(mdoc_files, num_sections, header_angles=None):
    """Tilt angles and acquisition order of each section of a stack.

    Args:
        mdoc_files: one mdoc per tilt-series (with one [ZValue] per tilt), or one
            mdoc per tilt (the first section of each is used)
        num_sections: number of sections in the stack
        header_angles: tilt angles from the stack's own header, if any

    Returns:
        (angles, order, how, matched): lists with one entry per stack section, in
        section order; ``order`` is the 0-based acquisition rank of each section,
        ``how`` says which section order was used, ``matched`` whether it was
        confirmed by ``header_angles``.

    The mdoc lists the tilts as SerialEM acquired them ([ZValue] = section of the
    stack SerialEM wrote). A stack may since have been re-sorted by tilt angle,
    so the section order is decided as follows: the stack header angles when they
    match the mdoc in [ZValue] order or sorted by angle, else sorted by angle (as
    pyp writes stacks).
    """
    tilts = []
    for file in mdoc_files:
        sections = [s for s in read_mdoc_sections(file) if s["angle"] is not None]
        if len(mdoc_files) > 1:
            sections = sections[:1]
        tilts.extend(sections)

    if len(tilts) != num_sections:
        names = ", ".join(Path(f).name for f in mdoc_files)
        raise ValueError(
            f"The mdoc ({names}) has {len(tilts)} tilts but the stack has {num_sections} sections, so the tilt angles cannot be taken from it. Provide a .rawtlt file with one tilt angle per section instead."
        )

    # acquisition rank: by DateTime when every tilt has one, else in mdoc order
    if all(t["time"] is not None for t in tilts):
        acquired = sorted(range(len(tilts)), key=lambda i: (tilts[i]["time"], i))
    else:
        acquired = list(range(len(tilts)))
    for rank, i in enumerate(acquired):
        tilts[i]["order"] = rank

    if len(mdoc_files) == 1:
        by_zvalue = sorted(tilts, key=lambda t: t["zvalue"])
    else:
        by_zvalue = None
    by_angle = sorted(tilts, key=lambda t: t["angle"])

    chosen = None
    matched = False
    if header_angles is not None:
        if by_zvalue is not None and _same_angles([t["angle"] for t in by_zvalue], header_angles):
            chosen, how = by_zvalue, "mdoc [ZValue] order, matches the stack header"
        elif _same_angles([t["angle"] for t in by_angle], header_angles):
            chosen, how = by_angle, "sorted by tilt angle, matches the stack header"
        matched = chosen is not None
    if chosen is None:
        names = ", ".join(Path(f).name for f in mdoc_files)
        if header_angles is not None:
            raise ValueError(
                f"The tilt angles in the stack header match {names} neither in acquisition order "
                "nor sorted by angle. Provide a .rawtlt file with one tilt angle per section instead."
            )
        ambiguous = by_zvalue is not None and not _same_angles(
            [t["angle"] for t in by_zvalue], [t["angle"] for t in by_angle]
        )
        if ambiguous:
            raise ValueError(
                f"The stack header has no tilt angles, so it is unknown whether its sections follow "
                f"{names} in acquisition order or sorted by angle. Provide a .rawtlt file with one "
                "tilt angle per section instead."
            )
        # the mdoc is already sorted by angle, or there is one mdoc per tilt (sorted here)
        chosen, how = by_angle, "sorted by tilt angle; the stack header has no tilt angles to confirm it"

    return [t["angle"] for t in chosen], [t["order"] for t in chosen], how, matched


# files next to a tilt-series stack that pre-processing reads (initial tilt
# angles and acquisition order); sessions on stacks transfer them with the stack
STACK_SIDECAR_EXTENSIONS = (".rawtlt", ".order")


def stack_sidecar_files(data_files):
    """{stack name: [existing .rawtlt/.order paths beside it]} for these stacks."""
    sidecars = {}
    for file in data_files:
        stack = Path(file)
        found = [
            str(stack.with_suffix(extension))
            for extension in STACK_SIDECAR_EXTENSIONS
            if stack.with_suffix(extension).is_file()
        ]
        if found:
            sidecars[stack.stem] = found
    return sidecars
