"""Keep original STA origins while native tables use permanently recentered ones.

The two directory sidecars travel with the published volume table. Native STA
may rewrite that table, so the required marker cannot be a table comment.
Only reconstruction receives an original-origin view; native inputs retain
their promoted origins so Restart returns to the permanently centered position.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation


ORIGINS_RECORD = "sva_origins.json"
ORIGINS_REQUIRED = "sva_origins.required"
_FORMAT = "pyp-sva-origins"
_MARKER = "pyp-sva-origins-v1\n"
_POSITION = ["posX", "posY", "posZ"]
_NORMAL = ["normalX", "normalY", "normalZ"]
_MATRIX = [f"matrix[{index}]" for index in range(16)]
_GEOMETRY = ["geomX", "geomY", "geomZ"] + [f"magnification[{i}]" for i in range(3)]
_HEADER = (["number", "lwedge", "uwedge"] + _POSITION + _GEOMETRY[:3]
           + _NORMAL + _MATRIX + _GEOMETRY[3:] + ["cutOffset", "filename"])


def _read_table(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"empty STA volume table: {path}")
    header = lines[0].split()
    if len(header) != len(set(header)):
        raise ValueError("STA volume table has duplicate column names")
    if header[:len(_HEADER)] != _HEADER:
        raise ValueError("promoted origins require the native STA volume-table header")
    columns = {name: i for i, name in enumerate(header)}
    rows, seen = [], set()
    for line_number, line in enumerate(lines[1:], 2):
        if not line.strip():
            continue
        row = line.split()
        if len(row) != len(header):
            raise ValueError(f"malformed STA volume row {line_number}: {path}")
        identity = row[columns["filename"]]
        if identity in seen:
            raise ValueError(f"duplicate STA particle filename: {identity}")
        seen.add(identity)
        numeric = np.asarray(row[:columns["filename"]], dtype=float)
        if not np.isfinite(numeric).all():
            raise ValueError(f"non-finite STA volume fields: {identity}")
        _matrix(row, columns)
        rows.append(row)
    if not rows:
        raise ValueError(f"STA volume table has no particle rows: {path}")
    return header, columns, rows


def _vector(row, columns, names):
    return np.asarray([float(row[columns[name]]) for name in names], dtype=float)


def _matrix(row, columns):
    matrix = _vector(row, columns, _MATRIX).reshape(4, 4)
    rotation = matrix[:3, :3]
    if not np.isfinite(matrix).all() or not np.allclose(
        matrix[3], (0, 0, 0, 1), atol=1e-5, rtol=0
    ):
        raise ValueError("invalid STA affine matrix")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4, rtol=0) or not np.isclose(
        np.linalg.det(rotation), 1, atol=1e-4, rtol=0
    ):
        raise ValueError("STA matrix rotation is not rigid to native table precision")
    return matrix


def _normal_rotation(row, columns):
    normal_x, normal_y, normal_z = np.deg2rad(_vector(row, columns, _NORMAL))
    return Rotation.from_euler("ZXZ", (-normal_z, -normal_x, -normal_y)).as_matrix()


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key in STA origin record: {key}")
        result[key] = value
    return result


def _finite_vector(value, size, label):
    if not isinstance(value, list) or len(value) != size or any(
        type(x) not in (int, float) for x in value
    ):
        raise ValueError(f"invalid {label} in STA origin record")
    result = np.asarray(value, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError(f"non-finite {label} in STA origin record")
    return result


def _load_record(table_path, required=False, *, unfinished_publication=None):
    """Prefer the child directory, then the resolved symlink's source directory."""
    table_path = Path(table_path)
    directories = [table_path.parent, table_path.resolve().parent]
    for directory in dict.fromkeys(directories):
        marker, record = directory / ORIGINS_REQUIRED, directory / ORIGINS_RECORD
        has_marker = marker.exists() or marker.is_symlink()
        has_record = record.exists() or record.is_symlink()
        if not (has_marker or has_record):
            continue
        if not (has_marker and has_record):
            if (unfinished_publication is not None and has_marker and not has_record
                    and directory.resolve() == Path(unfinished_publication).resolve()
                    and marker.read_text(encoding="utf-8") == _MARKER):
                # Only the publisher may rebuild this interrupted first record
                # from an explicitly supplied authoritative original input.
                return None
            raise ValueError(f"required STA origin sidecar is missing in {directory}")
        if marker.read_text(encoding="utf-8") != _MARKER:
            raise ValueError(f"invalid STA origin marker: {marker}")
        metadata = json.loads(record.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object)
        if not isinstance(metadata, dict) or set(metadata) != {
            "format", "version", "units", "particles"
        }:
            raise ValueError(f"invalid STA origin metadata: {record}")
        if (metadata["format"] != _FORMAT or type(metadata["version"]) is not int
                or metadata["version"] != 1 or metadata["units"] != "input_voxels"):
            raise ValueError(f"unsupported STA origin metadata: {record}")
        particles = metadata["particles"]
        if not isinstance(particles, dict) or not particles:
            raise ValueError(f"empty or invalid STA origin particles: {record}")
        for identity, values in particles.items():
            if not identity or not isinstance(values, dict) or set(values) != {
                "origin", "normals", "geometry"
            }:
                raise ValueError(f"invalid STA particle origin entry: {identity}")
            _finite_vector(values["origin"], 3, "origin")
            _finite_vector(values["normals"], 3, "normals")
            _finite_vector(values["geometry"], 6, "geometry")
        return metadata
    if required:
        raise ValueError(f"required STA origin sidecars are missing for {table_path}")
    return None


def _native_tolerance(values):
    values = np.abs(np.asarray(values, dtype=float))
    # Native ostream emits about six significant digits, including in origins.
    tolerance = np.full(values.shape, 5e-7)
    nonzero = values != 0
    tolerance[nonzero] = .51 * 10 ** (np.floor(np.log10(values[nonzero])) - 5)
    return tolerance + 1e-7


def _validate_row_record(row, columns, particles):
    identity = row[columns["filename"]]
    if identity not in particles:
        raise ValueError(f"original STA origin is missing for particle: {identity}")
    entry = particles[identity]
    expected = np.asarray(entry["normals"])
    delta = (_vector(row, columns, _NORMAL) - expected + 180) % 360 - 180
    if np.any(np.abs(delta) > _native_tolerance(expected)):
        raise ValueError(f"STA particle normal frame changed: {identity}")
    expected = np.asarray(entry["geometry"])
    if np.any(np.abs(_vector(row, columns, _GEOMETRY) - expected) > _native_tolerance(expected)):
        raise ValueError(f"STA particle extraction geometry changed: {identity}")
    return entry


def _record_from_rows(rows, columns):
    return {
        "format": _FORMAT, "version": 1, "units": "input_voxels",
        "particles": {
            row[columns["filename"]]: {
                "origin": _vector(row, columns, _POSITION).tolist(),
                "normals": _vector(row, columns, _NORMAL).tolist(),
                "geometry": _vector(row, columns, _GEOMETRY).tolist(),
            } for row in rows
        },
    }


def _write_atomic(path, text):
    path = Path(path)
    if path.parent.is_symlink():
        raise ValueError(f"STA output directory must belong to this block: {path.parent}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f"{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _write_record(table_path, metadata):
    directory = Path(table_path).parent
    # Publish the marker first: interruption must never make a promoted branch
    # look legacy. Publish the complete record before the promoted table.
    _write_atomic(directory / ORIGINS_REQUIRED, _MARKER)
    _write_atomic(directory / ORIGINS_RECORD, json.dumps(metadata, allow_nan=False) + "\n")


def _set_vector(row, columns, names, values):
    for name, value in zip(names, values):
        row[columns[name]] = format(float(value), ".17g")


def promote_sva_origins(source_path, output_path, *, original_path=None, required=False):
    """Publish p'=p+E*t and [R,0], retaining the first original-origin record.

    Mode 0 supplies its full original input as ``original_path`` even when the
    selected source is filtered. This permits a later retry to publish all rows.
    The source/native table is never rewritten. Repeated calls on an already
    promoted table with zero translation are idempotent. Exact filenames must
    identify particles uniquely, as in nextPYP per-particle extraction. Manual
    whole-tomogram lists sharing a filename are unsupported by this option.
    An interrupted first marker-only publication can be retried only before any
    output exists, with required=False and the authoritative full original input
    beside the output. Raw source origins must match it. Readers remain strict.
    """
    if Path(source_path).absolute() == Path(output_path).absolute():
        raise ValueError("STA origin promotion requires a separate published table")
    header, columns, rows = _read_table(source_path)
    original_metadata, unfinished = None, None
    if original_path is not None:
        _, original_columns, original_rows = _read_table(original_path)
        original_metadata = _record_from_rows(original_rows, original_columns)
        original_particles = original_metadata["particles"]
        if (required is False and not os.path.lexists(output_path)
                and Path(original_path).parent.resolve() == Path(output_path).parent.resolve()
                and all(row[columns["filename"]] in original_particles and np.array_equal(
                    _vector(row, columns, _POSITION),
                    original_particles[row[columns["filename"]]]["origin"]
                ) for row in rows)):
            unfinished = Path(output_path).parent
    metadata = _load_record(source_path, required=required, unfinished_publication=unfinished)
    previous = _load_record(output_path, unfinished_publication=unfinished)
    if metadata is None:
        metadata = previous
    elif previous is not None and metadata != previous:
        # Different subsets may contain the same retained original entries.
        for identity in metadata["particles"].keys() & previous["particles"].keys():
            if metadata["particles"][identity] != previous["particles"][identity]:
                raise ValueError(f"conflicting original STA origins: {identity}")
    if original_metadata is not None:
        if metadata is None:
            metadata = original_metadata
        else:
            # Preserve the first recorded origins. A known full original input
            # can supply previously unselected identities, never replace one.
            particles = dict(metadata["particles"])
            for identity, entry in original_metadata["particles"].items():
                if identity not in particles:
                    particles[identity] = entry
                elif not np.array_equal(particles[identity]["origin"], entry["origin"]):
                    raise ValueError(f"original STA input origin changed: {identity}")
            metadata = dict(metadata, particles=particles)
    if metadata is None:
        metadata = _record_from_rows(rows, columns)
    output_rows = []
    for source in rows:
        _validate_row_record(source, columns, metadata["particles"])
        row = list(source)
        matrix = _matrix(row, columns)
        position = _vector(row, columns, _POSITION) + _normal_rotation(row, columns) @ matrix[:3, 3]
        if not np.isfinite(position).all():
            raise ValueError("non-finite promoted STA origin")
        _set_vector(row, columns, _POSITION, position)
        matrix[:3, 3] = 0
        _set_vector(row, columns, _MATRIX, matrix.ravel())
        output_rows.append(row)
    _write_record(output_path, metadata)
    _write_atomic(output_path, "\t".join(header) + "\n" + "".join(
        "\t".join(row) + "\n" for row in output_rows
    ))
    return Path(output_path)


def carry_sva_origins(source_path, output_path, *, required=False):
    """Carry origins for the ordered child-table subset; keep child files owned.

    Both inputs are table paths, not directories. Call after writing/staging the
    child's actual input. Legacy sources without sidecars are left unchanged.
    """
    metadata = _load_record(source_path, required=required)
    if metadata is None:
        if _load_record(output_path) is not None:
            raise ValueError("legacy STA source cannot reuse stale child origin metadata")
        return False
    _, columns, rows = _read_table(output_path)
    particles = {}
    for row in rows:
        entry = _validate_row_record(row, columns, metadata["particles"])
        particles[row[columns["filename"]]] = entry
    _write_record(output_path, dict(metadata, particles=particles))
    return True


def export_sva_rows(table_path, *, required=False):
    """Return normalized reconstruction rows, or None for an unchanged legacy load.

    The in-memory view restores p0 and left-multiplies M by T(E^-1*(p-p0)).
    Existing subvolume/extraction scaling must run afterward. Nothing is saved
    over the native input, and a repeated normalization has zero origin delta.
    """
    metadata = _load_record(table_path, required=required)
    if metadata is None:
        return None
    _, columns, rows = _read_table(table_path)
    basenames = set()
    for row in rows:
        entry = _validate_row_record(row, columns, metadata["particles"])
        basename = Path(row[columns["filename"]]).name
        if basename in basenames:
            raise ValueError(f"duplicate STA reconstruction particle basename: {basename}")
        basenames.add(basename)
        origin = np.asarray(entry["origin"])
        matrix = _matrix(row, columns)
        matrix[:3, 3] += np.linalg.solve(
            _normal_rotation(row, columns), _vector(row, columns, _POSITION) - origin
        )
        if not np.isfinite(matrix).all():
            raise ValueError("non-finite original-frame STA transform")
        _set_vector(row, columns, _POSITION, origin)
        _set_vector(row, columns, _MATRIX, matrix.ravel())
    return rows
