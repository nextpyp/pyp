"""Preserve native STA poses across continued searches.

Working tables use identity matrices; final tables return to the original
particle position/normal convention with the complete fitted pose.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


_MATRIX = [f"matrix[{index}]" for index in range(16)]
_POSITION = ["posX", "posY", "posZ"]
_NORMAL = ["normalX", "normalY", "normalZ"]
_GEOMETRY = ["lwedge", "uwedge", "geomX", "geomY", "geomZ", "magnification[0]", "magnification[1]", "magnification[2]"]



def _read_table(path: str | Path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"empty volume table: {path}")
    header = lines[0].split()
    if len(header) != len(set(header)):
        raise ValueError("volume table has duplicate column names")
    columns = {name: i for i, name in enumerate(header)}
    required = set(_MATRIX + _POSITION + _NORMAL + ["filename"])
    missing = sorted(required - columns.keys())
    if missing:
        raise ValueError(f"volume table lacks required columns: {missing}")
    rows = []
    seen = set()
    for line_number, line in enumerate(lines[1:], 2):
        if not line.strip():
            continue
        values = line.split()
        if len(values) != len(header):
            raise ValueError(
                f"malformed volume row {line_number}: {len(values)} fields, expected {len(header)}"
            )
        key = values[columns["filename"]]
        if key in seen:
            raise ValueError(f"duplicate particle identity at row {line_number}: {key}")
        seen.add(key)
        rows.append(values)
    if not rows:
        raise ValueError(f"volume table has no particle rows: {path}")
    return header, columns, rows


def _matrix(values, columns):
    matrix = np.asarray(
        [float(values[columns[name]]) for name in _MATRIX], dtype=np.float64
    ).reshape(4, 4)
    if not np.isfinite(matrix).all():
        raise ValueError("non-finite pose matrix")
    if not np.allclose(matrix[3], (0, 0, 0, 1), atol=1e-5):
        raise ValueError("pose matrix has invalid affine last row")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4) or not np.isclose(
        np.linalg.det(rotation), 1, atol=1e-4
    ):
        raise ValueError("pose rotation is not rigid to native table precision")
    return matrix


def _normal_rotation(values, columns):
    angles = [float(values[columns[name]]) for name in _NORMAL]
    if not np.isfinite(angles).all():
        raise ValueError("non-finite normal angles")
    normal_x, normal_y, normal_z = np.deg2rad(angles)
    return Rotation.from_euler("ZXZ", (-normal_z, -normal_x, -normal_y)).as_matrix()


def _normals_from_rotation(rotation):
    if not np.isfinite(rotation).all():
        raise ValueError("non-finite combined orientation")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4) or not np.isclose(
        np.linalg.det(rotation), 1, atol=1e-4
    ):
        raise ValueError("combined normal orientation is not a proper rotation")
    # SciPy projects small native decimal-rounding error to the closest proper
    # rotation. The same reconstructed Euler matrix is used for output compose.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected.*", category=UserWarning)
        alpha, beta, gamma = Rotation.from_matrix(rotation).as_euler("ZXZ", degrees=True)
    return (-beta, -gamma, -alpha)


def _euler_from_normals(normals):
    normal_x, normal_y, normal_z = np.deg2rad(normals)
    return Rotation.from_euler("ZXZ", (-normal_z, -normal_x, -normal_y)).as_matrix()



def _format_float(value: float) -> str:
    return format(float(value), ".17g")


def _write_atomic(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write("\t".join(header) + "\n")
            for row in rows:
                handle.write("\t".join(row) + "\n")
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _six_sig_abs_tolerance(expected):
    """Allow native float32 input followed by six significant digits."""
    rounded_input = float(np.float32(expected))
    input_error = abs(rounded_input - float(expected))
    value = abs(rounded_input)
    if value == 0:
        return input_error + 5e-7
    return input_error + 0.51 * 10 ** (np.floor(np.log10(value)) - 5)


def _prepare_row(values, columns):
    pose = _matrix(values, columns)
    euler = _normal_rotation(values, columns)
    position = np.asarray([float(values[columns[name]]) for name in _POSITION])
    if not np.isfinite(position).all():
        raise ValueError("non-finite volume position")
    translation = pose[:3, 3]
    staged_position = position + euler @ translation
    if not np.isfinite(staged_position).all():
        raise ValueError("non-finite staged volume position")

    target_orientation = euler @ pose[:3, :3]
    staged_normals = _normals_from_rotation(target_orientation)
    staged_euler = _euler_from_normals(staged_normals)
    # Compose the orientation actually represented by the emitted Euler fields;
    # SciPy projects small native decimal-rounding errors to a rigid rotation.
    seed = np.eye(4)
    seed[:3, :3] = euler.T @ staged_euler
    seed[:3, 3] = translation
    return staged_position, staged_normals, seed


def stage_continuation_pose(source_path: str | Path, staged_path: str | Path):
    """Stage the complete parent pose with identity matrices for native reset=true."""
    header, columns, rows = _read_table(source_path)
    for values in rows:
        staged_position, staged_normals, _ = _prepare_row(values, columns)
        for name, value in zip(_POSITION, staged_position):
            values[columns[name]] = _format_float(value)
        for name, value in zip(_NORMAL, staged_normals):
            values[columns[name]] = _format_float(value)
        for name, value in zip(_MATRIX, np.eye(4).ravel()):
            values[columns[name]] = _format_float(value)
    _write_atomic(staged_path, header, rows)


def restore_total_pose(source_path: str | Path, aligned_path: str | Path, output_path: str | Path):
    """Validate native output, compose effective seed*Q, restore original row fields."""
    header, columns, source_rows = _read_table(source_path)
    aligned_header, aligned_columns, aligned_rows = _read_table(aligned_path)
    if header != aligned_header:
        raise ValueError("source and aligned table columns differ")
    source_by_id = {row[columns["filename"]]: row for row in source_rows}
    aligned_ids = [row[columns["filename"]] for row in aligned_rows]
    if set(source_by_id) != set(aligned_ids):
        missing = sorted(set(source_by_id) - set(aligned_ids))
        extra = sorted(set(aligned_ids) - set(source_by_id))
        raise ValueError(f"native alignment particle identities differ; missing={missing[:3]}, extra={extra[:3]}")

    output_rows = []
    for aligned in aligned_rows:
        source = source_by_id[aligned[columns["filename"]]]
        for name in _GEOMETRY:
            if name in columns:
                expected = float(source[columns[name]])
                actual = float(aligned[columns[name]])
                if not np.isfinite([expected, actual]).all() or (
                    abs(actual - expected) > _six_sig_abs_tolerance(expected)
                ):
                    raise ValueError(f"native output changed {name}: {source[columns['filename']]}")
        staged_position, staged_normals, seed = _prepare_row(source, columns)
        actual_position = np.asarray([float(aligned[columns[name]]) for name in _POSITION])
        position_tolerance = np.asarray([_six_sig_abs_tolerance(x) for x in staged_position])
        if not np.isfinite(actual_position).all() or np.any(np.abs(actual_position - staged_position) > position_tolerance):
            raise ValueError(f"native output position differs from staged input: {source[columns['filename']]}")

        actual_normals = np.asarray([float(aligned[columns[name]]) for name in _NORMAL])
        normal_delta = (actual_normals - np.asarray(staged_normals) + 180) % 360 - 180
        normal_tolerance = np.asarray([_six_sig_abs_tolerance(x) for x in staged_normals]) + 1e-7
        if not np.isfinite(actual_normals).all() or np.any(np.abs(normal_delta) > normal_tolerance):
            raise ValueError(
                f"native output normals differ from staged input: {source[columns['filename']]}; "
                f"expected={list(staged_normals)}, actual={actual_normals.tolist()}, "
                f"delta_degrees={normal_delta.tolist()}, tolerance_degrees={normal_tolerance.tolist()}"
            )

        candidate = _matrix(aligned, aligned_columns)
        result = list(aligned)
        for name in _POSITION + _NORMAL:
            result[columns[name]] = source[columns[name]]
        total = seed @ candidate
        for name, value in zip(_MATRIX, total.ravel()):
            result[columns[name]] = _format_float(value)
        output_rows.append(result)

    # All identity, geometry, frame and pose checks complete before publication.
    _write_atomic(output_path, header, output_rows)


def clear_alignment_result(path):
    """Remove this block's result entry without following inherited links."""
    path = Path(path)
    if path.parent.is_symlink():
        raise ValueError(f"alignment output directory must belong to this block: {path.parent}")
    if path.is_symlink() or path.exists():
        path.unlink()


def publish_alignment_result(source, destination):
    """Publish a complete regular child file, never write through a parent link."""
    source, destination = Path(source), Path(destination)
    _, columns, rows = _read_table(source)
    for row in rows:
        _matrix(row, columns)
    if destination.parent.is_symlink():
        raise ValueError(f"alignment output directory must belong to this block: {destination.parent}")
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
