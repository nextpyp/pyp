"""RELION-backed symmetry-frame alignment for map finalization.

RELION owns every map rotation, Fourier resample, symmetry average, and score
input. Four whole-volume routes are ranked once by the final sphere residual.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import errno
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import secrets
import subprocess
import tempfile
import threading

import mrcfile
import numpy as np
from pyp.analysis.geometry.core import relion_angles_from_matrix
from scipy.spatial.transform import Rotation


class SymmetryError(RuntimeError):
    """Native operation or input validation failed."""


def proper_rotation(value, tolerance=1e-8):
    r = np.asarray(value, dtype=float)
    if (r.shape != (3, 3) or not np.isfinite(r).all()
            or not np.allclose(r.T @ r, np.eye(3), atol=tolerance, rtol=0)
            or abs(np.linalg.det(r) - 1) > tolerance):
        raise ValueError("Expected a finite proper 3x3 rotation")
    return r


def matrix_to_relion_euler(value):
    """Use PYP's RELION Euler conversion for an active input-to-output rotation."""
    return np.asarray(relion_angles_from_matrix(proper_rotation(value)), dtype=float)


def _map_header(path):
    with mrcfile.open(path, permissive=False, header_only=True) as mrc:
        shape = (int(mrc.header.nz), int(mrc.header.ny), int(mrc.header.nx))
        axes = tuple(int(getattr(mrc.header, key)) for key in ("mapc", "mapr", "maps"))
        starts = tuple(int(getattr(mrc.header, key)) for key in ("nxstart", "nystart", "nzstart"))
        origin = np.array([getattr(mrc.header.origin, axis) for axis in "xyz"], float)
        voxel = np.array([getattr(mrc.voxel_size, axis) for axis in "xyz"], float)
    if (axes != (1, 2, 3) or any(starts) or not np.isfinite(origin).all()
            or np.any(np.abs(origin) > 1e-6)):
        raise SymmetryError("Require canonical MRC axes and zero starts/origin")
    if (len(set(shape)) != 1 or not np.isfinite(voxel).all() or np.any(voxel <= 0)
            or not np.allclose(voxel, voxel[0], rtol=0, atol=1e-4)):
        raise SymmetryError("Require cubic, isotropic map with positive voxel size")
    return shape, float(voxel[0])


def _read_map(path):
    shape, pixel = _map_header(path)
    with mrcfile.open(path, permissive=False) as mrc:
        data = np.array(mrc.data, dtype=np.float64, copy=True)
    if data.shape != shape or not np.isfinite(data).all():
        raise SymmetryError("Require finite 3D MRC data matching its header")
    if not np.any(data) or not np.isfinite(np.sum(data * data, dtype=np.float64)):
        raise SymmetryError("Input map must have finite nonzero energy")
    return data, pixel


def _write_map(path, data, pixel):
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(np.asarray(data, dtype=np.float32))
        mrc.voxel_size = (pixel, pixel, pixel)


def _read_star(path, block="particles"):
    tables, labels, rows, active, current = [], [], [], False, None
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("data_"):
            if active and labels:
                tables.append((current, labels, rows))
            current, active, labels, rows = s[5:], False, [], []
        elif s == "loop_":
            if active and labels:
                tables.append((current, labels, rows))
            active, labels, rows = True, [], []
        elif active and s.startswith("_"):
            labels.append(s.split()[0])
        elif active and labels:
            fields = shlex.split(s)
            if len(fields) != len(labels):
                raise SymmetryError(f"Malformed STAR row in {path}: {s}")
            rows.append(dict(zip(labels, fields)))
    if active and labels:
        tables.append((current, labels, rows))
    found = [rows for name, _, rows in tables if name == block]
    if len(found) != 1:
        raise SymmetryError(f"Expected one data_{block} loop in {path}")
    return found[0]


def _star_path(value, table):
    item = value.split("@", 1)[-1] if "@" in value and value.split("@", 1)[0].isdigit() else value
    path = Path(item)
    return (path if path.is_absolute() else Path(table).parent / path).resolve()


def _run(argv, cwd, log):
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = "1"
    with Path(log).open("x") as stream:
        try:
            subprocess.run(argv, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT,
                           check=True, text=True, env=env)
        except subprocess.CalledProcessError as error:
            raise SymmetryError(f"Command failed ({error.returncode}); see {log}") from error


def _operators(relion_bin, symmetry, work):
    logdir = Path(tempfile.mkdtemp(prefix="operators-", dir=work))
    log = logdir / "refine.log"
    _run([str(Path(relion_bin) / "relion_refine"), "--sym", symmetry,
          "--print_symmetry_ops"], logdir, log)
    text = log.read_text(errors="replace")
    if re.search(r"L\s*\(", text):
        raise SymmetryError("Left symmetry operators are outside the supported proper-group scope")
    number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    marks = list(re.finditer(r"R\s*\(\s*\d+\s*\)\s*=?", text))
    matrices = []
    for i, mark in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        rows = [re.findall(number, line) for line in text[mark.end():end].splitlines()]
        rows = [[float(x) for x in row] for row in rows if len(row) == 3]
        if len(rows) >= 3:
            raw = np.asarray(rows[:3])
            if np.allclose(raw.T @ raw, np.eye(3), atol=2e-3) and np.linalg.det(raw) > .99:
                u, _, vh = np.linalg.svd(raw)
                recovered = u @ vh
                correction = np.linalg.norm(recovered - raw)
                if np.linalg.det(recovered) <= 0 or correction > 3 * 5e-5 + 64*np.finfo(float).eps:
                    raise SymmetryError("Native operator exceeds the tested five-digit rounding envelope")
                matrices.append(recovered)
    expected_match = re.fullmatch(r"([CD])(\d+)", symmetry.upper())
    expected = (int(expected_match.group(2)) if expected_match and expected_match.group(1) == "C"
                else 2 * int(expected_match.group(2)) if expected_match
                else {"T": 12, "O": 24, "I": 60, "I1": 60, "I2": 60,
                      "I3": 60, "I4": 60}.get(symmetry.upper()))
    ops = np.asarray(matrices)
    if expected is None or len(ops) != expected or not any(np.allclose(x, np.eye(3), atol=2e-3) for x in ops):
        raise SymmetryError(f"Incomplete native operator set for {symmetry}: {len(ops)}")
    for i, a in enumerate(ops):
        if np.count_nonzero(np.linalg.norm(ops - a, axis=(1, 2)) < 1e-5) != 1:
            raise SymmetryError("Duplicate symmetry operators")
        for b in ops[i:]:
            if np.min(np.linalg.norm(ops - a @ b, axis=(1, 2))) > 4e-5:
                raise SymmetryError("Recovered native operators are not closed")
    return ops


def _identifiable_bases(ops):
    def row_basis(a):
        _, singular, vh = np.linalg.svd(a, full_matrices=False)
        rank = np.count_nonzero(singular > 1e-5 * max(1., singular[0])) if singular.size else 0
        projector = vh[:rank].T @ vh[:rank] if rank else np.zeros((3, 3))
        cols = []
        for axis in np.eye(3):
            value = projector @ axis
            for old in cols:
                value -= np.dot(old, value) * old
            norm = np.linalg.norm(value)
            if norm > 1e-10:
                cols.append(value / norm)
        return np.stack(cols, axis=1) if cols else np.empty((3, 0))
    centre = row_basis(np.concatenate([np.eye(3) - g for g in ops]))
    cross = np.array([[[0,0,0],[0,0,-1],[0,1,0]], [[0,0,1],[0,0,0],[-1,0,0]],
                      [[0,-1,0],[1,0,0],[0,0,0]]], dtype=float)
    rot = row_basis(np.stack([np.concatenate([(k @ g - g @ k).ravel() for g in ops])
                              for k in cross], axis=1))
    return rot, centre


def _positive_com(data, pixel):
    weights = np.maximum(data, 0)
    total = weights.sum(dtype=np.float64)
    if not np.isfinite(total) or total <= 0:
        raise SymmetryError("Positive-density center of mass is undefined")
    xyz = []
    for axis in range(3):
        marginal = weights.sum(axis=tuple(i for i in range(3) if i != axis), dtype=np.float64)
        xyz.append(np.dot(marginal, np.arange(data.shape[axis]) - data.shape[axis] // 2)
                   * pixel / total)
    return np.asarray(xyz[::-1])


def _fixed_basis(projector, tolerance=1e-10):
    columns = []
    for axis in np.eye(3):
        value = projector @ axis
        for old in columns:
            value -= np.dot(old, value) * old
        if np.linalg.norm(value) > tolerance:
            columns.append(value / np.linalg.norm(value))
    return np.stack(columns, axis=1) if columns else np.empty((3, 0))


def _canonical_point(rotation, centre, com, centre_basis):
    """Fix cyclic free spin and free-axis origin using the tested convention."""
    r = proper_rotation(rotation)
    c = np.asarray(centre, dtype=float)
    projector = centre_basis @ centre_basis.T
    free = _fixed_basis(np.eye(3) - projector)
    if free.shape[1] == 1:
        target = free[:, 0]
        source = r.T @ target
        if source[np.argmax(np.abs(source))] < 0:
            source = -source
        product = float(np.clip(np.dot(source, target), -1, 1))
        if product > -1 + 1e-12:
            vector = np.cross(source, target)
            x, y, z = vector
            skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            r = np.eye(3) + skew + skew @ skew / (1 + product)
        else:
            axis = np.eye(3)[np.argmin(np.abs(source))]
            axis -= source * np.dot(source, axis)
            axis /= np.linalg.norm(axis)
            r = 2 * np.outer(axis, axis) - np.eye(3)
    c = com + r.T @ projector @ r @ (c - com)
    return r, c


def _trial(rotation, centre, com=None, centre_basis=None):
    r = proper_rotation(rotation)
    c = np.asarray(centre, dtype=float)
    if com is not None and centre_basis is not None:
        r, c = _canonical_point(r, c, np.asarray(com), centre_basis)
    return {"rotation": r, "centre_A": c, "translation_A": -r @ c}


def _stencil(basis):
    d = basis.shape[1]
    if not d:
        return []
    vectors = list(np.eye(d)) + list(-np.eye(d))
    if d > 1:
        vectors += [np.asarray(v, float) for v in itertools.product((-1, 1), repeat=d)]
    result = []
    for v in vectors:
        direction = basis @ v / np.linalg.norm(v)
        if not any(np.allclose(direction, old, atol=1e-12) for old in result):
            result.append(direction)
    return result


def _local_neighbours(point, step, diameter, rb, cb, bound, com, include_escape):
    r, c = point["rotation"], point["centre_A"]
    out = []
    for axis in rb.T:
        for sign in (-1, 1):
            out.append(_trial(Rotation.from_rotvec(sign * step / (diameter/2) * axis).as_matrix() @ r,
                              c, com, cb))
    for axis in _stencil(cb):
        moved = c + step * r.T @ axis
        if np.linalg.norm(moved - com) <= bound + 1e-12:
            out.append(_trial(r, moved, com, cb))
    # Existing final-step escape directions: diagonal rotation and coupled R/c probes.
    if include_escape and rb.shape[1]:
        for axis in _stencil(rb):
            out.append(_trial(Rotation.from_rotvec(step / (diameter/2) * axis).as_matrix() @ r,
                              c, com, cb))
    if include_escape:
        for ra in rb.T:
            for ca in cb.T:
                for rs in (-1, 1):
                    for cs in (-1, 1):
                        moved = c + cs * step * r.T @ ca
                        if np.linalg.norm(moved - com) <= bound + 1e-12:
                            rr = Rotation.from_rotvec(rs * step / (diameter/2) * ra).as_matrix() @ r
                            out.append(_trial(rr, moved, com, cb))
    return out


def _grid_ladder(side, pixel, diameter):
    width = side * pixel
    if diameter >= width:
        raise ValueError("Particle diameter must be smaller than physical box width")
    maximum = 2 * (side // 2)
    coarse = min(maximum, 2 * math.ceil((16 * width / diameter) / 2))
    levels = [coarse]
    while levels[-1] < maximum:
        levels.append(min(maximum, 2 * levels[-1]))
    return levels


def _sphere_weights(shape, pixel, diameter):
    z, y, x = np.indices(shape, dtype=np.float64)
    c = shape[0] // 2
    radius = np.sqrt((x-c)**2 + (y-c)**2 + (z-c)**2) * pixel
    fraction = np.clip((radius - diameter/2) / (2*pixel), 0, 1)
    return (.5 * (1 + np.cos(np.pi*fraction))) ** 2


class _Native:
    def __init__(self, relion_bin, group, root):
        self.project = str(Path(relion_bin) / "relion_project")
        self.handler = str(Path(relion_bin) / "relion_image_handler")
        self.root, self.group = Path(root), group
        self.root.mkdir(parents=True, exist_ok=True)

    def prepare(self, source, side):
        shape, pixel = _map_header(source)
        if side == shape[0]:
            data, _ = _read_map(source)
            return Path(source).resolve(), data, pixel
        if side % 2:
            raise SymmetryError("Resampled RELION working grids must be even")
        folder = Path(tempfile.mkdtemp(prefix="resample-", dir=self.root))
        output = folder / "working.mrc"
        target_pixel = shape[0] * pixel / side
        _run([self.handler, "--i", str(Path(source).resolve()), "--o", str(output),
              "--angpix", repr(pixel), "--rescale_angpix", repr(target_pixel)], folder,
             folder / "image_handler.log")
        result, got_pixel = _read_map(output)
        if result.shape != (side,)*3 or not math.isclose(got_pixel, target_pixel, abs_tol=1e-4):
            raise SymmetryError("Native Fourier resampling returned unexpected geometry")
        return output, result, got_pixel

    def score(self, source, trials, pixel, norm, diameter, score_kind="whole", retain_maps=False):
        """Score a native batch and persist records before deleting map files."""
        batch_root = self.root / "batches"
        batch_root.mkdir(exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="batch-", dir=batch_root))
        shape, got_pixel = _map_header(source)
        if not math.isclose(got_pixel, pixel, rel_tol=0, abs_tol=1e-4):
            raise SymmetryError("Native score input pixel size changed")
        star = folder / "input.star"
        labels = ["_rlnImageName", "_rlnImageId", "_rlnOpticsGroup", "_rlnAngleRot",
                  "_rlnAngleTilt", "_rlnAnglePsi", "_rlnOriginXAngst",
                  "_rlnOriginYAngst", "_rlnOriginZAngst"]
        with star.open("x") as stream:
            stream.write("data_optics\n\nloop_\n_rlnOpticsGroup #1\n_rlnOpticsGroupName #2\n"
                         "_rlnImagePixelSize #3\n_rlnImageSize #4\n_rlnImageDimensionality #5\n"
                         "_rlnVoltage #6\n_rlnSphericalAberration #7\n_rlnAmplitudeContrast #8\n")
            stream.write(f"1 opticsGroup1 {pixel:.10g} {shape[0]} 3 300 2.7 0.1\n\ndata_particles\n\nloop_\n")
            stream.writelines(f"{name} #{i}\n" for i, name in enumerate(labels, 1))
            for i, point in enumerate(trials, 1):
                angles = matrix_to_relion_euler(point["rotation"])
                # Tested sign: RELION STAR origins are negative active translation.
                origins = -np.asarray(point["translation_A"], float)
                image = str(Path(source).resolve())
                if any(ch in image for ch in "\n\r'"):
                    raise SymmetryError("Map path cannot contain quote or newline characters")
                if any(ch.isspace() for ch in image):
                    image = "'" + image + "'"
                fields = [image, str(i), "1", *(f"{x:.12g}" for x in angles),
                          *(f"{x:.12g}" for x in origins)]
                stream.write(" ".join(fields) + "\n")
        prefix = folder / "rendered"
        self._command([self.project, "--i", str(source), "--o", str(prefix), "--3d_rot",
                       "--ang", str(star), "--angpix", repr(pixel), "--pad", "2"], folder, "project.log")
        projected_star = Path(str(prefix) + ".star")
        rows = _read_star(projected_star)
        rows = sorted(rows, key=lambda row: int(row["_rlnImageId"]))
        if [int(r["_rlnImageId"]) for r in rows] != list(range(1, len(trials)+1)):
            raise SymmetryError("RELION project returned missing or duplicate trial IDs")
        sym_suffix = "symmetrized"
        self._command([self.handler, "--i", str(projected_star), "--o", sym_suffix,
                       "--sym", self.group], folder, "symmetrize.log")
        sym_star = projected_star.with_name(projected_star.stem + "_" + sym_suffix + ".star")
        sym_rows = sorted(_read_star(sym_star), key=lambda row: int(row["_rlnImageId"]))
        if [int(r["_rlnImageId"]) for r in sym_rows] != list(range(1, len(trials)+1)):
            raise SymmetryError("RELION image_handler returned missing or duplicate trial IDs")
        if score_kind not in ("whole", "dual"):
            raise ValueError("score_kind must be 'whole' or 'dual'")
        mask = _sphere_weights(shape, pixel, diameter) if score_kind == "dual" else None
        results = []
        cleanup_paths = []
        for i, (row, symrow, point) in enumerate(zip(rows, sym_rows, trials)):
            a_path, b_path = _star_path(row["_rlnImageName"], projected_star), _star_path(symrow["_rlnImageName"], sym_star)
            cleanup_paths.extend((a_path, b_path))
            a, ap = _read_map(a_path)
            b, bp = _read_map(b_path)
            if a.shape != shape or b.shape != shape or not math.isclose(ap, pixel, abs_tol=1e-4) or not math.isclose(bp, pixel, abs_tol=1e-4):
                raise SymmetryError("Native map operation changed dimensions or sampling")
            residual = a - b
            whole = float(np.sum(residual * residual, dtype=np.float64) / norm)
            energy = float(np.sum(a * a, dtype=np.float64) / norm)
            if not math.isfinite(whole) or not math.isfinite(energy) or energy <= 0:
                raise SymmetryError("Native scoring produced non-finite scores or zero rendered energy")
            result = {"whole_volume": whole, "energy": energy,
                      "normalized_residual": whole / energy}
            if mask is not None:
                result["sphere"] = float(np.sum(residual * residual * mask, dtype=np.float64) / norm)
            if retain_maps:
                result["rendered_path"], result["symmetrized_path"] = str(a_path), str(b_path)
            results.append(result)
        record = {"source": str(Path(source).resolve()), "shape": list(shape), "pixel_A": pixel,
                  "denominator": norm, "score_kind": score_kind,
                  "trials": [{"point": _serial_point(point), **score} for point, score in zip(trials, results)]}
        _atomic_json(folder / "scores.json", record)
        _atomic_json(folder / "cleanup-candidates.json", {"maps": [str(path) for path in cleanup_paths],
                                                               "status": "RETAINED" if retain_maps else "PENDING"})
        if not retain_maps:
            _cleanup_maps(folder, cleanup_paths)
        return results

    def _command(self, argv, cwd, logfile):
        path = Path(cwd) / logfile
        _run(argv, cwd, path)


def _digest(path, settings):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    h.update(json.dumps(settings, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    return h.hexdigest()


def _file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _consume_extension_grant(saved, extension_grant):
    """Spend a new Continue grant once to restart only exhausted route polls."""
    if extension_grant is None:
        return False, 0
    if not isinstance(extension_grant, str) or not extension_grant:
        raise ValueError("extension_grant must be a non-empty string or None")
    grants = saved.setdefault("extension_grants", [])
    if not isinstance(grants, list) or not all(isinstance(value, str) for value in grants):
        raise SymmetryError("Checkpoint extension grant history is malformed")
    if extension_grant in grants:
        return False, 0
    exhausted = [route for route in saved.get("routes", {}).values()
                 if route.get("status") != "COMPLETED" and int(route.get("poll", 0)) >= 32]
    grants.append(extension_grant)
    for route in exhausted:
        route["poll"] = 0
    return True, len(exhausted)


def align_map(input_map, output_dir, diameter, symmetry, relion_bin, cpus, memory_bytes,
              extension_grant=None):
    """Exclusive wrapper; concurrent calls for the same output fail clearly."""
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "align.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SymmetryError(f"Another alignment is using {output}") from error
        try:
            return _align_map(input_map, output, diameter, symmetry, relion_bin, cpus,
                              memory_bytes, extension_grant)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _align_map(input_map, output_dir, diameter, symmetry, relion_bin, cpus, memory_bytes,
               extension_grant=None):
    """Fit a native symmetry frame and return map paths, transform and scores.

    The returned dict has ``aligned_map`` and ``symmetrized_map`` paths plus
    ``rotation``, ``translation_A`` and ``scores``. The transform stores
    active input-to-aligned R and t in Angstroms. ``scores`` has the four
    final whole-volume endpoint scores and their sphere ranking scores.
    This searches the input frame only; particle-pose composition is for the
    caller that owns the input particle table.
    """
    source, output = Path(input_map).resolve(), Path(output_dir).resolve()
    symmetry = symmetry.strip().upper()
    if (not all(math.isfinite(value) for value in (cpus, memory_bytes, diameter))
            or cpus < 1 or memory_bytes < 1 or diameter <= 0):
        raise ValueError("cpus, memory_bytes and diameter must be positive")
    output.mkdir(parents=True, exist_ok=True)
    raw_data, pixel = _read_map(source)
    original_side = raw_data.shape[0]
    if symmetry.upper() == "C1":
        aligned, symmetrized = output / "aligned.mrc", output / "symmetrized.mrc"
        shutil.copyfile(source, aligned)
        shutil.copyfile(source, symmetrized)
        scores = {"whole_volume": [0.], "sphere": [0.], "selected_route": 0}
        result = {"aligned_map": str(aligned), "symmetrized_map": str(symmetrized),
                  "rotation": np.eye(3).tolist(), "translation_A": [0., 0., 0.],
                  "centre_A": [0., 0., 0.], "scores": scores}
        _atomic_json(output / "RESULT.json", result)
        return result
    side = original_side + (original_side % 2)
    # RELION's tested rotation guard: preserve the input field in the centre
    # of a 2x physical box, rotate/score there, then crop only final products.
    even_data = np.zeros((side, side, side), dtype=np.float32)
    low_pad = side - original_side
    even_data[low_pad:, low_pad:, low_pad:] = raw_data
    guarded = np.zeros((2*side, 2*side, 2*side), dtype=np.float32)
    guard_offset = side // 2
    guarded[guard_offset:guard_offset+side, guard_offset:guard_offset+side,
            guard_offset:guard_offset+side] = even_data
    guard_source = output / "physical-guard.mrc"
    _write_map(guard_source, guarded, pixel)
    data = guarded.astype(np.float64)
    side = data.shape[0]
    width = original_side * pixel
    if diameter >= width:
        raise ValueError("Diameter must be smaller than the physical box width")
    binaries = {}
    for executable in ("relion_project", "relion_image_handler", "relion_refine"):
        path = Path(relion_bin).resolve() / executable
        binaries[executable] = {"path": str(path), "sha256": _file_digest(path)}
    settings = {"diameter_A": float(diameter), "symmetry": symmetry.upper(), "pixel_A": pixel,
                "shape": [original_side]*3, "guard_side": side, "global_draws": 4000,
                "banks": 4, "floor_pixels": .25, "padding": 2, "algorithm": "whole-v1",
                "binaries": binaries}
    fingerprint = _digest(source, settings)
    checkpoint = output / "checkpoint.json"
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        if saved.get("fingerprint") != fingerprint:
            raise SymmetryError("Output checkpoint belongs to different input/settings")
        completed = output / "RESULT.json"
        if saved.get("status") == "COMPLETED" and completed.is_file():
            if saved.get("result_sha256") != _file_digest(completed):
                raise SymmetryError("Completed RESULT.json is missing its checkpoint digest or was changed")
            result = json.loads(completed.read_text())
            if result.get("fingerprint") != fingerprint:
                raise SymmetryError("Completed result fingerprint does not match its checkpoint")
            for key in ("aligned", "symmetrized"):
                path = Path(result["maps"][key])
                if not path.is_file() or _file_digest(path) != result["map_hashes"][key]:
                    raise SymmetryError(f"Completed {key} map is missing or changed: {path}")
            return {"aligned_map": result["maps"]["aligned"],
                    "symmetrized_map": result["maps"]["symmetrized"],
                    **result["transform"], "scores": result["scores"]}
    else:
        saved = {"fingerprint": fingerprint, "status": "RUNNING", "seed": secrets.randbits(32),
                 "global": [], "bank": None, "routes": {}, "extension_grants": []}
        _atomic_json(checkpoint, saved)
    consumed, reset_count = _consume_extension_grant(saved, extension_grant)
    if consumed:
        _atomic_json(checkpoint, saved)
        print(f"consumed Continue extension {extension_grant!r}; "
              f"reset {reset_count} exhausted route(s)", flush=True)
    native = _Native(relion_bin, symmetry, output / "native-work")
    ops = _operators(relion_bin, symmetry, native.root)
    rb, cb = _identifiable_bases(ops)
    com = _positive_com(data, pixel)
    levels = _grid_ladder(side, pixel, diameter)
    a0 = (side * pixel) / levels[0]
    bound = min(diameter / 4, max(0., (width - diameter) / 2 - a0))
    # Keep one quarter of the explicit grant for route coordinators and the OS.
    workers = _worker_count(cpus, memory_bytes, levels[-1])
    trial_executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="symmetry-native")
    checkpoint_lock = threading.Lock()
    try:
        # Resample once; all four route coordinators reuse these immutable inputs.
        prepared = {}
        for grid_side in levels:
            src, grid, px = native.prepare(guard_source, grid_side)
            prepared[grid_side] = (src, px, float(np.sum(grid * grid, dtype=np.float64)), grid.shape)
            del grid

        def save_route(route_key, record):
            with checkpoint_lock:
                saved["routes"][route_key] = record
                _atomic_json(checkpoint, saved)

        def score_points(src, points, pixel_size, denom, soft=False, retain_maps=False):
            chunks = _chunks(points, 8)
            futures = [trial_executor.submit(native.score, src, chunk, pixel_size, denom,
                                             diameter, "dual" if soft else "whole", retain_maps)
                       for chunk in chunks]
            rows = []
            for future in futures:  # consume in input order, independent of completion order
                rows.extend(future.result())
            return rows

        bank_path = output / "orientation-bank.json"
        if bank_path.exists():
            bank_record = json.loads(bank_path.read_text())
        else:
            rotations = Rotation.random(4000, random_state=np.random.default_rng(saved["seed"])).as_matrix()
            bank_record = [_serial_point(_trial(r, com, com, cb)) for r in rotations]
            _atomic_create_json(bank_path, bank_record)
        global_points = [_restore_point(row) for row in bank_record]
        if len(global_points) != 4000:
            raise SymmetryError("Saved orientation bank has the wrong number of rotations")
        bank_fingerprint = hashlib.sha256(json.dumps(bank_record, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if saved.get("bank_fingerprint", bank_fingerprint) != bank_fingerprint:
            raise SymmetryError("Saved orientation bank does not match its checkpoint fingerprint")
        saved["bank_fingerprint"] = bank_fingerprint
        _atomic_json(checkpoint, saved)
        if len(saved["global"]) < 4:
            # All four 1000-point banks use the same persisted orientation bank.
            source0, px0, norm0, _ = prepared[levels[0]]
            for bank in range(len(saved["global"]), 4):
                start = bank * 1000
                points = global_points[start:start + 1000]
                values = score_points(source0, points, px0, norm0)
                winner = min(range(len(points)), key=lambda i: (values[i]["whole_volume"], i))
                saved["global"].append({**_serial_point(points[winner]),
                             "global_score": values[winner]["whole_volume"],
                             "bank": bank, "bank_index": winner})
                print(f"global bank {bank+1}/4: best whole residual "
                      f"{values[winner]['whole_volume']:.8g}", flush=True)
                _atomic_json(checkpoint, saved)
        def run_route(route, start):
            route_key = str(route)
            previous = saved["routes"].get(route_key, {})
            if previous.get("status") == "COMPLETED":
                return _restore_point(previous["point"])
            point = _restore_point(previous.get("point", start))
            prior_grid = int(previous.get("grid_index", -1))
            first_grid = prior_grid if prior_grid >= 0 and not previous.get("grid_done", False) else prior_grid + 1
            for level_index in range(first_grid, len(levels)):
                grid_side = levels[level_index]
                src, px, denom, _ = prepared[grid_side]
                resumed_this_grid = prior_grid == level_index and not previous.get("grid_done", False)
                step = float(previous["step"]) if resumed_this_grid else px
                poll = int(previous.get("poll", 0)) if resumed_this_grid else 0
                floor = .25 * px
                converged = False
                while poll < 32:
                    current = score_points(src, [point], px, denom)[0]["whole_volume"]
                    neighbours = _local_neighbours(point, step, diameter, rb, cb, bound, com,
                                                   step <= floor * (1 + 1e-12))
                    rows = score_points(src, neighbours, px, denom) if neighbours else []
                    candidate = min(range(len(rows)), key=lambda i: (rows[i]["whole_volume"], i)) if rows else None
                    improved = False
                    if candidate is not None:
                        best_score = rows[candidate]["whole_volume"]
                        tie = 8 * np.spacing(max(abs(current), abs(best_score), np.finfo(float).tiny))
                        improved = best_score < current - tie
                    if improved:
                        point = neighbours[candidate]
                    elif step > floor * (1 + 1e-12):
                        step = max(floor, .5 * step)
                    else:
                        converged = True
                    poll += 1
                    save_route(route_key, {"status": "RUNNING", "grid_index": level_index,
                        "grid_done": converged, "point": _serial_point(point), "step": step,
                        "poll": poll, "last_completed_grid": grid_side if converged else None})
                    if converged:
                        break
                if not converged:
                    raise SymmetryError(f"Route {route} grid {grid_side} hit 32-poll safety limit")
                previous = {"grid_index": level_index, "grid_done": True}
                print(f"route {route+1}/4 grid {grid_side}: whole residual "
                      f"{score_points(src, [point], px, denom)[0]['whole_volume']:.8g}", flush=True)
            save_route(route_key, {"status": "COMPLETED", "grid_index": len(levels)-1,
                                   "grid_done": True, "point": _serial_point(point)})
            return point

        # Four coordinators share the same bounded native trial executor.
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="symmetry-route") as route_executor:
            route_futures = [route_executor.submit(run_route, route, start)
                             for route, start in enumerate(saved["global"])]
            finals = [future.result() for future in route_futures]

        # Render each endpoint once at full grid; compute both scores from those maps.
        last_side = levels[-1]
        final_source, final_pixel, denom, _ = prepared[last_side]
        final_scores = score_points(final_source, finals, final_pixel, denom,
                                    soft=True, retain_maps=True)
        chosen = min(range(4), key=lambda i: (final_scores[i]["sphere"], i))
        chosen_point = finals[chosen]
        # The retained winner maps are the same full-grid native renders that
        # supplied both final scores; no separate winner rerender occurs.
        winner = final_scores[chosen]
        rendered_data, _ = _read_map(winner["rendered_path"])
        sym_data, _ = _read_map(winner["symmetrized_path"])
        aligned_path, sym_path = output / "aligned.mrc", output / "symmetrized.mrc"
        crop_start = guard_offset + low_pad
        crop = (slice(crop_start, crop_start + original_side),) * 3
        _write_map(aligned_path, rendered_data[crop], pixel)
        _write_map(sym_path, sym_data[crop], pixel)
        transform = {"rotation": chosen_point["rotation"].tolist(),
                     "translation_A": chosen_point["translation_A"].tolist(),
                     "centre_A": chosen_point["centre_A"].tolist(), "convention": "y=R(x-c), t=-R*c"}
        scores = {"whole_volume": [row["whole_volume"] for row in final_scores],
                  "energy": [row["energy"] for row in final_scores],
                  "normalized_residual": [row["normalized_residual"] for row in final_scores],
                  "sphere": [row["sphere"] for row in final_scores], "selected_route": chosen}
        centre_offset = chosen_point["centre_A"] - com
        offset_norm = float(np.linalg.norm(centre_offset))
        scores.update({"centre_bound_A": float(bound),
                       "offset_from_initial_A": centre_offset.tolist(),
                       "at_bound": bool(abs(offset_norm - bound) <= 1e-9),
                       "initial_centre_A": com.tolist(),
                       "initial_centre_method": "positive-density center of mass in physical XYZ Angstroms"})
        result = {"fingerprint": fingerprint, "status": "COMPLETED", "transform": transform,
                  "scores": scores, "maps": {"aligned": str(aligned_path), "symmetrized": str(sym_path)},
                  "map_hashes": {"aligned": _file_digest(aligned_path),
                                 "symmetrized": _file_digest(sym_path)}}
        _atomic_json(output / "RESULT.json", result)
        saved["result_sha256"] = _file_digest(output / "RESULT.json")
        saved["status"] = "COMPLETED"
        _atomic_json(checkpoint, saved)
        final_batch = Path(final_scores[0]["rendered_path"]).parent
        _cleanup_maps(final_batch, [path for row in final_scores
                                    for path in (row["rendered_path"], row["symmetrized_path"])])
        return {"aligned_map": result["maps"]["aligned"],
                "symmetrized_map": result["maps"]["symmetrized"],
                "rotation": transform["rotation"], "translation_A": transform["translation_A"],
                "centre_A": transform["centre_A"], "scores": scores}
    finally:
        trial_executor.shutdown(wait=True)


def _serial_point(point):
    return {key: np.asarray(point[key]).tolist() for key in ("rotation", "centre_A", "translation_A")}


def _restore_point(point):
    return {key: np.asarray(point[key], dtype=float) for key in ("rotation", "centre_A", "translation_A")}


def _chunks(values, target):
    if not values:
        return []
    count = max(1, int(math.floor(len(values) / target + .5 - 1e-12)))
    base, remainder = divmod(len(values), count)
    chunks, start = [], 0
    for i in range(count):
        end = start + base + (i < remainder)
        chunks.append(values[start:end])
        start = end
    return chunks


def _batch_bytes(side, count):
    voxels = int(side) ** 3
    padded = (2 * int(side)) ** 3
    # Include float64 sphere weights in the per-voxel memory estimate.
    return 256 * 1024**2 + max(48 * padded + 72 * voxels, (8 * count + 128) * voxels)


def _worker_count(cpus, memory_bytes, side):
    workers = min(int(cpus), 32, int((memory_bytes * .75) // _batch_bytes(side, 8)))
    if workers < 1:
        raise ValueError("Memory grant after 25% headroom is below one estimated native batch")
    return workers


def _atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.pending")
    try:
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _atomic_create_json(path, value):
    """Durably install an immutable JSON artifact under an exclusive run lock."""
    path = Path(path)
    temp = path.with_name(path.stem + f".pending-{os.getpid()}-{threading.get_ident()}" + path.suffix)
    try:
        with temp.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            raise SymmetryError(f"Immutable record already exists: {path}")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _cleanup_maps(batch_folder, paths):
    """Remove only generated map files; keep STAR, JSON and command logs."""
    root = Path(batch_folder).resolve()
    pending = []
    for value in set(map(str, paths)):
        path = Path(value)
        try:
            if path.resolve().parent != root or path.is_symlink():
                raise SymmetryError(f"Refusing to clean a map outside its batch: {path}")
            path.unlink(missing_ok=True)
        except OSError as error:
            if error.errno not in (errno.ENOTEMPTY, errno.EBUSY):
                raise
            pending.append({"path": str(path), "errno": error.errno, "error": str(error)})
    target = root / "cleanup-candidates.json"
    _atomic_json(target, {"maps": list(map(str, paths)), "status": "PENDING" if pending else "CLEANED",
                          "pending": pending})
