"""Consistency checks for pyp -> Warp/Relion particle exports.

Compares the exported Relion STAR (and Warp tilt-series metadata) against the
per-image cisTEM ground truth that pyp reconstructed from. Residuals are reported
for 2D position, recovered particle orientation, defocus handedness, and visible
frames. Tilts are matched by angle so dose-symmetric TIND vs Warp order is fine.
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pyp.analysis.geometry import (
    mean_rotation_matrix,
    parse_relion_proj_rows,
    relion_rotation_matrix,
    rotation_geodesic_deg,
)
from pyp.inout.metadata import cistem_star_file, frealign_parfile
from pyp.inout.metadata.pyp_metadata import _tilt_from_extended
from pyp.system.logging import logger

logger = logging.getLogger(__name__) if False else logger


@dataclass
class SeriesCheck:
    name: str
    n_particles: int = 0
    position_rms_px: float = float("nan")
    orientation_spread_deg: float = float("nan")
    orientation_vs_star_deg: float = float("nan")
    defocus_depth_corr: float = float("nan")
    visible_frame_agree: float = float("nan")
    matching_z_rms_px: float = float("nan")
    crop_frame_offset_px: tuple = (float("nan"), float("nan"))
    crop_frame_scatter_px: float = float("nan")
    notes: list = field(default_factory=list)


@dataclass
class ExportCheckReport:
    block: Path
    series: list = field(default_factory=list)
    coordinate_convention: str = ""
    recommended_defocus_hand: str = ""
    summary_lines: list = field(default_factory=list)

    def text(self) -> str:
        lines = [
            f"Relion export check for {self.block}",
            f"Coordinate convention: {self.coordinate_convention or 'unknown'}",
            f"Recommended ts_defocus_hand: {self.recommended_defocus_hand or 'unknown'}",
            "",
        ]
        for s in self.series:
            lines.append(
                f"  {s.name}: n={s.n_particles}  "
                f"pos_rms={s.position_rms_px:.3f}px  "
                f"ori_spread={s.orientation_spread_deg:.3f}deg  "
                f"ori_vs_star={s.orientation_vs_star_deg:.3f}deg  "
                f"defocus_corr={s.defocus_depth_corr:.3f}  "
                f"visible_agree={s.visible_frame_agree:.3f}  "
                f"matching_z_rms={s.matching_z_rms_px:.3f}px  "
                f"crop_frame=({s.crop_frame_offset_px[0]:+.2f},{s.crop_frame_offset_px[1]:+.2f})"
                f"±{s.crop_frame_scatter_px:.2f}px"
            )
            for note in s.notes:
                lines.append(f"    note: {note}")
        lines.extend(self.summary_lines)
        return "\n".join(lines) + "\n"


def _read_star_loop(path, block_name):
    """Minimal STAR loop reader (columns without leading underscore)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    block = None
    columns = None
    in_loop = False
    rows = []
    header = None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("data_"):
            block = stripped[len("data_") :].split()[0] if stripped != "data_" else ""
            columns = None
            in_loop = False
        elif stripped == "loop_":
            in_loop = True
            columns = []
        elif in_loop and columns is not None and stripped.startswith("_"):
            columns.append(stripped.split()[0][1:])
        elif in_loop and columns and stripped and not stripped.startswith("#"):
            if block == block_name:
                header = columns
                rows.append(stripped.split())
        elif in_loop and not stripped:
            in_loop = False
            columns = None
    return header, rows


def _series_from_tomo_name(name):
    return name[: -len(".tomostar")] if name.endswith(".tomostar") else name


def _visible_flags(token):
    inner = token.strip().strip("[]")
    if not inner:
        return []
    return [value.strip() not in ("0", "") for value in inner.split(",")]


def _parse_warp_xml_angles(xml_path):
    root = ET.parse(xml_path).getroot()
    inverted = root.attrib.get("AreAnglesInverted", "False").lower() in (
        "true",
        "1",
        "yes",
    )
    angles_node = root.find("Angles")
    angles = []
    if angles_node is not None and angles_node.text:
        angles = [float(x) for x in angles_node.text.split()]
    axis_node = root.find("TiltAxisAngles")
    axes = []
    if axis_node is not None and axis_node.text:
        axes = [float(x) for x in axis_node.text.split()]

    def per_tilt(tag):
        node = root.find(tag)
        if node is None or not (node.text or "").strip():
            return []
        return [float(x) for x in node.text.split()]

    return {
        "are_angles_inverted": inverted,
        "angles": angles,
        "tilt_axis_angles": axes,
        "axis_angle": per_tilt("AxisAngle"),
        "axis_offset_x": per_tilt("AxisOffsetX"),
        "axis_offset_y": per_tilt("AxisOffsetY"),
    }


def _warp_crop_positions_px(warp_meta, coords_angst, volume_angst, image_angst, tilt_pix):
    """Where Warp centres the crops of one particle, per frame, in raw pixels.

    Reproduces ``TiltSeries.GetPositionInAllTilts`` for a constant-grid series:
    ``Rz(axis) · Ry(tilt) · (c - volume/2) + axis_offset + image/2`` (all Å).
    ``coords_angst`` is the matching-STAR coordinate; ``ts_export_particles``
    mirrors its Z about the volume centre before projecting (the inverse of
    ``warptools._warp_matching_z``), which is applied here.
    """
    angles = warp_meta.get("angles") or []
    axes = warp_meta.get("axis_angle") or []
    off_x = warp_meta.get("axis_offset_x") or []
    off_y = warp_meta.get("axis_offset_y") or []
    if not angles or len(axes) != len(angles) or len(off_x) != len(angles) or len(off_y) != len(angles):
        return {}
    volume = np.asarray(volume_angst, dtype=float)
    coords = np.asarray(coords_angst, dtype=float).copy()
    coords[2] = volume[2] - coords[2]
    centred = coords - volume / 2.0
    positions = {}
    for frame, (tilt, axis) in enumerate(zip(angles, axes)):
        t, a = math.radians(tilt), math.radians(axis)
        ct, st, ca, sa = math.cos(t), math.sin(t), math.cos(a), math.sin(a)
        # Rz(a) · Ry(t) applied to centred; only the in-plane rows are needed.
        x_rot = ct * centred[0] + st * centred[2]
        y_rot = centred[1]
        px = ca * x_rot - sa * y_rot + off_x[frame] + image_angst[0] / 2.0
        py = sa * x_rot + ca * y_rot + off_y[frame] + image_angst[1] / 2.0
        positions[frame] = np.array([px, py]) / tilt_pix
    return positions


def _match_tilt_by_angle(query_deg, angles, used=None, tol=0.51):
    """Index of the unused tilt whose angle is nearest to query."""
    best = None
    for index, angle in enumerate(angles):
        if used is not None and index in used:
            continue
        delta = abs(((float(angle) - float(query_deg) + 180) % 360) - 180)
        if best is None or delta < best[0]:
            best = (delta, index)
    if best is None or best[0] > tol:
        return None
    if used is not None:
        used.add(best[1])
    return best[1]


def _load_parameters_toml(block):
    """Load block parameters; prefer ``.pyp_config.toml`` (has data_set)."""
    block = Path(block)
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib  # type: ignore

    params = {}
    for name in ("pyp_params.toml", ".pyp_config.toml"):
        path = block / name
        if path.is_file():
            params.update(tomllib.loads(path.read_text(encoding="utf-8")))
    if not params:
        raise FileNotFoundError(f"No pyp_params.toml or .pyp_config.toml under {block}")
    if "data_set" not in params:
        # Fall back to the block directory name, which micromon uses as data_set.
        params["data_set"] = block.name
    return params


def _find_particles_star(block, data_set):
    relion = Path(block) / "relion"
    candidates = [
        relion / f"{data_set}_particles.star",
        *sorted(relion.glob("*_particles.star")),
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"No particles STAR under {relion}")


def _find_tomograms_star(block, data_set):
    relion = Path(block) / "relion"
    candidates = [
        relion / f"{data_set}_tomograms.star",
        *sorted(relion.glob("*_tomograms.star")),
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"No tomograms STAR under {relion}")


def _find_parfile_archive(block, parameters):
    maps = Path(block) / "frealign" / "maps"
    data_set = parameters.get("data_set", "")
    archives = sorted(maps.glob("*_r01_[0-9][0-9].bz2"))
    if not archives:
        raise FileNotFoundError(f"No CSP archive under {maps}")
    # Prefer an archive not named after this block when both exist.
    foreign = [a for a in archives if not a.name.startswith(f"{data_set}_")]
    return (foreign or archives)[-1]


def _unpack_parfile(archive, threads=1):
    archive = Path(archive)
    dest = Path(tempfile.mkdtemp(prefix="relion_export_check_"))
    target = dest / archive.name[: -len(".bz2")]
    frealign_parfile.Parameters.decompress_parameter_file_and_move(
        archive, target, threads=threads
    )
    return dest, target


def _load_series_cistem(unpacked):
    """Return {series: {particles, tilts, images}} from an unpacked parfile."""
    result = {}
    for path in sorted(Path(unpacked).glob("*_extended.cistem")):
        series = re.sub(r"_r\d+_extended\.cistem$", "", path.name)
        if series == path.name:
            continue
        extended = cistem_star_file.ExtendedParameters.from_file(str(path))
        images_path = path.with_name(path.name.replace("_extended.cistem", ".cistem"))
        images = None
        if images_path.is_file():
            images = cistem_star_file.Parameters.from_file(str(images_path))
        result[series] = {
            "particles": extended.get_particles(),
            "tilts": extended.get_tilts(),
            "images": images,
        }
    return result


def _backprojected_positions(block, parameters, series, images):
    """Refined 3D positions implied by the per-image crops (unbinned px).

    Uses ``warptools._backproject_particle_positions`` with the block's own
    pickle metadata when present so the check works from any working directory.
    Returns ``{}`` when the metadata needed to invert the crop model is missing.
    """
    from pyp.inout.metadata.pyp_metadata import LocalMetadata
    from pyp.postprocess import warptools

    meta = None
    pkl_path = Path(block) / "pkl" / f"{series}.pkl"
    if pkl_path.is_file():
        candidate = LocalMetadata(str(pkl_path), is_spr=False)
        if all(key in candidate.data for key in ("ali", "tlt", "tomo")):
            meta = candidate
    try:
        return warptools._backproject_particle_positions(
            parameters, series, images, meta=meta
        )
    except (FileNotFoundError, KeyError, ValueError) as error:
        logger.warning(
            "Cannot back-project crop positions for %s (%s); position residual "
            "falls back to x_position_3d - shift",
            series,
            error,
        )
        return {}


def _matching_star_coords(block, series):
    """Pick coordinates handed to Warp, as ``{row_index: (x, y, z)}``.

    Reads ``warp/warp_tiltseries/matching/<series>_native_clean.star``; row
    order equals PIND there. Returns ``{}`` when the file is absent.
    """
    path = (
        Path(block) / "warp" / "warp_tiltseries" / "matching" / f"{series}_native_clean.star"
    )
    if not path.is_file():
        return {}
    coords = {}
    index = 0
    for line in path.read_text().splitlines():
        tokens = line.split()
        if len(tokens) < 3 or not tokens[0].lstrip("-").replace(".", "", 1).isdigit():
            continue
        try:
            coords[index] = (float(tokens[0]), float(tokens[1]), float(tokens[2]))
        except ValueError:
            continue
        index += 1
    return coords


def _image_column(images, code):
    return images.get_index_of_column(code)


def _group_image_rows_by_pind(images):
    data = images.get_data()
    pind_col = _image_column(images, cistem_star_file.PIND)
    groups = {}
    for row in data:
        pind = int(row[pind_col])
        groups.setdefault(pind, []).append(row)
    return groups


def _tomo_proj_matrices(tomograms_star, series):
    block = f"{series}.tomostar"
    columns, rows = _read_star_loop(tomograms_star, block)
    if not columns:
        # Some writers use the bare series name.
        columns, rows = _read_star_loop(tomograms_star, series)
    if not columns:
        return []
    ix = columns.index("rlnTomoProjX")
    iy = columns.index("rlnTomoProjY")
    iz = columns.index("rlnTomoProjZ")
    matrices = []
    for tokens in rows:
        matrices.append(parse_relion_proj_rows(tokens[ix], tokens[iy], tokens[iz]))
    return matrices


def _global_tomo_meta(tomograms_star):
    columns, rows = _read_star_loop(tomograms_star, "global")
    meta = {}
    if not columns:
        return meta
    name_at = columns.index("rlnTomoName")
    for tokens in rows:
        series = _series_from_tomo_name(tokens[name_at])
        entry = {col: tokens[i] for i, col in enumerate(columns)}
        meta[series] = entry
    return meta


def _detect_coordinate_convention(particles_star, tomograms_star, parameters):
    columns, rows = _read_star_loop(particles_star, "particles")
    if not columns or not rows:
        return "empty"
    has_centered = any(c.startswith("rlnCenteredCoordinate") for c in columns)
    has_coord = "rlnCoordinateX" in columns
    global_meta = _global_tomo_meta(tomograms_star)
    tilt_pix = float(parameters.get("scope_pixel") or 0)
    output_pix = float(parameters.get("scope_pixel") or 0) * float(
        parameters.get("extract_bin") or 1
    )
    notes = []
    if has_centered and not has_coord:
        return "relion5_centered_angst"
    if has_coord:
        # Heuristic: compare median Coordinate*output vs Coordinate*tilt against
        # half TomoSize*tilt.
        x_at = columns.index("rlnCoordinateX")
        name_at = columns.index("rlnTomoName")
        sample = rows[0]
        series = _series_from_tomo_name(sample[name_at])
        size_x = float(global_meta.get(series, {}).get("rlnTomoSizeX", 0) or 0)
        coord = float(sample[x_at])
        notes.append(
            f"sample coord_x={coord} size_x={size_x} "
            f"coord*output={coord * output_pix:.1f} "
            f"coord*tilt={coord * tilt_pix:.1f}"
        )
        return "relion4_coordinate_px(" + "; ".join(notes) + ")"
    return "unknown"


def _particle_orientation_from_rows(rows, images, proj_matrices, warp_angles, series_tilts=None):
    """Recover A_i = mean_f(P_f^T R_f) and its per-tilt spread (degrees)."""
    psi_c = _image_column(images, cistem_star_file.PSI)
    theta_c = _image_column(images, cistem_star_file.THETA)
    phi_c = _image_column(images, cistem_star_file.PHI)
    tind_c = _image_column(images, cistem_star_file.TIND)

    recovered = []
    used = set()
    for row in rows:
        tind = int(row[tind_c])
        rot = float(row[phi_c])
        tilt = float(row[theta_c])
        psi = float(row[psi_c])
        r_img = relion_rotation_matrix(rot, tilt, psi)

        frame = None
        stage_angle = None
        if series_tilts:
            tilt_obj = _tilt_from_extended(series_tilts, tind)
            if tilt_obj is not None:
                stage_angle = float(tilt_obj.angle)
        if stage_angle is not None and warp_angles:
            frame = _match_tilt_by_angle(stage_angle, warp_angles, used=used)
        if frame is None and 0 <= tind < len(proj_matrices) and tind not in used:
            frame = tind
        if frame is None:
            continue
        used.add(frame)
        if frame >= len(proj_matrices):
            continue
        p = proj_matrices[frame]
        recovered.append(p.T @ r_img)

    if not recovered:
        return None, float("nan")
    mean = mean_rotation_matrix(recovered)
    spread = float(np.mean([rotation_geodesic_deg(mean, r) for r in recovered]))
    return mean, spread


def _defocus_depth_correlation(
    rows, images, star_positions_px, proj_matrices, warp_angles, series_tilts, hand
):
    """Correlation of pyp's per-image defocus with Relion's depth model.

    Relion evaluates ``defocus_f + hand * pixel * (P_f (pos - centre))_z``
    (``Tomogram::getCtf``). For every image row this compares the cisTEM
    defocus, with its per-frame mean removed, against ``hand * (P_f pos)_z``
    for the centred STAR position of the particle, with the same per-frame
    mean removed. A correlation near +1 means the exported ``rlnTomoHand``
    reproduces pyp's CTF model; near -1 means the sign is wrong; near 0 that
    neither hand reproduces it (pyp's model is not a rigid rotation of the
    projection when ``csp_ctf_handedness`` is false).

    ``tind`` is mapped to the STAR frame through the stage angle, because
    pyp numbers tilts in acquisition order and may have dropped tilts.
    """
    def1 = _image_column(images, cistem_star_file.DEFOCUS_1)
    def2 = _image_column(images, cistem_star_file.DEFOCUS_2)
    pind_c = _image_column(images, cistem_star_file.PIND)
    tind_c = _image_column(images, cistem_star_file.TIND)

    per_frame = {}
    for row in rows:
        pind = int(row[pind_c])
        pos = star_positions_px.get(pind)
        if pos is None:
            continue
        tind = int(row[tind_c])
        frame = None
        if series_tilts:
            tilt_obj = _tilt_from_extended(series_tilts, tind)
            if tilt_obj is not None and warp_angles:
                frame = _match_tilt_by_angle(float(tilt_obj.angle), warp_angles)
        if frame is None and 0 <= tind < len(proj_matrices) and not series_tilts:
            frame = tind
        if frame is None or frame >= len(proj_matrices):
            continue
        depth = float(hand) * float((proj_matrices[frame][:3, :3] @ np.asarray(pos))[2])
        mean_def = 0.5 * (float(row[def1]) + float(row[def2]))
        per_frame.setdefault(frame, []).append((depth, mean_def))

    depths = []
    defs = []
    for pairs in per_frame.values():
        if len(pairs) < 2:
            continue
        arr = np.asarray(pairs, dtype=float)
        arr -= arr.mean(axis=0)
        depths.extend(arr[:, 0].tolist())
        defs.extend(arr[:, 1].tolist())

    if len(depths) < 8:
        return float("nan")
    depths = np.asarray(depths)
    defs = np.asarray(defs)
    if np.std(depths) < 1e-6 or np.std(defs) < 1e-6:
        return float("nan")
    return float(np.corrcoef(depths, defs)[0, 1])


def check_warp_export(block, parameters=None, max_particles_per_series=200):
    """Run the consistency check on an existing stack-extract block."""
    # Imported here to keep the warptools <-> checker import cycle lazy. Loading
    # pyp.detect first breaks the warptools -> plot -> ... -> refine -> warptools
    # cycle when this module is the entry point (``rex`` / ``python -m``).
    import pyp.detect  # noqa: F401
    from pyp.postprocess import warptools

    block = Path(block).resolve()
    parameters = parameters or _load_parameters_toml(block)
    data_set = parameters["data_set"]
    particles_star = _find_particles_star(block, data_set)
    tomograms_star = _find_tomograms_star(block, data_set)
    archive = _find_parfile_archive(block, parameters)

    report = ExportCheckReport(block=block)
    report.coordinate_convention = _detect_coordinate_convention(
        particles_star, tomograms_star, parameters
    )

    dest, unpacked = _unpack_parfile(archive)
    try:
        cistem = _load_series_cistem(unpacked)
        p_columns, p_rows = _read_star_loop(particles_star, "particles")
        if not p_columns:
            report.summary_lines.append("No particles loop in STAR")
            return report

        name_at = p_columns.index("rlnTomoName")
        id_at = p_columns.index("rlnTomoParticleId")
        rot_at = p_columns.index("rlnAngleRot")
        tilt_at = p_columns.index("rlnAngleTilt")
        psi_at = p_columns.index("rlnAnglePsi")
        vis_at = (
            p_columns.index("rlnTomoVisibleFrames")
            if "rlnTomoVisibleFrames" in p_columns
            else None
        )
        has_centered = "rlnCenteredCoordinateXAngst" in p_columns
        if has_centered:
            cx_at = p_columns.index("rlnCenteredCoordinateXAngst")
            cy_at = p_columns.index("rlnCenteredCoordinateYAngst")
            cz_at = p_columns.index("rlnCenteredCoordinateZAngst")
        else:
            cx_at = p_columns.index("rlnCoordinateX")
            cy_at = p_columns.index("rlnCoordinateY")
            cz_at = p_columns.index("rlnCoordinateZ")

        by_series = {}
        for tokens in p_rows:
            series = _series_from_tomo_name(tokens[name_at])
            by_series.setdefault(series, []).append(tokens)

        hand_votes = []
        for series, tokens_list in sorted(by_series.items()):
            sc = SeriesCheck(name=series)
            if series not in cistem:
                sc.notes.append("no cisTEM series in parfile")
                report.series.append(sc)
                continue
            bundle = cistem[series]
            images = bundle["images"]
            particles = bundle["particles"]
            if images is None:
                sc.notes.append("missing per-image .cistem")
                report.series.append(sc)
                continue

            proj = _tomo_proj_matrices(tomograms_star, series)
            xml_path = block / "warp" / "warp_tiltseries" / f"{series}.xml"
            warp_meta = (
                _parse_warp_xml_angles(xml_path) if xml_path.is_file() else {"angles": []}
            )
            warp_angles = warp_meta.get("angles") or []

            groups = _group_image_rows_by_pind(images)
            backprojected = _backprojected_positions(block, parameters, series, images)
            binning = float(parameters.get("tomo_rec_binning") or 1)
            pick_angpix = float(parameters.get("scope_pixel") or 1) * binning
            output_angpix = pick_angpix / binning * float(
                parameters.get("extract_bin") or 1
            )
            # output_angpix = scope * extract_bin
            output_angpix = float(parameters.get("scope_pixel") or 1) * float(
                parameters.get("extract_bin") or 1
            )

            pos_err = []
            ori_spread = []
            ori_vs_star = []
            vis_agree = []
            matching_err = []
            matching_err_unmirrored = []
            matching = _matching_star_coords(block, series)
            series_meta = _global_tomo_meta(tomograms_star).get(series, {})
            size_z = float(series_meta.get("rlnTomoSizeZ", 0) or 0)
            # Warp mirrors Z about the volume named in its settings file, which
            # is what the matching STAR must be written against; a settings file
            # inherited from an older block can disagree with the tomograms STAR.
            settings_dims = warptools._warp_settings_tomo_dimensions(
                block / warptools.WARP_EXPORT_SETTINGS
            )
            if settings_dims:
                settings_z = float(settings_dims.split("x")[2])
                if size_z and abs(settings_z - size_z) > 0.5:
                    sc.notes.append(
                        f"warp_tiltseries.settings DimensionsZ={settings_z:g} but "
                        f"rlnTomoSizeZ={size_z:g}: Warp cropped in a different "
                        "volume than the tomograms STAR describes; re-run the export"
                    )
                size_z = settings_z
            # Crop frame: Warp centres each crop on its projection model; pyp's
            # per-image position must sit there plus the binned-crop-frame
            # offset (see warptools._native_crop_frame_offset).
            crop_frame_err = []
            coords_angpix = warptools._native_pick_coords_angpix(parameters)
            tilt_pix = float(parameters.get("scope_pixel") or 0) * float(
                parameters.get("data_bin") or 1
            )
            native_meta = None
            image_size = None
            try:
                native_meta = warptools._load_native_tilt_series_metadata(parameters, series)
                image_size = warptools._native_image_size(parameters, series, native_meta)
            except Exception as exc:  # pragma: no cover - metadata missing
                sc.notes.append(f"crop frame not checked: {exc}")
            volume_angst = None
            if settings_dims and image_size and tilt_pix > 0:
                volume_angst = np.array([float(v) for v in settings_dims.split("x")]) * tilt_pix
                image_angst = np.array(image_size[:2], dtype=float) * tilt_pix
            x_col = _image_column(images, cistem_star_file.ORIGINAL_X_POSITION)
            y_col = _image_column(images, cistem_star_file.ORIGINAL_Y_POSITION)
            sx_col = _image_column(images, cistem_star_file.X_SHIFT)
            sy_col = _image_column(images, cistem_star_file.Y_SHIFT)

            sampled = 0
            star_pos_px = {}
            for tokens in tokens_list:
                if sampled >= max_particles_per_series:
                    break
                pind = int(float(tokens[id_at])) - 1
                particle = particles.get(pind) or particles.get(float(pind))
                if particle is None:
                    continue
                rows = groups.get(pind) or groups.get(float(pind)) or []
                if not rows:
                    continue
                sampled += 1

                # Position residual (pick voxels): STAR coordinate vs the 3D
                # point the per-image crops were placed around. Falls back to
                # x_position_3d - shift when the crop model cannot be inverted.
                implied = backprojected.get(pind)
                if implied is not None:
                    refined_pick = np.array(implied[:3]) / binning
                else:
                    refined_pick = np.array(
                        warptools._refined_position_pick_voxels(
                            particle, binning, pick_angpix, include_shifts=True
                        )
                    )
                if has_centered:
                    # Convert centered Å back to output px from corner.
                    global_meta = _global_tomo_meta(tomograms_star).get(series, {})
                    size = np.array(
                        [
                            float(global_meta.get("rlnTomoSizeX", 0) or 0),
                            float(global_meta.get("rlnTomoSizeY", 0) or 0),
                            float(global_meta.get("rlnTomoSizeZ", 0) or 0),
                        ]
                    )
                    tilt_pix = float(
                        global_meta.get("rlnTomoTiltSeriesPixelSize")
                        or parameters.get("scope_pixel")
                        or 1
                    )
                    centered = np.array(
                        [float(tokens[cx_at]), float(tokens[cy_at]), float(tokens[cz_at])]
                    )
                    star_pos_px[pind] = centered / tilt_pix
                    star_pick = (centered / tilt_pix + size / 2.0) / (
                        pick_angpix / tilt_pix
                    )
                    # The export writes native-frame coordinates through
                    # spk2Relion, which mirrors Z about the tomogram centre;
                    # accept whichever Z convention the STAR actually used.
                    flipped = star_pick.copy()
                    flipped[2] = (size[2] / 2.0 - centered[2] / tilt_pix) / (
                        pick_angpix / tilt_pix
                    )
                    if np.linalg.norm(flipped - refined_pick) < np.linalg.norm(
                        star_pick - refined_pick
                    ):
                        star_pick = flipped
                else:
                    star_pick = (
                        np.array(
                            [
                                float(tokens[cx_at]),
                                float(tokens[cy_at]),
                                float(tokens[cz_at]),
                            ]
                        )
                        * output_angpix
                        / pick_angpix
                    )
                pos_err.append(np.linalg.norm(star_pick - refined_pick))

                # Matching STAR (what Warp cropped on): Z must be mirrored about
                # the tomogram centre relative to pyp's frame, see
                # warptools._warp_matching_z. X/Y are compared as-is.
                if size_z and pind in matching:
                    expected_z = warptools._warp_matching_z(
                        refined_pick[2], f"0x0x{size_z:g}", binning
                    )
                    mx, my, mz = matching[pind]
                    matching_err.append(
                        math.sqrt(
                            (mx - refined_pick[0]) ** 2
                            + (my - refined_pick[1]) ** 2
                            + (mz - expected_z) ** 2
                        )
                    )
                    matching_err_unmirrored.append(abs(mz - refined_pick[2]))

                if volume_angst is not None and pind in matching:
                    warp_px = _warp_crop_positions_px(
                        warp_meta,
                        np.array(matching[pind]) * coords_angpix,
                        volume_angst,
                        image_angst,
                        tilt_pix,
                    )
                    pairs = warptools._warp_frames_for_image_rows(
                        rows, images, warp_angles, bundle["tilts"], len(warp_angles)
                    )
                    for row, frame in pairs:
                        if frame not in warp_px:
                            continue
                        u = np.array(
                            [
                                float(row[x_col]) + float(row[sx_col]) / tilt_pix,
                                float(row[y_col]) + float(row[sy_col]) / tilt_pix,
                            ]
                        )
                        crop_frame_err.append(warp_px[frame] - u)

                mean_r, spread = _particle_orientation_from_rows(
                    rows, images, proj, warp_angles, series_tilts=bundle["tilts"]
                )
                if mean_r is not None:
                    ori_spread.append(spread)
                    star_r = relion_rotation_matrix(
                        float(tokens[rot_at]),
                        float(tokens[tilt_at]),
                        float(tokens[psi_at]),
                    )
                    ori_vs_star.append(rotation_geodesic_deg(mean_r, star_r))

                if vis_at is not None:
                    flags = _visible_flags(tokens[vis_at])
                    if flags:
                        # Warp frames the cisTEM rows map to, matched by stage
                        # angle (TIND is acquisition order, not frame order).
                        pairs = warptools._warp_frames_for_image_rows(
                            rows, images, warp_angles, bundle["tilts"], len(flags)
                        )
                        used_frames = {frame for _row, frame in pairs}
                        agree = sum(
                            1
                            for i, flag in enumerate(flags)
                            if flag == (i in used_frames)
                        ) / len(flags)
                        vis_agree.append(agree)

            sc.n_particles = sampled
            if pos_err:
                sc.position_rms_px = float(np.sqrt(np.mean(np.square(pos_err))))
            if ori_spread:
                sc.orientation_spread_deg = float(np.median(ori_spread))
            if ori_vs_star:
                sc.orientation_vs_star_deg = float(np.median(ori_vs_star))
            if vis_agree:
                sc.visible_frame_agree = float(np.mean(vis_agree))
            if matching_err:
                sc.matching_z_rms_px = float(np.sqrt(np.mean(np.square(matching_err))))
                unmirrored = float(np.sqrt(np.mean(np.square(matching_err_unmirrored))))
                if unmirrored < sc.matching_z_rms_px:
                    sc.notes.append(
                        "matching STAR Z is NOT mirrored about the tomogram centre "
                        f"(unmirrored rms {unmirrored:.2f}px): Warp crops mirror pyp's "
                        "crop model in Z; re-run the export"
                    )
            elif matching:
                sc.notes.append("matching STAR present but rlnTomoSizeZ missing; Z not checked")
            if crop_frame_err:
                err = np.asarray(crop_frame_err)
                mean = err.mean(axis=0)
                sc.crop_frame_offset_px = (float(mean[0]), float(mean[1]))
                sc.crop_frame_scatter_px = float(np.sqrt(np.mean(np.sum((err - mean) ** 2, axis=1))))
                expected = np.array(warptools._native_crop_frame_offset(parameters, image_size))
                if np.abs(mean - expected).max() > 0.25:
                    sc.notes.append(
                        f"Warp crops sit ({mean[0]:+.2f},{mean[1]:+.2f}) unbinned px from pyp's "
                        f"per-image positions but pyp's extract_bin={int(float(parameters.get('extract_bin') or 1))} "
                        f"crop frame is offset by ({expected[0]:+.2f},{expected[1]:+.2f}); "
                        "re-run the export"
                    )
                if sc.crop_frame_scatter_px > 0.5:
                    sc.notes.append(
                        f"Warp's projection model scatters {sc.crop_frame_scatter_px:.2f} unbinned px "
                        "around pyp's per-image positions (expected < 0.5 after alignment import)"
                    )

            # Defocus vs depth: does Relion's CTF model (with the exported
            # rlnTomoHand) reproduce pyp's per-image defocus? Warp also baked
            # its own depth-dependent CTF into the 2D crops, whose sign follows
            # AreAnglesInverted, so that flag is checked against the same hand.
            hand = float(series_meta.get("rlnTomoHand", -1) or -1)
            flat_rows = []
            for pind in star_pos_px:
                flat_rows.extend(groups.get(pind) or [])
            corr = _defocus_depth_correlation(
                flat_rows, images, star_pos_px, proj, warp_angles, bundle["tilts"], hand
            )
            sc.defocus_depth_corr = corr
            if not math.isnan(corr):
                hand_votes.append((corr, hand))
                if corr < 0:
                    sc.notes.append(
                        f"rlnTomoHand={hand:+.0f} has the wrong sign for pyp's per-image "
                        f"defocus (corr={corr:.2f}); export with rlnTomoHand={-hand:+.0f}"
                    )
            inverted = warp_meta.get("are_angles_inverted")
            if inverted is not None and inverted != (hand > 0):
                sc.notes.append(
                    f"Warp AreAnglesInverted={inverted} but rlnTomoHand={hand:+.0f}: "
                    "the 2D crops were CTF-premultiplied with the opposite depth "
                    "sign; re-run the export"
                )
            report.series.append(sc)

        if hand_votes:
            median = float(np.median([c for c, _h in hand_votes]))
            hand = float(np.median([h for _c, h in hand_votes]))
            recommended_hand = hand if median >= 0 else -hand
            report.recommended_defocus_hand = (
                "set_flip" if recommended_hand > 0 else "set_noflip"
            )
            report.summary_lines.append(
                f"Median hand-signed defocus-depth correlation={median:.3f} with "
                f"rlnTomoHand={hand:+.0f} => rlnTomoHand should be "
                f"{recommended_hand:+.0f} ({report.recommended_defocus_hand} in Warp)"
            )
        spreads = [
            s.orientation_spread_deg
            for s in report.series
            if not math.isnan(s.orientation_spread_deg)
        ]
        if spreads:
            report.summary_lines.append(
                f"Median orientation spread across series={float(np.median(spreads)):.3f} deg"
            )
        vs_star = [
            s.orientation_vs_star_deg
            for s in report.series
            if not math.isnan(s.orientation_vs_star_deg)
        ]
        if vs_star:
            report.summary_lines.append(
                f"Median orientation vs STAR={float(np.median(vs_star)):.3f} deg"
            )
    finally:
        shutil.rmtree(dest, ignore_errors=True)

    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Check a Warp/Relion particle export against cisTEM ground truth"
    )
    parser.add_argument("block", help="Path to a stack-extract block directory")
    parser.add_argument(
        "--max-particles",
        type=int,
        default=200,
        help="Max particles sampled per tilt series (default 200)",
    )
    args = parser.parse_args(argv)
    report = check_warp_export(args.block, max_particles_per_series=args.max_particles)
    print(report.text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
