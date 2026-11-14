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
from pyp.postprocess.star_loop import read_star_loop_rows
from pyp.postprocess.tomo_geometry import (
    coordinate_grids_match, initial_native_image_positions, read_warp_geometry, relion_particle_pose,
    warp_coordinate_grid, warp_ctf_uv,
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
    camera_max_error: float = float("nan")
    ctf_baseline_max_error_angst: float = float("nan")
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
                f"legacy_defocus_corr={s.defocus_depth_corr:.3f}  "
                f"camera_err={s.camera_max_error:.3g}  "
                f"ctf_baseline_err={s.ctf_baseline_max_error_angst:.3g}A  "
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
    """Read a STAR loop, returning column names without their leading underscore."""
    return read_star_loop_rows(path, block_name)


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

    cameras, offsets, _inverted = read_warp_geometry(xml_path)
    uv = warp_ctf_uv(root)
    return {
        "cameras": cameras,
        "offsets": offsets,
        "ctf_uv": uv,
        "are_angles_inverted": inverted,
        "angles": angles,
        "tilt_axis_angles": axes,
        "axis_angle": per_tilt("AxisAngle"),
        "axis_offset_x": per_tilt("AxisOffsetX"),
        "axis_offset_y": per_tilt("AxisOffsetY"),
    }


def _warp_crop_positions_px(warp_meta, coords_angst, volume_angst, image_angst, tilt_pix):
    """Original Warp crop centers in imported-image pixels, including movement.

    Matching coordinates already contain H r. Do not reflect them a second
    time. P = H W H is converted back to the original W for this calculation.
    """
    centered = np.asarray(coords_angst) - np.asarray(volume_angst) / 2
    cameras = warp_meta.get("cameras")
    offsets = warp_meta.get("offsets")
    if cameras is None:
        # Support caller-supplied zero-level rigid camera descriptions too.
        h = np.diag([1., 1., -1.])
        cameras = [h @ relion_rotation_matrix(0, tilt, -axis) @ h
                   for tilt, axis in zip(warp_meta["angles"], warp_meta["axis_angle"])]
        offsets = np.column_stack([warp_meta["axis_offset_x"], warp_meta["axis_offset_y"]])
    h = np.diag([1., 1., -1.])
    return {frame: ((h @ camera @ h @ centered)[:2] + offset + np.asarray(image_angst) / 2) / tilt_pix
            for frame, (camera, offset) in enumerate(zip(cameras, offsets))}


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


def _backprojected_positions(block, parameters, series, images, series_tilts=None, archive=None):
    """Refined 3D positions implied by the per-image crops (unbinned px).

    Uses ``warptools._backproject_warp_particle_positions`` with the block's own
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
        return warptools._backproject_warp_particle_positions(
            parameters, series, images, series_tilts=series_tilts, meta=meta,
            xml_path=Path(block) / "warp/warp_tiltseries" / f"{series}.xml",
            selected_archive=archive,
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


def _particle_orientation_from_rows(rows, images, proj_matrices, warp_angles,
                                    series_tilts=None, native_order=None):
    """Recover the full particle basis using the exporter's frame association."""
    from pyp.postprocess import warptools

    return warptools._orientation_from_image_rows(
        rows, images, proj_matrices, warp_angles, series_tilts, native_order
    )


def _defocus_depth_correlation(
    rows, images, star_positions_angst, proj_matrices, warp_angles, series_tilts, hand,
    native_order=None,
):
    """Legacy native defocus correlation with the exported physical depth (Å).

    This compares populations after removing per-tilt means, not absolute CTF
    reference values. Native's inverted-hand Z term differs from the paired
    rigid Warp/RELION model; this correlation cannot select the inherited hand.
    """
    def1 = _image_column(images, cistem_star_file.DEFOCUS_1)
    def2 = _image_column(images, cistem_star_file.DEFOCUS_2)
    pind_c = _image_column(images, cistem_star_file.PIND)
    tind_c = _image_column(images, cistem_star_file.TIND)

    per_frame = {}
    for row in rows:
        pind = int(row[pind_c])
        pos = star_positions_angst.get(pind)
        if pos is None:
            continue
        tind = int(row[tind_c])
        frame = None
        if native_order is not None:
            frame = {int(value): i for i, value in enumerate(native_order)}.get(tind)
        elif series_tilts:
            tilt_obj = _tilt_from_extended(series_tilts, tind)
            if tilt_obj is not None and warp_angles:
                frame = _match_tilt_by_angle(float(tilt_obj.angle), warp_angles)
        if frame is None and native_order is None and 0 <= tind < len(proj_matrices) and not series_tilts:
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
    initial_bin = warptools._initial_native_image_binning(parameters, archive)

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
            backprojected = _backprojected_positions(
                block, parameters, series, images, bundle["tilts"], archive=archive)
            binning = warptools._native_pick_binning(parameters)
            pick_angpix = warptools._native_pick_coords_angpix(parameters)
            native_pixel = warptools._native_alignment_angpix(parameters)
            output_angpix = warptools._warp_export_output_angpix(parameters)

            pos_err = []
            ori_spread = []
            ori_vs_star = []
            vis_agree = []
            matching_err = []
            matching = _matching_star_coords(block, series)
            series_meta = _global_tomo_meta(tomograms_star).get(series, {})
            settings_path = block / warptools.WARP_EXPORT_SETTINGS
            dimensions, coordinate_pixel = warp_coordinate_grid(settings_path)
            expected_size = np.array([float(series_meta["rlnTomoSize" + axis]) for axis in "XYZ"])
            if not coordinate_grids_match(dimensions, coordinate_pixel, expected_size,
                                          float(series_meta["rlnTomoTiltSeriesPixelSize"])):
                sc.notes.append("RELION coordinate grid disagrees with Warp settings")
            xml_cameras = warp_meta.get("cameras", [])
            if len(proj) != len(xml_cameras):
                sc.notes.append("Warp/RELION camera counts disagree")
            elif len(proj):
                sc.camera_max_error = float(np.max(np.abs(np.asarray(proj) - xml_cameras)))
                if sc.camera_max_error > 1e-6:
                    sc.notes.append("RELION camera differs from the camera used for Warp crops")
            tilt_columns, tilt_rows = _read_star_loop(tomograms_star, series + ".tomostar")
            if not tilt_columns:
                tilt_columns, tilt_rows = _read_star_loop(tomograms_star, series)
            if tilt_columns and "rlnDefocusU" in tilt_columns and "rlnDefocusV" in tilt_columns:
                uv = np.array([[float(row[tilt_columns.index("rlnDefocus" + axis)]) for axis in "UV"] for row in tilt_rows])
                warp_uv = warp_meta.get("ctf_uv", np.empty((0, 2)))
                if uv.shape == warp_uv.shape and uv.size:
                    sc.ctf_baseline_max_error_angst = float(np.max(np.abs(uv - warp_uv)))
                    if sc.ctf_baseline_max_error_angst > 0.02:
                        sc.notes.append("RELION central CTF differs from Warp premultiplication CTF")
                else:
                    sc.notes.append("Warp/RELION CTF counts disagree")
            # Crop frame: Warp centres each crop on its projection model; pyp's
            # per-image position must sit there plus the binned-crop-frame
            # offset (see warptools._native_crop_frame_offset).
            crop_frame_err = []
            coords_angpix = pick_angpix
            tilt_pix = native_pixel
            native_meta = None
            image_size = None
            try:
                native_pkl = block / "pkl" / f"{series}.pkl"
                native_meta = (warptools.LocalMetadata(str(native_pkl), is_spr=False)
                               if native_pkl.is_file() else warptools._load_native_tilt_series_metadata(parameters, series))
                if "tomo" not in native_meta.data:
                    raise ValueError("Missing actual native tomogram grid")
                image_size = warptools._native_image_size(parameters, series, native_meta)
            except Exception as exc:  # pragma: no cover - metadata missing
                sc.notes.append(f"native geometry not checked: {exc}")
                report.series.append(sc)
                continue
            volume_angst = None
            if image_size:
                volume_angst = dimensions * coordinate_pixel
                image_angst = np.array(image_size[:2], dtype=float) * tilt_pix
            x_col = _image_column(images, cistem_star_file.ORIGINAL_X_POSITION)
            y_col = _image_column(images, cistem_star_file.ORIGINAL_Y_POSITION)
            sx_col = _image_column(images, cistem_star_file.X_SHIFT)
            sy_col = _image_column(images, cistem_star_file.Y_SHIFT)

            native_dimensions = warptools._native_tomo_dimensions_pixels(parameters, native_meta)
            native_order = warptools._native_scan_order(native_meta, len(warp_angles))
            sampled = 0
            star_pos_angst = {}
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
                            particle, binning, pick_angpix, include_shifts=True,
                            initial_bin=initial_bin,
                        )
                    )
                if has_centered:
                    centered, _basis = relion_particle_pose(p_columns, tokens)
                    star_pos_angst[pind] = centered
                    star_pick = (centered + native_dimensions * native_pixel / 2) / pick_angpix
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
                if pind in matching:
                    refined_center = refined_pick * pick_angpix - native_dimensions * native_pixel / 2
                    expected_matching = (dimensions * coordinate_pixel / 2 + refined_center * [1, 1, -1]) / pick_angpix
                    mx, my, mz = matching[pind]
                    matching_err.append(float(np.linalg.norm(np.array([mx, my, mz]) - expected_matching)))

                if volume_angst is not None and pind in matching:
                    warp_px = _warp_crop_positions_px(
                        warp_meta,
                        np.array(matching[pind]) * coords_angpix,
                        volume_angst,
                        image_angst,
                        tilt_pix,
                    )
                    pairs = warptools._warp_frames_for_image_rows(
                        rows, images, warp_angles, bundle["tilts"], len(warp_angles), native_order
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
                        if initial_bin is not None:
                            u = initial_native_image_positions(
                                [row[x_col], row[y_col]], [row[sx_col], row[sy_col]],
                                tilt_pix, initial_bin)
                        crop_frame_err.append(warp_px[frame] - u)

                mean_r, spread = _particle_orientation_from_rows(
                    rows, images, proj, warp_angles, series_tilts=bundle["tilts"], native_order=native_order
                )
                if mean_r is not None:
                    ori_spread.append(spread)
                    _center, star_r = relion_particle_pose(p_columns, tokens)
                    ori_vs_star.append(rotation_geodesic_deg(mean_r, star_r))

                if vis_at is not None:
                    flags = _visible_flags(tokens[vis_at])
                    if flags:
                        # Warp frames the cisTEM rows map to, matched by stage
                        # angle (TIND is acquisition order, not frame order).
                        pairs = warptools._warp_frames_for_image_rows(
                            rows, images, warp_angles, bundle["tilts"], len(flags), native_order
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
                if sc.matching_z_rms_px > 0.25:
                    sc.notes.append("Warp matching coordinates disagree with the intended physical centers")
            if crop_frame_err:
                err = np.asarray(crop_frame_err)
                mean = err.mean(axis=0)
                sc.crop_frame_offset_px = (float(mean[0]), float(mean[1]))
                sc.crop_frame_scatter_px = float(np.sqrt(np.mean(np.sum((err - mean) ** 2, axis=1))))
                expected = (np.zeros(2) if initial_bin is not None else
                            np.array(warptools._native_crop_frame_offset(parameters, image_size)))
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
            for pind in star_pos_angst:
                flat_rows.extend(groups.get(pind) or [])
            corr = _defocus_depth_correlation(
                flat_rows, images, star_pos_angst, proj, warp_angles, bundle["tilts"], hand, native_order
            )
            sc.defocus_depth_corr = corr
            if not math.isnan(corr):
                sc.notes.append("Native defocus correlation is a legacy comparison; Warp/RELION hand and absolute CTF are checked separately")
            inverted = warp_meta.get("are_angles_inverted")
            if inverted is not None and inverted != (hand > 0):
                sc.notes.append(
                    f"Warp AreAnglesInverted={inverted} but rlnTomoHand={hand:+.0f}: "
                    "the 2D crops were CTF-premultiplied with the opposite depth "
                    "sign; re-run the export"
                )
            report.series.append(sc)

        report.summary_lines.append("CTF handedness is inherited at extraction; this checker does not recommend a late metadata-only hand change")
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
