"""WarpTools template matching (``ts_template_match``) for tomography particle picking.

Runs once per tilt-series inside the picking swarm. A private Warp workspace is
built from the upstream native nextPYP metadata (IMOD alignments and per-tilt
CTF), WarpTools reconstructs the tomogram at the pixel size of pyp's binned
tomogram and matches the template against it. Picks are mapped back into pyp's
box/spk frame with the inverse of the transform validated for Warp particle
export (``warptools.write_native_picks_to_warp_matching``).
"""

import hashlib
import json
import os
import shlex
import shutil
from pathlib import Path

import numpy as np

from pyp.inout.image import mrc
from pyp.postprocess import warptools
from pyp.postprocess.tomo_geometry import (
    warp_coordinate_grid,
    warp_matching_coords_are_normalized,
    warp_matching_to_native_pick,
    warp_matching_to_rec_file_angles,
    rec_file_to_warp_volume,
    warp_hand_matches_rec,
    warp_volume_to_rec_file,
)
from pyp.system import project_params
from pyp.system.logging import logger

WORKSPACE = "warp_tm"
MATCH_SUFFIX = "_nextpyp"
TEMPLATE_NAME = "nextpyp_template.mrc"
SIGNATURE_FILE = "signature.json"
SCORE_COLUMNS = ("rlnAutopickFigureOfMerit", "rlnScore", "rlnLogLikeliContribution")
# Frame used when pyp's .rec is handed to WarpTools instead of a Warp reconstruction:
# the one measured for Warp's own ts_reconstruct output on EMPIAR-10491 (Warp = box,
# opposite hand), so the tomogram agrees with Warp's tilt geometry (CTF depth, coverage).
INJECTED_FRAME_MIRRORED = False


def read_warp_matching_star(path):
    """Return ``(columns, rows)`` of the first loop in a Warp STAR file (any block name)."""
    columns, rows, in_loop = [], [], False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped == "loop_":
            if rows:
                break
            columns, in_loop = [], True
        elif in_loop and stripped.startswith("_"):
            columns.append(stripped.split()[0][1:])
        elif in_loop and columns and stripped and not stripped.startswith("#"):
            if stripped.startswith("data_"):
                break
            rows.append(stripped.split())
    return columns, rows


def select_picks(scores, threshold, max_picks):
    """Indices of picks with score >= threshold, best first, at most ``max_picks`` (0 = all)."""
    scores = np.asarray(scores, dtype=float)
    keep = np.flatnonzero(np.isfinite(scores) & (scores >= float(threshold)))
    keep = keep[np.argsort(-scores[keep], kind="stable")]
    if max_picks and int(max_picks) > 0:
        keep = keep[: int(max_picks)]
    return keep


def _pick_angpix(parameters):
    return warptools._native_pick_coords_angpix(parameters)


def _template_path(parameters):
    template = parameters.get("tomo_pick_warp_template")
    if not template:
        raise ValueError("WarpTools template matching requires a template (tomo_pick_warp_template)")
    resolved = Path(project_params.resolve_path(template))
    if not resolved.is_file():
        raise FileNotFoundError(f"Cannot find WarpTools template {resolved}")
    return resolved


def _template_angpix(parameters, template):
    value = float(parameters.get("tomo_pick_warp_template_angpix") or 0)
    if value > 0:
        return value
    header = mrc.readHeaderFromFile(str(template))
    value = float(header["xlen"]) / float(header.get("mx") or header["nx"])
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"Cannot read the pixel size of {template}; set the template pixel size")
    return value


def template_match_options(parameters, tomo_angpix, template, template_angpix, hand_matches=True):
    """WarpTools ts_template_match options from the tomo_pick_warp_* parameters.

    The template is given with pyp's hand; when Warp's tomogram has the opposite
    hand (``hand_matches`` False) it is flipped for Warp, unless the user flips it.
    """
    radius = float(parameters.get("tomo_pick_rad") or 0)
    if radius <= 0:
        raise ValueError("WarpTools template matching requires a positive particle radius")
    options = [
        f"--tomo_angpix {tomo_angpix:.6g}",
        f"--template_path {shlex.quote(str(template))}",
        f"--template_angpix {template_angpix:.6g}",
        f"--template_diameter {2 * radius:.6g}",
        f"--symmetry {shlex.quote(str(parameters.get('tomo_pick_warp_symmetry') or 'C1'))}",
        f"--subdivisions {int(parameters.get('tomo_pick_warp_subdivisions') or 3)}",
        f"--batch_angles {int(parameters.get('tomo_pick_warp_batch_angles') or 32)}",
        f"--npeaks {int(parameters.get('tomo_pick_warp_npeaks') or 2000)}",
        f"--max_missing_tilts {int(parameters.get('tomo_pick_warp_max_missing_tilts', 2))}",
        f"--override_suffix {MATCH_SUFFIX}",
    ]
    if bool(parameters.get("tomo_pick_warp_template_flip")) != (not hand_matches):
        options.append("--template_flip")
    if float(parameters.get("tomo_pick_warp_tilt_range") or 0) > 0:
        options.append(f"--tilt_range {float(parameters['tomo_pick_warp_tilt_range']):.6g}")
    if parameters.get("tomo_pick_warp_whiten"):
        options.append("--whiten")
    lowpass = float(parameters.get("tomo_pick_warp_lowpass") or 1.0)
    if lowpass < 1.0:
        options.append(f"--lowpass {lowpass:.6g}")
        options.append(f"--lowpass_sigma {float(parameters.get('tomo_pick_warp_lowpass_sigma') or 0.1):.6g}")
    if float(parameters.get("tomo_pick_warp_peak_distance") or 0) > 0:
        options.append(f"--peak_distance {float(parameters['tomo_pick_warp_peak_distance']):.6g}")
    return options


def _signature(options, template):
    """Identify a matching run; thresholding parameters are deliberately excluded."""
    stat = Path(template).stat()
    text = json.dumps({"options": options, "template": [str(template), stat.st_size, int(stat.st_mtime)]},
                      sort_keys=True)
    return hashlib.sha1(text.encode()).hexdigest()


def _matching_star(name):
    stars = [p for p in warptools.WARP_MATCHING_DIR.glob(f"{name}_*{MATCH_SUFFIX}.star")]
    if not stars:
        found = sorted(p.name for p in warptools.WARP_MATCHING_DIR.glob("*"))
        raise FileNotFoundError(
            f"WarpTools ts_template_match produced no {name}_*{MATCH_SUFFIX}.star "
            f"in {warptools.WARP_MATCHING_DIR} (found: {found})"
        )
    return max(stars, key=lambda p: p.stat().st_mtime)


def _correlation_volume(name):
    candidates = sorted(warptools.WARP_MATCHING_DIR.glob(f"{name}_*.mrc"))
    preferred = [p for p in candidates if "corr" in p.name.lower()]
    others = [p for p in candidates if "angle" not in p.name.lower()]
    for group in (preferred, others):
        if group:
            return group[0]
    return None


def _warp_reconstruction(name):
    candidates = list((warptools.WARP_TILTSERIES_DIR / "reconstruction").glob(f"{name}_*Apx.mrc"))
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def _centered_crop_corr(a, b):
    shape = np.minimum(a.shape, b.shape)
    crops = []
    for volume in (a, b):
        start = [(n - s) // 2 for n, s in zip(volume.shape, shape)]
        crops.append(volume[tuple(slice(o, o + s) for o, s in zip(start, shape))].astype(float).ravel())
    x, y = crops
    x, y = x - x.mean(), y - y.mean()
    denominator = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / denominator) if denominator > 0 else float("nan")


def detect_warp_frame(name, rec_path):
    """Decide how Warp's tomogram maps onto pyp's .rec by correlating the two volumes.

    Returns ``mirrored`` for ``tomo_geometry`` (True: Warp = H box, same hand;
    False: Warp = box, opposite hand). Fails when neither candidate clearly wins,
    because picks imported in the wrong frame would be silently misplaced.
    """
    warp_rec = _warp_reconstruction(name)
    if warp_rec is None:
        raise FileNotFoundError(f"WarpTools ts_reconstruct wrote no tomogram for {name}")
    if not Path(rec_path).is_file():
        raise FileNotFoundError(f"Cannot find the nextPYP tomogram {rec_path} to register Warp's frame")
    warp_volume = mrc.read(str(warp_rec))
    pyp_volume = mrc.read(str(rec_path))
    # Warp inverts contrast for template matching; pyp keeps the original contrast.
    scores = {
        mirrored: abs(_centered_crop_corr(warp_volume_to_rec_file(warp_volume, mirrored), pyp_volume))
        for mirrored in (True, False)
    }
    logger.info(
        "%s: WarpTools vs nextPYP tomogram |correlation| = %.3f (Warp = H box, same hand) "
        "vs %.3f (Warp = box, opposite hand); shapes %s vs %s",
        name, scores[True], scores[False], warp_volume.shape, pyp_volume.shape,
    )
    best = max(scores, key=scores.get)
    other = scores[not best]
    if not np.isfinite(scores[best]) or scores[best] < 0.05 or scores[best] < 1.5 * other:
        raise RuntimeError(
            f"{name}: cannot tell how the WarpTools tomogram maps onto pyp's .rec "
            f"({scores[True]:.3f} vs {scores[False]:.3f}); refusing to import picks"
        )
    logger.info("%s: using the %s Warp frame (%s hand as pyp's .rec)", name,
                "Z-mirrored" if best else "unmirrored", "same" if warp_hand_matches_rec(best) else "opposite")
    return best


def _save_score_preview(name, volume_path, output_dir, mirrored):
    from pyp.analysis import plot

    scores = warp_volume_to_rec_file(mrc.read(str(volume_path)), mirrored).astype(np.float32)
    local = Path(f"{name}_warp_scores.mrc")
    mrc.write(scores, str(local))
    bw = f"{name}_warp_scores_bw_rec.webp"
    plot.tomo_slicer_gif(str(local), bw, flipyz=True, clipping=False)
    plot.false_color(bw, str(Path(output_dir) / f"{name}_score.webp"))
    local.unlink()


def _restore_cache(cache_dir, signature):
    signature_path = cache_dir / SIGNATURE_FILE
    if not signature_path.is_file():
        return False
    try:
        if json.loads(signature_path.read_text()).get("signature") != signature:
            logger.info("WarpTools matching parameters changed; recomputing correlation volumes")
            return False
    except json.JSONDecodeError:
        return False
    files = list(cache_dir.glob("*.mrc")) + list(cache_dir.glob("*.star"))
    if not files:
        return False
    warptools.WARP_MATCHING_DIR.mkdir(parents=True, exist_ok=True)
    for path in files:
        shutil.copy2(path, warptools.WARP_MATCHING_DIR / path.name)
    logger.info("Reusing %d cached WarpTools matching files from %s", len(files), cache_dir)
    return True


def _save_cache(name, cache_dir, signature):
    cache_dir.mkdir(parents=True, exist_ok=True)
    for path in warptools.WARP_MATCHING_DIR.glob(f"{name}_*"):
        if path.is_file() and path.suffix in (".mrc", ".star"):
            shutil.copy2(path, cache_dir / path.name)
    (cache_dir / SIGNATURE_FILE).write_text(json.dumps({"signature": signature}))


def write_sparse_mrc(path, nx, ny, nz, angpix):
    """Float32 MRC with a valid header and no stored data (a sparse file of zeros)."""
    header = mrc.newHeader()
    mrc.updateHeaderDefaults(header)
    header.update(nx=nx, ny=ny, nz=nz, mode=2, mx=nx, my=ny, mz=nz,
                  xlen=nx * angpix, ylen=ny * angpix, zlen=nz * angpix,
                  amin=0, amax=0, amean=0, rms=0)
    with open(path, "wb") as handle:
        handle.write(mrc.makeHeaderData(header))
        handle.truncate(1024 + int(nx) * int(ny) * int(nz) * 4)


def _stage_placeholder_tilt_images(parameters, name):
    """Header-only tilt stack and averages so Warp metadata can be built without pixels.

    ts_template_match reads the tilt geometry and CTF from the XML and matches
    against the tomogram; it does not read the tilt images, so pyp does not need
    to rebuild the motion-corrected stack when its own tomogram is used.
    """
    from pyp.inout.metadata.core import _symlink_upstream_tilt_series_assets

    warptools._ensure_native_warp_asset_dirs()
    _symlink_upstream_tilt_series_assets(parameters, name)
    meta = warptools._load_native_tilt_series_metadata(parameters, name)
    size = warptools._native_image_size(parameters, name, meta)
    if size is None:
        raise FileNotFoundError(
            f"Cannot determine the tilt image size of {name}; enable 'Recalculate tomograms with WarpTools'"
        )
    nx, ny = (int(value) for value in size)
    tilts = np.asarray(meta.data["tlt"]).reshape(-1)
    angpix = warptools._native_alignment_angpix(parameters)
    stack = Path("mrc") / f"{name}.mrc"
    if not stack.exists():
        stack.parent.mkdir(parents=True, exist_ok=True)
        write_sparse_mrc(stack, nx, ny, len(tilts), angpix)
    averages = warptools.WARP_FRAMESERIES_DIR / "average"
    averages.mkdir(parents=True, exist_ok=True)
    for frame in warptools._frame_names_for_tilts(meta, name, len(tilts), parameters=parameters):
        write_sparse_mrc(averages / warptools._frame_average_mrc_name(frame), nx, ny, 1, angpix)


def inject_pyp_tomogram(name, rec_path, angpix, invert=True):
    """Write pyp's .rec where ts_template_match looks for a Warp reconstruction."""
    volume = rec_file_to_warp_volume(mrc.read(str(rec_path)), INJECTED_FRAME_MIRRORED)
    volume = volume.astype(np.float32)
    # Warp matches inverted (bright-density) tomograms against positive templates.
    if invert:
        volume *= -1
    volume -= volume.mean()
    std = volume.std()
    if std > 0:
        volume /= std
    folder = warptools.WARP_TILTSERIES_DIR / "reconstruction"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}_{angpix:.2f}Apx.mrc"
    mrc.write(volume, str(path), mrc.voxel_size_header(volume.shape, angpix))
    logger.info("%s: using the nextPYP tomogram %s for WarpTools matching (shape %s)",
                name, rec_path, volume.shape)
    return path


def _build_series_workspace(parameters, name):
    """Native IMOD alignment + CTF -> Warp settings, tomostar and XML for one series."""
    preprocess_root = warptools._find_native_preprocess_root(parameters)
    if preprocess_root is None:
        raise FileNotFoundError(
            "WarpTools template matching needs native Pre-processing metadata (pkl/ and mrc/) upstream"
        )
    warptools._merge_preprocess_parameters(parameters, preprocess_root)
    if warptools.generate_native_warp_assets_for_series(parameters, name) is None:
        raise FileNotFoundError(f"Cannot generate Warp tilt-series assets for {name}")
    (warptools.WARP_TILTSERIES_DIR / "processed_items.json").write_text(
        json.dumps([warptools._load_native_warp_series_processed_item(name)], indent=2)
    )
    tomo_dimensions = warptools._native_tomo_dimensions(parameters, [name])
    parameters["mcore_warp_tomo_dimensions"] = tomo_dimensions
    warptools.create_settings(parameters, tomo_dimensions=tomo_dimensions)
    warptools._ensure_native_warp_tiltseries_xml(parameters)
    warptools._sync_native_warp_sampling(parameters, [name])
    # Pre-processing XF can be slightly non-orthogonal: snap like MissAlign does.
    warptools._stage_native_imod_alignments(parameters, require_rigid=False)
    warptools._import_native_alignments_to_warp(parameters)
    warptools._maybe_set_warp_defocus_hand_for_export(parameters)
    warptools._inject_native_ctf_for_warp_export(parameters, center_plane_fallback=True)


def run_warp_template_match(name, parameters, current_path):
    """Pick one tilt-series with WarpTools.

    Returns ``(box, scores, angles)``: box/spk XYZ in binned tomogram voxels
    (x, y, thickness), scores, and RELION Eulers in pyp's .rec file frame (the
    frame pytom normals use), or None when Warp wrote no angles.
    """
    template = _template_path(parameters)
    rec_path = Path(f"{name}.rec").resolve()
    output_dir = Path.cwd()
    cache_dir = Path(current_path) / WORKSPACE / name
    workspace = output_dir / WORKSPACE
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True)

    reconstruct = bool(parameters.get("tomo_pick_warp_reconstruct"))
    if not rec_path.is_file():
        raise FileNotFoundError(f"Cannot find the nextPYP tomogram {rec_path}")
    if reconstruct:
        # Warp averages are sections of pyp's motion-corrected tilt stack. Pre-processing
        # does not keep it, so tomo_swarm rebuilds it in scratch for this option.
        stack = output_dir / f"{name}.mrc"
        if stack.is_file():
            (workspace / "mrc").mkdir()
            os.symlink(stack, workspace / "mrc" / f"{name}.mrc")
        elif project_params.find_in_data_ancestors(parameters.get("data_parent"), "mrc", f"{name}.mrc") is None:
            raise FileNotFoundError(
                f"Cannot find the motion-corrected tilt stack {name}.mrc in the working directory or upstream blocks"
            )

    # The native->Warp helpers update parameters and read the imagelist.
    params = dict(parameters)
    params[warptools.WARP_IMAGELIST_OVERRIDE] = [name]
    os.chdir(workspace)
    try:
        if not reconstruct:
            _stage_placeholder_tilt_images(params, name)
        _build_series_workspace(params, name)
        meta = warptools._load_native_tilt_series_metadata(params, name)
        tomo_dimensions = np.asarray(meta.data["tomo"], dtype=float).reshape(-1)[:3]
        pick_angpix = _pick_angpix(params)

        # Warp inverts contrast for matching; skip that if pyp already inverted the data
        if reconstruct:
            warptools.ts_reconstruct(params, angpix=pick_angpix, checked=True,
                                     dont_invert=bool(params.get("data_invert")))
            mirrored = detect_warp_frame(name, rec_path)
        else:
            inject_pyp_tomogram(name, rec_path, pick_angpix, invert=not params.get("data_invert"))
            mirrored = INJECTED_FRAME_MIRRORED

        template_angpix = _template_angpix(params, template)
        options = template_match_options(params, pick_angpix, template, template_angpix,
                                         hand_matches=warp_hand_matches_rec(mirrored))
        signature = _signature(options + [f"reconstruct={reconstruct}"], template)
        reuse = bool(params.get("tomo_pick_warp_use_existing_scores")) and _restore_cache(cache_dir, signature)
        if reuse:
            options.append("--reuse_results")
        warptools.ts_template_match(params, options=" ".join(options), checked=True)
        _save_cache(name, cache_dir, signature)

        star = _matching_star(name)
        columns, rows = read_warp_matching_star(star)
        if not rows:
            logger.warning("%s: WarpTools found no peaks", name)
            return np.empty((0, 3)), np.empty(0), None
        table = {column: index for index, column in enumerate(columns)}
        coord_columns = [f"rlnCoordinate{axis}" for axis in "XYZ"]
        missing = [c for c in coord_columns if c not in table]
        if missing:
            raise ValueError(f"{star} lacks coordinate columns {missing} (columns: {columns})")
        score_column = next((c for c in SCORE_COLUMNS if c in table), None)
        if score_column is None:
            raise ValueError(f"{star} has no score column (columns: {columns})")

        values = np.array([[float(row[table[c]]) for c in coord_columns] for row in rows])
        scores = np.array([float(row[table[score_column]]) for row in rows])
        normalized = warp_matching_coords_are_normalized(values)
        logger.info("%s: %d WarpTools peaks, coordinates %s", name, len(rows),
                    "normalized" if normalized else f"in {pick_angpix:g} A pixels")
        warp_dimensions, warp_pixel = warp_coordinate_grid(warptools.WARP_EXPORT_SETTINGS)
        box = warp_matching_to_native_pick(
            values, warp_dimensions, warp_pixel, tomo_dimensions, pick_angpix,
            coords_angpix=None if normalized else pick_angpix, mirrored=mirrored,
        )

        angle_columns = [f"rlnAngle{axis}" for axis in ("Rot", "Tilt", "Psi")]
        angles = None
        if all(c in table for c in angle_columns):
            angles = warp_matching_to_rec_file_angles(
                np.array([[float(row[table[c]]) for c in angle_columns] for row in rows]),
                mirrored=mirrored,
            )

        inside = np.all((box >= 0) & (box < tomo_dimensions), axis=1)
        if not inside.all():
            logger.warning("%s: dropping %d WarpTools picks outside the tomogram", name, int((~inside).sum()))
        keep = select_picks(np.where(inside, scores, -np.inf),
                            params.get("tomo_pick_warp_threshold", 3.0),
                            params.get("tomo_pick_warp_max_picks", 0))
        logger.info(
            "%s: kept %d of %d WarpTools picks with score >= %g (score range %.3g to %.3g)",
            name, len(keep), len(rows), float(params.get("tomo_pick_warp_threshold", 3.0)),
            float(np.min(scores)), float(np.max(scores)),
        )

        volume = _correlation_volume(name)
        if volume is not None:
            try:
                _save_score_preview(name, volume, output_dir, mirrored)
            except Exception:
                logger.exception("Could not render the WarpTools score preview for %s", name)

        return box[keep], scores[keep], None if angles is None else angles[keep]
    finally:
        os.chdir(output_dir)
