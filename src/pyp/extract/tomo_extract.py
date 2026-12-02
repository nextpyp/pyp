"""Dedicated tomography sub-volume and particle-stack extraction jobs."""

from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import re
import random
import shutil
import tempfile
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np

from pyp.inout.image.extract_gallery import (
    delete_gallery_list,
    write_subvol_gallery,
    write_tomo_stack_gallery,
)
from pyp.inout.metadata.core import (
    _find_picking_volumes_file,
    _merge_project_params,
    _symlink_upstream_tilt_series_assets,
    _upstream_particle_export_root,
)
from pyp.refine.relion.relion5 import extract_micrograph_name_from_argv, link_relion_tomo_movies
from pyp.system import project_params
from pyp.system.logging import logger

SUBVOL_BLOCKS = {"tomo-subvol-extract", "tomo_subvol_extract"}
STACK_BLOCKS = {"tomo-stack-extract", "tomo_stack_extract"}
CSP_FIRST_ITER_BLOCKS = {
    "tomo-initial-reconstruct",
    "tomo-initial-refinement",
    "tomo-reference-refinement",
}
SHIM_SUBVOL_FMTS = {"3DAVG", "eman"}

# Initial particle orientation(s) lives on the picking block, not on extraction.
# Keys are the saved parameter names for mode, segmentation path, vector normals,
# in-plane randomization, and the radius that gates in-plane randomization.
_ORIENTATION_SOURCES = {
    "tomo-particles-eval": {
        "mode": "detect_nn3d_normals",
        "segmentation": "detect_nn3d_segmentation_path",
        "vector": "detect_nn3d_use_vector_normals",
        "in_plane": "detect_nn3d_rand",
        "radius": ("detect_nn3d_rad",),
    },
    "tomo-milo": {
        "mode": "detect_milo_normals",
        "segmentation": "detect_milo_segmentation_path",
        "vector": "detect_milo_use_vector_normals",
        "in_plane": "detect_milo_rand",
        # MiLo has no radius next to the orientation option.
        "radius": ("particle_rad", "tomo_spk_rad", "tomo_pick_rad"),
    },
    "tomo-picking": {
        "mode": "tomo_pick_normals",
        "segmentation": "tomo_pick_segmentation_path",
        "vector": "tomo_pick_use_vector_normals",
        "in_plane": "tomo_pick_rand",
        "radius": ("tomo_pick_rad",),
    },
    "tomo-picking-closed": {
        "mode": "tomo_srf_normals",
        "segmentation": "tomo_srf_segmentation_path",
        "vector": "tomo_srf_use_vector_normals",
        "in_plane": "tomo_srf_detect_rand",
        "radius": ("tomo_srf_detect_rad", "tomo_vir_detect_rad"),
        "default_mode": "virion",
    },
    "tomo-fulltilt-eval": {
        "mode": "detect_fulltilt_normals",
        "segmentation": "detect_fulltilt_segmentation_path",
        "vector": "detect_fulltilt_use_vector_normals",
        "in_plane": "detect_fulltilt_rand",
        "radius": ("detect_fulltilt_rad", "tomo_pick_rad", "tomo_spk_rad"),
    },
    "tomo-easymode-eval": {
        "mode": "detect_easymode_normals",
        "segmentation": "detect_easymode_segmentation_path",
        "vector": "detect_easymode_use_vector_normals",
        "in_plane": "detect_easymode_rand",
        "radius": ("detect_easymode_rad", "tomo_pick_rad", "tomo_spk_rad"),
    },
}


class InitialOrientation(NamedTuple):
    """Orientation settings taken from a picking ancestor."""

    block: str
    mode: str
    segmentation_path: str
    use_vector_normals: bool
    in_plane: bool
    radius: float


def _normalize_block_id(block):
    return (block or "").replace("_", "-")


def _orientation_spec(block):
    return _ORIENTATION_SOURCES.get(block)


def is_particle_picker(block):
    """True when this block defines a new TOMO particle population."""
    block = _normalize_block_id(block)
    return block in _ORIENTATION_SOURCES or block == "tomo-picking-open"


def virion_coordinates_use_radial(policy) -> bool:
    """Whether a particle that has a virion center keeps that radial orientation.

    Only Particle picking (closed surfaces) can replace it. Parallel to the
    z-axis and random do. Segmentation still starts from the radial orientation
    and overwrites it afterwards.
    """
    if policy is None or policy.block != "tomo-picking-closed":
        return True
    return policy.mode not in ("none", "random")


def _positive_radius(parameters, keys):
    for key in keys:
        try:
            value = float(parameters.get(key) or 0)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return 0.0


def _iter_parent_parameter_sets(parameters, max_depth=8):
    """Yield parameter dicts from data_parent upward, skipping this block."""
    seen = set()
    queue = list(project_params.resolve_path_list(parameters.get("data_parent") or ""))
    depth = 0
    while queue and depth < max_depth:
        next_queue = []
        for root in queue:
            if not root or root in seen:
                continue
            seen.add(root)
            parent_params = project_params.load_parameters(root)
            if not parent_params or parent_params == 0:
                continue
            yield parent_params
            for nxt in project_params.resolve_path_list(parent_params.get("data_parent") or ""):
                if nxt not in seen:
                    next_queue.append(nxt)
        queue = next_queue
        depth += 1


def initial_orientation_for_block(parameters) -> Optional[InitialOrientation]:
    """Read orientation settings from a picking block's own parameters."""
    block = _normalize_block_id(parameters.get("micromon_block"))
    if block == "tomo-picking-open":
        # The surface producer supplies normals; this option only controls spin.
        return InitialOrientation(
            block, "provided", "", False, bool(parameters.get("tomo_srf_detect_rand")),
            _positive_radius(parameters, ("tomo_srf_detect_rad", "tomo_vir_detect_rad")),
        )
    spec = _orientation_spec(block)
    if spec is None:
        return None
    default_mode = spec.get("default_mode", "none")
    mode = parameters.get(spec["mode"]) or default_mode
    if mode not in ("none", "random", "surface", "virion"):
        mode = default_mode
    segmentation_path = str(parameters.get(spec["segmentation"]) or "")
    if mode == "surface":
        # the segmentation block, its mrc/ folder, or auto (set upstream) all name the *_seg.rec folder
        try:
            segmentation_path = project_params.resolve_segmentation_folder(parameters, spec["segmentation"])
        except ValueError:
            pass  # reported where the segmentations are read
    return InitialOrientation(
        block=block,
        mode=mode,
        segmentation_path=segmentation_path,
        use_vector_normals=bool(parameters.get(spec["vector"])),
        in_plane=bool(parameters.get(spec["in_plane"])),
        radius=_positive_radius(parameters, spec["radius"]),
    )


def resolve_initial_orientation(parameters) -> Optional[InitialOrientation]:
    """Read Initial particle orientation(s) from the nearest picking ancestor.

    Returns None when no picking block is in the data_parent chain. Callers
    then keep the legacy spike-randomization path.
    """
    for parent in _iter_parent_parameter_sets(parameters):
        block = _normalize_block_id(parent.get("micromon_block"))
        if block in ("tomo-merge-particles", "tomo-picking-open"):
            # These producers supply per-particle orientations. Do not replace
            # them with one older picker's policy, especially across imports.
            return InitialOrientation(block, "provided", "", False, False, 0.)
        policy = initial_orientation_for_block(parent)
        if policy is not None:
            return policy
    return None


def _fulltilt_radius(parameters):
    """Particle radius for Fulltilt, which copies detect_fulltilt_rad onto the pick/spike keys."""
    for key in ("detect_fulltilt_rad", "detect_easymode_rad", "tomo_pick_rad", "tomo_spk_rad"):
        try:
            value = float(parameters.get(key) or 0)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return 0.0


def _legacy_random_out_of_plane(parameters):
    """Out-of-plane randomization used when extraction is not fed by a picking block."""
    # Fulltilt has its own orientation option. tomo_spk_rand is not on that block,
    # but launch copies the radius onto tomo_spk_rad, so the legacy clause must not win.
    if parameters.get("micromon_block") == "tomo-fulltilt-eval":
        return (
            _fulltilt_radius(parameters) > 0
            and parameters.get("detect_fulltilt_normals") == "random"
        )
    if parameters.get("micromon_block") == "tomo-easymode-eval":
        return (
            _fulltilt_radius(parameters) > 0
            and parameters.get("detect_easymode_normals") == "random"
        )
    return parameters["tomo_spk_rad"] > 0 and parameters["tomo_spk_rand"] or parameters["tomo_pick_rad"] > 0 and (
        parameters.get("micromon_block") == "tomo-particles-eval"
        and parameters.get("detect_nn3d_normals") == "random"
        or parameters.get("micromon_block") != "tomo-particles-eval"
        and parameters.get("tomo_pick_normals") == "random"
    )


def uses_random_out_of_plane(parameters, policy=None):
    """Whether normX/normZ should be drawn at random.

    A resolved picking orientation wins over the legacy tomo_spk_rand clause.
    """
    if policy is None:
        policy = initial_orientation_for_block(parameters)
    if is_subvol_extract_block(parameters):
        if policy is None:
            policy = resolve_initial_orientation(parameters)
    if policy is not None:
        if parameters.get("micromon_block") == "tomo-fulltilt-eval":
            return policy.mode == "random" and _fulltilt_radius(parameters) > 0
        return policy.mode == "random"
    return _legacy_random_out_of_plane(parameters)


def is_subvol_extract_block(parameters):
    return parameters.get("micromon_block") in SUBVOL_BLOCKS


def is_stack_extract_block(parameters):
    return parameters.get("micromon_block") in STACK_BLOCKS


def is_csp_first_iter_block(parameters):
    """Calculate reconstruction, Ab-initio, and Reference-based first-iter CSP."""
    return parameters.get("micromon_block") in CSP_FIRST_ITER_BLOCKS


def should_launch_warp_export(parameters):
    """True when stack extract should run Warp ts_export_particles instead of per-series jobs."""
    from pyp.postprocess.warptools import extract_particle_export_method

    return is_stack_extract_block(parameters) and extract_particle_export_method(parameters) == "warp"


def is_tomo_extract_block(parameters):
    return is_subvol_extract_block(parameters) or is_stack_extract_block(parameters)


def apply_extract_reconstruction_settings(parameters):
    """Copy tomo_ext_* onto tomo_rec_* so IMOD tilt matches the old picking extract path."""
    if parameters.get("tomo_ext_default"):
        return parameters
    for key in list(parameters.keys()):
        rec_key = key.replace("tomo_ext_", "tomo_rec_", 1) if key.startswith("tomo_ext_") else None
        if rec_key and rec_key in parameters:
            parameters[rec_key] = parameters[key]
    return parameters


def tilt_series_xy(metadata, name=None):
    """Unbinned aligned tilt-series size, same source as picking / joint extract."""
    if metadata is not None and "global_ctf" in getattr(metadata, "data", {}):
        ctf = metadata.data["global_ctf"].to_numpy().astype(int)
        if ctf.ndim == 1 and ctf.size > 7:
            x, y = int(ctf[6]), int(ctf[7])
            if x > 0 and y > 0:
                return x, y
        if ctf.ndim == 2 and ctf.shape[0] > 7:
            x, y = int(ctf[6, 0]), int(ctf[7, 0])
            if x > 0 and y > 0:
                return x, y
    if name and os.path.exists(f"{name}.ali"):
        from pyp.inout.image.core import get_image_dimensions

        x, y, _ = get_image_dimensions(f"{name}.ali")
        return int(x), int(y)
    raise Exception(f"Cannot determine unbinned tilt-series size for {name or 'tilt-series'}")


def _find_upstream_mrc(parameters, picking_root, name):
    """Locate the unbinned tilt-series MRC (movie_no_frames data lives here)."""
    candidates = []
    roots = [picking_root]
    roots.extend(project_params.iter_data_ancestor_roots(parameters.get("data_parent") or ""))
    for root in roots:
        if not root:
            continue
        candidates.extend(
            (
                os.path.join(root, "raw", f"{name}.mrc"),
                os.path.join(root, "mrc", f"{name}.mrc"),
                os.path.join(root, f"{name}.mrc"),
            )
        )
    data_path = str(parameters.get("data_path") or "")
    if "*" in data_path:
        for path in glob.glob(data_path):
            if Path(path).stem == name:
                candidates.append(path)
    elif data_path:
        candidates.append(data_path)
    for found in (
        project_params.find_in_data_ancestors(parameters.get("data_parent"), "raw", f"{name}.mrc"),
        project_params.find_in_data_ancestors(parameters.get("data_parent"), "mrc", f"{name}.mrc"),
    ):
        if found:
            candidates.append(found)
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def _ensure_local_mrc(name, parameters, picking_root):
    dest = f"{name}.mrc"
    if os.path.exists(dest):
        return dest
    src = _find_upstream_mrc(parameters, picking_root, name)
    if not src:
        return None
    from pyp.utils import symlink_relative

    symlink_relative(str(Path(src).resolve()), dest)
    return dest


def _copy_raw_frames(parameters, picking_root, frame_list):
    copied = []
    roots = [picking_root]
    roots.extend(project_params.iter_data_ancestor_roots(parameters.get("data_parent") or ""))
    for fname in frame_list:
        if not fname:
            continue
        dest = os.path.basename(fname)
        if os.path.exists(dest):
            copied.append(dest)
            continue
        src = None
        for root in roots:
            for candidate in (
                os.path.join(root, "raw", dest),
                os.path.join(root, dest),
                os.path.join(root, "raw", fname),
            ):
                if os.path.exists(candidate):
                    src = candidate
                    break
            if src:
                break
        if src is None:
            src = project_params.find_in_data_ancestors(
                parameters.get("data_parent"), "raw", dest
            )
        if src and os.path.exists(src):
            shutil.copy2(src, dest)
            copied.append(dest)
        else:
            logger.warning("Missing raw frame %s", dest)
    return copied


def ensure_unbinned_ali(name, parameters, x, y, picking_root):
    """Rebuild {name}.ali the same way picking / joint extract does.

    Persisted preprocess output is usually mrc/{name}_bin.ali. extract_spk_direct
    reconstructs from the unbinned aligned tilt-series, so a binned stack here
    produces volumes at the wrong scale and SHIFT.

    When preprocessing saved the unbinned frame averages (mrc/{name}.mrc) and the
    tilt-series alignment ({name}.xf), apply that alignment only. Do not rebuild
    the averages from raw movies and per-frame shifts.
    """
    from pyp.inout.image.core import generate_aligned_tiltseries, get_image_dimensions

    ali = f"{name}.ali"
    if os.path.exists(ali):
        try:
            ax, ay, _ = get_image_dimensions(ali)
            if int(ax) == int(x) and int(ay) == int(y):
                return ali
            logger.warning(
                "Existing %s is %s x %s, expected unbinned %s x %s; regenerating",
                ali,
                ax,
                ay,
                x,
                y,
            )
        except Exception:
            logger.warning("Could not read %s; regenerating unbinned aligned tilt-series", ali)

    _ensure_local_mrc(name, parameters, picking_root)

    saved_average = os.path.exists(f"{name}.mrc") and os.path.exists(f"{name}.xf")
    frame_list = []
    if (
        not saved_average
        and os.path.exists("frame_list.txt")
        and not parameters.get("movie_no_frames")
    ):
        frame_list = [line.strip() for line in open("frame_list.txt") if line.strip()]
    if saved_average:
        logger.info(
            "Using saved frame averages %s.mrc; not recomputing them from frame shifts",
            name,
        )
    if frame_list:
        from pyp import preprocess
        import pyp.inout.image as imageio

        copied = _copy_raw_frames(parameters, picking_root, frame_list)
        if not copied:
            raise Exception(f"No raw frames found to rebuild unbinned {name}.ali")
        first = copied[0]
        dims = get_image_dimensions(first)
        preprocess.regenerate_average_quick(
            name,
            parameters,
            dims,
            copied,
            make_square=False,
            project_dir=picking_root,
        )
        if parameters.get("tomo_ali_format"):
            squarex = int(math.ceil(x / 512.0) * 512)
            squarey = int(math.ceil(y / 512.0) * 512)
        else:
            squarex, squarey = x, y
        square = max(squarex, squarey)
        aligned_tilts = [Path(frame).stem + ".avg" for frame in copied]
        imageio.tiltseries_to_squares(
            name, parameters, aligned_tilts, len(aligned_tilts), square, binning=1
        )
        generate_aligned_tiltseries(name, parameters, x, y)
    elif os.path.exists(f"{name}.mrc") and os.path.exists(f"{name}.xf"):
        import pyp.inout.image as imageio

        z = get_image_dimensions(f"{name}.mrc")[2]
        if parameters.get("tomo_ali_format"):
            square = max(
                int(math.ceil(x / 512.0) * 512),
                int(math.ceil(y / 512.0) * 512),
            )
        else:
            square = max(x, y)
        imageio.tiltseries_to_squares(name, parameters, [], z, square, binning=1)
        generate_aligned_tiltseries(name, parameters, x, y)
    else:
        raise Exception(
            f"Cannot rebuild unbinned {name}.ali (need raw frames or {name}.mrc + {name}.xf)"
        )
    if not os.path.exists(ali):
        raise Exception(f"Failed to generate unbinned aligned tilt-series {ali}")
    return ali


def tilt_series_names(parameters):
    data_set = parameters.get("data_set") or ""
    for candidate in (f"{data_set}.films", f"{data_set}.micrographs", "micrographs"):
        path = Path(candidate)
        if path.is_file():
            names = [line.strip() for line in path.read_text().splitlines() if line.strip()]
            if names:
                return names
    found = project_params.find_in_data_ancestors(
        parameters.get("data_parent"), f"{data_set}.films"
    )
    if found and Path(found).exists():
        return [line.strip() for line in Path(found).read_text().splitlines() if line.strip()]
    return []


def prepare_extract_launch(parameters):
    """Clear the gallery sample so a user re-run draws a new six."""
    _reject_relion_native_stack(parameters)
    delete_gallery_list()
    Path("webp").mkdir(exist_ok=True)
    Path("log").mkdir(exist_ok=True)
    Path("swarm").mkdir(exist_ok=True)
    names = tilt_series_names(parameters)
    if not names:
        raise Exception("No tilt-series found for tomography extraction")
    if is_stack_extract_block(parameters):
        from pyp.refine.relion import relion5

        direct_warp = (should_launch_warp_export(parameters)
                       and relion5._tomo_particle_optimisation_set(parameters) is not None)
        if not direct_warp:
            _stage_refined_parfile_for_extract(parameters)
    return names


def _reject_relion_native_stack(parameters):
    """Stop the unsupported RELION-to-native observation conversion before staging."""
    if not is_stack_extract_block(parameters) or should_launch_warp_export(parameters):
        return
    from pyp.inout.metadata.core import _latest_refined_parfile_in
    from pyp.refine.relion import relion5

    for root in relion5._tomo_data_ancestors(parameters):
        parent = relion5._load_block_parameters(root) or {}
        block = parent.get("micromon_block", "")
        if is_particle_picker(block):
            return
        if _normalize_block_id(block) in CSP_FIRST_ITER_BLOCKS:
            if _latest_refined_parfile_in(str(root)) is None:
                raise FileNotFoundError(f"No completed native CSP particle producer in {root}")
            return
        family = (relion5._relion_ref_family_for_block(block)
                  or relion5._relion_ref_family_from_dirname(root.name))
        owned_relion = any(
            relion5._owned_tomo_outputs(root, f"relion/{name}/*/run*_optimisation_set.star")
            for name in relion5._RELION_OPT_SET_FAMILIES
        )
        select = root / "relion/Select3D/optimisation_set.star"
        if (family in relion5._RELION_OPT_SET_FAMILIES
                or block in relion5.CLASS3D_SELECT_BLOCKS
                or owned_relion
                or (select.is_file() and root in select.resolve().parents)):
            raise ValueError(
                "TOMO RELION-origin particles cannot be re-extracted with the native "
                "Particle Stack Extraction backend. Use the supported Warp export "
                "or connect a native CSP producer to a new extraction block."
            )
        if (block not in STACK_BLOCKS
                and _latest_refined_parfile_in(str(root)) is not None):
            return


def _star_column(frame, name):
    """Relion labels with or without the leading underscore."""
    bare = name[1:] if name.startswith("_") else name
    underscored = name if name.startswith("_") else f"_{name}"
    if underscored in frame.columns:
        return underscored
    if bare in frame.columns:
        return bare
    return None


def _series_key(value):
    name = Path(str(value)).name
    for suffix in (".mrcs", ".mrc", ".st", ".eer", ".tif", ".tiff"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _optics_angpix(tables):
    optics = tables.get("data_optics")
    if optics is None or getattr(optics, "empty", True):
        return None
    for column in ("_rlnImagePixelSize", "_rlnMicrographPixelSize", "_rlnMicrographOriginalPixelSize"):
        found = _star_column(optics, column)
        if found is None:
            continue
        try:
            return float(optics.iloc[0][found])
        except (TypeError, ValueError):
            continue
    return None


def _recenter_enabled(parameters):
    value = parameters.get("extract_recenter", True)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _recenter_particle_table(particles, parameters, angpix):
    """Fold refined origins into coordinates when re-centering is on."""
    if not _recenter_enabled(parameters) or not angpix:
        return particles
    particles = particles.copy()
    for axis, coord, centered in (
        ("X", "_rlnCoordinateX", "_rlnCenteredCoordinateXAngst"),
        ("Y", "_rlnCoordinateY", "_rlnCenteredCoordinateYAngst"),
        ("Z", "_rlnCoordinateZ", "_rlnCenteredCoordinateZAngst"),
    ):
        origin = _star_column(particles, f"_rlnOrigin{axis}Angst")
        if origin is None:
            continue
        shift = particles[origin].astype(float)
        coord_col = _star_column(particles, coord)
        centered_col = _star_column(particles, centered)
        if coord_col is not None:
            particles[coord_col] = particles[coord_col].astype(float) + shift / angpix
        elif centered_col is not None:
            particles[centered_col] = particles[centered_col].astype(float) + shift
        particles[origin] = 0.0
    return particles


def _positions_unbinned(particles, angpix):
    angpix = angpix or 1.0
    coord_x = _star_column(particles, "_rlnCoordinateX")
    coord_y = _star_column(particles, "_rlnCoordinateY")
    if coord_x is not None and coord_y is not None:
        x = particles[coord_x].astype(float).to_numpy()
        y = particles[coord_y].astype(float).to_numpy()
        coord_z = _star_column(particles, "_rlnCoordinateZ")
        if coord_z is not None:
            z = particles[coord_z].astype(float).to_numpy()
        else:
            z = np.zeros(len(particles))
        return x, y, z
    x = y = z = np.zeros(len(particles))
    for axis, column, dest in (
        (0, "_rlnCenteredCoordinateXAngst", "x"),
        (1, "_rlnCenteredCoordinateYAngst", "y"),
        (2, "_rlnCenteredCoordinateZAngst", "z"),
    ):
        found = _star_column(particles, column)
        if found is None:
            continue
        values = particles[found].astype(float).to_numpy() / angpix
        if dest == "x":
            x = values
        elif dest == "y":
            y = values
        else:
            z = values
    return x, y, z


def _origin_shifts(particles, angpix):
    angpix = angpix or 1.0
    shifts = []
    for axis in ("X", "Y", "Z"):
        column = _star_column(particles, f"_rlnOrigin{axis}Angst")
        if column is not None:
            shifts.append(particles[column].astype(float).to_numpy())
        else:
            shifts.append(np.zeros(len(particles)))
    return shifts


def _angle_column(particles, name):
    column = _star_column(particles, f"_rln{name}")
    if column is None:
        return np.zeros(len(particles))
    return particles[column].astype(float).to_numpy()


def _write_series_cistem_from_relion(group, dest_par, dest_ext, angpix, parameters):
    from pyp.inout.metadata import cistem_star_file

    count = len(group)
    pardata = np.zeros((count, len(cistem_star_file.Parameters.HEADERS)), dtype=np.float64)
    pardata[:, 0] = np.arange(1, count + 1)
    pardata[:, 10] = 1
    pardata[:, 11] = 100
    pardata[:, 15] = angpix or 1.0
    pardata[:, 26] = np.arange(1, count + 1)

    xs, ys, zs = _positions_unbinned(group, angpix)
    extra = []
    for axis, key in (("x", "extract_recenter_x"), ("y", "extract_recenter_y"), ("z", "extract_recenter_z")):
        raw = parameters.get(key)
        try:
            extra.append(float(raw or 0))
        except (TypeError, ValueError):
            extra.append(0.0)
    xs = xs + extra[0]
    ys = ys + extra[1]
    zs = zs + extra[2]
    if _recenter_enabled(parameters):
        sx = sy = sz = np.zeros(len(group))
    else:
        sx, sy, sz = _origin_shifts(group, angpix)
    psi = _angle_column(group, "AnglePsi")
    theta = _angle_column(group, "AngleTilt")
    phi = _angle_column(group, "AngleRot")
    pardata[:, 1] = psi
    pardata[:, 2] = theta
    pardata[:, 3] = phi
    pardata[:, 4] = sx
    pardata[:, 5] = sy
    pardata[:, 23] = xs
    pardata[:, 24] = ys
    par = cistem_star_file.Parameters()
    par.set_data(pardata)
    particles = {}
    for index in range(len(group)):
        particle_index = index + 1
        particles[particle_index] = cistem_star_file.Particle(
            particle_index,
            float(sx[index]),
            float(sy[index]),
            float(sz[index]),
            float(psi[index]),
            float(theta[index]),
            float(phi[index]),
            float(xs[index]),
            float(ys[index]),
            float(zs[index]),
            0.0,
            100.0,
        )
    extended = cistem_star_file.ExtendedParameters()
    extended.set_data(particles, {})
    par._extended = extended
    par.to_binary(str(dest_par), extended_output=str(dest_ext))


def _relion_star_nearer_than_parfile(parameters):
    """Particle STAR from the nearest Relion block that is closer than a CSP parfile."""
    from pyp.inout.metadata.core import _latest_refined_parfile_in
    from pyp.refine.relion import relion5

    patterns = (
        "relion/Select3D/particles.star",
        "relion/CtfRefine/job001/particles_ctf_refine.star",
        "relion/CtfRefine/*/particles_ctf_refine.star",
        "relion/Refine3D/job001/run_data.star",
        "relion/Refine3D/*/run_data.star",
        "relion/Class3D/job001/run_data.star",
        "relion/Class3D/job001/run_it*_data.star",
        "relion/Class3D/*/run_it*_data.star",
    )
    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent") or ""):
        root = Path(root)
        if root.resolve() == Path.cwd().resolve():
            continue
        if is_particle_picker((project_params.load_parameters(root) or {}).get("micromon_block")):
            return None
        if _latest_refined_parfile_in(str(root)) is not None:
            return None
        found = []
        for pattern in patterns:
            found.extend(
                Path(path)
                for path in glob.glob(str(root / pattern))
                if relion5._star_particle_count(path) > 0
            )
        if not found:
            continue
        iterations = [path for path in found if "run_it" in path.name and path.name.endswith("_data.star")]
        if iterations and all("Class3D" in path.as_posix() for path in found):
            return max(iterations, key=relion5._class3d_iteration_from_name)
        select = [path for path in found if "Select3D" in path.as_posix()]
        if select:
            return select[-1]
        return found[-1]
    return None


def stage_relion_parent_parfile(parameters):
    """Turn a nearer Relion particle STAR into the bz2 parfile stack extract already reads."""
    star = _relion_star_nearer_than_parfile(parameters)
    if star is None:
        return None
    from pyp.inout.metadata import frealign_parfile, pyp_metadata

    tables = pyp_metadata.parse_star_tables(str(star))
    particles = tables.get("data_particles")
    if particles is None or getattr(particles, "empty", True):
        particles = tables.get("data_images")
    tomo_name = None if particles is None else _star_column(particles, "_rlnTomoName")
    if particles is None or particles.empty or tomo_name is None:
        logger.warning("Relion STAR %s has no tomography particles to re-extract", star)
        return None
    angpix = _optics_angpix(tables) or float(parameters.get("scope_pixel") or 0) or 1.0
    particles = _recenter_particle_table(particles, parameters, angpix)
    tomo_name = _star_column(particles, "_rlnTomoName")
    data_set = parameters.get("data_set") or "extract"
    maps_dir = Path("frealign") / "maps"
    parfile_dir = maps_dir / f"{data_set}_r01_01"
    if parfile_dir.exists():
        shutil.rmtree(parfile_dir)
    parfile_dir.mkdir(parents=True, exist_ok=True)
    wrote = 0
    for series, group in particles.groupby(particles[tomo_name].map(_series_key)):
        if not series or group.empty:
            continue
        _write_series_cistem_from_relion(
            group,
            parfile_dir / f"{series}_r01.cistem",
            parfile_dir / f"{series}_r01_extended.cistem",
            angpix,
            parameters,
        )
        wrote += 1
    if wrote == 0:
        shutil.rmtree(parfile_dir, ignore_errors=True)
        return None
    archive = maps_dir / f"{data_set}_r01_01.bz2"
    threads = int(parameters.get("slurm_tasks") or 1)
    cwd = os.getcwd()
    os.chdir(maps_dir)
    try:
        frealign_parfile.Parameters.compress_parameter_file(
            parfile_dir.name, archive.name, threads=threads
        )
    finally:
        os.chdir(cwd)
    if not archive.is_file():
        raise FileNotFoundError(f"Failed to compress Relion poses to {archive}")
    logger.info("Wrote Relion re-extract alignments for %s tilt-series from %s", wrote, star)
    return str(archive.resolve())


def _stage_refined_parfile_for_extract(parameters):
    """Decompress the parent refinement parfile once so split jobs can read per-series cistem."""
    from pyp.inout.metadata.core import (
        _stage_refinement_parfile,
        find_upstream_refinement_parfile,
    )

    relion_par = stage_relion_parent_parfile(parameters)
    if relion_par:
        staged = _stage_refinement_parfile(relion_par, parameters)
        logger.info("Staged Relion poses for stack extract: %s", staged)
        return staged

    par = find_upstream_refinement_parfile(parameters)
    if not par:
        return None
    staged = _stage_refinement_parfile(par, parameters)
    logger.info("Staged refined alignments for stack extract: %s", staged)
    return staged


def _staged_refined_series_parfiles(parameters, name, project_path="."):
    """Per-series cistem files that _stage_refined_parfile_for_extract unpacked into this block."""
    from pyp.inout.metadata.core import find_upstream_refinement_parfile

    par = find_upstream_refinement_parfile(parameters)
    if not par:
        return None, None
    staged_name = Path(par).name
    if staged_name.endswith(".bz2"):
        staged_name = staged_name[: -len(".bz2")]
    staged = Path(project_path) / "frealign" / "maps" / staged_name
    cistem = staged / f"{name}_r01.cistem"
    extended = staged / f"{name}_r01_extended.cistem"
    if cistem.is_file() and extended.is_file():
        return str(cistem), str(extended)
    return None, None


def _seed_refined_series_parfiles(parameters, name, project_path, working_path):
    """Put the refined rows where csp_extract_coordinates reads them (``{data_set}_r01_01``).

    CSP then crops and writes the STAR from the refined poses and shifts, the
    same way a refinement block that starts from this parfile would.
    """
    cistem, extended = _staged_refined_series_parfiles(parameters, name, project_path)
    if not cistem:
        return False
    dest_dir = Path(working_path) / "frealign" / "maps" / f"{parameters['data_set']}_r01_01"
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cistem, dest_dir / f"{name}_r01.cistem")
    shutil.copy2(extended, dest_dir / f"{name}_r01_extended.cistem")
    logger.info("Extracting %s from refined alignments %s", name, cistem)
    return True


def _latest_refined_parfiles(parameters, name):
    data_set = parameters.get("data_set") or ""
    patterns = [
        f"frealign/maps/{data_set}_r01_??/{name}_r01.cistem",
        f"frealign/maps/{name}/{name}_r01.cistem",
        f"frealign/maps/{name}_r01.cistem",
        f"frealign/maps/{data_set}_r01_??/{name}_r01_01.cistem",
    ]
    matches = []
    for pattern in patterns:
        matches.extend(glob.glob(pattern))
    if not matches:
        ancestor = project_params.find_in_data_ancestors(
            parameters.get("data_parent"), "frealign", "maps"
        )
        if ancestor:
            matches.extend(glob.glob(os.path.join(ancestor, f"*/{name}_r01.cistem")))
            matches.extend(glob.glob(os.path.join(ancestor, f"{name}_r01.cistem")))
    if not matches:
        return None, None
    par = sorted(matches)[-1]
    extended = par.replace(".cistem", "_extended.cistem")
    if not os.path.exists(extended):
        sibling = os.path.join(os.path.dirname(par), f"{name}_r01_extended.cistem")
        extended = sibling if os.path.exists(sibling) else extended
    return par, extended


def _prepare_stack_extract_parameters(parameters):
    """First-iter CSP extract settings, plus parent metadata for coordinates."""
    params = parameters.copy()
    picking_root = _stack_orientation_root(params)
    if picking_root:
        params = _merge_project_params(params, picking_root)
        for key in (
            "extract_box",
            "extract_bin",
            "extract_fmt",
            "extract_stacks",
            "micromon_block",
            "data_set",
            "data_parent",
            "refine_parfile_tomo",
            "refine_model",
        ):
            if parameters.get(key) is not None:
                params[key] = parameters[key]
    if is_stack_extract_block(parameters) and parameters.get("extract_ctf_handedness") is not None:
        # Keep the local extraction choice when merging picker parameters.
        params["extract_ctf_handedness"] = parameters["extract_ctf_handedness"]
        params["csp_ctf_handedness"] = parameters["extract_ctf_handedness"]
    params["data_mode"] = "tomo"
    params["extract_fmt"] = "frealign"
    params["refine_iter"] = 2
    params["csp_refine_micrographs"] = False
    params["csp_refine_particles"] = False
    params["csp_refine_ctf"] = False
    params["csp_frame_refinement"] = False
    params.setdefault("csp_parx_only", False)
    params.setdefault("csp_Grid", "1,1,1")
    params.setdefault("csp_Grid_spr", "1,1")
    params.setdefault("csp_version", "1")
    params.setdefault("csp_UseImagesForRefinementMin", 0)
    params.setdefault("csp_UseImagesForRefinementMax", 20)
    params.setdefault("csp_RefineProjectionCutoff", 0)
    params.setdefault("csp_NumberOfRandomIterations", 0)
    params.setdefault("csp_GridSearch", False)
    params.setdefault("refine_beamtilt", False)
    params.setdefault("class_num", 1)
    params.setdefault("reconstruct_mintilt", -90.0)
    params.setdefault("reconstruct_maxtilt", 90.0)
    params.setdefault("extract_method", "imod")
    params.setdefault("slurm_tasks", 1)
    params.setdefault("slurm_memory_per_task", 5)
    params.setdefault("extract_bin", 1)
    params.setdefault("data_bin", 1)
    params.setdefault("tomo_rec_binning", 1)
    params.setdefault("tomo_ext_binn", 1)
    if not params.get("particle_rad"):
        params["particle_rad"] = (
            params.get("tomo_pick_rad") or params.get("tomo_spk_rad") or 100
        )
    return params


def _ensure_films_file(parameters, name):
    data_set = parameters.get("data_set") or "extract"
    films = Path(f"{data_set}.films")
    if films.is_file():
        return films
    films.write_text(f"{name}\n")
    return films


def _volumes_lists_series(path, name):
    if not path or not os.path.exists(path):
        return False
    prefix = f"{name}_spk"
    try:
        with open(path) as handle:
            for line in handle:
                parts = line.split()
                if not parts:
                    continue
                particle = os.path.basename(parts[-1])
                if particle.startswith(prefix) and particle.endswith(".rec"):
                    return True
    except OSError:
        return False
    return False


def _write_volume_rows(dest, rows):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w") as handle:
        for row in rows:
            handle.write(
                "%d\t%.2f\t%.2f\t%d\t%d\t%d\t%d\t%d\t%d\t%f\t%f\t%f\t"
                "%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t"
                "%d\t%d\t%d\t%d\t%s\n"
                % row
            )
    return dest


def _stack_random_normals(name, parameters, policy, coords, identifiers):
    """Record a draw by particle ID, independent of producer table row order."""
    in_plane = policy.in_plane and policy.radius > 0 and parameters.get("tomo_pick_method") not in ("pytom", "warp")
    order = sorted(range(len(identifiers)), key=lambda index: identifiers[index])
    key = [str(_stack_orientation_root(parameters)), policy.block, policy.mode, bool(in_plane),
           [identifiers[index] for index in order]]
    digest = hashlib.sha256(json.dumps(key).encode())
    if coords is not None:
        digest.update(np.asarray(coords, dtype="<f8")[order, :3].tobytes())
    directory = Path("frealign") / "initial_orientations"
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / f"{name}_{digest.hexdigest()}.npy"
    if not dest.exists():
        normals = np.zeros((len(identifiers), 3))
        for row in normals:
            if policy.mode == "random":
                row[0] = 360 * (random.random() - 0.5)
                row[2] = 360 * (random.random() - 0.5)
            if in_plane:
                row[1] = 360 * (random.random() - 0.5)
        # Another worker can initialize the same series. All readers consume
        # the first complete draw linked into place, even on a launch retry.
        with tempfile.NamedTemporaryFile(dir=directory) as temporary:
            np.save(temporary, normals)
            temporary.flush()
            try:
                os.link(temporary.name, dest)
            except FileExistsError:
                pass
    saved = np.load(dest, allow_pickle=False)
    if saved.shape != (len(identifiers), 3) or not np.isfinite(saved).all():
        raise ValueError(f"Invalid saved random orientations for {name}. Start a new Stack block.")
    return saved[np.argsort(order)]


def _surface_initial_normals(name, policy, coords):
    """Calculate initial normals in the direct extractor's coordinate frame."""
    from pyp.detect.tomo.core import get_normals

    segmentation = project_params.resolve_path(policy.segmentation_path)
    if not segmentation or not (Path(segmentation) / f"{name}_seg.rec").is_file():
        raise FileNotFoundError(f"Surface orientations require {name}_seg.rec in {segmentation}")
    normal_coords = np.asarray(coords)[:, :3]
    if policy.block not in (
        "tomo-picking", "tomo-particles-eval", "tomo-fulltilt-eval",
        "tomo-easymode-eval",
    ):
        normal_coords = normal_coords[:, [0, 2, 1]]
    normals = np.asarray(get_normals(
        name, segmentation_dir=segmentation, coords=normal_coords,
        use_vector_normal=policy.use_vector_normals, vector_normal_threshold=5,
    ))
    if normals.shape != (len(coords), 3) or not np.isfinite(normals).all():
        raise ValueError(f"Invalid surface orientations for {name}")
    return normals.round(decimals=2)


def _identity_volume_rows(name, parameters, policy=None):
    """Initial picking orientations, using extract_spk_direct's coordinate frame."""
    coords = _load_series_coordinates(name, parameters)
    n_particles = len(coords) if coords is not None else 0
    if n_particles <= 0:
        return []
    if policy is None:
        policy = resolve_initial_orientation(parameters)
    if policy is not None and policy.mode == "provided":
        raise ValueError(f"Particle orientations for {name} require a populated source volumes table")
    normals = np.zeros((n_particles, 3), dtype=float)
    if policy is not None and policy.mode == "surface":
        normals = _surface_initial_normals(name, policy, coords)
    elif policy is not None and policy.mode == "random" and is_stack_extract_block(parameters):
        identifiers = [f"{name}_spk{i:04d}.rec" for i in range(n_particles)]
        normals = _stack_random_normals(name, parameters, policy, coords, identifiers)
    elif policy is not None and policy.mode == "random":
        for normal in normals:
            normal[0] = 360 * (random.random() - 0.5)
            normal[2] = 360 * (random.random() - 0.5)
    elif policy is not None and policy.mode == "virion":
        raise ValueError(f"Virion orientations for {name} require populated parent orientations")
    if (policy is not None and policy.in_plane and policy.radius > 0
            and not (policy.mode == "random" and is_stack_extract_block(parameters))
            and parameters.get("tomo_pick_method") not in ("pytom", "warp")):
        if is_stack_extract_block(parameters):
            identifiers = [f"{name}_spk{i:04d}.rec" for i in range(n_particles)]
            normals[:, 1] = _stack_random_normals(name, parameters, policy, coords, identifiers)[:, 1]
        else:
            for normal in normals:
                normal[1] = 360 * (random.random() - 0.5)
    box = int(parameters.get("extract_box") or parameters.get("tomo_ext_size") or 128)
    half = box / 2.0
    tilt_min, tilt_max = _tilt_range(name, parameters)
    rows = []
    for index in range(n_particles):
        rows.append(
            (
                index + 1,
                tilt_min,
                tilt_max,
                half,
                half,
                half,
                box,
                box,
                box,
                *normals[index],
                1,
                0,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                1,
                0,
                0,
                0,
                0,
                1,
                1,
                1,
                1,
                0,
                "%s_spk%04d.rec" % (name, index),
            )
        )
    return rows


def write_identity_volumes_for_series(name, parameters, dest):
    rows = _identity_volume_rows(name, parameters)
    if not rows:
        return None
    return _write_volume_rows(dest, rows)


def _resolved_volumes_path(path):
    if path is None:
        return None
    text = str(path).strip()
    if not text or text.lower() in {"auto", "none"}:
        return None
    try:
        resolved = project_params.resolve_path(text)
    except Exception:
        resolved = text
    return resolved if resolved and Path(resolved).is_file() else None


def _is_volumes_txt(path):
    name = Path(path).name.lower()
    return name.endswith(".txt") and "volumes" in name


def ensure_first_iter_csp_volumes(parameters, name=None):
    """Use a populated volumes.txt, or write identity alignments from picks.

    After extract moved out of picking, parent ``*_original_volumes.txt`` is
    header-only. ``tomo_extract_coordinates`` then skips every particle.
    Same fallback Particle Stack Extraction already uses.
    """
    current = _resolved_volumes_path(parameters.get("refine_parfile_tomo"))
    if parameters.get("csp_tomo_free_format") == "txt" and (
        not current or not _volumes_has_particles(current)
    ):
        raise ValueError("Explicit 3DAVG parameter file is missing or empty")
    if current and not _is_volumes_txt(current):
        return current
    if current and _volumes_has_particles(current):
        explicit = parameters.get("csp_tomo_free_format") == "txt"
        root = _stack_orientation_root(parameters)
        if not explicit and root and Path(root).resolve() in Path(current).resolve().parents:
            parent = project_params.load_parameters(root) or {}
            block = _normalize_block_id(parent.get("micromon_block"))
            if _orientation_spec(block) is not None:
                names = [name] if name else tilt_series_names(parameters)
                if not names:
                    raise ValueError("Cannot validate inherited particle orientations without tilt-series names")
                compatible = _compatible_stack_volumes(parameters, names, source=current)
                if compatible:
                    parameters["refine_parfile_tomo"] = str(Path(compatible).resolve())
                    return parameters["refine_parfile_tomo"]
            elif block in ("tomo-merge-particles", "tomo-picking-open"):
                provided = _provided_volumes_file(parameters)
                names = [name] if name else tilt_series_names(parameters)
                if not names:
                    raise ValueError("Cannot validate provided orientations without tilt-series names")
                _validate_provided_volume_rows(provided, names, parameters)
                parameters["refine_parfile_tomo"] = str(provided.resolve())
                return parameters["refine_parfile_tomo"]
        return current

    if name:
        if parameters.get("csp_tomo_free_format") == "txt":
            return current
        policy = resolve_initial_orientation(parameters)
        if policy is not None and policy.mode == "provided":
            source = _provided_volumes_file(parameters)
            _validate_provided_volume_rows(source, [name], parameters)
            parameters["refine_parfile_tomo"] = str(source.resolve())
            return parameters["refine_parfile_tomo"]
        dest_root = Path("frealign")
        dest_root.mkdir(parents=True, exist_ok=True)
        written = write_identity_volumes_for_series(
            name, parameters, dest_root / f"{name}_volumes.txt"
        )
        if written:
            parameters["refine_parfile_tomo"] = str(Path(written).resolve())
            logger.info(
                "Wrote identity alignments for %s because the parent volumes file listed no particles",
                name,
            )
            return parameters["refine_parfile_tomo"]

    written = write_stack_extract_volumes(parameters)
    if written and _volumes_has_particles(written):
        parameters["refine_parfile_tomo"] = str(Path(written).resolve())
        logger.info(
            "Wrote identity alignments from picks because the parent volumes file listed no particles"
        )
        return parameters["refine_parfile_tomo"]
    return current


def _ensure_stack_extract_volumes(parameters, name, dest_dir=None):
    """tomo_extract_coordinates skips any particle not listed in volumes.txt.

    Prefer an upstream volumes/bz2-derived list. If this block has no bz2,
    write identity alignments from picks into dest_dir (scratch).
    """
    policy = resolve_initial_orientation(parameters)
    if policy is not None and policy.mode == "provided":
        source = _provided_volumes_file(parameters)
        _validate_provided_volume_rows(source, [name], parameters)
        return str(source.resolve())
    found = _compatible_stack_volumes(parameters, [name])
    if found:
        return found
    dest_root = Path(dest_dir) if dest_dir else Path("frealign")
    dest_root.mkdir(parents=True, exist_ok=True)
    dest = dest_root / f"{name}_volumes.txt"
    written = write_identity_volumes_for_series(name, parameters, dest)
    return str(written) if written else None


def _write_dummy_csp_reference(parameters, maps_dir):
    """First-iter CSP extract needs a box-sized map; write it only on scratch."""
    from pyp.inout.image import mrc

    maps_dir = Path(maps_dir)
    maps_dir.mkdir(parents=True, exist_ok=True)
    box = int(parameters.get("extract_box") or 128)
    dest = maps_dir / f"{parameters['data_set']}_r01_01.mrc"
    if not dest.is_file():
        mrc.write(np.ones((box, box, box), dtype=np.float32), str(dest))
    parameters["refine_model"] = str(dest)
    return dest


def _run_csp_particle_extract(parameters, name, allparxs, current_path, working_path):
    """Same extract as a first-iter CSP block: mode -2 via csp_refinement."""
    from pyp.align.core import csp_refinement

    os.makedirs(os.path.join(working_path, "frealign", "maps"), exist_ok=True)
    os.makedirs(os.path.join(working_path, "frealign", "scratch"), exist_ok=True)
    _write_dummy_csp_reference(parameters, os.path.join(working_path, "frealign", "maps"))
    os.chdir(working_path)
    try:
        csp_refinement(
            parameters,
            name,
            current_path,
            working_path,
            False,
            allparxs,
            parameters.get("refine_iter") or 2,
        )
    finally:
        os.chdir(current_path)


def _copy_if_exists(src, dest):
    src = Path(src)
    dest = Path(dest)
    if not src.is_file():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return True


def _publish_stack_extract_finals(name, working_path, current_path, stackfile):
    """Copy the per-tilt-series stack and STAR fragments. STAR ImageNames point at this file."""
    project_stacks = Path(current_path) / "relion" / "stacks"
    project_relion = Path(current_path) / "relion"
    dest = project_stacks / f"{name}_stack.mrcs"
    _copy_if_exists(stackfile, dest)
    for fname in (f"{name}_particles.star", f"{name}_tomograms.star"):
        _copy_if_exists(Path(working_path) / "relion" / fname, project_relion / fname)
    return str(dest) if dest.is_file() else None


def _publish_relion_particle_stacks(name, working_path, current_path):
    """Split this series' stack into per-particle stacks for downstream Relion blocks."""
    from pyp.refine.relion import relion5

    star = Path(working_path) / "relion" / f"{name}_particles.star"
    if not star.is_file():
        return 0
    project_relion = Path(current_path) / "relion"
    dest_dir = project_relion / relion5._PARTICLE_STACKS_DIR
    for stale in dest_dir.glob(f"{name}_s*.mrcs"):
        stale.unlink()
    image_map = relion5._split_series_stack_sections(
        project_relion,
        relion5._iter_star_loop_rows(star, "data_particles"),
        source_dir=Path(working_path) / "relion",
    )
    return len(image_map)


def _has_parx_rows(allparxs):
    if allparxs is None:
        return False
    if isinstance(allparxs, (list, tuple)):
        return len(allparxs) > 0 and allparxs[0].get_num_rows() > 0
    size = getattr(allparxs, "size", None)
    if size is not None:
        return size > 0
    return False


def _stack_extract_imagefile(name, frame_list, use_frames):
    if use_frames and len(frame_list) > 0:
        return frame_list
    if os.path.exists(os.path.join("mrc", name + ".mrc")):
        return "mrc/" + name
    if os.path.exists(os.path.join("raw", name + ".mrc")):
        return "raw/" + name
    if len(frame_list) > 0:
        return frame_list
    raise Exception("Data does not have frames or pre-processing was incomplete")


def _write_stack_from_parx(alignment, image_path, dest, boxsize, coordinate_binning):
    """Crop 2D projections from the (possibly binned) raw tilt-series.

    tomo extract.extract_particles is stack-less (extract=False). CSP later writes
    stacks in mode -2, which needs a reference map this block does not have.
    Coordinates from tomo_extract_coordinates are on the raw micrographs, so
    crop from the downsampled raw tilt-series, not from _bin.ali.
    """
    from pyp.inout.image import mrc
    from pyp.inout.metadata.core import _crop_particle_from_frame
    from pyp.inout.metadata.cistem_star_file import (
        IMIND,
        ORIGINAL_X_POSITION,
        ORIGINAL_Y_POSITION,
        POSITION_IN_STACK,
    )

    data = alignment.get_data()
    if data is None or len(data) == 0 or not os.path.exists(image_path):
        return None

    x_col = alignment.get_index_of_column(ORIGINAL_X_POSITION)
    y_col = alignment.get_index_of_column(ORIGINAL_Y_POSITION)
    imind_col = alignment.get_index_of_column(IMIND)
    pos_col = alignment.get_index_of_column(POSITION_IN_STACK)
    binning = float(coordinate_binning or 1) or 1.0

    dest = os.path.abspath(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        os.remove(dest)

    count = 0
    empty = np.zeros((boxsize, boxsize), dtype=np.float32)
    rows = data[np.argsort(data[:, pos_col])]
    for row in rows:
        particle = _crop_particle_from_frame(
            mrc.readframe(image_path, int(row[imind_col])),
            float(row[x_col]) / binning,
            float(row[y_col]) / binning,
            boxsize,
        )
        # Keep a section for every parfile row so meta2Star's consecutive
        # per-particle slices stay aligned with POSITION_IN_STACK.
        if particle is None:
            particle = empty
        if count == 0:
            mrc.write(particle, dest)
        else:
            mrc.append(particle, dest)
        count += 1

    if count == 0:
        if os.path.exists(dest):
            os.remove(dest)
        return None
    logger.info("Wrote %s with %s particle projection(s)", dest, f"{count:,}")
    return dest


def _stage_working_mrc(name, working_path, current_path):
    dest = os.path.join(working_path, name + ".mrc")
    if os.path.exists(dest):
        return dest
    for src in (
        os.path.join(current_path, "mrc", name + ".mrc"),
        os.path.join(current_path, "raw", name + ".mrc"),
    ):
        if os.path.exists(src):
            shutil.copy2(src, dest)
            return dest
    return None


def run_stack_split(parameters, name=None):
    """Extract 2D projections the same way a first-iter CSP split job does.

    Coordinates come from volumes.txt (generated here when no bz2 parfile is
    available). CSP mode -2 writes the stack on local scratch; only Relion
    artifacts are copied back to the project directory.
    """
    _reject_relion_native_stack(parameters)
    from pyp.inout.metadata import pyp_metadata
    from pyp.inout.metadata.core import csp_extract_coordinates
    from pyp.system.db_comm import load_config_files, load_csp_results
    from pyp_main import csp_extract_frames

    name = name or extract_micrograph_name_from_argv()
    if not name:
        raise Exception("Particle Stack Extraction split job requires --file <tilt-series>")

    current_path = os.getcwd()
    parameters = _prepare_stack_extract_parameters(parameters)
    _ensure_films_file(parameters, name)

    leftover_maps = Path("frealign") / "maps" / f"{parameters['data_set']}_r01_01"
    if leftover_maps.is_dir():
        shutil.rmtree(leftover_maps)

    scratch_root = os.environ.get("PYP_SCRATCH") or "/tmp"
    working_path = os.path.join(scratch_root, name)
    shutil.rmtree(working_path, ignore_errors=True)
    os.makedirs(os.path.join(working_path, "frealign", "maps"), exist_ok=True)
    os.makedirs(os.path.join(working_path, "frealign", "scratch"), exist_ok=True)
    os.makedirs(os.path.join(working_path, "relion", "stacks"), exist_ok=True)

    if not _seed_refined_series_parfiles(parameters, name, current_path, working_path):
        volumes = _ensure_stack_extract_volumes(
            parameters, name, dest_dir=os.path.join(working_path, "frealign")
        )
        if not volumes:
            logger.warning("No particle coordinates available for %s", name)
            return None
        parameters["refine_parfile_tomo"] = str(Path(volumes).resolve())
    _write_dummy_csp_reference(parameters, os.path.join(working_path, "frealign", "maps"))

    load_csp_results(name, parameters, Path(current_path), Path(working_path))
    load_config_files(parameters["data_set"], Path(current_path), Path(working_path))
    _stage_working_mrc(name, working_path, current_path)
    films = Path(current_path) / f"{parameters['data_set']}.films"
    if films.is_file():
        scratch_films = Path(working_path) / films.name
        if not scratch_films.exists():
            scratch_films.symlink_to(films.resolve())

    frame_list = []
    metafile = os.path.join(working_path, name + ".pkl")
    if os.path.exists(metafile):
        os.chdir(working_path)
        try:
            metadata = pyp_metadata.LocalMetadata(metafile, is_spr=False)
            metadata.meta2PYP()
            if "frames" in metadata.data:
                frame_list = metadata.data["frames"]
        finally:
            os.chdir(current_path)

    use_frames = False
    imagefile = _stack_extract_imagefile(name, frame_list, use_frames)

    os.chdir(working_path)
    try:
        _symlink_upstream_tilt_series_assets(parameters, name)
        allparxs = csp_extract_coordinates(
            name,
            parameters,
            working_path,
            current_path,
            skip=False,
            only_inside=False,
            use_frames=use_frames,
            use_existing_frame_alignments=True,
        )
    finally:
        os.chdir(current_path)
    if not _has_parx_rows(allparxs):
        logger.warning("No valid particle projections in this micrograph/tilt-series")
        return None

    stackfile = os.path.join(working_path, "frealign", name + "_stack.mrc")
    os.chdir(current_path)
    try:
        csp_extract_frames(
            allparxs,
            parameters,
            name,
            imagefile,
            stackfile,
            working_path,
            current_path,
        )
    finally:
        os.chdir(current_path)

    # tomo extract_particles is stack-less; CSP mode -2 writes the stack.
    if not os.path.exists(stackfile):
        _run_csp_particle_extract(parameters, name, allparxs, current_path, working_path)

    if not os.path.exists(stackfile):
        raise Exception(f"CSP extract produced no stack for {name}")

    scratch_stack = os.path.join(working_path, "relion", "stacks", f"{name}_stack.mrcs")
    shutil.copy2(stackfile, scratch_stack)
    os.chdir(working_path)
    try:
        write_series_relion_star(parameters, name, allparxs)
    finally:
        os.chdir(current_path)

    dest = _publish_stack_extract_finals(name, working_path, current_path, stackfile)
    if dest:
        logger.info("Wrote Relion stack %s", dest)
        _publish_relion_particle_stacks(name, working_path, current_path)
        return dest
    raise Exception(f"CSP extract produced no stack for {name}")


def unbinned_spike_coordinates(metadata, binning):
    """Unbinned picks, same array detect_and_extract_particles hands to the .spk writer."""
    data = metadata.data if hasattr(metadata, "data") else metadata
    web = data.get("web") if isinstance(data, dict) else None
    if isinstance(web, dict):
        coords = web.get("spike_coordinates")
        if coords is not None:
            arr = np.asarray(coords, dtype=float)
            if arr.size > 0:
                return arr
    if isinstance(data, dict) and "box" in data:
        box = data["box"].to_numpy() if hasattr(data["box"], "to_numpy") else np.asarray(data["box"])
        if box.size > 0:
            out = np.asarray(box, dtype=float).copy()
            out[:, :3] *= float(binning)
            return out
    return None


def write_spk_like_picking(name, coordinates, parameters, binning):
    """Write {name}.spk the way detect_and_extract_particles did before extract_spk_direct.

    meta2PYP's writeModelFile is not that path (extra Y/Z swap on already-loaded
    imodinfo points). Picking always did:

        pyp_coordinates = spike_coordinates[:, [0, 2, 1, 3]] / binning
        coordinates_to_model_file(...)
    """
    from pyp.inout.utils import pyp_edit_box_files as imod

    if coordinates is None or len(coordinates) == 0:
        return False
    coords = np.asarray(coordinates, dtype=float)
    if coords.shape[1] == 5:
        spike_coordinates = coords[:, [0, 1, 2, 4]]
    else:
        spike_coordinates = coords
    radius = parameters.get("tomo_spk_rad") or parameters.get("tomo_pick_rad") or 0
    pixel = float(parameters.get("scope_pixel") or 1) * float(parameters.get("data_bin") or 1)
    binned_spike_radius = (
        max(1, int(radius / pixel / float(binning))) if radius and pixel else 3
    )
    pyp_coordinates = spike_coordinates[:, [0, 2, 1, 3]] / float(binning)
    imod.coordinates_to_model_file(
        pyp_coordinates, f"{name}.spk", radius=binned_spike_radius
    )
    return os.path.exists(f"{name}.spk")


def aligned_tilt_series_xy(name, parameters, metadata, picking_root, project_path):
    """Reproduce tomoswarm x, y and unbinned {name}.ali before extract_spk_direct."""
    from pyp import preprocess
    from pyp.inout.image.core import generate_aligned_tiltseries, get_tilt_axis_angle
    from pyp.system.db_comm import load_tomo_results
    from pyp.utils import symlink_relative

    load_tomo_results(name, parameters, Path(picking_root), Path(os.getcwd()))

    rec = os.path.join(picking_root, "mrc", f"{name}.rec")
    if os.path.exists(rec) and not os.path.exists(f"{name}.rec"):
        symlink_relative(str(Path(rec).resolve()), f"{name}.rec")
    if os.path.exists(f"{name}.tlt"):
        shutil.copy(f"{name}.tlt", f"{name}.rawtlt")

    parameters = dict(parameters)
    parameters["movie_no_frames"] = True
    md = metadata.data if hasattr(metadata, "data") else metadata
    x, y = preprocess.read_tilt_series(
        name,
        parameters,
        md,
        current_path=Path(picking_root),
        working_path=Path(os.getcwd()),
        project_path=Path(project_path),
    )[:2]
    try:
        tilt_axis_angle = get_tilt_axis_angle(name)
    except Exception:
        tilt_axis_angle = (md.get("web") or {}).get("tilt_axis_angle") or 0
    if (
        tilt_axis_angle % 180 > 45
        and tilt_axis_angle % 180 < 135
        and not parameters.get("tomo_ali_square")
        and x != y
    ):
        x, y = y, x
        logger.info(
            "Resizing aligned tilt-series to %s x %s to accomodate tilt-axis orientation",
            f"{int(x):,}",
            f"{int(y):,}",
        )
    generate_aligned_tiltseries(name, parameters, x, y)
    return int(x), int(y)


def run_subvol_split(parameters, name=None):
    """Extract 3DAVG/EMAN sub-volumes for one tilt-series into sva/*spk????.rec.

    Dedicated extract scratch is not tomoswarm: do not call load_tomo_results /
    read_tilt_series (that re-ingests movies and dies when tomo_spk_files is empty).
    Rebuild unbinned .ali from upstream MRC+XF, write .spk the way
    detect_and_extract_particles did, remap tomo_ext_* onto tomo_rec_*, then
    extract_spk_direct.
    """
    from pyp import merge
    from pyp.detect import tomo as detect_tomo
    from pyp.inout.metadata import pyp_metadata
    from pyp.inout.metadata.core import (
        _merge_project_params,
        _stage_spike_model,
        _upstream_particle_export_root,
    )
    from pyp.utils import glob_spike_files

    name = name or extract_micrograph_name_from_argv()
    if not name:
        raise Exception("Sub-volume Extraction split job requires --file <tilt-series>")

    project_path = os.getcwd()
    membership_pending = Path(project_path) / "sva" / f"{name}_extract_particles.pending"
    membership_pending.parent.mkdir(exist_ok=True)
    membership_pending.write_text("Extraction has not completed\n")
    picking_root = _upstream_particle_export_root(parameters) or project_path
    ext_params = _merge_project_params(parameters, picking_root)
    # False is an explicit local choice, not the merge helper's unset zero.
    if isinstance(parameters.get("tomo_ext_default"), bool):
        ext_params["tomo_ext_default"] = parameters["tomo_ext_default"]
    if not ext_params.get("tomo_ext_fmt") or ext_params.get("tomo_ext_fmt") == "none":
        ext_params["tomo_ext_fmt"] = "3DAVG"
    if ext_params.get("tomo_ext_size", 0) <= 0:
        ext_params["tomo_ext_size"] = ext_params.get("extract_box") or 128
    if not ext_params.get("tomo_ext_binn"):
        ext_params["tomo_ext_binn"] = 1
    if not ext_params.get("tomo_spk_rad"):
        ext_params["tomo_spk_rad"] = ext_params.get("tomo_pick_rad") or 0
    ext_params["data_mode"] = "tomo"
    ext_params["micromon_block"] = "tomo-subvol-extract"
    apply_extract_reconstruction_settings(ext_params)

    pkl_file = os.path.join(picking_root, "pkl", f"{name}.pkl")
    if not os.path.exists(pkl_file):
        logger.warning("Missing upstream %s", pkl_file)
        return None

    metadata = pyp_metadata.LocalMetadata(pkl_file, is_spr=False)
    binning = int(ext_params.get("tomo_rec_binning", 1) or 1)
    # writeModelFile mutates box in place (Y/Z swap). Read picks first.
    coords = unbinned_spike_coordinates(metadata, binning)

    scratch_root = os.environ.get("PYP_SCRATCH", "/tmp")
    os.makedirs(scratch_root, exist_ok=True)
    scratch = tempfile.mkdtemp(prefix=f"tomo_subvol_{name}_", dir=scratch_root)
    current_dir = os.getcwd()
    try:
        os.chdir(scratch)
        if not os.environ.get("PYP_SCRATCH"):
            os.environ["PYP_SCRATCH"] = scratch

        metadata.meta2PYP(path=scratch, data_path=os.path.join(picking_root, "raw/"))

        rec = os.path.join(picking_root, "mrc", f"{name}.rec")
        if os.path.exists(rec):
            from pyp.utils import symlink_relative

            symlink_relative(str(Path(rec).resolve()), f"{name}.rec")
        else:
            logger.warning("Missing upstream tomogram %s", rec)
            return None

        x, y = tilt_series_xy(metadata, name)
        ensure_unbinned_ali(name, ext_params, x, y, picking_root)

        if coords is not None:
            write_spk_like_picking(name, coords, ext_params, binning)
        elif not _stage_spike_model(
            metadata, name, ext_params, binning, picking_root=picking_root
        ):
            logger.warning("No particle coordinates available for %s", name)
            _write_subvol_membership(project_path, name, [])
            return None

        exclude_views = merge.do_exclude_views(name)
        tilt_options = merge.get_tilt_options(ext_params, exclude_views)
        logger.info("Sub-volume reconstruction tilt options: %s", tilt_options)
        zfact = ""
        if os.path.exists(f"IMOD/{name}.zfac"):
            zfact = f"-ZFACTORFILE IMOD/{name}.zfac"

        detect_tomo.extract_spk_direct(
            parameters=ext_params,
            name=name,
            x=int(x),
            y=int(y),
            binning=binning,
            zfact=zfact,
            tilt_angles=metadata.data["tlt"].to_numpy(),
            tilt_options=tilt_options,
            calculate_normals=True,
        )

        sva_dest = os.path.join(project_path, "sva")
        os.makedirs(sva_dest, exist_ok=True)
        copied = []
        for rec_file in glob_spike_files(name):
            if not _is_three_d_volume(rec_file):
                logger.warning(
                    "Skipping %s: not a 3D sub-tomogram (this is a 2D stack/projection)",
                    rec_file,
                )
                continue
            dest = os.path.join(sva_dest, os.path.basename(rec_file))
            shutil.copy2(rec_file, dest)
            copied.append(dest)
        for txt_file in glob.glob(f"{name}_vir????.txt"):
            shutil.copy2(txt_file, os.path.join(sva_dest, os.path.basename(txt_file)))
        _write_subvol_membership(project_path, name, copied)
        if not copied:
            logger.warning("Sub-volume extraction produced no %s_spk????.rec files", name)
            return None
        logger.info("Wrote %s 3D sub-tomograms for %s to %s", len(copied), name, sva_dest)
        return copied
    except Exception:
        logger.exception("Sub-volume extraction failed for %s", name)
        raise
    finally:
        os.chdir(current_dir)


def _is_three_d_volume(path):
    """True if path looks like a 3D MRC/REC (Z > 1). Unreadable files are kept."""
    try:
        from pyp.inout.image.core import get_image_dimensions

        dims = get_image_dimensions(str(path))
        return len(dims) >= 3 and int(dims[2]) > 1
    except Exception:
        return True


def _log_finished_successfully(path):
    if not Path(path).is_file():
        return False
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    return "finished successfully" in text


def extract_split_succeeded(name):
    """True when the split log exists and reports a successful finish (SPA extract rule)."""
    if _log_finished_successfully(Path("log") / f"{name}.log"):
        return True
    # Warp export is one job for all tilt-series.
    return _log_finished_successfully(Path("log") / "warp_export_particles.log")


def stack_artifact_ready(name):
    native = Path("relion") / "stacks" / f"{name}_stack.mrcs"
    if native.is_file():
        return True
    warp_dir = Path("warp") / "warp_tiltseries" / "particleseries" / name
    return warp_dir.is_dir() and any(warp_dir.glob(f"{name}_*.mrcs"))


def stack_ready(name):
    return extract_split_succeeded(name) and stack_artifact_ready(name)


def subvol_artifact_ready(name):
    sva = Path("sva")
    return any(sva.glob(f"{name}_spk*.rec"))


def _split_log_text(name):
    path = Path("log") / f"{name}.log"
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")


def subvol_ready(name):
    """True when this tilt series does not need another extract attempt.

    A series with picks is ready once its sub-volumes exist. A series that
    finished with no picks writes no volumes; retrying cannot create them.
    A success log with neither volumes nor that warning is still a failure.
    """
    if not extract_split_succeeded(name):
        return False
    if (Path("sva") / f"{name}_extract_particles.pending").exists():
        return False
    membership = Path("sva") / f"{name}_extract_particles.txt"
    if membership.is_file():
        return all((Path("sva") / particle).is_file()
                   for particle in membership.read_text().splitlines() if particle)
    if subvol_artifact_ready(name):
        return True
    return "No particle coordinates available" in _split_log_text(name)


def missing_names(names, ready):
    return [name for name in names if not ready(name)]


def _volumes_has_particles(path):
    try:
        with open(path) as handle:
            for line in handle:
                if line.startswith("number") or not line.strip():
                    continue
                return True
    except OSError:
        return False
    return False


def _find_upstream_volumes_file(parameters):
    found = _find_picking_volumes_file(parameters)
    if found and _volumes_has_particles(found):
        return found
    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent") or ""):
        matches = sorted(glob.glob(os.path.join(root, "frealign", "*_volumes.txt")))
        for path in reversed(matches):
            if _volumes_has_particles(path):
                return path
    return None


def _stack_orientation_root(parameters):
    """Find producer metadata without mistaking this job's new list for input."""
    from pyp.refine.relion import relion5

    for root in relion5._tomo_data_ancestors(parameters):
        parent = project_params.load_parameters(root) or {}
        if (is_particle_picker(parent.get("micromon_block"))
                or list(root.glob("frealign/*_original_volumes.txt"))
                or (root / "frealign/maps").is_dir()
                or ((root / "mod").is_dir() and (root / "pkl").is_dir())):
            return root
    return project_params.primary_data_parent(parameters.get("data_parent") or "")


def _provided_volumes_file(parameters):
    """Use the selected boundary's own table, never an older picker table."""
    policy = resolve_initial_orientation(parameters)
    if policy is None or policy.mode != "provided":
        raise ValueError("Provided particle orientation boundary was not resolved")
    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent") or ""):
        parent = project_params.load_parameters(root) or {}
        if _normalize_block_id(parent.get("micromon_block")) != policy.block:
            continue
        root = Path(root)
        dataset = parent.get("data_set") or root.name
        source = root / "frealign" / f"{dataset}_original_volumes.txt"
        if not source.is_file():
            raise FileNotFoundError(f"Provided particle orientations are missing in {source}")
        return source
    raise FileNotFoundError(f"Cannot find {policy.block} orientation producer")



def _explicit_empty_pick_coordinates(metadata):
    """Distinguish a successful zero-pick result from absent coordinate metadata."""
    web = metadata.get("web")
    return (isinstance(web, dict) and web.get("spike_coordinates") is not None
            and np.asarray(web["spike_coordinates"]).size == 0)


def _validate_particle_orientation_membership(name, rows, metadata, root, parameters):
    """Check the same model identities when importing or consuming its poses."""
    particles = [Path(row[-1]).stem for row in rows]
    vir = metadata.get("vir")
    virion_expected = None
    if vir is not None and len(vir):
        if parameters is None:
            raise ValueError(f"Cannot validate virion identities for {name} without parameters")
        positions = _closed_surface_particle_coords(root, name, parameters)
        virion_expected = {Path(particle).stem for particle in positions
                           if re.search(r"_vir\d+_spk\d+\.(?:mrc|rec)$", particle)}
        # Virion detection (e.g. mesh) can keep its spikes as plain series-wide picks
        # in "box" with no per-virion cut tables; those carry {name}_spk#### identities
        # and are checked against "box" below.
        if not virion_expected and particles and metadata.get("box") is not None:
            virion_expected = None
    if virion_expected is not None:
        expected, actual = virion_expected, set(particles)
    elif metadata.get("box") is not None:
        expected = set(range(len(metadata["box"])))
        actual = set()
        for particle in particles:
            match = re.fullmatch(re.escape(name) + r"(?:_vir0000)?_spk(\d+)", particle)
            if not match:
                raise ValueError(f"Particle orientation membership has an invalid identity: {particle}")
            actual.add(int(match.group(1)))
    elif _explicit_empty_pick_coordinates(metadata):
        expected, actual = set(), set(particles)
    else:
        raise ValueError(f"Missing particle coordinate metadata for {name}")
    if len(actual) != len(particles) or actual != expected:
        raise ValueError(f"Particle orientation membership does not match particles for {name}")


def _validate_provided_volume_rows(source, names, parameters=None):
    """Require complete supplied identities, including explicitly empty series."""
    from pyp.inout.metadata import pyp_metadata

    seen = set()
    selected = []
    by_series = {name: [] for name in names}
    header = None
    for line in Path(source).read_text().splitlines():
        if line.lower().startswith("number"):
            header = line
            continue
        if not line.strip():
            continue
        fields = _volume_line_fields(line)
        if len(fields) not in (13, 33):
            raise ValueError(f"Invalid provided orientation row in {source}")
        particle = Path(fields[-1]).name
        series = _particle_series(particle)
        if series not in by_series:
            continue
        identity = Path(particle).stem
        if _spk_index(particle) is None or identity in seen:
            raise ValueError(f"Invalid or duplicate provided particle identity {particle} in {source}")
        seen.add(identity)
        try:
            numbers = np.asarray(fields[9:28] if len(fields) == 33 else fields[9:12], dtype=float)
        except ValueError as error:
            raise ValueError(f"Invalid provided orientation for {particle} in {source}") from error
        if not np.isfinite(numbers).all():
            raise ValueError(f"Nonfinite provided orientation for {particle} in {source}")
        by_series[series].append(fields)
        selected.append(line)
    if header is None:
        raise ValueError(f"Provided orientations have no header: {source}")
    root = Path(source).parent.parent
    for name, rows in by_series.items():
        metadata_path = root / "pkl" / f"{name}.pkl"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Missing particle metadata for {name}: {metadata_path}")
        metadata = pyp_metadata.LocalMetadata(str(metadata_path), is_spr=False).data
        _validate_particle_orientation_membership(name, rows, metadata, root, parameters)
    return header + "\n" + "".join(line + "\n" for line in selected)



def _closed_surface_particle_coords(root, name, parameters):
    """Map native virion-local and series-wide IDs to binned global positions."""
    from pyp.analysis.geometry import get_vir_binning_boxsize
    from pyp.inout.metadata import pyp_metadata
    from pyp.inout.metadata.core import sva_alignment_keys

    pkl = Path(root) / "pkl" / f"{name}.pkl"
    if not pkl.is_file():
        raise FileNotFoundError(f"Missing virion metadata for {name}: {pkl}")
    metadata = pyp_metadata.LocalMetadata(str(pkl), is_spr=False).data
    if "vir" not in metadata or "tomo" not in metadata:
        raise ValueError(f"Missing virion centers or tomogram geometry for {name}")
    centers = np.asarray(metadata["vir"], dtype=float)
    params = _prepare_stack_extract_parameters(parameters)
    binning = float(params["tomo_rec_binning"])
    rec_z = float(metadata["tomo"].at[0, "z"]) * binning
    radius = float(params.get("tomo_vir_rad") or 0)
    virion_bin = get_vir_binning_boxsize(radius, float(params["scope_pixel"]))[0] if radius > 0 else 1
    if (centers.ndim != 2 or centers.shape[1] < 3 or not np.isfinite(centers[:, :3]).all()
            or not np.isfinite(rec_z) or rec_z <= 0 or not np.isfinite(binning) or binning <= 0
            or virion_bin <= 0):
        raise ValueError(f"Invalid virion geometry for {name}")
    positions = {}
    global_index = 0
    for virion, center in enumerate(centers):
        cut = Path(root) / "sva" / f"{name}_vir{virion:04d}_cut.txt"
        if not cut.is_file():
            continue  # The native observer also skips virions without a cut list.
        rows = np.loadtxt(cut, comments="number", usecols=range(32), ndmin=2)
        for spike, row in enumerate(rows):
            x, y, z = row[3:6]
            box = row[6]
            if not np.isfinite([x, y, z, box]).all() or box <= 0:
                raise ValueError(f"Invalid virion cut coordinates in {cut}")
            offset = np.array([x - box // 2, box - y - box // 2, z - box // 2])
            origin = np.array([binning * center[0], binning * center[1], rec_z - binning * center[2]])
            coords = (origin + offset * virion_bin) / binning
            local, flat = sva_alignment_keys(name, virion, spike, global_index)
            positions[local] = positions[flat] = coords
            global_index += 1
    return positions


def _compatible_stack_volumes(parameters, names, source=None, producer_root=None):
    """Use raw producer rows only when they describe this extraction's picks."""
    export_root = _stack_orientation_root(parameters)
    export_params = project_params.load_parameters(export_root) if export_root else {}
    export_params = export_params or {}
    if source is None:
        source = None
        if export_root:
            candidates = sorted(Path(export_root).glob("frealign/*_volumes.txt"))
            source = next((str(path) for path in reversed(candidates)
                           if _volumes_has_particles(path)), None)
        if is_subvol_extract_block(export_params):
            local = Path(export_root) / "frealign" / f"{export_params.get('data_set', '')}_original_volumes.txt"
            if local.is_file():
                source = str(local)
    if not source:
        return None
    root = Path(producer_root) if producer_root else Path(source).parent.parent
    if export_root and root.resolve() != Path(export_root).resolve():
        return None  # A farther populated table does not belong to fresh picks.
    parent = project_params.load_parameters(root) or {}
    block = _normalize_block_id(parent.get("micromon_block"))
    policy = resolve_initial_orientation(parameters)
    series_rows = {}
    for line in Path(source).read_text().splitlines():
        if not line.strip() or line.lower().startswith("number"):
            continue
        fields = _volume_line_fields(line)
        series = _particle_series(fields[-1])
        if series not in names:
            continue
        try:
            angles = np.asarray(fields[9:12], dtype=float)
            if len(fields) not in (13, 33):
                raise ValueError("Expected compact or complete volumes row")
            matrix = np.asarray(fields[12:28], dtype=float) if len(fields) == 33 else np.array([])
        except ValueError as error:
            raise ValueError(f"Invalid producer orientations in {source}") from error
        if angles.shape != (3,) or not np.isfinite(angles).all() or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid producer orientations in {source}")
        series_rows.setdefault(series, []).append(fields)
    if _orientation_spec(block) is not None:
        replacements = {}
        for name in names:
            coords = _load_series_coordinates(name, parameters)
            current = series_rows.get(name, [])
            particles = [Path(row[-1]).name for row in current]
            if coords is None and block != "tomo-picking-closed":
                raise ValueError(f"Cannot verify producer particle membership for {name} in {source}")
            closed_surface = block == "tomo-picking-closed" and policy is not None and policy.mode == "surface"
            if coords is not None and len(current) != len(coords) and not closed_surface:
                raise ValueError(f"Producer particle membership does not match current picks for {name} in {source}")
            if len(set(particles)) != len(particles):
                raise ValueError(f"Duplicate producer particle IDs for {name} in {source}")
            indices = [_spk_index(particle) for particle in particles]
            if block != "tomo-picking-closed" and (None in indices or sorted(indices) != list(range(len(current)))):
                raise ValueError(f"Producer particle IDs do not match current picks for {name} in {source}")
            if not current or policy is None:
                continue
            if policy.mode == "surface":
                raw = [(particle, row, index) for particle, row, index in zip(particles, current, indices)
                       if len(row) != 33 or np.array_equal(np.asarray(row[12:28], float), np.eye(4).ravel())]
                if not raw:
                    continue
                draw_coords = {}
                if closed_surface:
                    pkl = Path(root) / "pkl" / f"{name}.pkl"
                    if pkl.is_file():
                        from pyp.inout.metadata import pyp_metadata

                        metadata = pyp_metadata.LocalMetadata(str(pkl), is_spr=False).data
                    else:
                        metadata = {}
                    flat_names = all(re.fullmatch(re.escape(name) + r"_spk\d+\.rec", particle)
                                     for particle, _, _ in raw)
                    if not flat_names or "vir" in metadata:
                        by_id = _closed_surface_particle_coords(root, name, parameters)
                        missing = [particle for particle, _, _ in raw if particle not in by_id]
                        if missing:
                            raise ValueError(f"Missing closed-surface particle geometry for {name}: {missing}")
                        normal_coords = np.asarray([by_id[particle] for particle, _, _ in raw])
                        draw_coords = by_id
                    else:
                        if coords is None or any(index is None or index >= len(coords) for _, _, index in raw):
                            raise ValueError(f"Cannot map surface particle coordinates for {name} in {source}")
                        normal_coords = np.asarray(coords)[[index for _, _, index in raw], :3]
                        draw_coords = {particle: np.asarray(coords)[index, :3]
                                       for particle, index in zip(particles, indices)
                                       if index is not None and index < len(coords)}
                else:
                    normal_coords = np.asarray(coords)[[index for _, _, index in raw], :3]
                    draw_coords = {particle: np.asarray(coords)[index, :3]
                                   for particle, index in zip(particles, indices)}
                normals = _surface_initial_normals(name, policy, normal_coords)
                in_plane = policy.in_plane and policy.radius > 0 and parameters.get("tomo_pick_method") not in ("pytom", "warp")
                spins = {}
                if in_plane:
                    # Fitted and raw rows share the same pick-set cache key;
                    # fitted rows keep their original pose below.
                    ordered = [(particle, draw_coords[particle]) for particle in particles
                               if particle in draw_coords]
                    identifiers = [particle for particle, _ in ordered]
                    draws = _stack_random_normals(name, parameters, policy,
                                                  np.asarray([coord for _, coord in ordered]), identifiers)
                    spins = dict(zip(identifiers, draws[:, 1]))
                for (particle, row, _), normal in zip(raw, normals):
                    normal[1] = spins.get(particle, 0.)
                    replacements[particle] = [f"{angle:.6f}" for angle in normal]
                continue
            if policy.mode not in ("none", "random"):
                continue
            in_plane = policy.in_plane and policy.radius > 0 and parameters.get("tomo_pick_method") not in ("pytom", "warp")
            if policy.mode == "random" or in_plane:
                if block == "tomo-picking-closed":
                    if coords is None:
                        ordered = particles
                        coords = [row[3:6] for row in current]
                    else:
                        # The model lists spikes by virion, then local spike;
                        # a producer table can contain the same IDs in another order.
                        ordered = sorted(particles, key=lambda particle: tuple(
                            int(index) for index in re.findall(r"_(?:vir|spk)(\d+)", particle)))
                else:
                    ordered = [particle for _, particle in sorted(zip(indices, particles))]
                draws = _stack_random_normals(name, parameters, policy, coords, ordered)
                by_id = dict(zip(ordered, draws))
            for particle, row in zip(particles, current):
                # A nonidentity transform and its original normals are one pose.
                if len(row) == 33 and not np.array_equal(np.asarray(row[12:28], float), np.eye(4).ravel()):
                    continue
                if policy.mode == "random" or in_plane:
                    angles = by_id[particle]
                else:
                    angles = (0., 0., 0.)
                replacements[particle] = [f"{angle:.6f}" for angle in angles]
        if replacements:
            lines = []
            for line in Path(source).read_text().splitlines():
                if line.strip() and not line.lower().startswith("number"):
                    fields = _volume_line_fields(line)
                    angles = replacements.get(Path(fields[-1]).name)
                    if angles is not None:
                        fields[9:12] = angles
                        line = "\t".join(fields)
                lines.append(line)
            prefix = names[0] if len(names) == 1 else parameters["data_set"]
            dest = Path("frealign/initial_orientations") / f"{prefix}_volumes.txt"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", dir=dest.parent, delete=False) as temporary:
                temporary.write("\n".join(lines) + "\n")
            os.replace(temporary.name, dest)
            return str(dest)
    elif is_subvol_extract_block(parent):
        for name in names:
            membership = root / "sva" / f"{name}_extract_particles.txt"
            if membership.is_file():
                expected = set(membership.read_text().splitlines())
                actual = {os.path.basename(row[-1]) for row in series_rows.get(name, [])}
                if actual != expected:
                    raise ValueError(f"Producer particle membership does not match {membership}")
    return source


def _load_series_coordinates(name, parameters, metadata=None):
    """Binned model XYZ in particle order, as saved by the picking block."""
    root = _stack_orientation_root(parameters) or "."
    pkl = Path(root) / "pkl" / f"{name}.pkl"
    if metadata is None and pkl.is_file():
        from pyp.inout.metadata import pyp_metadata

        metadata = pyp_metadata.LocalMetadata(str(pkl), is_spr=False).data
    metadata = metadata or {}
    box = metadata.get("box")
    if box is not None:
        # LocalMetadata.loadModelFile stores the output of imodinfo unchanged.
        return box.to_numpy()[:, :3]
    spk = Path(root) / "mod" / f"{name}.spk"
    if spk.is_file():
        from pyp.inout.utils import pyp_edit_box_files as imod

        coords = imod.coordinates_from_mod_file(str(spk))
        if coords is not None and np.asarray(coords).size:
            return coords[:, :3]
    web = metadata.get("web")
    if isinstance(web, dict) and web.get("spike_coordinates") is not None:
        coords = np.asarray(web["spike_coordinates"], dtype=float)
        if coords.size:
            # Persisted web XYZ / binning matches the imodinfo (box) points.
            # Picking's pre-point2model Y/Z exchange precedes imodtrans -Y -T.
            parent = project_params.load_parameters(root) or {}
            binning = float(parent.get("tomo_rec_binning") or parameters.get("tomo_rec_binning") or 1)
            return coords[:, :3] / binning
        return np.empty((0, 3))
    return None


def _tilt_range(name, parameters):
    root = _stack_orientation_root(parameters) or "."
    pkl = Path(root) / "pkl" / f"{name}.pkl"
    if pkl.is_file():
        try:
            from pyp.inout.metadata import pyp_metadata

            metadata = pyp_metadata.LocalMetadata(str(pkl), is_spr=False)
            if "tlt" in metadata.data:
                tlt = metadata.data["tlt"].to_numpy()
                return float(tlt.min()), float(tlt.max())
        except Exception:
            pass
    return -60.0, 60.0


def write_series_vir_list(name, parameters):
    """Write sva/{name}_vir0000.txt so merge can build frealign/*_volumes.txt."""
    rows = _identity_volume_rows(name, parameters)
    if not rows:
        return None
    Path("sva").mkdir(exist_ok=True)
    return _write_volume_rows(Path("sva") / f"{name}_vir0000.txt", rows)


def stack_extract_alignment_archive(parameters):
    """Refined CSP ``.bz2`` from the upstream block.

    Launch stages that archive into this job's ``frealign/maps`` under the
    parent block's name. Particle stack extraction should read those poses.
    A ``{data_set}_r01_01.bz2`` in the same folder is the identity-alignment
    fallback and is not treated as the upstream archive.
    """
    data_set = str(parameters.get("data_set") or "")
    maps_dir = Path("frealign") / "maps"

    def _foreign(directory):
        if not directory.is_dir():
            return None
        matches = sorted(
            path
            for path in directory.glob("*_r01_[0-9][0-9].bz2")
            if not (data_set and path.name.startswith(data_set + "_"))
        )
        return matches[-1] if matches else None

    producer = _stack_orientation_root(parameters)
    parent = project_params.load_parameters(producer) if producer else None
    policy = resolve_initial_orientation(parameters)
    provided = policy is not None and policy.mode == "provided"
    # A new picker cannot inherit a foreign archive left in this Stack block.
    staged = None if provided or (parent and is_particle_picker(parent.get("micromon_block"))) else _foreign(maps_dir)
    if staged and staged.is_file():
        return staged.resolve()

    cwd = Path(".").resolve()
    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent") or ""):
        if Path(root).resolve() == cwd:
            continue
        parent = project_params.load_parameters(root) or {}
        if provided and _normalize_block_id(parent.get("micromon_block")) == policy.block:
            return None
        latest, _ = project_params.get_latest_refinement_reference(
            root, parfile_compress=True
        )
        if not latest or not str(latest).endswith(".bz2") or not Path(latest).is_file():
            if is_particle_picker(parent.get("micromon_block")):
                return None
            continue
        maps_dir.mkdir(parents=True, exist_ok=True)
        dest = maps_dir / Path(latest).name
        if dest.resolve() != Path(latest).resolve() and not dest.is_file():
            shutil.copy2(latest, dest)
        return dest.resolve() if dest.is_file() else Path(latest).resolve()
    return None


def _drop_identity_alignment_files(parameters):
    """Remove the volumes list and the bz2 built from it.

    Those files replace the upstream CSP poses with identity alignments.
    """
    data_set = str(parameters.get("data_set") or "")
    if not data_set:
        return
    volumes = Path("frealign") / f"{data_set}_original_volumes.txt"
    if volumes.is_file():
        volumes.unlink()
    maps_dir = Path("frealign") / "maps"
    archive = maps_dir / f"{data_set}_r01_01.bz2"
    unpacked = maps_dir / f"{data_set}_r01_01"
    if archive.is_file():
        archive.unlink()
    if unpacked.is_dir():
        shutil.rmtree(unpacked)


def write_stack_extract_volumes(parameters):
    """Write frealign/{data_set}_original_volumes.txt without rebuilding stacks.

    Skipped when the upstream block already produced a refined ``.bz2``.
    """
    archive = stack_extract_alignment_archive(parameters)
    if archive:
        _drop_identity_alignment_files(parameters)
        logger.info(
            "Using upstream alignments %s instead of writing a volumes list",
            archive,
        )
        return None

    Path("frealign").mkdir(exist_ok=True)
    dest = Path("frealign") / f"{parameters['data_set']}_original_volumes.txt"
    policy = resolve_initial_orientation(parameters)
    if policy is not None and policy.mode == "provided":
        source = _provided_volumes_file(parameters)
        names = tilt_series_names(parameters)
        if not names:
            raise ValueError("Cannot validate provided orientations without tilt-series names")
        text = _validate_provided_volume_rows(source, names, parameters)
        with tempfile.NamedTemporaryFile(mode="w", dir=dest.parent, delete=False) as temporary:
            temporary.write(text)
        os.replace(temporary.name, dest)
        logger.info("Wrote %s from provided producer table %s", dest, source)
        return dest
    vir_files = list(Path("sva").glob("*_vir????.txt")) if Path("sva").is_dir() else []
    if not vir_files:
        src = _compatible_stack_volumes(parameters, tilt_series_names(parameters))
        if src:
            if Path(src).resolve() != dest.resolve():
                shutil.copy2(src, dest)
            logger.info("Wrote %s from upstream %s", dest, src)
            return dest
        for name in tilt_series_names(parameters):
            write_series_vir_list(name, parameters)
        vir_files = list(Path("sva").glob("*_vir????.txt")) if Path("sva").is_dir() else []
    if vir_files:
        from pyp_main import generate_list_of_all_subvolumes

        producer_root = _stack_orientation_root(parameters)
        written = generate_list_of_all_subvolumes(parameters)
        if written and Path(written).is_file():
            compatible = _compatible_stack_volumes(
                parameters, tilt_series_names(parameters), source=written,
                producer_root=producer_root,
            )
            if compatible and Path(compatible).resolve() != Path(written).resolve():
                shutil.copy2(compatible, written)
            if not compatible:
                # Replace incompatible raw normals for an explicit none policy.
                # Write directly: the consumed vir-lists may have been symlinks.
                initial_rows = []
                for name in tilt_series_names(parameters):
                    for row in _identity_volume_rows(name, parameters):
                        initial_rows.append((len(initial_rows) + 1, *row[1:]))
                _write_volume_rows(dest, initial_rows)
                return dest
            logger.info("Wrote particle list %s", written)
            return written
    src = _compatible_stack_volumes(parameters, tilt_series_names(parameters))
    if src:
        if Path(src).resolve() != dest.resolve():
            shutil.copy2(src, dest)
        logger.info("Wrote %s from upstream %s", dest, src)
        return dest
    logger.warning("Could not write %s: no particle coordinates or upstream volumes file", dest)
    return None


def _write_series_cistem_from_volumes(name, params, parfile_dir, volumes):
    """Write one series' first-iter cistem pair from volumes.txt."""
    from pyp.inout.metadata.core import tomo_extract_coordinates
    from pyp.postprocess.warptools import _movie_data_extension, _native_alignment_angpix

    if _movie_data_extension(params) == ".eer":
        # This worker reads the already sampled native images, not raw EER.
        params = params.copy()
        params["scope_pixel"] = _native_alignment_angpix(params) / float(params.get("data_bin") or 1)
    _symlink_upstream_tilt_series_assets(params, name)
    allparxs = tomo_extract_coordinates(
        name, params, use_frames=False, show_progress=False
    )
    if not _has_parx_rows(allparxs):
        logger.warning("No particle alignments for %s in %s", name, volumes)
        return
    dest_par = os.path.join(parfile_dir, f"{name}_r01.cistem")
    dest_ext = os.path.join(parfile_dir, f"{name}_r01_extended.cistem")
    allparxs[0].to_binary(dest_par, extended_output=dest_ext)


def write_extract_parfile_from_volumes(parameters):
    """Build ``frealign/maps/{data_set}_r01_01.bz2`` from the extract volumes list.

    Used only when the upstream block has no refined ``.bz2``. The poses Warp
    injects into the Relion STAR then come from ``*_original_volumes.txt``
    (created from picks if that file is missing), converted to first-iter
    cistem binaries and compressed the same way a first CSP merge would.
    """
    from pyp.inout.metadata import frealign_parfile
    from pyp.system import mpi

    volumes = write_stack_extract_volumes(parameters)
    if not volumes or not Path(volumes).is_file():
        raise FileNotFoundError(
            "Cannot write particle alignments: no frealign/*_original_volumes.txt "
            "and no particle coordinates to create one from"
        )

    params = _prepare_stack_extract_parameters(parameters)
    params["refine_parfile_tomo"] = str(Path(volumes).resolve())
    if not params.get("extract_box"):
        pixel = float(params.get("scope_pixel") or 0)
        radius = float(params.get("particle_rad") or 0)
        if pixel > 0 and radius > 0:
            params["extract_box"] = int(round(2 * radius / pixel))
    if not params.get("extract_box"):
        raise ValueError(
            "extract_box is required to turn volumes.txt into a CSP parfile"
        )

    data_set = parameters["data_set"]
    maps_dir = Path("frealign") / "maps"
    parfile_dir = maps_dir / f"{data_set}_r01_01"
    if parfile_dir.exists():
        shutil.rmtree(parfile_dir)
    parfile_dir.mkdir(parents=True, exist_ok=True)

    names = tilt_series_names(parameters)
    if not names:
        raise FileNotFoundError(
            "Cannot write particle alignments: no tilt-series list for this extract block"
        )

    mpi.submit_function_to_workers(
        _write_series_cistem_from_volumes,
        [(name, params, str(parfile_dir), str(volumes)) for name in names],
    )
    wrote = sum(1 for path in parfile_dir.glob("*_r01.cistem") if "_extended" not in path.name)

    if wrote == 0:
        shutil.rmtree(parfile_dir, ignore_errors=True)
        raise FileNotFoundError(
            f"Could not build CSP alignments from {volumes} for any tilt-series"
        )

    archive = maps_dir / f"{data_set}_r01_01.bz2"
    threads = int(
        parameters.get("slurm_warp_tasks")
        or parameters.get("slurm_merge_tasks")
        or parameters.get("slurm_tasks")
        or 1
    )
    cwd = os.getcwd()
    os.chdir(maps_dir)
    try:
        frealign_parfile.Parameters.compress_parameter_file(
            parfile_dir.name, archive.name, threads=threads
        )
    finally:
        os.chdir(cwd)

    if not archive.is_file() or not archive.stat().st_size:
        raise FileNotFoundError(f"Failed to compress particle alignments to {archive}")

    logger.info(
        "Wrote first-iter alignments for %d tilt-series from %s to %s",
        wrote,
        volumes,
        archive,
    )
    return archive.resolve()


def picker_initial_archive(parameters, create_if_missing):
    """Bind the local first-iteration Warp archive to its actual picker inputs.

    Rebuild an unrecorded local archive from the current picker settings.
    The caller resolves fitted upstream archives before this fallback.
    """
    root = _stack_orientation_root(parameters)
    producer = project_params.load_parameters(root) if root else None
    if not producer or not is_particle_picker(producer.get("micromon_block")):
        return None
    archive = Path("frealign/maps") / f"{parameters['data_set']}_r01_01.bz2"
    record = archive.with_suffix(".initial.json")
    policy = resolve_initial_orientation(parameters)
    if policy is None:
        return None
    root = Path(root)
    names = tilt_series_names(parameters)
    inputs = [root / ".pyp_config.toml", *root.glob("frealign/*_volumes.txt"),
              *root.glob("sva/*_vir????.txt"), *root.glob("sva/*_vir????_cut.txt")]
    for name in names:
        inputs.extend((root / "pkl" / f"{name}.pkl", root / "mod" / f"{name}.spk"))
    if policy.mode == "surface" and policy.segmentation_path:
        segmentation = Path(project_params.resolve_path(policy.segmentation_path))
        inputs.extend(segmentation / f"{name}_seg.rec" for name in names)

    def file_stamp(path):
        stat = path.stat()
        return [str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino]

    settings = ("extract_box", "extract_bin", "data_bin", "scope_pixel", "movie_eer_reduce", "scope_cs",
                "scope_voltage", "scope_wgh", "tomo_rec_binning", "tomo_ext_binn",
                "reconstruct_mintilt", "reconstruct_maxtilt", "csp_ctf_handedness", "tomo_pick_method",
                "tomo_vir_rad")
    request = [list(policy), names, [str(parameters.get(key)) for key in settings],
               [file_stamp(path) for path in sorted(inputs) if path.is_file()]]
    if record.is_file() and archive.is_file():
        try:
            saved = json.loads(record.read_text())
        except (ValueError, OSError):
            saved = None
        if saved == [request, file_stamp(archive)]:
            return archive.resolve()
    if not create_if_missing:
        raise FileNotFoundError(f"No matching initial particle archive for {archive}")
    result = write_extract_parfile_from_volumes(parameters)
    with tempfile.NamedTemporaryFile(mode="w", dir=archive.parent, delete=False) as temporary:
        json.dump([request, file_stamp(archive)], temporary)
    os.replace(temporary.name, record)
    return result


def series_star_paths(name):
    return (
        Path("relion") / f"{name}_particles.star",
        Path("relion") / f"{name}_tomograms.star",
    )


def series_star_ready(name):
    particles, tomograms = series_star_paths(name)
    return particles.is_file() and tomograms.is_file()


def _parfile_dir_for_series(parameters, name, allparxs=None):
    """Return a directory that contains only this series' cistem files.

    Split jobs share frealign/maps. GlobalMetadata globs *.cistem in the
    parfile directory, so a shared folder would merge every other series
    into this STAR and assign them sequential film ids.
    """
    dest_dir = Path("frealign") / "maps" / name
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_par = dest_dir / f"{name}_r01.cistem"
    dest_ext = dest_dir / f"{name}_r01_extended.cistem"

    refined, extended = _latest_refined_parfiles(parameters, name)
    if refined:
        if Path(refined).resolve() != dest_par.resolve():
            shutil.copy2(refined, dest_par)
        if extended and os.path.exists(extended):
            if Path(extended).resolve() != dest_ext.resolve():
                shutil.copy2(extended, dest_ext)
        return str(dest_dir)
    if allparxs is not None and _has_parx_rows(allparxs) and hasattr(allparxs[0], "to_binary"):
        allparxs[0].to_binary(str(dest_par), extended_output=str(dest_ext))
        return str(dest_dir)
    return None


def write_series_relion_star(parameters, name, allparxs=None):
    """Write Relion 5 STAR fragments for one tilt-series (split job)."""
    from pyp.inout.metadata import pyp_metadata

    params = _prepare_stack_extract_parameters(parameters)
    _symlink_upstream_tilt_series_assets(params, name)
    parfile = _parfile_dir_for_series(params, name, allparxs)
    if not parfile:
        raise Exception(f"No alignment metadata to write Relion STAR for {name}")

    Path("relion").mkdir(exist_ok=True)
    globalmeta = pyp_metadata.GlobalMetadata(
        params["data_set"],
        params,
        imagelist=[name],
        mode="tomo",
        getpickle=True,
        parfile=parfile,
        path="./pkl",
    )
    globalmeta.meta2Star(
        f"{name}.star",
        [name],
        select=params.get("extract_cls", 1),
        stack="stack.mrc",
        parfile=parfile,
        output_path=".",
        write_optimisation_set=False,
    )
    particles, tomograms = series_star_paths(name)
    if not particles.is_file() or not tomograms.is_file():
        raise FileNotFoundError(f"Particle stack extraction did not write Relion STAR for {name}")
    logger.info("Wrote Relion STAR fragments for %s", name)
    return particles, tomograms


def _split_star_blocks(text):
    blocks = []
    name = None
    current = []
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("data_"):
            if name is not None or current:
                blocks.append((name, "".join(current)))
            name = stripped
            current = [line]
        else:
            current.append(line)
    if name is not None or current:
        blocks.append((name, "".join(current)))
    return blocks


def _parse_star_loop(block_text):
    labels = []
    rows = []
    in_loop = False
    for raw in block_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("data_"):
            continue
        if line.startswith("loop_"):
            in_loop = True
            labels = []
            continue
        if in_loop and line.startswith("_"):
            labels.append(line.split()[0])
            continue
        if in_loop and labels:
            rows.append(line.split())
    return labels, rows


def _write_star_loop(block_name, labels, rows):
    lines = [f"{block_name}\n", "\n", "loop_ \n"]
    for i, label in enumerate(labels, 1):
        lines.append(f"{label} #{i} \n")
    for row in rows:
        lines.append("\t".join(row) + "\n")
    return "".join(lines)


def combine_series_relion_stars(parameters, names):
    """Join per-series Relion STAR fragments the way the old extract_stacks merge did."""
    data_set = parameters.get("data_set") or "extract"
    Path("relion").mkdir(exist_ok=True)
    particle_dest = Path("relion") / f"{data_set}_particles.star"
    tomogram_dest = Path("relion") / f"{data_set}_tomograms.star"
    opt_dest = Path("relion") / "matching_optimisation_set.star"

    global_labels = None
    global_rows = []
    tilt_blocks = []
    general = None
    optics_labels = None
    optics_rows = []
    particle_labels = None
    particle_rows = []

    for index, name in enumerate(names, 1):
        particles, tomograms = series_star_paths(name)
        if not particles.is_file() or not tomograms.is_file():
            raise FileNotFoundError(f"Missing Relion STAR fragments for {name}")

        for block_name, block_text in _split_star_blocks(tomograms.read_text()):
            if block_name == "data_global":
                labels, rows = _parse_star_loop(block_text)
                if global_labels is None:
                    global_labels = labels
                name_i = labels.index("_rlnOpticsGroupName") if "_rlnOpticsGroupName" in labels else None
                for row in rows:
                    row = list(row)
                    if name_i is not None and name_i < len(row):
                        row[name_i] = f"opticsGroup{index}"
                    global_rows.append(row)
            elif block_name and block_name.startswith("data_") and block_name != "data_global":
                tilt_blocks.append(block_text if block_text.endswith("\n") else block_text + "\n")

        for block_name, block_text in _split_star_blocks(particles.read_text()):
            if block_name == "data_general" and general is None:
                general = block_text if block_text.endswith("\n") else block_text + "\n"
            elif block_name == "data_optics":
                labels, rows = _parse_star_loop(block_text)
                if optics_labels is None:
                    optics_labels = labels
                group_i = labels.index("_rlnOpticsGroup") if "_rlnOpticsGroup" in labels else None
                name_i = labels.index("_rlnOpticsGroupName") if "_rlnOpticsGroupName" in labels else None
                for row in rows:
                    row = list(row)
                    if group_i is not None and group_i < len(row):
                        row[group_i] = str(index)
                    if name_i is not None and name_i < len(row):
                        row[name_i] = f"opticsGroup{index}"
                    optics_rows.append(row)
            elif block_name == "data_particles":
                labels, rows = _parse_star_loop(block_text)
                if particle_labels is None:
                    particle_labels = labels
                group_i = labels.index("_rlnOpticsGroup") if "_rlnOpticsGroup" in labels else None
                for row in rows:
                    row = list(row)
                    if group_i is not None and group_i < len(row):
                        row[group_i] = str(index)
                    particle_rows.append(row)

    if not global_labels or not particle_labels:
        raise FileNotFoundError("Per-series Relion STAR fragments were empty")

    # Relion 5.1 stays in the previous 9-column tilt loop unless a blank
    # line separates tables; without it, the next `data_tiltN` is read as a
    # 1-column row ("Expected = 9 Found = 1").
    tilt_text = []
    for block in tilt_blocks:
        if tilt_text and not tilt_text[-1].endswith("\n\n"):
            tilt_text.append("\n")
        tilt_text.append(block if block.endswith("\n") else block + "\n")
    tomogram_dest.write_text(
        _write_star_loop("data_global", global_labels, global_rows)
        + "\n"
        + "".join(tilt_text)
    )
    parts = []
    if general:
        parts.append(general.rstrip() + "\n\n")
    if optics_labels:
        parts.append(_write_star_loop("data_optics", optics_labels, optics_rows) + "\n")
    parts.append(_write_star_loop("data_particles", particle_labels, particle_rows))
    particle_dest.write_text("".join(parts))
    opt_dest.write_text(
        "\n"
        "data_\n"
        "\n"
        f"_rlnTomoParticlesFile   {data_set}_particles.star\n"
        f"_rlnTomoTomogramsFile   {data_set}_tomograms.star\n"
    )
    logger.info("Combined Relion STAR files for %s tilt-series", len(names))
    return opt_dest


def _remove_series_star_fragments(names):
    """Drop per-series STAR leftovers so Relion only sees the combined files."""
    for name in names or []:
        for path in series_star_paths(name):
            if path.is_file():
                path.unlink()


def write_stack_extract_relion_star(parameters, names=None):
    """Write Relion tomography STAR files the way reconstruct.export_enable did.

    One-shot meta2Star for all tilt-series (not a concatenation of split
    fragments). Warp export already writes matching_optimisation_set.star in
    that same layout. Per-series tiltN_*.star leftovers are removed so the
    Relion block does not symlink them in.
    """
    dest = Path("relion") / "matching_optimisation_set.star"
    names = names or tilt_series_names(parameters)
    if dest.is_file():
        _remove_series_star_fragments(names)
        logger.info("Relion optimisation set already present; skipping STAR export")
        link_relion_tomo_movies(parameters, Path("relion"))
        return dest

    if not names:
        raise Exception("No tilt-series found for Relion STAR export")

    present = [name for name in names if series_star_ready(name)]
    if present and len(present) == len(names):
        dest = combine_series_relion_stars(parameters, names)
        _remove_series_star_fragments(names)
        link_relion_tomo_movies(parameters, Path("relion"))
        return dest
    if present:
        missing = [name for name in names if name not in present]
        raise FileNotFoundError(
            "Particle stack extraction is missing Relion STAR fragments for: "
            + ", ".join(missing)
        )

    params = _prepare_stack_extract_parameters(parameters)
    from pyp.inout.metadata.core import (
        export_picking_relion_star,
        export_refinement_relion_star,
        find_upstream_refinement_parfile,
    )

    if find_upstream_refinement_parfile(params):
        export_refinement_relion_star(params, names)
        if not dest.is_file():
            raise FileNotFoundError(
                "Particle stack extraction did not create relion/matching_optimisation_set.star from refined alignments"
            )
        _remove_series_star_fragments(names)
        logger.info("Wrote Relion STAR files from refined alignments for %s tilt-series", len(names))
        link_relion_tomo_movies(parameters, Path("relion"))
        return dest

    export_picking_relion_star(params, names, rebuild_stacks=False)
    if not dest.is_file():
        raise FileNotFoundError(
            "Particle stack extraction did not create relion/matching_optimisation_set.star"
        )
    _remove_series_star_fragments(names)
    logger.info("Wrote Relion STAR files for %s tilt-series", len(names))
    link_relion_tomo_movies(parameters, Path("relion"))
    return dest


def add_relion_angle_priors():
    """Use the exported particle angles as tilt and psi prior centers."""
    ios = Path("relion/matching_optimisation_set.star")
    text = ios.read_text()
    match = re.search(r"(?m)^\s*_rlnTomoParticlesFile\s+(\S+)", text)
    if not match:
        raise ValueError(f"Missing particle STAR in {ios}")
    source = ios.parent / match.group(1).strip("\"'")
    blocks = _split_star_blocks(source.read_text())

    for i, (name, block) in enumerate(blocks):
        if name == "data_particles":
            labels, rows = _parse_star_loop(block)
            break
    else:
        raise ValueError(f"Missing data_particles in {source}")

    missing = [angle for angle in ("Tilt", "Psi") if f"_rlnAngle{angle}Prior" not in labels]
    if not missing:
        return
    if "_rlnTomoSubtomogramRot" in labels:
        logger.warning("Skipping angle priors for particle-relative orientations in %s", source)
        return
    if not rows or any(len(row) != len(labels) for row in rows):
        raise ValueError(f"Invalid particles in {source}")

    for angle in missing:
        column = labels.index(f"_rlnAngle{angle}")
        labels.append(f"_rlnAngle{angle}Prior")
        for row in rows:
            row.append(row[column])
    blocks[i] = (name, _write_star_loop(name, labels, rows))

    output = ios.parent / f"{source.stem}_with_priors.star"
    if output.exists():
        raise FileExistsError(output)
    output.write_text("".join(block for _, block in blocks))
    updated = ios.with_name("matching_optimisation_set.tmp.star")
    updated.write_text(text[:match.start(1)] + output.name + text[match.end(1):])
    updated.replace(ios)


def merge_stack_extract(parameters, keep_gallery=False):
    """Check per-series stacks and return missing names so failed splits can retry.

    Split jobs already wrote the stacks (and any per-series metadata). Merge must
    not rebuild stacks. After all series are ready it writes the volumes list,
    Relion STAR files, and gallery.
    """
    names = tilt_series_names(parameters)
    missing = missing_names(names, stack_ready)
    if missing:
        return missing
    write_stack_extract_volumes(parameters)
    write_stack_extract_relion_star(parameters, names)
    add_relion_angle_priors()
    write_tomo_stack_gallery(keep_existing=keep_gallery)
    return None


def finalize_warp_stack_extract(parameters):
    """Write preview gallery after the single Warp export job."""
    write_stack_extract_relion_star(parameters)
    add_relion_angle_priors()
    write_tomo_stack_gallery()


def _volume_line_fields(line):
    text = line.rstrip("\n")
    if "\t" in text:
        return text.split("\t")
    return text.split()


def _extracted_particle_names(series_names=None):
    """Use each successful split's list, with file/log fallback for older splits."""
    sva = Path("sva")
    if series_names is None:
        series_names = {_particle_series(path.name) for path in sva.glob("*_spk*.rec")}
    particles = set()
    for series in series_names:
        membership = sva / f"{series}_extract_particles.txt"
        if membership.with_suffix(".pending").exists():
            continue
        if membership.is_file():
            particles.update(membership.read_text().splitlines())
        elif "No particle coordinates available" not in _split_log_text(series):
            legacy = sva / f"{series}_vir0000.txt"
            if not legacy.is_file() or legacy.stat().st_size:
                particles.update(path.name for path in sva.glob(f"{series}_spk*.rec"))
    return particles


def _write_subvol_membership(project_path, name, paths):
    """Publish this split's exact population, including an empty result."""
    dest = Path(project_path) / "sva" / f"{name}_extract_particles.txt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(".tmp")
    temporary.write_text("".join(f"{Path(path).name}\n" for path in paths))
    temporary.replace(dest)
    pending = dest.with_suffix(".pending")
    if pending.exists():
        pending.unlink()


# normalX through matrix[15]. pos/geom stay with the extracted box.
_ORIENTATION_START = 9
_ORIENTATION_END = 28


def _particle_series(name):
    stem = Path(name).name
    if "." in stem:
        stem = stem.rsplit(".", 1)[0]
    stem = re.sub(r"_vir\d+", "", stem)
    stem = re.sub(r"_spk\d+$", "", stem)
    return stem


def _spk_index(name):
    match = re.search(r"_spk(\d+)", Path(name).name)
    if not match:
        return None
    return int(match.group(1))


def _copy_orientations(dest, src):
    end = min(len(dest), len(src), _ORIENTATION_END)
    if end <= _ORIENTATION_START:
        return list(dest)
    copied = list(dest)
    copied[_ORIENTATION_START:end] = src[_ORIENTATION_START:end]
    return copied


def write_imported_volumes(parameters):
    """Write poses for successfully imported series without changing source files."""
    from pyp.system.parent_micrographs import (
        build_cross_parent_micrograph_rename_map,
        load_parent_micrograph_stems,
    )
    from pyp.inout.metadata import pyp_metadata

    parents = project_params.resolve_path_list(parameters.get("data_parent") or "")
    stems = load_parent_micrograph_stems(parents)
    renames = build_cross_parent_micrograph_rename_map(parents, stems)
    films = Path(f"{parameters['data_set']}.films")
    if not films.is_file():
        raise FileNotFoundError(f"Missing successful-series list {films}")
    selected = [line.strip() for line in films.read_text().splitlines() if line.strip()]
    if len(selected) != len(set(selected)):
        raise ValueError(f"Duplicate series in {films}")
    selected = set(selected)
    output_rows = []
    seen = set()
    handled = set()
    for parent in parents:
        root = Path(parent)
        source_params = project_params.load_parameters(root) or {}
        source = root / "frealign" / f"{source_params.get('data_set', root.name)}_original_volumes.txt"
        if not source.is_file():
            tables = sorted(root.glob("frealign/*_original_volumes.txt"))
            if len(tables) > 1:
                raise ValueError(f"Ambiguous imported particle orientations in {root}")
            source = tables[0] if tables else None
        by_series = {}
        source_header = False
        if source is not None:
            for line in source.read_text().splitlines():
                if line.lower().startswith("number"):
                    source_header = True
                if line.strip() and not line.lower().startswith("number"):
                    row = _volume_line_fields(line)
                    by_series.setdefault(_particle_series(row[-1]), []).append(row)
        for original in sorted(stems.get(str(root.resolve()), ())):
            name = renames.get(str(root.resolve()), {}).get(original, original)
            if name not in selected:
                continue
            if name in handled:
                raise ValueError(f"Ambiguous imported series {name}")
            handled.add(name)
            context = dict(parameters, data_parent=str(root), micromon_block="tomo-stack-extract")
            local_pkl = Path("pkl") / f"{name}.pkl"
            source_pkl = root / "pkl" / f"{original}.pkl"
            if not local_pkl.is_file() or not source_pkl.is_file():
                raise FileNotFoundError(f"Missing imported or source metadata for {name}")
            metadata = pyp_metadata.LocalMetadata(str(local_pkl), is_spr=False).data
            source_metadata = pyp_metadata.LocalMetadata(str(source_pkl), is_spr=False).data
            vir = source_metadata.get("vir")
            kind = "vir" if vir is not None and len(vir) else "box" if "box" in source_metadata else None
            if kind is None and _explicit_empty_pick_coordinates(source_metadata) and _explicit_empty_pick_coordinates(metadata):
                local_coords = source_coords = np.empty((0, 3))
            elif kind is None or kind not in metadata:
                raise ValueError(f"Missing particle coordinate metadata for {name}")
            else:
                local_coords = np.asarray(metadata[kind], dtype=float)[:, :3]
                source_coords = np.asarray(source_metadata[kind], dtype=float)[:, :3]
            if (kind == "box" and len(source_coords)
                    and _normalize_block_id(source_params.get("micromon_block")) == "tomo-particles-eval"
                    and (_explicit_empty_pick_coordinates(source_metadata) or _explicit_empty_pick_coordinates(metadata))):
                raise ValueError(f"Conflicting empty and nonempty particle metadata for {name}")
            if (local_coords.shape != source_coords.shape or not np.isfinite(source_coords).all()
                    or not np.isfinite(local_coords).all()
                    or not np.allclose(local_coords, source_coords, rtol=0, atol=1e-4)):
                raise ValueError(f"Imported particles do not match their source for {name}")
            rows = by_series.get(original)
            if not rows:
                # Surface pickers can retain per-virion producer tables without
                # an aggregated original_volumes file.
                rows = []
                for table in sorted(root.glob(f"sva/{original}_vir????.txt")):
                    rows.extend(_volume_line_fields(line) for line in table.read_text().splitlines()
                                if line.strip() and not line.lower().startswith("number"))
            empty_provided = (not rows and not len(source_coords) and source_header
                              and _normalize_block_id(source_params.get("micromon_block"))
                              in ("tomo-merge-particles", "tomo-picking-open"))
            if not rows and not empty_provided:
                # Modern pickers can supply coordinates and a surface policy
                # without having extracted any 3D volumes themselves.
                policy = initial_orientation_for_block(source_params)
                if _normalize_block_id(source_params.get("micromon_block")) in ("tomo-merge-particles", "tomo-picking-open"):
                    raise ValueError(f"Missing source orientation rows for {name}")
                if policy is None:
                    # A legacy coordinate-only source has no picker policy to
                    # resolve. Preserve its existing random and spin switches.
                    orientation_keys = ("tomo_pick_normals", "detect_nn3d_normals",
                                        "detect_milo_normals", "detect_fulltilt_normals",
                                        "tomo_srf_normals")
                    if any(source_params.get(key) == "surface" for key in orientation_keys):
                        raise ValueError(f"Missing requested surface orientations for {name}")
                    legacy = dict(source_params)
                    for key in ("tomo_vir_rad", "tomo_spk_rad", "tomo_pick_rad"):
                        legacy[key] = _positive_radius(legacy, (key,))
                    legacy.setdefault("tomo_spk_rand", False)
                    randomize = _legacy_random_out_of_plane(legacy)
                    spin = ((legacy.get("tomo_vir_rad", 0) > 0 and legacy.get("tomo_vir_detect_rand"))
                            or (legacy.get("tomo_spk_rad", 0) > 0 and legacy.get("tomo_spk_rand"))
                            or (legacy.get("tomo_pick_rad", 0) > 0 and legacy.get("tomo_pick_rand")))
                    radius = _positive_radius(legacy, ("tomo_vir_rad", "tomo_spk_rad", "tomo_pick_rad"))
                    policy = InitialOrientation(source_params.get("micromon_block", ""),
                                                "random" if randomize else "none", "", False,
                                                bool(spin), radius)
                    context["tomo_pick_method"] = legacy.get("tomo_pick_method")
                if policy.mode == "virion":
                    raise ValueError(f"Missing source orientation rows for {name}")
                rows = [list(map(str, row)) for row in _identity_volume_rows(original, context, policy=policy)]
            _validate_particle_orientation_membership(original, rows, source_metadata, root, parameters)
            for source_row in rows:
                row = list(source_row)
                particle = Path(row[-1]).name
                dest_particle = name + particle[len(original):]
                if dest_particle in seen or len(row) not in (13, 33):
                    raise ValueError(f"Invalid or duplicate imported particle: {dest_particle}")
                if len(row) == 13:
                    row = [*row[:12], *map(str, np.eye(4).ravel()), 1, 1, 1, 0, row[-1]]
                if not np.isfinite(np.asarray(row[9:28], dtype=float)).all():
                    raise ValueError(f"Nonfinite imported particle orientation: {dest_particle}")
                row[0] = len(output_rows) + 1
                source_particle = Path(source_row[-1])
                if not source_particle.is_absolute():
                    source_particle = root / "sva" / source_particle.name
                # Preserve usable source references when no rename is needed.
                # A renamed row is a metadata reference until extraction creates it.
                row[-1] = str(source_particle.resolve() if name == original and source_particle.is_file()
                              else Path.cwd() / "sva" / dest_particle)
                output_rows.append(row)
                seen.add(dest_particle)
    if selected != handled:
        raise ValueError(f"Cannot identify source for imported series: {sorted(selected - handled)}")
    dest = Path("frealign") / f"{parameters['data_set']}_original_volumes.txt"
    dest.parent.mkdir(exist_ok=True)
    header = ("number\tlwedge\tuwedge\tposX\tposY\tposZ\tgeomX\tgeomY\tgeomZ\t"
              "normalX\tnormalY\tnormalZ\t" + "\t".join(f"matrix[{i}]" for i in range(16))
              + "\tmagnification[0]\tmagnification[1]\tmagnification[2]\tcutOffset\tfilename\n")
    with tempfile.NamedTemporaryFile(mode="w", dir=dest.parent, delete=False) as temporary:
        temporary.write(header)
        temporary.writelines("\t".join(map(str, row)) + "\n" for row in output_rows)
        temp_path = temporary.name
    os.replace(temp_path, dest)
    return dest


def _local_extract_rows():
    """Rows written by extract_spk_direct into sva/{series}_vir0000.txt."""
    rows = []
    sva = Path("sva")
    if not sva.is_dir():
        return rows
    for path in sorted(sva.glob("*_vir????.txt")):
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip() or line.lower().startswith("number"):
                continue
            fields = _volume_line_fields(line)
            if len(fields) < 2 or "_spk" not in os.path.basename(fields[-1]):
                continue
            rows.append(fields)
    return rows


def _parent_volumes_files(parameters):
    """Populated frealign/*_volumes.txt from the nearest ancestor that has one."""
    cwd = Path(".").resolve()
    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent") or ""):
        if Path(root).resolve() == cwd:
            continue
        matches = sorted(Path(root).glob("frealign/*_volumes.txt"))
        populated = [
            path for path in matches if path.is_file() and _volumes_has_particles(path)
        ]
        if populated:
            return populated
    return []


def _provided_subvol_rows(parameters, source, extracted):
    """Match supplied identities, using full native cut metadata for virions."""
    names = sorted({_particle_series(p) for p in extracted})
    if not names:
        return []
    _validate_provided_volume_rows(source, names, parameters)
    parents = {}
    for line in Path(source).read_text().splitlines():
        if not line.strip() or line.lower().startswith("number"):
            continue
        row = _volume_line_fields(line)
        stem = Path(row[-1]).stem
        if _particle_series(stem) in names:
            parents[stem] = row
    local = {}
    for row in _local_extract_rows():
        stem = Path(row[-1]).stem
        if stem in local:
            raise ValueError(f"Duplicate extracted particle identity {stem}")
        local[stem] = row
    virion_maps = {}
    root = Path(source).parent.parent
    for series in names:
        native_stems = [stem for stem in parents if re.fullmatch(re.escape(series) + r"_vir\d+_spk\d+", stem)]
        if not native_stems:
            continue
        pkl = root / "pkl" / f"{series}.pkl"
        if not pkl.is_file():
            raise FileNotFoundError(f"Missing particle metadata for {series}: {pkl}")
        from pyp.inout.metadata import pyp_metadata

        metadata = pyp_metadata.LocalMetadata(str(pkl), is_spr=False).data
        vir = metadata.get("vir")
        if (vir is None or not len(vir)) and metadata.get("box") is not None:
            box_count = len(metadata["box"])
            mapping = {}
            for stem in native_stems:
                match = re.fullmatch(re.escape(series) + r"_vir0000_spk(\d+)", stem)
                if not match or int(match.group(1)) >= box_count:
                    raise ValueError(f"Invalid open-surface particle identity {stem}")
                flat = f"{series}_spk{int(match.group(1)):04d}"
                if flat in mapping:
                    raise ValueError(f"Duplicate open-surface particle identity {flat}")
                mapping[flat] = stem
            virion_maps[series] = mapping
            continue
        positions = _closed_surface_particle_coords(root, series, parameters)
        box = metadata.get("box")
        if box is not None and len(box):
            coords = np.asarray(box, dtype=float)
        else:
            model = root / "mod" / f"{series}.spk"
            if not model.is_file():
                raise ValueError(f"Cannot validate native-to-flat particle coordinates for {series}")
            from pyp.inout.utils import pyp_edit_box_files as imod

            coords = np.asarray(imod.coordinates_from_mod_file(str(model)), dtype=float)
        if coords.ndim != 2 or coords.shape[1] < 3 or not np.isfinite(coords[:, :3]).all():
            raise ValueError(f"Invalid particle coordinates for {series}")
        coords = coords[:, :3]
        grouped = {}
        for particle, position in positions.items():
            grouped.setdefault(tuple(np.asarray(position, dtype=float)), []).append(Path(particle).stem)
        mapping = {}
        for group in grouped.values():
            native = [p for p in group if re.fullmatch(re.escape(series) + r"_vir\d+_spk\d+", p)]
            flat = [p for p in group if re.fullmatch(re.escape(series) + r"_spk\d+", p)]
            if len(native) != 1 or len(flat) != 1:
                raise ValueError(f"Ambiguous native-to-flat particle mapping for {series}")
            index = _spk_index(flat[0])
            if index is None or index >= len(coords) or not np.allclose(
                coords[index], np.asarray(positions[flat[0] + ".rec"], dtype=float), rtol=0, atol=1e-4
            ):
                raise ValueError(f"Native-to-flat particle coordinates do not match for {flat[0]}")
            mapping[flat[0]] = native[0]
        virion_maps[series] = mapping
    kept = []
    seen = set()
    for particle in sorted(extracted):
        stem = Path(particle).stem
        series = _particle_series(stem)
        source_stem = stem if stem in parents else virion_maps.get(series, {}).get(stem)
        if source_stem is None or source_stem not in parents:
            raise ValueError(f"No provided particle orientation matches {particle}")
        if source_stem in seen:
            raise ValueError(f"Provided particle orientation used more than once: {source_stem}")
        base = local.get(stem)
        if base is None:
            raise ValueError(f"Missing extraction row for {particle}. Rerun Sub-volume Extraction.")
        if len(base) != len(parents[source_stem]):
            raise ValueError(f"Incompatible provided orientation row for {particle}")
        fields = _copy_orientations(base, parents[source_stem])
        path = Path("sva") / particle
        if path.is_file():
            fields[-1] = str(path.resolve())
        fields[0] = str(len(kept) + 1)
        kept.append("\t".join(fields))
        seen.add(source_stem)
    return kept



def write_subvol_volumes_from_parent(parameters, extracted=None):
    """Write this block's volumes list from the parent file of the same kind.

    Sub-volume extraction keeps the parent orientations unless surface normals
    were recalculated during extraction.
    Closed-surface picking names those particles ``{series}_vir####_spk####.mrc``
    while extraction writes ``{series}_spk####.rec`` in the same series order, so
    a basename match is not enough.
    """
    policy = resolve_initial_orientation(parameters)
    if policy is not None and policy.mode == "provided":
        source = _provided_volumes_file(parameters)
        if extracted is None:
            extracted = _extracted_particle_names(tilt_series_names(parameters) or None)
        kept = _provided_subvol_rows(parameters, source, extracted)
        header = next((line for line in source.read_text().splitlines() if line.lower().startswith("number")), None)
        if header is None:
            raise ValueError(f"Provided orientations have no header: {source}")
        Path("frealign").mkdir(exist_ok=True)
        dest = Path("frealign") / f"{parameters['data_set']}_original_volumes.txt"
        with tempfile.NamedTemporaryFile(mode="w", dir=dest.parent, delete=False) as temporary:
            temporary.write(header + "\n" + "\n".join(kept) + ("\n" if kept else ""))
        os.replace(temporary.name, dest)
        return dest
    sources = _parent_volumes_files(parameters)
    if not sources:
        return None
    keep_local_orientations = policy is not None and policy.mode in ("none", "random", "surface")
    if extracted is None:
        extracted = _extracted_particle_names(tilt_series_names(parameters) or None)
    header = None
    parent_rows = []
    by_series = {}
    for source in sources:
        for line in source.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            if line.lower().startswith("number"):
                if header is None:
                    header = line
                continue
            fields = _volume_line_fields(line)
            if len(fields) < 2:
                continue
            particle = os.path.basename(fields[-1])
            if not particle:
                continue
            parent_rows.append(fields)
            by_series.setdefault(_particle_series(particle), []).append(fields)
    if not parent_rows:
        return None

    local_by_name = {}
    for fields in _local_extract_rows():
        local_by_name.setdefault(os.path.basename(fields[-1]), fields)

    kept = []
    seen = set()

    def emit(parent_fields, particle):
        if not particle or particle in seen:
            return
        if particle not in extracted:
            return
        base = local_by_name.get(particle)
        if base is None:
            raise ValueError(f"Missing extraction row for {particle}. Rerun Sub-volume Extraction.")
        fields = list(base) if keep_local_orientations else _copy_orientations(base, parent_fields)
        local = Path("sva") / particle
        if local.is_file():
            fields[-1] = str((Path.cwd() / local).resolve())
        fields[0] = str(len(kept) + 1)
        kept.append("\t".join(fields))
        seen.add(particle)

    for fields in parent_rows:
        emit(fields, os.path.basename(fields[-1]))

    remaining = {}
    for particle in extracted:
        if particle in seen:
            continue
        remaining.setdefault(_particle_series(particle), []).append(particle)
    for series_name in sorted(remaining):
        series_rows = by_series.get(series_name) or []
        for particle in sorted(
            remaining[series_name],
            key=lambda name: _spk_index(name) if _spk_index(name) is not None else 10**9,
        ):
            index = _spk_index(particle)
            # Closed-surface parents number picks across virions. Ordinary
            # per-series rows are matched by filename, never by list position.
            if (index is not None and index < len(series_rows)
                    and re.search(r"_vir\d+_spk\d+", Path(series_rows[index][-1]).name)):
                emit(series_rows[index], particle)
            elif particle in local_by_name:
                emit(local_by_name[particle], particle)
            else:
                raise ValueError(f"Missing extraction row for {particle}. Rerun Sub-volume Extraction.")

    if not kept:
        logger.warning(
            "Parent volumes file(s) %s had no rows for the particles extracted here",
            ", ".join(path.name for path in sources),
        )
    Path("frealign").mkdir(exist_ok=True)
    dest = Path("frealign") / f"{parameters['data_set']}_original_volumes.txt"
    if header is None:
        header = (
            "number\tlwedge\tuwedge\tposX\tposY\tposZ\tgeomX\tgeomY\tgeomZ\t"
            "normalX\tnormalY\tnormalZ\tfilename"
        )
    dest.write_text(header + "\n" + "\n".join(kept) + "\n")
    logger.info(
        "Wrote %s with %s line(s) from %s",
        dest.name,
        len(kept),
        ", ".join(path.name for path in sources),
    )
    return dest


def merge_subvol_extract(parameters, keep_gallery=False):
    names = tilt_series_names(parameters)
    missing = missing_names(names, subvol_ready)
    if missing:
        return missing
    Path("frealign").mkdir(exist_ok=True)
    particles = _extracted_particle_names(names)
    written = write_subvol_volumes_from_parent(parameters, particles)
    if not written:
        from pyp_main import generate_list_of_all_subvolumes

        written = generate_list_of_all_subvolumes(parameters, particle_names=particles)
    _publish_subvol_particle_count(written)
    write_subvol_gallery(keep_existing=keep_gallery, particle_names=particles)
    return None


def _publish_subvol_particle_count(path):
    """Send the volumes-file row count so the website does not list sva/."""
    if not path:
        return
    volumes = Path(path)
    if not volumes.is_file():
        return
    count = 0
    with volumes.open(encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            text = line.strip()
            if text and not text.lower().startswith("number"):
                count += 1
    try:
        from pyp.system.db_comm import save_particle_count_to_website

        save_particle_count_to_website(count, allow_zero=True)
    except Exception:
        logger.warning("Could not publish sub-volume count %s", count, exc_info=True)
