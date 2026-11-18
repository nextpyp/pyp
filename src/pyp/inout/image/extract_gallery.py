"""Merge-job preview tiles for particle and sub-volume extraction."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

from pyp.inout.image import img2webp, mrc, writepng
from pyp.system.logging import logger
from pyp.system.utils import get_imod_path
from pyp.system import local_run
from pyp.system.wrapper_functions import avgstack

GALLERY_LIST = Path("webp") / "extract_gallery.txt"
MONTAGE_NAME = "extract_gallery.webp"
STACK_AVG_SUFFIX = "_stack_avg.webp"
ZPROJ_SUFFIX = "_zproj.webp"
MAX_AVERAGES = 10
MONTAGE_COLS = 3
MONTAGE_ROWS = 2
MAX_THUMBNAILS = MONTAGE_COLS * MONTAGE_ROWS


def gallery_list_path(project_dir=None):
    root = Path(project_dir) if project_dir else Path(".")
    return root / GALLERY_LIST


def delete_gallery_list(project_dir=None):
    path = gallery_list_path(project_dir)
    if path.is_file():
        path.unlink()


def read_gallery_names(project_dir=None):
    path = gallery_list_path(project_dir)
    if not path.is_file():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def write_gallery_names(names, project_dir=None):
    path = gallery_list_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(names) + ("\n" if names else ""))


def _stack_mean(path):
    data = mrc.read(str(path))
    if data is None:
        return None
    array = np.asarray(data)
    if array.ndim == 2:
        return array
    if array.ndim >= 3:
        return array.mean(axis=0)
    return None


def _avgstack_section_range(path):
    """IMOD avgstack '/' averages every section in the file.

    The 250-section preview cap is temporarily disabled.
    """
    return "/"


def _path_ready(path):
    path = Path(path)
    return path.is_file() or path.is_dir()


def _warp_series_projection(directory):
    """Mean of every particle's tilt average in a Warp particleseries folder."""
    directory = Path(directory)
    if directory.is_file():
        directory = directory.parent
    total = None
    count = 0
    for stack in sorted(directory.glob(f"{directory.name}_*.mrcs")):
        try:
            image = _stack_mean(stack)
        except Exception:
            logger.warning("Skipping Warp particle stack %s", stack, exc_info=True)
            continue
        if image is None:
            continue
        array = np.asarray(image, dtype=np.float64)
        if array.ndim != 2:
            logger.warning("Skipping Warp particle stack %s: expected a 2D projection", stack)
            continue
        if total is None:
            total = np.zeros(array.shape, dtype=np.float64)
        elif array.shape != total.shape:
            logger.warning(
                "Skipping Warp particle stack %s with shape %s (expected %s)",
                stack,
                array.shape,
                total.shape,
            )
            continue
        total += array
        count += 1
    if count == 0:
        return None
    logger.info(
        "Warp extract preview %s: averaged %s particle stack(s)",
        directory.name,
        count,
    )
    return total / count


def _tomo_stack_preview(path):
    path = Path(path)
    if path.is_dir():
        return _warp_series_projection(path)
    return _avgstack_mean(path)


def _avgstack_mean(path):
    """Average a particle stack with IMOD avgstack."""
    path = Path(path)
    if not path.is_file():
        return None
    dest = path.with_name(f"{path.stem}_gallery_avg.mrc")
    sections = _avgstack_section_range(path)
    try:
        output, error = avgstack(str(path), str(dest), sections)
        if not dest.is_file():
            logger.warning(
                "avgstack failed for %s (%s): %s",
                path,
                sections,
                error or output,
            )
            return None
        return _stack_mean(dest)
    finally:
        if dest.is_file():
            dest.unlink()


def _z_projection(path):
    path = Path(path)
    if path.suffix.lower() in {".mrc", ".mrcs"}:
        data = mrc.read(str(path))
        if data is None:
            return None
        array = np.asarray(data)
        if array.ndim == 2:
            return array
        if array.ndim >= 3:
            return array.mean(axis=0)
        return None

    proj = path.with_name(path.stem + "_zproj.mrc")
    command = (
        f"{get_imod_path()}/bin/xyzproj -input '{path}' -axis Y "
        f"-angles 0,0,0 -output '{proj}'"
    )
    local_run.run_shell_command(command)
    if not proj.is_file():
        return None
    try:
        return _stack_mean(proj)
    finally:
        try:
            proj.unlink()
        except OSError:
            pass


def _write_webp(image, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    png = dest.with_suffix(".png")
    writepng(np.asarray(image), str(png))
    img2webp(str(png), str(dest))
    if png.is_file():
        png.unlink()


def _rescale01(image):
    data = np.asarray(image, dtype=np.float64)
    if data.ndim > 2:
        data = data.reshape(-1, data.shape[-2], data.shape[-1]).mean(axis=0)
    span = float(data.max() - data.min())
    if span > np.finfo(float).eps:
        return (data - data.min()) / span
    return np.zeros(data.shape, dtype=np.float64)


def _write_montage(images, dest, cols=MONTAGE_COLS, rows=MONTAGE_ROWS):
    """Compose a 2x3 (or smaller) montage from independently scaled tiles."""
    tiles = [_rescale01(image) for image in images[: cols * rows]]
    if not tiles:
        return
    height = max(tile.shape[0] for tile in tiles)
    width = max(tile.shape[1] for tile in tiles)
    canvas = np.zeros((height * rows, width * cols), dtype=np.float64)
    for index, tile in enumerate(tiles):
        row, col = divmod(index, cols)
        th, tw = tile.shape
        y0 = row * height + (height - th) // 2
        x0 = col * width + (width - tw) // 2
        canvas[y0 : y0 + th, x0 : x0 + tw] = tile
    _write_webp(canvas, dest)


def collect_spa_stack_candidates(project_dir=None):
    root = Path(project_dir) if project_dir else Path(".")
    folder = root / "relion" / "Extract" / "Micrographs"
    found = []
    if folder.is_dir():
        for path in sorted(folder.glob("*.mrcs")):
            found.append((path.stem, path))
    return found


def collect_tomo_stack_candidates(project_dir=None):
    root = Path(project_dir) if project_dir else Path(".")
    found = []
    native = root / "relion" / "stacks"
    if native.is_dir():
        for path in sorted(native.glob("*_stack.mrcs")):
            name = path.name[: -len("_stack.mrcs")]
            prefix, sep, suffix = name.rpartition("_p")
            if sep and prefix and suffix.isdigit():
                continue
            found.append((name, path))
    if found:
        return found
    warp_root = root / "warp" / "warp_tiltseries" / "particleseries"
    if warp_root.is_dir():
        for tilt_dir in sorted(p for p in warp_root.iterdir() if p.is_dir()):
            if any(tilt_dir.glob(f"{tilt_dir.name}_*.mrcs")):
                found.append((tilt_dir.name, tilt_dir))
    return found


def collect_subvol_candidates(project_dir=None):
    root = Path(project_dir) if project_dir else Path(".")
    found = []
    sva = root / "sva"
    if not sva.is_dir():
        return found
    volumes = [path for path in sva.glob("*.rec") if "_spk" in path.name]
    by_name = {}
    for path in volumes:
        name = path.stem
        if name.endswith("_stack"):
            name = name[: -len("_stack")]
        by_name.setdefault(name, path)
    return sorted(by_name.items())


def _choose_names(candidates, keep_existing, project_dir=None):
    available = {name: path for name, path in candidates if _path_ready(path)}
    if not available:
        return []
    if keep_existing:
        existing = [name for name in read_gallery_names(project_dir) if name in available]
        if existing:
            return existing
    names = list(available)
    k = min(MAX_AVERAGES, len(names))
    return random.sample(names, k)


def write_extract_gallery(candidates, suffix, projector, keep_existing=False, project_dir=None):
    """Write up to ten preview webps, a 2x3 thumbnail montage, and extract_gallery.txt.

    keep_existing is True only for merge retries in the same run.
    """
    chosen = _choose_names(candidates, keep_existing, project_dir)
    webp_dir = (Path(project_dir) if project_dir else Path(".")) / "webp"
    webp_dir.mkdir(parents=True, exist_ok=True)
    written = []
    images = []
    lookup = {name: path for name, path in candidates}
    for name in chosen:
        path = lookup.get(name)
        if path is None or not _path_ready(path):
            continue
        image = projector(path)
        if image is None:
            logger.warning("Skipping extract gallery tile %s: no image from %s", name, path)
            continue
        dest = webp_dir / f"{name}{suffix}"
        try:
            _write_webp(image, dest)
        except Exception:
            logger.warning("Failed to write extract gallery tile %s", dest, exc_info=True)
            continue
        written.append(name)
        images.append(image)
    write_gallery_names(written, project_dir)
    montage = webp_dir / MONTAGE_NAME
    if images:
        try:
            _write_montage(images, montage)
        except Exception:
            logger.warning("Failed to write extract gallery montage %s", montage, exc_info=True)
    elif montage.is_file():
        montage.unlink()
    _publish_gallery_summary(written, project_dir)
    return written


def _publish_gallery_summary(names, project_dir=None):
    """Send gallery names and per-tile particle counts so project load skips the directory."""
    root = Path(project_dir) if project_dir else Path(".")
    counts = [_gallery_particle_count(root, name) for name in names]
    montage = (root / "webp" / MONTAGE_NAME).is_file()
    try:
        from pyp.system.db_comm import save_block_summary_to_website
        save_block_summary_to_website(gallery={
            "names": list(names),
            "particle_counts": counts,
            "has_montage": montage,
        })
    except Exception:
        logger.warning("Failed to send extract gallery summary to the website", exc_info=True)


def _gallery_particle_count(root, name):
    candidates = [
        root / "relion" / "Extract" / "Micrographs" / f"{name}_extract.star",
        root / "relion" / f"{name}_particles.star",
        root / "Extract" / "Micrographs" / f"{name}_extract.star",
        root / f"{name}_particles.star",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        counted = _count_named_star_rows(path)
        if counted > 0:
            return counted
    return 0


def _count_named_star_rows(path):
    count = 0
    current = ""
    in_loop = False
    headers_done = False
    with open(path) as handle:
        for line in handle:
            trimmed = line.strip()
            if trimmed.startswith("data_"):
                current = trimmed[5:]
                in_loop = False
                headers_done = False
                continue
            if current not in ("particles", "images") and not current.endswith("_particles"):
                continue
            if trimmed == "loop_":
                in_loop = True
                headers_done = False
                continue
            if in_loop and trimmed.startswith("_"):
                headers_done = True
                continue
            if in_loop and headers_done and trimmed and not trimmed.startswith("#"):
                count += 1
    return count


def write_spa_extract_gallery(keep_existing=False, project_dir=None):
    return write_extract_gallery(
        collect_spa_stack_candidates(project_dir),
        STACK_AVG_SUFFIX,
        _stack_mean,
        keep_existing=keep_existing,
        project_dir=project_dir,
    )


def write_tomo_stack_gallery(keep_existing=False, project_dir=None):
    return write_extract_gallery(
        collect_tomo_stack_candidates(project_dir),
        STACK_AVG_SUFFIX,
        _tomo_stack_preview,
        keep_existing=keep_existing,
        project_dir=project_dir,
    )


def write_subvol_gallery(keep_existing=False, project_dir=None, particle_names=None):
    candidates = collect_subvol_candidates(project_dir)
    if particle_names is not None:
        candidates = [(name, path) for name, path in candidates if path.name in particle_names]
    return write_extract_gallery(
        candidates,
        ZPROJ_SUFFIX,
        _z_projection,
        keep_existing=keep_existing,
        project_dir=project_dir,
    )
