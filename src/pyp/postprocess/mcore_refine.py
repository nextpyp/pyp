"""Publish M-core versions to frealign/maps and the integrated refinement view."""

import os
import re
import shutil
from pathlib import Path

import numpy as np

from pyp.inout.image import img2webp, mrc
from pyp.refine.frealign import frealign
from pyp.system.db_comm import save_reconstruction_to_website
from pyp.system.logging import logger

MCORE_FIRST_ITERATION = 2


def _population_path(parameters):
    return f"m/{parameters.get('data_set')}.population"


def _materialize_local_file(src, dst):
    src = Path(src).resolve()
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _mcore_species_dir(parameters):
    population = Path(_population_path(parameters))
    if not population.is_file():
        return None, None
    content = population.read_text(encoding="utf-8")
    match = re.search(r'<Species GUID="[^"]*" Path="([^"]*)"', content)
    if not match:
        return None, None
    species_rel = Path(match.group(1))
    species_dir = (Path("m") / species_rel.parent).resolve()
    species_name = parameters.get("mcore_species_name")
    species_file = species_dir / species_rel.name
    if species_file.is_file():
        name_match = re.search(
            r'<Param Name="Name" Value="([^"]*)"',
            species_file.read_text(encoding="utf-8"),
        )
        if name_match:
            species_name = name_match.group(1)
    return species_dir, species_name or "apoferritin"


def _version_mtime(version_dir, species_name):
    for suffix in ("_half1.mrc", "_filtsharp.mrc", "_filt.mrc"):
        path = version_dir / f"{species_name}{suffix}"
        if path.is_file():
            return path.stat().st_mtime
    return version_dir.stat().st_mtime


def _list_mcore_version_dirs(species_dir, species_name):
    versions_dir = species_dir / "versions"
    version_dirs = []
    if versions_dir.is_dir():
        version_dirs = sorted(
            [path for path in versions_dir.iterdir() if path.is_dir()],
            key=lambda path: _version_mtime(path, species_name),
        )
    root_half1 = species_dir / f"{species_name}_half1.mrc"
    if root_half1.is_file():
        if not version_dirs:
            return [species_dir]
        if root_half1.stat().st_mtime > _version_mtime(version_dirs[-1], species_name) + 1:
            version_dirs.append(species_dir)
    return version_dirs


def _mcore_map_radius(parameters):
    extract_bin = float(parameters.get("extract_bin") or 1)
    data_bin = float(parameters.get("data_bin") or 1)
    scope_pixel = float(parameters.get("scope_pixel") or 1)
    particle_rad = float(
        parameters.get("particle_rad")
        or (parameters.get("mcore_species_diameter") or 130) / 2
    )
    return particle_rad / extract_bin / data_bin / scope_pixel


def _reconstruction_name(parameters, class_num, iteration):
    return f"{parameters.get('data_set')}_r{class_num:02d}_{iteration:02d}"


def _display_iteration(version_index):
    """Map M-core version index to nextpyp iteration (first refinement is 2, like _r01_02)."""
    return version_index + MCORE_FIRST_ITERATION - 1


def _parse_mcore_fsc_star(star_path):
    lines = Path(star_path).read_text(encoding="utf-8").splitlines()
    headers = []
    rows = []
    in_loop = False
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped == "loop_":
            headers = []
            in_loop = True
            continue
        if stripped.startswith("data_"):
            in_loop = False
            continue
        if stripped.startswith("_") and in_loop:
            headers.append(stripped.split()[0])
            continue
        if in_loop and headers:
            parts = stripped.split()
            if len(parts) < len(headers):
                continue
            row = dict(zip(headers, parts))
            res_key = next((k for k in headers if "Resolution" in k), None)
            fsc_key = next(
                (k for k in headers if "FSCMasked" in k or "FSCCorrected" in k),
                None,
            )
            if not res_key or not fsc_key:
                continue
            resolution = float(row[res_key])
            if not np.isfinite(resolution) or resolution <= 0:
                continue
            rows.append([resolution, float(row[fsc_key])])
    if not rows:
        return np.array([[0, 0]], dtype=float)
    return np.array(rows, dtype=float)


def _read_global_resolution(species_path):
    if not species_path.is_file():
        return 0.0
    match = re.search(
        r'<Param Name="GlobalResolution" Value="([^"]*)"',
        species_path.read_text(encoding="utf-8"),
    )
    return float(match.group(1)) if match else 0.0


def _particle_count(star_path):
    if not star_path.is_file():
        return 0
    count = 0
    in_data = False
    for line in star_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("data_"):
            in_data = True
            continue
        if not in_data or not stripped or stripped.startswith("#") or stripped.startswith("_"):
            continue
        count += 1
    return count


def _empty_payload(particles=0, resolution=0.0):
    empty_hist = {"n": [0], "bins": [0, 1]}
    plots = {
        "def_rot_histogram": [[0]],
        "def_rot_scores": [[0]],
        "rot_hist": empty_hist,
        "def_hist": empty_hist,
        "scores_hist": empty_hist,
        "occ_hist": empty_hist,
        "logp_hist": empty_hist,
        "sigma_hist": empty_hist,
    }
    metadata = {
        "particles_total": particles,
        "particles_used": particles,
        "phase_residual": 0,
        "occ": 0,
        "logp": 0,
        "sigma": resolution,
    }
    return plots, metadata


def _publish_mcore_version(parameters, version_dir, species_name, iteration, class_num=1):
    maps_dir = Path("frealign") / "maps"
    maps_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path("frealign") / "log"
    log_dir.mkdir(parents=True, exist_ok=True)

    name = _reconstruction_name(parameters, class_num, iteration)
    half1 = version_dir / f"{species_name}_half1.mrc"
    half2 = version_dir / f"{species_name}_half2.mrc"
    sharp = version_dir / f"{species_name}_filtsharp.mrc"
    if not sharp.is_file():
        sharp = version_dir / f"{species_name}_filt.mrc"
    if not half1.is_file() or not sharp.is_file():
        logger.warning("Skipping M-core version %s in %s", iteration, version_dir)
        return

    for src, suffix in ((half1, "_half1"), (half2, "_half2"), (sharp, "_filtsharp")):
        if src.is_file():
            _materialize_local_file(src, maps_dir / f"{name}{suffix}.mrc")
    _materialize_local_file(sharp, maps_dir / f"{name}.mrc")

    radius = _mcore_map_radius(parameters)
    output_png = maps_dir / f"{name}_map.png"
    lim = frealign.build_map_montage(str(sharp), radius, str(output_png))
    img2webp(str(output_png), str(maps_dir / f"{name}_map.webp"), "-resize 1024x")
    if output_png.is_file():
        output_png.unlink()

    crop_path = maps_dir / f"{name}_crop.mrc"
    rec = mrc.read(str(sharp))
    mrc.write(rec[lim:-lim, lim:-lim, lim:-lim], str(crop_path))

    species_path = version_dir / f"{species_name}.species"
    if not species_path.is_file():
        species_path = version_dir.parent / f"{species_name}.species"
    resolution = _read_global_resolution(species_path)
    particles = _particle_count(version_dir / f"{species_name}_particles.star")
    plots, metadata = _empty_payload(particles, resolution)
    fsc_path = version_dir / f"{species_name}_fsc.star"
    fsc = _parse_mcore_fsc_star(fsc_path) if fsc_path.is_file() else np.array([[resolution or 0, 0]])

    (log_dir / f"{name}_mreconst.log").write_text(
        f"M-core version {version_dir.name} (iteration {iteration})\n"
        f"Global resolution: {resolution:.2f} A\n"
        f"Particles: {particles}\n",
        encoding="utf-8",
    )
    save_reconstruction_to_website(name, fsc, plots, metadata)
    logger.info("Published M-core reconstruction iteration %s as %s", iteration, name)


def publish_mcore_reconstructions(parameters):
    species_dir, species_name = _mcore_species_dir(parameters)
    if species_dir is None:
        return
    version_dirs = _list_mcore_version_dirs(species_dir, species_name)
    for version_index, version_dir in enumerate(version_dirs, start=1):
        _publish_mcore_version(
            parameters, version_dir, species_name, _display_iteration(version_index)
        )


def refresh_map_previews(parameters):
    """Generate missing map webp previews for already-staged frealign/maps files."""
    maps_dir = Path("frealign") / "maps"
    if not maps_dir.is_dir():
        return
    radius = _mcore_map_radius(parameters)
    for sharp in sorted(maps_dir.glob("*_filtsharp.mrc")):
        name = sharp.name.replace("_filtsharp.mrc", "")
        webp = maps_dir / f"{name}_map.webp"
        if webp.is_file():
            continue
        output_png = maps_dir / f"{name}_map.png"
        frealign.build_map_montage(str(sharp), radius, str(output_png))
        img2webp(str(output_png), str(webp), "-resize 1024x")
        if output_png.is_file():
            output_png.unlink()
