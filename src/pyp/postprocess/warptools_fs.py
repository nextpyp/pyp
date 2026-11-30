"""M-core refinement of single-particle frame series after RELION Refine3D.

Single-particle projects are preprocessed natively by pyp, so no Warp frame-series
processing exists upstream. This module synthesizes the Warp state M needs from
pyp metadata, then follows the same MTools/MCore sequence as tomography
(``warptools.prepare_mcore_refine`` / ``warptools.refinement``):

* ``warp/frames/<movie>``: links to the raw movies that carry refined particles.
* ``warp/warp_frameseries/<movie stem>.xml``: Warp ``<Movie>`` metadata with
  global frame motion from the pyp ``.xf`` drift and CTF from the pyp ``.ctf``.
* ``warp/warp_frameseries.settings``: WarpTools frame-series settings (block-root
  relative folders), used by ``MTools create_source``.
* ``m/particles_mtools.star``: the RELION Refine3D table with movie names and
  origin-free micrograph pixel coordinates.

The first M block imports the population and runs the ``MCore --iter 0`` setup
check, then refines in the same job if refinement options are selected.
Otherwise re-running it, or chaining another M block, refines.
"""

import json
import math
import os
import shlex
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from collections import Counter
import numpy as np

from pyp.postprocess import warptools as wt
from pyp.system import project_params
from pyp.system.logging import logger


WARP_FRAMES_DIR = wt.WARP_ROOT / "frames"
FS_SETTINGS = Path(wt.WARP_FRAMESERIES_SETTINGS)
MOVIE_SUFFIXES = (".tif", ".tiff", ".eer", ".mrc", ".mrcs", ".dm4")

# pyp ``.xf`` rows are IMOD transforms (unbinned pixels) that move frame i onto the
# aligned average, so the specimen in frame i sits at (average position - drift).
# Warp/M look for a particle in frame i at (coordinate - GridMovement)
# (Movie.GetPositionInAllFrames), so GridMovement = +drift, in Angstrom. Measured on
# zz-test-t0-3 (issue 098): +drift aligns the raw frames onto the pyp average (corr 0.990),
# -drift does not (0.634). Warp reads TIFF rows bottom-up like cisTEM, so both axes share
# the sign. Keeping pyp's reference frame means the RELION coordinates, measured on the pyp
# average, stay valid for M.
WARP_SHIFT_SIGN = 1.0

REQUIRED_PARTICLE_COLUMNS = (
    "rlnMicrographName",
    "rlnCoordinateX",
    "rlnCoordinateY",
    "rlnAngleRot",
    "rlnAngleTilt",
    "rlnAnglePsi",
    "rlnRandomSubset",
)


# ---------------------------------------------------------------------------
# RELION Refine3D inputs


def _relion_stem(name):
    """Micrograph name as pyp knows it, from a RELION rlnMicrographName."""
    return Path(name).stem


def _spa_refine3d_source(parameters):
    """The owned Refine3D job directory of the nearest upstream SPA refinement."""
    kind, root = wt._mcore_input_producer(parameters)
    if kind != "Refine3D":
        raise FileNotFoundError("First M setup requires a completed upstream Relion refinement block")
    job = wt._mcore_relion_job(parameters)
    source = root / "relion" / "Refine3D" / job
    if not source.is_dir():
        jobs = [path.parent for path in sorted((root / "relion/Refine3D").glob("*/run_data.star"))
                if root in path.resolve().parents]
        if len(jobs) != 1:
            raise FileNotFoundError(f"Cannot identify completed Refine3D job in {root}")
        source = jobs[0]
    for name in wt.MCORE_RELION_STAGED:
        path = source / name
        if not path.is_file() or root not in path.resolve().parents:
            raise FileNotFoundError(f"Missing owned Refine3D input for M: {path}")
    # Auto-refine writes the unfiltered final half-maps only after convergence.
    if not (source / "RELION_JOB_EXIT_SUCCESS").is_file():
        logger.warning("No RELION_JOB_EXIT_SUCCESS in %s; using its final products", source)
    return source


def validate_spa_particles(path):
    """Require placed, oriented particles in both established RELION halves."""
    columns, rows = wt._read_star_loop_rows(path, "particles")
    missing = [name for name in REQUIRED_PARTICLE_COLUMNS if name not in columns]
    if not rows or missing:
        raise ValueError(f"Refine3D particles for M need {', '.join(missing) or 'rows'}: {path}")
    halves = set()
    numeric = [name for name in REQUIRED_PARTICLE_COLUMNS[1:6]]
    numeric += [name for name in ("rlnOriginXAngst", "rlnOriginYAngst") if name in columns]
    for row in rows:
        values = dict(zip(columns, row))
        if values["rlnRandomSubset"] not in ("1", "2"):
            raise ValueError(f"Invalid RELION half label for M: {values['rlnRandomSubset']!r}")
        halves.add(values["rlnRandomSubset"])
        if not all(math.isfinite(float(values[name])) for name in numeric):
            raise ValueError(f"Nonfinite Refine3D particle pose for M in {values['rlnMicrographName']}")
    if halves != {"1", "2"}:
        raise ValueError("First M import requires particles in both established RELION halves")
    return columns, rows


def stage_spa_relion_refine3d(parameters):
    """Stage one complete Refine3D input set into relion/Refine3D/<job>/ with a receipt."""
    from pyp.refine.relion.initial_model import _fingerprint

    source = _spa_refine3d_source(parameters)
    inputs = {name: {"path": str((source / name).resolve()),
                     "sha256": _fingerprint(source / name)["sha256"]}
              for name in wt.MCORE_RELION_STAGED}
    dest_dir = Path("relion") / "Refine3D" / wt._mcore_relion_job(parameters)
    receipt = dest_dir / "mcore_inputs.json"
    wt._use_mcore_staged_paths(parameters, dest_dir, inputs)
    for path in (Path("relion"), Path("relion/Refine3D"), dest_dir):
        wt._materialize_mcore_warp_path(path)
    dest_dir.mkdir(parents=True, exist_ok=True)
    if wt._is_materialized_file(receipt):
        try:
            previous = json.loads(receipt.read_text())
        except ValueError:
            previous = None
        if previous == inputs and wt._mcore_staged_files_match(dest_dir, inputs):
            return inputs
    receipt.unlink(missing_ok=True)
    for name in wt.MCORE_RELION_STAGED:
        wt._materialize_local_file(source / name, dest_dir / name)
    if not wt._mcore_staged_files_match(dest_dir, inputs):
        raise RuntimeError("Refine3D inputs changed during M staging; retry after Refine3D finishes")
    wt._validate_mcore_relion_maps(dest_dir)
    validate_spa_particles(dest_dir / "run_data.star")
    temporary = receipt.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(inputs, sort_keys=True), encoding="utf-8")
    temporary.replace(receipt)
    return inputs


def import_counts(particles):
    """Particles per micrograph and half, recorded before native setup."""
    columns, rows = wt._read_star_loop_rows(particles, "particles")
    name_at, half_at = columns.index("rlnMicrographName"), columns.index("rlnRandomSubset")
    counts = {}
    for row in rows:
        key = f"{_relion_stem(row[name_at])}/{row[half_at]}"
        counts[key] = counts.get(key, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Warp frame-series state from pyp metadata


def _movie_suffix(parameters):
    data_path = project_params.resolve_data_path(parameters.get("data_path") or "")
    suffix = Path(str(data_path)).suffix.lower()
    return suffix if suffix in MOVIE_SUFFIXES else None


def find_raw_movie(parameters, name):
    """Locate the raw movie pyp aligned for micrograph ``name``."""
    suffixes = [_movie_suffix(parameters)] if _movie_suffix(parameters) else []
    suffixes += [suffix for suffix in MOVIE_SUFFIXES if suffix not in suffixes]
    data_path = parameters.get("data_path")
    data_dir = Path(str(project_params.resolve_data_path(data_path))).parent if data_path else None
    for suffix in suffixes:
        if data_dir is not None and (data_dir / f"{name}{suffix}").is_file():
            return (data_dir / f"{name}{suffix}").resolve()
        found = project_params.find_in_data_ancestors(parameters.get("data_parent"), "raw", f"{name}{suffix}")
        if found is not None and Path(found).is_file():
            return Path(found).resolve()
    raise FileNotFoundError(f"Cannot find the raw movie for {name} (searched data_path and raw/ of ancestors)")


def _load_spa_metadata(parameters, name):
    from pyp.inout.metadata import pyp_metadata
    from pyp.refine.relion import relion5

    pkl = relion5._pkl_for_micrograph(parameters, name)
    if pkl is None:
        raise FileNotFoundError(f"Missing pyp metadata for {name}: pkl/{name}.pkl")
    return pyp_metadata.LocalMetadata(str(pkl), is_spr=True).data


def native_frame_shifts(drift, pixel_size):
    """Warp GridMovement (Angstrom, minus the specimen displacement) from pyp ``.xf`` drift rows."""
    if drift is None or len(drift) == 0:
        raise ValueError("pyp metadata has no frame drift; M frame-series refinement needs aligned movies")
    if hasattr(drift, "columns"):
        shifts = drift[["dx", "dy"]].to_numpy(dtype=float)
    else:
        shifts = np.asarray(drift, dtype=float)[:, -2:]
    if shifts.ndim != 2 or shifts.shape[1] != 2 or not np.all(np.isfinite(shifts)):
        raise ValueError(f"Unexpected pyp drift shape: {shifts.shape}")
    return WARP_SHIFT_SIGN * shifts * float(pixel_size)


def native_ctf(data):
    """Warp CTF parameters (micrometres, degrees) from a pyp SPA ``.ctf`` record."""
    from pyp.refine.relion import relion5

    df1 = relion5._metadata_ctf_value(data, "DF1")
    df2 = relion5._metadata_ctf_value(data, "DF2", df1)
    angle = relion5._metadata_ctf_value(data, "ANGAST")
    resolution = relion5._metadata_ctf_value(data, "cccc")
    values = (df1, df2, angle)
    if not all(math.isfinite(float(value)) for value in values) or (df1 + df2) <= 0:
        raise ValueError(f"Invalid pyp CTF values: DF1={df1} DF2={df2} ANGAST={angle}")
    # Warp: DefocusU/V = Defocus +/- DefocusDelta / 2.
    return {
        "defocus": (df1 + df2) / 2e4,
        "delta": (df1 - df2) / 1e4,
        "angle": angle,
        "resolution": resolution if math.isfinite(resolution) and resolution > 0 else 0.0,
    }


def _grid(parent, tag, values, depth=None):
    values = list(values)
    depth = depth or max(1, len(values))
    node = ET.SubElement(parent, tag, {
        "Width": "1", "Height": "1", "Depth": str(depth),
        "MarginX": "0", "MarginY": "0", "MarginZ": "0",
    })
    for z, value in enumerate(values):
        ET.SubElement(node, "Node", {"X": "0", "Y": "0", "Z": str(z), "Value": f"{float(value):.7g}"})
    return node


def _params(parent, tag, values):
    node = ET.SubElement(parent, tag)
    for key, value in values.items():
        ET.SubElement(node, "Param", {"Name": key, "Value": str(value)})
    return node


def write_movie_xml(path, data_directory, shifts, ctf, parameters):
    """Write a Warp frame-series ``<Movie>`` XML with global motion and CTF."""
    shifts = np.asarray(shifts, dtype=float)
    steps = np.diff(shifts, axis=0)
    mean_movement = float(np.mean(np.hypot(steps[:, 0], steps[:, 1]))) if len(steps) else 0.0
    root = ET.Element("Movie", {
        "DataDirectory": str(data_directory),
        "UnselectFilter": "False",
        "UnselectManual": "null",
        "CTFResolutionEstimate": f"{ctf['resolution']:.4g}",
        "MeanFrameMovement": f"{mean_movement:.6g}",
        "MaskPercentage": "-1",
        "Bfactor": "0",
        "Weight": "1",
        "MagnificationCorrection": "1, 0, 0, 1",
    })
    _params(root, "CTF", {
        "PixelSize": f"{float(parameters['scope_pixel']):.6g}",
        "PixelSizeDeltaPercent": "0",
        "PixelSizeAngle": "0",
        "Cs": f"{float(parameters.get('scope_cs') or 2.7):.6g}",
        "Cc": f"{float(parameters.get('scope_cs') or 2.7):.6g}",
        "Voltage": f"{float(parameters.get('scope_voltage') or 300):.6g}",
        "Amplitude": f"{float(parameters.get('scope_wgh') or 0.07):.6g}",
        "PhaseShift": "0",
        "Defocus": f"{ctf['defocus']:.7g}",
        "DefocusDelta": f"{ctf['delta']:.7g}",
        "DefocusAngle": f"{ctf['angle']:.7g}",
        "Bfactor": "0",
        "BfactorDelta": "0",
        "BfactorAngle": "0",
        "Scale": "1.0",
        "Thickness": "0",
        "BeamTilt": "0,0",
        "BeamTilt2": "1,0,1",
        "ZernikeCoeffsOdd": "",
        "ZernikeCoeffsEven": "",
        "Distortion": "1, 0, 0, 1",
    })
    # Astigmatism lives in the CTF parameters; the spatial grids start flat,
    # as in WarpTools fs_ctf output.
    _grid(root, "GridCTF", [ctf["defocus"]])
    for tag in ("GridCTFDefocusDelta", "GridCTFDefocusAngle", "GridCTFCs", "GridCTFPhase", "GridCTFDoming"):
        _grid(root, tag, [0.0])
    _grid(root, "GridMovementX", shifts[:, 0])
    _grid(root, "GridMovementY", shifts[:, 1])
    tree = ET.ElementTree(root)
    ET.indent(tree, space="\t")
    path = Path(path)
    temporary = path.with_suffix(".xml.tmp")
    tree.write(temporary, encoding="utf-8", xml_declaration=True)
    temporary.replace(path)
    return path


def _link_raw_movie(raw, dest):
    if dest.is_symlink() or dest.exists():
        if dest.resolve() == raw:
            return dest
        dest.unlink()
    dest.symlink_to(raw)
    return dest


def link_movies_for_m():
    """Link every movie next to its XML in warp_frameseries/.

    MCore opens a frame-series item as <source folder>/<movie name>, ignoring DataFolder,
    so the links under warp/frames alone are not enough for M.
    """
    if not WARP_FRAMES_DIR.is_dir():
        return
    wt.WARP_FRAMESERIES_DIR.mkdir(parents=True, exist_ok=True)
    for movie in sorted(WARP_FRAMES_DIR.iterdir()):
        _link_raw_movie(movie.resolve(), wt.WARP_FRAMESERIES_DIR / movie.name)


def generate_frameseries_assets(parameters, particles):
    """Write Warp movie links, XMLs and settings for every micrograph with particles.

    Existing XMLs are kept: after the first M run they hold refined state.
    """
    columns, rows = wt._read_star_loop_rows(particles, "particles")
    names = sorted({_relion_stem(row[columns.index("rlnMicrographName")]) for row in rows})
    if not names:
        raise ValueError(f"No micrographs referenced by {particles}")
    if not parameters.get("scope_pixel"):
        raise ValueError("Cannot generate Warp frame-series metadata without scope_pixel")

    WARP_FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    wt.WARP_FRAMESERIES_DIR.mkdir(parents=True, exist_ok=True)
    data_directory = WARP_FRAMES_DIR.resolve()
    suffixes = set()
    written = 0
    frames = []
    for name in names:
        raw = find_raw_movie(parameters, name)
        if raw.stem != name:
            raise ValueError(f"Raw movie name {raw.name} does not match micrograph {name}")
        suffixes.add(raw.suffix)
        _link_raw_movie(raw, WARP_FRAMES_DIR / raw.name)
        xml = wt.WARP_FRAMESERIES_DIR / f"{name}.xml"
        if xml.is_file():
            continue
        data = _load_spa_metadata(parameters, name)
        shifts = native_frame_shifts(data.get("drift"), parameters["scope_pixel"])
        frames.append(len(shifts))
        write_movie_xml(xml, data_directory, shifts, native_ctf(data), parameters)
        written += 1
    if len(suffixes) != 1:
        raise ValueError(f"Frame-series movies must share one file type, found {sorted(suffixes)}")
    logger.info("Synthesized %d Warp frame-series XMLs (%d micrographs with particles)", written, len(names))

    if not FS_SETTINGS.is_file():
        if not frames:
            # Every XML already existed: read the frame count from one movie's metadata.
            drift = _load_spa_metadata(parameters, names[0]).get("drift")
            frames.append(len(native_frame_shifts(drift, parameters["scope_pixel"])))
        counts = Counter(frames)
        if len(counts) > 1:
            logger.warning("Movies have different frame counts %s; Warp takes one dose per frame, "
                           "computed from the most common count", dict(counts))
        command = wt.frameseries_settings_command(
            parameters,
            folder_data=WARP_FRAMES_DIR,
            output=FS_SETTINGS,
            extension=f"*{suffixes.pop()}",
            folder_processing=str(wt.WARP_FRAMESERIES_DIR),
            frames=counts.most_common(1)[0][0],
        )
        wt._run_warptools_command(command)
    if not FS_SETTINGS.is_file():
        raise FileNotFoundError(f"WarpTools create_settings did not write {FS_SETTINGS}")
    parameters["mcore_warp_settings"] = str(FS_SETTINGS)
    return FS_SETTINGS


def link_upstream_frameseries_assets(parameters, upstream_root):
    """Continue from an upstream M block: link its movies, copy its refined XMLs."""
    upstream_warp = wt._warp_asset_root(Path(upstream_root).resolve())
    WARP_FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    wt.WARP_FRAMESERIES_DIR.mkdir(parents=True, exist_ok=True)
    for movie in sorted((upstream_warp / "frames").iterdir()):
        _link_raw_movie(movie.resolve(), WARP_FRAMES_DIR / movie.name)
    data_directory = str(WARP_FRAMES_DIR.resolve())
    for xml in sorted((upstream_warp / "warp_frameseries").glob("*.xml")):
        local = wt.WARP_FRAMESERIES_DIR / xml.name
        if wt._is_materialized_file(local):
            continue
        tree = ET.parse(xml)
        tree.getroot().set("DataDirectory", data_directory)
        tree.write(local, encoding="utf-8", xml_declaration=True)
    settings = upstream_warp / FS_SETTINGS.name
    if not wt._is_materialized_file(FS_SETTINGS):
        if not settings.is_file():
            raise FileNotFoundError(f"Upstream M block has no frame-series settings: {settings}")
        shutil.copy2(settings, FS_SETTINGS)
    parameters["mcore_warp_settings"] = str(FS_SETTINGS)


def validate_frameseries_state(parameters):
    if not FS_SETTINGS.is_file():
        raise FileNotFoundError(f"Missing Warp frame-series settings for the M data source: {FS_SETTINGS}")
    movies = [path for path in WARP_FRAMES_DIR.iterdir()] if WARP_FRAMES_DIR.is_dir() else []
    if not movies:
        raise FileNotFoundError(f"No frame-series movies linked under {WARP_FRAMES_DIR}")
    for movie in movies:
        if not movie.resolve().is_file():
            raise FileNotFoundError(f"Raw movie link is broken: {movie}")
        if not (wt.WARP_FRAMESERIES_DIR / f"{movie.stem}.xml").is_file():
            raise FileNotFoundError(f"Missing Warp frame-series XML for {movie.name}")
        beside = wt.WARP_FRAMESERIES_DIR / movie.name
        if not beside.exists() or beside.resolve() != movie.resolve():
            raise FileNotFoundError(f"M needs the movie next to its XML: {beside}")


def validate_chained_population(parameters):
    """A continued M block needs the inherited species and its local data source."""
    population = wt._population_path(parameters)
    if not wt._population_has_species(population):
        raise FileNotFoundError(f"M population has no species after upstream chaining: {population}")
    if not wt._population_has_sources(population):
        raise FileNotFoundError(f"M population has no data source after upstream chaining: {population}")
    source = Path(population).parent / wt._read_population_source_path(population)
    if not source.is_file():
        raise FileNotFoundError(f"Missing local M data source after upstream chaining: {source}")


def isolate_population_state(parameters):
    """Detach inherited population, source, movie XML and species files before native writes.

    Unlike the tilt-series variant, registered data items are never copied:
    for frame series they are the raw movies.
    """
    block = Path.cwd()

    def local_file(path):
        path = Path(os.path.abspath(path))
        if not path.is_relative_to(block):
            raise ValueError(f"M-core mutable state must be inside the child block: {path}")
        for parent in reversed(path.parents):
            if parent != block and parent.is_relative_to(block):
                wt._materialize_mcore_warp_path(parent)
        wt._materialize_mcore_warp_path(path)
        return path

    population = local_file(wt._population_path(parameters))
    root = ET.parse(population).getroot()
    for node in root.findall("Sources/Source"):
        source = local_file(population.parent / node.attrib["Path"])
        for item in ET.parse(source).findall("Files/File"):
            local_file(source.parent / f"{Path(item.attrib['Name']).stem}.xml")
    for node in root.findall("Species/Species"):
        species = local_file(population.parent / node.attrib["Path"])
        for path in species.parent.iterdir():
            if path.is_file():
                local_file(path)
    wt._materialize_mcore_working_tree(Path("m/refinement_temp"))


# ---------------------------------------------------------------------------
# MTools inputs


def create_source(parameters):
    """MTools create_source over the synthesized frame series."""
    data_set = parameters.get("data_set")
    command = (
        f"{wt.get_warptools_path(libs_first=True)}MTools create_source --name {data_set} "
        f"--population {wt._population_path(parameters)} "
        f"--processing_settings {FS_SETTINGS} "
        f"--output {wt.WARP_FRAMESERIES_DIR}/{data_set}.source"
    )
    wt._run_warptools_command(command)


def _optics_value(path, column):
    try:
        columns, rows = wt._read_star_loop_rows(path, "optics")
    except Exception:
        return None
    if column not in columns or len(rows) == 0:
        return None
    values = {float(row[columns.index(column)]) for row in rows}
    if len(values) != 1:
        raise ValueError(f"M import requires one {column} across optics groups in {path}")
    return values.pop()


def coordinate_pixel(parameters, particles):
    """Pixel size of RELION rlnCoordinateX/Y: the pyp average the particles were picked on."""
    pixel = _optics_value(particles, "rlnMicrographPixelSize")
    if pixel is None:
        pixel = float(parameters["scope_pixel"]) * float(parameters.get("data_bin") or 1)
    if not math.isfinite(pixel) or pixel <= 0:
        raise ValueError(f"Invalid micrograph pixel size for M import: {pixel}")
    return pixel


def mtools_particle_inputs(parameters, particles):
    """Write the MTools sidecar; return (path, angpix_coords, angpix_shifts).

    Movie file names replace RELION micrograph names, and refined origins are
    absorbed into the coordinates (center = coordinate - origin), so MTools
    needs no shift sampling.
    """
    particles = Path(particles)
    columns, rows = validate_spa_particles(particles)
    movies = {path.stem: path.name for path in WARP_FRAMES_DIR.iterdir()} if WARP_FRAMES_DIR.is_dir() else {}
    pixel = coordinate_pixel(parameters, particles)
    image_pixel = _optics_value(particles, "rlnImagePixelSize")
    out_columns = list(columns)
    for name in ("rlnOriginXAngst", "rlnOriginYAngst"):
        if name not in out_columns:
            out_columns.append(name)
    out_rows = []
    for tokens in rows:
        values = dict(zip(columns, tokens))
        stem = _relion_stem(values["rlnMicrographName"])
        if stem not in movies:
            raise ValueError(f"No frame-series movie for RELION micrograph {values['rlnMicrographName']}")
        values["rlnMicrographName"] = movies[stem]
        for axis in "XY":
            origin = float(values.get(f"rlnOrigin{axis}Angst", 0) or 0)
            if f"rlnOrigin{axis}" in values:
                if image_pixel is None:
                    raise ValueError("Pixel origins need rlnImagePixelSize in the optics table")
                origin = float(values[f"rlnOrigin{axis}"]) * image_pixel
                values[f"rlnOrigin{axis}"] = "0"
            values[f"rlnCoordinate{axis}"] = f"{float(values[f'rlnCoordinate{axis}']) - origin / pixel:.6f}"
            values[f"rlnOrigin{axis}Angst"] = "0"
        out_rows.append([values[name] for name in out_columns])

    dest = Path("m") / "particles_mtools.star"
    if particles.resolve() == dest.resolve():
        raise ValueError("M import requires the original RELION table, not its generated sidecar")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    shutil.copy2(particles, dest)
    wt._rewrite_particles_block(dest, out_columns, out_rows)
    logger.info("Wrote MTools frame-series particles (%d, %.4g A/px coordinates) to %s",
                len(out_rows), pixel, dest)
    return str(dest), pixel, None


# ---------------------------------------------------------------------------
# Launch and worker


def prepare_spa_mcore_refine(parameters):
    """Launch step: stage RELION inputs and Warp frame-series state."""
    wt._enable_cuda_cache_disable()
    wt.inherit_upstream_mcore_params(parameters)
    upstream_root = wt._find_upstream_mcore_root(parameters)
    chained = wt.link_upstream_mcore_state(parameters, upstream_root)
    pending = wt.MCORE_IMPORT_PENDING.is_file()
    if not chained or pending:
        stage_spa_relion_refine3d(parameters)
    if chained and upstream_root is not None:
        link_upstream_frameseries_assets(parameters, upstream_root)
        upstream_population = wt._find_upstream_mcore_population(upstream_root)
        if upstream_population:
            wt._materialize_chained_mcore_source(parameters, upstream_population)
    else:
        particles = parameters.get("mcore_relion_particles") or wt._relion_refine3d_path(parameters, "run_data.star")
        generate_frameseries_assets(parameters, particles)
    population = wt._population_path(parameters)
    if chained:
        isolate_population_state(parameters)
    if not pending:
        wt._sync_population_guids(population)
    wt._validate_population_guids(population)
    link_movies_for_m()
    validate_frameseries_state(parameters)
    if chained:
        validate_chained_population(parameters)
    wt._ensure_mcore_species_name(parameters)
    wt._strip_inherited_mcore_versions()
    wt._clear_mcore_frealign_artifacts(parameters)
    return parameters


def _complete_pending_import(parameters, inputs):
    """Check the native species against the recorded RELION import before refinement."""
    recorded = json.loads(wt.MCORE_IMPORT_PENDING.read_text())
    if recorded != inputs:
        raise ValueError("First M import inputs changed after interrupted setup; use a fresh M block")
    try:
        wt._validate_mcore_population(wt._population_path(parameters))
        species_dir, species_name = wt._mcore_species_dir(parameters)
        columns, rows = wt._read_star_loop_rows(species_dir / f"{species_name}_particles.star", "")
        counts = {}
        for row in rows:
            values = dict(zip(columns, row))
            key = f"{_relion_stem(values['wrpSourceName'])}/{values['wrpRandomSubset']}"
            counts[key] = counts.get(key, 0) + 1
        if counts != recorded["counts"]:
            raise ValueError("Native initial M population or half counts disagree with the RELION import")
    except Exception as exc:
        raise RuntimeError(f"Incomplete first M setup; retry this M block or create a fresh first M: {exc}") from exc


def estimate_weights(parameters):
    """EstimateWeights over the frame-series source, from the latest refinement's correlations."""
    reset = wt.as_bool(parameters.get("mcore_estimate_weights_reset"))
    if reset:
        options = " --reset"
    else:
        if wt.as_bool(parameters.get("mcore_estimate_weights_resolve_sources")):
            raise NotImplementedError("Per-source weight fitting is unavailable: the pinned M engine does not save the fit")
        if wt.as_bool(parameters.get("mcore_estimate_weights_resolve_location")):
            raise NotImplementedError("Spatially resolved weights are not supported; use per-frame/per-movie fitting")
        dimensions = [mode for mode in ("resolve_frames", "resolve_items")
                      if wt.as_bool(parameters.get("mcore_estimate_weights_" + mode))]
        if not dimensions:
            raise ValueError("Choose per-frame and/or per-movie M weight fitting")
        if wt.as_bool(parameters.get("mcore_estimate_weights_fit_anisotropy")):
            dimensions.append("fit_anisotropy")
        options = "".join(f" --{mode}" for mode in dimensions)
        options += f" --min_resolution {parameters.get('mcore_estimate_weights_min_resolution', 20)}"

    isolate_population_state(parameters)
    population = Path(wt._population_path(parameters))
    source_name = wt._read_source_name_from_population(population)
    if not reset:
        local = Path("m/refinement_temp") / source_name
        if not any(local.glob("*_fsc.mrc")):
            upstream = wt._find_upstream_mcore_root(parameters)
            products = Path(upstream) / "m/refinement_temp" / source_name if upstream else None
            if products is None or not any(products.glob("*_fsc.mrc")):
                raise FileNotFoundError(
                    "Weight estimation needs the correlations of a preceding nonzero M refinement; "
                    "run a refinement before enabling it."
                )
            local.mkdir(parents=True, exist_ok=True)
            for path in products.glob("*_fsc.mrc"):
                shutil.copy2(path, local / path.name)
    command = (f"{wt.get_warptools_path(libs_first=True)}EstimateWeights"
               f" --population {shlex.quote(str(population))}"
               f" --source {shlex.quote(source_name)}{options}")
    wt._run_warptools_command(command)


def refinement(parameters):
    """GPU worker: first import plus setup check, or refinement of an existing species."""
    wt._enable_cuda_cache_disable()
    population = wt._population_path(parameters)
    reuse_species = (wt.as_bool(parameters.get("mcore_skip_mtools_setup"))
                     or wt._population_has_species(population))
    if reuse_species and not wt._population_has_species(population):
        raise ValueError("M setup was marked reusable without a registered species; retry first setup")
    pending = wt.MCORE_IMPORT_PENDING.is_file()
    inputs = None
    if not reuse_species or pending:
        wt._refuse_first_block_weights(parameters)
        staged = wt._validate_mcore_staged_relion(parameters)
        inputs = {"inputs": staged, "counts": import_counts(parameters["mcore_relion_particles"])}
        if pending and json.loads(wt.MCORE_IMPORT_PENDING.read_text()) != inputs:
            raise ValueError("First M import inputs changed after interrupted setup; use a fresh M block")

    os.makedirs("m", exist_ok=True)
    wt._strip_inherited_mcore_versions()
    wt._clear_mcore_frealign_artifacts(parameters)
    link_movies_for_m()
    validate_frameseries_state(parameters)
    parameters["mcore_warp_settings"] = str(FS_SETTINGS)
    if reuse_species:
        isolate_population_state(parameters)
    else:
        if not os.path.exists(population):
            wt.create_population(parameters)
        if not wt._population_has_sources(population):
            create_source(parameters)

    replacement_mask = wt._select_mcore_mask(parameters)
    if not reuse_species:
        if replacement_mask is None:
            raise ValueError("First M-core setup requires Auto mask or a supplied Shape mask (*.mrc)")
        half = parameters.get("mcore_relion_half1") or wt._relion_refine3d_path(parameters, wt.MCORE_RELION_STAGED[0])
        wt._require_mcore_mask_frame(half)
        _, map_pixel = wt._mcore_mask_grid(half)
        _, mask_pixel = wt._mcore_mask_grid(replacement_mask)
        if not np.isclose(mask_pixel, map_pixel):
            raise ValueError("First M mask must match the half-map voxel size")
        wt._write_mcore_mask(replacement_mask, Path("m/mask.mrc"))
        temporary = wt.MCORE_IMPORT_PENDING.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(inputs, sort_keys=True), encoding="utf-8")
        temporary.replace(wt.MCORE_IMPORT_PENDING)
        wt.create_species(parameters)

    if inputs is not None:
        _complete_pending_import(parameters, inputs)
        # A registered species is a completed setup only after M's setup check.
        wt.check_setup(parameters)
        wt.MCORE_IMPORT_PENDING.unlink()
        if not wt._mcore_refinement_requested(parameters):
            wt._log_setup_only()
            return
        logger.info("First M-core block: refining with the selected options after the setup check")
        wt._update_mcore_species_settings(parameters)
        # create_species installed the mask on the species grid; the selected
        # mask is on the half-map grid and would fail the M grid check.
    else:
        logger.info("Using existing M population/species (skipping MTools setup)")
        wt._update_mcore_species_settings(parameters)
        wt._apply_mcore_mask_to_species(parameters, replacement_mask)
    wt._sync_population_guids(population)
    if (wt.as_bool(parameters.get("mcore_estimate_weights_reset"))
            or wt.as_bool(parameters.get("mcore_estimate_weights_enable"))):
        estimate_weights(parameters)
    logger.info("Refining...")
    wt.mcore_iterate(parameters)
