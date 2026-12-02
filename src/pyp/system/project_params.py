import argparse
import glob
import json
import math
import multiprocessing
import os
import random
import re
import shutil
import socket
import sys
from tqdm import tqdm
from pathlib import Path, PosixPath

import numpy as np
import toml

from pyp import utils
from pyp.analysis import statistics
from pyp.system import project_params, slurm, user_comm
from pyp.system.utils import clear_scratch
from pyp.utils import movie2regex
from pyp.system.db_comm import save_parameters_to_website
from pyp.streampyp.logging import TQDMLogger
from pyp.inout.metadata import pyp_metadata

from pyp.system.logging import logger

def spr_is_done(name):
    extensions = ["avg", "xf"]
    return utils.has_files(name, extensions)


def csp_is_done(name, use_frames=False):

    frame_identification = ""
    if use_frames:
        frame_identification = "_local"

    extensions = [".allboxes"]

    return utils.has_files(name + frame_identification, extensions, suffix = True)


def tiltseries_align_is_done(metadata):
    return metadata != None and "ali" in metadata and "tlt" in metadata

def get_particle_increment_in_rec(
    fparameters, iteration, particles, classes, dataset, machinefile, machinerecfile
):

    if "cc" in project_params.param(fparameters["metric"], iteration):
        nodes = len(open(machinefile, "r").read().split())
        if "MYCORES" in os.environ:
            cores = int(os.environ["MYCORES"])
        else:
            cores = multiprocessing.cpu_count() * nodes
        procs = cores / 17
        # increment = int( math.ceil( particles / float(cores) ) )
        increment = max(int(math.ceil(particles / float(nodes))), 1000)
        increment = max(int(math.ceil(particles / float(procs))), 1000)

        machinerecfile = machinefile

    else:

        nodes = 1
        cores = multiprocessing.cpu_count() * nodes
        increment = max(int(math.ceil(particles / float(cores))), 500)
        if not os.path.exists(machinerecfile):
            open(machinerecfile, "w").write(socket.gethostname())

        procs = cores

        # clear scratch
        clear_scratch()

        for ref in range(classes):
            # TODO: copy files
            shutil.copy(
                "scratch/%s_r%02d_%02d.par" % (dataset, ref + 1, iteration),
                os.environ["PYP_SCRATCH"],
            )

            # copy reference to local scratch
            shutil.copy(
                "scratch/%s_r%02d_%02d.mrc" % (dataset, ref + 1, iteration - 1),
                os.environ["PYP_SCRATCH"],
            )

            star_file = "scratch/%s_r%02d_%02d.star" % (dataset, ref + 1, iteration,)
            if os.path.exists(star_file):
                shutil.copy(star_file, os.environ["PYP_SCRATCH"])

    return machinerecfile, increment, procs


def get_particle_increment(fp, iteration, particles):

    increment = 50

    if int(project_params.param(fp["mode"], iteration)) == 4:
        increment = min(25, int(particles / 100))

    elif int(project_params.param(fp["mode"], iteration)) == 1:
        increment = min(1000, int(particles / 5000))

    return increment


def get_film_order(parameters, name):
    # find film number for this micrograph in the dataset (starts from 1)
    try:
        with open(parameters["data_set"] + ".films") as x:
            series = [
                num
                for num, line in enumerate(x, 1)
                if "{}".format(name) == line.strip()
            ][0]
    except:
        raise Exception("ERROR - Cannot find film number for " + name)

    return series


def get_film_name(parameters, series):
    # find film name given series number (starts from 1)
    f = open(parameters["data_set"] + ".films").read().splitlines()
    try:
        return f[series - 1]
    except IndexError as e:
        logger.info(e)


def get_relevant_films(parameters, array_job_num):
    # obtain the film names of the given array job
    """
    START_NUM=$(( ($SLURM_ARRAY_TASK_ID - 1) * $TASKS_PER_ARR + 1 ))
    MAX_TASK=$(wc -l < %s)
    END_NUM=$(( $SLURM_ARRAY_TASK_ID * $TASKS_PER_ARR ))
    """
    tasks_per_arr = int(parameters["slurm_bundle_size"])
    start_job_num = (array_job_num - 1) * tasks_per_arr + 1
    end_job_num = array_job_num * tasks_per_arr

    return [
        get_film_name(parameters, num) for num in range(start_job_num, end_job_num + 1)
    ]


# Data imports ("From nextPYP") bring in micrographs/tilt-series only. Particles
# from the source project or session are left behind; the particle imports
# ("From nextPYP (particles)") are the blocks that carry them.
PARTICLE_FREE_IMPORT_BLOCKS = ("sp-merge", "tomo-merge")

# per-item metadata entries that hold particle coordinates
PARTICLE_METADATA_KEYS = ("box", "vir")
PARTICLE_WEB_KEYS = ("virion_coordinates", "spike_coordinates")


def imports_without_particles(parameters):
    return (parameters.get("micromon_block") or "") in PARTICLE_FREE_IMPORT_BLOCKS


def get_missing_files(parameters, inputlist, exhaustive=True):
    missing_files = []
    logger.info("Looking for failed jobs")
    with tqdm(desc="Progress", total=len(inputlist), file=TQDMLogger()) as pbar:
        for sname in inputlist:
            try:
                logfile = os.path.join("log",sname+".log")
                if (
                    not os.path.exists(logfile)
                    or not "finished successfully" in open(logfile).read()
                ):
                    if "csp_no_stacks" in parameters.keys() and parameters["csp_no_stacks"]:
                        # find all movies that were part of the array job and add to missing files
                        series = project_params.get_film_order(parameters, sname)
                        array_job_num = slurm.get_array_job(parameters, series)
                        all_files = project_params.get_relevant_films(parameters, array_job_num)
                        [missing_files.append(f) for f in all_files if f not in missing_files]
                    else:
                        missing_files.append(sname)
                        if not exhaustive:
                            pbar.update(n=len(inputlist))
                            return missing_files
            except:
                pass
            pbar.update(1)

    if len(missing_files) > 0:
        logger.warning(f"{len(missing_files):,} job(s) produced no output or failed to run")

    return missing_files


def find_last_frame(parameters, inputlist):
    if int(parameters["movie_last"]) == -1:
        ctffile = "ctf/" + inputlist[0] + ".ctf"
        if os.path.isfile(ctffile):
            ctf = np.loadtxt(ctffile)
        last = int(ctf[8])
    else:
        last = int(parameters["movie_last"])

    return last


def check_parameter_consistency(parameters):
    if (
        parameters["data_mode"] == "spr"
        and "extract_box" in parameters.keys() and parameters["extract_box"] > 0
        and "frealign" not in parameters["extract_fmt"].lower()
        and "relion" not in parameters["extract_fmt"].lower()
        and "eman" not in parameters["extract_fmt"].lower()
        and not int(parameters["class_num"]) > 0
    ):
        raise Exception(
            "Attempting to extract particles without specifying a valid format.\n\tPlease specify a valid value for -extract_fmt"
        )

    check_half_tomograms_for_denoising(parameters)


def check_imported_coordinates(parameters, names):
    """Refuse to launch a coordinate import that would find no particles.

    Each tilt-series reads <folder>/<tilt-series>.spk, and one without a file only logs a
    warning and gets 0 particles; when none has one, the block used to run every tilt-series
    and only the final merge stopped with "no particles were found". Check that once here.
    """
    # only blocks whose own form chooses the import; later blocks inherit the method too
    block = parameters.get("micromon_block")
    if block == "tomo-picking":
        method = parameters.get("tomo_pick_method")
    elif block == "tomo-preprocessing":
        method = parameters.get("tomo_spk_method")
    else:
        return
    if method != "import":
        return
    if block == "tomo-picking":
        folder_value = parameters.get("tomo_pick_files") or parameters.get("tomo_spk_files")
    else:
        folder_value = parameters.get("tomo_spk_files")
    folder = resolve_path(folder_value) if folder_value else ""
    if not folder or not os.path.isdir(folder):
        raise Exception(
            "Import particle coordinates (*.spk): "
            + (f"folder {folder} does not exist" if folder else "choose the folder with the .spk files")
        )
    names = [name for name in names if name]
    if not names:
        return
    available = sorted(path.stem for path in Path(folder).glob("*.spk"))
    found = [name for name in names if name in set(available)]
    if found:
        missing = len(names) - len(found)
        if missing:
            logger.warning(
                f"{missing} of {len(names)} tilt-series have no .spk file in {folder} and will get no particles"
            )
        return

    def _some(items):
        return ", ".join(items[:5]) + (f" and {len(items) - 5} more" if len(items) > 5 else "")

    raise Exception(
        f"Import particle coordinates (*.spk): {folder} has no .spk file for any of the "
        f"{len(names)} tilt-series of this block ({_some(names)}). "
        + (
            f"It has {len(available)} .spk file(s) for other tilt-series ({_some([n + '.spk' for n in available])}). "
            if available
            else "It has no .spk files. "
        )
        + "Choose the folder with a <tilt-series name>.spk file for these tilt-series."
    )


def denoiser_needing_half_tomograms(parameters):
    """Name of the denoiser that will read half-tomograms, or None.

    Mirrors the conditions under which tomo_swarm runs denoising in sessions and
    pre-processing blocks: a denoiser whose model file is missing is skipped
    there, so it does not need half-tomograms either.
    """
    method = parameters.get("tomo_denoise_method")
    if method == "noise2map":
        return "Noise2Map"
    if method == "cryocare":
        if os.path.exists(resolve_path(parameters.get("tomo_denoise_cryocare_model"))):
            return "cryoCARE"
    elif method == "isonet2":
        model = resolve_path(parameters.get("tomo_denoise_isonet2_predict_model"))
        # noise-to-noise checkpoints read half-tomograms, and that is only visible in the name
        if os.path.exists(model) and "n2n_" in os.path.basename(model):
            return f"IsoNet2 noise-to-noise model {os.path.basename(model)}"
    return None


def check_half_tomograms_for_denoising(parameters):
    """Fail before any processing when denoising will need half-tomograms that will never be made.

    Without this, every tilt-series is aligned and reconstructed first, and the job
    then fails in the denoiser on a missing *_half1.rec file.
    """
    if parameters.get("data_mode") != "tomo":
        return
    # only sessions ("") and pre-processing blocks denoise inside tomo_swarm
    if parameters.get("micromon_block") not in ("", "tomo-preprocessing"):
        return
    if parameters.get("tomo_rec_generate_halves"):
        return
    denoiser = denoiser_needing_half_tomograms(parameters)
    if denoiser:
        raise Exception(
            f"Denoising with {denoiser} requires half-tomograms, but half-tomogram generation is turned off. "
            "Enable 'Generate half-tomograms' (tomo_rec_generate_halves) in the Tomogram reconstruction tab, "
            "or choose a denoising method or model that does not use half-tomograms."
        )


# toml.dump writes Path values as "PosixPath('/abs/path')". argparse type=Path can
# then wrap that string into a Path whose name is the literal repr. Dumping that
# Path again nests another repr, and the inner double quotes are not escaped, so
# the file is no longer valid TOML.
_PATH_CTORS = r"PosixPath|WindowsPath|PurePosixPath|PureWindowsPath|PurePath|Path"
_PATHLIB_REPR = re.compile(
    rf"^(?:{_PATH_CTORS})\((['\"])(.*)\1\)$",
    re.DOTALL,
)
_PATHLIB_CALL = re.compile(
    rf"(?:{_PATH_CTORS})\((['\"])(.*?)\1\)",
    re.DOTALL,
)
_TOML_ASSIGN = re.compile(r"^(\s*[A-Za-z0-9_.-]+\s*=\s*)(.*)$")


def resolve_path(parameter):
    """Return a filesystem path string, unwrapping pathlib reprs if needed."""
    if not parameter:
        return str(parameter)
    text = str(parameter)
    seen = set()
    while text not in seen:
        seen.add(text)
        match = _PATHLIB_REPR.fullmatch(text)
        if not match:
            break
        text = match.group(2)
    return text


def _toml_basic_string(value):
    escaped = (
        str(value)
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )
    return f'"{escaped}"'


def repair_posixpath_toml(text):
    """Turn pathlib reprs embedded in a TOML document into plain path strings.

    Returns the repaired document and whether any line changed. A document that
    only quotes a single ``PosixPath('...')`` is left alone, because that form
    already parses. Nested reprs such as ``PosixPath("PosixPath('/path')")``
    do not parse, and those lines are rewritten.
    """
    lines = []
    changed = False
    for line in text.splitlines(keepends=True):
        ending = ""
        body = line
        if body.endswith("\r\n"):
            ending = "\r\n"
            body = body[:-2]
        elif body.endswith("\n"):
            ending = "\n"
            body = body[:-1]
        if "Path(" not in body:
            lines.append(line)
            continue
        match = _TOML_ASSIGN.match(body)
        if not match or not _PATHLIB_CALL.search(match.group(2)):
            lines.append(line)
            continue
        # A single quoted repr parses. Only rewrite values whose quotes no
        # longer balance, which is what a second dump produces.
        value = match.group(2).strip()
        if value.count('"') <= 2 and value.startswith('"') and value.endswith('"'):
            lines.append(line)
            continue
        unwrapped = value
        previous = None
        while unwrapped != previous:
            previous = unwrapped
            unwrapped = _PATHLIB_CALL.sub(r"\2", unwrapped)
        if len(unwrapped) >= 2 and unwrapped[0] == unwrapped[-1] and unwrapped[0] in "\"'":
            unwrapped = unwrapped[1:-1]
        previous = None
        while unwrapped != previous:
            previous = unwrapped
            unwrapped = _PATHLIB_CALL.sub(r"\2", unwrapped)
        rewritten = match.group(1) + _toml_basic_string(unwrapped.strip())
        if rewritten != body:
            changed = True
            body = rewritten
        lines.append(body + ending)
    return "".join(lines), changed


def value_for_storage(value):
    """Store paths as plain strings so toml.dump does not write a pathlib repr."""
    if isinstance(value, (list, tuple)):
        return [value_for_storage(item) for item in value]
    if isinstance(value, Path):
        return resolve_path(value)
    if isinstance(value, str) and "Path(" in value:
        parts = [part.strip() for part in value.split(",")]
        if any(_PATHLIB_REPR.fullmatch(part) for part in parts):
            return ",".join(
                resolve_path(part) if _PATHLIB_REPR.fullmatch(part) else part
                for part in parts
            )
    return value


def parameters_for_storage(parameters):
    return {key: value_for_storage(value) for key, value in parameters.items()}


def load_toml_document(configuration_file):
    """Load a TOML file, repairing nested pathlib reprs when the text is invalid."""
    with open(configuration_file) as handle:
        text = handle.read()
    try:
        return toml.loads(text)
    except toml.TomlDecodeError as error:
        repaired, changed = repair_posixpath_toml(text)
        if not changed:
            raise
        try:
            loaded = toml.loads(repaired)
        except toml.TomlDecodeError:
            raise error
        logger.warning(
            "Repaired nested pathlib paths in %s", configuration_file
        )
        try:
            with open(configuration_file, "w") as handle:
                handle.write(repaired)
        except OSError:
            logger.warning("Could not rewrite repaired configuration %s", configuration_file)
        return loaded


def resolve_path_list(parameter):
    """Resolve a comma-separated path parameter into a list of paths."""
    if not parameter:
        return []
    if isinstance(parameter, (list, tuple)):
        return [str(resolve_path(part)).strip() for part in parameter if str(part).strip()]
    resolved = str(resolve_path(parameter))
    if resolved.startswith("[") and resolved.endswith("]"):
        import ast
        try:
            parsed = ast.literal_eval(resolved)
            if isinstance(parsed, (list, tuple)):
                return [str(resolve_path(part)).strip() for part in parsed if str(part).strip()]
        except (SyntaxError, ValueError):
            pass
    return [part.strip() for part in resolved.split(",") if part.strip()]


def data_parent_parameter(parameters, parent_parameters=None):
    """Return data_parent, preferring explicit CLI or params-file input over inherited config."""
    for source in (parent_parameters, parameters):
        if not source:
            continue
        value = source.get("data_parent")
        if value not in (None, ".", ""):
            return value
    return None


def primary_data_parent(parameter):
    """Return the first path from a comma-separated data_parent value."""
    parts = resolve_path_list(parameter)
    return parts[0] if parts else None


# Parameters that name a folder of *_seg.rec segmentations. They all mean the same folder,
# so one set in an ancestor block (or in this block under another name) answers the others.
SEGMENTATION_FOLDER_KEYS = (
    "detect_milo_segmentation_dir",
    "detect_milo_segmentation_path",
    "detect_nn3d_segmentation_dir",
    "detect_nn3d_segmentation_path",
    "detect_fulltilt_segmentation_path",
    "detect_easymode_segmentation_path",
    "tomo_pick_segmentation_path",
    "tomo_srf_segmentation_path",
)


def _has_segmentations(folder):
    return bool(folder) and len(glob.glob(os.path.join(str(folder), "*_seg.rec"))) > 0


def _segmentation_folder_of(path):
    """The folder holding *_seg.rec for a chosen path: the path itself, or its mrc/ (a block folder)."""
    if _has_segmentations(path):
        return str(path)
    mrc = os.path.join(str(path), "mrc")
    if _has_segmentations(mrc):
        return mrc
    return None


def _explicit_segmentation_value(parameters, keys):
    for key in keys:
        value = resolve_path(parameters.get(key)) if parameters.get(key) else ""
        if value and value not in ("auto", "None", "."):
            return value
    return None


def resolve_segmentation_folder(parameters, key, max_depth=50):
    """Return the folder of *_seg.rec files that parameter `key` stands for.

    - A folder holding *_seg.rec is used as is; a segmentation block's folder resolves to its mrc/.
    - "auto" (or empty) takes the segmentation set in this block under another name, then walks up
      data_parent: the first ancestor that set one, or whose own mrc/ holds *_seg.rec.

    Raises ValueError with a message for the user when nothing is found.
    """
    value = resolve_path(parameters.get(key)) if parameters.get(key) else ""
    if value and value not in ("auto", "None", "."):
        folder = _segmentation_folder_of(value)
        if folder is None:
            raise ValueError(
                f"No segmentations (*_seg.rec) found in {value} or in {os.path.join(value, 'mrc')}. "
                "Choose the segmentation block, or a folder that holds *_seg.rec files"
            )
        return folder

    others = [k for k in SEGMENTATION_FOLDER_KEYS if k != key]
    explicit = _explicit_segmentation_value(parameters, others)
    if explicit:
        folder = _segmentation_folder_of(explicit)
        if folder:
            return folder

    seen = set()
    parent = primary_data_parent(parameters.get("data_parent"))
    for _ in range(max_depth):
        if not parent:
            break
        parent = str(Path(resolve_path(parent)).resolve())
        if parent in seen:
            break
        seen.add(parent)
        parent_parameters = load_pyp_parameters(parent) or {}
        explicit = _explicit_segmentation_value(parent_parameters, SEGMENTATION_FOLDER_KEYS)
        if explicit:
            folder = _segmentation_folder_of(explicit)
            if folder:
                return folder
        if _has_segmentations(os.path.join(parent, "mrc")):
            return os.path.join(parent, "mrc")
        parent = primary_data_parent(parent_parameters.get("data_parent"))

    raise ValueError(
        "The segmentation is set to auto, but no upstream block has segmentations (*_seg.rec). "
        "Choose the segmentation block in this block's parameters"
    )


def resolve_segmentation_parameters(parameters, keys=None):
    """Replace auto or block-folder values of the segmentation parameters by the *_seg.rec folder.

    Only keys whose features are in use need resolving, so pass them in `keys`; failures raise.
    """
    for key in keys if keys is not None else SEGMENTATION_FOLDER_KEYS:
        parameters[key] = resolve_segmentation_folder(parameters, key)
    return parameters


def primary_data_path(parameter):
    """Return the first path from a comma-separated data_path value."""
    parts = resolve_path_list(parameter)
    return parts[0] if parts else None


def resolve_data_path(parameter):
    """Resolve the primary (first) path from a comma-separated data_path value."""
    primary = primary_data_path(parameter)
    if primary:
        return resolve_path(primary)
    return resolve_path(parameter)


def is_recursive_data_path_pattern(pattern):
    """True when a data_path entry uses ** for recursive glob matching."""
    return "**" in str(pattern)


def glob_data_paths(parameter, parameters=None):
    """Glob files matching each comma-separated data_path pattern."""
    files = []
    seen = set()
    for part in resolve_path_list(parameter):
        for match in iter_data_path_file_matches(part):
            if match not in seen:
                seen.add(match)
                files.append(match)
    return files


def glob_data_path_mdoc(parameter):
    """Glob mdoc files matching each comma-separated data_path_mdoc pattern."""
    files = []
    seen = set()
    for part in resolve_path_list(parameter):
        for match in sorted(glob.glob(resolve_path(part))):
            if match not in seen:
                seen.add(match)
                files.append(match)
    return files


def primary_data_path_mdoc(parameter):
    """Return the first path from a comma-separated data_path_mdoc value."""
    parts = resolve_path_list(parameter)
    return parts[0] if parts else None


def resolve_gain_reference_list(parameter):
    """Resolve a comma-separated gain_reference parameter into a list of paths."""
    return resolve_path_list(parameter)


def normalize_gain_path(path):
    """Return an absolute path to an on-disk gain reference file."""
    if not path:
        return None
    resolved = resolve_path(path)
    if not resolved:
        return None
    return os.path.abspath(resolved)


def primary_gain_reference(parameter):
    """Return the first absolute gain reference path from parameters."""
    for path in resolve_gain_reference_list(parameter or ""):
        normalized = normalize_gain_path(path)
        if normalized:
            return normalized
    return None


def gain_references_filename(data_set):
    return f"{data_set}.gain_references"


# File settings that can differ between merged tomography datasets. Alignment
# choices stay on the merged project's single parameter set.
MOVIE_SOURCE_KEYS = (
    "movie_pattern",
    "movie_source",
    "movie_no_frames",
    "movie_eer_frames",
    "movie_eer_reduce",
)


def gain_source_stems_filename(data_set):
    return f"{data_set}.gain_source_stems"


def load_gain_source_stems(data_set, project_dir=None):
    """Load source index -> set of micrograph stems recorded at link time."""
    path = Path(resolve_project_dir(project_dir)) / gain_source_stems_filename(data_set)
    stems_by_source = {}
    if not path.is_file():
        return stems_by_source
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        try:
            idx = int(parts[0].strip())
        except ValueError:
            continue
        stems_by_source.setdefault(idx, set()).add(parts[1].strip())
    return stems_by_source


def save_gain_source_stems(data_set, stems_by_source, project_dir=None):
    path = Path(resolve_project_dir(project_dir)) / gain_source_stems_filename(data_set)
    lines = []
    for idx in sorted(stems_by_source):
        for stem in sorted(stems_by_source[idx]):
            if stem:
                lines.append(f"{idx}\t{stem}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def record_source_stems_for_raw_names(names, path_idx, stems_by_source):
    """Remember which data_path index each linked raw/ file came from."""
    stems_by_source.setdefault(path_idx, set())
    for name in names:
        if "gain" in name.lower():
            continue
        stems_by_source[path_idx].add(micrograph_stem_from_raw_name(name))


def build_gain_source_stems_from_raw(parameters, project_dir=None, source_roots=None):
    """Infer source index per micrograph stem from raw/ symlinks (for older projects)."""
    stems_by_source = {}
    raw_dest = Path(resolve_project_dir(project_dir)) / "raw"
    if not raw_dest.is_dir():
        return stems_by_source
    roots = source_roots or data_source_path_list(parameters)
    for name in os.listdir(raw_dest):
        if "gain" in name.lower():
            continue
        stem = micrograph_stem_from_raw_name(name)
        idx = source_index_for_raw_stem(stem, parameters, project_dir)
        if idx is None and roots:
            raw_file = raw_dest / name
            if raw_file.is_symlink() or raw_file.exists():
                target = os.path.realpath(str(raw_file))
                idx = source_index_for_file(target, roots)
        if idx is not None:
            stems_by_source.setdefault(idx, set()).add(stem)
    return stems_by_source


def remap_gain_source_stems(data_set, stem_map, project_dir=None):
    if not stem_map:
        return
    stems_by_source = load_gain_source_stems(data_set, project_dir)
    if not stems_by_source:
        return
    remapped = {}
    for idx, stems in stems_by_source.items():
        remapped[idx] = set()
        for stem in stems:
            new_stem = stem
            for src_stem, dest_stem in sorted(stem_map.items(), key=lambda x: -len(x[0])):
                if stem == src_stem or stem.startswith(src_stem + "_"):
                    remainder = stem[len(src_stem):]
                    new_stem = dest_stem + remainder
                    break
            remapped[idx].add(new_stem)
    save_gain_source_stems(data_set, remapped, project_dir)


def resolve_project_dir(project_dir=None):
    """Project directory (not per-movie scratch), from argument or project_folder.txt."""
    if project_dir is not None:
        return str(project_dir)
    stamp = Path("project_folder.txt")
    if stamp.is_file():
        return stamp.read_text().strip()
    return os.getcwd()


def load_gain_reference_map(data_set, project_dir=None):
    """Load micrograph stem -> gain reference path from the project map file."""
    path = Path(resolve_project_dir(project_dir)) / gain_references_filename(data_set)
    mapping = {}
    if not path.is_file():
        return mapping
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t", 1)
        if len(parts) == 2:
            mapping[parts[0].strip()] = parts[1].strip()
    return mapping


def save_gain_reference_map(data_set, mapping, project_dir=None):
    path = Path(resolve_project_dir(project_dir)) / gain_references_filename(data_set)
    lines = [f"{stem}\t{gain_path}" for stem, gain_path in sorted(mapping.items()) if stem and gain_path]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def has_multiple_data_sources(parameters):
    """True when data_path or data_parent lists more than one comma-separated source."""
    if len(resolve_path_list(parameters.get("data_path") or "")) > 1:
        return True
    return len(resolve_path_list(parameters.get("data_parent") or "")) > 1


def load_parent_micrograph_list_entries(data_parent_parameter, extensions=(".micrographs", ".films")):
    """Merge tilt-series names from parent pkl/*.pkl files or .micrographs/.films lists."""
    merged = []
    seen = set()
    for parent_root in resolve_path_list(data_parent_parameter or ""):
        pkl_dir = Path(parent_root) / "pkl"
        if pkl_dir.is_dir():
            for path in sorted(pkl_dir.glob("*.pkl")):
                if path.is_file() and path.stem not in seen:
                    merged.append(path.stem)
                    seen.add(path.stem)
    if merged:
        return merged

    for parent_root in resolve_path_list(data_parent_parameter or ""):
        for ext in extensions:
            parent_params = load_parameters(parent_root)
            candidates = []
            if parent_params and parent_params.get("data_set"):
                candidates.append(
                    os.path.join(parent_root, parent_params["data_set"] + ext),
                )
            candidates.append(os.path.join(parent_root, Path(parent_root).name + ext))
            source = next((path for path in candidates if os.path.isfile(path)), None)
            if source is None:
                matches = sorted(glob.glob(os.path.join(parent_root, "*" + ext)))
                source = matches[0] if len(matches) == 1 else None
            if not source:
                continue
            with open(source) as handle:
                for line in handle:
                    name = line.strip()
                    if name and name not in seen:
                        merged.append(name)
                        seen.add(name)
    return merged


def data_source_path_list(parameters):
    """Path list used to match micrographs to sources (data_path, else multi data_parent)."""
    data_paths = resolve_path_list(parameters.get("data_path") or "")
    if len(data_paths) > 1:
        return data_paths
    parent_paths = resolve_path_list(parameters.get("data_parent") or "")
    if len(parent_paths) > 1:
        return parent_paths
    return data_paths


def gain_reference_list_for_data_paths(parameters):
    """Return one absolute gain path (or None) per data source (data_path or data_parent)."""
    data_paths = data_source_path_list(parameters)
    raw_gain_paths = resolve_gain_reference_list(parameters.get("gain_reference") or "")
    if not raw_gain_paths:
        return []
    normalized = [normalize_gain_path(path) for path in raw_gain_paths]
    if len(data_paths) <= 1:
        return [path for path in normalized if path]
    if len(raw_gain_paths) == len(data_paths):
        return normalized
    if len(raw_gain_paths) < len(data_paths):
        return normalized + [None] * (len(data_paths) - len(raw_gain_paths))
    raise Exception(
        f"gain_reference has {len(raw_gain_paths)} path(s) but there are {len(data_paths)} data source(s); "
        "provide at most one comma-separated gain reference per source."
    )


def iter_data_path_file_matches(pattern, parameters=None):
    """Yield data files for a data_path entry (glob pattern, file path, or project directory)."""
    pattern = str(pattern).strip()
    if not pattern:
        return
    if any(ch in pattern for ch in ("*", "?", "[")):
        resolved = resolve_path(pattern)
        for match in sorted(glob.glob(resolved, recursive=is_recursive_data_path_pattern(pattern))):
            if os.path.isfile(match):
                yield match
        return
    path = Path(resolve_path(pattern))
    if path.is_file():
        yield str(path)
        return
    if path.is_dir():
        for sub in ("raw/*.*", "raw/*", "*.*", "*"):
            matches = glob.glob(str(path / sub))
            if matches:
                for match in matches:
                    if os.path.isfile(match):
                        yield match
                return
        return
    for match in glob.glob(pattern):
        if os.path.isfile(match):
            yield match


def micrograph_in_data_path_source(stem, pattern):
    """True if micrograph stem matches files from a data_path glob pattern."""
    for match in iter_data_path_file_matches(pattern):
        src_stem = micrograph_stem_from_raw_name(os.path.basename(match))
        if stem == src_stem or stem.startswith(src_stem + "_"):
            return True
    return False


def data_path_root(pattern):
    """Directory or project root associated with a data_path entry (glob or folder)."""
    pattern = str(pattern).strip()
    if is_recursive_data_path_pattern(pattern):
        prefix = pattern.split("**", 1)[0].rstrip("/")
        return Path(resolve_path(prefix)).resolve()
    path = Path(pattern)
    if any(ch in pattern for ch in ("*", "?", "[")):
        return path.parent.resolve()
    if path.is_dir():
        return path.resolve()
    return path.parent.resolve()


def source_index_for_file(target, patterns, allow_root_match=True, parameters=None):
    """Find which data_path list index produced a given source file."""
    target = os.path.realpath(target)
    for idx, pattern in enumerate(patterns):
        if not pattern:
            continue
        for match in iter_data_path_file_matches(pattern, parameters):
            if os.path.realpath(match) == target:
                return idx
    if not allow_root_match:
        return None
    best_idx = None
    best_root_len = -1
    for idx, pattern in enumerate(patterns):
        if not pattern:
            continue
        root = data_path_root(pattern)
        try:
            Path(target).relative_to(root)
        except ValueError:
            continue
        root_len = len(str(root))
        if root_len > best_root_len:
            best_root_len = root_len
            best_idx = idx
    return best_idx


def source_index_for_roots(target, roots):
    """Find which project root contains a given source file."""
    return source_index_for_file(target, roots)


def assign_gain_reference_for_raw_names(names, path_idx, gain_list, mapping):
    """Record absolute gain reference paths for micrograph stems linked at path_idx."""
    if path_idx >= len(gain_list) or not gain_list[path_idx]:
        return
    gain_path = gain_list[path_idx]
    for name in names:
        if "gain" in name.lower():
            continue
        mapping[micrograph_stem_from_raw_name(name)] = gain_path


def primary_configured_gain(gain_list):
    """First non-empty gain path from a per-source gain list."""
    for path in gain_list or []:
        if path:
            return path
    return None


def recorded_source_index_for_stem(stem, stems_by_source):
    """Source index from link-time tags (non-zero sources checked before source 0)."""
    if not stems_by_source:
        return None
    for idx in sorted(stems_by_source.keys()):
        if idx == 0:
            continue
        if stem in stems_by_source[idx]:
            return idx
    if 0 in stems_by_source and stem in stems_by_source[0]:
        return 0
    return None


def is_stem_on_secondary_source(stem, stems_by_source):
    """True if link-time tags place this micrograph on data_path index > 0."""
    for idx in stems_by_source:
        if idx > 0 and stem in stems_by_source[idx]:
            return True
    return False


def gain_path_from_recorded_source(stem, gain_list, stems_by_source):
    """
    Return (gain_path, authoritative) using link-time source tags only.
    authoritative True + path None means this source has no gain by design.
    """
    idx = recorded_source_index_for_stem(stem, stems_by_source)
    if idx is None:
        return None, False
    if idx > 0:
        if idx >= len(gain_list) or not gain_list[idx]:
            return None, True
        path = normalize_gain_path(gain_list[idx])
        if path and os.path.isfile(path):
            return path, True
        return None, True
    if gain_list and gain_list[0]:
        path = normalize_gain_path(gain_list[0])
        if path and os.path.isfile(path):
            return path, True
        return None, False
    return None, True


def stem_allowed_gain_from_map(stem, gain_list, stems_by_source, mapped_path):
    """False when a cached map entry would apply the wrong source's gain."""
    if not stems_by_source:
        return True
    if is_stem_on_secondary_source(stem, stems_by_source):
        idx = recorded_source_index_for_stem(stem, stems_by_source)
        if idx is None or idx >= len(gain_list) or not gain_list[idx]:
            return False
        return normalize_gain_path(mapped_path) == normalize_gain_path(gain_list[idx])
    if 0 in stems_by_source and stem in stems_by_source[0]:
        if gain_list and gain_list[0]:
            return normalize_gain_path(mapped_path) == normalize_gain_path(gain_list[0])
    return False


def gain_path_for_source_index(idx, gain_list):
    if idx is None or idx >= len(gain_list) or not gain_list[idx]:
        return None
    path = normalize_gain_path(gain_list[idx])
    if path and os.path.isfile(path):
        return path
    return None


def data_path_index_for_micrograph(stem, parameters, project_dir=None):
    """Return the data source list index for a micrograph stem (from globs, not raw/)."""
    data_paths = data_source_path_list(parameters)
    if not data_paths:
        return None
    project_root = resolve_project_dir(project_dir)

    best_idx = None
    best_prefix_len = -1
    for idx, pattern in enumerate(data_paths):
        for match in iter_data_path_file_matches(pattern, parameters):
            src_stem = micrograph_stem_from_raw_name(os.path.basename(match))
            if stem == src_stem:
                return idx
            if stem.startswith(src_stem + "_") and len(src_stem) > best_prefix_len:
                best_prefix_len = len(src_stem)
                best_idx = idx

    raw_dest = Path(project_root) / "raw"
    if raw_dest.is_dir():
        for name in os.listdir(raw_dest):
            if micrograph_stem_from_raw_name(name) != stem:
                continue
            raw_file = raw_dest / name
            if not (raw_file.is_symlink() or raw_file.exists()):
                continue
            target = os.path.realpath(str(raw_file))
            idx = source_index_for_file(
                target, data_paths, allow_root_match=len(data_paths) <= 1,
                parameters=parameters,
            )
            if idx is not None:
                return idx
    return best_idx


def build_gain_map_from_data_path_patterns(parameters, project_dir=None):
    """Map micrograph stems to absolute gain paths using data_path globs and parameters."""
    mapping = {}
    gain_list = gain_reference_list_for_data_paths(parameters)
    data_paths = data_source_path_list(parameters)
    if not data_paths:
        return mapping

    stems = set()
    raw_dest = Path(resolve_project_dir(project_dir)) / "raw"
    if raw_dest.is_dir():
        stems.update(
            micrograph_stem_from_raw_name(name)
            for name in os.listdir(raw_dest)
            if "gain" not in name.lower()
        )
    micrographs_file = Path(resolve_project_dir(project_dir)) / f"{parameters.get('data_set', '')}.micrographs"
    if parameters.get("data_set") and micrographs_file.is_file():
        stems.update(line.strip() for line in micrographs_file.read_text().splitlines() if line.strip())

    stems_by_source = {}
    if has_multiple_data_sources(parameters) and parameters.get("data_set"):
        stems_by_source = load_gain_source_stems(
            parameters["data_set"], project_dir,
        )
    for stem in stems:
        idx = _gain_source_index_for_stem(
            stem, parameters, project_dir, stems_by_source,
        )
        if idx is not None and idx < len(gain_list) and gain_list[idx]:
            mapping[stem] = gain_list[idx]
    return mapping


def _gain_source_index_for_stem(stem, parameters, project_dir, stems_by_source):
    """Resolve which data source index should supply gain (tags first, then raw/ symlinks)."""
    if stems_by_source:
        recorded = recorded_source_index_for_stem(stem, stems_by_source)
        if recorded is not None:
            return recorded
    idx = source_index_for_raw_stem(stem, parameters, project_dir)
    if idx is None:
        idx = data_path_index_for_micrograph(stem, parameters, project_dir)
    return idx


def source_index_for_raw_stem(stem, parameters, project_dir=None):
    """Find which data source index a linked raw/ micrograph came from."""
    raw_dest = Path(resolve_project_dir(project_dir)) / "raw"
    if not raw_dest.is_dir():
        return None
    data_path_parts = data_source_path_list(parameters)
    for name in os.listdir(raw_dest):
        if micrograph_stem_from_raw_name(name) != stem:
            continue
        raw_file = raw_dest / name
        if not (raw_file.is_symlink() or raw_file.exists()):
            continue
        target = os.path.realpath(str(raw_file))
        if data_path_parts:
            strict = len(data_path_parts) > 1
            idx = source_index_for_file(
                target, data_path_parts, allow_root_match=not strict,
                parameters=parameters,
            )
            if idx is not None:
                return idx
            if not strict:
                idx = source_index_for_roots(target, data_path_parts)
                if idx is not None:
                    return idx
    return None


def micrograph_stem_from_raw_name(name):
    return os.path.splitext(name.replace(".tar", ""))[0]


def dataset_name_for_gain_map(parameters, project_dir=None):
    """Dataset key used for ``{name}.gain_references``."""
    for key in ("data_set", "stream_session_name", "refine_dataset"):
        value = parameters.get(key)
        if value:
            return value
    return Path(resolve_project_dir(project_dir)).name


def micrograph_stems_for_lookup(name):
    """Candidate map keys for a micrograph name."""
    stems = []
    for candidate in (name, Path(name).stem, micrograph_stem_from_raw_name(name)):
        if candidate and candidate not in stems:
            stems.append(candidate)
    return stems


def resolve_gain_path_from_map(mapped_path, project_dir=None, gain_list=None):
    """Resolve a gain path stored in the map to an on-disk absolute path."""
    if not mapped_path or not str(mapped_path).strip():
        return None
    raw = str(mapped_path).strip()
    project_root = resolve_project_dir(project_dir)
    candidates = [raw]
    norm = normalize_gain_path(raw)
    if norm and norm not in candidates:
        candidates.append(norm)
    if not os.path.isabs(raw):
        rel = str(Path(project_root) / raw)
        if rel not in candidates:
            candidates.append(rel)
    basename = os.path.basename(raw)
    for path in gain_list or []:
        if path and os.path.basename(path) == basename and path not in candidates:
            candidates.append(path)
    seen = set()
    for path in candidates:
        if not path or path in seen:
            continue
        seen.add(path)
        try:
            if os.path.isfile(path):
                return os.path.abspath(path)
            real = os.path.realpath(path)
            seen.add(real)
            if os.path.isfile(real):
                return real
        except OSError:
            continue
    return norm or raw


def load_gain_reference_map_for_project(parameters, project_dir=None):
    """Load the gain map, trying several dataset keys and a single-file fallback."""
    project_root = resolve_project_dir(project_dir)
    tried = set()
    for data_set in (
        dataset_name_for_gain_map(parameters, project_root),
        parameters.get("data_set"),
        parameters.get("stream_session_name"),
        Path(project_root).name,
    ):
        if not data_set or data_set in tried:
            continue
        tried.add(data_set)
        mapping = load_gain_reference_map(data_set, project_root)
        if mapping:
            return mapping, data_set
    matches = sorted(Path(project_root).glob("*.gain_references"))
    if len(matches) == 1:
        mapping = {}
        for line in matches[0].read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 1)
            if len(parts) == 2:
                mapping[parts[0].strip()] = parts[1].strip()
        if mapping:
            return mapping, matches[0].name.replace(".gain_references", "")
    return {}, dataset_name_for_gain_map(parameters, project_root)


def lookup_gain_path_in_mapping(name, mapping, project_dir=None, gain_list=None):
    """Return resolved gain path when any stem alias for ``name`` is in ``mapping``."""
    for stem in micrograph_stems_for_lookup(name):
        if stem in mapping:
            return resolve_gain_path_from_map(mapping[stem], project_dir, gain_list)
    return None


def gain_reference_for_source_file(file_path, parameters, project_dir=None):
    """Resolve gain reference for a concrete on-disk data file.

    Used by pypgain and other paths that read movies directly from ``data_path``
    rather than through ``raw/`` symlinks. The map is consulted first; otherwise
    the file is matched to its ``data_path`` source index.
    """
    if not file_path:
        return None
    project_root = resolve_project_dir(project_dir)
    stem = micrograph_stem_from_raw_name(os.path.basename(file_path))
    gain_list = gain_reference_list_for_data_paths(parameters)
    multi_source = has_multiple_data_sources(parameters)

    ancestor = gain_maps_from_data_parents(parameters, project_root)
    ancestor_path = lookup_gain_path_in_mapping(stem, ancestor, project_root, gain_list)
    if ancestor_path:
        return ancestor_path

    mapping, data_set = load_gain_reference_map_for_project(parameters, project_root)
    if not mapping and multi_source and data_set:
        mapping = build_gain_reference_map_from_raw(
            parameters, project_dir=project_root,
        )
        if mapping:
            save_gain_reference_map(data_set, mapping, project_root)

    mapped_path = lookup_gain_path_in_mapping(stem, mapping, project_root, gain_list)
    if mapped_path:
        return mapped_path

    data_paths = data_source_path_list(parameters)
    if data_paths and gain_list:
        idx = source_index_for_file(
            file_path, data_paths,
            allow_root_match=len(data_paths) <= 1,
            parameters=parameters,
        )
        if idx is not None and idx < len(gain_list) and gain_list[idx]:
            return resolve_gain_path_from_map(gain_list[idx], project_root, gain_list)

    if multi_source and mapping:
        return None

    if not multi_source and gain_list:
        primary = primary_configured_gain(gain_list)
        if primary:
            return resolve_gain_path_from_map(primary, project_root, gain_list)

    return None


def resolve_tilt_series_source_path(name, project_dir=None, frame_list=None):
    """Real path to a tilt-series source file for per-source gain resolution."""
    project_root = Path(resolve_project_dir(project_dir))
    if frame_list:
        for frame in frame_list:
            candidates = [Path(frame)]
            if not candidates[0].is_absolute():
                candidates.extend([
                    Path.cwd() / frame,
                    project_root / frame,
                    project_root / "raw" / Path(frame).name,
                ])
            for candidate in candidates:
                if candidate.is_file() or candidate.is_symlink():
                    return os.path.realpath(str(candidate))
    raw_dest = project_root / "raw"
    if raw_dest.is_dir():
        for entry in os.listdir(raw_dest):
            if micrograph_stem_from_raw_name(entry) != name:
                continue
            raw_file = raw_dest / entry
            if raw_file.is_symlink() or raw_file.exists():
                return os.path.realpath(str(raw_file))
    return None


def build_gain_reference_map_from_raw(parameters, source_roots=None, project_dir=None):
    """Build the per-micrograph gain map by following raw/ symlinks to their source.

    For every file in raw/, resolve the symlink to its real source path and find
    which data_path source it came from via *exact* realpath match (no fuzzy
    parent-directory matching). The micrograph then inherits that source's gain
    reference. Micrographs whose source has no gain reference get no entry, and
    are therefore not gain-corrected. This is fully deterministic and does not
    depend on whether the linking step ran during this invocation.
    """
    mapping = {}
    gain_list = gain_reference_list_for_data_paths(parameters)
    if not gain_list:
        return mapping
    data_paths = data_source_path_list(parameters)
    if not data_paths:
        return mapping

    # index each source file by its real path and (as a fallback robust to NFS
    # mount aliases) by its basename. Basenames are only used when unambiguous.
    realpath_to_idx = {}
    basename_to_idxs = {}
    for idx, pattern in enumerate(data_paths):
        for match in iter_data_path_file_matches(pattern, parameters):
            realpath_to_idx.setdefault(os.path.realpath(match), idx)
            basename_to_idxs.setdefault(os.path.basename(match), set()).add(idx)

    def resolve_idx(raw_file):
        target = os.path.realpath(str(raw_file))
        idx = realpath_to_idx.get(target)
        if idx is not None:
            return idx
        for key in (os.path.basename(target), os.path.basename(str(raw_file))):
            idxs = basename_to_idxs.get(key)
            if idxs and len(idxs) == 1:
                return next(iter(idxs))
        return None

    raw_dest = Path(resolve_project_dir(project_dir)) / "raw"
    if not raw_dest.is_dir():
        return mapping
    for name in os.listdir(raw_dest):
        if "gain" in name.lower():
            continue
        raw_file = raw_dest / name
        if not (raw_file.is_symlink() or raw_file.exists()):
            continue
        idx = resolve_idx(raw_file)
        if idx is not None and idx < len(gain_list) and gain_list[idx]:
            mapping[micrograph_stem_from_raw_name(name)] = gain_list[idx]
    return mapping


def gain_maps_from_data_parents(parameters, project_dir=None):
    """Per-stem gain paths recorded on data_parent projects, nearest first.

    A stem kept by a nearer block is not replaced by an older ancestor. Stems
    that the nearer block does not mention are filled from further parents, so a
    merge map that only kept the first dataset still yields the others.
    """
    merged = {}
    if not parameters or parameters == 0:
        return merged
    project_root = resolve_project_dir(project_dir)
    try:
        project_real = os.path.realpath(project_root)
    except OSError:
        project_real = project_root
    for root in iter_data_ancestor_roots(
        parameters.get("data_parent") or "", start=project_root,
    ):
        try:
            if os.path.realpath(str(root)) == project_real:
                continue
        except OSError:
            continue
        parent_params = load_parameters(root)
        if not parent_params or parent_params == 0:
            parent_params = {}
        mapping, _ = load_gain_reference_map_for_project(parent_params, root)
        for stem, gain_path in mapping.items():
            if stem and gain_path:
                merged.setdefault(stem, gain_path)
    return merged


def _overlay_parent_gain_map(mapping, parent_map):
    for stem, gain_path in parent_map.items():
        if stem and gain_path:
            mapping[stem] = gain_path
    return mapping


def sync_gain_reference_map(
    parameters,
    extra_mapping=None,
    micrograph_list=None,
    source_roots=None,
    source_stems_by_idx=None,
):
    """Persist the per-micrograph gain map.

    ``extra_mapping`` (stem -> absolute gain path) is built at link time from
    the gain_reference list. Parent project maps win over that list: a merge
    copies one gain_reference string from the first parent, and a later block
    with a single data_parent must not paint that string onto every series.
    The single configured gain fills stems no parent map mentions.

    For a multi-path raw import with no parent maps, the raw/ symlink rebuild
    stays authoritative. The ``source_roots`` and ``source_stems_by_idx``
    arguments are accepted for backwards compatibility and ignored.
    """
    data_set = parameters.get("data_set")
    if not data_set or not parameters.get("gain_reference"):
        return
    project_dir = resolve_project_dir()
    gain_list = gain_reference_list_for_data_paths(parameters)
    parent_map = gain_maps_from_data_parents(parameters, project_dir)

    if has_multiple_data_sources(parameters) and not parent_map:
        # rebuild authoritatively from raw/ symlink targets every time, so the
        # map is correct even when linking did not run during this invocation
        # (e.g. raw/ was already populated by a previous run).
        mapping = build_gain_reference_map_from_raw(parameters, project_dir=project_dir)
        if extra_mapping:
            for stem, gain_path in extra_mapping.items():
                if gain_path:
                    mapping[stem] = gain_path
        save_gain_reference_map(data_set, mapping, project_dir)
        return

    mapping = load_gain_reference_map(data_set, project_dir)
    if has_multiple_data_sources(parameters):
        # Keep parent-map entries. The raw rebuild only knows sources that have
        # a slot in the single inherited gain_reference string.
        rebuilt = build_gain_reference_map_from_raw(parameters, project_dir=project_dir)
        for stem, gain_path in rebuilt.items():
            if gain_path:
                mapping.setdefault(stem, gain_path)
    if extra_mapping:
        for stem, gain_path in extra_mapping.items():
            if gain_path and stem not in parent_map:
                mapping[stem] = gain_path
    _overlay_parent_gain_map(mapping, parent_map)
    primary = primary_configured_gain(gain_list)
    if primary and micrograph_list:
        for stem in micrograph_list:
            if stem not in parent_map:
                mapping.setdefault(stem, primary)
    save_gain_reference_map(data_set, mapping, project_dir)


def merge_parent_gain_reference_maps(data_parent_parts, dataset, stem_map, parameters):
    """Merge per-micrograph gain paths from parent projects after multi-parent linking."""
    merged = {}
    for parent_root in resolve_path_list(data_parent_parts):
        parent_params = load_parameters(parent_root)
        parent_dataset = (
            parent_params.get("data_set") if parent_params else Path(parent_root).name
        )
        parent_map = load_gain_reference_map(parent_dataset, parent_root)
        for stem, gain_path in parent_map.items():
            new_stem = stem
            if stem_map:
                for src_stem, dest_stem in sorted(stem_map.items(), key=lambda x: -len(x[0])):
                    if stem == src_stem or stem.startswith(src_stem + "_"):
                        remainder = stem[len(src_stem):]
                        new_stem = dest_stem + remainder
                        break
            merged[new_stem] = gain_path
    if not merged and parameters.get("gain_reference"):
        sync_gain_reference_map(parameters, source_roots=data_parent_parts)
        return
    if merged:
        existing = load_gain_reference_map(dataset)
        existing.update(merged)
        save_gain_reference_map(dataset, existing)


def remap_gain_reference_map(data_set, stem_map, project_dir=None):
    """Rename micrograph keys in the gain-reference map after raw stem remapping."""
    if not stem_map:
        return
    mapping = load_gain_reference_map(data_set, project_dir)
    if not mapping:
        return
    remapped = {}
    for stem, gain_path in mapping.items():
        new_stem = stem
        for src_stem, dest_stem in sorted(stem_map.items(), key=lambda x: -len(x[0])):
            if stem == src_stem or stem.startswith(src_stem + "_"):
                remainder = stem[len(src_stem):]
                new_stem = dest_stem + remainder
                break
        remapped[new_stem] = gain_path
    save_gain_reference_map(data_set, remapped, project_dir)


def movie_parameters_filename(data_set):
    return f"{data_set}.movie_parameters"


def snapshot_movie_source_parameters(parameters):
    """Copy the per-dataset movie file settings present on a parameter dict."""
    if not parameters or parameters == 0:
        return {}
    return {
        key: parameters[key]
        for key in MOVIE_SOURCE_KEYS
        if key in parameters and parameters[key] is not None
    }


def _read_movie_parameter_map(path):
    """Load stem -> movie file settings from a sidecar path."""
    mapping = {}
    path = Path(path)
    if not path.is_file():
        return mapping
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        stem, payload = parts[0].strip(), parts[1].strip()
        if not stem or not payload:
            continue
        try:
            bundle = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if not isinstance(bundle, dict):
            continue
        stored = {
            key: bundle[key]
            for key in MOVIE_SOURCE_KEYS
            if key in bundle
        }
        if stored:
            mapping[stem] = stored
    return mapping


def load_movie_parameter_map(data_set, project_dir=None):
    """Load tilt-series stem -> movie file settings from the project sidecar."""
    if not data_set:
        return {}
    path = Path(resolve_project_dir(project_dir)) / movie_parameters_filename(data_set)
    return _read_movie_parameter_map(path)


def save_movie_parameter_map(data_set, mapping, project_dir=None):
    path = Path(resolve_project_dir(project_dir)) / movie_parameters_filename(data_set)
    lines = []
    for stem in sorted(mapping):
        bundle = mapping[stem] or {}
        stored = {
            key: bundle[key]
            for key in MOVIE_SOURCE_KEYS
            if key in bundle and bundle[key] is not None
        }
        if stem and stored:
            lines.append(stem + "\t" + json.dumps(stored, separators=(",", ":")))
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def remap_series_stem(stem, stem_map):
    """Apply a raw-file stem rename, matching the gain-reference map."""
    if not stem_map or not stem:
        return stem
    new_stem = stem
    for src_stem, dest_stem in sorted(stem_map.items(), key=lambda item: -len(item[0])):
        if stem == src_stem or stem.startswith(src_stem + "_"):
            new_stem = dest_stem + stem[len(src_stem):]
            break
    return new_stem


def _movie_parameter_map_in_dir(parameters, project_dir):
    """Load the one movie-parameter sidecar in a project directory."""
    tried = set()
    names = []
    if parameters and parameters != 0:
        for key in ("data_set", "stream_session_name", "refine_dataset"):
            value = parameters.get(key)
            if value:
                names.append(value)
    names.append(Path(project_dir).name)
    for data_set in names:
        if not data_set or data_set in tried:
            continue
        tried.add(data_set)
        mapping = load_movie_parameter_map(data_set, project_dir)
        if mapping:
            return mapping
    matches = sorted(Path(project_dir).glob("*.movie_parameters"))
    if len(matches) == 1:
        return _read_movie_parameter_map(matches[0])
    return {}


def load_movie_parameter_map_for_project(parameters, project_dir=None):
    """Load the movie-parameter map from this project or a data_parent ancestor."""
    project_root = resolve_project_dir(project_dir)
    mapping = _movie_parameter_map_in_dir(parameters, project_root)
    if mapping:
        return mapping
    data_parent = ""
    if parameters and parameters != 0:
        data_parent = parameters.get("data_parent") or ""
    project_real = os.path.realpath(project_root)
    for root in iter_data_ancestor_roots(data_parent, start=project_root):
        if os.path.realpath(root) == project_real:
            continue
        parent_params = load_parameters(root)
        mapping = _movie_parameter_map_in_dir(
            parent_params if parent_params else {},
            root,
        )
        if mapping:
            return mapping
    return {}


def movie_parameters_for_series(name, parameters, project_dir=None):
    """Movie file settings recorded for one tilt series, or an empty dict."""
    if not name:
        return {}
    mapping = load_movie_parameter_map_for_project(parameters, project_dir)
    if not mapping:
        return {}
    for stem in micrograph_stems_for_lookup(name):
        if stem in mapping:
            return dict(mapping[stem])
    return {}


def apply_movie_parameters_for_series(name, parameters, project_dir=None):
    """Overlay one tilt series' movie file settings onto ``parameters``.

    A missing sidecar, or a series with no entry, leaves the global values alone.
    """
    if not parameters or parameters == 0 or not name:
        return parameters
    bundle = movie_parameters_for_series(name, parameters, project_dir)
    for key, value in bundle.items():
        parameters[key] = value
    return parameters


def _parent_tilt_series_names(parent_root):
    """Tilt-series names from a parent's .micrographs list, else pkl stems."""
    from pyp.system.parent_micrographs import (
        find_parent_list_file,
        load_parent_pkl_stems,
        read_micrograph_list_stems,
    )

    source = find_parent_list_file(parent_root, ".micrographs")
    stems = read_micrograph_list_stems(source) if source else set()
    if stems:
        return stems
    parent_key = str(Path(parent_root).resolve())
    return load_parent_pkl_stems([str(parent_root)]).get(parent_key, set())


def _parent_movie_parameter_map(parent_root):
    """A parent's existing per-series map, when that parent was itself a merge."""
    parent_params = load_parameters(parent_root)
    parent_dataset = (
        parent_params.get("data_set") if parent_params else None
    ) or Path(parent_root).name
    mapping = load_movie_parameter_map(parent_dataset, parent_root)
    if mapping:
        return mapping
    if parent_dataset != Path(parent_root).name:
        mapping = load_movie_parameter_map(Path(parent_root).name, parent_root)
        if mapping:
            return mapping
    matches = sorted(Path(parent_root).glob("*.movie_parameters"))
    if len(matches) == 1:
        return _read_movie_parameter_map(matches[0])
    return {}


def merge_parent_movie_parameters(data_parent_parts, dataset, stem_map):
    """Union per-series movie file settings from parent tomography projects.

    A parent that already has a sidecar keeps those entries (with stem renames).
    Otherwise each of its tilt series inherits that parent's movie file settings.
    """
    merged = {}
    for parent_root in resolve_path_list(data_parent_parts):
        parent_map = _parent_movie_parameter_map(parent_root)
        if not parent_map:
            snapshot = snapshot_movie_source_parameters(load_parameters(parent_root))
            if not snapshot:
                continue
            parent_map = {
                stem: dict(snapshot)
                for stem in _parent_tilt_series_names(parent_root)
            }
        for stem, bundle in parent_map.items():
            if not bundle:
                continue
            merged[remap_series_stem(stem, stem_map)] = dict(bundle)
    if merged and dataset:
        save_movie_parameter_map(dataset, merged)
    return merged


def gain_reference_for_micrograph(name, parameters, project_dir=None):
    """Absolute gain reference path for a micrograph, or None.

    Authoritative source of truth is the per-project gain map
    (``{data_set}.gain_references``). Lookup uses several stem aliases and
    resolves stored paths relative to the project directory when needed.
    """
    project_root = resolve_project_dir(project_dir)
    multi_source = has_multiple_data_sources(parameters)
    gain_list = gain_reference_list_for_data_paths(parameters)

    ancestor = gain_maps_from_data_parents(parameters, project_root)
    ancestor_path = lookup_gain_path_in_mapping(name, ancestor, project_root, gain_list)
    if ancestor_path:
        return ancestor_path

    mapping, data_set = load_gain_reference_map_for_project(parameters, project_root)
    if not mapping and multi_source and data_set:
        mapping = build_gain_reference_map_from_raw(
            parameters, project_dir=project_root,
        )
        if mapping:
            save_gain_reference_map(data_set, mapping, project_root)

    path = lookup_gain_path_in_mapping(name, mapping, project_root, gain_list)
    if path:
        return path

    # multi-source project with a populated map: a missing stem means that
    # micrograph's source has no gain reference -> do not apply any gain.
    if multi_source and mapping:
        return None

    # single-source (or legacy project with no map yet): apply the one gain.
    if not multi_source and gain_list:
        primary = primary_configured_gain(gain_list)
        if primary:
            resolved = resolve_gain_path_from_map(primary, project_root, gain_list)
            return resolved if resolved else None

    return None


def stage_gain_reference_for_workdir(gain_path, work_dir=None):
    """Copy an absolute gain reference into the movie scratch dir for ../basename tools."""
    path = normalize_gain_path(gain_path)
    if not path or not os.path.isfile(path):
        return None
    target_dir = Path(work_dir if work_dir is not None else os.getcwd())
    staged = target_dir / Path(path).name
    if not staged.exists():
        shutil.copy2(path, staged)
    return str(staged)


def record_gain_reference_in_metadata(metadata, parameters, project_dir=None):
    """Store per-micrograph gain reference path in metadata pickle data."""
    gain_path = gain_reference_for_micrograph(metadata.micrograph, parameters, project_dir)
    if gain_path:
        metadata.data["gain_reference"] = gain_path
    else:
        metadata.data.pop("gain_reference", None)


def iter_data_ancestor_roots(parameter, max_depth=8, start=None):
    """Yield start (or cwd), data_parent path(s), and each ancestor block via chained data_parent."""
    seen = set()
    queue = [start or os.getcwd()]
    for parent in resolve_path_list(parameter):
        if parent not in queue:
            queue.append(parent)
    depth = 0
    while queue and depth < max_depth:
        next_queue = []
        for root in queue:
            if root in seen:
                continue
            seen.add(root)
            yield root
            parent_params = load_parameters(root)
            if not parent_params or parent_params == 0:
                continue
            for parent in resolve_path_list(parent_params.get("data_parent") or ""):
                if parent not in seen:
                    next_queue.append(parent)
        queue = next_queue
        depth += 1


def find_in_data_parents(parameter, *relative_parts):
    """Find a file under the current project or any comma-separated data_parent path."""
    local = Path(os.getcwd()).joinpath(*relative_parts)
    if local.exists():
        return local
    for parent in resolve_path_list(parameter):
        candidate = Path(parent).joinpath(*relative_parts)
        if candidate.exists():
            return candidate
    return None


def find_in_data_ancestors(parameter, *relative_parts, start=None):
    """Find a file under the project or any ancestor block in the data_parent chain."""
    for root in iter_data_ancestor_roots(parameter, start=start):
        candidate = Path(root).joinpath(*relative_parts)
        if candidate.exists():
            return candidate
    return None


def heal_mrc_averages_from_ancestors(parameter, names=None, root=None):
    """Replace missing or broken mrc/*.mrc links with relative links to ancestor averages.

    Class2D used to write through ``relion/Micrographs`` into the parent picking
    ``mrc/`` folder, leaving ``../../mrc/*.mrc`` links that point at a
    project-level folder that does not exist. Re-point those names at the first
    readable average in the data_parent chain (typically pre-processing).
    """
    from pyp.utils import symlink_force

    root = Path(root or os.getcwd())
    mrc_dir = root / "mrc"
    mrc_dir.mkdir(exist_ok=True)
    if names is None:
        names = []
        for listing in (root.glob("*.films"), root.glob("*.micrographs")):
            for listing_file in listing:
                with open(listing_file) as handle:
                    names = [line.strip() for line in handle if line.strip()]
                if names:
                    break
            if names:
                break
        if not names:
            names = [
                path.stem
                for path in mrc_dir.glob("*.mrc")
                if not path.name.endswith(("_half1.mrc", "_half2.mrc", "_den.mrc"))
            ]
    linked = 0
    for name in names:
        src = find_in_data_ancestors(parameter, "mrc", f"{name}.mrc", start=str(root))
        if src is None:
            continue
        src = Path(src).resolve()
        dest = mrc_dir / f"{name}.mrc"
        if dest.exists() and dest.resolve() == src:
            continue
        if dest.is_symlink() or dest.exists():
            dest.unlink()
        symlink_force(str(src), str(dest))
        linked += 1
    return linked


def glob_in_data_parents(parameter, pattern):
    """Glob across the current project and comma-separated data_parent paths."""
    matches = []
    seen = set()
    for root in [os.getcwd()] + resolve_path_list(parameter):
        for match in sorted(glob.glob(os.path.join(root, pattern))):
            if match not in seen:
                seen.add(match)
                matches.append(match)
    return matches


def glob_in_data_ancestors(parameter, pattern):
    """Glob across the project and ancestor blocks in the data_parent chain."""
    matches = []
    seen = set()
    for root in iter_data_ancestor_roots(parameter):
        for match in sorted(glob.glob(os.path.join(root, pattern))):
            if match not in seen:
                seen.add(match)
                matches.append(match)
    return matches


def glob_in_nearest_data_ancestor(parameter, patterns, skip_start=False):
    """Glob matches from the closest block in the data_parent chain that has any.

    ``glob_in_data_ancestors`` concatenates every ancestor nearest-first, so its
    last entry belongs to the most distant block (e.g. another user's project
    reached through an import). Callers wanting the latest file of the direct
    upstream block should take ``[-1]`` of this list instead.

    ``patterns`` may be a single glob or a sequence; matches are sorted per
    pattern and concatenated in pattern order, all from the same block.
    """
    if isinstance(patterns, str):
        patterns = (patterns,)
    cwd = Path(os.getcwd()).resolve()
    for root in iter_data_ancestor_roots(parameter):
        if skip_start and Path(root).resolve() == cwd:
            continue
        matches = []
        for pattern in patterns:
            matches.extend(sorted(glob.glob(os.path.join(root, pattern))))
        if matches:
            return matches
    return []


def create_micrographs_list(parameters):
    micrographs = "{}.micrographs".format(parameters["data_set"])
    if os.path.exists(micrographs + "_missing"):
        micrographs += "_missing"
    films_file = micrographs.replace(".micrographs", ".films")
    if not os.path.isfile(micrographs) and os.path.isfile(films_file):
        shutil.copy2(films_file, micrographs)
    if not os.path.isfile(micrographs):
        local_pkl = Path("pkl")
        if local_pkl.is_dir():
            pkl_names = sorted(
                path.stem for path in local_pkl.glob("*.pkl") if path.is_file()
            )
            if pkl_names:
                target = "{}.micrographs".format(parameters["data_set"])
                with open(target, "w") as handle:
                    handle.write("\n".join(pkl_names) + "\n")
                micrographs = target
    if not os.path.isfile(micrographs):
        files = []
        if parameters["data_mode"] == "spr":
            types = [
                "raw/" + s
                for s in (
                    "*.dm?",
                    "*.mrc",
                    "*.mrcs",
                    "*.tgz",
                    "*.bz2",
                    "*.tbz",
                    "*.tif",
                    "*.tiff",
                    "*.bz2",
                    "*.eer",
                    "*.st",
                )
            ]
            for t in types:
                files.extend(
                    [
                        os.path.splitext(os.path.basename(s))[0].replace(".tar", "")
                        for s in glob.glob(t)
                    ]
                )
            files = [file for file in files if not "gain" in file.lower()]

        # remake a list if tilt movies (*.tif) are all separated
        movie_extension = Path(parameters["movie_pattern"]).suffix

        # look for mdoc files in mdoc folder(s)
        mdocs = list()
        mdoc_pattern = "*.mdoc"
        mdoc_path_parts = resolve_path_list(parameters.get("data_path_mdoc") or "")
        if mdoc_path_parts:
            mdoc_pattern = Path(resolve_path(mdoc_path_parts[0])).name
            mdocs = [Path(p) for p in glob_data_path_mdoc(parameters["data_path_mdoc"])]
        # if none found, look in raw data folder
        if len(mdocs) == 0:
            data_path = Path(primary_data_path(parameters["data_path"]))
            data_folder = data_path.parent
            mdocs = list(data_folder.glob(mdoc_pattern))

        if parameters["data_mode"] == "tomo":
            if not parameters["movie_no_frames"]:
                if parameters["movie_source"] != "mdoc" and len(parameters["movie_pattern"]) > 0 and len(glob.glob("raw/*" + movie_extension)) > 0:
                    regex = movie2regex(parameters["movie_pattern"], filename="*")
                    r = re.compile(regex)
                    match_files = [
                        re.match(r, f)
                        for f in [f.replace("raw/", "") for f in glob.glob("raw/*" + movie_extension)]
                    ]
                    files = [m.group(1) for m in match_files if m != None]
                    logger.info("Create micrograph list using movie pattern tilt-series names")
                elif parameters["movie_source"] == "mdoc" and len(mdocs) > 0:

                    files = []
                    for file in mdocs:
                        tilt_series_name = None
                        with open(file, 'r') as f:
                            for line in f.readlines():
                                if line.startswith("ImageFile"):
                                    tilt_series_name = str(Path(line.split("=")[-1]).stem).strip()
                                    break
                        tilt_series_name = str(Path(Path(file).stem).stem)
                        files.append(tilt_series_name)
                    logger.info("Create micrograph list using mdocs files")
                    # NOTE: one mdoc for one tilt-series (rather than one tilt)
            else:
                stack_types = ["raw/*.mrc", "raw/*.mrcs", "raw/*.tiff", "raw/*.tiff", "raw/*.st", "raw/*.eer", "raw/*.tgz", "raw/*.tbz", "raw/*.bz2"]
                for pattern in stack_types:
                    files.extend(
                        [
                            os.path.splitext(os.path.basename(s))[0].replace(".tar", "")
                            for s in glob.glob(pattern)
                        ]
                    )
                files = [file for file in files if not "gain" in file.lower()]
                logger.info("Create micrograph list using one-file-per-tilt-series stacks in raw/")

            if not files and has_multiple_data_sources(parameters) and parameters.get("data_parent"):
                files = load_parent_micrograph_list_entries(parameters.get("data_parent"))
                if files:
                    logger.info(
                        f"Create micrograph list from {len(files):,} parent tilt-series entries"
                    )

        files = sorted(list(set(files)))
        logger.info(f"Found {len(files):,} unique file(s) for processing")
        f = open(micrographs, "w")
        f.write("\n".join([s for s in files if len(s) > 0]))
        f.close()
    else:
        f = open(micrographs, "r")
        files = [ file for file in f.read().split("\n") if file ]
        f.close()

    if len(files) == 0:
        os.remove(micrographs)
        raise Exception(
            "Empty image list. No valid files found in raw data directory. Stop."
        )

    if parameters.get("gain_reference"):
        sync_gain_reference_map(parameters, micrograph_list=files)

    return micrographs, files


def get_align_option(
    fp, iteration, keep_previous_alignments, dataset, need_initialize_classification
):
    alignment_option = 1
    if iteration == 2 and not keep_previous_alignments:
        parameter_file = np.array(
            [
                line.split()
                for line in open("%s_%02d.par" % (dataset, iteration - 1))
                if not line.startswith("C")
            ],
            dtype=float,
        )
        if parameter_file.shape[1] < 16 and parameter_file[:, 1:4].sum() == 0:
            alignment_option = 2
            alignment_option = 1
    if (
        need_initialize_classification
        or int(project_params.param(fp["mode"], iteration)) == 0
    ):
        alignment_option = 0

    return alignment_option


def select_clean_micrographs(parameters, micrographs, inputlist):

    if not os.path.exists(micrographs + "_clean") and len(inputlist) > 100:
        dbase = np.loadtxt(parameters["data_set"] + "_dbase.txt", skiprows=1, dtype=str)
        # th = statistics.optimal_threshold( dbase[:,19].astype('f'), 'optimal', parameters['data_set'] + '.png' )
        th = statistics.optimal_threshold(
            dbase[:, 19].astype("f"), "optimal", parameters["data_set"] + ".pdf"
        )
        if parameters["slurm_email"]:
            user_comm.notify(parameters["data_set"], parameters["data_set"] + ".png")
        logger.info("Filtering out micrographs below threshold = %f" % th)
        names = dbase[:, 0].squeeze()
        clean_list = names[(dbase[:, 19].astype("f") >= th).squeeze()].tolist()
        # clean_list = dbase[ dbase[:,19].astype('f') >= th ][:,0].tolist()
        shutil.move(micrographs, micrographs + "_all")
        np.savetxt(micrographs + "_clean", clean_list, fmt="%s")
        os.symlink(micrographs + "_all", micrographs)
        shutil.copy(
            parameters["data_set"] + "_dbase.txt",
            parameters["data_set"] + "_all_dbase.txt",
        )
    else:
        clean_list = inputlist

    return clean_list


def param(parameter, iteration):
    if isinstance(parameter, str):
        listed = parameter.split(":")
        value = listed[min(iteration - 2, len(listed) - 1)]
        if "random" in value:
            # refine 3 parameters at random
            items = ["1", "1", "0", "0", "0"]
            random.shuffle(items)
            value = ",".join(items)
        return value
    else:
        return parameter


def parse_from_groups(groups, my_parameters=0):

    description = groups["_help"]
    parser = argparse.ArgumentParser(description=description)

    for group in groups:

        if not group.startswith("_"):

            if "_name" not in groups[group]:
                raise Exception(
                    "Configuration file entry {} is missing entry {}".format(
                        group, "_name"
                    )
                )
            name = groups[group]["_name"]
            if "_description" not in groups[group]:
                raise Exception(
                    "Configuration file entry {} is missing entry {}".format(
                        group, "_description"
                    )
                )
            description = groups[group]["_description"]
            args_group = parser.add_argument_group(name, description)

            for parameter in groups[group]:

                if not parameter.startswith("_"):

                    option = "-" + group + "_" + parameter
                    long_option = "-" + option

                    if "description" not in groups[group][parameter]:
                        raise Exception(
                            "Configuration file entry {} is missing entry {}".format(
                                groups[group][parameter], "description"
                            )
                        )
                    # argparse fills in help text with the % operator, so a percent sign
                    # in a description ("25% overlap") has to be doubled to be printed
                    description = groups[group][parameter]["description"].replace("%", "%%")

                    if "type" not in groups[group][parameter]:
                        raise Exception(
                            "Configuration file entry {} is missing entry {}".format(
                                groups[group][parameter], "type"
                            )
                        )
                    partype = groups[group][parameter]["type"]

                    # required?
                    required = False
                    if "required" in groups[group][parameter].keys():
                        # a list names the blocks that require it; the website
                        # enforces that, so the command line treats it as optional
                        required = groups[group][parameter]["required"] is True
                        # check if value was already provided
                        if (
                            my_parameters != 0
                            and group + "_" + parameter in my_parameters.keys()
                        ):
                            required = False

                    # default value — keep a value already loaded from the
                    # parameter file so argparse does not clobber it with the
                    # schema default when the flag is absent from argv
                    default = None
                    full_id = group + "_" + parameter
                    if (
                        my_parameters != 0
                        and full_id in my_parameters.keys()
                    ):
                        default = my_parameters[full_id]
                    elif "default" in groups[group][parameter].keys():
                        default = groups[group][parameter]["default"]

                    if "bool" in partype:
                        # add true option
                        new_group = parser.add_mutually_exclusive_group(required=required)
                        new_group.add_argument(
                            option,
                            long_option,
                            help=description,
                            action="store_true",
                            dest=option[1:],
                            default=default,
                        )
                        # add false or "-no" option
                        new_group.add_argument(
                            "-no" + option,
                            "--no" + option,
                            help=description,
                            action="store_false",
                            dest=option[1:],
                        )
                    else:
                        if partype == "enum":
                            enum = groups[group][parameter]["enum"]
                            args_group.add_argument(
                                option,
                                long_option,
                                help=description,
                                choices=enum,
                                required=required,
                                default=default,
                            )
                        elif partype == "path":
                            args_group.add_argument(
                                option,
                                long_option,
                                help=description,
                                type=Path,
                                required=required,
                                default=default,
                            )
                        else:
                            args_group.add_argument(
                                option,
                                long_option,
                                help=description,
                                type=eval(partype),
                                required=required,
                                default=default,
                            )
    return parser


def parse_parameters(my_parameters,block,mode):
    """Parse PYP parameters

    Parameters
    ----------
    my_parameters : dict
        Existing parameters

    Returns
    -------
    dict
        Parsed PYP parameters

    Raises
    ------
    Exception
        [description]
    """
    # read specification file
    specification_file = "/opt/pyp/config/pyp_config.toml"

    specifications = toml.load(specification_file)

    # only check tabs included in current block and mode
    blocks = [ specifications["blocks"][b]["tabs"] for b in specifications["blocks"].keys() if mode in b and ( ( block in b and block != "import" ) or b.endswith("_import_raw") ) ]

    extra_blocks = []
    if "tomo" in mode:
        if "pre_process" in block:
            extra_blocks = ["tomo_denoise_eval", "tomo_segment_open", "tomo_segment_close", "tomo_picking", "tomo_segment", "tomo_milo", "tomo_par_open" ]
    else:
        if "pre_process" in block:
            extra_blocks = [ "spr_denoise", "spr_picking", "spr_drgn" ]

    if len(extra_blocks) > 0:
        for extra_block in extra_blocks:
            blocks.extend([specifications["blocks"][b]["tabs"] for b in specifications["blocks"].keys() if mode in b and extra_block in b ])

    blocks = list(np.unique(np.concatenate(blocks).flat))
    tabs = {}
    tabs["_name"] = specifications["tabs"]["_name"]
    tabs["_help"] = specifications["tabs"]["_help"]
    tabs["_description"] = specifications["tabs"]["_description"]
    for t in specifications["tabs"].keys():
        if t in blocks:
            tabs[t] = specifications["tabs"][t]

    # create parser
    parser = parse_from_groups(tabs, my_parameters)
    parser.add_argument("-params_file", "--params_file")
    # Swarm array lines pass --file / --path for element names and cwd; they are not PYP args.
    parser.add_argument("-file", "--file")
    parser.add_argument("-path", "--path")

    # parse input
    if my_parameters != 0:
        parameters = parser.parse_args(namespace=argparse.Namespace(**my_parameters))
    else:
        parameters = parser.parse_args()
    return vars(parameters)


def load_parameters(path=".", param_file_name=".pyp_config.toml"):
    configuration_file = Path(path) / param_file_name
    if os.path.exists(configuration_file):
        my_namespace = load_toml_document(configuration_file)

        # add defaults to the parameters, to prevent KeyErrors
        def set_default(key, value):
            if key not in my_namespace:
                my_namespace[key] = value

        set_default('slurm_queue', '')

    else:
        my_namespace = 0
    return my_namespace

# remove entries that are no longer defined in the configuration file
def sanitize_parameters(parameters):

    # read specification file
    import toml
    specifications = toml.load("/opt/pyp/config/pyp_config.toml")

    clean_parameters = {}

    # figure out which parameters need to be reset to their default values
    for t in specifications["tabs"].keys():
        if not t.startswith("_"):
            for p in specifications["tabs"][t].keys():
                if not p.startswith("_"):
                    if f"{t}_{p}" in parameters:
                        clean_parameters[f"{t}_{p}"] = parameters[f"{t}_{p}"]
    return clean_parameters

# copy entries that are not default
def inherit_from_parent(parameters,parameter_file):

    import toml

    # start from the parent parameters
    clean_parameters = parameters.copy()
    
    # read parameters generated by the website
    parameters_from_file = load_toml_document(parameter_file)

    # read the specification file
    specifications = toml.load("/opt/pyp/config/pyp_config.toml")

    # override any parameters set by website or use default values if copyToNewBlock is False
    tabs = (t for t in specifications["tabs"].keys() if not t.startswith("_"))
    for t in tabs:
        pars = (p for p in specifications["tabs"][t].keys() if not p.startswith("_"))        
        for p in pars:
            k = f"{t}_{p}"
            if not "copyToNewBlock" in specifications["tabs"][t][p] or specifications["tabs"][t][p].get("copyToNewBlock") or k.startswith("csp_tomo_"):
                if k in parameters_from_file.keys():
                    clean_parameters[k] = parameters_from_file[k]
            elif "default" in specifications["tabs"][t][p]:
                clean_parameters[k] = specifications["tabs"][t][p]["default"]

    return clean_parameters

def save_parameters(parameters, path=".", website=True, param_file_name=".pyp_config.toml"):
    # WARNING - toml.dump does not support saving entries that are None, so those will not be saved
    parameter_file = Path(path) / param_file_name
    with open(parameter_file, "w") as f:
        toml.dump(parameters_for_storage(parameters), f)

    # save parameters to website
    if website:
        try:
            save_parameters_to_website(sanitize_parameters(parameters))
        except:
            logger.warning("Detected inconsistencies in pyp configuration file")
            type, value, traceback = sys.exc_info()
            sys.__excepthook__(type, value, traceback)

def load_pyp_parameters(path="."):
    return load_parameters(path)


def load_3davg_parameters(path="."):
    return load_parameters(path, param_file_name="3davg.config")


def load_relion_parameters(path="."):
    return load_parameters(path, param_file_name="relion.config")


def save_pyp_parameters(parameters, path=".", website=True):
    save_parameters(parameters, path,website)


def save_3davg_parameters(parameters, path="."):
    save_parameters(parameters, path, website=False, param_file_name="3davg.config")


def save_relion_parameters(parameters, path="."):
    save_parameters(parameters, path, website=False, param_file_name="relion.config")


def parse_pyp_arguments():
    """Parse argument format from toml configuration file

    Returns
    -------
     parser
        Argument parser
    """

    parser = argparse.ArgumentParser(
        description="PYP", formatter_class=argparse.RawTextHelpFormatter
    )

    configuration = toml.load("/opt/pyp/config/pyp_args.toml")["tabs"]

    # for each tab type
    for key in configuration.keys():

        for parameter in key.keys():

            option = "-" + key + "_" + parameter
            long_option = "-" + option
            description = configuration[key][parameter].description
            partype = configuration[key][parameter].type

            # if is required
            if not "default" in configuration[key][parameter].keys():
                parser.add_argument(
                    option, long_option, help=description, type=partype, required=True
                )
            else:
                default = configuration[key][parameter][default]
                parser.add_argument(
                    option, long_option, help=description, type=partype, default=default
                )

    return parser.parse_args()


def parse_arguments(mode):
    """Parse argument format from toml configuration file

    Parameters
    ----------
    mode : str
        Name of execution mode

    Returns
    -------
    parser
        Argument parser
    """

    configuration = toml.load("/opt/pyp/config/pyp_modes.toml")[mode]

    # switch to full format if in streampyp
    if mode == "streampyp":

        # build arguments using pyp's format
        parser = parse_from_groups(configuration)

    else:

        description = configuration["_help"]
        parser = argparse.ArgumentParser(description=description)

        for key in configuration.keys():

            if not key.startswith("_"):
                option = "-" + key
                long_option = "-" + option
                # a percent sign has to be doubled for argparse (see parse_from_groups)
                description = configuration[key]["help"].replace("%", "%%")
                partype = configuration[key]["type"]

                # if is required
                default = None
                required = True
                if "default" in configuration[key].keys():
                    default = configuration[key]["default"]
                    required = False

                if "bool" in partype:
                    parser.add_mutually_exclusive_group(required=required)
                    parser.add_argument(
                        option,
                        long_option,
                        help=description,
                        action="store_true",
                        dest=key,
                        default=default,
                    )
                    parser.add_argument(
                        "-no" + option,
                        "--no" + option,
                        help=description,
                        action="store_false",
                        dest=key,
                    )
                else:

                    if partype == "enum":
                        enum = configuration[key]["enum"]
                        parser.add_argument(
                            option,
                            long_option,
                            help=description,
                            choices=enum,
                            required=required,
                            default=default,
                        )
                    elif partype == "path":
                        parser.add_argument(
                            option,
                            long_option,
                            help=description,
                            type=Path,
                            required=required,
                            default=default,
                        )
                    else:
                        parser.add_argument(
                            option,
                            long_option,
                            help=description,
                            type=eval(partype),
                            required=required,
                            default=default,
                        )

    return parser.parse_args()

def transfer_detect2d_to_detect(parameters):
    """Copy SPA picking UI params (detect2d_*) onto runtime detect_* keys.

    Does not copy detect2d_force onto detect_force so a force flag set by
    parameter_force_check is not cleared by the UI default (false).
    """
    new_parameters = parameters.copy()
    for key, value in parameters.items():
        if key.startswith("detect2d_") and key != "detect2d_force":
            new_parameters[key.replace("detect2d_", "detect_", 1)] = value
    return new_parameters


def check_picking_radius(parameters):
    """Stop a Particle Picking run that has no particle radius.

    Every picking method reads the radius (pick_particles starts with it), so
    without one each micrograph fails, and a retry then skips picking.
    """
    if (parameters.get("detect_method") or "none") == "none":
        return
    try:
        radius = float(parameters.get("detect_rad") or 0)
    except (TypeError, ValueError):
        radius = 0
    if not radius > 0:
        raise Exception(
            "Particle picking needs a particle radius: set Particle radius (A) to a value greater than 0"
        )


SPR_NN_PICKING_BLOCKS = ("sp-particles-train", "sp-particles-eval")

# Tomography picking blocks that used to carry a Particle extraction tab. New blocks hide
# it (extraction is its own block); the website shows it only to jobs that saved tomo_ext_*.
LEGACY_EXTRACT_PICKING_BLOCKS = (
    "tomo-picking",
    "tomo-picking-open",
    "tomo-picking-closed",
    "tomo-particles-eval",
    "tomo-fulltilt-eval",
    "tomo-easymode-eval",
    "tomo-milo",
    "tomo-milo-eval",
)


def drop_inherited_extraction(parameters, explicit_keys):
    """Keep a picking block from extracting with settings it inherited.

    A session saves tomo_ext_* and class2d_enable to extract particles for 2D
    classification, and blocks downstream inherit them. On a picking block,
    tomo_subvolume_extract_is_required() and the class2d check in tomo_swarm then
    ask for sub-volumes, so every tilt-series reloads its movie frames and rebuilds
    the aligned tilt-series although the tomograms already exist. Only values set
    on the block itself (legacy jobs that saved Particle extraction) count.
    """
    if not isinstance(parameters, dict) or parameters.get("data_mode") != "tomo":
        return parameters
    block = str(parameters.get("micromon_block") or "").replace("_", "-")
    if block not in LEGACY_EXTRACT_PICKING_BLOCKS:
        return parameters
    explicit_keys = set(explicit_keys or ())
    if not any(k.startswith("tomo_ext_") for k in explicit_keys) and parameters.get("tomo_ext_size"):
        logger.info(
            "Not extracting sub-volumes: the Particle extraction settings were inherited, not set on this block"
        )
        parameters["tomo_ext_size"] = 0
    if "class2d_enable" not in explicit_keys and parameters.get("class2d_enable"):
        parameters["class2d_enable"] = False
    return parameters


def transfer_detect2d_nn(parameters, specifications):
    """Copy the Particle picking (train/eval) form (detect2d_nn_*) onto runtime keys.

    The form has one tab for both trainers, but the code that runs them reads
    detect_method, detect_rad, detect_nn2d_* (spr_pick) and detect_topaz2d_*
    (topaz). Each detect2d_nn_<x> goes to every runtime tab that has <x>, and
    the form's Method plus the block decide detect_method.
    """
    tabs = specifications["tabs"]
    new_parameters = parameters.copy()
    for key, value in parameters.items():
        if not key.startswith("detect2d_nn_"):
            continue
        sub = key[len("detect2d_nn_"):]
        if sub in ("method", "rad"):
            continue
        for runtime_tab in ("detect_nn2d", "detect_topaz2d"):
            if sub in tabs[runtime_tab]:
                new_parameters[f"{runtime_tab}_{sub}"] = value

    # The method must be this block's own choice: the resolved config also carries the
    # value its ancestors resolved, which can be an old default ("topaz" before spr_pick)
    from pyp.streampyp.params import get_params_file_path

    method = None
    own_params = Path(get_params_file_path() or "pyp_params.toml")
    if own_params.is_file():
        try:
            method = toml.load(own_params).get("detect2d_nn_method")
        except (OSError, toml.TomlDecodeError):
            method = parameters.get("detect2d_nn_method")
    else:
        method = parameters.get("detect2d_nn_method")
    method = method or tabs["detect2d_nn"]["method"]["default"]
    new_parameters["detect2d_nn_method"] = method
    stage = "train" if parameters.get("micromon_block") == "sp-particles-train" else "eval"
    new_parameters["detect_method"] = ("topaz-" if method == "topaz" else "pyp-") + stage

    radius = parameters.get("detect2d_nn_rad")
    if radius:
        new_parameters["detect_rad"] = radius
    return new_parameters


def get_mask_from_projects() -> str:
    """get_mask_from_projects Get the latest mask from existing projects

    _extended_summary_

    Returns
    -------
    str
        Path to shape mask
    """
    # be sure you're in a project where you can look for masking project
    masking_blocks = list(Path().cwd().parent.glob("*masking*"))
    masking_blocks.sort(key=os.path.getctime, reverse=True)

    for block in masking_blocks:
        mask = Path(block) / "frealign" / "maps" / "mask.mrc"
        if mask.exists():
            return str(mask)

    return "none"


# runtime key for the weights file computed by Global weights (or found for "auto"); pyp never writes
# the computed file into the user's External weights field (reconstruct_dose_weighting_weights)
DOSE_WEIGHTING_GLOBAL_FILE = "reconstruct_dose_weighting_global_file"


def user_external_weights(parameters: dict, own_global_weight_file: str):
    """Return the External weights file the user chose, or None.

    Any non-empty value other than "auto" is the user's choice. Compatibility only: pyp versions
    before this change wrote Global weights' file into the field, so a value equal to this block's
    own global_weight.txt is not treated as chosen.
    """
    value = parameters.get("reconstruct_dose_weighting_weights")
    if not value:
        return None
    path = resolve_path(value).strip()
    if path in ("", "None", "auto"):
        return None
    if own_global_weight_file and os.path.realpath(path) == os.path.realpath(own_global_weight_file):
        return None
    return path


def dose_weighting_weights_file(parameters: dict) -> str:
    """The weights file reconstruction uses: External weights if the user set it, else the computed one."""
    computed = parameters.get(DOSE_WEIGHTING_GLOBAL_FILE) or ""
    return user_external_weights(parameters, computed) or computed


def get_weight_from_projects(weight_folder: Path, parameters: dict) -> str:
    """get_weight_from_projects 

        Find weight file from current project or its parent, prioritize to use the file as follows:
        1. Global weight in the current project
        2. Global weight in the parent project

    Returns
    -------
    str
        _description_
    """
    weight_current = Path(weight_folder) / "global_weight.txt"
    weight_parent = Path(primary_data_parent(parameters["data_parent"])) / "frealign" / "weights" / "global_weight.txt"

    if weight_current.exists():
        return str(weight_current)

    elif weight_parent.exists():
        return str(weight_parent)

    return None

def need_tomo_rec_force(micrograph_list, project_folder, parameters):
    """ Check if tomographic reconstruction needs to be re-calculated because new views were excluded
    """
    if parameters.get("tomo_rec_force"):
        return True
    
    for name in micrograph_list:

        # unpack pkl file
        pkl_file = os.path.join(project_folder, "pkl", f"{name}.pkl")
        if os.path.exists(pkl_file):

            metadata_object = pyp_metadata.LocalMetadata(pkl_file, is_spr=False)
            metadata = metadata_object.data

            # retrieve old angles from metadata
            if metadata and 'exclude' in metadata:
                angles = np.sort(metadata.get('exclude').to_numpy()[:,2].astype('int') + 1)
            else:
                angles = np.array([])
                
            # retrieve new angles from next file
            next_file = os.path.join(project_folder, "next", f"{name}_exclude_views.next")
            if os.path.exists(next_file) and os.path.getsize(next_file) > 0:
                new_angles = np.sort(np.loadtxt(next_file,ndmin=2)).astype('int')[:,2]+1
            else:
                new_angles = np.array([])
            
            # detect if there were changes in the excluded tilts
            if not np.array_equal(angles, np.sort(new_angles)) and "preprocessing" in parameters.get("micromon_block"):
                return True

    return False

def parameter_force_check(previous_parameters, new_parameters, project_dir="."):
    """Set force flags according to parameter changes

    Args:
        previous_parameters (dict): Previous set of parameters
        new_parameters (dict): Current set of parameters
        project_dir (str, optional): _description_. Defaults to ".".

    Returns:
        dict: parameters with updated force keys
    """
    newly_introduced_parameters = {k for k in new_parameters.keys() if k not in previous_parameters.keys()}
    # A Particle Picking block saved without a radius has no radius key, so setting
    # one later is a change that must re-pick, not a newly introduced parameter.
    if new_parameters.get("micromon_block") == "sp-picking":
        newly_introduced_parameters -= {
            k for k in ("detect_rad", "detect2d_rad") if new_parameters.get(k)
        }

    all_differences = {k for k in previous_parameters.keys() | new_parameters.keys() if previous_parameters.get(k) != new_parameters.get(k) and not k.endswith("_force") and not k in newly_introduced_parameters}
        
    differences = {d for d in all_differences if not ( ( isinstance(previous_parameters.get(d),PosixPath) or isinstance(previous_parameters.get(d),str) ) and project_params.resolve_path(previous_parameters.get(d)) == project_params.resolve_path(new_parameters.get(d)) ) }

    if len(differences):
        logger.trace(f"Parameters changed: {differences}")
    else:
        logger.trace("No parameter changes detected")

    try:
        data_set = previous_parameters["data_set"]
    except KeyError:
        data_set = None
    micrographs = os.path.join( project_dir, "{}.micrographs".format(data_set) )
    if os.path.exists(micrographs):
        with open(micrographs) as f:
            inputlist = [line.strip() for line in f]
    else:
        inputlist = []

    # Relion/select blocks do not write per-micrograph preprocess logs.
    # Skip get_missing_files ("Looking for failed jobs") for them.
    skip_failed_job_scan_blocks = {
        "tomo-merge",
        "tomo-merge-particles",
        "tomo-import-pure",
        "tomo-particles-train",
        "sp-relion-extract",
        "spr_relion_extract",
        "tomo-subvol-extract",
        "tomo_subvol_extract",
        "tomo-stack-extract",
        "tomo_stack_extract",
        "sp-class2d-refinement",
        "sp-class-selection",
        "spr_class_select",
        "tomo-class-selection",
        "tomo_class_select",
        "sp-initial-refine-relion",
        "spr_initial_refine_relion",
        "sp-helix-inimodel2d",
        "spr_helix_inimodel2d",
        "sp-relion-class3d",
        "spr_relion_class3d",
        "tomo-relion-class3d",
        "tomo_relion_class3d",
        "sp-relion-ctfrefine",
        "spr_relion_ctfrefine",
        "sp-relion-polish",
        "spr_relion_polish",
    }
    skip_failed_job_scan = new_parameters.get("micromon_block") in skip_failed_job_scan_blocks

    # initialize all _force parameters if previous run was successful
    if skip_failed_job_scan or (
        len(inputlist)
        and len(get_missing_files(previous_parameters, inputlist, exhaustive=False)) == 0
    ):
        new_parameters["movie_force"] = False
        new_parameters["ctf_force"] = False
        new_parameters["detect_force"] = False
        if "tomo" in previous_parameters["data_mode"]:
            new_parameters["tomo_ali_force"] = False
            new_parameters["tomo_vir_force"] = False
            new_parameters["tomo_rec_force"] = False
            new_parameters["tomo_mem_force"] = False
            new_parameters["tomo_denoise_force"] = False

    if len(differences) > 0 and new_parameters.get("micromon_block") not in skip_failed_job_scan_blocks:

        for k in differences:

            # cases could change all the workflow
            if any(
                ["scope_" in k and not "scope_tilt_axis" in k, "movie_" in k, "gain_" in k ]
                ):

                # for some cases movie alignment won't change
                if (
                    k == "movie_first"
                    or k == "movie_last"
                    or k == "movie_pbc"
                    or k == "movie_boff"
                ):
                    # assume we are recomputing frame averages
                    logger.info(
                        f"Frame averages will be re-computed to reflect change in parameter {k}"
                    )
                    [os.remove(f) for f in glob.glob("mrc/*.mrc")]
                    [os.remove(f) for f in glob.glob("mrc/*.tif")]
                    new_parameters["movie_force"] = True

                else:
                    # assume we are recomputing frame alignment
                    logger.info(
                        f"Frame alignment parameters will be re-computed to reflect change in parameter {k}"
                    )
                    [os.remove(f) for f in glob.glob( os.path.join(project_dir, "ali" "*.xf") ) ]

                    new_parameters["movie_force"] = True
                    # Triggering all following recalculations
                    new_parameters["ctf_force"] = True
                    clean_ctf_files(project_dir)
                    new_parameters["detect_force"] = True
                    clean_picking_files(project_dir)

                    if "tomo" in previous_parameters["data_mode"]:
                        new_parameters["tomo_ali_force"] = True
                        new_parameters["tomo_vir_force"] = True
                        new_parameters["tomo_rec_force"] = True
                        new_parameters["tomo_mem_force"] = True
                        new_parameters["tomo_denoise_force"] = True
                        clean_tomo_vir_particles(project_dir)

            # specific ones
            else:
                if k.startswith("ctf_"):
                    # assume we are recomputing CTF
                    logger.info(
                        f"CTF parameters will be re-computed to reflect change in parameter {k}"
                    )
                    new_parameters["ctf_force"] = True
                    clean_ctf_files(project_dir)

                if (
                    k.startswith("detect2d_")
                    or (
                        k.startswith("detect_")
                        and not k.startswith(
                            ("detect_nn", "detect_milo", "detect_fulltilt", "detect_easymode", "detect_topaz")
                        )
                    )
                    or "tomo_spk_" in k
                    or ("tomo_pick_" in k and "tomo_pick_vir_" not in k)
                ):
                    # assume we are re-picking particles
                    logger.info(
                        f"Particle positions will be re-computed to reflect change in parameter {k}"
                    )
                    clean_picking_files(project_dir)
                    new_parameters["detect_force"] = True

                if "extract_cls" == k:
                    # clear up previous coordinates
                    logger.info(
                        f"ALLBOXS and ALLPARXS parameters will be re-computed to reflect change in parameter {k}"
                    )
                    clean_picking_files(project_dir)

                # tomo reconstruction cascade
                if "tomo" in previous_parameters["data_mode"]:
                    if "tomo_ali" in k or "scope_tilt_axis" in k:
                        logger.info(
                            f"Tilt-series will be re-aligned to reflect change in parameter {k}"
                        )
                        new_parameters["tomo_ali_force"] = True
                        new_parameters["tomo_rec_force"] = True
                        new_parameters["tomo_mem_force"] = True
                        new_parameters["tomo_denoise_force"] = True
                        new_parameters["tomo_vir_force"] = True
                        clean_tomo_vir_particles(project_dir)
                        new_parameters["detect_force"] = True
                        clean_picking_files(project_dir)
                        new_parameters["ctf_force"] = True

                    elif "tomo_rec" in k and 'generate_halves' not in k:
                        logger.info(
                            f"Tomograms will be re-computed to reflect change in parameter {k}"
                        )
                        new_parameters["tomo_rec_force"] = True
                        new_parameters["tomo_mem_force"] = True
                        new_parameters["tomo_denoise_force"] = True
                        clean_reconstruction_files(project_dir)
                        new_parameters["tomo_vir_force"] = True
                        clean_tomo_vir_particles(project_dir)
                        new_parameters["detect_force"] = True
                        clean_picking_files(project_dir)

                    elif k in ("class2d_box","class2d_bin") and new_parameters.get("micromon_block") == "":
                        stack_files = glob.glob( os.path.join(project_dir, "sva", "*_stack.mrc") )
                        logger.info(f"Particles will be re-extracted to reflect change in parameter {k}")
                        if len(stack_files) > 0:
                            [ os.remove(stack) for stack in stack_files if os.path.exists(stack) ]
                        
                    elif (
                        ( "tomo_vir_" in k 
                        and "tomo_vir_rad" not in k 
                        and "tomo_srf_detect_" not in k 
                        and "tomo_vir_detect_" not in k 
                        and not ( new_parameters.get("micromon_block") == "tomo-picking" and new_parameters.get("tomo_pick_method") == "manual" )
                        )
                        or ("tomo_spk_" in k and new_parameters["micromon_block"] == "tomo-picking" and new_parameters.get("tomo_pick_method") == "virions" )
                        or "tomo_pick_" in k and ( new_parameters["micromon_block"] == "tomo-picking" and new_parameters.get("tomo_pick_method") == "virions" or new_parameters["micromon_block"] == "tomo-segmentation-closed" )
                        or new_parameters.get("tomo_vir_method") == "pyp-eval" and new_parameters["micromon_block"] == "tomo-preprocessing" and "detect_nn3d_" in k
                    ):
                        logger.info(
                            f"Virions will be re-computed to reflect change in parameter {k}"
                        )
                        new_parameters["tomo_vir_force"] = True
                        clean_tomo_vir_particles(project_dir)

                        thresholds_file = os.path.join( project_dir, "next", "virion_thresholds.next")
                        if os.path.exists(thresholds_file):
                            os.remove(thresholds_file)
                            
                    elif k.startswith("tomo_mem_") and new_parameters.get("micromon_block") == "":
                        logger.info(
                            f"Tomogram segmentation will be re-computed to reflect change in parameter {k}"
                        )
                        new_parameters["tomo_mem_force"] = True
                        clean_segmentation_files(project_dir)

                    elif k.startswith("tomo_denoise_") and new_parameters.get("micromon_block") == "":
                        logger.info(
                            f"Tomogram denoising will be re-computed to reflect change in parameter {k}"
                        )
                        new_parameters["tomo_denoise_force"] = True
                        clean_denosing_files(project_dir)

    else:
        # rerun a failed job without changing parameters 
        if len(glob.glob("mrc/*mrc")) == 0 and new_parameters.get("movie_save_averages"):
            logger.info("No processed results detected in mrc/ folder, will force movie alignment, ctf estimation, and particle detection")
            new_parameters["movie_force"] = True
            # Triggering all following recalculations
            new_parameters["ctf_force"] = True
            clean_ctf_files(project_dir)
            new_parameters["detect_force"] = True
            clean_picking_files(project_dir)

            if "tomo" in previous_parameters["data_mode"]:
                new_parameters["tomo_ali_force"] = True
                new_parameters["tomo_vir_force"] = True
                new_parameters["tomo_rec_force"] = True
                new_parameters["tomo_mem_force"] = True
                new_parameters["tomo_denoise_force"] = True
                clean_tomo_vir_particles(project_dir)

        elif "tomo" in previous_parameters["data_mode"] and len(glob.glob("mrc/*rec")) == 0:
            new_parameters["tomo_vir_force"] = True
            new_parameters["tomo_rec_force"] = True
            new_parameters["tomo_mem_force"] = True
            new_parameters["tomo_denoise_force"] = True
            clean_tomo_vir_particles(project_dir)
            
    if "tomo" in previous_parameters["data_mode"] and os.path.exists(micrographs) and need_tomo_rec_force(inputlist, project_dir, new_parameters):
        new_parameters["tomo_rec_force"] = True
        new_parameters["tomo_mem_force"] = True
        new_parameters["tomo_denoise_force"] = True

    return new_parameters


def clean_ctf_files(project_dir):

    [
        os.remove(f)
        for f in glob.glob( os.path.join(project_dir, "ctf" "*.ctf") ) + glob.glob( os.path.join(project_dir, "ctf" "*.def") )
    ]


def clean_denosing_files(project_dir):
    if os.path.exists(os.path.join(project_dir, "mrc")):
        [os.remove(f) for f in glob.glob( os.path.join(project_dir, "mrc", "*_den.rec") )]


def clean_segmentation_files(project_dir):
    if os.path.exists(os.path.join(project_dir, "mrc")):
        [os.remove(f) for f in glob.glob( os.path.join(project_dir, "mrc", "*_seg.rec") )]


def clean_picking_files(project_dir):
    if os.path.exists(os.path.join(project_dir, "csp")):
        [os.remove(f) for f in glob.glob( os.path.join(project_dir, "csp", "*.*") )]
    if os.path.exists(os.path.join(project_dir, "sva")):
        [os.remove(f) for f in glob.glob( os.path.join(project_dir, "sva", "*.*") )]

def clean_reconstruction_files(project_dir):
    if os.path.exists(os.path.join(project_dir, "mrc")):
        [os.remove(f) for f in glob.glob( os.path.join(project_dir, "mrc", "*.rec") )]

def clean_tomo_vir_particles(project_dir):

    if os.path.exists(os.path.join(project_dir, "mrc")):
        [os.remove(f) for f in glob.glob( os.path.join(project_dir, "mrc", "*_vir????_binned_nad*.mrc") )]
        [os.remove(f) for f in glob.glob( os.path.join(project_dir, "mrc", "*_vir????_rec.hdr") )]
    if os.path.exists(os.path.join(project_dir, "webp")):
        [os.remove(f) for f in glob.glob( os.path.join(project_dir, "webp", "*_vir????_binned_nad.webp") )]
    if os.path.exists(os.path.join(project_dir, "sva")):
        [os.remove(f) for f in glob.glob( os.path.join(project_dir, "sva", "*_vir*.*") )]
    if os.path.exists(os.path.join(project_dir, "next")):
        [os.remove(f) for f in glob.glob( os.path.join(project_dir, "next", "virion_thresholds.next") )]
    if os.path.exists(os.path.join(project_dir, "csp")):
        [os.remove(f) for f in glob.glob( os.path.join(project_dir, "csp", "*.*") )]


def get_latest_refinement_reference(parent_path: str, parfile_compress: bool = False):
    """get_latest_refinement_reference Get the latest parfile/reference from parent block

    _extended_summary_

    Parameters
    ----------
    parent_path : str
        Path to the parent block

    Returns
    -------
        Path to parfile and reference
        
    """

    # look for par files in frealign/maps/ first
    parent_refinement_path = Path(parent_path) / "frealign" / "maps"
    if parent_refinement_path.exists():
        if parfile_compress:
            parfiles = sorted(list(parent_refinement_path.glob("*_r01_??.bz2")), key=lambda x: str(x))
        else:
            parfiles = sorted(list(parent_refinement_path.glob("*_r01_??.par*")), key=lambda x: str(x))
        references = sorted(list(parent_refinement_path.glob("*_r01_??.mrc")), key=lambda x: str(x))
        latest_parfile = parfiles[-1] if len(parfiles) > 0 else None
        latest_reference = references[-1] if len(references) > 0 else None
        return latest_parfile, latest_reference

    # then look for txt file in frealign/
    parent_refinement_tomo_path = Path(parent_path) / "frealign"
    if parent_refinement_tomo_path.exists():
        parfiles = sorted(list(parent_refinement_tomo_path.glob("*_volumes.txt")), key=lambda x: str(x))
        latest_parfile = parfiles[-1] if len(parfiles) > 0 else None
        return latest_parfile, None

    # else, give up
    return None, None