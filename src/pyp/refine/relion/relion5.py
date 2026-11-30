import json
import os
import re
import shlex
import sys
import shutil
import time
import tempfile
import numpy as np
from pathlib import Path
import pickle
import glob
import logging
import math

from pyp.system.logging import logger
from pyp.system import local_run
from pyp import analysis
from pyp.analysis import plot
from pyp.system.utils import get_gpu_ids, get_imod_path, relion_build_uses_gpu, relion_wants_gpu, require_cuda_program
from pyp.refine.frealign import frealign
from . import initial_model, refinement_state
from pyp.refine.relion.resources import (
    class2d_refine_launcher,
    class2d_refine_mpi_ranks,
    class2d_relion_parameters,
    class2d_uses_em,
    relion_mpi_command,
    relion_slurm_allocation,
)
from pyp.inout.image import mrc, img2webp
from pyp.inout.metadata import pyp_metadata
from pyp.inout.metadata.pyp_metadata import Relion
from pyp.inout.metadata.cistem_star_file import *
from pyp.utils import ensure_real_directory, symlink_relative
from pyp.system import project_params, set_up
from pyp.system.db_comm import save_reconstruction_to_website
from pyp.detect.isonet_tools import build_command_options
from pyp.refine.frealign import frealign


def _enable_cuda_cache_disable():
    """Stop the CUDA driver from writing ~/.nv/ComputeCache into the block dir."""
    os.environ["CUDA_CACHE_DISABLE"] = "1"


# CUDA and ALTCPU are mutually exclusive configure options, so the container
# installs them side by side. Older images installed a single build here.
_RELION_GPU_BIN = "/opt/relion-gpu/bin"
_RELION_CPU_BIN = "/opt/relion-cpu/bin"
_RELION_LEGACY_BIN = "/usr/local/bin"
_relion_fallback_warned = set()


def _relion_prefix_ready(bindir):
    return os.path.isfile(os.path.join(bindir, "relion_refine"))


def get_relion_path(parameters=None):
    """Bin directory of the Relion build this job should run.

    With no parameters, or with GPU requested, this is the CUDA install.
    With GPU left off it is the Intel ALTCPU install. A container that only
    has the other build, or the pre-split ``/usr/local/bin`` install, is used
    when the preferred one is absent.
    """
    want_gpu = parameters is None or relion_build_uses_gpu(parameters)
    if parameters is not None and relion_build_uses_gpu(parameters):
        require_cuda_program("Relion GPU")
    preferred = _RELION_GPU_BIN if want_gpu else _RELION_CPU_BIN
    if _relion_prefix_ready(preferred):
        return preferred
    alternate = _RELION_CPU_BIN if want_gpu else _RELION_GPU_BIN
    for candidate in (alternate, _RELION_LEGACY_BIN):
        if not _relion_prefix_ready(candidate):
            continue
        key = (preferred, candidate)
        if key not in _relion_fallback_warned:
            _relion_fallback_warned.add(key)
            logger.warning(
                "Relion build %s is not installed in this container; using %s",
                preferred,
                candidate,
            )
        return candidate
    return _RELION_LEGACY_BIN


def class2d_classifies_helical_segments(parameters):
    """True when this Class2D job is classifying 2D helical segments."""
    return bool(
        parameters.get("relion_classify_helix_helix")
        or parameters.get("relion_classify_general_helix")
    )


def _param_enabled(value):
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _tomo_initial_model_settings(parameters):
    """Resolve the effective settings used by TOMO InitialModel VDAM/alignment."""
    return {
        "iteration": _spa_initial_iter_count(parameters),
        "classes": _spa_initial_num_classes(parameters),
        "diameter": _spa_initial_particle_diameter(parameters),
        "symmetry": _spa_initial_symmetry(parameters).upper(),
        "run_c1": _param_enabled(
            parameters.get("relion_initial_optimize_run_c1", True)
        ),
    }


def _tomo_initial_model_memory_bytes(cpus):
    """Best available per-job memory estimate for the native symmetry worker."""
    try:
        per_node_mb = int(os.environ.get("SLURM_MEM_PER_NODE", ""))
    except ValueError:
        per_node_mb = 0
    if per_node_mb > 0:
        return per_node_mb * 1024 * 1024
    try:
        per_cpu_mb = int(os.environ.get("SLURM_MEM_PER_CPU", ""))
    except ValueError:
        per_cpu_mb = 0
    if per_cpu_mb > 0:
        return per_cpu_mb * max(1, int(cpus)) * 1024 * 1024
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return 0


def _select_filaments_value(parameters, key, default=None):
    """Read a Class Selection Filaments-tab parameter."""
    for candidate in (f"select_filaments_{key}", key):
        if candidate in parameters and parameters[candidate] is not None:
            return parameters[candidate]
    return default


def class_ranker_requested(parameters):
    return _param_enabled(_select_ranker_value(parameters, "class_ranker", False))


def select_filaments_requested(parameters):
    return _param_enabled(_select_filaments_value(parameters, "enable", False))


def filament_selection(parameters, threshold=0.85, classmin=-1000):
    """Write the bi-hierarchical dendrogram for a Class2D optimiser.

    ``classmin`` stays negative so Relion draws ``Select/logfile.pdf`` and does
    not write filament subset star files. Choosing filaments, with the form
    threshold and class size, belongs on the Class Selection block
    (``select_filaments``).
    """
    try:
        classmin = int(classmin)
    except (TypeError, ValueError):
        classmin = -1000
    if classmin > 0:
        classmin = -1000

    class2d_dir = parameters.get("_class2d_dir") or "Class2D"
    opts_stars = sorted(glob.glob(f"{class2d_dir}/run_it*_optimiser.star"))
    if not opts_stars:
        raise Exception(f"Cannot find {class2d_dir}/run_it*_optimiser.star for the helical dendrogram")
    optimiser_star = opts_stars[-1]
    output_dir = "Select/" if class2d_dir == "Class2D" else f"Select/{Path(class2d_dir).name}/"

    command = (
        f"{get_relion_path(parameters)}/relion_filament_selection"
        f" --threshold {threshold} --classmin {classmin}"
        f" --i {optimiser_star} --o {output_dir}"
    )
    local_run.stream_shell_command(command)
    return 0


def _select_ranker_value(parameters, key, default=None):
    """Read a Class Selection / Relion class_ranker parameter."""
    for candidate in (f"select_ranker_{key}", key):
        if candidate in parameters and parameters[candidate] is not None:
            return parameters[candidate]
    return default


def _find_ancestor_relion_subfolder(parameters, subfolder, dest=None):
    """Return the first ancestor relion/<subfolder> that is not the local dest."""
    dest = Path(dest) if dest is not None else Path("relion") / subfolder
    dest_resolved = dest.resolve() if dest.exists() else None
    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent") or ""):
        src = Path(root) / "relion" / subfolder
        if not src.exists():
            continue
        if dest_resolved is not None and src.resolve() == dest_resolved:
            continue
        return src
    return None


def _link_missing_relion_files(src, dest):
    """Symlink files that exist in an ancestor Relion folder but not locally."""
    src = Path(src)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dest / item.name
        if target.exists() or target.is_symlink():
            continue
        try:
            symlink_relative(str(item.resolve()), str(target))
        except FileExistsError:
            continue


def _own_relion_subfolder(path):
    """Make a Relion folder this block's own before writing into it.

    ``_link_relion_subfolder`` may have linked the whole folder from an
    ancestor. Writing through that link replaces the ancestor's files (a Class
    Selection's ``Select/particles.star``). Replace the folder link with a real
    folder whose files link to the ancestor's, so reads still work. A writer
    must unlink a file link before writing the file.
    """
    path = Path(path)
    if path.is_symlink():
        src = path.resolve()
        path.unlink()
        path.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            _link_missing_relion_files(src, path)
    else:
        path.mkdir(parents=True, exist_ok=True)
    return path


def _link_relion_subfolder(parameters, subfolder):
    """Symlink a Relion job folder, or its missing files, from an ancestor block."""
    dest = Path("relion") / subfolder
    dest.parent.mkdir(parents=True, exist_ok=True)
    src = _find_ancestor_relion_subfolder(parameters, subfolder, dest)

    if dest.is_symlink():
        return dest

    if dest.is_dir() and src is not None and not any(dest.iterdir()):
        dest.rmdir()

    if not dest.exists() and src is not None:
        try:
            symlink_relative(str(src), str(dest))
        except FileExistsError:
            pass
        return dest

    if dest.is_dir() and not dest.is_symlink() and src is not None:
        _link_missing_relion_files(src, dest)
        return dest

    return dest if dest.exists() else None


def link_stack_parent_relion_folders(parameters, output_dir):
    """Symlink every ancestor ``relion`` subfolder, as Class Selection links Class2D and Extract.

    The folder that receives this block's STAR or MRCS stays a real directory.
    Its existing files are linked in, and new files are not written into the parent.
    """
    output_dir = Path(output_dir)
    writable = output_dir.name if output_dir.parent.name == "relion" else None
    seen = set()
    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent") or ""):
        relion = Path(root) / "relion"
        if not relion.is_dir():
            continue
        try:
            children = list(relion.iterdir())
        except OSError:
            continue
        for child in children:
            if child.name in seen:
                continue
            if not child.is_dir() and not child.is_symlink():
                continue
            seen.add(child.name)
            if writable and child.name == writable:
                dest = Path("relion") / child.name
                if dest.is_symlink():
                    continue
                src = _find_ancestor_relion_subfolder(parameters, child.name, dest)
                if src is not None:
                    _link_missing_relion_files(src, dest)
                continue
            _link_relion_subfolder(parameters, child.name)


def _link_relion_subfolder_files_from_ancestors(parameters, subfolder):
    """Copy missing Relion files from every ancestor that has this subfolder.

    Class2D may be parented on Class Selection, which has no AutoPick; the
    coordinate files live on picking / an earlier Class2D block.
    """
    dest = _spa_relion_root() / subfolder
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent") or ""):
        src = Path(root) / "relion" / subfolder
        if not src.is_dir():
            continue
        try:
            if src.resolve() == dest_resolved:
                continue
        except OSError:
            continue
        _link_missing_relion_files(src, dest)
    return dest


def _find_class2d_optimiser(parameters):
    """Locate the latest Class2D optimiser.star from this block or an ancestor."""
    matches = project_params.glob_in_nearest_data_ancestor(
        parameters.get("data_parent"), "relion/Class2D/run_it*_optimiser.star"
    )
    if matches:
        return Path(matches[-1])
    local = sorted(glob.glob("relion/Class2D/run_it*_optimiser.star"))
    if local:
        return Path(local[-1])
    cwd = sorted(glob.glob("Class2D/run_it*_optimiser.star"))
    if cwd:
        return Path(cwd[-1])
    return None


def _star_scalar(path, names):
    """Return the first scalar value for any of the given Relion labels."""
    path = Path(path)
    if not path.is_file():
        return None
    wanted = set(names)
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2 and parts[0] in wanted:
                return parts[1]
    return None


def _class2d_mrcs_for_optimiser(optimiser):
    optimiser = Path(optimiser)
    stem = optimiser.name.replace("_optimiser.star", "")
    model = optimiser.parent / f"{stem}_model.star"
    if model.is_file():
        with open(model) as f:
            for line in f:
                if "@" not in line or "classes.mrcs" not in line:
                    continue
                token = line.split()[0] if line.split() else ""
                if "@" in token:
                    return Path(token.split("@", 1)[1])
    return optimiser.parent / f"{stem}_classes.mrcs"


def _rebuild_class2d_mrcs_from_webp(mrcs, webp, n_classes, box):
    """Invert PYP's Class2D contact sheet (10 columns, 1 px pad) into an MRC stack."""
    from PIL import Image

    img = np.array(Image.open(webp).convert("L"), dtype=np.float32)
    height, width = img.shape[:2]
    if n_classes is None or n_classes <= 0:
        n_classes = max(1, int(round(width / float(max(height, 1)))))

    cols = min(10, n_classes)
    rows = int(math.ceil(n_classes / float(cols)))
    if box is None or box <= 0:
        box = max(1, int(round(width / float(cols))) - 2)

    cell = box + 2
    expected_h, expected_w = rows * cell, cols * cell
    if abs(height - expected_h) > 2 or abs(width - expected_w) > 2:
        cell = int(round(((width / float(cols)) + (height / float(rows))) / 2.0))
        box = max(1, cell - 2)
        cell = box + 2

    sheet = np.flipud(img)
    stack = np.zeros((n_classes, box, box), dtype=np.float32)
    for i in range(n_classes):
        row = i // cols
        col = i % cols
        y0 = row * cell + 1
        x0 = col * cell + 1
        tile = sheet[y0:y0 + box, x0:x0 + box]
        if tile.shape != (box, box):
            padded = np.zeros((box, box), dtype=np.float32)
            hh, ww = tile.shape
            padded[:hh, :ww] = tile
            tile = padded
        stack[i] = np.flipud(tile)
    mrcs = Path(mrcs)
    mrcs.parent.mkdir(parents=True, exist_ok=True)
    mrc.write(stack, str(mrcs))


def _link_parent_class2d_mrcs(parameters, mrcs):
    """Symlink Class2D/run_itXXX_classes.mrcs from the parent block when missing locally."""
    mrcs = Path(mrcs)
    if mrcs.is_file() and mrcs.stat().st_size > 0:
        return mrcs
    matches = project_params.glob_in_data_ancestors(
        parameters.get("data_parent"), f"relion/Class2D/{mrcs.name}"
    )
    dest_resolved = mrcs.resolve() if mrcs.exists() else None
    for src in matches:
        src = Path(src)
        if not src.is_file() or src.stat().st_size <= 0:
            continue
        if dest_resolved is not None and src.resolve() == dest_resolved:
            continue
        mrcs.parent.mkdir(parents=True, exist_ok=True)
        if mrcs.exists() or mrcs.is_symlink():
            mrcs.unlink()
        symlink_relative(str(src.resolve()), str(mrcs))
        logger.info(f"Linked {mrcs} -> {src}")
        return mrcs
    return None


def _ensure_class2d_class_averages(parameters, optimiser):
    """Make sure Class2D/run_itXXX_classes.mrcs exists for relion_class_ranker."""
    optimiser = Path(optimiser)
    mrcs = _class2d_mrcs_for_optimiser(optimiser)
    linked = _link_parent_class2d_mrcs(parameters, mrcs)
    if linked is not None:
        return linked
    if mrcs.is_file() and mrcs.stat().st_size > 0:
        return mrcs

    stem = optimiser.name.replace("_optimiser.star", "")
    parent = optimiser.parent
    webp = parent / f"{stem}_classes.webp"
    model = parent / f"{stem}_model.star"

    n_classes = _star_scalar(model, ("_rlnNrClasses", "_rlnNumberOfClasses"))
    box = _star_scalar(model, ("_rlnOriginalImageSize", "_rlnCurrentImageSize"))
    try:
        n_classes = int(float(n_classes)) if n_classes is not None else None
    except (TypeError, ValueError):
        n_classes = None
    try:
        box = int(float(box)) if box is not None else None
    except (TypeError, ValueError):
        box = None

    if not webp.is_file():
        raise Exception(
            f"Cannot find {mrcs} required by relion_class_ranker, and no {webp} collage to rebuild it from. "
            "Re-run the upstream 2D Classification block."
        )

    logger.warning(
        f"{mrcs} is missing because Class2D removed the MRC stack after writing the website collage. "
        f"Rebuilding it from {webp}."
    )
    _rebuild_class2d_mrcs_from_webp(mrcs, webp, n_classes, box)
    if not mrcs.is_file() or mrcs.stat().st_size <= 0:
        raise Exception(f"Failed to rebuild {mrcs} from {webp}")
    return mrcs


def class_ranker(parameters):
    """Run a single relion_class_ranker job on the upstream Class2D optimiser."""
    split_count = upstream_class2d_split_count(parameters)
    if split_count > 1:
        combine_selected_split_particles(parameters, split_count)
        return 0
    os.makedirs("relion/Select", exist_ok=True)
    _link_relion_subfolder(parameters, "Class2D")
    _link_relion_subfolder(parameters, "Extract")

    local_optimisers = sorted(glob.glob("relion/Class2D/run_it*_optimiser.star"))
    if local_optimisers:
        optimiser = Path(local_optimisers[-1]).name
        optimiser = Path("Class2D") / optimiser
    else:
        optimiser = _find_class2d_optimiser(parameters)
        if optimiser is None:
            raise Exception("Cannot find Class2D run_it*_optimiser.star from an upstream 2D classification block")
        optimiser = Path("Class2D") / optimiser.name

    relion_root = Path("relion")

    min_score = _select_ranker_value(parameters, "min_score", 0.15)
    min_particles = _select_ranker_value(parameters, "min_particles", -1)
    min_classes = _select_ranker_value(parameters, "min_classes", -1)

    opts = (
        f" --opt {optimiser}"
        " --o Select/"
        " --fn_sel_parts particles.star"
        " --fn_sel_classavgs class_averages.star"
        " --fn_root rank"
        " --do_granularity_features"
        " --auto_select"
        f" --min_score {min_score}"
        " --pipeline_control Select/"
    )
    try:
        min_particles = int(min_particles)
    except (TypeError, ValueError):
        min_particles = -1
    try:
        min_classes = int(min_classes)
    except (TypeError, ValueError):
        min_classes = -1
    if min_particles > 0:
        opts += f" --select_min_nr_particles {min_particles}"
    if min_classes > 0:
        opts += f" --select_min_nr_classes {min_classes}"

    cwd = os.getcwd()
    os.chdir(relion_root)
    try:
        _ensure_class2d_class_averages(parameters, optimiser)
        command = f"{get_relion_path(parameters)}/relion_class_ranker{opts}"
        proc = local_run.stream_shell_command(command)
        _require_relion_success(proc, command)
        _fill_empty_select_particles(parameters)
    finally:
        os.chdir(cwd)
    return 0


def select_filaments(parameters):
    """Run relion_filament_selection from Class Selection.

    The threshold and minimum class size come from the Filaments tab. A
    positive class size writes subset star files; Class2D's own dendrogram
    pass does not.
    """
    threshold = _select_filaments_value(parameters, "threshold", 0.85)
    classmin = _select_filaments_value(parameters, "min_class_size", -1)
    try:
        threshold = float(threshold)
    except (TypeError, ValueError):
        threshold = 0.85
    try:
        classmin = int(classmin)
    except (TypeError, ValueError):
        classmin = -1

    os.makedirs("relion/Select", exist_ok=True)
    _link_relion_subfolder(parameters, "Class2D")

    jobs = []
    root_optimisers = sorted(glob.glob("relion/Class2D/run_it*_optimiser.star"))
    if root_optimisers:
        jobs.append((Path("Class2D") / Path(root_optimisers[-1]).name, Path("Select")))
    else:
        by_split = {}
        for path in sorted(glob.glob("relion/Class2D/split*/run_it*_optimiser.star")):
            path = Path(path)
            by_split[path.parent.name] = path
        for split_name in sorted(by_split):
            star = by_split[split_name]
            jobs.append((Path("Class2D") / split_name / star.name, Path("Select") / split_name))
    if not jobs:
        found = _find_class2d_optimiser(parameters)
        if found is None:
            raise Exception(
                "Cannot find Class2D run_it*_optimiser.star from an upstream 2D classification block"
            )
        jobs.append((Path("Class2D") / found.name, Path("Select")))

    relion_root = Path("relion")
    cwd = os.getcwd()
    os.chdir(relion_root)
    try:
        for optimiser, output_dir in jobs:
            output_dir.mkdir(parents=True, exist_ok=True)
            command = (
                f"{get_relion_path(parameters)}/relion_filament_selection"
                f" --threshold {threshold} --classmin {classmin}"
                f" --i {optimiser} --o {output_dir}/"
                f" --pipeline_control {output_dir}/"
            )
            proc = local_run.stream_shell_command(command)
            _require_relion_success(proc, command)
            _publish_filament_particles_star(output_dir)
    finally:
        os.chdir(cwd)
    return 0


def _publish_filament_particles_star(output_dir):
    """Expose filament selection's run_data.star as Select/particles.star.

    relion_filament_selection writes run_data.star. Re-extract and the other
    SPA Relion blocks look for particles.star.
    """
    output_dir = Path(output_dir)
    run_data = output_dir / "run_data.star"
    particles = output_dir / "particles.star"
    if not run_data.is_file() or _star_particle_count(run_data) <= 0:
        return
    if particles.is_file() and _star_particle_count(particles) > 0:
        return
    if particles.exists() or particles.is_symlink():
        particles.unlink()
    particles.symlink_to(run_data.name)


_KEEP_SELECT_FILE = re.compile(r"^selected_classes.*\.txt$")


def _nonempty_star(path):
    path = Path(path)
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _clear_incomplete_select_dir(output_dir):
    """Drop a partial Select job so Relion can write it again.

    A non-empty particles.star or run_data.star with no failure marker stays.
    selected_classes*.txt is the website's class list and is always kept.
    """
    output_dir = Path(output_dir)
    if not output_dir.is_dir() or output_dir.is_symlink():
        return False
    failed = (output_dir / "RELION_JOB_EXIT_FAILURE").is_file()
    if not failed and (
        _nonempty_star(output_dir / "particles.star")
        or _nonempty_star(output_dir / "run_data.star")
    ):
        return False
    removed = False
    for child in list(output_dir.iterdir()):
        if _KEEP_SELECT_FILE.match(child.name):
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
        removed = True
    if removed:
        logger.info("Removed incomplete Relion output in %s", output_dir)
    return removed


def _clear_incomplete_class_selection():
    for root in (Path("relion/Select"), Path("Select")):
        if not root.is_dir() or root.is_symlink():
            continue
        _clear_incomplete_select_dir(root)
        for child in list(root.iterdir()):
            if child.is_dir() and not child.is_symlink() and child.name.startswith("split"):
                _clear_incomplete_select_dir(child)


def run_class_selection(parameters):
    """Ranker, filament dendrogram, or the classes chosen in the UI.

    An explicit class-ranker request wins when both the ranker and filaments
    are checked. With both off, write the particle subset from
    selected_classes.txt and do not run relion_class_ranker. Metadata
    selection is not a Relion job and must not fall through to the ranker.
    """
    _clear_incomplete_class_selection()
    if class_ranker_requested(parameters):
        result = class_ranker(parameters)
    elif select_filaments_requested(parameters):
        result = select_filaments(parameters)
    else:
        return _materialize_manual_class_selection(parameters)
    _restrict_select_particles_to_selected_classes(parameters)
    return result


def _manual_selected_classes_file():
    """Class list written by the website on this block, not an ancestor."""
    for path in (Path("relion/Select/selected_classes.txt"), Path("Select/selected_classes.txt")):
        if path.is_file():
            return path
    return None


def is_class3d_selection_block(parameters):
    return (parameters.get("micromon_block") or "") in CLASS3D_SELECT_BLOCKS


def _select3d_text(name):
    for path in (Path("relion/Select3D") / name, Path("Select3D") / name):
        if path.is_file():
            return path
    return None


def _read_select3d_request():
    """Iteration and included class numbers written by the website."""
    iteration = None
    iteration_file = _select3d_text("selected_iteration.txt")
    if iteration_file is not None:
        token = iteration_file.read_text(encoding="utf-8", errors="ignore").strip()
        if token.isdigit():
            iteration = int(token)
    classes_file = _select3d_text("selected_classes.txt")
    classes = _ints_from_lines(classes_file) if classes_file is not None else []
    return iteration, classes


def _class3d_iteration_from_name(path):
    match = re.search(r"run_it(\d+)_data\.star$", Path(path).name)
    if match:
        return int(match.group(1))
    if Path(path).name == "run_data.star":
        return 10**9
    return -1


def _class3d_data_star_for_iteration(parameters, iteration):
    """Parent Class3D particle STAR for one iteration, or the latest iteration."""
    if _is_tomo_relion_context(parameters):
        return _tomo_class3d_data_star(parameters, iteration)
    patterns = (
        "relion/Class3D/job001/run_it*_data.star",
        "relion/Class3D/job001/run_data.star",
        "relion/Class3D/*/run_it*_data.star",
        "relion/Class3D/*/run_data.star",
    )
    found = []
    for pattern in patterns:
        found.extend(
            Path(path)
            for path in project_params.glob_in_data_ancestors(parameters.get("data_parent"), pattern)
            if _star_particle_count(path) > 0 and not _is_local_class3d_data_star(path)
        )
    if iteration is not None:
        pinned = [path for path in found if _class3d_iteration_from_name(path) == iteration]
        if pinned:
            return pinned[-1]
        return None
    if not found:
        return None
    return max(found, key=_class3d_iteration_from_name)


def _select3d_source_inputs(source, classes):
    """Identify the actual Class3D products used by this selected generation."""
    opt = source.with_name(source.name.replace("_data.star", "_optimisation_set.star"))
    members = _resolved_tomo_ios_members(opt)
    if members["_rlnTomoParticlesFile"] != source.resolve():
        raise ValueError(f"{opt} does not name the selected particle table {source}")
    paths = [opt, *members.values()]
    if len(classes) == 1:
        ref = source.with_name(source.name.replace("_data.star", f"_class{classes[0]:03d}.mrc"))
        if ref.is_file():
            paths.append(ref)
    return opt, members, [refinement_state.file_signature(path) for path in paths]


def _write_select3d_optimisation_set(particles_star, source, classes, inputs):
    """Write the geometry and class provenance for this filtered table."""
    opt, members, signatures = inputs
    out_dir = Path(particles_star).parent
    members["_rlnTomoParticlesFile"] = Path(particles_star).resolve()
    _write_tomo_ios(opt, out_dir / "optimisation_set.star", members)
    # The selected data filename fixes the iteration even when the UI requested latest.
    (out_dir / "selection.json").write_text(json.dumps({
        "source_data_star": str(source.resolve()),
        "source_optimisation_set": str(opt.resolve()),
        "iteration": _class3d_iteration_from_name(source),
        "classes": sorted(set(classes)),
        "particles": initial_model._fingerprint(particles_star),
        "ios": initial_model._fingerprint(out_dir / "optimisation_set.star"),
        "source_inputs": signatures,
    }, indent=2) + "\n", encoding="utf-8")


def _committed_select3d(selection):
    """Resolve one immutable generation before reading its IOS and classes."""
    selection = Path(selection)
    current = selection / "current"
    generation = current.resolve(strict=True) if current.is_symlink() else selection
    if generation != selection and selection.resolve() not in generation.parents:
        raise ValueError(f"Selected generation is outside its owner: {generation}")
    record = json.loads((generation / "selection.json").read_text())
    if not record.get("classes") or not record.get("source_data_star"):
        raise ValueError(f"Incomplete committed selection: {generation}")
    members = _resolved_tomo_ios_members(generation / "optimisation_set.star")
    particles = (generation / "particles.star").resolve(strict=True)
    if members["_rlnTomoParticlesFile"] != particles:
        raise ValueError(f"Selected IOS and particle generation disagree: {generation}")
    if "particles" in record and initial_model._fingerprint(particles) != record["particles"]:
        raise ValueError(f"Committed selected particles changed: {particles}")
    source = Path(record["source_data_star"])
    source_opt = source.with_name(source.name.replace("_data.star", "_optimisation_set.star"))
    if (Path(record.get("source_optimisation_set", "")) != source_opt
            or record.get("iteration") != _class3d_iteration_from_name(source)):
        raise ValueError("Inconsistent Class Selection iteration or geometry source. Rerun Class Selection.")
    if "source_inputs" in record:
        try:
            _, _, signatures = _select3d_source_inputs(source, record["classes"])
        except (ValueError, FileNotFoundError) as error:
            raise ValueError("Class3D source inputs changed. Rerun Class Selection after Class3D finishes.") from error
        if signatures != record["source_inputs"]:
            raise ValueError("Class3D source inputs changed. Rerun Class Selection before using its outputs.")
    if "ios" in record and initial_model._fingerprint(generation / "optimisation_set.star") != record["ios"]:
        raise ValueError("The committed Class Selection geometry changed. Rerun Class Selection.")
    if "particles" not in record:
        # Old path-only records cannot certify a previous failed rerun. Compare
        # the actual rows with the committed source/classes before migrating.
        source_particles = pyp_metadata._particle_table_from_star_tables(
            pyp_metadata.parse_star_tables(str(source))
        )
        selected_particles = pyp_metadata._particle_table_from_star_tables(
            pyp_metadata.parse_star_tables(str(particles))
        )
        if source_particles is None or selected_particles is None or Relion.CLASS not in source_particles:
            raise ValueError("Legacy selected particles lack verifiable class rows. Rerun Class Selection.")
        expected = source_particles[source_particles[Relion.CLASS].astype(int).isin(record["classes"])]
        if expected.empty or not expected.reset_index(drop=True).equals(selected_particles.reset_index(drop=True)):
            raise ValueError("Legacy selected particles cannot be verified against committed source/classes; "
                             "rerun the 3D Class Selection block")
        source_members = _resolved_tomo_ios_members(source_opt)
        if source_members["_rlnTomoParticlesFile"] != source.resolve():
            raise ValueError("Legacy Class Selection geometry names another particle table. Rerun Class Selection.")
        for label in ("_rlnTomoTomogramsFile", "_rlnTomoTrajectoriesFile"):
            if source_members.get(label) != members.get(label):
                raise ValueError("Legacy selection geometry differs from its committed source. Rerun Class Selection.")
    return generation, record


def _publish_select3d_generation(selection, generation):
    """Switch a single pointer after all selected products are ready."""
    import uuid
    selection = Path(selection)
    current = selection / "current"

    def link(target, destination):
        temporary = destination.with_name(destination.name + "." + uuid.uuid4().hex + ".partial")
        temporary.symlink_to(target)
        os.replace(temporary, destination)

    if not current.exists() and (selection / "selection.json").is_file():
        # Migrate a validated legacy completion before replacing its public aliases.
        try:
            old, _ = _committed_select3d(selection)
        except (ValueError, KeyError, FileNotFoundError) as error:
            # The old aliases already disagree. A verified new selection can
            # replace them on Run; downstream reads still reject mixed inputs.
            logger.warning("Replacing an incomplete legacy Class Selection: %s", error)
        else:
            retained = selection / "generations" / ("legacy-" + uuid.uuid4().hex)
            retained.mkdir()
            for name in ("particles.star", "optimisation_set.star", "selection.json"):
                shutil.copy2(old / name, retained / name)
            members = _resolved_tomo_ios_members(old / "optimisation_set.star")
            members["_rlnTomoParticlesFile"] = (retained / "particles.star").resolve()
            _write_tomo_ios(old / "optimisation_set.star", retained / "optimisation_set.star", members)
            link(os.path.relpath(retained, selection), current)
    for name in ("particles.star", "optimisation_set.star", "selection.json"):
        link("current/" + name, selection / name)
    link("Select3D/current/optimisation_set.star", selection.parent / "matching_optimisation_set.star")
    link(os.path.relpath(generation, selection), current)


def run_class3d_selection(parameters):
    """Filter the chosen Class3D iteration down to the classes saved in the UI."""
    iteration, selected = _read_select3d_request()
    if not selected:
        raise Exception(
            "No selected 3D classes. Choose classes in 3D Class Selection before running the block."
        )
    source = _class3d_data_star_for_iteration(parameters, iteration)
    if source is None:
        if iteration is None:
            raise Exception(
                "Cannot find Class3D run_it*_data.star from an upstream Relion 3D classification"
            )
        raise Exception(
            f"Cannot find Class3D run_it{iteration:03d}_data.star from an upstream Relion 3D classification"
        )
    tomo = _is_tomo_relion_context(parameters)
    selection = Path("relion/Select3D")
    if tomo:
        import uuid
        refinement_state.owned_directory(selection)
        refinement_state.owned_directory(selection / "generations")
        generation = selection / "generations" / uuid.uuid4().hex
        generation.mkdir(parents=True)
        dest = generation / "particles.star"
        inputs = _select3d_source_inputs(source, selected)
    else:
        dest = selection / "particles.star"
    if dest.is_symlink() or dest.exists():
        dest.unlink()
    kept = _filter_star_by_class_numbers(source, dest, selected, tomo)
    if kept <= 0:
        dest.unlink(missing_ok=True)
        raise Exception(
            "selected_classes.txt did not match any particles in the upstream 3D classification"
        )
    logger.info(
        "Wrote %s particles from %s using %s selected 3D class(es)",
        f"{kept:,}",
        source,
        len(selected),
    )
    if tomo:
        _write_select3d_optimisation_set(dest, source, selected, inputs)
        _committed_select3d(generation)
        _publish_select3d_generation(selection, generation)
    return kept


def _materialize_manual_class_selection(parameters):
    """Write Select/particles.star from the classes saved in the UI.

    The website writes selected_classes.txt before this run. Rebuild from the
    upstream Class2D data star so a previous ranker particles.star cannot
    drop classes the user kept.
    """
    selected_file = _manual_selected_classes_file()
    selected = _ints_from_lines(selected_file) if selected_file is not None else []
    if not selected:
        raise Exception(
            "No selected 2D classes. Choose classes in Class Selection before running the block."
        )
    split_count = upstream_class2d_split_count(parameters)
    if split_count > 1:
        combine_selected_split_particles(parameters, split_count)
        _write_select_class_averages_star(parameters)
        return 0

    os.makedirs("relion/Select", exist_ok=True)
    _link_relion_subfolder(parameters, "Class2D")
    source = _find_class2d_data_star(parameters)
    if source is None:
        raise Exception(
            "Cannot find Class2D run_it*_data.star from an upstream 2D classification block"
        )
    dest = Path("relion/Select/particles.star")
    if dest.is_symlink() or dest.exists():
        dest.unlink()
    kept = _filter_star_by_class_numbers(source, dest, selected)
    if kept <= 0:
        dest.unlink(missing_ok=True)
        raise Exception(
            "selected_classes.txt did not match any particles in the upstream 2D classification"
        )
    logger.info(
        "Wrote %s particles from %s using %s selected 2D class(es)",
        f"{kept:,}",
        source,
        len(selected),
    )
    _write_select_class_averages_star(parameters)
    return kept


def _restrict_select_particles_to_selected_classes(parameters):
    """Rewrite Select/particles.star to the classes in selected_classes.txt.

    Filament selection writes every class into run_data.star. The UI selection
    is the subset that should be counted and re-extracted. run_data.star stays
    intact so a later, wider selection can be filtered from the full set.
    """
    selected = _read_selected_class_nums(parameters)
    if not selected:
        return None
    root = _spa_relion_root()
    select_dir = root / "Select"
    if not select_dir.is_dir():
        select_dir = Path("Select")
    run_data = select_dir / "run_data.star"
    particles = select_dir / "particles.star"
    if run_data.is_file() and _star_particle_count(run_data) > 0:
        source = run_data
    elif particles.is_file() and not particles.is_symlink() and _star_particle_count(particles) > 0:
        source = particles
    else:
        source = _find_class2d_data_star(parameters)
    if source is None:
        return None
    tmp = select_dir / ".particles.star.tmp"
    kept = _filter_star_by_class_numbers(source, tmp, selected)
    if kept <= 0:
        tmp.unlink(missing_ok=True)
        return None
    if particles.is_symlink() or particles.exists():
        particles.unlink()
    tmp.replace(particles)
    _write_select_class_averages_star(parameters)
    return kept


def _fill_empty_select_particles(parameters):
    """If class_ranker wrote an empty particles.star, subset Class2D by selected_classes.txt."""
    select_star = Path("Select/particles.star")
    if _star_particle_count(select_star) > 0:
        return
    source = _find_class2d_data_star(parameters)
    selected = _read_selected_class_nums(parameters)
    if source is None or not selected:
        return
    _own_relion_subfolder(select_star.parent)
    if select_star.is_symlink():
        select_star.unlink()
    kept = _filter_star_by_class_numbers(source, select_star, selected)
    logger.info(
        "Select/particles.star was empty; wrote %s particles from selected 2D classes",
        f"{kept:,}",
    )


def find_amyloid(parameters,options):
    """Run relion_find_amyloid using relion_find_amyloid_* options from the project configuration."""
    
    prefix = "detect_relion_find_amyloid"
    
    # TODO: MUST USE HELICAL OPTIONS
    
    values = [
        "psi_step",
        "shift_step",
        "search_filament_width",
        "search_filament_length",
        "threshold",
        "trace_filament_width",
        "trace_filament_length",
        "psi_jump_threshold",
        "carbon_threshold",
        "signal_minres",
        "signal_maxres",
        "nonsignal_minres",
        "nonsignal_maxres",
    ]
    
    booleans = [
        "detect_carbon",
        "gpu",
    ]
    
    strings = []

    opts = build_command_options(parameters, prefix, values, booleans, strings, style="_")

    opts += f" {options} --j {parameters['slurm_tasks']}"

    command = f"{get_relion_path(parameters)}/relion_find_amyloid{opts}"
    local_run.stream_shell_command(command)
    return 0

# autopick_fom
##############
def find_amyloid_fom(parameters,name,project_folder):
    """Run relion_find_amyloid using relion_find_amyloid_* options from the project configuration."""
    
    # `which relion_find_amyloid` 
    # --odir AutoPick/job018/ 
    # --pickname autopick 
    # --j 11 
    # --skip_tracing
    # --i CtfFind/job017/micrographs_ctf.star  
    # --pipeline_control AutoPick/job018/

    pixel, voltage, cs, wgh = _required_scope_optics(
        parameters, context="amyloid AutoPick micrographs_ctf.star"
    )

    ctf = np.loadtxt(f"{name}.ctf")
    df1 = ctf[2]
    df2 = ctf[3]
    dast = abs(df1-df2)
    angast = ctf[4]

    star_file = f"""
# version 50001

data_optics

loop_
_rlnOpticsGroupName #1
_rlnOpticsGroup #2
_rlnMicrographOriginalPixelSize #3
_rlnVoltage #4
_rlnSphericalAberration #5
_rlnAmplitudeContrast #6
_rlnMicrographPixelSize #7
opticsGroup1            1     {pixel}   {voltage}     {cs}     {wgh}     {pixel}


# version 50001

data_micrographs

loop_
_rlnMicrographName #1
_rlnOpticsGroup #2
_rlnDefocusU #4
_rlnDefocusV #5
_rlnCtfAstigmatism #6
_rlnDefocusAngle #7
{name}.mrc            1 {df1} {df2}   {dast}    {angast}
"""
    # make sure the average is present
    assert os.path.exists(f"{name}.avg"), f"{name}.avg does not exist"
    shutil.copy(f"{name}.avg", f"{name}.mrc")
    
    # set correct pixel size in mrc header because relion uses this value
    command = """
%s/bin/alterheader << EOF
%s.mrc
del
%s,%s,%s
done
EOF
""" % (
        get_imod_path(),
        name,
        pixel,
        pixel,
        pixel,
    )
    local_run.run_shell_command(command)
    # Float16 averages are written as a one-slice volume. Carbon detection
    # reads that file with mrcfile and expects a 2D image.
    mrc.mark_as_single_image(f"{name}.mrc")

    logger.debug(f"{star_file}")
    with open("micrographs_ctf.star", "w") as f:
        f.write(star_file)
    options = f" --plot --i micrographs_ctf.star --odir fom --skip_tracing"
    # os.makedirs("relion/AutoPick", exist_ok=True)
    return find_amyloid(parameters,options)

# autopick_trace
################

def find_amyloid_trace(parameters,name,project_folder):
    """Run relion_find_amyloid using relion_find_amyloid_* options from the project configuration."""
    
    # `which relion_find_amyloid` 
    # --odir AutoPick/job024/ 
    # --pickname autopick 
    # --skip_fom  
    # --trace_filament_length 500 

    options = f" --plot --i fom/micrographs_autopick.star --odir trace --skip_fom"
    os.makedirs("trace", exist_ok=True)
    find_amyloid(parameters,options)
    
    img2webp(f"trace/{name}_autopick.png", f"{name}_amyloid.webp")
    autopick = pyp_metadata.parse_star_tables(f'trace/{name}_autopick.star')
    coordinates = autopick['data_'].to_numpy()[:,:2]
    
    return coordinates

def _required_scope_optics(parameters, context="Relion optics"):
    """Return (pixel, voltage, cs, wgh) or raise if any scope optics param is missing."""
    if not parameters or parameters == 0:
        raise Exception(f"Cannot build {context}: project parameters are not available")
    missing = []
    values = {}
    for key in ("scope_pixel", "scope_voltage", "scope_cs", "scope_wgh"):
        try:
            number = float(parameters.get(key))
        except (TypeError, ValueError):
            number = None
        if number is None or number <= 0:
            missing.append(key)
        else:
            values[key] = number
    if missing:
        raise Exception(
            f"Cannot build {context}; missing or invalid parameter(s): "
            + ", ".join(missing)
        )
    return (
        values["scope_pixel"],
        values["scope_voltage"],
        values["scope_cs"],
        values["scope_wgh"],
    )


def _try_scope_optics(parameters):
    """Return scope optics or None when parameters are incomplete."""
    try:
        return _required_scope_optics(parameters, context="scope optics")
    except Exception:
        return None


def _rewrite_micrograph_star_optics(path, parameters):
    """Rewrite micrograph STAR optics from scope_* (local copy; never mutate a symlink target).

    Older AutoPick/micrographs_autopick.star files hard-coded 0.84 A/px. Particle
    Extraction must use scope_pixel so Relion reports the correct extracted angpix.
    """
    path = Path(path)
    if not path.is_file() and not path.is_symlink():
        return False
    scope = _try_scope_optics(parameters)
    if scope is None:
        return False
    pixel, voltage, cs, wgh = scope
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines(keepends=True)
    out = []
    in_optics = False
    in_loop = False
    headers_done = False
    labels = []
    for line in lines:
        trimmed = line.strip()
        if trimmed.startswith("data_"):
            in_optics = _star_table_key(trimmed) == "optics"
            in_loop = False
            headers_done = False
            labels = []
            out.append(line)
            continue
        if not in_optics:
            out.append(line)
            continue
        if trimmed == "loop_":
            in_loop = True
            headers_done = False
            labels = []
            out.append(line)
            continue
        if in_loop and trimmed.startswith("_"):
            labels.append(trimmed.split()[0])
            headers_done = True
            out.append(line)
            continue
        if in_loop and headers_done and trimmed and not trimmed.startswith("#"):
            parts = trimmed.split()
            while len(parts) < len(labels):
                parts.append("0")
            orig_i = _label_index(labels, "_rlnMicrographOriginalPixelSize")
            pix_i = _label_index(labels, "_rlnMicrographPixelSize", "_rlnImagePixelSize")
            volt_i = _label_index(labels, "_rlnVoltage")
            cs_i = _label_index(labels, "_rlnSphericalAberration")
            ac_i = _label_index(labels, "_rlnAmplitudeContrast")
            if orig_i is not None and orig_i < len(parts):
                parts[orig_i] = f"{pixel:.6f}"
            if pix_i is not None and pix_i < len(parts):
                parts[pix_i] = f"{pixel:.6f}"
            if volt_i is not None and volt_i < len(parts):
                parts[volt_i] = f"{voltage:.6f}"
            if cs_i is not None and cs_i < len(parts):
                parts[cs_i] = f"{cs:.6f}"
            if ac_i is not None and ac_i < len(parts):
                parts[ac_i] = f"{wgh:.6f}"
            new_line = " ".join(parts)
            if line.endswith("\r\n"):
                new_line += "\r\n"
            elif line.endswith("\n"):
                new_line += "\n"
            out.append(new_line)
            continue
        out.append(line)
    new_text = "".join(out)
    if new_text == text and not path.is_symlink():
        return False
    tmp = path.with_name(path.name + ".optics.tmp")
    tmp.write_text(new_text, encoding="utf-8")
    if path.is_symlink() or path.exists():
        path.unlink()
    tmp.replace(path)
    return True


def _heal_extract_autopick_optics(parameters):
    """Make local AutoPick/micrographs_autopick.star optics match scope_* parameters."""
    if not parameters:
        return False
    if _try_scope_optics(parameters) is None:
        return False
    path = _relion_existing("AutoPick", "micrographs_autopick.star")
    if not path.is_file() and not path.is_symlink():
        return False
    if not _rewrite_micrograph_star_optics(path, parameters):
        return False
    logger.info(
        "Rewrote AutoPick micrograph optics from scope parameters (%s)",
        path,
    )
    return True


def merge(micrographs, parameters=None):

    if parameters is None:
        parameters = project_params.load_parameters(".") or {}
        if parameters == 0:
            parameters = {}

    pixel, voltage, cs, wgh = _required_scope_optics(
        parameters, context="AutoPick micrographs_autopick.star"
    )

    autopick_star_file = f"""
# version 50001

data_general

_rlnMicrographPickType            lines
 

# version 50001

data_coordinate_files

loop_ 
_rlnMicrographName #1 
_rlnMicrographCoordinates #2 
_rlnMicrographFomImage #3 
"""
    micrographs_star_file = f"""
# version 50001

data_optics

loop_ 
_rlnOpticsGroupName #1 
_rlnOpticsGroup #2 
_rlnMicrographOriginalPixelSize #3 
_rlnVoltage #4 
_rlnSphericalAberration #5 
_rlnAmplitudeContrast #6 
_rlnMicrographPixelSize #7 
opticsGroup1            1     {pixel:.6f}   {voltage:.6f}     {cs:.6f}     {wgh:.6f}     {pixel:.6f} 
 

# version 50001

data_micrographs

loop_ 
_rlnMicrographName #1 
_rlnOpticsGroup #2 
_rlnDefocusU #4 
_rlnDefocusV #5 
_rlnCtfAstigmatism #6 
_rlnDefocusAngle #7 
_rlnCtfFigureOfMerit #8 
_rlnCtfMaxResolution #9 
_rlnCtfIceRingDensity #10 
_rlnMicrographScoreKurtosis #11 
_rlnMicrographScoreSkewness #12 
_rlnMicrographFomImage #13 
_rlnMicrographPsiImage #14
""" 

    for image in micrographs:
        autopick_star_file += f"Micrographs/{image}.mrc AutoPick/{image}_autopick.star AutoPick/{image}_autopick_fom.mrc \n"
        ctf = pyp_metadata.LocalMetadata(os.path.join('pkl',image + ".pkl"), is_spr=True).data['ctf'].get('ctf')
        micrographs_star_file += f"Micrographs/{image}.mrc 1 {ctf['DF1']} {ctf['DF2']} {abs(ctf['DF1']-ctf['DF2'])} {ctf['ANGAST']} {ctf['ccc']} {ctf['cccc']} 1.0 1.0 1.0 AutoPick/{image}_autopick_fom.mrc AutoPick/{image}_autopick_psi.mrc\n"

    with open("relion/AutoPick/autopick.star", "w") as f:
        f.write(autopick_star_file)

    with open("relion/AutoPick/micrographs_autopick.star", "w") as f:
        f.write(micrographs_star_file)
        
    if not os.path.exists('relion/Micrographs'):
        symlink_relative("mrc", "relion/Micrographs")

# extract
#########

_EXTRACT_FILTER_TABLES = {
    "micrographs",
    "particles",
    "images",
    "coordinate_files",
}
_EXTRACT_PARTICLE_TABLES = {"particles", "images"}
_STAR_IMAGE_SUFFIXES = (".mrc", ".mrcs", ".tif", ".tiff", ".eer")


def _extract_has_class_selection(parameters):
    """True when Particle Extraction is parented on Class Selection (re-extract)."""
    parent = project_params.primary_data_parent(parameters.get("data_parent"))
    if not parent:
        return False
    parent_params = project_params.load_parameters(parent)
    block = ""
    if parent_params and parent_params != 0:
        block = parent_params.get("micromon_block") or ""
    if block in ("sp-class-selection", "spr_class_select"):
        return True
    return Path(parent).name.startswith("sp-class-selection-")


def _immediate_parent_block(parameters):
    parent = project_params.primary_data_parent(parameters.get("data_parent"))
    if not parent:
        return "", None
    parent_params = project_params.load_parameters(parent)
    block = ""
    if parent_params and parent_params != 0:
        block = parent_params.get("micromon_block") or ""
    return block, parent


def _extract_recenter_flags(parameters):
    """Relion --recenter flags. On unless the extract form turns it off."""
    value = parameters.get("extract_recenter", True)
    if isinstance(value, str):
        enabled = value.strip().lower() in ("1", "true", "yes", "on")
    else:
        enabled = bool(value)
    if not enabled:
        return ""
    flags = " --recenter"
    for axis in ("x", "y", "z"):
        raw = parameters.get(f"extract_recenter_{axis}")
        if raw in (None, "", 0, 0.0):
            continue
        try:
            number = float(raw)
        except (TypeError, ValueError):
            continue
        if number == 0:
            continue
        flags += f" --recenter_{axis} {raw}"
    return flags


def _particle_star_in_relion_parent(parent, block):
    """Particle STAR written by the immediate Relion parent, not an older block."""
    root = Path(parent)
    if block in CLASS3D_SELECT_BLOCKS:
        patterns = ("relion/Select3D/particles.star",)
    elif block in SPA_CTFREFINE_BLOCKS:
        patterns = (
            "relion/CtfRefine/job001/particles_ctf_refine.star",
            "relion/CtfRefine/*/particles_ctf_refine.star",
        )
    elif block in SPA_REFINE_BLOCKS:
        patterns = (
            "relion/Refine3D/job001/run_data.star",
            "relion/Refine3D/*/run_data.star",
            "relion/Refine3D/job001/run_it*_data.star",
        )
    elif block in SPA_CLASS3D_BLOCKS:
        patterns = (
            "relion/Class3D/job001/run_data.star",
            "relion/Class3D/job001/run_it*_data.star",
            "relion/Class3D/*/run_it*_data.star",
        )
    else:
        patterns = ()
    found = []
    for pattern in patterns:
        found.extend(
            Path(path) for path in glob.glob(str(root / pattern)) if _star_particle_count(path) > 0
        )
    if not found:
        return None
    if block in SPA_CLASS3D_BLOCKS:
        iterations = [path for path in found if "run_it" in path.name]
        pool = iterations or found
        return max(pool, key=_class3d_iteration_from_name)
    return found[-1]


def _extract_reextract_source(parameters):
    """STAR for --reextract_data_star, or None when extracting from particle picking."""
    if _extract_has_class_selection(parameters):
        return _find_select_particles_star(parameters)
    block, parent = _immediate_parent_block(parameters)
    if parent and block in SPA_NATIVE_REFINE_BLOCKS:
        # written by prepare_extract_workspace; a missing file must fail, not fall back to picking
        return _native_poses_star()
    if not parent or block not in SPA_REEXTRACT_BLOCKS:
        return None
    return _particle_star_in_relion_parent(parent, block)


# Native nextPYP refinements. Particle Extraction re-extracts their particles with their poses.
SPA_NATIVE_REFINE_BLOCKS = (
    "sp-coarse-refinement",
    "sp-fine-refinement",
    "sp-flexible-refinement",
)


def _native_poses_star():
    """Poses of the native parent, in Relion form. Job root or job/relion as cwd."""
    # job/relion can hold an empty relion/ folder, so look for the file before the folder
    for star in (Path("relion") / "Native" / "particles.star", Path("Native") / "particles.star"):
        if star.is_file():
            return star
    if Path("relion/Extract").is_dir():
        return Path("relion") / "Native" / "particles.star"
    return Path("Native") / "particles.star"


def _native_parfile_rows(path):
    """One row per particle of a native .cistem parfile: x, y, rot, tilt, psi, origin x/y (Å), CTF.

    Frame refinement has a row per frame; those are averaged per particle (positions and
    shifts) so the pose matches the frame average Particle Extraction cuts from.
    """
    par = Parameters.from_file(str(path))
    data = par.get_data()
    if data is None or len(data) == 0:
        return []
    col = par.get_index_of_column
    data = data[data[:, col(OCCUPANCY)] > 0]
    if len(data) == 0:
        return []
    pind = data[:, col(PIND)]
    order = np.argsort(pind, kind="stable")
    data = data[order]
    _, first, counts = np.unique(data[:, col(PIND)], return_index=True, return_counts=True)
    averaged = [ORIGINAL_X_POSITION, ORIGINAL_Y_POSITION, X_SHIFT, Y_SHIFT]
    means = np.add.reduceat(data[:, [col(c) for c in averaged]], first, axis=0) / counts[:, None]
    rows = []
    for index, start in enumerate(first):
        row = data[start]
        x, y, shift_x, shift_y = means[index]
        rows.append((
            x, y,
            row[col(PHI)], row[col(THETA)], row[col(PSI)],
            # cisTEM shifts move the particle to the center; Relion origins are the opposite
            -shift_x, -shift_y,
            row[col(DEFOCUS_1)], row[col(DEFOCUS_2)], row[col(DEFOCUS_ANGLE)],
            math.degrees(row[col(PHASE_SHIFT)]),
        ))
    return rows


def write_native_poses_star(parameters, parent):
    """Write the poses of a native refinement as a Relion particle STAR. Job-root cwd.

    Particle Extraction re-extracts from it (--reextract_data_star), so its stacks carry the
    refined angles, shifts and defocus, which cryoDRGN needs. Coordinates are unbinned
    micrograph pixels, and the optics describe unbinned particles, so Relion converts the
    origins (Å) with the micrograph pixel size. Returns the micrograph names.
    """
    import tarfile

    parfile, _ = project_params.get_latest_refinement_reference(parent, parfile_compress=True)
    if parfile is None:
        raise Exception(
            f"Cannot find the alignments of {Path(parent).name} (frealign/maps/*_r01_??.bz2). "
            "Run that refinement before Particle Extraction."
        )
    pixel, voltage, cs, amplitude = _required_scope_optics(
        parameters, context="Particle Extraction from a native refinement"
    )
    extract_size, _scale = _extract_box_scale(parameters)

    names = []
    lines = []
    scratch = os.environ.get("PYP_SCRATCH") or None
    if scratch:
        os.makedirs(scratch, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        with tarfile.open(parfile, "r:bz2") as tar:
            tar.extractall(tmp, filter="data")
        for path in sorted(glob.glob(os.path.join(tmp, "**", "*_r01.cistem"), recursive=True)):
            name = os.path.basename(path)[: -len("_r01.cistem")]
            rows = _native_parfile_rows(path)
            if not rows:
                continue
            names.append(name)
            for x, y, rot, tilt, psi, ox, oy, df1, df2, angle, phase in rows:
                lines.append(
                    f"Micrographs/{name}.mrc {x:.2f} {y:.2f} {rot:.4f} {tilt:.4f} {psi:.4f} "
                    f"{ox:.4f} {oy:.4f} {df1:.2f} {df2:.2f} {angle:.4f} {phase:.4f} 1"
                )
    if not lines:
        raise Exception(f"{parfile} has no particles to extract")

    dest = _native_poses_star()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        "# version 50001\n\n"
        "data_optics\n\n"
        "loop_\n"
        "_rlnOpticsGroupName #1\n"
        "_rlnOpticsGroup #2\n"
        "_rlnMicrographOriginalPixelSize #3\n"
        "_rlnVoltage #4\n"
        "_rlnSphericalAberration #5\n"
        "_rlnAmplitudeContrast #6\n"
        "_rlnImagePixelSize #7\n"
        "_rlnImageSize #8\n"
        "_rlnImageDimensionality #9\n"
        f"opticsGroup1 1 {pixel:.6f} {voltage:.6f} {cs:.6f} {amplitude:.6f} {pixel:.6f} {extract_size} 2\n\n"
        "# version 50001\n\n"
        "data_particles\n\n"
        "loop_\n"
        "_rlnMicrographName #1\n"
        "_rlnCoordinateX #2\n"
        "_rlnCoordinateY #3\n"
        "_rlnAngleRot #4\n"
        "_rlnAngleTilt #5\n"
        "_rlnAnglePsi #6\n"
        "_rlnOriginXAngst #7\n"
        "_rlnOriginYAngst #8\n"
        "_rlnDefocusU #9\n"
        "_rlnDefocusV #10\n"
        "_rlnDefocusAngle #11\n"
        "_rlnPhaseShift #12\n"
        "_rlnOpticsGroup #13\n"
        + "\n".join(lines)
        + "\n",
        encoding="utf-8",
    )
    logger.info(
        f"Wrote the poses of {len(lines):,} particle(s) on {len(names):,} micrograph(s) "
        f"from {Path(parfile).name} to {dest}"
    )
    return names


def _extract_bg_radius(parameters):
    """Background radius in unbinned pixels: 75% of the binned box half-width."""
    box = parameters.get("extract_box") or 0
    try:
        box = int(box)
    except (TypeError, ValueError):
        box = 0
    if box <= 0:
        raise Exception("Set a box size before running Particle Extraction")
    return int(box / 2 * 0.75)


def _select_particle_star_candidates():
    """Class Selection particle STARs, ranker name before filament output.

    relion_class_ranker writes particles.star. relion_filament_selection writes
    run_data.star. An explicit particles.star wins when both are present.
    """
    roots = []
    for root in (_spa_relion_root(), Path("relion"), Path(".")):
        if root not in roots:
            roots.append(root)
    for name in ("particles.star", "run_data.star"):
        for root in roots:
            yield root / "Select" / name
            yield root / "Select" / "job001" / name


def _first_nonempty_particle_star(paths):
    for path in paths:
        path = Path(path)
        if path.is_file() and _star_particle_count(path) > 0:
            return path
    return None


def _find_select_particles_star(parameters):
    found = _first_nonempty_particle_star(_select_particle_star_candidates())
    if found is not None:
        return found
    for name in ("particles.star", "run_data.star"):
        matches = [
            Path(path)
            for path in project_params.glob_in_data_ancestors(
                parameters.get("data_parent"), f"relion/Select/{name}"
            )
            if _star_particle_count(path) > 0
        ]
        if matches:
            return matches[0]
        matches = [
            Path(path)
            for path in project_params.glob_in_data_ancestors(
                parameters.get("data_parent"), f"relion/Select/job001/{name}"
            )
            if _star_particle_count(path) > 0
        ]
        if matches:
            return matches[0]
    return None


def _micrograph_basename(value):
    """Relion Micrographs/foo.mrc (or a bare name) -> foo.

    Only a known image suffix is removed. SerialEM and EPU names contain dots
    in the timestamp, so Path.stem would treat those as extensions.
    """
    token = str(value or "").strip()
    if not token:
        return ""
    name = Path(token.split()[0]).name
    lower = name.lower()
    for suffix in _STAR_IMAGE_SUFFIXES:
        if lower.endswith(suffix):
            return name[: -len(suffix)]
    return name


def extract_micrograph_name_from_argv():
    """Parse --file <micrograph> from argv (split swarm lines)."""
    for i, arg in enumerate(sys.argv):
        if arg in ("--file", "-file") and i + 1 < len(sys.argv):
            return _micrograph_basename(sys.argv[i + 1])
    return None


def _relion_existing(*parts):
    """Prefer a path in cwd, then under relion/."""
    direct = Path(*parts)
    if direct.exists():
        return direct
    nested = Path("relion", *parts)
    if nested.exists():
        return nested
    return direct


def _read_name_list(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]


def _write_name_list(path, names):
    Path(path).write_text("\n".join(names) + ("\n" if names else ""), encoding="utf-8")


def _star_table_key(header_line):
    name = header_line.strip()
    if name.startswith("data_"):
        return name[5:]
    return name


def _row_matches_micrograph(values, labels, micrograph):
    target = _micrograph_basename(micrograph)
    if not target:
        return False
    for index, label in enumerate(labels):
        if label in ("_rlnMicrographName", "_rlnMicrographCoordinates") and index < len(values):
            if _micrograph_basename(values[index]) == target:
                return True
    return False


def _read_star_loop(path, table_names):
    """Return (labels, list of raw row lines, list of split values) for the first matching table."""
    path = Path(path)
    wanted = set(table_names)
    if not path.is_file():
        return [], [], []
    in_table = False
    in_loop = False
    headers_done = False
    labels = []
    rows = []
    values = []
    with open(path, encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            trimmed = line.strip()
            if trimmed.startswith("data_"):
                if in_table and labels:
                    return labels, rows, values
                in_table = _star_table_key(trimmed) in wanted
                in_loop = False
                headers_done = False
                labels = []
                continue
            if not in_table:
                continue
            if trimmed == "loop_":
                in_loop = True
                continue
            if in_loop and trimmed.startswith("_"):
                labels.append(trimmed.split()[0])
                headers_done = True
                continue
            if in_loop and headers_done and trimmed and not trimmed.startswith("#"):
                rows.append(line if line.endswith("\n") else line + "\n")
                values.append(trimmed.split())
    return labels, rows, values


def _micrograph_names_from_star(path, tables=None):
    tables = tables or ("micrographs", "particles", "images", "coordinate_files")
    labels, _rows, values = _read_star_loop(path, tables)
    names = []
    seen = set()
    index = None
    for i, label in enumerate(labels):
        if label == "_rlnMicrographName":
            index = i
            break
    if index is None:
        return names
    for row in values:
        if index >= len(row):
            continue
        name = _micrograph_basename(row[index])
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return names


def _filter_star_by_micrograph(src, dest, micrograph, filter_tables=None):
    """Copy src to dest, keeping only rows whose micrograph matches."""
    src = Path(src)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    filter_tables = set(filter_tables or _EXTRACT_FILTER_TABLES)
    target = _micrograph_basename(micrograph)
    in_table = ""
    in_loop = False
    headers_done = False
    labels = []
    filter_this = False
    with open(src, encoding="utf-8", errors="ignore") as reader, open(dest, "w", encoding="utf-8") as writer:
        for line in reader:
            trimmed = line.strip()
            if trimmed.startswith("data_"):
                in_table = _star_table_key(trimmed)
                in_loop = False
                headers_done = False
                labels = []
                filter_this = in_table in filter_tables
                writer.write(line)
                continue
            if trimmed == "loop_":
                in_loop = True
                headers_done = False
                labels = []
                writer.write(line)
                continue
            if in_loop and trimmed.startswith("_"):
                labels.append(trimmed.split()[0])
                headers_done = True
                writer.write(line)
                continue
            if in_loop and headers_done and trimmed and not trimmed.startswith("#"):
                if filter_this and labels:
                    if _row_matches_micrograph(trimmed.split(), labels, target):
                        writer.write(line)
                    continue
                writer.write(line)
                continue
            writer.write(line)
    return dest


def extract_micrograph_names(parameters):
    """Micrographs to extract: retry list, Select (re-extract), or AutoPick."""
    data_set = parameters.get("data_set") or "extract"
    missing = Path(f"{data_set}.micrographs_missing")
    if missing.is_file():
        names = _read_name_list(missing)
        if names:
            return names
    reextract = _extract_reextract_source(parameters)
    if reextract is not None:
        names = _micrograph_names_from_star(reextract, tables=("particles", "images"))
        if names:
            return names
    for rel in (
        Path("relion/AutoPick/micrographs_autopick.star"),
        Path("AutoPick/micrographs_autopick.star"),
        Path("relion/AutoPick/autopick.star"),
        Path("AutoPick/autopick.star"),
    ):
        if rel.is_file():
            names = _micrograph_names_from_star(rel)
            if names:
                return names
    return []


def _metadata_ctf_value(data, key, default=0.0):
    ctf = data.get("ctf") if isinstance(data, dict) else None
    if ctf is None:
        return default
    try:
        value = ctf.loc[key]
    except Exception:
        return default
    if hasattr(value, "iloc"):
        try:
            value = value.iloc[0]
        except Exception:
            return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number


def _positive_param(parameters, key, default):
    try:
        number = float(parameters.get(key))
    except (TypeError, ValueError):
        return default
    return number if number > 0 else default


def _box_centers_from_metadata(data):
    """Particle centers in micrograph pixels from a metadata pickle.

    ``.box`` x/y are lower-left corners when a box size is stored. Size-based
    picking writes the peak center and leaves Xsize/Ysize at 0.
    """
    box = data.get("box") if isinstance(data, dict) else None
    if box is None or len(box) == 0:
        return []
    rows = box
    if "inside" in rows.columns:
        rows = rows[rows["inside"] >= 1]
    if "selection" in rows.columns:
        rows = rows[rows["selection"] >= 0]
    centers = []
    for row in rows.itertuples(index=False):
        try:
            x = float(row.x)
            y = float(row.y)
        except (TypeError, ValueError, AttributeError):
            continue
        if not math.isfinite(x) or not math.isfinite(y):
            continue
        xsize = float(getattr(row, "Xsize", 0) or 0)
        ysize = float(getattr(row, "Ysize", 0) or 0)
        if xsize > 0:
            x += xsize / 2.0
        if ysize > 0:
            y += ysize / 2.0
        centers.append((x, y))
    return centers


def _metadata_micrograph_names(parameters):
    data_set = parameters.get("data_set") or ""
    for candidate in (f"{data_set}.films", f"{data_set}.micrographs"):
        path = Path(candidate)
        if not path.is_file():
            continue
        names = []
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            name = _micrograph_basename(line)
            if name and name not in names:
                names.append(name)
        if names:
            return names
    pkl_dir = Path("pkl")
    if not pkl_dir.is_dir():
        return []
    return [path.stem for path in sorted(pkl_dir.glob("*.pkl"))]


def _pkl_for_micrograph(parameters, name):
    local = Path("pkl") / f"{name}.pkl"
    if local.is_file():
        return local
    found = project_params.find_in_data_ancestors(
        parameters.get("data_parent"), "pkl", f"{name}.pkl"
    )
    return Path(found) if found else None


def _link_extract_micrograph(parameters, name, dest_dir):
    dest = Path(dest_dir) / f"{name}.mrc"
    if dest.exists() or dest.is_symlink():
        return dest
    src = Path("mrc") / f"{name}.mrc"
    if not src.is_file():
        found = project_params.find_in_data_ancestors(
            parameters.get("data_parent"), "mrc", f"{name}.mrc"
        )
        src = Path(found) if found else None
    if src is None or not src.is_file():
        logger.warning("No frame average to link for %s", name)
        return None
    symlink_relative(src, dest)
    return dest


def write_autopick_from_metadata(parameters, names=None):
    """Write Relion AutoPick stars from metadata pickle coordinates.

    Used when picking did not run Relion AutoPick and only left coordinates in
    ``pkl/*.pkl``. Returns the micrograph names that received coordinates.
    """
    if names is None:
        names = _metadata_micrograph_names(parameters)
    if not names:
        return []

    root = _spa_relion_root()
    autopick_dir = root / "AutoPick"
    micrographs_dir = root / "Micrographs"
    autopick_dir.mkdir(parents=True, exist_ok=True)
    micrographs_dir.mkdir(parents=True, exist_ok=True)

    pixel, voltage, cs, amplitude = _required_scope_optics(
        parameters, context="AutoPick stars from metadata"
    )

    written = []
    coord_rows = []
    mic_rows = []
    particle_count = 0
    for name in names:
        pkl = _pkl_for_micrograph(parameters, name)
        if pkl is None:
            continue
        try:
            meta = pyp_metadata.LocalMetadata(str(pkl), is_spr=True)
            data = meta.data
        except Exception:
            logger.warning("Could not read particle metadata %s", pkl, exc_info=True)
            continue
        centers = _box_centers_from_metadata(data)
        if not centers:
            continue
        lines = [
            "# version 50001",
            "",
            "data_",
            "",
            "loop_",
            "_rlnCoordinateX #1",
            "_rlnCoordinateY #2",
            "_rlnAutopickFigureOfMerit #3",
            "_rlnClassNumber #4",
            "_rlnAnglePsi #5",
        ]
        for x, y in centers:
            lines.append(f"{x:.6f} {y:.6f} 1.000000 0 -999.000000")
        (autopick_dir / f"{name}_autopick.star").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        _link_extract_micrograph(parameters, name, micrographs_dir)
        df1 = _metadata_ctf_value(data, "DF1")
        df2 = _metadata_ctf_value(data, "DF2", df1)
        angast = _metadata_ctf_value(data, "ANGAST")
        ccc = _metadata_ctf_value(data, "ccc")
        cccc = _metadata_ctf_value(data, "cccc")
        coord_rows.append(f"Micrographs/{name}.mrc AutoPick/{name}_autopick.star")
        mic_rows.append(
            f"Micrographs/{name}.mrc 1 {df1:.6f} {df2:.6f} {abs(df1 - df2):.6f} "
            f"{angast:.6f} {ccc:.6f} {cccc:.6f}"
        )
        written.append(name)
        particle_count += len(centers)

    if not written:
        return []

    (autopick_dir / "autopick.star").write_text(
        "# version 50001\n\n"
        "data_coordinate_files\n\n"
        "loop_\n"
        "_rlnMicrographName #1\n"
        "_rlnMicrographCoordinates #2\n"
        + "\n".join(coord_rows)
        + "\n",
        encoding="utf-8",
    )
    (autopick_dir / "micrographs_autopick.star").write_text(
        "# version 50001\n\n"
        "data_optics\n\n"
        "loop_\n"
        "_rlnOpticsGroupName #1\n"
        "_rlnOpticsGroup #2\n"
        "_rlnMicrographOriginalPixelSize #3\n"
        "_rlnVoltage #4\n"
        "_rlnSphericalAberration #5\n"
        "_rlnAmplitudeContrast #6\n"
        "_rlnMicrographPixelSize #7\n"
        f"opticsGroup1            1     {pixel:.6f}   {voltage:.6f}     {cs:.6f}     {amplitude:.6f}     {pixel:.6f}\n"
        "\n"
        "# version 50001\n\n"
        "data_micrographs\n\n"
        "loop_\n"
        "_rlnMicrographName #1\n"
        "_rlnOpticsGroup #2\n"
        "_rlnDefocusU #3\n"
        "_rlnDefocusV #4\n"
        "_rlnCtfAstigmatism #5\n"
        "_rlnDefocusAngle #6\n"
        "_rlnCtfFigureOfMerit #7\n"
        "_rlnCtfMaxResolution #8\n"
        + "\n".join(mic_rows)
        + "\n",
        encoding="utf-8",
    )
    logger.info(
        "Wrote Relion AutoPick files for %s micrograph(s) (%s particles) from metadata",
        len(written),
        particle_count,
    )
    return written


def prepare_extract_workspace(parameters):
    """Link ancestor Relion folders and write {dataset}.micrographs. Job-root cwd."""
    os.makedirs("relion/Extract/Micrographs", exist_ok=True)
    os.makedirs("relion/Extract/tmp", exist_ok=True)
    _link_relion_subfolder_files_from_ancestors(parameters, "AutoPick")
    _link_relion_subfolder_files_from_ancestors(parameters, "Micrographs")
    block, parent = _immediate_parent_block(parameters)
    if parent and block in SPA_NATIVE_REFINE_BLOCKS:
        return _prepare_native_extract_workspace(parameters, parent)
    if _extract_reextract_source(parameters) is not None:
        for folder in ("Select", "Select3D", "Refine3D", "Class3D", "CtfRefine"):
            _link_relion_subfolder(parameters, folder)
    names = extract_micrograph_names(parameters)
    built_from_metadata = False
    if not names and _extract_reextract_source(parameters) is None:
        write_autopick_from_metadata(parameters)
        names = extract_micrograph_names(parameters)
        built_from_metadata = True
    if not names:
        if built_from_metadata:
            raise Exception(
                "Cannot find particle coordinates to extract. "
                "Picking did not write Relion AutoPick files, and the metadata pickles have no particles."
            )
        raise Exception("Cannot find micrographs to extract; run picking first")
    # Stale AutoPick stars (pre-fix hardcoded 0.84) must not feed Relion extract.
    _heal_extract_autopick_optics(parameters)
    data_set = parameters.get("data_set") or "extract"
    if not Path(f"{data_set}.micrographs_missing").is_file():
        _write_name_list(f"{data_set}.micrographs", names)
    return names


def _prepare_native_extract_workspace(parameters, parent):
    """Particle Extraction after a native refinement: its poses, and the micrographs with CTF."""
    posed = write_native_poses_star(parameters, parent)
    # Relion picking upstream already wrote the micrograph table; never write through its links
    if not Path("relion/AutoPick/micrographs_autopick.star").exists():
        write_autopick_from_metadata(parameters, posed)
    listed = set(_micrograph_names_from_star(Path("relion/AutoPick/micrographs_autopick.star")))
    names = [name for name in posed if name in listed]
    skipped = len(posed) - len(names)
    if skipped:
        logger.warning(f"Skipping {skipped:,} micrograph(s) with poses but no frame average or CTF")
    if not names:
        raise Exception(f"Cannot find the micrographs of {Path(parent).name} to extract from")
    _heal_extract_autopick_optics(parameters)
    data_set = parameters.get("data_set") or "extract"
    missing = Path(f"{data_set}.micrographs_missing")
    if missing.is_file():
        return [name for name in _read_name_list(missing) if name in listed] or names
    _write_name_list(f"{data_set}.micrographs", names)
    return names


def _extract_helical_options(parameters):
    helical_options = ""
    if parameters.get("extract_relion_helical"):
        helical_options = " --helix --helical_cut_into_segments"
        if parameters.get("extract_relion_helical_tube_outer_diameter"):
            helical_options += f" --helical_outer_diameter {parameters['extract_relion_helical_tube_outer_diameter']}"
        if parameters.get("extract_relion_helical_bimodal_angular_priors"):
            helical_options += " --helical_bimodal_angular_priors"
        if parameters.get("extract_relion_helical_nr_asu"):
            helical_options += f" --helical_nr_asu {parameters['extract_relion_helical_nr_asu']}"
        if parameters.get("extract_relion_helical_rise"):
            helical_options += f" --helical_rise {parameters['extract_relion_helical_rise']}"
    return helical_options


def _extract_box_scale(parameters):
    box = int(parameters.get("extract_box") or 0)
    if box <= 0:
        raise Exception("Set a box size before running Particle Extraction")
    extract_bin = int(parameters.get("extract_bin") or 1)
    return box * extract_bin, box


def _extract_scratch_workdir(micrograph):
    root = (os.environ.get("PYP_SCRATCH") or "").strip()
    if not root:
        return None
    return Path(root) / micrograph


def _extract_micrograph_file(micrograph, mics_star=None):
    if mics_star and Path(mics_star).is_file():
        labels, _rows, values = _read_star_loop(mics_star, ("micrographs",))
        index = _label_index(labels, "_rlnMicrographName")
        if index is not None and values and index < len(values[0]):
            path = Path(values[0][index])
            if not path.is_absolute():
                path = Path.cwd() / path
            if path.is_file():
                return path
    for cand in (
        Path("Micrographs") / f"{micrograph}.mrc",
        Path("Micrographs") / f"{micrograph}.mrcs",
        Path("relion/Micrographs") / f"{micrograph}.mrc",
        Path("relion/Micrographs") / f"{micrograph}.mrcs",
    ):
        if cand.is_file():
            return cand
    raise Exception(f"Cannot find micrograph image for {micrograph}")


_REGENERABLE_MOVIE_EXTENSIONS = (".tif", ".tiff", ".mrc", ".mrcs", ".eer")


def _regenerate_extract_micrograph(parameters, micrograph, job_root):
    """Rebuild one frame average from the raw movie and the stored frame alignments.

    Sessions and pre-processing blocks do not keep frame averages, so particles
    imported from them reach Particle Extraction without any. Only this micrograph
    is rebuilt, and only because extraction needs its pixels. The result is kept
    in this block's mrc/ and linked into relion/Micrographs/, as picking does.
    """
    from pyp.inout.image.core import get_image_dimensions, get_image_mode
    from pyp.preprocess import core as preprocess_core

    job_root = Path(job_root).resolve()
    pkl = job_root / "pkl" / f"{micrograph}.pkl"
    if not pkl.is_file():
        found = project_params.find_in_data_ancestors(
            parameters.get("data_parent"), "pkl", f"{micrograph}.pkl"
        )
        pkl = Path(found) if found else None
    raw = None
    for ext in _REGENERABLE_MOVIE_EXTENSIONS:
        candidate = job_root / "raw" / f"{micrograph}{ext}"
        if candidate.is_file():
            raw = candidate
            break
    if pkl is None or not pkl.is_file() or raw is None:
        raise Exception(
            f"Cannot find micrograph image for {micrograph}, and cannot rebuild it "
            f"(frame alignments: {'found' if pkl is not None and pkl.is_file() else 'missing'}, "
            f"raw movie: {'found' if raw is not None else 'missing or unsupported format'})"
        )

    scratch_root = (os.environ.get("PYP_SCRATCH") or "").strip() or tempfile.gettempdir()
    work = Path(scratch_root) / f"{micrograph}_average"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    cwd = Path.cwd()
    try:
        os.chdir(work)
        logger.info(f"No frame average found for {micrograph}, rebuilding it from the raw movie")
        metadata = pyp_metadata.LocalMetadata(str(pkl), is_spr=True)
        metadata.meta2PYP(path=work)
        if not Path(f"{micrograph}.xf").is_file():
            raise Exception(f"Cannot rebuild {micrograph}: no frame alignments in {pkl}")
        shutil.copy2(raw, work / raw.name)
        dims = get_image_dimensions(raw.name)
        preprocess_core.regenerate_average_quick(
            micrograph, dict(parameters), dims, [raw.name], project_dir=str(job_root),
        )
        average = work / f"{micrograph}.avg"
        if not average.is_file():
            raise Exception(f"Rebuilding the frame average for {micrograph} produced no output")

        mrc_dir = job_root / "mrc"
        mrc_dir.mkdir(exist_ok=True)
        staged = mrc_dir / f".{micrograph}.mrc.partial"
        if parameters.get("movie_depth") and get_image_mode(str(average)) != 12:
            local_run.run_shell_command(
                f"{get_imod_path()}/bin/newstack -quiet -mode 12 '{average}' '{staged}'"
            )
        else:
            shutil.copy2(average, staged)
        target = mrc_dir / f"{micrograph}.mrc"
        os.replace(staged, target)
    finally:
        os.chdir(cwd)
        shutil.rmtree(work, ignore_errors=True)

    link_dir = job_root / "relion" / "Micrographs"
    link_dir.mkdir(parents=True, exist_ok=True)
    link = link_dir / f"{micrograph}.mrc"
    if link.is_symlink() or link.exists():
        link.unlink()
    symlink_relative(target, link)
    return target


def _ensure_extract_micrograph(parameters, micrograph, mics_star):
    """Find this micrograph's frame average, rebuilding it when no ancestor kept one."""
    try:
        return _extract_micrograph_file(micrograph, mics_star)
    except Exception:
        pass
    # extract() runs from the job's relion/ folder
    job_root = Path.cwd().parent if Path.cwd().name == "relion" else Path.cwd()
    _regenerate_extract_micrograph(parameters, micrograph, job_root)
    return _extract_micrograph_file(micrograph, mics_star)


def _prepare_extract_scratch(project, scratch, micrograph, mics_dest, select_dest, parameters=None):
    """Copy the micrograph to $PYP_SCRATCH/{name} and mirror Relion relative paths."""
    if scratch.exists():
        shutil.rmtree(scratch)
    (scratch / "Micrographs").mkdir(parents=True)
    (scratch / "Extract" / "Micrographs").mkdir(parents=True)
    (scratch / "Extract" / "tmp").mkdir(parents=True)

    if parameters is not None:
        src = _ensure_extract_micrograph(parameters, micrograph, project / mics_dest)
    else:
        src = _extract_micrograph_file(micrograph, project / mics_dest)
    dest_mic = scratch / "Micrographs" / src.name
    logger.info(f"Copying {src} to local scratch")
    shutil.copy2(src, dest_mic)

    autopick = project / "AutoPick"
    if autopick.exists() and not (scratch / "AutoPick").exists():
        os.symlink(autopick.resolve(), scratch / "AutoPick")

    shutil.copy2(project / mics_dest, scratch / mics_dest)
    if select_dest:
        shutil.copy2(project / select_dest, scratch / select_dest)
    logger.info(f"Running on directory {scratch}")
    return scratch


def _copy_extract_outputs_from_scratch(project, scratch, micrograph):
    dest_dir = project / "Extract" / "Micrographs"
    dest_dir.mkdir(parents=True, exist_ok=True)
    src_dir = scratch / "Extract" / "Micrographs"
    if not src_dir.is_dir():
        return
    for src in src_dir.iterdir():
        if src.is_file() and src.name.startswith(micrograph):
            shutil.copy2(src, dest_dir / src.name)


def _assert_extract_outputs(micrograph):
    """Fail the split job if Relion did not write the per-micrograph extract products."""
    star = Path(f"Extract/Micrographs/{micrograph}_extract.star")
    assert star.is_file() and star.stat().st_size > 0, (
        f"relion_preprocess did not write {star.as_posix()}"
    )
    npart = _star_particle_count(star)
    stack = Path(f"Extract/Micrographs/{micrograph}.mrcs")
    if npart > 0:
        assert stack.is_file() and stack.stat().st_size > 0, (
            f"relion_preprocess wrote {npart} particle(s) in {star.name} but not {stack.as_posix()}"
        )


def extract(parameters, micrograph=None):
    """Run non-MPI relion_preprocess for one micrograph."""
    if micrograph is None:
        micrograph = extract_micrograph_name_from_argv()
    micrograph = _micrograph_basename(micrograph)
    if not micrograph:
        raise Exception("Particle Extraction split job requires --file <micrograph>")

    _link_relion_subfolder_files_from_ancestors(parameters, "AutoPick")
    _link_relion_subfolder_files_from_ancestors(parameters, "Micrographs")
    _heal_extract_autopick_optics(parameters)

    os.makedirs("Extract/Micrographs", exist_ok=True)
    os.makedirs("Extract/tmp", exist_ok=True)

    mics_src = _relion_existing("AutoPick", "micrographs_autopick.star")
    if not mics_src.is_file():
        raise Exception("Cannot find AutoPick/micrographs_autopick.star for Particle Extraction")
    mics_dest = Path(f"Extract/tmp/{micrograph}_mics.star")
    _filter_star_by_micrograph(mics_src, mics_dest, micrograph, filter_tables=("micrographs",))
    # Filtered copy can still carry ancestor optics if heal could not run earlier.
    _rewrite_micrograph_star_optics(mics_dest, parameters)

    helical_options = _extract_helical_options(parameters)
    preprocess = f"{get_relion_path(parameters)}/relion_preprocess"
    bg_radius = _extract_bg_radius(parameters)
    extract_size, scale = _extract_box_scale(parameters)
    part_star = f"Extract/Micrographs/{micrograph}_extract.star"
    common = (
        f"{preprocess} --part_star {part_star} --part_dir Extract --extract"
        f" --extract_size {extract_size} --scale {scale} --float16 --norm"
        f" --bg_radius {bg_radius} --white_dust -1 --black_dust -1 --invert_contrast"
        f" {helical_options}"
    )
    select_dest = None
    reextract = _extract_reextract_source(parameters)
    if reextract is not None:
        for folder in ("Select", "Select3D", "Refine3D", "Class3D", "CtfRefine"):
            _link_relion_subfolder(parameters, folder)
        rel_select = os.path.relpath(reextract, Path.cwd())
        select_dest = Path(f"Extract/tmp/{micrograph}_select.star")
        _filter_star_by_micrograph(rel_select, select_dest, micrograph)
        command = (
            f"{common} --i {mics_dest.as_posix()}"
            f" --reextract_data_star {select_dest.as_posix()}"
            f"{_extract_recenter_flags(parameters)}"
        )
    elif _extract_has_class_selection(parameters):
        raise Exception(
            "Cannot find Select/particles.star or Select/run_data.star "
            "from Class Selection for re-extract"
        )
    else:
        command = (
            f"{common} --i {mics_dest.as_posix()}"
            " --coord_list AutoPick/autopick.star"
        )

    project = Path.cwd()
    scratch = _extract_scratch_workdir(micrograph)
    if scratch is not None:
        _prepare_extract_scratch(project, scratch, micrograph, mics_dest, select_dest, parameters)
        os.chdir(scratch)
    try:
        proc = local_run.stream_shell_command(command)
        assert proc is None or getattr(proc, "returncode", 0) == 0, (
            f"relion_preprocess failed with exit code {getattr(proc, 'returncode', None)}"
        )
        _assert_extract_outputs(micrograph)
        if scratch is not None:
            _copy_extract_outputs_from_scratch(project, scratch, micrograph)
    finally:
        if scratch is not None:
            os.chdir(project)
            shutil.rmtree(scratch, ignore_errors=True)


def _extract_star_for(name):
    for path in (
        Path("relion/Extract/Micrographs") / f"{name}_extract.star",
        Path("Extract/Micrographs") / f"{name}_extract.star",
    ):
        if path.is_file():
            return path
    return Path("relion/Extract/Micrographs") / f"{name}_extract.star"


def _particles_star_dest():
    if Path("relion").is_dir() or Path("relion/Extract").exists():
        return Path("relion/Extract/particles.star")
    return Path("Extract/particles.star")


def extract_micrograph_ready(name):
    log = Path("log") / f"{name}.log"
    if not log.is_file():
        return False
    text = log.read_text(encoding="utf-8", errors="ignore")
    if "finished successfully" not in text:
        return False
    return _extract_star_for(name).is_file()


def _label_index(labels, *names):
    for name in names:
        try:
            return labels.index(name)
        except ValueError:
            continue
    return None


def _build_extract_optics_text(parameters):
    """Optics block matching Relion joinAllStarFiles (first extract or re-extract)."""
    extract_size, scale = _extract_box_scale(parameters)
    _heal_extract_autopick_optics(parameters)
    reextract = _extract_has_class_selection(parameters)
    if reextract:
        select = _find_select_particles_star(parameters)
        if select is not None:
            text = _optics_from_particle_star(
                select,
                extract_size,
                scale,
                _mic_angpix_by_optics_group(parameters),
            )
            if text:
                return text
    for rel in (
        Path("relion/AutoPick/micrographs_autopick.star"),
        Path("AutoPick/micrographs_autopick.star"),
    ):
        if rel.is_file():
            text = _optics_from_micrographs_star(rel, extract_size, scale, parameters)
            if text:
                return text
    raise Exception("Cannot build Extract optics; missing AutoPick/micrographs_autopick.star")


def _required_star_optics_value(row, index, label, path):
    if index is None or index >= len(row):
        raise Exception(f"Cannot build Extract optics from {path}: missing {label}")
    raw = row[index]
    try:
        number = float(raw)
    except (TypeError, ValueError) as exc:
        raise Exception(
            f"Cannot build Extract optics from {path}: invalid {label} ({raw!r})"
        ) from exc
    if number <= 0:
        raise Exception(
            f"Cannot build Extract optics from {path}: invalid {label} ({raw!r})"
        )
    return raw if isinstance(raw, str) else f"{number:.6f}"


def _optics_from_micrographs_star(path, extract_size, scale, parameters=None):
    labels, _rows, values = _read_star_loop(path, ("optics",))
    if not values:
        return ""
    name_i = _label_index(labels, "_rlnOpticsGroupName")
    group_i = _label_index(labels, "_rlnOpticsGroup")
    orig_i = _label_index(labels, "_rlnMicrographOriginalPixelSize")
    volt_i = _label_index(labels, "_rlnVoltage")
    cs_i = _label_index(labels, "_rlnSphericalAberration")
    ac_i = _label_index(labels, "_rlnAmplitudeContrast")
    pix_i = _label_index(labels, "_rlnMicrographPixelSize", "_rlnImagePixelSize")
    scope = _try_scope_optics(parameters) if parameters else None
    lines = [
        "# version 50001",
        "",
        "data_optics",
        "",
        "loop_ ",
        "_rlnOpticsGroupName #1 ",
        "_rlnOpticsGroup #2 ",
        "_rlnMicrographOriginalPixelSize #3 ",
        "_rlnVoltage #4 ",
        "_rlnSphericalAberration #5 ",
        "_rlnAmplitudeContrast #6 ",
        "_rlnImagePixelSize #7 ",
        "_rlnImageSize #8 ",
        "_rlnImageDimensionality #9 ",
        "_rlnCtfDataAreCtfPremultiplied #10 ",
    ]
    for row in values:
        if scope is not None:
            mic_angpix, voltage, cs, ac = scope
            orig = f"{mic_angpix:.6f}"
            volt_s = f"{voltage:.6f}"
            cs_s = f"{cs:.6f}"
            ac_s = f"{ac:.6f}"
        else:
            mic_angpix = float(
                _required_star_optics_value(
                    row, pix_i, "_rlnMicrographPixelSize/_rlnImagePixelSize", path
                )
            )
            if orig_i is not None and orig_i < len(row):
                orig = _required_star_optics_value(
                    row, orig_i, "_rlnMicrographOriginalPixelSize", path
                )
            else:
                orig = f"{mic_angpix:.6f}"
            volt_s = _required_star_optics_value(row, volt_i, "_rlnVoltage", path)
            cs_s = _required_star_optics_value(row, cs_i, "_rlnSphericalAberration", path)
            ac_s = _required_star_optics_value(row, ac_i, "_rlnAmplitudeContrast", path)
        image_angpix = mic_angpix * (float(extract_size) / float(scale)) if scale else mic_angpix
        lines.append(
            " ".join(
                [
                    row[name_i] if name_i is not None and name_i < len(row) else "opticsGroup1",
                    row[group_i] if group_i is not None and group_i < len(row) else "1",
                    orig,
                    volt_s,
                    cs_s,
                    ac_s,
                    f"{image_angpix:.6f}",
                    str(int(scale)),
                    "2",
                    "0",
                ]
            )
        )
    lines.append("")
    return chr(10).join(lines) + chr(10)


def _mic_angpix_by_optics_group(parameters=None):
    """Micrograph angstrom/pixel keyed by optics group number and name."""
    scope = _try_scope_optics(parameters) if parameters else None
    scope_pixel = scope[0] if scope is not None else None
    for rel in (
        Path("relion/AutoPick/micrographs_autopick.star"),
        Path("AutoPick/micrographs_autopick.star"),
    ):
        if not rel.is_file():
            continue
        labels, _rows, values = _read_star_loop(rel, ("optics",))
        pix_i = _label_index(labels, "_rlnMicrographPixelSize", "_rlnImagePixelSize")
        if pix_i is None and scope_pixel is None:
            continue
        group_i = _label_index(labels, "_rlnOpticsGroup")
        name_i = _label_index(labels, "_rlnOpticsGroupName")
        by_group = {}
        for row in values:
            if scope_pixel is not None:
                pix = scope_pixel
            else:
                if pix_i is None or pix_i >= len(row):
                    continue
                try:
                    pix = float(row[pix_i])
                except (TypeError, ValueError):
                    continue
            if group_i is not None and group_i < len(row):
                by_group[row[group_i]] = pix
            if name_i is not None and name_i < len(row):
                by_group[row[name_i]] = pix
        if by_group:
            return by_group
    return {}

def _optics_from_particle_star(path, extract_size, scale, mic_angpix_by_group=None):
    """Re-extract: keep particle-star optics groups, update pixel size and box."""
    labels, _rows, values = _read_star_loop(path, ("optics",))
    if not values:
        return ""
    group_i = _label_index(labels, "_rlnOpticsGroup")
    name_i = _label_index(labels, "_rlnOpticsGroupName")
    mic_pix_i = _label_index(labels, "_rlnMicrographPixelSize")
    image_pix_i = _label_index(labels, "_rlnImagePixelSize")
    dim_i = _label_index(labels, "_rlnImageDimensionality")
    out_labels = list(labels)
    for extra in (
        "_rlnImagePixelSize",
        "_rlnImageSize",
        "_rlnImageDimensionality",
        "_rlnCtfDataAreCtfPremultiplied",
    ):
        if extra not in out_labels:
            out_labels.append(extra)
    drop = {"_rlnParticleSelectionType", "_rlnMicrographPixelSize"}
    out_labels = [label for label in out_labels if label not in drop]
    lines = [
        "# version 50001",
        "",
        "data_optics",
        "",
        "loop_ ",
    ]
    for i, label in enumerate(out_labels, 1):
        lines.append(f"{label} #{i} ")
    mic_angpix_by_group = mic_angpix_by_group or {}
    for row in values:
        mapped = {labels[i]: row[i] for i in range(min(len(labels), len(row)))}
        mic_angpix = None
        if group_i is not None and group_i < len(row):
            mic_angpix = mic_angpix_by_group.get(row[group_i])
        if mic_angpix is None and name_i is not None and name_i < len(row):
            mic_angpix = mic_angpix_by_group.get(row[name_i])
        if mic_angpix is None and mic_pix_i is not None and mic_pix_i < len(row):
            try:
                mic_angpix = float(row[mic_pix_i])
            except (TypeError, ValueError):
                mic_angpix = None
        if mic_angpix is not None and scale:
            mapped["_rlnImagePixelSize"] = f"{mic_angpix * (float(extract_size) / float(scale)):.6f}"
        elif image_pix_i is not None and image_pix_i < len(row):
            # already the extracted pixel size; do not multiply again
            mapped["_rlnImagePixelSize"] = row[image_pix_i]
        mapped["_rlnImageSize"] = str(int(scale))
        if dim_i is not None and dim_i < len(row):
            mapped["_rlnImageDimensionality"] = row[dim_i]
        else:
            mapped["_rlnImageDimensionality"] = mapped.get("_rlnImageDimensionality") or "2"
        mapped["_rlnCtfDataAreCtfPremultiplied"] = "0"
        lines.append(" ".join(mapped.get(label, "0") for label in out_labels))
    lines.append("")
    return "\n".join(lines) + "\n"


def _particle_loop_from_extract_star(path):
    labels, rows, _values = _read_star_loop(path, _EXTRACT_PARTICLE_TABLES)
    drop_index = _label_index(labels, "_rlnParticleSelectionType")
    if drop_index is None:
        return labels, rows
    new_labels = [label for i, label in enumerate(labels) if i != drop_index]
    new_rows = []
    for row in rows:
        parts = row.split()
        if drop_index < len(parts):
            del parts[drop_index]
            new_rows.append(" ".join(parts) + "\n")
        else:
            new_rows.append(row)
    return new_labels, new_rows


def write_combined_particles_star(parameters, names, dest=None):
    """Write Extract/particles.star in the given micrograph order (Relion join order)."""
    dest = Path(dest) if dest is not None else _particles_star_dest()
    dest.parent.mkdir(parents=True, exist_ok=True)
    optics = _build_extract_optics_text(parameters)
    tmp = dest.with_name(dest.name + ".tmp")
    count = 0
    with open(tmp, "w", encoding="utf-8") as out:
        out.write(optics)
        if not optics.endswith("\n"):
            out.write("\n")
        written_header = False
        for name in names:
            star = _extract_star_for(name)
            if not star.is_file():
                continue
            labels, rows = _particle_loop_from_extract_star(star)
            if not written_header:
                out.write("\n# version 50001\n\ndata_particles\n\nloop_ \n")
                for i, label in enumerate(labels, 1):
                    out.write(f"{label} #{i} \n")
                written_header = True
            elif labels:
                pass
            for row in rows:
                out.write(row if row.endswith("\n") else row + "\n")
                count += 1
        out.write("\n")
    tmp.replace(dest)
    return count


def append_extract_stars(parameters, names, dest=None):
    """Append newly finished _extract.star files to particles.star (live merge)."""
    dest = Path(dest) if dest is not None else _particles_star_dest()
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.is_file() and dest.stat().st_size > 0
    if not existing:
        return write_combined_particles_star(parameters, names, dest=dest)
    count = 0
    with open(dest, "a", encoding="utf-8") as out:
        for name in names:
            star = _extract_star_for(name)
            if not star.is_file():
                continue
            _labels, rows = _particle_loop_from_extract_star(star)
            for row in rows:
                out.write(row if row.endswith("\n") else row + "\n")
                count += 1
        out.flush()
    return count


def live_merge_extract(parameters, interval=10, timeout=None, sleep=time.sleep):
    """Poll for per-micrograph extract stars and write particles.star.

    Returns None when every micrograph is merged, or the remaining names when
    the caller should retry failed split jobs.
    """
    data_set = parameters.get("data_set") or "extract"
    names = _read_name_list(f"{data_set}.micrographs") or extract_micrograph_names(parameters)
    if not names:
        raise Exception("Cannot find micrographs to merge")
    sidecar = Path(f"{data_set}.extract_merged")
    merged = set(_read_name_list(sidecar))
    dest = _particles_star_dest()
    if dest.is_file():
        merged.update(_micrograph_names_from_star(dest, tables=("particles", "images")))
    pending = [name for name in names if name not in merged]

    if timeout is None:
        try:
            from pyp.system import slurm

            timeout = slurm.get_total_seconds(str(parameters.get("slurm_merge_walltime") or "1-00:00:00")) - 10 * 60
        except Exception:
            timeout = 50 * 60
        timeout = max(int(timeout), 30)
    else:
        timeout = max(int(timeout), 0)
    start = time.time()

    while True:
        newly = [name for name in pending if extract_micrograph_ready(name)]
        if newly:
            if dest.is_file() and dest.stat().st_size > 0 and merged:
                append_extract_stars(parameters, newly, dest=dest)
            else:
                write_combined_particles_star(parameters, newly, dest=dest)
            merged.update(newly)
            _write_name_list(sidecar, [name for name in names if name in merged])
            pending = [name for name in names if name not in merged]
            logger.info("Extract merge: %s / %s micrograph(s)", len(merged), len(names))
        if not pending:
            write_combined_particles_star(parameters, names, dest=dest)
            if sidecar.exists():
                sidecar.unlink()
            from pyp.inout.image.extract_gallery import write_spa_extract_gallery
            retry_flag = Path(f"{data_set}.retries")
            write_spa_extract_gallery(keep_existing=retry_flag.is_file())
            return None
        if time.time() - start >= timeout:
            return pending
        sleep(interval)

# class2d
#########

def _class2d_has_class_selection(parameters):
    """True when this Class2D block is parented directly on Class Selection."""
    parent = project_params.primary_data_parent(parameters.get("data_parent"))
    if not parent:
        return False
    parent_params = project_params.load_parameters(parent)
    block = ""
    if parent_params and parent_params != 0:
        block = parent_params.get("micromon_block") or ""
    if block in ("sp-class-selection", "spr_class_select"):
        return True
    return Path(parent).name.startswith("sp-class-selection-")


def _class2d_input_particles(parameters):
    """Particle STAR for Class2D, relative to the relion/ working directory.

    After Class Selection, classify the selected subset using particle stacks
    already extracted by Particle Extraction. Otherwise reuse Extract/particles.star.
    Class2D never runs relion_preprocess_mpi.
    """
    if _class2d_has_class_selection(parameters):
        extract_dir = Path("Extract")
        if not extract_dir.exists():
            raise Exception(
                "Cannot find extracted particle stacks from the parent 2D Classification block. "
                "Run that block before Class Selection, then re-run this 2D Classification."
            )
        particles_file = _spa_particles_arg(parameters)
        count = _star_particle_count(Path(particles_file))
        logger.info(
            "Class2D using %s selected particles from Class Selection (%s)",
            f"{count:,}",
            particles_file,
        )
        return particles_file

    extract_star = Path("Extract/particles.star")
    if extract_star.is_file() and _star_particle_count(extract_star) > 0:
        logger.info("Class2D reusing extracted particles from %s", extract_star)
        return "Extract/particles.star"

    raise Exception(
        "Cannot find Extract/particles.star. Run Particle Extraction first."
    )


def class2d_nr_split(parameters):
    """Number of VDAM particle splits. Always 1 unless optimizer is vdam."""
    if parameters.get("relion_classify_optimize_optimizer") != "vdam":
        return 1
    try:
        n = int(parameters.get("relion_classify_optimize_nr_split") or 1)
    except (TypeError, ValueError):
        return 1
    return max(1, min(n, 16))


def class2d_split_particles_star(split_index):
    """Relion writes Select/particles_split00001.star (5-digit) or particles_split1.star."""
    candidates = [
        Path(f"Select/particles_split{split_index}.star"),
        Path(f"Select/particles_split{int(split_index):05d}.star"),
    ]
    for path in candidates:
        if path.is_file():
            return str(path)
    matches = sorted(glob.glob("Select/particles_split*.star"))
    if 1 <= int(split_index) <= len(matches):
        return matches[int(split_index) - 1]
    raise Exception(
        f"Cannot find Select/particles_split{split_index}.star; particle split failed"
    )


def class2d_split_index_from_argv():
    """Parse --file split{N} or SLURM_ARRAY_TASK_ID into a 1-based split index."""
    for i, arg in enumerate(sys.argv):
        if arg in ("--file", "-file") and i + 1 < len(sys.argv):
            match = re.search(r"split(\d+)", sys.argv[i + 1])
            if match:
                return int(match.group(1))
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    if task:
        try:
            return int(task)
        except (TypeError, ValueError):
            pass
    return None


def prepare_class2d_workspace(parameters):
    """Link ancestor Extract/AutoPick/Micrographs and local mrc averages. Job-root cwd.

    Run this once from the Class2D launch job before submitting the split array.
    """
    os.makedirs("relion/Class2D", exist_ok=True)
    data_set = parameters.get("data_set")
    films_file = "{}.films".format(data_set)
    if not os.path.exists(films_file):
        raise Exception(f"No .films file found in {os.getcwd()}")
    imagelist = [line.strip() for line in open(films_file, "r") if line.strip()]

    parent_root = project_params.primary_data_parent(parameters.get("data_parent"))
    if parent_root:
        project_params.heal_mrc_averages_from_ancestors(
            parameters.get("data_parent"), imagelist, root=parent_root
        )
    project_params.heal_mrc_averages_from_ancestors(
        parameters.get("data_parent"), imagelist
    )
    readable_mrcs = [
        name for name in imagelist
        if project_params.find_in_data_ancestors(
            parameters.get("data_parent"), "mrc", f"{name}.mrc"
        )
    ]
    if not readable_mrcs:
        raise Exception(
            "Cannot find micrographs; frame averages must be saved during pre-processing!"
        )

    micrographs_dir = ensure_real_directory("relion/Micrographs")
    autopick_dir = ensure_real_directory("relion/AutoPick")
    _link_relion_subfolder_files_from_ancestors(parameters, "AutoPick")
    _link_relion_subfolder_files_from_ancestors(parameters, "Micrographs")
    _link_relion_subfolder(parameters, "Extract")
    for name in imagelist:
        src = project_params.find_in_data_ancestors(
            parameters.get("data_parent"), "mrc", f"{name}.mrc"
        )
        dest = Path(micrographs_dir) / f"{name}.mrc"
        if dest.is_symlink() or dest.exists():
            continue
        if src:
            try:
                symlink_relative(str(Path(src).resolve()), str(dest))
            except FileExistsError:
                pass

    if not (Path("relion/Extract") / "particles.star").exists() and not (
        (Path(autopick_dir) / "micrographs_autopick.star").exists()
        and (Path(autopick_dir) / "autopick.star").exists()
    ):
        merge(imagelist, parameters)
    return imagelist


def split_class2d_particles(parameters):
    """Split the Class2D input star with relion_star_handler --split. Job-root cwd."""
    n = class2d_nr_split(parameters)
    if n <= 1:
        return n
    prepare_class2d_workspace(parameters)
    _link_relion_subfolder(parameters, "Select")
    select = _own_relion_subfolder("relion/Select")
    # relion_star_handler opens these names for writing; never through a link.
    for link in select.glob("particles_split*.star"):
        if link.is_symlink():
            link.unlink()
    cwd = os.getcwd()
    os.chdir("relion")
    try:
        particles_file = _class2d_input_particles(parameters)
        command = (
            f"{get_relion_path(parameters)}/relion_star_handler --i {particles_file}"
            f" --o Select/particles.star --split --nr_split {n}"
            " --pipeline_control Select/"
        )
        local_run.stream_shell_command(command)
    finally:
        os.chdir(cwd)
    return n


def missing_class2d_splits(parameters):
    """1-based split indexes that did not finish successfully."""
    n = class2d_nr_split(parameters)
    missing = []
    for k in range(1, n + 1):
        log = Path("log") / f"split{k}.log"
        ok_log = log.is_file() and "finished successfully" in log.read_text(
            encoding="utf-8", errors="ignore"
        )
        opts = sorted(glob.glob(f"relion/Class2D/split{k}/run_it*_optimiser.star"))
        if not ok_log or not opts:
            missing.append(k)
    return missing


def write_class2d_splits_manifest(parameters):
    n = class2d_nr_split(parameters)
    dest = Path("relion/Class2D/splits.txt")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("".join(f"{k}\n" for k in range(1, n + 1)), encoding="utf-8")


def upstream_class2d_split_count(parameters):
    """How many Class2D splits the parent 2D block produced."""
    local = Path("relion/Class2D/splits.txt")
    candidates = [local] if local.is_file() else []
    candidates.extend(
        Path(path)
        for path in project_params.glob_in_data_ancestors(
            parameters.get("data_parent"), "relion/Class2D/splits.txt"
        )
    )
    for path in candidates:
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if lines:
            return len(lines)
    parent = project_params.primary_data_parent(parameters.get("data_parent"))
    if parent:
        parent_params = project_params.load_parameters(parent)
        if parent_params and parent_params != 0:
            return class2d_nr_split(parent_params)
    return 1


def combine_selected_split_particles(parameters, split_count):
    """Filter each split's data.star, then relion_star_handler --combine (D17 JoinStar)."""
    _link_relion_subfolder(parameters, "Class2D")
    os.makedirs("relion/Select", exist_ok=True)
    os.makedirs("relion/JoinStar", exist_ok=True)
    cwd = os.getcwd()
    os.chdir("relion")
    try:
        inputs = []
        for k in range(1, split_count + 1):
            selected_file = Path(f"Select/selected_classes_split{k}.txt")
            if not selected_file.is_file():
                selected_file = Path("Select/selected_classes.txt")
            selected = []
            if selected_file.is_file():
                for line in selected_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                    token = line.strip()
                    if token.isdigit():
                        selected.append(int(token))
            data_stars = sorted(glob.glob(f"Class2D/split{k}/run_it*_data.star"))
            if not data_stars:
                raise Exception(f"Cannot find Class2D/split{k}/run_it*_data.star")
            dest = Path(f"Select/split{k}/particles.star")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if selected:
                _filter_star_by_class_numbers(data_stars[-1], dest, selected)
            else:
                dest.write_text("", encoding="utf-8")
            if dest.is_file() and _star_particle_count(dest) > 0:
                inputs.append(str(dest))
        if not inputs:
            raise Exception("No particles selected from any Class2D split")
        quoted = " ".join(inputs)
        command = (
            f"{get_relion_path(parameters)}/relion_star_handler --combine"
            f' --i " {quoted} " --check_duplicates rlnImageName'
            " --o JoinStar/join_particles.star --pipeline_control JoinStar/"
        )
        local_run.stream_shell_command(command)
        join = Path("JoinStar/join_particles.star")
        select = Path("Select/particles.star")
        if join.is_file():
            if select.exists() or select.is_symlink():
                select.unlink()
            select.symlink_to(os.path.relpath(join, select.parent))
    finally:
        os.chdir(cwd)


RELION_CONTINUE_ARG = "relion_continue_fn_cont"
_CONTINUE_OPTIMISER = re.compile(r"^run_it(\d+)_optimiser\.star$")
_CONTINUE_LATER = re.compile(r"^run_it(\d+)_")
_CONTINUE_SIBLINGS = ("_data.star", "_model.star", "_sampling.star")
_CONTINUE_SKIP = object()
_CONTINUE_INPUT_FLAG = re.compile(
    r"\s--(?:i|ref|ios)\s+(?:\"[^\"]*\"|'[^']*'|\S+)"
)


def relion_continue_requested(parameters):
    """True when Continue from here names a file."""
    if not parameters:
        return False
    raw = parameters.get(RELION_CONTINUE_ARG)
    return raw is not None and str(raw).strip() != ""


def require_tomo_launch_reference(parameters, what):
    """Resolve the reference at launch, so a missing one fails here and not on the worker.

    Continue from here needs no reference: returns None.
    """
    if relion_continue_requested(parameters):
        return None
    reference = _relion_reference_map(parameters)
    if not reference or not Path(project_params.resolve_path(reference)).exists():
        shown = f" ({reference} not found)" if reference else ""
        raise FileNotFoundError(
            f"No reference map for {what}{shown}: choose a Reference map on the I/O tab, "
            "or run this block from a Relion 3D initial reference, refinement or 3D classification"
        )
    return reference


def _relion_directory():
    """Directory that holds Class2D / Refine3D / Class3D / InitialModel."""
    cwd = Path.cwd()
    if cwd.name == "relion":
        return cwd.resolve()
    nested = cwd / "relion"
    if nested.is_dir():
        return nested.resolve()
    return cwd.resolve()


def _relion_scalar_values(path, block):
    """Read scalar records from one explicitly named STAR block."""
    values = {}
    in_block = False
    with open(path) as stream:
        for line in stream:
            parts = shlex.split(line, comments=True)
            if not parts:
                continue
            if parts[0].startswith("data_"):
                if in_block:
                    break
                in_block = parts[0] == block
            elif in_block and len(parts) == 2 and parts[0].startswith("_"):
                values[parts[0]] = parts[1]
    return values



def _validate_tomo_relion_continue_members(optimiser, relion_root):
    """Check the actual paths RELION reads, relative to its working directory."""
    values = _relion_scalar_values(optimiser, "data_optimiser_general")
    split = values.get("_rlnDoSplitRandomHalves")
    if split not in ("0", "1"):
        raise ValueError(f"Missing or invalid split-half state in {optimiser}")
    labels = [
        "_rlnExperimentalDataStarFile",
        "_rlnOrientSamplingStarFile",
        "_rlnModelStarFile",
    ]
    if split == "1":
        labels.append("_rlnModelStarFile2")
    for label in ("_rlnTomoTomogramsFile", "_rlnTomoTrajectoriesFile"):
        if values.get(label) not in (None, "", "None"):
            labels.append(label)
    for label in labels:
        stored = values.get(label)
        if stored in (None, "", "None"):
            raise ValueError(f"Continue from here is missing {label}: {optimiser}")
        member = Path(stored)
        if not member.is_absolute():
            member = relion_root / member
        if not member.is_file() or member.stat().st_size <= 0:
            raise ValueError(
                f"Continue from here requires nonempty {label}: {member}"
            )



def validate_relion_continue(raw, relion_root=None, tomo=False):
    """Return a finished iteration's optimiser inside this block's relion directory."""
    text = str(raw).strip()
    path = Path(text)
    if not path.is_absolute():
        path = Path.cwd() / path
    try:
        resolved = path.resolve()
    except OSError as exc:
        raise ValueError(f"Cannot resolve Continue from here: {raw}") from exc

    root = Path(relion_root).resolve() if relion_root is not None else _relion_directory()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            "Continue from here must be a STAR file inside this block's relion "
            f"directory ({root}): {raw}"
        ) from exc

    match = _CONTINUE_OPTIMISER.match(resolved.name)
    if match is None:
        raise ValueError(
            "Continue from here must be a run_itNNN_optimiser.star file from a "
            f"finished iteration: {resolved.name}"
        )
    if tomo:
        if not resolved.is_file() or resolved.stat().st_size <= 0:
            raise ValueError(f"Requested optimiser is missing or empty: {resolved}")
        _validate_tomo_relion_continue_members(resolved, root)
        return resolved
    iteration = int(match.group(1))
    stem = resolved.name[: -len("_optimiser.star")]
    for suffix in _CONTINUE_SIBLINGS:
        sibling = resolved.parent / f"{stem}{suffix}"
        if not sibling.is_file() or sibling.stat().st_size <= 0:
            raise ValueError(
                f"Iteration {iteration} did not finish; {sibling.name} is missing or empty"
            )
    return resolved


def drop_later_relion_iterations(optimiser):
    """Delete run_itMMM_* with MMM greater than the chosen iteration, in that folder only."""
    match = _CONTINUE_OPTIMISER.match(Path(optimiser).name)
    if match is None:
        return
    chosen = int(match.group(1))
    folder = Path(optimiser).parent
    removed = []
    for child in list(folder.iterdir()):
        later = _CONTINUE_LATER.match(child.name)
        if later is None or int(later.group(1)) <= chosen:
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
        removed.append(child.name)
    if removed:
        logger.info(
            "Continue from here: removed later iteration files in %s: %s",
            folder,
            ", ".join(sorted(removed)),
        )


def prepare_relion_continue(parameters, out_dir, prune=True):
    """Validate Continue from here for one Relion output folder.

    Returns the optimiser when this folder should resume, None when the field
    is empty, or ``_CONTINUE_SKIP`` when a Class2D sibling split owns the file.
    """
    if not relion_continue_requested(parameters):
        return None
    is_tomo = (
        parameters.get("data_mode") == "tomo"
        or (parameters.get("micromon_block") or "").startswith("tomo")
    )
    optimiser = validate_relion_continue(
        parameters.get(RELION_CONTINUE_ARG), tomo=is_tomo
    )
    out = Path(out_dir).resolve()
    if optimiser.parent.resolve() == out:
        if is_tomo:
            refinement_state.owned_directory(out_dir)
        is_tomo_initial_model = (
            is_tomo
            and out.parts[-2:] == ("InitialModel", "job001")
        )
        if is_tomo_initial_model:
            initial_model.validate_continue(
                optimiser,
                initial_model.effective_symmetry(
                    _tomo_initial_model_settings(parameters)
                ),
            )
        if is_tomo and out.parent.name == "Class3D":
            _tomo_class3d_correction_options(parameters, optimiser)
            _validate_tomo_class3d_continue(optimiser, parameters)
        if is_tomo and out.parent.name == "Refine3D":
            _validate_tomo_refine_continue(optimiser, parameters)
        if prune:
            drop_later_relion_iterations(optimiser)
        return optimiser
    if out.name.startswith("split") and optimiser.parent.name.startswith("split"):
        try:
            optimiser.relative_to(out.parent)
        except ValueError as exc:
            raise ValueError(
                f"Continue from here must be inside {out.parent}: {optimiser}"
            ) from exc
        logger.info("Continue from here is %s; leaving %s unchanged", optimiser, out_dir)
        return _CONTINUE_SKIP
    raise ValueError(
        f"Continue from here must be in {out}, not {optimiser.parent}"
    )


def _validate_tomo_refine_continue(optimiser, parameters, request=None):
    """Reconcile checkpoint-only settings before any checkpoint pruning."""
    values = _relion_scalar_values(optimiser, "data_optimiser_general")
    iteration = _required_relion_integer(values, "_rlnCurrentIteration", optimiser, minimum=0)
    if iteration != int(_CONTINUE_OPTIMISER.match(Path(optimiser).name).group(1)):
        raise ValueError("Refine3D checkpoint iteration disagrees with its filename")
    for label in ("_rlnDoAutoRefine", "_rlnDoSplitRandomHalves"):
        if values.get(label) != "1":
            raise ValueError(f"Refine3D requires checkpoint {label}=1: {optimiser}")
    sampling = _tomo_class3d_member(
        values, "_rlnOrientSamplingStarFile", _relion_directory(), optimiser
    )
    model = _tomo_class3d_member(values, "_rlnModelStarFile", _relion_directory(), optimiser)
    if _required_relion_integer(_relion_scalar_values(model, "data_model_general"),
                                "_rlnNrClasses", model) != 1:
        raise ValueError("Refine3D Continue requires a single-class checkpoint")
    saved = _relion_scalar_values(sampling, "data_sampling_general").get("_rlnSymmetryGroup")
    if not saved or saved.casefold() != str(_relion_symmetry(parameters)).strip().casefold():
        raise ValueError("Refine3D checkpoint symmetry differs from the request; "
                         "create a fresh Refine3D block to change symmetry")
    zero = str(int(bool(parameters.get("relion_refine_general_zero_mask", True))))
    if values.get("_rlnDoZeroMask") != zero:
        raise ValueError("Refine3D Continue cannot change zero masking; create a fresh Refine3D block")
    flatten = values.get("_rlnDoSolventFlattening")
    if flatten not in ("0", "1"):
        raise ValueError(f"Missing checkpoint solvent-flattening state: {optimiser}")
    if flatten == "1" and not parameters.get("relion_refine_general_flatten_solvent", True):
        raise ValueError("Refine3D Continue cannot disable solvent flattening; "
                         "create a fresh Refine3D block")
    receipt = refinement_state.validate_checkpoint(Path(optimiser).parent, optimiser)
    if request is not None:
        _tomo_refine_geometry({key: entry["path"] for key, entry in receipt["members"].items()
                               if key in ("_rlnTomoTomogramsFile", "_rlnTomoTrajectoriesFile")}, request)
    return iteration


def _required_relion_integer(values, label, source, minimum=1):
    """Read a required positive integer from an explicitly named STAR block."""
    raw = values.get(label)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError(f"Missing or invalid {label} in {source}") from None
    if value < minimum:
        raise ValueError(f"Missing or invalid {label} in {source}")
    return value


def _tomo_class3d_member(optimiser_values, label, relion_root, optimiser):
    stored = optimiser_values.get(label)
    if stored in (None, "", "None"):
        raise ValueError(f"Continue from here is missing {label}: {optimiser}")
    member = Path(stored)
    if not member.is_absolute():
        member = relion_root / member
    if not member.is_file() or member.stat().st_size <= 0:
        raise ValueError(f"Continue from here requires nonempty {label}: {member}")
    return member


def _validate_tomo_class3d_continue(optimiser, parameters):
    """Reject Class3D continuation requests that native RELION would ignore."""
    match = _CONTINUE_OPTIMISER.match(Path(optimiser).name)
    if match is None:
        raise ValueError(f"Invalid Class3D checkpoint filename: {optimiser}")
    filename_iteration = int(match.group(1))
    optimiser_values = _relion_scalar_values(optimiser, "data_optimiser_general")
    saved_iteration = _required_relion_integer(
        optimiser_values, "_rlnCurrentIteration", optimiser, minimum=0
    )
    if saved_iteration != filename_iteration:
        raise ValueError(
            f"Class3D checkpoint iteration mismatch: filename is {filename_iteration}, "
            f"but {optimiser} stores {saved_iteration}"
        )
    target_iteration = _first_positive_param(parameters, RELION_ITER_KEYS, 25, cast=int)
    if target_iteration <= saved_iteration:
        raise ValueError(
            f"Class3D continuation target iteration {target_iteration} must be greater "
            f"than checkpoint iteration {saved_iteration}"
        )

    # Match command construction: GUI aliases/defaults, then clamp K below one.
    requested_classes = _relion_class_count(parameters, default=1)
    if requested_classes < 1:
        requested_classes = 1
    relion_root = _relion_directory()
    model_path = _tomo_class3d_member(
        optimiser_values, "_rlnModelStarFile", relion_root, optimiser
    )
    sampling_path = _tomo_class3d_member(
        optimiser_values, "_rlnOrientSamplingStarFile", relion_root, optimiser
    )
    model_values = _relion_scalar_values(model_path, "data_model_general")
    saved_classes = _required_relion_integer(model_values, "_rlnNrClasses", model_path)
    if requested_classes != saved_classes:
        raise ValueError(
            f"Class3D continuation K mismatch: requested {requested_classes}, "
            f"checkpoint has {saved_classes}"
        )
    sampling_values = _relion_scalar_values(sampling_path, "data_sampling_general")
    saved_symmetry = sampling_values.get("_rlnSymmetryGroup")
    requested_symmetry = str(_relion_symmetry(parameters)).strip()
    if not saved_symmetry or not requested_symmetry:
        raise ValueError(f"Missing or invalid Class3D symmetry in {sampling_path}")
    if saved_symmetry.strip().casefold() != requested_symmetry.casefold():
        raise ValueError(
            f"Class3D continuation symmetry mismatch: requested {requested_symmetry}, "
            f"checkpoint has {saved_symmetry.strip()}"
        )
    return saved_iteration


def with_relion_continue(command, optimiser):
    """Add --continue and drop --i, --ref, and --ios. Unchanged when not resuming."""
    if optimiser is None or optimiser is _CONTINUE_SKIP:
        return command
    command = _CONTINUE_INPUT_FLAG.sub("", command)
    relpath = _relion_cli_relpath(optimiser)
    if any(ch.isspace() for ch in relpath):
        relpath = '"' + relpath.replace('"', '\\"') + '"'
    insertion = f" --continue {relpath}"
    marker = " --pipeline_control "
    if marker in command:
        command = command.replace(marker, insertion + marker, 1)
    else:
        command = command.rstrip() + insertion
    logger.info("Continue from here: %s", relpath)
    return command


def classify(parameters, split_index=None):
    """Run Relion 2D classification."""

    os.chdir("relion")

    if split_index:
        out_dir = f"Class2D/split{split_index}"
        classes_prefix = f"split{split_index}_"
    else:
        out_dir = "Class2D"
        classes_prefix = ""

    continuing = prepare_relion_continue(parameters, out_dir)
    if continuing is _CONTINUE_SKIP:
        return

    if continuing is None:
        if split_index:
            particles_file = class2d_split_particles_star(split_index)
        else:
            particles_file = _class2d_input_particles(parameters)

    # allow_coarser         No 
    # ctf_intact_first_peak        Yes 
    # do_bimodal_psi        Yes 
    #  do_center         No 
    # do_combine_thru_disc         No 
    # do_ctf_correction        Yes 
    #      do_em        Yes 
    #    do_grad         No 
    #   do_helix        Yes 
    # do_parallel_discio        Yes 
    # do_preread_images         No 
    #   do_queue         No 
    # do_restrict_xoff        Yes 
    # do_zero_mask        Yes 
    # dont_skip_align        Yes 
    #    fn_cont         "" 
    #     fn_img $$mybatch
    #    gpu_ids    0:1:2:3 
    # helical_rise       4.75 
    # helical_tube_outer_diameter        200 
    # highres_limit         -1 
    # min_dedicated         24 
    # nr_classes        100 
    # nr_iter_em         25 
    # nr_iter_grad        200 
    #     nr_mpi          5 
    #    nr_pool         30 
    # nr_threads          6 
    # offset_range          6 
    # offset_step          1 
    # other_args         "" 
    # particle_diameter        600 
    # psi_sampling          2 
    #  range_psi          6 
    # scratch_dir       /ssd 
    #  tau_fudge          2 
    #    use_gpu        Yes 

    """
    ====== CTF =====
                        --ctf (false) : Perform CTF correction?
        --ctf_intact_first_peak (false) : Ignore CTFs until their first peak?
    ====== Optimization =====
                                --K (1) : Number of references to be refined
                    --tau2_fudge (-1) : Regularisation parameter (values higher than 1 give more weight to the data)
    ======= Optimization ======
                     --grad (false) : Perform gradient based optimisation (instead of default expectation-maximization)
                            --iter (-1) : Maximum number of iterations to perform
            --particle_diameter (-1) : Diameter of the circular mask that will be applied to the experimental images (in Angstroms)
                    --zero_mask (false) : Mask surrounding background in particles to zero (by default the solvent area is filled with random noise)
            --strict_lowres_exp (-1) : Low resolution limit (in Angstrom) to restrict probability calculations in the expectation step
            --center_classes (false) : Re-center classes based on their center-of-mass?
    ====== Sampling =====
                --skip_align (false) : Skip orientational assignment (only classify)?
                    --psi_step (-1) : Sampling rate (before oversampling) for the in-plane angle (default=10deg for 2D, hp sampling for 3D)
                    --offset_range (6) : Search range for origin offsets (in pixels)
                    --offset_step (2) : Sampling rate (before oversampling) for origin offsets (in pixels)
    --allow_coarser_sampling (false) : In 2D/3D classification, allow coarser angular and translational samplings if accuracies are bad (typically in earlier iterations.
    ====== Helical reconstruction (in development...) =====
                        --helix (false) : Perform 3D classification or refinement for helices?  
        --helical_outer_diameter (-1.) : Outer diameter of helical tubes in Angstroms (for masks of helical references and particles)
                --bimodal_psi (false) : Do bimodal searches of psi angle?
    --ignore_helical_symmetry (false) : Ignore helical symmetry?
            --helical_rise_initial (0.) : Helical rise (in Angstroms)
        
                        --norm (false) : Perform normalisation-error correction?
                        --scale (false) : Perform intensity-scale corrections on image groups?
                    --no_norm (false) : Switch off normalisation-error correction?
                    --no_scale (false) : Switch off intensity-scale corrections on image groups?

    ====== General options =====
                --tau2_fudge_scheme () : Tau2 fudge factor updates scheme. Valid values are plain or <deflate>-step. Where <deflate> is the deflate factor during initial stage.
            --flatten_solvent (false) : Perform masking on the references as well?
                --solvent_mask (None) : User-provided mask for the references (default is to use spherical mask with particle_diameter)
                --solvent_mask2 (None) : User-provided secondary mask (with its own average density)
                --lowpass_mask (None) : User-provided mask for low-pass filtering
                        --lowpass (0) : User-provided cutoff for region specified above
                        --tau (None) : STAR file with input tau2-spectrum (to be kept constant)
                --local_symmetry (None) : Local symmetry description file containing list of masks and their operators
        --split_random_halves (false) : Refine two random halves of the data completely separately
        --low_resol_join_halves (-1) : Resolution (in Angstrom) up to which the two random half-reconstructions will not be independent to prevent diverging orientations
    ====== Computation =====
                            --pool (1) : Number of images to pool for each thread task
                                --j (1) : Number of threads to run in parallel (only useful on multi-core machines)
    --dont_combine_weights_via_disc (false) : Send the large arrays of summed weights through the MPI network, instead of writing large files to disc
        --no_parallel_disc_io (false) : Do NOT let parallel (MPI) processes access the disc simultaneously (use this option with NFS)
            --preread_images (false) : Use this to let the leader process read all particles into memory. Be careful you have enough RAM for large data sets!
                    --scratch_dir () : If provided, particle stacks will be copied to this local scratch disk prior to refinement.
                        --gpu (false) : Use available gpu resources for some calculations
    """

    opts = _class2d_classify_options(parameters)
    
    executable = class2d_refine_launcher(parameters, get_relion_path(parameters))

    os.makedirs(out_dir, exist_ok=True)

    if continuing is None:
        command = f"{executable} {opts} --o {out_dir}/run --i {particles_file} --pipeline_control {out_dir}/"
    else:
        command = with_relion_continue(
            f"{executable} {opts} --o {out_dir}/run --pipeline_control {out_dir}/",
            continuing,
        )

    class_counter = 0
    published = set()
    def obs(line):
        nonlocal class_counter
        classes = glob.glob(f"{out_dir}/run_it*_classes.mrcs")
        for element in classes:
            if element in published:
                continue
            if not _mrc_volume_is_complete(element):
                continue
            pngfile = element.replace(".mrcs", ".png")
            # Match disk / website ids (`run_it012`), not `run_it012_classes`.
            new_name = _class2d_publish_id(classes_prefix, pngfile)
            try:
                frealign.plot_refine2d_reconstructions(element, new_name, pngfile, parameters)
            except Exception as exc:
                # Relion may still be writing the class stack; retry on a later log line.
                logger.warning("Skipping incomplete Class2D classes %s: %s", element, exc)
                continue
            class_counter += 1
            published.add(element)
            # Keep the MRC stack so Class Selection / class_ranker can read it.
            if os.path.exists(pngfile):
                os.remove(pngfile)

    proc = local_run.stream_shell_command(command, observer=obs)
    _require_relion_success(proc, command)


def _class2d_classify_options(parameters):
    """Relion Class2D CLI flags (no executable, input, or output paths)."""
    inherit_upstream_relion_gui_params(parameters)
    apply_relion_gui_aliases(parameters)
    opts = ""
    if parameters.get("relion_classify_ctf_ctf"):
        opts += " --ctf"
        if parameters.get("relion_classify_ctf_intact_first_peak"):
            opts += " --intact_first_peak"

    if parameters.get("relion_classify_sampling_skip_align"):
        opts += " --skip_align"
    else:
        for value in ["psi_step", "offset_range", "offset_step", "allow_coarser_sampling"]:
            val = parameters.get(f"relion_classify_sampling_{value}")
            if val is not None:
                opts += f" --{value} {val}"

    if parameters.get("relion_classify_helix_helix"):
        search_range = parameters.get("relion_classify_helix_search_range", 6)
        outer = parameters.get("relion_classify_helix_helical_outer_diameter", 200.0)
        opts += " --helix --no_init_blobs"
        opts += f" --sigma_psi {search_range / 3.0}"
        opts += f" --helical_outer_diameter {outer}"
        if parameters.get("relion_classify_helix_bimodal_psi"):
            opts += " --bimodal_psi"

        if not parameters.get("relion_classify_helix_ignore_helical_symmetry"):
            opts += " --ignore_helical_symmetry"
        else:
            opts += f" --helical_rise_initial {parameters.get('relion_classify_helix_helical_rise_initial')}"

    opts += f" --K {parameters['relion_classify_optimize_K']}"
    opts += f" --tau2_fudge {parameters['relion_classify_optimize_tau2_fudge']}"

    if class2d_uses_em(parameters):
        opts += f" --iter {parameters.get('relion_classify_optimize_em_iterations')}"
    else:
        opts += (
            " --grad --class_inactivity_threshold 0.1 --grad_write_iter 10"
            f" --iter {parameters.get('relion_classify_optimize_vdam_iterations')}"
        )

    diameter = parameters.get("relion_classify_optimize_particle_diameter")
    if parameters.get("micromon_block"):
        schema_diameter = relion_schema_value(parameters, "--particle_diameter")
        if schema_diameter is not None:
            diameter = schema_diameter
    opts += f" --particle_diameter {diameter}"
    if parameters.get("relion_classify_optimize_zero_mask"):
        opts += " --zero_mask"
    if parameters.get("relion_classify_optimize_center_classes"):
        opts += " --center_classes"
    if parameters.get("relion_classify_optimize_strict_lowres_exp") != -1:
        opts += f" --strict_lowres_exp {parameters['relion_classify_optimize_strict_lowres_exp']}"

    threads = parameters.get("slurm_relion_j") or 2
    try:
        threads = int(threads)
    except (TypeError, ValueError):
        threads = 2
    if threads <= 0:
        threads = 2
    opts += f" --j {threads}"
    opts += _relion_compute_cli_options(parameters)
    opts += " --flatten_solvent --oversampling 1 --norm --scale"
    opts += _relion_blush_options(parameters)
    return opts


def _is_unresolved_relion_reference(value):
    """True when a reference-map parameter means 'search upstream' rather than a path."""
    if value is None:
        return True
    return str(value).strip().lower() in ("", "auto", "none")


def _relion_param_is_unset(key, value):
    """True when a parameter should be filled from an upstream ancestor."""
    if value in (None, 0, "", "none"):
        return True
    if key == "refine_model" and _is_unresolved_relion_reference(value):
        return True
    # Particle symmetry defaults to C1 in pyp_config; treat that as unset so
    # Relion jobs pick up the native pipeline value (e.g. O, D7).
    if key == "particle_sym" and str(value).strip().upper() == "C1":
        return True
    return False


def inherit_upstream_tomo_relion_params(parameters):
    """Copy particle and extraction settings from upstream reconstruction when unset."""
    prefixes = (
        "extract_",
        "tomo_ext_",
        "tomo_rec_",
        "tomo_spk_",
        "tomo_pick_",
        "tomo_vir_",
        "scope_",
        "particle_",
        "data_bin",
        "data_invert",
        "reconstruct_",
        "refine_",
    )
    for root in project_params.iter_data_ancestor_roots(
        parameters.get("data_parent") or ""
    ):
        if not root or not os.path.exists(root):
            continue
        parent_params = project_params.load_parameters(root)
        if not parent_params or parent_params == 0:
            parent_params = project_params.load_parameters(root, "pyp_params.toml")
        if not parent_params or parent_params == 0:
            continue

        for key, value in parent_params.items():
            if _is_tomo_relion_context(parameters) and key == "refine_model":
                continue
            if not key.startswith(prefixes):
                continue
            if key not in parameters or _relion_param_is_unset(key, parameters.get(key)):
                if not _relion_param_is_unset(key, value):
                    parameters[key] = value

        if not parameters.get("particle_rad"):
            for fallback in ("tomo_spk_rad", "tomo_pick_rad", "tomo_vir_rad"):
                if parent_params.get(fallback):
                    parameters["particle_rad"] = parent_params[fallback]
                    break

        if not parameters.get("extract_box"):
            if parameters.get("tomo_ext_size"):
                parameters["extract_box"] = parameters["tomo_ext_size"]
            elif parent_params.get("tomo_ext_size"):
                parameters["extract_box"] = parent_params["tomo_ext_size"]
            elif parameters.get("particle_rad") and parameters.get("scope_pixel"):
                parameters["extract_box"] = int(
                    round(
                        2
                        * float(parameters["particle_rad"])
                        / float(parameters["scope_pixel"])
                    )
                )

    inherit_upstream_relion_gui_params(parameters)
    return parameters


SPA_INITIAL_REFINE_BLOCKS = (
    "sp-initial-refine-relion",
    "spr_initial_refine_relion",
)

TOMO_INITIAL_REFINE_BLOCKS = (
    "tomo-initial-refine-relion",
    "tomo_initial_refine_relion",
)

SPA_REFINE_BLOCKS = (
    "sp-relion-refinement",
    "spr_relion_refine",
)

SPA_CLASS3D_BLOCKS = (
    "sp-relion-class3d",
    "spr_relion_class3d",
)

SPA_CTFREFINE_BLOCKS = (
    "sp-relion-ctfrefine",
    "spr_relion_ctfrefine",
)

SPA_POLISH_BLOCKS = (
    "sp-relion-polish",
    "spr_relion_polish",
)

TOMO_CLASS3D_BLOCKS = (
    "tomo-relion-class3d",
    "tomo_relion_class3d",
)

TOMO_REFINE_BLOCKS = (
    "tomo-relion-refinement",
    "tomo_relion_refine",
)

CLASS3D_SELECT_BLOCKS = (
    "sp-class3d-selection",
    "spr_class3d_select",
    "tomo-class3d-selection",
    "tomo_class3d_select",
)

SPA_REEXTRACT_BLOCKS = (
    "sp-class-selection",
    "spr_class_select",
    "sp-class3d-selection",
    "spr_class3d_select",
    "sp-relion-refinement",
    "spr_relion_refine",
    "sp-relion-class3d",
    "spr_relion_class3d",
    "sp-relion-ctfrefine",
    "spr_relion_ctfrefine",
)

SPA_HELIX_INIMODEL2D_BLOCKS = (
    "sp-helix-inimodel2d",
    "spr_helix_inimodel2d",
)

_RELION_REF_FAMILY_BY_BLOCK = {
    **{block: "InitialModel" for block in SPA_INITIAL_REFINE_BLOCKS + TOMO_INITIAL_REFINE_BLOCKS},
    **{block: "Refine3D" for block in SPA_REFINE_BLOCKS + TOMO_REFINE_BLOCKS},
    **{block: "Class3D" for block in SPA_CLASS3D_BLOCKS + TOMO_CLASS3D_BLOCKS},
    **{block: "HelixInimodel2d" for block in SPA_HELIX_INIMODEL2D_BLOCKS},
}

_RELION_REF_MAP_PATTERNS = {
    "InitialModel": (
        "relion/InitialModel/job001/initial_model.mrc",
        "relion/InitialModel/job001/run_it*_class001.mrc",
        "InitialModel/job001/initial_model.mrc",
        "InitialModel/job001/run_it*_class001.mrc",
    ),
    "Refine3D": (
        "relion/Refine3D/job001/run_class001.mrc",
        "relion/Refine3D/*/run_class001.mrc",
        "relion/Refine3D/job001/run_it*_class001.mrc",
        "Refine3D/job001/run_class001.mrc",
        "Refine3D/*/run_class001.mrc",
        "Refine3D/job001/run_it*_class001.mrc",
    ),
    "Class3D": (
        "relion/Class3D/job001/run_it*_class001.mrc",
        "relion/Class3D/*/run_it*_class001.mrc",
        "Class3D/job001/run_it*_class001.mrc",
        "Class3D/*/run_it*_class001.mrc",
    ),
    "HelixInimodel2d": (
        "relion/HelixInimodel2d/run_class001_rec3d.mrc",
        "relion/HelixInimodel2d/run_class*_rec3d.mrc",
        "HelixInimodel2d/run_class001_rec3d.mrc",
        "HelixInimodel2d/run_class*_rec3d.mrc",
    ),
}


def _relion_ref_family_for_block(block):
    return _RELION_REF_FAMILY_BY_BLOCK.get(block or "")


def _relion_ref_family_from_dirname(name):
    name = (name or "").lower()
    if "helix-inimodel" in name or "helix_inimodel" in name:
        return "HelixInimodel2d"
    if "initial-refine-relion" in name or "initial_refine_relion" in name:
        return "InitialModel"
    if "relion-class3d" in name or "relion_class3d" in name:
        return "Class3D"
    if "relion-refinement" in name or "relion_refine" in name:
        return "Refine3D"
    return None


def _load_block_parameters(root):
    parent_params = project_params.load_parameters(root)
    if not parent_params or parent_params == 0:
        parent_params = project_params.load_parameters(root, "pyp_params.toml")
    if not parent_params or parent_params == 0:
        return None
    return parent_params


def _upstream_relion_ref_family(parameters):
    """Relion job family of the nearest ancestor 3D block (not the current job)."""
    cwd = Path.cwd().resolve()
    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent") or ""):
        if not root:
            continue
        try:
            resolved = Path(root).resolve()
        except OSError:
            continue
        if resolved == cwd:
            continue
        parent_params = _load_block_parameters(resolved)
        family = _relion_ref_family_for_block(
            (parent_params or {}).get("micromon_block")
        ) or _relion_ref_family_from_dirname(resolved.name)
        if family:
            return family
    return None

# New Relion GUI keys → previous relion_refine_* keys (and the reverse).
RELION_GUI_KEY_ALIASES = {
    "relion_gui_io_ref": "relion_refine_init_ref",
    "relion_gui_io_solvent_mask": "relion_refine_general_solvent_mask",
    "relion_gui_io_firstiter_cc": "relion_refine_init_firstiter_cc",
    "relion_gui_io_trust_ref_size": "relion_refine_expert_trust_ref_size",
    "relion_gui_io_ini_high": "relion_refine_init_ini_high",
    "relion_gui_ref_firstiter_cc": "relion_gui_io_firstiter_cc",
    "relion_gui_ref_trust_ref_size": "relion_gui_io_trust_ref_size",
    "relion_gui_ref_ini_high": "relion_gui_io_ini_high",
    "relion_gui_ref_sym": "relion_gui_io_sym",
    "relion_classify_ctf_ctf": "relion_classify_general_ctf",
    "relion_classify_ctf_intact_first_peak": "relion_classify_general_intact_first_peak",
    "relion_classify_sampling_skip_align": "relion_classify_general_skip_align",
    "relion_classify_sampling_psi_step": "relion_classify_general_psi_step",
    "relion_classify_sampling_offset_range": "relion_classify_general_offset_range",
    "relion_classify_sampling_offset_step": "relion_classify_general_offset_step",
    "relion_classify_sampling_allow_coarser_sampling": "relion_classify_general_allow_coarser_sampling",
    "relion_classify_helix_helix": "relion_classify_general_helix",
    "relion_classify_helix_helical_outer_diameter": "relion_classify_general_helical_outer_diameter",
    "relion_classify_helix_bimodal_psi": "relion_classify_general_bimodal_psi",
    "relion_classify_helix_search_range": "relion_classify_general_search_range",
    "relion_classify_helix_ignore_helical_symmetry": "relion_classify_general_ignore_helical_symmetry",
    "relion_classify_helix_helical_rise_initial": "relion_classify_general_helical_rise_initial",
    # Dendrogram picking is select_filaments on Class Selection, not a Class2D Helix field.
    "relion_gui_ctf_ctf": "relion_refine_corrections_ctf",
    "relion_gui_ctf_ctf_intact_first_peak": "relion_refine_corrections_ctf_intact_first_peak",
    "relion_gui_optim_k": "relion_refine_general_k",
    "relion_gui_optim_tau2_fudge": "relion_refine_general_tau2_fudge",
    "relion_gui_optim_tau2_fudge_tomo": "relion_refine_general_tau2_fudge",
    "relion_gui_optim_iter": "relion_refine_general_iter",
    "relion_gui_optim_fast_subsets": "relion_refine_computation_fast_subsets",
    "relion_gui_optim_zero_mask": "relion_refine_general_zero_mask",
    "relion_gui_optim_strict_highres_exp": "relion_refine_expert_strict_highres_exp",
    "relion_gui_optim_blush": "relion_refine_expert_blush",
    "relion_gui_optim_solvent_correct_fsc": "relion_refine_expert_solvent_correct_fsc",
    "relion_gui_optim_sigma_tilt": "relion_refine_orientations_sigma_tilt",
    "relion_gui_sampling_sigma_tilt": "relion_refine_orientations_sigma_tilt",
    "relion_gui_autosampling_sigma_tilt": "relion_refine_orientations_sigma_tilt",
    "relion_gui_sampling_skip_align": "relion_refine_orientations_skip_align",
    "relion_gui_sampling_healpix_order": "relion_refine_orientations_healpix_order",
    "relion_gui_autosampling_healpix_order": "relion_refine_orientations_healpix_order",
    "relion_gui_sampling_offset_range": "relion_refine_orientations_offset_range",
    "relion_gui_autosampling_offset_range": "relion_refine_orientations_offset_range",
    "relion_gui_sampling_offset_step": "relion_refine_orientations_offset_step",
    "relion_gui_autosampling_offset_step": "relion_refine_orientations_offset_step",
    "relion_gui_sampling_sigma_ang": "relion_refine_orientations_sigma_ang",
    "relion_gui_sampling_allow_coarser_sampling": "relion_refine_expert_allow_coarser_sampling",
    "relion_gui_sampling_relax_sym": "relion_refine_orientations_relax_sym",
    "relion_gui_autosampling_relax_sym": "relion_refine_orientations_relax_sym",
    "relion_gui_sampling_auto_local_healpix_order": "relion_refine_orientations_auto_local_healpix_order",
    "relion_gui_sampling_auto_ignore_angles": "relion_refine_expert_auto_ignore_angles",
    "relion_gui_sampling_auto_resol_angles": "relion_refine_expert_auto_resol_angles",
    "relion_gui_autosampling_auto_local_healpix_order": "relion_refine_orientations_auto_local_healpix_order",
    "relion_gui_autosampling_auto_ignore_angles": "relion_refine_expert_auto_ignore_angles",
    "relion_gui_autosampling_auto_resol_angles": "relion_refine_expert_auto_resol_angles",
    "relion_gui_compute_pool": "relion_refine_computation_pool",
    "relion_gui_compute_no_parallel_disc_io": "relion_refine_computation_no_parallel_disc_io",
    "relion_gui_compute_preread_images": "relion_refine_computation_preread_images",
    # scratch_dir is a bool checkbox on the GUI tab and a legacy string path on
    # relion_refine_computation; do not alias those types onto each other.
    "relion_gui_compute_dont_combine_weights_via_disc": "relion_refine_computation_dont_combine_weights_via_disc",
    "relion_gui_compute_gpu": "relion_refine_computation_gpu",
    "relion_gui_helix_helix": "relion_gui_io_helix",
}


def _param_has_value(value):
    return value not in (None, "")


_PYP_CONFIG_CACHE = None


def _relion_pyp_config():
    import toml

    global _PYP_CONFIG_CACHE
    if _PYP_CONFIG_CACHE is not None:
        return _PYP_CONFIG_CACHE
    candidates = (
        "/opt/pyp/config/pyp_config.toml",
        str(Path(__file__).resolve().parents[4] / "config" / "pyp_config.toml"),
    )
    for path in candidates:
        if os.path.exists(path):
            _PYP_CONFIG_CACHE = toml.load(path)
            return _PYP_CONFIG_CACHE
    raise FileNotFoundError("pyp_config.toml not found in " + ", ".join(candidates))


def _relion_aliases_for_block(parameters):
    """Aliases for this block, including renamed keys."""
    aliases = {}
    for field in _relion_schema_fields(_relion_block_id(parameters), tagged_only=False):
        key = field["full_id"]
        while key in RELION_GUI_KEY_ALIASES and key not in aliases:
            old = RELION_GUI_KEY_ALIASES[key]
            aliases[key] = old
            key = old
    return aliases


def apply_relion_gui_aliases(parameters):
    """Copy Relion GUI keys onto the legacy relion_refine_* keys and back.

    Run the map twice so hops such as relion_gui_ref_* → relion_gui_io_* →
    relion_refine_* (and Class2D general → ctf/sampling/helix) propagate.
    Same-job aliases only when micromon_block is known.
    """
    aliases = _relion_aliases_for_block(parameters)
    for _ in range(2):
        for new_key, old_key in aliases.items():
            new_val = parameters.get(new_key)
            old_val = parameters.get(old_key)
            if new_val is not None:
                parameters[old_key] = new_val
            elif _param_has_value(old_val) and not _param_has_value(new_val):
                parameters[new_key] = old_val
    # A previous alias copied the checkbox bool onto the legacy path field.
    # The website expects a string there (write_parameters → getString).
    if isinstance(parameters.get("relion_refine_computation_scratch_dir"), bool):
        parameters["relion_refine_computation_scratch_dir"] = ""
    sym = relion_schema_value(parameters, "--sym")
    if _param_has_value(sym):
        parameters["particle_sym"] = sym
    # Refine/Class3D mask diameter can ride along as a leftover default (200).
    # Do not let that overwrite particle_rad on Initial Model jobs.
    if not is_relion_initial_block(parameters):
        diameter = relion_schema_value(parameters, "--particle_diameter")
        if diameter not in (None, "", -1):
            try:
                parsed = float(diameter)
                if parsed > 0:
                    parameters["particle_rad"] = parsed / 2.0
            except (TypeError, ValueError):
                pass
    return parameters


def _relion_block_id(parameters):
    from pyp.streampyp.params import resolve_pyp_block_id

    block = parameters.get("micromon_block")
    blocks = _relion_pyp_config().get("blocks") or {}
    resolved = resolve_pyp_block_id(block, blocks) if isinstance(block, str) else None
    if not isinstance(blocks.get(resolved), dict):
        raise ValueError(f"Cannot resolve RELION block from micromon_block={block!r}")
    return resolved


def _relion_owned_tabs(block_id):
    from pyp.streampyp.params import ParamsConfig

    return ParamsConfig(_relion_pyp_config()).block_owned_tabs(block_id)


def _relion_arg_applies_to_block(arg, block_id):
    visible = arg.get("visible")
    hidden = arg.get("hidden")
    return (not visible or block_id in visible) and not (isinstance(hidden, list) and block_id in hidden)


def _relion_block_value(parameters, arg_id):
    """Read a value from this block's fields."""
    for field in _relion_schema_fields(_relion_block_id(parameters), tagged_only=False):
        if field["arg_id"] == arg_id:
            return parameters.get(field["full_id"])
    return None


def _relion_schema_fields(block_id=None, tagged_only=True):
    """Relion GUI fields on this block."""
    block_id = _relion_block_id({"micromon_block": block_id})
    specs = _relion_pyp_config()
    owned = _relion_owned_tabs(block_id)
    tabs = [tab for tab in (owned or []) if tab in (specs.get("tabs") or {})]
    fields = []
    for tab in tabs:
        tab_cfg = specs["tabs"].get(tab) or {}
        for arg_id, arg in tab_cfg.items():
            if arg_id.startswith("_") or not isinstance(arg, dict):
                continue
            if not _relion_arg_applies_to_block(arg, block_id):
                continue
            flag = arg.get("relion_flag")
            if tagged_only and not flag:
                continue
            fields.append(
                {
                    "tab": tab,
                    "arg_id": arg_id,
                    "full_id": f"{tab}_{arg_id}",
                    "flag": flag,
                    "omit_if": arg.get("relion_omit_if"),
                    "type": arg.get("type"),
                    "default": arg.get("default"),
                    "arg_cfg": arg,
                }
            )
    return fields


def _relion_omit_value(field, value):
    omit = field.get("omit_if")
    if omit is None or value in (None, ""):
        return False
    try:
        return float(value) == float(omit)
    except (TypeError, ValueError):
        return False


def _relion_condition_norm(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value).strip().lower()


def _relion_arg_config(tab, arg_id):
    tab_cfg = (_relion_pyp_config().get("tabs") or {}).get(tab) or {}
    arg = tab_cfg.get(arg_id)
    return arg if isinstance(arg, dict) else None


def _relion_param_for_full_id(parameters, full_id):
    if full_id in parameters:
        return parameters[full_id]
    old = RELION_GUI_KEY_ALIASES.get(full_id)
    if old is not None and old in parameters:
        return parameters[old]
    for new_key, old_key in RELION_GUI_KEY_ALIASES.items():
        if old_key == full_id and new_key in parameters:
            return parameters[new_key]
    return None


def _relion_condition_met(parameters, tab, arg_cfg, _seen=None):
    """True when this field's condition (and ancestor conditions) are satisfied."""
    if not arg_cfg:
        return True
    cond = arg_cfg.get("condition")
    if not cond:
        return True
    parent_tab = cond.get("tab") or tab
    parent_arg_id = cond.get("arg")
    if not parent_arg_id:
        return True
    parent_id = f"{parent_tab}_{parent_arg_id}"
    parent_value = _relion_param_for_full_id(parameters, parent_id)
    if parent_value is None:
        parent_cfg = _relion_arg_config(parent_tab, parent_arg_id)
        if parent_cfg is not None:
            parent_value = parent_cfg.get("default")
    expected = cond.get("value")
    if not isinstance(expected, (list, tuple)):
        expected = [expected]
    if _relion_condition_norm(parent_value) not in {
        _relion_condition_norm(value) for value in expected
    }:
        return False
    parent_cfg = _relion_arg_config(parent_tab, parent_arg_id)
    if not parent_cfg or not parent_cfg.get("condition"):
        return True
    seen = set() if _seen is None else _seen
    if parent_id in seen:
        return True
    seen.add(parent_id)
    return _relion_condition_met(parameters, parent_tab, parent_cfg, seen)


def relion_schema_value(parameters, flag, block_id=None):
    """Value for a Relion CLI flag from this block's tagged fields only."""
    block_id = block_id or _relion_block_id(parameters)
    for field in _relion_schema_fields(block_id):
        if field["flag"] != flag:
            continue
        if not _relion_condition_met(parameters, field["tab"], field.get("arg_cfg")):
            continue
        value = parameters.get(field["full_id"])
        if not _param_has_value(value):
            continue
        if _relion_omit_value(field, value):
            continue
        return value
    return None


def relion_schema_default(parameters, flag, block_id=None):
    block_id = block_id or _relion_block_id(parameters)
    for field in _relion_schema_fields(block_id):
        if field["flag"] == flag and field.get("default") is not None:
            if _relion_omit_value(field, field["default"]):
                continue
            return field["default"]
    return None


def _relion_values_equal(left, right):
    if left is right:
        return True
    try:
        return float(left) == float(right)
    except (TypeError, ValueError):
        return left == right


# Schema flags that extras resolve (GPU ids, blush model, paths, inverted compute).
_SCHEMA_EXTRAS_SKIP = frozenset(
    {
        "--gpu",
        "--blush",
        "--ref",
        "--solvent_mask",
    }
)


def relion_flags_from_schema(parameters, block_id=None, skip_flags=None):
    """Emit `--flag value` (or `--flag` for true bools) from this block's schema.

    Fields whose ``condition`` is not met (for example Helix-tab rows when
    helical reconstruction is off) are omitted even if PYP filled their defaults.
    """
    block_id = block_id or _relion_block_id(parameters)
    skip = set(skip_flags or ())
    parts = []
    seen = set()
    for field in _relion_schema_fields(block_id):
        flag = field["flag"]
        if flag in seen or flag in skip:
            continue
        value = relion_schema_value(parameters, flag, block_id)
        if value is None:
            continue
        seen.add(flag)
        if field["type"] == "bool":
            if value is True or str(value).lower() == "true":
                parts.append(flag)
            continue
        if value == "" or value is False:
            continue
        parts.append(f"{flag} {value}")
    return " ".join(parts)


def _merge_relion_schema_flags(command, parameters, skip_flags=None):
    """Append schema flags that are not already in the command string."""
    existing = set(re.findall(r"(--[A-Za-z0-9_]+)", command or ""))
    skip = set(skip_flags or ()) | existing | _SCHEMA_EXTRAS_SKIP
    extra = relion_flags_from_schema(parameters, skip_flags=skip)
    if extra:
        return f"{command} {extra}" if command else extra
    return command


def inherit_upstream_relion_gui_params(parameters):
    """Copy shared Relion flags from ancestor job files onto this block's keys."""
    from pyp.streampyp.params import resolve_pyp_block_id

    dest_id = _relion_block_id(parameters)
    if not dest_id:
        return parameters
    dest_fields = _relion_schema_fields(dest_id)
    if not dest_fields:
        return parameters
    specs = _relion_pyp_config()
    for dest in dest_fields:
        dest_key = dest["full_id"]
        # TOMO reference auto/explicit intent belongs to this block.
        if _is_tomo_relion_context(parameters) and dest.get("flag") == "--ref":
            continue
        # GPU is a per-block resource choice, not a scientific parameter.
        if dest.get("flag") == "--gpu":
            continue
        if _param_has_value(parameters.get(dest_key)):
            continue
        for root in project_params.iter_data_ancestor_roots(
            parameters.get("data_parent") or ""
        ):
            if not root or not os.path.exists(root):
                continue
            parent_params = project_params.load_parameters(root)
            if not parent_params or parent_params == 0:
                parent_params = project_params.load_parameters(root, "pyp_params.toml")
            if not parent_params or parent_params == 0:
                continue
            parent_id = resolve_pyp_block_id(
                parent_params.get("micromon_block"), specs.get("blocks")
            )
            if not parent_id or parent_id not in specs.get("blocks", {}):
                continue
            parent_tabs = _relion_owned_tabs(parent_id) if parent_id else None
            inherited = None
            for src in _relion_schema_fields(parent_id):
                if src["flag"] != dest["flag"]:
                    continue
                if parent_tabs is not None and src["tab"] not in parent_tabs:
                    continue
                src_val = parent_params.get(src["full_id"])
                if not _param_has_value(src_val):
                    continue
                if src.get("default") is not None and _relion_values_equal(
                    src_val, src["default"]
                ):
                    continue
                if dest.get("default") is not None and _relion_values_equal(
                    src_val, dest["default"]
                ):
                    continue
                inherited = src_val
                break
            if inherited is not None:
                parameters[dest_key] = inherited
                break
    return parameters


def is_relion_class3d_block(parameters):
    return (parameters.get("micromon_block") or "") in (
        SPA_CLASS3D_BLOCKS + TOMO_CLASS3D_BLOCKS
    )


def is_relion_ctfrefine_block(parameters):
    return (parameters.get("micromon_block") or "") in SPA_CTFREFINE_BLOCKS


def is_relion_polish_block(parameters):
    return (parameters.get("micromon_block") or "") in SPA_POLISH_BLOCKS


def is_relion_refine_block(parameters):
    return (parameters.get("micromon_block") or "") in (
        SPA_REFINE_BLOCKS + TOMO_REFINE_BLOCKS
    )


def is_relion_initial_block(parameters):
    return (parameters.get("micromon_block") or "") in (
        SPA_INITIAL_REFINE_BLOCKS + TOMO_INITIAL_REFINE_BLOCKS
    )


def is_spa_relion_initial(parameters):
    """True when Relion InitialModel should read SPA particles instead of a tomo optimisation set."""
    block = parameters.get("micromon_block") or ""
    if block in SPA_INITIAL_REFINE_BLOCKS:
        return True
    if block in TOMO_INITIAL_REFINE_BLOCKS:
        return False
    return parameters.get("data_mode") == "spr"


def is_spa_relion_refine(parameters):
    """True when Relion Refine3D / Class3D should use SPA particles.star (not tomo optimisation set)."""
    block = parameters.get("micromon_block") or ""
    if block in SPA_REFINE_BLOCKS or block in SPA_CLASS3D_BLOCKS:
        return True
    if block in TOMO_REFINE_BLOCKS or block in TOMO_CLASS3D_BLOCKS:
        return False
    return parameters.get("data_mode") == "spr" and not Path("matching_optimisation_set.star").exists()


def _param_is_set(value):
    return value not in (None, 0, "", "none")


def _first_positive_param(parameters, keys, default, cast=float):
    """First key with a value > 0; legacy relion_refine_* keys hold -1 when unset."""
    for key in keys:
        try:
            value = cast(parameters.get(key))
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return default


# GUI keys first: the legacy key usually holds a -1 placeholder that blocks aliasing.
RELION_ITER_KEYS = ("relion_gui_optim_iter", "relion_refine_general_iter")
RELION_INI_HIGH_KEYS = (
    "relion_gui_ref_ini_high",
    "relion_gui_io_ini_high",
    "relion_refine_init_ini_high",
)


def _lookup_param_in_ancestors(parameters, *keys):
    """Return the first set parameter from the current job or ancestor configs."""
    for key in keys:
        value = parameters.get(key)
        if _param_is_set(value):
            return value
    for root in project_params.iter_data_ancestor_roots(
        parameters.get("data_parent") or ""
    ):
        if not root or not os.path.exists(root):
            continue
        parent_params = project_params.load_parameters(root)
        if not parent_params or parent_params == 0:
            parent_params = project_params.load_parameters(root, "pyp_params.toml")
        if not parent_params or parent_params == 0:
            continue
        for key in keys:
            value = parent_params.get(key)
            if _param_is_set(value):
                return value
    return None


def _spa_initial_iter_count(parameters):
    """--iter for Initial Model: form field, then legacy VDAM mini-batches, then Relion's 200."""
    for key in (
        "relion_initial_optimize_iter",
        "relion_initial_optimize_vdam_minibatches",
    ):
        value = parameters.get(key)
        if _param_is_set(value):
            return int(value)
    return 200


def _spa_initial_num_classes(parameters):
    value = _lookup_param_in_ancestors(
        parameters,
        "relion_initial_optimize_k",
        "relion_refine_general_k",
    )
    return int(value) if _param_is_set(value) else 1


def _spa_initial_particle_diameter(parameters):
    """Mask diameter in Angstroms from this block's tagged --particle_diameter field."""
    value = relion_schema_value(parameters, "--particle_diameter")
    if value is None:
        value = parameters.get("relion_initial_optimize_particle_diameter")
    if _param_has_value(value):
        try:
            parsed = float(value)
            if parsed > 0:
                return parsed
        except (TypeError, ValueError):
            pass
    if _param_has_value(parameters.get("particle_rad")) and parameters.get("particle_rad") not in (0, "0"):
        return 2 * float(parameters["particle_rad"])
    default = relion_schema_default(parameters, "--particle_diameter")
    if default is not None:
        return float(default)
    return 200.0


def _spa_initial_symmetry(parameters):
    value = relion_schema_value(parameters, "--sym")
    if not _param_is_set(value):
        value = _lookup_param_in_ancestors(
            parameters,
            "relion_initial_optimize_sym",
            "particle_sym",
        )
    return str(value).strip() if _param_is_set(value) else "C1"


def _ensure_spa_initial_particle_params(parameters):
    """Keep particle_rad in sync with the Optimisation-tab mask diameter."""
    diameter = _spa_initial_particle_diameter(parameters)
    parameters["relion_initial_optimize_particle_diameter"] = diameter
    parameters["particle_rad"] = diameter / 2.0
    return diameter


def prepare_spa_relion_initial_upstream(parameters):
    """Link Class2D / Select / Extract outputs from ancestor SPA blocks."""
    inherit_upstream_tomo_relion_params(parameters)
    _ensure_spa_initial_particle_params(parameters)
    os.makedirs("relion", exist_ok=True)
    _link_relion_subfolder(parameters, "Class2D")
    _link_relion_subfolder(parameters, "Extract")
    _link_relion_subfolder(parameters, "Select")
    particles = _materialize_spa_particles_star(parameters)
    if particles is None:
        raise Exception(
            "Cannot find particles from an upstream 2D Classification or Class Selection block "
            "(Select/particles.star is empty and no Class2D run_it*_data.star was found)"
        )
    count = _star_particle_count(particles)
    if count <= 0:
        raise Exception(
            f"{particles} does not contain any particles. "
            "Select 2D classes in Class Selection, or connect this block directly to 2D Classification."
        )
    logger.info("Using %s particles from %s", f"{count:,}", particles)
    return particles


def _spa_relion_root():
    """Relion working directory: job/relion before chdir, '.' after pyp_main chdir."""
    if Path("relion/Class2D").exists() or Path("relion/Select").exists() or Path("relion/Extract").exists():
        return Path("relion")
    return Path(".")


def _class2d_directory(root):
    root = Path(root)
    nested = root / "relion" / "Class2D"
    if nested.is_dir():
        return nested
    flat = root / "Class2D"
    return flat if flat.is_dir() else nested


def _class2d_output_particle_count(root):
    """Particles this Class2D run wrote: one data.star per split, else the latest iteration."""
    class2d = _class2d_directory(root)
    split_total = 0
    split_dirs = sorted(path for path in class2d.glob("split*") if path.is_dir())
    for split_dir in split_dirs:
        stars = sorted(split_dir.glob("*_data.star"))
        if stars:
            split_total += _star_particle_count(stars[-1])
    if split_total > 0:
        return split_total
    data_stars = sorted(class2d.glob("run_it*_data.star"))
    if data_stars:
        return _star_particle_count(data_stars[-1])
    return 0


def _class2d_select_particle_count(root):
    root = Path(root)
    selected = _star_particle_count(root / "relion" / "Select" / "particles.star")
    if selected <= 0:
        selected = _star_particle_count(root / "Select" / "particles.star")
    return selected


def class2d_displayed_particle_count(root=None, parameters=None):
    """Row count the website shows on a 2D Classification block.

    After Class Selection, Extract/particles.star is still the pre-selection
    extraction. Count the particles this run classified. Otherwise prefer
    Extract/particles.star, then the Class2D data stars, then Select/particles.star.
    """
    root = Path(root) if root is not None else Path(".")
    if parameters is not None and _class2d_has_class_selection(parameters):
        classified = _class2d_output_particle_count(root)
        if classified > 0:
            return classified
        selected = _class2d_select_particle_count(root)
        if selected > 0:
            return selected

    extract = _star_particle_count(root / "relion" / "Extract" / "particles.star")
    if extract <= 0:
        extract = _star_particle_count(root / "Extract" / "particles.star")
    if extract > 0:
        return extract

    classified = _class2d_output_particle_count(root)
    if classified > 0:
        return classified
    return _class2d_select_particle_count(root)


def publish_particle_count(count):
    """Send a finished block's particle-row count to the website."""
    try:
        count = int(count)
    except (TypeError, ValueError):
        return 0
    if count <= 0:
        return 0
    from pyp.system.db_comm import save_particle_count_to_website
    save_particle_count_to_website(count)
    logger.info("Sent %s particles to the website", f"{count:,}")
    return count


def publish_class2d_summary(parameters, root=None):
    """Send class count, split indexes, and the latest class table to the website."""
    root = Path(root) if root is not None else Path(".")
    n = class2d_nr_split(parameters)
    try:
        k = int(parameters.get("relion_classify_optimize_K") or 0)
    except (TypeError, ValueError):
        k = 0
    fields = {}
    if k > 0:
        fields["class_count"] = k
    if n > 1:
        fields["split_indexes"] = list(range(1, n + 1))
    if fields:
        from pyp.system.db_comm import save_block_summary_to_website
        save_block_summary_to_website(**fields)
    _publish_class2d_classes(root)


def publish_class_selection_summary(root=None, include_scores=True):
    """Send the classes Class Selection just wrote, without the website rereading them.

    ``include_scores`` is false when the ranker did not run. A leftover
    rank_model.star would otherwise label the saved manual selection as the ranker.
    """
    root = Path(root) if root is not None else Path(".")
    select = root / "relion" / "Select"
    if not select.is_dir():
        select = root / "Select"
    selected = _ints_from_lines(select / "selected_classes.txt")
    if not selected:
        select3d = root / "relion" / "Select3D" / "selected_classes.txt"
        if not select3d.is_file():
            select3d = root / "Select3D" / "selected_classes.txt"
        selected = _ints_from_lines(select3d)
    by_split = {}
    if select.is_dir():
        for path in sorted(select.glob("selected_classes_split*.txt")):
            digits = "".join(ch for ch in path.stem if ch.isdigit())
            if not digits:
                continue
            by_split[str(int(digits))] = _ints_from_lines(path)
    scores = {}
    rank = select / "rank_model.star"
    if include_scores and rank.is_file():
        for index, row in enumerate(_star_loop_rows(rank, "data_model_classes"), start=1):
            try:
                score = float(row.get("_rlnClassScore"))
            except (TypeError, ValueError):
                continue
            if score <= -100:
                continue
            scores[str(_class_num_from_star_row(row, index))] = score
    selection = {}
    if selected:
        selection["selected_class_nums"] = selected
    if by_split:
        selection["selected_by_split"] = by_split
    if scores:
        selection["class_scores"] = scores
    if not selection:
        return
    from pyp.system.db_comm import save_block_summary_to_website
    save_block_summary_to_website(selection=selection)


def _publish_class2d_classes(root):
    class2d = root / "relion" / "Class2D"
    if not class2d.is_dir():
        class2d = root / "Class2D"
    if not class2d.is_dir():
        return
    dirs = sorted(path for path in class2d.glob("split*") if path.is_dir())
    if not dirs:
        dirs = [class2d]
    from pyp.system.db_comm import save_classes_to_website
    for directory in dirs:
        # One publish per split. Counting particles reads the whole data.star,
        # so earlier iterations stay on disk for the website to list.
        models = [
            path for path in sorted(directory.glob("run_it*_model.star"))
            if path.with_name(path.name[: -len("_model.star")] + "_classes.webp").is_file()
        ]
        if not models:
            continue
        model = models[-1]
        stem = model.name[: -len("_model.star")]
        webp = model.with_name(f"{stem}_classes.webp")
        # Both splits otherwise publish the same run_itNNN id and the second
        # overwrites the first, so neither split tab can show class averages.
        parent = model.parent.name
        classes_id = f"{parent}_{stem}" if parent.startswith("split") and parent[5:].isdigit() else stem
        classes, labels = _classes_from_model_star(model)
        metadata = {"path": str(webp.resolve())}
        if classes:
            metadata["classes"] = classes
            metadata["metadata_labels"] = labels
        save_classes_to_website(classes_id, metadata)


def _latest_named(directory, pattern):
    matches = sorted(directory.glob(pattern))
    return matches[-1] if matches else None


def _ints_from_lines(path):
    path = Path(path)
    if not path.is_file():
        return []
    nums = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        text = line.strip()
        if text.isdigit():
            nums.append(int(text))
    return nums


def _class2d_publish_id(classes_prefix, pngfile):
    """Website / Mongo id for one Class2D collage (`run_it012`, not `run_it012_classes`)."""
    stem = Path(pngfile).stem
    if stem.endswith("_classes"):
        stem = stem[: -len("_classes")]
    return f"{classes_prefix}{stem}"


def _classes_from_model_star(model):
    rows = _star_loop_rows(model, "data_model_classes")
    data_star = model.with_name(model.name.replace("_model.star", "_data.star"))
    by_class = _particles_by_class(data_star) if data_star.is_file() else {}
    total = sum(by_class.values())
    labels = []
    pending = []
    for index, row in enumerate(rows, start=1):
        metadata = {}
        for key, value in row.items():
            if key in ("_rlnReferenceImage", "_rlnClassNumber"):
                continue
            try:
                metadata[key.lstrip("_")] = float(value)
            except (TypeError, ValueError):
                continue
        if not labels:
            labels = list(metadata.keys())
        class_num = _class_num_from_star_row(row, index)
        num_particles = by_class.get(class_num, 0)
        pending.append((class_num, num_particles, metadata))
    # Row-count only when hard counts are empty and soft occupancy needs a total
    # (distribution present, significant-samples absent). Avoid a second scan when
    # SignificantSamples already covers every class.
    if total <= 0 and data_star.is_file():
        needs_total = any(
            num <= 0
            and metadata.get("rlnNrOfSignificantSamples") in (None, 0)
            and metadata.get("rlnClassDistribution") is not None
            for _, num, metadata in pending
        )
        if needs_total:
            total = _count_particle_rows(data_star)
    classes = []
    for class_num, num_particles, metadata in pending:
        if num_particles <= 0:
            num_particles = _soft_class_particle_count(metadata, total)
        classes.append({
            "class_num": class_num,
            "num_particles": num_particles,
            "metadata": metadata,
        })
    return classes, labels


def _soft_class_particle_count(metadata, total):
    """Occupancy when the data star has no per-class hard counts yet."""
    samples = metadata.get("rlnNrOfSignificantSamples")
    if samples is not None and samples > 0:
        return int(round(samples))
    dist = metadata.get("rlnClassDistribution")
    if dist is not None and total > 0:
        return int(round(float(dist) * total))
    return 0


def _count_particle_rows(path):
    """Particle rows in `data_particles` / legacy `data_` (optics ignored)."""
    path = Path(path)
    if not path.is_file():
        return 0
    counts = {}
    current = ""
    in_loop = False
    headers_done = False
    count = 0

    def flush():
        nonlocal in_loop, headers_done, count
        if in_loop and headers_done and current:
            counts[current] = count
        in_loop = False
        headers_done = False
        count = 0

    with open(path) as handle:
        for line in handle:
            trimmed = line.strip()
            if trimmed.startswith("data_"):
                flush()
                current = trimmed
            elif trimmed == "loop_":
                flush()
                in_loop = True
            elif in_loop and trimmed.startswith("_"):
                headers_done = True
            elif in_loop and headers_done and trimmed and not trimmed.startswith("#"):
                count += 1
    flush()
    return counts.get("data_particles") or counts.get("data_") or 0


def _class_num_from_star_row(row, index):
    for key in ("_rlnClassNumber", "rlnClassNumber"):
        raw = row.get(key)
        if raw is None:
            continue
        try:
            return int(float(raw))
        except (TypeError, ValueError):
            continue
    image = row.get("_rlnReferenceImage") or ""
    digits = ""
    for ch in image.split("@", 1)[0]:
        if ch.isdigit():
            digits += ch
        elif digits:
            break
    if digits:
        return int(digits)
    return index


def _particles_by_class(path):
    counts = {}
    headers = []
    in_particles = False
    in_loop = False
    class_col = None
    with open(path) as handle:
        for line in handle:
            trimmed = line.strip()
            if trimmed.startswith("data_"):
                name = trimmed[5:]
                in_particles = name in ("particles", "images") or name.endswith("_particles")
                in_loop = False
                headers = []
                class_col = None
                continue
            if not in_particles:
                continue
            if trimmed == "loop_":
                in_loop = True
                headers = []
                class_col = None
                continue
            if in_loop and trimmed.startswith("_"):
                headers.append(trimmed.split()[0])
                if headers[-1] in ("_rlnClassNumber", "rlnClassNumber"):
                    class_col = len(headers) - 1
                continue
            if not in_loop or class_col is None or not trimmed or trimmed.startswith("#"):
                continue
            parts = trimmed.split()
            if class_col >= len(parts):
                continue
            try:
                class_num = int(float(parts[class_col]))
            except ValueError:
                continue
            counts[class_num] = counts.get(class_num, 0) + 1
    return counts


def _star_loop_rows(path, data_name):
    rows = []
    headers = []
    in_target = False
    in_loop = False
    with open(path) as handle:
        for line in handle:
            trimmed = line.strip()
            if trimmed.startswith("data_"):
                in_target = trimmed == data_name
                in_loop = False
                headers = []
                continue
            if not in_target:
                continue
            if trimmed == "loop_":
                in_loop = True
                headers = []
                continue
            if in_loop and trimmed.startswith("_"):
                headers.append(trimmed.split()[0])
                continue
            if not in_loop or not trimmed or trimmed.startswith("#") or not headers:
                continue
            parts = trimmed.split()
            if len(parts) < len(headers):
                continue
            rows.append(dict(zip(headers, parts[: len(headers)])))
    return rows


def _star_particle_count(path):
    """Count particle rows in a Relion STAR file (data_particles / data_images)."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return 0
    in_particles = False
    in_loop = False
    headers_done = False
    count = 0
    with open(path) as handle:
        for line in handle:
            trimmed = line.strip()
            if trimmed.startswith("data_"):
                name = trimmed[5:]
                in_particles = name in ("particles", "images") or name.endswith("_particles")
                in_loop = False
                headers_done = False
            elif trimmed == "loop_":
                in_loop = True
                headers_done = False
            elif in_particles and in_loop and trimmed.startswith("_"):
                headers_done = True
            elif in_particles and in_loop and headers_done and trimmed and not trimmed.startswith("#"):
                count += 1
    return count


def _nearest_ancestor_particles_star(parameters, pattern):
    """Latest non-empty STAR matching pattern in the closest data_parent block."""
    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent")):
        found = [
            Path(path)
            for path in sorted(glob.glob(os.path.join(root, pattern)))
            if _star_particle_count(path) > 0
        ]
        if found:
            return found[-1]
    return None


def _selected_class_nums_from_path(path):
    """1-based class numbers listed in a selected_classes.txt file."""
    path = Path(path)
    if not path.is_file():
        return []
    nums = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        token = line.strip()
        if token.isdigit():
            nums.append(int(token))
    return nums


def _is_consecutive_class_range(nums):
    """True for ``1\\n2\\n...\\nN`` — the helix website fallback when Class Selection is not the parent."""
    return bool(nums) and nums == list(range(1, len(nums) + 1))


def _restore_helix_selected_classes(parameters):
    """Replace a 1..K website fallback with Class Selection's list via Stack ops.

    Helix launch only inspected the immediate parent for Class Selection, so a
    Stack operations parent wrote every Class2D class into selected_classes.txt.
    That changes the reported particle count and any logic keyed on the selection.
    """
    local = Path("relion/Select/selected_classes.txt")
    local_nums = _selected_class_nums_from_path(local)
    if local_nums and not _is_consecutive_class_range(local_nums):
        return local_nums
    for path in project_params.glob_in_data_ancestors(
        parameters.get("data_parent"), "relion/Select/selected_classes.txt"
    ):
        nums = _selected_class_nums_from_path(path)
        if not nums or nums == local_nums:
            continue
        if _is_consecutive_class_range(nums) and (
            not local_nums or len(nums) >= len(local_nums)
        ):
            continue
        _own_relion_subfolder(local.parent)
        if local.exists() or local.is_symlink():
            local.unlink()
        local.write_text("".join(f"{num}\n" for num in nums), encoding="utf-8")
        logger.info(
            "Restored selected_classes.txt (%s classes) from %s",
            len(nums),
            path,
        )
        return nums
    return local_nums or None


def _read_selected_class_nums(parameters):
    """Class numbers chosen in the Class Selection UI (selected_classes.txt)."""
    candidates = []
    local = _spa_relion_root() / "Select" / "selected_classes.txt"
    if local.is_file():
        candidates.append(local)
    candidates.extend(
        Path(path)
        for path in project_params.glob_in_data_ancestors(
            parameters.get("data_parent"), "relion/Select/selected_classes.txt"
        )
    )
    for path in candidates:
        nums = _selected_class_nums_from_path(path)
        if nums:
            return nums
    return None


def _find_class2d_data_star(parameters):
    root = _spa_relion_root()
    patterns = (
        str(root / "Class2D" / "run_it*_data.star"),
        "relion/Class2D/run_it*_data.star",
        "Class2D/run_it*_data.star",
    )
    for pattern in patterns:
        local = [Path(path) for path in sorted(glob.glob(pattern)) if _star_particle_count(path) > 0]
        if local:
            return local[-1]
        ancestor_pattern = pattern if pattern.startswith("relion/") else f"relion/{pattern}"
        found = _nearest_ancestor_particles_star(parameters, ancestor_pattern)
        if found is not None:
            return found
    return None


def _filter_star_by_class_numbers(src, dest, class_nums, require_class=False):
    """Write dest with only particles whose rlnClassNumber is in class_nums."""
    src = Path(src)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    class_set = set(class_nums)
    in_particles = False
    in_loop = False
    headers_done = False
    class_index = None
    header_count = 0
    kept = 0
    with open(src) as reader, open(dest, "w") as writer:
        for line in reader:
            trimmed = line.strip()
            if trimmed.startswith("data_"):
                name = trimmed[5:]
                in_particles = name in ("particles", "images") or name.endswith("_particles")
                in_loop = False
                headers_done = False
                class_index = None
                header_count = 0
                writer.write(line)
                continue
            if trimmed == "loop_":
                in_loop = True
                headers_done = False
                class_index = None
                header_count = 0
                writer.write(line)
                continue
            if in_particles and in_loop and trimmed.startswith("_"):
                writer.write(line)
                label = trimmed.split()[0]
                if label == "_rlnClassNumber":
                    class_index = header_count
                header_count += 1
                headers_done = True
                continue
            if in_particles and in_loop and headers_done and trimmed and not trimmed.startswith("#"):
                if class_index is None:
                    if require_class:
                        raise ValueError(f"Class Selection source {src} has no rlnClassNumber column")
                    writer.write(line)
                    kept += 1
                    continue
                parts = trimmed.split()
                if class_index < len(parts) and parts[class_index].split(".")[0].lstrip("-").isdigit():
                    if int(float(parts[class_index])) in class_set:
                        writer.write(line)
                        kept += 1
                continue
            writer.write(line)
    return kept


def _spa_relion_3d_data_rank(path):
    name = Path(path).name
    if name == "run_data.star":
        return 10**9
    match = re.search(r"run_it(\d+)_data\.star$", name)
    return int(match.group(1)) if match else -1


def _is_local_class3d_data_star(path):
    path = Path(path).resolve()
    cwd = Path.cwd().resolve()
    for base in (cwd, cwd / "relion"):
        try:
            rel = path.relative_to(base)
        except ValueError:
            continue
        parts = rel.parts
        if len(parts) >= 2 and parts[0] == "Class3D" and parts[1] == "job001":
            return True
        if len(parts) >= 3 and parts[:3] == ("relion", "Class3D", "job001"):
            return True
    return False


def _find_spa_relion_3d_particles_star(parameters):
    """Latest Refine3D / Class3D particle STAR when Class3D follows a Relion 3D block."""
    patterns_by_family = (
        (
            "Class3D",
            (
                "relion/Class3D/job001/run_it*_data.star",
                "relion/Class3D/*/run_it*_data.star",
                "Class3D/job001/run_it*_data.star",
                "Class3D/*/run_it*_data.star",
            ),
        ),
        (
            "Refine3D",
            (
                "relion/Refine3D/job001/run_data.star",
                "relion/Refine3D/*/run_data.star",
                "relion/Refine3D/job001/run_it*_data.star",
                "Refine3D/job001/run_data.star",
                "Refine3D/job001/run_it*_data.star",
            ),
        ),
    )
    for _family, patterns in patterns_by_family:
        found = []
        for pattern in patterns:
            found.extend(
                Path(path) for path in sorted(glob.glob(pattern)) if _star_particle_count(path) > 0
            )
            ancestor_pattern = pattern if pattern.startswith("relion/") else f"relion/{pattern}"
            found.extend(
                Path(path)
                for path in project_params.glob_in_data_ancestors(
                    parameters.get("data_parent"), ancestor_pattern
                )
                if _star_particle_count(path) > 0
            )
        usable = [path for path in found if not _is_local_class3d_data_star(path)]
        if usable:
            return max(usable, key=_spa_relion_3d_data_rank)
    return None


def _ancestor_index(parameters, path):
    """0 is this job, 1 is the parent. Large when the path is not in the chain."""
    path = Path(path).resolve()
    for index, root in enumerate(project_params.iter_data_ancestor_roots(parameters.get("data_parent"))):
        try:
            path.relative_to(Path(root).resolve())
            return index
        except ValueError:
            continue
    return 10**6


def _nearest_select3d_particles_star(parameters):
    return _nearest_ancestor_particles_star(parameters, "relion/Select3D/particles.star")


def _nearest_extract_particles_star(parameters):
    return _nearest_ancestor_particles_star(parameters, "relion/Extract/particles.star")


SPA_CLASS_SELECTION_BLOCKS = ("sp-class-selection", "spr_class_select")

# Particles of an ancestor 2D Class Selection, rebuilt in this block's folder.
CLASS_SELECTION_PARTICLES = "class_selection_particles.star"


def _class_selection_class2d_data_star(root, block_params):
    """Latest Class2D run_it*_data.star the Class Selection at ``root`` selected from."""
    roots = project_params.iter_data_ancestor_roots(
        block_params.get("data_parent") or "", start=str(root)
    )
    for ancestor in roots:
        found = [
            Path(path)
            for path in sorted(glob.glob(os.path.join(ancestor, "relion/Class2D/run_it*_data.star")))
            if _star_particle_count(path) > 0
        ]
        if found:
            return found[-1]
    return None


def _nearest_class_selection_particles_star(parameters):
    """Particles kept by the nearest 2D Class Selection ancestor, and its ancestor index.

    Use the selection's ``Select/particles.star`` when it is a list of that
    block (a filtered file, or a link to its own run_data.star or JoinStar).
    A link out of the block, to an Extract folder, is the full extraction and
    not a selection (issue 106): rebuild the subset in this block's own
    folder from ``selected_classes.txt`` and the Class2D data. Returns
    ``(None, None)`` when there is no Class Selection ancestor.
    """
    roots = project_params.iter_data_ancestor_roots(parameters.get("data_parent"))
    for index, root in enumerate(roots):
        if index == 0:
            continue
        block_params = project_params.load_parameters(root) or {}
        if block_params.get("micromon_block") not in SPA_CLASS_SELECTION_BLOCKS:
            continue
        block = Path(root).resolve()
        select = Path(root) / "relion" / "Select"
        star = select / "particles.star"
        if star.is_file() and _star_particle_count(star) > 0:
            try:
                star.resolve().relative_to(block)
                return star, index
            except ValueError:
                logger.warning(
                    "Ignoring %s: it links to %s, not to particles of that Class Selection",
                    star,
                    star.resolve(),
                )
        selected = _selected_class_nums_from_path(select / "selected_classes.txt")
        source = _class_selection_class2d_data_star(root, block_params)
        if not selected or source is None:
            logger.warning(
                "Cannot rebuild the particles selected in %s (selected_classes.txt or Class2D data missing)",
                root,
            )
            return None, None
        dest = _spa_relion_root() / CLASS_SELECTION_PARTICLES
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        kept = _filter_star_by_class_numbers(source, dest, selected)
        if kept <= 0:
            dest.unlink(missing_ok=True)
            return None, None
        logger.info(
            "Wrote %s particles from %s using %s class(es) selected in %s",
            f"{kept:,}",
            source,
            len(selected),
            root,
        )
        return dest, index
    return None, None


def _prefer_select3d(parameters, other, other_index=None):
    """Use 3D class selection when it is nearer than another particle STAR.

    Particle Extraction after that selection rewrites the stacks and renumbers
    ``N@file.mrcs``. The selection STAR still names the old slots, so a nearer
    ``Extract/particles.star`` is the list that matches the files on disk.
    ``other_index`` is the ancestor index of ``other`` when its path does not
    tell (a list rebuilt in this block from an ancestor's selection).
    """
    select3d = _nearest_select3d_particles_star(parameters)
    extract = _nearest_extract_particles_star(parameters)
    if other is not None and other_index is None:
        other_index = _ancestor_index(parameters, other)
    if extract is not None and (
        select3d is None
        or _ancestor_index(parameters, extract) < _ancestor_index(parameters, select3d)
    ):
        if other is None or _ancestor_index(parameters, extract) <= other_index:
            logger.info("Particles from re-extraction: %s", extract)
            return extract
    if select3d is None:
        return other
    if other is None or _ancestor_index(parameters, select3d) < other_index:
        logger.info("Particles from 3D class selection: %s", select3d)
        return select3d
    return other


def _materialize_spa_particles_star(parameters):
    """Return a non-empty particle STAR, building one from Class2D + selected classes if needed."""
    if is_relion_class3d_block(parameters) or is_relion_refine_block(parameters) or is_relion_initial_block(parameters):
        relion_3d = _find_spa_relion_3d_particles_star(parameters)
        other, other_index = relion_3d, None
        select2d, select2d_index = _nearest_class_selection_particles_star(parameters)
        if select2d is not None and (
            relion_3d is None or select2d_index < _ancestor_index(parameters, relion_3d)
        ):
            other, other_index = select2d, select2d_index
        chosen = _prefer_select3d(parameters, other, other_index)
        if chosen is not None and chosen == select2d:
            logger.info("Particles from 2D class selection: %s", chosen)
            return chosen
        if chosen is not None and (is_relion_class3d_block(parameters) or chosen != relion_3d):
            if chosen == relion_3d:
                logger.info("Class3D particles: %s", chosen)
            return chosen
    root = _spa_relion_root()
    dest = root / "particles.star"
    if dest.is_file() and _star_particle_count(dest) > 0:
        return dest

    select_star = _find_nonempty_select_particles(parameters)
    if select_star is not None:
        return select_star

    source = _find_class2d_data_star(parameters)
    selected = _read_selected_class_nums(parameters)
    if source is not None and selected:
        kept = _filter_star_by_class_numbers(source, dest, selected)
        logger.info(
            "Wrote %s particles from %s using %s selected 2D class(es)",
            f"{kept:,}",
            source,
            len(selected),
        )
        if kept > 0:
            return dest
        dest.unlink(missing_ok=True)
        logger.warning(
            "selected_classes.txt did not match any particles in %s; using all Class2D particles",
            source,
        )

    if source is not None:
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        symlink_relative(str(source.resolve()), str(dest))
        return dest

    return _find_spa_particles_star(parameters)


def is_spa_helix_inimodel2d(parameters):
    block = parameters.get("micromon_block") or ""
    return block in SPA_HELIX_INIMODEL2D_BLOCKS


def _helix_param(parameters, key, default=None):
    """Read helix_inimodel2d_<key>, falling back to bare key."""
    for candidate in (f"helix_inimodel2d_{key}", key):
        if candidate in parameters and parameters[candidate] is not None:
            return parameters[candidate]
    return default


def _star_has_image_labels(path):
    """True when a STAR contains Relion image columns helix_inimodel2d can read."""
    path = Path(path)
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8", errors="ignore")
    return "_rlnReferenceImage" in text or "_rlnImageName" in text


def _find_class_averages_star(parameters):
    """STAR of selected 2D class averages (rlnReferenceImage), not particle stacks."""
    root = _spa_relion_root()
    candidates = [
        root / "Select" / "class_averages.star",
        Path("relion/Select/class_averages.star"),
        Path("Select/class_averages.star"),
    ]
    for path in candidates:
        if path.is_file() and _star_has_image_labels(path) and "@" in path.read_text(encoding="utf-8", errors="ignore"):
            return path
    matches = project_params.glob_in_data_ancestors(
        parameters.get("data_parent"), "relion/Select/class_averages.star"
    )
    for path in matches:
        path = Path(path)
        if path.is_file() and _star_has_image_labels(path) and "@" in path.read_text(encoding="utf-8", errors="ignore"):
            return path
    return None


def _class2d_image_relpath(path):
    """Class2D image path as seen with cwd=relion/, without resolving symlinks.

    Resolving ``relion/Class2D`` when it points at another block makes
    ``relative_to`` fail, and the fallback ``Class2D / name`` drops ``splitN``.
    """
    path = Path(path)
    parts = path.parts
    if "Class2D" in parts:
        index = len(parts) - 1 - parts[::-1].index("Class2D")
        return Path(*parts[index:])
    try:
        return path.relative_to(Path("relion"))
    except ValueError:
        return Path("Class2D") / path.name


def _latest_split_class2d_optimiser(parameters, split_index):
    """Latest Class2D optimiser for one VDAM split, local link first."""
    pattern = f"relion/Class2D/split{split_index}/run_it*_optimiser.star"
    matches = project_params.glob_in_nearest_data_ancestor(
        parameters.get("data_parent"), pattern
    )
    if matches:
        return Path(matches[-1])
    local = sorted(glob.glob(pattern))
    if local:
        return Path(local[-1])
    cwd = sorted(glob.glob(f"Class2D/split{split_index}/run_it*_optimiser.star"))
    if cwd:
        return Path(cwd[-1])
    return None


def _read_split_selected_class_nums(parameters, split_index):
    """Class numbers for one split. Does not fall back to selected_classes.txt."""
    filename = f"selected_classes_split{split_index}.txt"
    candidates = []
    for local in (
        _spa_relion_root() / "Select" / filename,
        Path("relion/Select") / filename,
        Path("Select") / filename,
    ):
        if local.is_file():
            candidates.append(local)
    candidates.extend(
        Path(path)
        for path in project_params.glob_in_nearest_data_ancestor(
            parameters.get("data_parent"), f"relion/Select/{filename}"
        )
    )
    seen = set()
    for path in candidates:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        nums = _ints_from_lines(path)
        if nums:
            return nums
    return None


def _optimiser_for_relion_cwd(optimiser):
    optimiser = Path(optimiser)
    try:
        return optimiser.relative_to(Path("relion"))
    except ValueError:
        return _class2d_image_relpath(optimiser)


def _ensure_helix_class_mrcs(parameters, optimiser):
    """Return this split's classes.mrcs, rebuilding from the webp collage if needed."""
    relion_root = Path("relion")
    optimiser_rel = _optimiser_for_relion_cwd(optimiser)
    if not relion_root.is_dir():
        return _class2d_mrcs_for_optimiser(optimiser_rel)
    cwd = os.getcwd()
    os.chdir(relion_root)
    try:
        return _ensure_class2d_class_averages(parameters, optimiser_rel)
    finally:
        os.chdir(cwd)


def _helix_reference_rows(class_nums, mrcs_rel):
    return [f"{int(class_num):08d}@{mrcs_rel} " for class_num in class_nums]


def _write_helix_split_class_average_rows(parameters, split_count):
    """One STAR row per selected class, pointing at that split's own stack."""
    rows = []
    found_optimiser = False
    missing_selection = []
    for split_index in range(1, split_count + 1):
        selected = _read_split_selected_class_nums(parameters, split_index)
        optimiser = _latest_split_class2d_optimiser(parameters, split_index)
        if optimiser is not None:
            found_optimiser = True
        if not selected:
            missing_selection.append(split_index)
            continue
        if optimiser is None:
            raise Exception(
                f"Cannot find Class2D/split{split_index}/run_it*_optimiser.star "
                "from an upstream 2D classification block"
            )
        mrcs = _ensure_helix_class_mrcs(parameters, optimiser)
        mrcs_rel = _class2d_image_relpath(mrcs)
        rows.extend(_helix_reference_rows(selected, mrcs_rel))
    if rows:
        return rows
    if not found_optimiser:
        raise Exception(
            "Cannot find Class2D run_it*_optimiser.star from an upstream 2D classification block"
        )
    names = ", ".join(f"selected_classes_split{index}.txt" for index in missing_selection)
    raise Exception(
        "No selected 2D classes for helix inimodel2d. "
        f"Expected relion/Select/{names}"
    )


def _write_helix_unsplit_class_average_rows(parameters):
    selected = _read_selected_class_nums(parameters)
    optimiser = _find_class2d_optimiser(parameters)
    if optimiser is None:
        raise Exception(
            "Cannot find Class2D run_it*_optimiser.star from an upstream 2D classification block"
        )
    mrcs = _class2d_mrcs_for_optimiser(optimiser)
    mrcs_rel = _class2d_image_relpath(mrcs)
    if not selected:
        n_classes = _star_scalar(
            optimiser.parent / optimiser.name.replace("_optimiser.star", "_model.star"),
            ("_rlnNrClasses", "_rlnNumberOfClasses"),
        )
        try:
            n_classes = int(float(n_classes)) if n_classes is not None else 0
        except (TypeError, ValueError):
            n_classes = 0
        if n_classes <= 0:
            raise Exception(
                "No selected 2D classes and cannot determine Class2D class count for helix inimodel2d"
            )
        selected = list(range(1, n_classes + 1))
    return _helix_reference_rows(selected, mrcs_rel)


def _any_split_class_selection(parameters, split_count):
    return any(
        _read_split_selected_class_nums(parameters, split_index)
        for split_index in range(1, split_count + 1)
    )


def _select_shared_split_class_average_rows(parameters, split_count):
    """Apply selected_classes.txt to every split when per-split lists are absent."""
    selected = _read_selected_class_nums(parameters)
    if not selected:
        raise Exception(
            "No selected 2D classes. Choose classes in Class Selection before running the block."
        )
    rows = []
    for split_index in range(1, split_count + 1):
        optimiser = _latest_split_class2d_optimiser(parameters, split_index)
        if optimiser is None:
            raise Exception(
                f"Cannot find Class2D/split{split_index}/run_it*_optimiser.star "
                "from an upstream 2D classification block"
            )
        mrcs = _ensure_helix_class_mrcs(parameters, optimiser)
        rows.extend(_helix_reference_rows(selected, _class2d_image_relpath(mrcs)))
    return rows


def _write_class_average_star(dest, rows):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "",
        "# version 50001",
        "",
        "data_",
        "",
        "loop_ ",
        "_rlnReferenceImage #1 ",
        *rows,
    ]
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote %s class average(s) to %s", len(rows), dest)
    return dest


def _write_select_class_averages_star(parameters):
    """Replace Select/class_averages.star with the classes in selected_classes.txt.

    Manual selection only rewrote particles.star, so a previous ranker file
    could still list a different set of class averages. Split jobs that only
    have the shared class list use that list for every split stack.
    """
    split_count = upstream_class2d_split_count(parameters)
    if split_count > 1 and _any_split_class_selection(parameters, split_count):
        rows = _write_helix_split_class_average_rows(parameters, split_count)
    elif split_count > 1:
        rows = _select_shared_split_class_average_rows(parameters, split_count)
    else:
        selected = _read_selected_class_nums(parameters)
        if not selected:
            raise Exception(
                "No selected 2D classes. Choose classes in Class Selection before running the block."
            )
        rows = _write_helix_unsplit_class_average_rows(parameters)
    return _write_class_average_star(Path("relion/Select/class_averages.star"), rows)


def _write_helix_class_averages_star(parameters, dest):
    """Build a class-average STAR from selected classes and the latest Class2D stacks."""
    split_count = upstream_class2d_split_count(parameters)
    if split_count > 1:
        rows = _write_helix_split_class_average_rows(parameters, split_count)
    else:
        rows = _write_helix_unsplit_class_average_rows(parameters)
    return _write_class_average_star(dest, rows)


def _helix_input_star_relative_to_relion(averages):
    averages = Path(averages).resolve()
    relion_root = Path("relion").resolve()
    try:
        return str(averages.relative_to(relion_root))
    except ValueError:
        return str(averages)


def _helix_mrc_angpix(path):
    """Å/pixel from an MRC/MRCS header, or None if unreadable."""
    try:
        pixels = _relion_map_pixels(path)
    except (OSError, ValueError, TypeError, KeyError):
        return None
    angpix = float(pixels[0])
    return angpix if angpix > 0 and np.isfinite(angpix) else None


def _helix_first_stack_path(star_path):
    """First ImageName/ReferenceImage stack path from a class-average STAR."""
    star_path = Path(star_path)
    if not star_path.is_file():
        return None
    preferred = None
    fallback = None
    for row in _iter_star_loop_rows(star_path, "data_"):
        for label in ("_rlnImageName", "_rlnReferenceImage"):
            token = row.get(label)
            if not token:
                continue
            name = token.split("@", 1)[-1].strip().strip("'\"")
            if not name.lower().endswith((".mrcs", ".mrc")):
                continue
            if label == "_rlnImageName" and preferred is None:
                preferred = name
            elif fallback is None:
                fallback = name
        if preferred is not None:
            break
    name = preferred or fallback
    if not name:
        return None
    try:
        absolute = _absolutize_relion_image(name, star_path)
    except (OSError, ValueError, FileNotFoundError):
        return None
    path = Path(absolute.split("@", 1)[-1])
    return path if path.is_file() else None


def _helix_angpix_from_star(path):
    """Pixel size from Relion optics / model scalars in a STAR file."""
    path = Path(path)
    if not path.is_file():
        return None
    for label in ("_rlnImagePixelSize", "_rlnPixelSize"):
        raw = _star_scalar(path, {label})
        if raw is None:
            continue
        try:
            angpix = float(raw)
        except (TypeError, ValueError):
            continue
        if angpix > 0 and np.isfinite(angpix):
            return angpix
    for block in ("data_optics", "data_model_general", "data_"):
        try:
            rows = _iter_star_loop_rows(path, block)
        except Exception:
            continue
        for row in rows:
            for label in ("_rlnImagePixelSize", "_rlnPixelSize"):
                raw = row.get(label)
                if raw is None:
                    continue
                try:
                    angpix = float(raw)
                except (TypeError, ValueError):
                    continue
                if angpix > 0 and np.isfinite(angpix):
                    return angpix
            break
    return None


def _helix_angpix_from_images(parameters):
    """Pixel size from class-average stack header or upstream Relion optics."""
    averages = _find_class_averages_star(parameters)
    if averages is not None:
        stack = _helix_first_stack_path(averages)
        if stack is not None:
            angpix = _helix_mrc_angpix(stack)
            if angpix is not None:
                return angpix
        angpix = _helix_angpix_from_star(averages)
        if angpix is not None:
            return angpix
    parent = parameters.get("data_parent")
    patterns = (
        "relion/Class2D/run_it*_model.star",
        "relion/Extract/particles.star",
        "relion/Select/particles.star",
    )
    for pattern in patterns:
        matches = project_params.glob_in_nearest_data_ancestor(parent, pattern)
        if not matches:
            local = sorted(glob.glob(pattern))
            matches = local
        for path in reversed(matches):
            angpix = _helix_angpix_from_star(path)
            if angpix is not None:
                return angpix
    return None


def _helix_angpix_from_extract_bins(parameters):
    """Last-resort angpix from scope_pixel × data_bin × extract_bin."""
    pixel = parameters.get("scope_pixel")
    if pixel in (None, "", 0, "0"):
        pixel = _lookup_param_in_ancestors(parameters, "scope_pixel")
    if pixel in (None, "", 0, "0"):
        return None
    data_bin = parameters.get("data_bin") or _lookup_param_in_ancestors(parameters, "data_bin") or 1
    extract_bin = parameters.get("extract_bin") or _lookup_param_in_ancestors(parameters, "extract_bin") or 1
    try:
        data_bin = float(data_bin)
    except (TypeError, ValueError):
        data_bin = 1.0
    try:
        extract_bin = float(extract_bin)
    except (TypeError, ValueError):
        extract_bin = 1.0
    if data_bin <= 0:
        data_bin = 1.0
    if extract_bin <= 0:
        extract_bin = 1.0
    return float(pixel) * data_bin * extract_bin


def _helix_angpix(parameters):
    """Pixel size for --angpix.

    Explicit helix_inimodel2d_angpix (>0) wins. Otherwise read the class-average
    stack header or Relion optics (rlnImagePixelSize). scope_pixel×bins is last.
    """
    angpix = _helix_param(parameters, "angpix")
    try:
        angpix = float(angpix) if angpix is not None else -1.0
    except (TypeError, ValueError):
        angpix = -1.0
    if angpix > 0:
        return angpix
    for candidate in (
        _helix_angpix_from_images(parameters),
        _helix_angpix_from_extract_bins(parameters),
    ):
        if candidate is not None and candidate > 0 and np.isfinite(candidate):
            return float(candidate)
    raise Exception(
        "Pixel size is required: set helix_inimodel2d_angpix, or provide class "
        "averages / Relion optics / scope_pixel"
    )


def _helix_loop_column_values(path, label):
    """Return data values for a Relion loop_ column such as _rlnEstimatedResolution."""
    path = Path(path)
    if not path.is_file():
        return []
    labels = []
    values = []
    in_loop = False
    with open(path, encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            trimmed = line.strip()
            if trimmed.startswith("data_"):
                in_loop = False
                labels = []
                continue
            if trimmed == "loop_":
                in_loop = True
                labels = []
                continue
            if in_loop and trimmed.startswith("_"):
                labels.append(trimmed.split()[0])
                continue
            if in_loop and labels and trimmed and not trimmed.startswith("#"):
                if label not in labels:
                    continue
                parts = trimmed.split()
                idx = labels.index(label)
                if idx < len(parts):
                    values.append(parts[idx])
    return values


def _helix_resolution_history(job_dir):
    """Estimated resolution vs iteration from helix inimodel2d STAR files."""
    iterations = []
    resolutions = []
    for path in sorted(Path(job_dir).glob("run_it*.star"), key=lambda item: item.name):
        match = re.match(r"run_it(\d+)\.star$", path.name)
        if not match:
            continue
        values = []
        for raw in _helix_loop_column_values(path, "_rlnEstimatedResolution"):
            try:
                values.append(float(raw))
            except (TypeError, ValueError):
                continue
        if not values:
            continue
        iterations.append(int(match.group(1)))
        resolutions.append(float(np.mean(values)))
    return {"iterations": iterations, "resolutions": resolutions}


def _helix_particles_star(parameters):
    """Selected-class particles for orientation/defocus/statistics plots."""
    found = _find_nonempty_select_particles(parameters)
    if found is not None:
        return found
    return _find_spa_particles_star(parameters)


def _helix_class_average_count(parameters, averages=None):
    """How many 2D class averages helix inimodel2d is reconstructing from."""
    selected = _read_selected_class_nums(parameters)
    if selected:
        return len(selected)
    averages = averages or _find_class_averages_star(parameters)
    if averages is None:
        return 0
    count = 0
    for row in _iter_star_loop_rows(Path(averages), "data_"):
        if row.get("_rlnImageName") or row.get("_rlnReferenceImage"):
            count += 1
    return count


def _load_helix_inimodel2d_plots(name, parameters):
    """Build Relion plot payloads from selected particles plus helix resolution history."""
    plots, metadata, _ = _empty_reconstruction_payload()
    particle_star = _helix_particles_star(parameters)
    if particle_star is not None:
        try:
            loaded_plots, loaded_metadata = plot.load_reconstruction_plots_from_star(
                str(particle_star),
                name,
                is_tomo=False,
                mcore=False,
                optics_fallback=_scope_optics_fallback(parameters),
            )
            if loaded_plots is not None:
                plots = loaded_plots
            if loaded_metadata is not None:
                metadata = loaded_metadata
        except Exception as exc:
            logger.warning(
                "Helix inimodel2d reconstruction plots failed for %s: %s",
                particle_star,
                exc,
            )
    plots = dict(plots)
    plots["relion_resolution_history"] = _helix_resolution_history(Path("HelixInimodel2d"))
    # Block cards show class-average count, not particle count.
    n_classes = float(_helix_class_average_count(parameters))
    metadata = dict(metadata)
    metadata["particles_total"] = n_classes
    metadata["particles_used"] = n_classes
    return plots, metadata


def _helix_map_radius(parameters):
    """Map montage radius in pixels for helix inimodel2d 3D volumes.

    Do not crop from mask/particle diameter for the website collage: return 0 so
    ``build_map_montage`` keeps nearly the full box.
    """
    return 0


def _helix_last_iteration(job_dir, parameters=None):
    iterations = []
    for path in Path(job_dir).glob("run_it*.star"):
        match = re.match(r"run_it(\d+)\.star$", path.name)
        if match:
            iterations.append(int(match.group(1)))
    if iterations:
        return max(iterations)
    try:
        return int(_helix_param(parameters or {}, "iter", 1) or 1)
    except (TypeError, ValueError):
        return 1


def _publish_ready_helix_inimodel2d_maps(
    parameters, published_maps, final=False, resolution_tracker=None, log_state=None
):
    """Copy helix 3D maps into frealign/maps and register them with the website."""
    job_dir = Path("HelixInimodel2d")
    maps = [
        path
        for path in sorted(job_dir.glob("run_class*_rec3d.mrc"))
        if _mrc_volume_is_complete(path)
    ]
    if not maps:
        if final:
            raise FileNotFoundError(
                "Helix inimodel2d did not write HelixInimodel2d/run_class*_rec3d.mrc"
            )
        return

    # rec3d is written once, at the end; never publish or pass on a diverged map.
    for map_path in maps:
        if str(map_path.resolve()) in published_maps:
            continue
        problem = _relion_map_value_problem(map_path)
        if problem:
            if not final:
                return
            raise Exception(
                f"relion_helix_inimodel2d wrote an unusable map {map_path}: {problem}. "
                "Its 2D reconstruction diverged for this geometry. Change Search size "
                "(advanced, for example 7) or Max resolution and run again."
            )

    iteration = _helix_last_iteration(job_dir, parameters)
    radius = _helix_map_radius(parameters)
    dataset_name = Path.cwd().parent.stem
    sample_name = f"{dataset_name}_r01_{iteration:02d}"
    plots, metadata = _load_helix_inimodel2d_plots(sample_name, parameters)
    for map_path in maps:
        key = str(map_path.resolve())
        if key in published_maps:
            continue
        match = re.search(r"run_class(\d+)_rec3d", map_path.name)
        class_num = int(match.group(1)) if match else 1
        _publish_initial_model_map(
            str(map_path),
            class_num,
            iteration,
            radius,
            resolution_tracker=None,
            log_state=log_state,
            plots=plots,
            metadata=metadata,
        )
        published_maps.add(key)
        logger.info("Published helix inimodel2d map %s (class %s, iteration %s)", map_path, class_num, iteration)


def _helix_inimodel2d_output_problem(averages, maps):
    """Describe a numerically exploded helix map, or return ``None``.

    ``relion_helix_inimodel2d`` randomly positions the input classes when it
    initialises a run.  With a small cropped class stack, some random starts
    finish successfully but write volumes whose density is many orders of
    magnitude larger than a usable reconstruction.  Relion still writes its
    success marker in that case, so file completeness alone is not enough.

    Compare the MRC header statistics with the input class stack.  The generous
    relative and absolute limits avoid imposing a particular normalisation on
    valid data while catching the observed runaway back-projections.
    """
    stack = _helix_first_stack_path(averages)
    try:
        source = mrc.readHeaderFromFile(stack) if stack is not None else {}
    except Exception:
        source = {}

    def finite_header_value(header, key, default=0.0):
        try:
            value = abs(float(header.get(key, default)))
        except (TypeError, ValueError):
            return default
        return value if np.isfinite(value) else default

    source_rms = finite_header_value(source, "rms")
    source_peak = max(
        finite_header_value(source, "amin"),
        finite_header_value(source, "amax"),
    )
    rms_limit = max(1.0, 10.0 * source_rms)
    peak_limit = max(100.0, 10.0 * source_peak)

    for path in maps:
        try:
            header = mrc.readHeaderFromFile(path)
        except Exception as exc:
            return f"cannot read {path}: {exc}"
        rms = finite_header_value(header, "rms", float("inf"))
        peak = max(
            finite_header_value(header, "amin", float("inf")),
            finite_header_value(header, "amax", float("inf")),
        )
        if not np.isfinite(rms) or not np.isfinite(peak):
            return f"{path} has non-finite density statistics"
        if rms > rms_limit or peak > peak_limit:
            return (
                f"{path} has an implausible density range "
                f"(RMS {rms:.6g}, peak {peak:.6g}; limits "
                f"{rms_limit:.6g} and {peak_limit:.6g})"
            )
        # The header can be stale; also check the data itself (NaN, inf, > 1e10).
        problem = _relion_map_value_problem(path)
        if problem:
            return f"{path}: {problem}"
    return None


def _clear_helix_inimodel2d_run_outputs(job_dir):
    """Remove only Relion's retryable run products, preserving the input STAR."""
    job_dir = Path(job_dir)
    for pattern in ("run_*", "RELION_JOB_EXIT_SUCCESS", "RELION_JOB_EXIT_FAILURE"):
        for path in job_dir.glob(pattern):
            if path.is_file() or path.is_symlink():
                path.unlink()


def helix_inimodel2d(parameters):
    """Run relion_helix_inimodel2d on selected 2D class averages (no split/merge)."""
    _enable_cuda_cache_disable()
    os.makedirs("relion/HelixInimodel2d", exist_ok=True)
    _clear_relion_pipeline_control("relion/HelixInimodel2d")
    _link_relion_subfolder(parameters, "Class2D")
    _link_relion_subfolder(parameters, "Extract")
    _link_relion_subfolder(parameters, "Select")
    _restore_helix_selected_classes(parameters)

    crossover = _helix_param(parameters, "crossover_distance")
    if crossover in (None, "", 0, "0"):
        raise Exception("Crossover distance is required for relion_helix_inimodel2d")

    averages = _find_class_averages_star(parameters)
    if averages is None:
        averages = _write_helix_class_averages_star(
            parameters, Path("relion/HelixInimodel2d/class_averages.star")
        )
    if not _star_has_image_labels(averages):
        raise Exception(
            f"{averages} has no rlnReferenceImage or rlnImageName. "
            "relion_helix_inimodel2d needs 2D class averages, not a particle STAR."
        )

    threads = parameters.get("slurm_relion_tasks") or 1

    values = [
        "crossover_distance",
        "iter",
        "K",
        "maxres",
        "search_shift",
        "search_angle",
        "step_angle",
        "sym",
        "smear",
        "random_seed",
        "search_size",
        "mask_diameter",
    ]
    strings = ["iniref"]
    booleans = ["only_make_3d"]
    input_star = _helix_input_star_relative_to_relion(averages)
    cwd = os.getcwd()
    os.chdir("relion")
    try:
        published_maps = set()
        configured_seed = _helix_param(parameters, "random_seed", -1)
        try:
            configured_seed = int(configured_seed)
        except (TypeError, ValueError):
            configured_seed = -1
        # Respect an explicit seed.  Clock-seeded runs get deterministic retry
        # seeds because retrying -1 within the same second can repeat the same
        # unstable random initialisation.
        seeds = [configured_seed] if configured_seed >= 0 else [-1, 0, 1, 2]
        last_problem = None
        for attempt, seed in enumerate(seeds, start=1):
            attempt_parameters = dict(parameters)
            attempt_parameters["helix_inimodel2d_random_seed"] = seed
            opts = build_command_options(
                attempt_parameters,
                "helix_inimodel2d",
                values,
                booleans,
                strings,
                style="_",
            )
            opts += f" --angpix {_helix_angpix(parameters)}"
            command = (
                f"{get_relion_path(parameters)}/relion_helix_inimodel2d"
                f"{opts}"
                f" --i {input_star}"
                f" --o HelixInimodel2d/run"
                f" --j {int(threads)}"
                f" --pipeline_control HelixInimodel2d/"
            )
            if attempt > 1:
                _clear_helix_inimodel2d_run_outputs("HelixInimodel2d")
            _clear_relion_pipeline_control("HelixInimodel2d")
            logger.info(
                "Helix inimodel2d attempt %s/%s (random seed %s): %s",
                attempt,
                len(seeds),
                seed,
                command,
            )

            resolution_tracker = _new_relion_resolution_tracker()
            log_state = _new_relion_command_log_state()
            try:
                # No live publishing: rec3d is written only at the end, and a map
                # published here could be rejected below and then, sharing its
                # path, keep the retry's good map from being published.
                _stream_relion_shell_command(
                    command,
                    lambda line: None,
                    resolution_tracker,
                    log_state,
                )
            except local_run.ShellCommandError as exc:
                # A crash (segfault, double free) comes from the same unstable
                # random start as an exploded map: try the next seed. Any other
                # failure (bad option, missing input, out of memory, Relion's
                # failure marker) is not helped by another seed.
                if not exc.crashed:
                    raise
                last_problem = str(exc)
            else:
                maps = [
                    path
                    for path in sorted(Path("HelixInimodel2d").glob("run_class*_rec3d.mrc"))
                    if _mrc_volume_is_complete(path)
                ]
                last_problem = _helix_inimodel2d_output_problem(input_star, maps) if maps else (
                    "Relion did not write a complete run_class*_rec3d.mrc"
                )
            if last_problem is None:
                _publish_ready_helix_inimodel2d_maps(
                    parameters,
                    published_maps,
                    final=True,
                    resolution_tracker=resolution_tracker,
                    log_state=log_state,
                )
                break
            if attempt < len(seeds):
                logger.warning(
                    "Helix inimodel2d attempt %s was unusable: %s; retrying",
                    attempt,
                    last_problem,
                )
        else:
            tried = "1 attempt" if len(seeds) == 1 else f"{len(seeds)} attempts"
            raise RuntimeError(
                f"relion_helix_inimodel2d gave no usable map in {tried} "
                f"(random seed {', '.join(str(s) for s in seeds)}). "
                f"Last problem: {last_problem}. "
                "Its 2D reconstruction is unstable for this geometry. Change Search size "
                "(advanced, for example 7) or Max resolution and run again."
            )
    finally:
        os.chdir(cwd)
    return 0


def _find_nonempty_select_particles(parameters):
    return _find_select_particles_star(parameters)


def _find_spa_particles_star(parameters):
    """Locate selected or extracted particles for SPA Relion InitialModel."""
    root = _spa_relion_root()
    local_first = root / "particles.star"
    if local_first.is_file() and _star_particle_count(local_first) > 0:
        return local_first
    patterns = (
        str(root / "Select3D" / "particles.star"),
        "relion/Select3D/particles.star",
        "Select3D/particles.star",
        str(root / "Select" / "particles.star"),
        str(root / "Select" / "job001" / "particles.star"),
        "relion/Select/particles.star",
        "relion/Select/job001/particles.star",
        "Select/particles.star",
        str(root / "Class2D" / "run_it*_data.star"),
        "relion/Class2D/run_it*_data.star",
        "Class2D/run_it*_data.star",
        str(root / "Extract" / "particles.star"),
        "relion/Extract/particles.star",
        "Extract/particles.star",
    )
    for pattern in patterns:
        local = [Path(path) for path in sorted(glob.glob(pattern)) if _star_particle_count(path) > 0]
        if local:
            return local[-1]
        ancestor_pattern = pattern if pattern.startswith("relion/") else f"relion/{pattern}"
        found = _nearest_ancestor_particles_star(parameters, ancestor_pattern)
        if found is not None:
            return found
    return None


def _spa_particles_arg(parameters):
    """Return a Relion --i path relative to the relion/ working directory.

    Relion treats '@' in --i as stack indexing (N@file.mrcs), so never pass an
    absolute path — project directories often contain user@host.
    """
    particles = _materialize_spa_particles_star(parameters)
    if particles is None:
        raise Exception(
            "Cannot find particles.star from an upstream 2D Classification or Class Selection block"
        )
    if _star_particle_count(particles) <= 0:
        raise Exception(
            f"{particles} does not contain any particles. "
            "Select 2D classes in Class Selection, or connect this block directly to 2D Classification."
        )
    particles = Path(particles).resolve()
    cwd = Path.cwd().resolve()
    try:
        relative = particles.relative_to(cwd)
        return str(relative)
    except ValueError:
        pass
    dest = _own_relion_subfolder("Select") / "particles.star"
    if dest.exists() or dest.is_symlink():
        if dest.resolve() == particles:
            return "Select/particles.star"
        dest.unlink()
    symlink_relative(str(particles), str(dest))
    return "Select/particles.star"


def validate_tomo_relion_upstream(parameters):
    """Ensure upstream calculate-reconstruction outputs and particle dimensions are available."""
    from pyp.extract.tomo_extract import _volumes_has_particles
    from pyp.inout.metadata.core import find_upstream_refinement_parfile

    # Picking volumes tables are header-only since extraction left picking; only a
    # table with particle rows can feed the export.
    volumes = [
        path
        for path in project_params.glob_in_data_ancestors(
            parameters.get("data_parent"), "frealign/*_original_volumes.txt"
        )
        if _volumes_has_particles(path)
    ]
    local_volumes = Path("frealign") / f"{parameters['data_set']}_original_volumes.txt"
    relion_star = project_params.glob_in_data_ancestors(
        parameters.get("data_parent"), "relion/matching_optimisation_set.star"
    )
    if (
        not volumes
        and not (local_volumes.exists() and _volumes_has_particles(local_volumes))
        and not relion_star
        and not (Path("relion") / "matching_optimisation_set.star").exists()
        and not find_upstream_refinement_parfile(parameters, parents_only=True)
    ):
        parent = project_params.primary_data_parent(parameters.get("data_parent") or "")
        raise Exception(
            "Cannot find particle alignments upstream: no refined parameter file "
            "(frealign/maps/*_r01_??.bz2), no relion/matching_optimisation_set.star and no "
            "frealign/*_original_volumes.txt with particles. "
            f"The upstream block {Path(parent).name if parent else '(none)'} has no usable outputs; "
            "run it first."
        )

    if not parameters.get("particle_rad"):
        raise Exception(
            "Particle radius must be set in the particle tab or inherited from upstream reconstruction"
        )

    if not parameters.get("extract_box"):
        raise Exception(
            "Box size is required for Relion export; set extract_box or inherit "
            "tomo_ext_size from an upstream block"
        )


def validate_tomo_relion_picking(parameters):
    """Backward-compatible alias for validate_tomo_relion_upstream."""
    return validate_tomo_relion_upstream(parameters)


RELION_JOB_OUTPUT_DIRS = frozenset(
    {
        "Refine3D",
        "InitialModel",
        "Class2D",
        "Class3D",
        "Init3D",
        "PostProcess",
        "Polish3D",
        "LocalRefine3D",
    }
)


def _particles_star_uses_warp_paths(relion_dir):
    """True when Relion particle ImageNames point into warp_tiltseries/particleseries."""
    relion_dir = Path(relion_dir)
    candidates = []
    ios = relion_dir / "matching_optimisation_set.star"
    if ios.is_file():
        try:
            stored = _star_scalar(ios, ("_rlnTomoParticlesFile",))
            resolved = _resolve_optimisation_set_member(relion_dir, stored)
            if resolved is not None:
                candidates.append(resolved)
        except OSError:
            pass
    candidates.extend(sorted(relion_dir.glob("*_particles.star")))
    matching = relion_dir / "matching.star"
    if matching.is_file():
        candidates.append(matching)

    seen = set()
    for star in candidates:
        star = Path(star)
        key = str(star.resolve()) if star.exists() else str(star)
        if key in seen or not star.is_file():
            continue
        seen.add(key)
        try:
            sample = star.read_text(encoding="utf-8", errors="ignore")[:16384]
        except OSError:
            continue
        if "warp_tiltseries" in sample or "particleseries" in sample:
            return True
    return False


def _link_upstream_warp_assets_for_relion_export(parameters, relion_dir):
    """Ensure Warp companion folders exist when Relion STAR came from ts_export_particles."""
    from pyp.postprocess import warptools

    needs_warp = _particles_star_uses_warp_paths(relion_dir)
    if not needs_warp:
        # Fall back to parent export method when STAR content is unavailable yet.
        method = warptools.extract_particle_export_method(parameters)
        if method != "warp":
            for root in project_params.iter_data_ancestor_roots(
                parameters.get("data_parent") or ""
            ):
                if not root:
                    continue
                parent = project_params.load_parameters(root)
                if not parent or parent == 0:
                    continue
                if warptools.extract_particle_export_method(parent) == "warp":
                    needs_warp = True
                    break
        else:
            needs_warp = True
    if not needs_warp:
        return

    warptools.link_upstream_warp_assets_for_relion(parameters)


def relion_tomo_refinement_inputs_ready(relion_dir="relion"):
    """Return True when tomography Relion Refine3D inputs are available."""
    relion_dir = Path(relion_dir)
    if glob.glob(str(relion_dir / "stacks" / "*.mrcs")):
        return True
    # Warp-exported particles are referenced from matching_optimisation_set.star,
    # not as native relion/stacks/*.mrcs (same inputs as initial refinement).
    return (relion_dir / "matching_optimisation_set.star").is_file()


def link_upstream_relion_tomo(parameters):
    """Symlink Relion tomography STAR inputs from upstream blocks into relion/."""
    relion_dir = Path("relion")
    relion_dir.mkdir(exist_ok=True)

    if (relion_dir / "matching_optimisation_set.star").exists():
        return

    matches = project_params.glob_in_nearest_data_ancestor(
        parameters.get("data_parent"), "relion/matching_optimisation_set.star", skip_start=True
    )
    if not matches:
        raise FileNotFoundError(
            "Cannot find relion/matching_optimisation_set.star in upstream blocks"
        )

    upstream_relion = Path(matches[-1]).parent
    for src in upstream_relion.iterdir():
        if src.name in RELION_JOB_OUTPUT_DIRS:
            continue
        dst = relion_dir / src.name
        if dst.exists():
            continue
        symlink_relative(str(src.resolve()), str(dst))


def _symlink_upstream_relion_subtree(parameters, relative_path):
    """Symlink a relion/ subdirectory from upstream when missing locally."""
    local = Path(relative_path)
    if local.exists():
        return
    found = project_params.find_in_data_ancestors(
        parameters.get("data_parent"), *relative_path.split("/")
    )
    if found is None:
        matches = project_params.glob_in_nearest_data_ancestor(
            parameters.get("data_parent"), relative_path.rstrip("/") + "/*", skip_start=True
        )
        if not matches:
            return
        found = Path(matches[-1]).parent
    local.parent.mkdir(parents=True, exist_ok=True)
    symlink_relative(str(Path(found).resolve()), str(local))



_RELION_OPT_SET_FAMILIES = ("Class3D", "Refine3D", "InitialModel")
_CLASS3D_IOS_NAME = "class3d_input_optimisation_set.star"
_CLASS3D_PARTICLES_NAME = "class3d_input_particles.star"
_WORKING_OPT_SET_NAME = "working_optimisation_set.star"


def _tomo_data_ancestors(parameters):
    """Data roots in workflow distance order, excluding this running block."""
    current = Path.cwd().resolve()
    if current.name == "relion":
        current = current.parent
    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent") or ""):
        root = Path(root).resolve()
        if root not in (current, current / "relion"):
            yield root


def _resolve_tomo_initial_model_handoff(root, raw_ios, parameters):
    """Resolve a ready aligned map/IOS pair for one InitialModel producer."""
    job_dir = Path(root) / "relion/InitialModel/job001"
    state = job_dir / initial_model.STATE
    # A state-less producer is legacy; its raw map/IOS fallback does not have
    # settings provenance to compare. New producers must match effective
    # settings, including values inherited through schema/legacy aliases.
    settings = _tomo_initial_model_settings(parameters) if state.is_file() else None
    return initial_model.resolve(job_dir, raw_ios, settings)


def _tomo_angular_policy(command):
    """Effective fresh-search support, using native sigma_ang precedence."""
    tokens = shlex.split(command)

    def number(flag, default):
        positions = [index for index, token in enumerate(tokens) if token == flag]
        if any(index + 1 == len(tokens) for index in positions):
            raise ValueError(f"Missing angular-search value for {flag}")
        values = [tokens[index + 1] for index in positions]
        if len(set(values)) > 1:
            raise ValueError(f"Conflicting angular-search options for {flag}")
        value = float(values[0]) if values else default
        if not math.isfinite(value):
            raise ValueError(f"Invalid angular-search option {flag}")
        return value

    common = number("--sigma_ang", -1)
    widths = [number("--sigma_" + angle, -1) for angle in ("rot", "tilt", "psi")]
    active = [axis for axis, width in zip(("Rot", "Tilt", "Psi"), widths)
              if common > 0 or width > 0]
    automatic = any(flag in tokens for flag in ("--auto_refine", "--auto_sampling"))
    auto_local = (automatic and
                  number("--healpix_order", 2) >= number("--auto_local_healpix_order", 4))
    if auto_local or "--relax_sym" in tokens:
        active = ["Rot", "Tilt", "Psi"]
    # These modes select native NOPRIOR even when width flags remain present.
    # They are still restricted starts for a new reference.
    if any(flag in tokens for flag in ("--skip_align", "--skip_rotate", "--only_sample_tilt")):
        active = []
    return {"tokens": tokens, "active": active,
            "automatic": automatic,
            "fixed": "--keep_priors_fixed" in tokens,
            "restricted": any(flag in tokens for flag in (
                "--skip_align", "--skip_rotate", "--only_sample_tilt", "--relax_sym",
            ))}


def _validate_tomo_reference_start(parameters, reference, command, source_ios=None):
    """Register a new reference with free spin and the original normal priors.

    Membrane priors assume the reference's directed +Z is the intended normal.
    The user inspects/corrects that orientation; symmetry alone cannot select it.
    """
    if not _is_tomo_relion_context(parameters):
        return
    policy = _tomo_angular_policy(command)
    tokens = policy["tokens"]
    command_ios = None
    if "--ios" in tokens:
        ios_index = tokens.index("--ios") + 1
        if ios_index == len(tokens):
            raise ValueError("Missing tomography --ios input")
        command_ios = tokens[ios_index]
        _validate_tomo_fixed_priors(parameters, command_ios, policy=policy)
    if not reference:
        return
    reference = Path(reference).resolve()
    job_dir = next(
        (parent for parent in reference.parents
         if parent.parent.name == "InitialModel"
         and (parent / initial_model.STATE).is_file()),
        None,
    )
    # A separately saved/rotated reference has no InitialModel path. Its
    # particle input still identifies the source, including before recentering.
    prepared_ios = source_ios or command_ios
    if job_dir is None and prepared_ios and Path(prepared_ios).is_file():
        particles = _resolved_tomo_ios_members(prepared_ios)["_rlnTomoParticlesFile"]
        job_dir = next(
            (parent for parent in Path(particles).resolve().parents
             if parent.parent.name == "InitialModel"
             and (parent / initial_model.STATE).is_file()),
            None,
        )
    import json

    if job_dir is None:
        return
    state = json.loads((job_dir / initial_model.STATE).read_text())
    if state.get("particle_policy") != "reference_only":
        return
    # A new upright reference may still differ by a spin around its normal.
    # Tilt/Psi priors remain meaningful; Rot must be free for registration.
    if "Rot" in policy["active"] or policy["restricted"]:
        raise ValueError(
            "This ab-initio block supplies a new reference and the original particle inputs. "
            "Start with a global angular search that leaves Rot free. Membrane Tilt/Psi priors "
            "may be retained when the reference's +Z matches the directed membrane normal. "
            "Use fitted downstream poses and their matching reference for later local or fixed-pose searches."
        )
    # Native auto-local sampling later activates Rot. A defined fixed centre
    # from the original spin frame would then override the fitted Rot, even
    # though Rot is unconstrained at the start of this run.
    if policy["fixed"] and policy["automatic"] and command_ios:
        data = _resolved_tomo_ios_members(command_ios)["_rlnTomoParticlesFile"]
        particles = pyp_metadata._particle_table_from_star_tables(
            pyp_metadata.parse_star_tables(str(data))
        )
        if "rlnAngleRotPrior" in particles:
            values = particles["rlnAngleRotPrior"].to_numpy(dtype=float)
            if not ((values > 998.99) & (values < 999.01)).all():
                raise ValueError(
                    "Fixed auto-refinement/auto-sampling against a new reference requires "
                    "rlnAngleRotPrior to be absent or 999, so later local searches use the fitted Rot. "
                    "Prepare a separate compatible input without old Rot centres, or first register "
                    "globally in Class3D and supply Rot centres in that registered frame. "
                    "Original priors were not changed."
                )


def _published_aligned_initial_model_dir(maps_dir, job_dir, name, class_num, iteration):
    """Return a prior aligned directory only when its published map/data pair matches."""
    maps_dir = Path(maps_dir)
    job_dir = Path(job_dir).resolve()
    map_link = maps_dir / f"{name}.mrc"
    data_link = maps_dir / f"{name}_data.star"
    try:
        published_map = map_link.resolve(strict=True)
        published_data = data_link.resolve(strict=True)
    except (OSError, RuntimeError):
        return None

    symmetry_root = job_dir / "symmetry"
    try:
        published_data.relative_to(symmetry_root)
    except ValueError:
        return None
    expected_data = published_data.parent / f"run_it{iteration:03d}_data.star"
    expected_map = published_data.parent / f"run_it{iteration:03d}_class{class_num:03d}.mrc"
    if published_data != expected_data or published_map != expected_map:
        return None
    return published_data.parent


def _owned_tomo_outputs(root, pattern):
    """Ignore inherited symlink trees when identifying a block's own output."""
    return [path for path in root.glob(pattern)
            if path.is_file() and root in path.resolve().parents]


def _tomo_class3d_data_star(parameters, iteration):
    for root in _tomo_data_ancestors(parameters):
        parent = _load_block_parameters(root) or {}
        found = _owned_tomo_outputs(root, "relion/Class3D/*/run*_data.star")
        is_class3d = _relion_ref_family_for_block(parent.get("micromon_block")) == "Class3D"
        if not found and not is_class3d:
            continue
        if iteration is not None:
            found = [path for path in found if _class3d_iteration_from_name(path) == iteration]
        found = [path for path in found if not _is_relion_iteration_zero(path)]
        if not found:
            return None
        chosen = max(found, key=_class3d_iteration_from_name)
        if _star_particle_count(chosen) <= 0:
            raise ValueError(f"The nearest Class3D particle table is empty: {chosen}")
        return chosen
    return None


def _tomo_particle_optimisation_set(parameters):
    """Nearest supported TOMO producer owns membership, images and particle input.

    Block type resolves inherited family folders. An incomplete newest producer
    stops here; it must never expose a distant older population as a fallback.
    InitialModel supplies its preserved input poses/priors with a new reference;
    other 3D producers supply their latest fitted poses.
    """
    from pyp.extract.tomo_extract import is_particle_picker

    for root in _tomo_data_ancestors(parameters):
        parent = _load_block_parameters(root) or {}
        block = parent.get("micromon_block", "")
        if is_particle_picker(block):
            return None
        family = _relion_ref_family_for_block(block) or _relion_ref_family_from_dirname(root.name)
        if family in _RELION_OPT_SET_FAMILIES:
            families = [family]
        else:
            families = [name for name in _RELION_OPT_SET_FAMILIES
                        if _owned_tomo_outputs(root, f"relion/{name}/*/run*_optimisation_set.star")]
        native_block = block not in CLASS3D_SELECT_BLOCKS + (
            "tomo-stack-extract", "tomo_stack_extract",
        )
        if not families and native_block:
            from pyp.inout.metadata.core import _latest_refined_parfile_in

            if _latest_refined_parfile_in(str(root)) is not None:
                return None  # A newer native refinement retains the native export route.
        select = root / "relion/Select3D/optimisation_set.star"
        matching = root / "relion/matching_optimisation_set.star"
        if block in CLASS3D_SELECT_BLOCKS:
            generation, _ = _committed_select3d(select.parent)
            chosen = generation / "optimisation_set.star"
        elif block in ("tomo-stack-extract", "tomo_stack_extract"):
            chosen = matching
        elif families:
            if len(families) > 1:
                raise ValueError(f"Cannot identify the particle producer in {root}: {families}")
            if families == ["Refine3D"]:
                job = root / "relion/Refine3D/job001"
                refinement_state.completed_source(job)
                return job / "run_optimisation_set.star"
            found = _owned_tomo_outputs(root, f"relion/{families[0]}/*/run*_optimisation_set.star")
            found = [path for path in found if not _is_relion_iteration_zero(path)]
            if not found:
                raise FileNotFoundError(f"No completed particle iteration in {root}")
            chosen = max(found, key=_optimisation_set_iteration)
        elif select.is_file() and root in select.resolve().parents:
            generation, _ = _committed_select3d(select.parent)
            chosen = generation / "optimisation_set.star"
        elif matching.is_file() and root in matching.resolve().parents:
            chosen = matching
        else:
            continue
        if family == "InitialModel" or families == ["InitialModel"]:
            job_dir = root / "relion/InitialModel/job001"
            input_settings = (
                _tomo_initial_model_settings(parent)
                if (job_dir / initial_model.STATE).is_file()
                else None
            )
            raw_ios = chosen
            chosen = initial_model.particle_input(
                job_dir,
                raw_ios,
                input_settings,
            )
        _resolved_tomo_ios_members(chosen)
        return chosen
    return None


def _tomo_ios_root(opt_set):
    opt_set = Path(opt_set).resolve()
    for parent in opt_set.parents:
        if parent.name == "relion":
            return parent
    if opt_set.parent.name == "Select3D":
        return opt_set.parent.parent
    if opt_set.parent.parent.name in _RELION_OPT_SET_FAMILIES:
        return opt_set.parent.parent.parent
    return opt_set.parent


def _resolved_tomo_ios_members(opt_set):
    """Return actual recovered member paths, requiring intended data and geometry."""
    opt_set = Path(opt_set)
    if not opt_set.is_file() or not opt_set.stat().st_size:
        raise FileNotFoundError(f"Missing or empty tomography optimisation set: {opt_set}")
    stored = _relion_scalar_values(opt_set, "data_")
    members = {}
    for label in ("_rlnTomoParticlesFile", "_rlnTomoTomogramsFile", "_rlnTomoTrajectoriesFile"):
        value = stored.get(label)
        if not value and label == "_rlnTomoTrajectoriesFile":
            continue
        # Recovery belongs to this producer, never to an older cwd basename.
        root = _tomo_ios_root(opt_set)
        path = Path(value) if value else None
        if path is not None:
            if path.is_absolute():
                if not path.is_file():
                    path = root / path.name
            else:
                path = root / value
                if not path.is_file():
                    path = root.parent / value
        if path is None or not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"{opt_set}: missing or empty {label}: {value}")
        members[label] = path.resolve()
    if _star_particle_count(members["_rlnTomoParticlesFile"]) <= 0:
        raise ValueError(f"{opt_set} has no intended particles")
    return members


def _relion_member_name(path, destination):
    """Name a member file relative to the Relion working directory.

    Relion reads a file name containing '@' as `index@stack`, never as a STAR
    file, and project paths hold the user's e-mail address. Relion resolves a
    relative name against its working directory, _resolved_tomo_ios_members
    against the set's relion directory; only where they agree is it relative.
    """
    path = Path(path).resolve()
    cwd = Path.cwd().resolve()
    if _tomo_ios_root(Path(destination).resolve()).resolve() != cwd:
        return str(path)
    return os.path.relpath(path, cwd)


def _write_tomo_ios(source, destination, members):
    source_lines = Path(source).read_text().splitlines(keepends=True)
    # A new block inherits links to its parent's files, this set among them.
    # Remove the link before naming members, which resolves the destination.
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    lines = []
    for line in source_lines:
        fields = shlex.split(line, comments=True)
        if fields and fields[0] in members:
            line = f"{fields[0]}   {shlex.quote(_relion_member_name(members[fields[0]], destination))}\n"
        lines.append(line)
    destination.write_text("".join(lines), encoding="utf-8")


def _materialize_tomo_ios(opt_set):
    members = _resolved_tomo_ios_members(opt_set)
    particles = Path(_CLASS3D_PARTICLES_NAME)
    if particles.exists() or particles.is_symlink():
        particles.unlink()
    if Path(opt_set).parent.name == "Select3D":
        # A legacy selection can acquire public aliases during its next Run.
        # Keep the particle table already checked for this launch.
        shutil.copyfile(members["_rlnTomoParticlesFile"], particles)
        if (Path(opt_set).parent / "current").is_symlink():
            raise ValueError("The legacy Class Selection changed during launch. Run this block again.")
    else:
        symlink_relative(str(members["_rlnTomoParticlesFile"]), str(particles))
    # Native section-range input uses the established conversion, applied to
    # this exact producer's rows without rewriting any ancestor table.
    image_map = _split_series_stack_sections(
        Path("."), _iter_star_loop_rows(particles, "data_particles"),
        source_dir=_tomo_ios_root(opt_set),
    )
    if image_map:
        _rewrite_star_image_names_inplace(particles, image_map)
    members["_rlnTomoParticlesFile"] = particles.resolve()
    _write_tomo_ios(opt_set, _CLASS3D_IOS_NAME, members)
    return _CLASS3D_IOS_NAME


def _validate_tomo_fixed_priors(parameters, ios, command=None, *, policy=None):
    """Check provided fixed centres, preserving native missing/999 fallback."""
    if not parameters.get("micromon_block"):
        return
    if policy is None:
        if command is None:
            command = _merge_relion_schema_flags("relion_refine", parameters)
        policy = _tomo_angular_policy(command)
    if not policy["fixed"] or not policy["active"]:
        return
    required = ["rlnAngle" + angle + "Prior" for angle in policy["active"]]
    data = _resolved_tomo_ios_members(ios)["_rlnTomoParticlesFile"]
    particles = pyp_metadata._particle_table_from_star_tables(
        pyp_metadata.parse_star_tables(str(data))
    )
    for column in required:
        if column not in particles:
            continue
        values = particles[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(
                f"Fixed angular priors require finite {column} centres when provided. "
                "Missing or 999 centres use the native current-angle fallback."
            )


def _tomo_latest_ios_arg(parameters):
    chosen = _tomo_particle_optimisation_set(parameters)
    if chosen is not None:
        logger.info("Using tomography particles from %s", chosen)
        return _materialize_tomo_ios(chosen)
    # Fresh original extraction can have local inputs without a data ancestor.
    matching = Path("matching_optimisation_set.star")
    _resolved_tomo_ios_members(matching)
    return _materialize_tomo_ios(matching)


def _discover_tomo_reference_map(parameters):
    """Use the nearest 3D producer's reference, stopping on incomplete output."""
    for root in _tomo_data_ancestors(parameters):
        parent = _load_block_parameters(root) or {}
        family = (_relion_ref_family_for_block(parent.get("micromon_block"))
                  or _relion_ref_family_from_dirname(root.name))
        if family not in _RELION_OPT_SET_FAMILIES:
            continue
        if family == "Refine3D":
            job = root / "relion/Refine3D/job001"
            refinement_state.completed_source(job)
            return str(job / "run_class001.mrc")
        outputs = _owned_tomo_outputs(root, f"relion/{family}/*/run*_optimisation_set.star")
        outputs = [path for path in outputs if not _is_relion_iteration_zero(path)]
        if outputs:
            chosen = max(outputs, key=_optimisation_set_iteration)
            if family == "InitialModel":
                aligned_map, aligned_ios = _resolve_tomo_initial_model_handoff(
                    root, chosen, parent
                )
                _resolved_tomo_ios_members(aligned_ios)
                return str(aligned_map)
            _resolved_tomo_ios_members(chosen)
            ref = chosen.with_name(chosen.name.replace("_optimisation_set.star", "_class001.mrc"))
            if not ref.is_file() or not ref.stat().st_size:
                raise FileNotFoundError(
                    f"Reference for the newest particle state is missing: {ref}"
                )
            return str(ref)
        if family == "InitialModel":
            state = root / "relion/InitialModel/job001" / initial_model.STATE
            if state.is_file() and root in state.resolve().parents:
                raise FileNotFoundError(
                    "InitialModel has a state record but no completed optimisation "
                    f"set to pair with a reference map: {state}"
                )
        for pattern in _relion_family_map_patterns(family, parameters):
            matches = [path for path in _owned_tomo_outputs(root, pattern)
                       if not _is_relion_iteration_zero(path)]
            if matches:
                return str(max(matches, key=_relion_iteration_sort_key))
        raise FileNotFoundError(f"No reference map from the nearest {family} producer: {root}")
    return None


def _tomo_selected_reference(parameters, source_ios=None):
    """Read the reference from the same selected generation as the launch IOS."""
    if source_ios is not None and any(p.name == "Select3D" for p in Path(source_ios).parents):
        selection = Path(source_ios).parent
    else:
        selection = None
        for root in _tomo_data_ancestors(parameters):
            parent = _load_block_parameters(root) or {}
            family = (_relion_ref_family_for_block(parent.get("micromon_block"))
                      or _relion_ref_family_from_dirname(root.name))
            if family in _RELION_OPT_SET_FAMILIES:
                return None
            candidate = root / "relion/Select3D"
            record = candidate / "selection.json"
            if parent.get("micromon_block") in CLASS3D_SELECT_BLOCKS or (
                    record.is_file() and root in record.resolve().parents):
                selection = candidate
                break
        if selection is None:
            return None
    _, committed = _committed_select3d(selection)
    classes = committed["classes"]
    if len(classes) != 1:
        raise ValueError("Choose an explicit reference map for a union of selected 3D classes")
    source = Path(committed["source_data_star"])
    ref = source.with_name(source.name.replace("_data.star", f"_class{classes[0]:03d}.mrc"))
    if not ref.is_file() or not ref.stat().st_size:
        raise FileNotFoundError(f"Selected class reference is missing: {ref}")
    return str(ref)


def _optimisation_set_iteration(path):
    """Sort key: final run_optimisation_set.star ranks above run_itNNN."""
    name = Path(path).name
    if name == "run_optimisation_set.star":
        return 10**9
    match = re.search(r"run_it(\d+)_optimisation_set\.star$", name)
    if match:
        return int(match.group(1))
    return -1


def _is_relion_iteration_zero(path):
    """True for Relion it000 init files (not a completed iteration)."""
    match = re.search(r"run_it(\d+)", Path(path).name)
    return match is not None and int(match.group(1)) == 0


def _resolve_optimisation_set_member(relion_dir, stored):
    """Resolve a STAR path from an optimisation set, including stale scratch paths.

    Launch jobs used to write absolute PYP_SCRATCH paths into
    matching_optimisation_set.star. Those directories disappear before the
    Relion worker starts, but the same basename still lives next to the opt set.
    """
    if not stored:
        return None
    stored = str(stored).strip().strip('"')
    path = Path(stored)
    relion_dir = Path(relion_dir)
    candidates = []
    if path.is_absolute():
        candidates.extend((path, relion_dir / path.name, Path(".") / path.name))
    else:
        candidates.extend(
            (
                relion_dir / stored,
                Path(".") / stored,
                relion_dir.parent / stored,
                path,
            )
        )
    seen = set()
    for candidate in candidates:
        try:
            key = str(candidate)
            if key in seen:
                continue
            seen.add(key)
            if candidate.is_file():
                return candidate
        except OSError:
            continue
    return None


def _sanitize_optimisation_set(opt_set, relion_dir):
    """Replace missing absolute scratch paths with local relative STAR names."""
    opt_set = Path(opt_set)
    if not opt_set.is_file():
        return opt_set
    replacements = {}
    for label in ("_rlnTomoParticlesFile", "_rlnTomoTomogramsFile"):
        stored = _star_scalar(opt_set, (label,))
        resolved = _resolve_optimisation_set_member(relion_dir, stored)
        if resolved is None or not stored:
            continue
        stored_path = Path(str(stored).strip())
        if stored_path.is_absolute() and stored_path.name == resolved.name:
            replacements[label] = resolved.name
    if not replacements:
        return opt_set
    rewritten = []
    for line in opt_set.read_text(encoding="utf-8", errors="ignore").splitlines(keepends=True):
        stripped = line.lstrip()
        replaced = False
        for label, value in replacements.items():
            if stripped.startswith(label):
                rewritten.append(f"{label}   {value}\n")
                replaced = True
                break
        if not replaced:
            rewritten.append(line)
    if opt_set.is_symlink():
        opt_set.unlink()
    opt_set.write_text("".join(rewritten), encoding="utf-8")
    return opt_set


def _tomo_relion_ios_arg(parameters=None):
    """Return the latest intended TOMO population for Refine3D/InitialModel."""
    return _tomo_latest_ios_arg(parameters or {})


def _tomo_class3d_ios_arg(parameters):
    """Fixed-pose and alignment-changing Class3D start from the same latest data."""
    return _tomo_latest_ios_arg(parameters)


def _relion_subtree_has_outputs(path):
    path = Path(path)
    if not path.exists():
        return False
    return bool(
        list(path.glob("*/run_it*_optimisation_set.star"))
        or list(path.glob("*/run_optimisation_set.star"))
        or list(path.glob("*/run_data.star"))
    )


def _link_or_replace_empty_relion_subtree(parameters, relative_path):
    """Symlink an upstream Relion job tree, replacing an empty local leftover dir."""
    local = Path(relative_path)
    if local.is_symlink():
        return
    if _relion_subtree_has_outputs(local):
        return
    if local.exists():
        if local.is_dir():
            shutil.rmtree(local)
        else:
            local.unlink()
    _symlink_upstream_relion_subtree(parameters, relative_path)


def _ensure_local_relion_job_dir(relative_path):
    """Ensure a relion job output directory is local, not a symlink to upstream."""
    local = Path(relative_path)
    parent = local.parent
    if parent.is_symlink():
        parent.unlink()
    if local.is_symlink():
        local.unlink()
    local.mkdir(parents=True, exist_ok=True)


def _ensure_local_films(parameters):
    data_set = parameters["data_set"]
    local_films = Path(f"{data_set}.films")
    if local_films.exists():
        return str(local_films)

    matches = project_params.glob_in_nearest_data_ancestor(
        parameters.get("data_parent"), "*.films"
    )
    if not matches:
        raise FileNotFoundError(
            f"Cannot find .films list in upstream blocks for {data_set}"
        )

    symlink_relative(str(Path(matches[-1]).resolve()), str(local_films))
    return str(local_films)


def _explicit_relion_reference(parameters, *keys):
    """Return the first reference-map parameter that is a concrete path."""
    for key in keys:
        value = parameters.get(key)
        if not _is_unresolved_relion_reference(value):
            return value
    return None


def _is_tomo_relion_context(parameters):
    parameters = parameters or {}
    block = str(parameters.get("micromon_block") or "")
    if block.startswith("tomo") or "tomo_" in block:
        return True
    return parameters.get("data_mode") == "tomo"


def _relion_family_map_patterns(family, parameters=None):
    if family != "InitialModel":
        return list(_RELION_REF_MAP_PATTERNS.get(family) or ())
    try:
        iter_count = _spa_initial_iter_count(parameters or {})
    except (TypeError, ValueError):
        iter_count = 200
    last_iter = [
        "relion/InitialModel/job001/run_it*_class001.mrc",
        f"relion/InitialModel/job001/run_it{iter_count:03d}_class001.mrc",
        "relion/InitialReference/job001/run_it*_class001.mrc",
        "InitialModel/job001/run_it*_class001.mrc",
        f"InitialModel/job001/run_it{iter_count:03d}_class001.mrc",
        "InitialReference/job001/run_it*_class001.mrc",
    ]
    aligned = [
        "relion/InitialModel/job001/initial_model.mrc",
        "InitialModel/job001/initial_model.mrc",
    ]
    # Legacy TOMO maps keep their native iteration order. Ready C1-derived
    # TOMO results are resolved as a map/particle pair before this fallback.
    if _is_tomo_relion_context(parameters):
        return last_iter + aligned
    return aligned + last_iter


def _relion_iteration_sort_key(path):
    match = re.search(r"run_it(\d+)", Path(path).name)
    if match:
        return (1, int(match.group(1)), str(path))
    return (0, 0, str(path))


def _glob_latest(pattern):
    matches = [path for path in glob.glob(pattern) if not _is_relion_iteration_zero(path)]
    if not matches:
        return None
    return sorted(matches, key=_relion_iteration_sort_key)[-1]


def _find_relion_family_map(parameters, family):
    """Find a class001 map for one Relion family, nearest ancestor first."""
    patterns = _relion_family_map_patterns(family, parameters)
    cwd = Path.cwd().resolve()
    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent") or ""):
        if not root:
            continue
        try:
            resolved = Path(root).resolve()
        except OSError:
            continue
        if resolved == cwd:
            continue
        for pattern in patterns:
            found = _glob_latest(str(resolved / pattern))
            if found:
                return found
    for pattern in patterns:
        found = _glob_latest(pattern)
        if found:
            return found
    return None


def _discover_relion_reference_map(parameters):
    """Resolve an upstream Relion map from the nearest 3D ancestor block type."""
    family = _upstream_relion_ref_family(parameters)
    families = (family,) if family else ("Refine3D", "Class3D", "InitialModel", "HelixInimodel2d")
    for fam in families:
        found = _find_relion_family_map(parameters, fam)
        if found:
            return found
    return None


def _canonicalize_relion_reference_path(value):
    """Follow frealign/maps publish symlinks back to the Relion job folder."""
    resolved = project_params.resolve_path(value)
    if not resolved:
        return resolved
    path = Path(resolved)
    try:
        real = path.resolve()
    except OSError:
        return str(path)
    text = str(real)
    if any(
        folder in text
        for folder in ("/InitialModel/", "/InitialReference/", "/Refine3D/", "/Class3D/")
    ):
        return text
    return str(path)


def _default_relion_refine_init_model(parameters):
    return _relion_reference_map(parameters)


def _default_auto_refine_initial_model(parameters):
    """Resolve the de novo initial model for Refine3D auto-refine."""
    return _relion_reference_map(parameters)


def prepare_spa_relion_refine_upstream(parameters):
    """Link SPA Class2D/Select/Extract/InitialModel and set Refine3D inputs."""
    inherit_upstream_tomo_relion_params(parameters)
    _ensure_spa_refine_particle_params(parameters)
    os.makedirs("relion", exist_ok=True)
    _link_relion_subfolder(parameters, "Class2D")
    _link_relion_subfolder(parameters, "Extract")
    _link_relion_subfolder(parameters, "Select")
    _link_relion_subfolder(parameters, "Select3D")
    _link_relion_subfolder(parameters, "InitialModel")
    _link_relion_subfolder(parameters, "HelixInimodel2d")
    if is_relion_class3d_block(parameters):
        _link_relion_subfolder(parameters, "Refine3D")
    particles = _materialize_spa_particles_star(parameters)
    if particles is None:
        raise Exception(
            "Cannot find particles from an upstream 2D Classification or Class Selection block "
            "(Select/particles.star is empty and no Class2D run_it*_data.star was found)"
        )
    count = _star_particle_count(particles)
    if count <= 0:
        raise Exception(
            f"{particles} does not contain any particles. "
            "Select 2D classes in Class Selection, or connect this block directly to 2D Classification."
        )
    logger.info("Using %s particles from %s", f"{count:,}", particles)
    _link_relion_subfolder(parameters, "Class3D")
    if is_relion_class3d_block(parameters):
        _ensure_local_relion_job_dir("relion/Class3D/job001")
    else:
        _ensure_local_relion_job_dir("relion/Refine3D/job001")
    init_model = _default_auto_refine_initial_model(parameters)
    if init_model and Path(init_model).is_file():
        problem = _relion_map_value_problem(init_model)
        if problem:
            raise Exception(f"Reference map {init_model} cannot be used: {problem}")
    if init_model:
        parameters["relion_refine_init_ref"] = init_model
        if _is_unresolved_relion_reference(parameters.get("relion_gui_io_ref")):
            parameters["relion_gui_io_ref"] = init_model
        parameters["refine_model"] = init_model
    elif _is_unresolved_relion_reference(parameters.get("refine_model")):
        raise Exception(
            "No Relion initial model found upstream "
            "(run Relion 3D initial reference or Relion helical reconstruction first, "
            "or set relion_refine_init_ref)"
        )
    return parameters


def prepare_spa_relion_ctf_or_polish_upstream(parameters):
    """Link Refine3D / CtfRefine / Polish / MotionCorr assets for SPA CtfRefine and Polish."""
    inherit_upstream_tomo_relion_params(parameters)
    _ensure_spa_refine_particle_params(parameters)
    os.makedirs("relion", exist_ok=True)
    for subfolder in (
        "Refine3D",
        "CtfRefine",
        "Polish",
        "PostProcess",
        "MotionCorr",
        "MaskCreate",
        "Extract",
        "Micrographs",
    ):
        _link_relion_subfolder(parameters, subfolder)
    if is_relion_ctfrefine_block(parameters):
        _ensure_local_relion_job_dir("relion/CtfRefine/job001")
    if is_relion_polish_block(parameters):
        _ensure_local_relion_job_dir("relion/Polish/job001")
    return parameters


def _ensure_spa_refine_particle_params(parameters):
    """Ensure particle_rad / extract_box for SPA Relion refine (from detect2d_rad when needed)."""
    if not _param_is_set(parameters.get("particle_rad")):
        rad = _lookup_param_in_ancestors(
            parameters, "detect2d_rad", "detect_rad", "particle_rad"
        )
        if _param_is_set(rad):
            parameters["particle_rad"] = float(rad)
        else:
            parameters["particle_rad"] = _spa_initial_particle_diameter(parameters) / 2.0
    if not _param_is_set(parameters.get("extract_box")) or int(parameters.get("extract_box") or 0) == 0:
        box = _lookup_param_in_ancestors(parameters, "extract_box")
        if _param_is_set(box) and int(box) > 0:
            parameters["extract_box"] = int(box)
        elif parameters.get("particle_rad") and parameters.get("scope_pixel"):
            parameters["extract_box"] = int(
                round(
                    2
                    * float(parameters["particle_rad"])
                    / float(parameters["scope_pixel"])
                )
            )
    return parameters


def prepare_tomo_relion_refine_upstream(parameters):
    """Symlink upstream .films and relion/ assets for tomo_relion_refine."""
    inherit_upstream_tomo_relion_params(parameters)
    _ensure_local_films(parameters)

    if not (Path("relion") / "matching_optimisation_set.star").exists():
        if project_params.glob_in_data_ancestors(
            parameters.get("data_parent"), "relion/matching_optimisation_set.star"
        ):
            link_upstream_relion_tomo(parameters)

    _symlink_upstream_relion_subtree(parameters, "relion/stacks")
    _symlink_upstream_relion_subtree(parameters, f"relion/{_PARTICLE_STACKS_DIR}")
    _symlink_upstream_relion_subtree(parameters, "relion/InitialModel")
    # Warp's tomograms STAR names this placeholder and Relion 5 opens it; a
    # 3D Class Selection parent does not carry it in its own relion/ folder.
    _symlink_upstream_relion_subtree(parameters, "relion/dummy_tiltseries.mrc")
    if is_relion_class3d_block(parameters):
        # Keep parent Refine3D poses readable. The shared Refine3D prepare path
        # used to create an empty local Refine3D/job001 that hid them.
        _link_or_replace_empty_relion_subtree(parameters, "relion/Refine3D")
        _ensure_local_relion_job_dir("relion/Class3D/job001")
    else:
        _ensure_local_relion_job_dir("relion/Refine3D/job001")
    _link_upstream_warp_assets_for_relion_export(parameters, Path("relion"))

    if not relion_continue_requested(parameters):
        init_model = _default_auto_refine_initial_model(parameters)
        if init_model:
            parameters["refine_model"] = init_model

    materialize_relion5_particle_stacks(Path("relion"))
    link_relion_tomo_movies(parameters, Path("relion"))
    return parameters


_SECTION_RANGE_IMAGE = re.compile(r"^(\d+)@(.+_stack\.mrcs)$")
_PARTICLE_STACKS_DIR = "particle_stacks"


def _visible_frame_count(mask):
    text = str(mask).strip().strip("[]")
    if not text:
        return 0
    return sum(1 for part in text.split(",") if part.strip() not in {"", "0"})


def _iter_star_loop_rows(path, block="data_particles"):
    lines = Path(path).read_text().splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == block)
    except StopIteration:
        return
    i = start + 1
    while i < len(lines) and lines[i].strip() != "loop_":
        i += 1
    if i >= len(lines):
        return
    i += 1
    cols = []
    while i < len(lines) and lines[i].strip().startswith("_"):
        cols.append(lines[i].split()[0])
        i += 1
    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped or stripped.startswith("data_") or stripped.startswith("loop_"):
            break
        if stripped.startswith("#"):
            i += 1
            continue
        parts = stripped.split()
        if len(parts) >= len(cols):
            yield {col: parts[idx] for idx, col in enumerate(cols)}
        i += 1


def _rewrite_star_image_names(src, dest, image_map, name_col="_rlnImageName"):
    lines = Path(src).read_text().splitlines(keepends=True)
    out = []
    in_particles = False
    cols = []
    col_idx = None
    collecting_cols = False
    for line in lines:
        stripped = line.strip()
        if stripped == "data_particles":
            in_particles = True
            collecting_cols = False
            cols = []
            col_idx = None
            out.append(line)
            continue
        if in_particles and stripped == "loop_":
            collecting_cols = True
            out.append(line)
            continue
        if in_particles and collecting_cols and stripped.startswith("_"):
            cols.append(stripped.split()[0])
            if stripped.split()[0] == name_col:
                col_idx = len(cols) - 1
            out.append(line)
            continue
        if in_particles and collecting_cols:
            collecting_cols = False
        if (
            in_particles
            and col_idx is not None
            and stripped
            and not stripped.startswith("#")
            and not stripped.startswith("_")
            and not stripped.startswith("data_")
            and not stripped.startswith("loop_")
        ):
            parts = stripped.split()
            if len(parts) > col_idx and parts[col_idx] in image_map:
                parts[col_idx] = image_map[parts[col_idx]]
                line = "\t".join(parts) + ("\n" if line.endswith("\n") else "")
        if stripped.startswith("data_") and stripped != "data_particles":
            in_particles = False
        out.append(line)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("".join(out))


def _optimisation_set_star_path(relion_dir, field):
    ios = Path(relion_dir) / "matching_optimisation_set.star"
    if not ios.is_file():
        return None
    return _resolve_optimisation_set_member(relion_dir, _star_scalar(ios, (field,)))


def _section_range_stack_name(stack, start):
    """Relion ImageName of the particle stack cut from `stack` at section `start`."""
    series = Path(stack).name[: -len("_stack.mrcs")]
    return f"{_PARTICLE_STACKS_DIR}/{series}_s{int(start):06d}.mrcs"


def _writable_local_dir(path):
    """Make `path` a real directory, keeping files linked from an upstream symlink."""
    path = Path(path)
    if path.is_symlink():
        upstream = path.resolve()
        path.unlink()
        path.mkdir(parents=True)
        if upstream.is_dir():
            for src in upstream.iterdir():
                symlink_relative(str(src), str(path / src.name))
    else:
        path.mkdir(parents=True, exist_ok=True)
    return path


def _split_series_stack_sections(relion_dir, rows, source_dir=None):
    """Write each particle's sections as its own stack; return {old: new ImageName}.

    Sections are negated: CSP extraction writes protein dark and Relion
    expects protein white. Series stacks are read from `source_dir`
    (default `relion_dir`); particle stacks are written under `relion_dir`.
    """
    import mrcfile

    relion_dir = Path(relion_dir)
    source_dir = Path(source_dir) if source_dir is not None else relion_dir
    image_map = {}
    pending = {}
    for row in rows:
        image = row.get("_rlnImageName") or ""
        match = _SECTION_RANGE_IMAGE.match(image)
        if not match or image in image_map:
            continue
        start, stack = int(match.group(1)), match.group(2)
        count = _visible_frame_count(row.get("_rlnTomoVisibleFrames") or "")
        if start < 1 or count < 1:
            raise ValueError(f"Invalid section range for Relion particle {image}")
        dest = _section_range_stack_name(stack, start)
        image_map[image] = dest
        if not (relion_dir / dest).is_file():
            pending.setdefault(stack, []).append((start, count, dest))

    if pending:
        _writable_local_dir(relion_dir / _PARTICLE_STACKS_DIR)
    for stack, ranges in pending.items():
        with mrcfile.mmap(str(source_dir / stack), mode="r", permissive=True) as src:
            data = src.data if src.data.ndim == 3 else src.data[np.newaxis, ...]
            for start, count, dest in ranges:
                end = start - 1 + count
                if end > data.shape[0]:
                    raise ValueError(
                        f"{stack} has {data.shape[0]} sections; "
                        f"particle needs sections {start}-{end}"
                    )
                sections = -np.asarray(data[start - 1 : end], dtype=np.float32)
                target = relion_dir / dest
                tmp = target.with_name(target.name + ".tmp")
                mrc.write(sections, str(tmp))
                tmp.replace(target)
    if pending:
        logger.info(
            "Split %s Relion particle stacks from %s tilt-series stacks",
            sum(len(ranges) for ranges in pending.values()),
            len(pending),
        )
    return image_map


def _rewrite_star_image_names_inplace(path, image_map):
    """Rewrite ImageNames, breaking a parent symlink so extract jobs stay unchanged."""
    path = Path(path)
    tmp = path.with_name(path.name + ".rewrite")
    _rewrite_star_image_names(path, tmp, image_map)
    if path.exists() or path.is_symlink():
        path.unlink()
    tmp.replace(path)


def materialize_relion5_particle_stacks(relion_dir="relion"):
    """Give every particle in section-range form its own stack file for Relion.

    Particle Stack Extraction keeps one `stacks/{name}_stack.mrcs` per tilt
    series and names each particle `start@stacks/{name}_stack.mrcs`, with the
    section count set by `_rlnTomoVisibleFrames`. Relion 5 reads the whole
    file named by ImageName and `N@` selects a single section, so the ranges
    are split into `particle_stacks/` of this job before relion_refine runs.
    Particle Stack Extraction pre-splits them into its own `particle_stacks/`,
    which is linked here, so only the STAR ImageNames are rewritten.
    """
    relion_dir = Path(relion_dir)
    matching = relion_dir / "matching_optimisation_set.star"
    if matching.is_file():
        _sanitize_optimisation_set(matching, relion_dir)
    if _particles_star_uses_warp_paths(relion_dir):
        return
    particles = _optimisation_set_star_path(relion_dir, "_rlnTomoParticlesFile")
    if particles is None or not particles.is_file():
        return

    image_map = _split_series_stack_sections(
        relion_dir, _iter_star_loop_rows(particles, "data_particles")
    )
    if not image_map:
        return

    _rewrite_star_image_names_inplace(particles, image_map)
    logger.info("Pointed %s Relion ImageNames at particle stacks", len(image_map))


def _tomogram_tilt_series_entries(relion_dir):
    """Yield (tomo_name, tilt-series path) from the Relion tomograms STAR."""
    relion_dir = Path(relion_dir)
    tomograms = None
    for ios_name in (_WORKING_OPT_SET_NAME, "matching_optimisation_set.star"):
        ios = relion_dir / ios_name
        if not ios.is_file():
            continue
        tomograms = _resolve_optimisation_set_member(
            relion_dir, _star_scalar(ios, ("_rlnTomoTomogramsFile",))
        )
        if tomograms is not None and tomograms.is_file():
            break
        tomograms = None
    if tomograms is None:
        matches = sorted(relion_dir.glob("*_tomograms.star"))
        tomograms = matches[0] if matches else None
    if tomograms is None or not Path(tomograms).is_file():
        return
    for row in _iter_star_loop_rows(tomograms, "data_global"):
        name = (row.get("_rlnTomoName") or "").strip()
        dest = (row.get("_rlnTomoTiltSeriesName") or "").strip().strip('"')
        if name and dest:
            yield name, dest


def _tilt_series_mrc_source(parameters, name, start=None):
    """Locate the aligned tilt-series MRC for a Relion Movies/ link."""
    parent = (parameters or {}).get("data_parent")
    for parts in (("mrc", f"{name}.mrc"), ("raw", f"{name}.mrc")):
        found = project_params.find_in_data_ancestors(parent, *parts, start=start)
        if found is not None:
            return Path(found)
    data_path = (parameters or {}).get("data_path")
    if data_path:
        for match in project_params.glob_data_paths(data_path):
            if Path(match).stem == name:
                return Path(match)
    return None


def link_relion_tomo_movies(parameters, relion_dir="relion"):
    """Create relion/Movies/*.mrc links listed in _rlnTomoTiltSeriesName.

    Particle Stack Extraction writes Movies/{name}.mrc into the tomograms STAR
    but only creates those files during a one-shot meta2Star export. Combined
    per-series fragments and inherited Relion folders omit Movies/, so Relion
    5.1 fails immediately with "Cannot read file Movies/tiltN.mrc".
    """
    relion_dir = Path(relion_dir)
    resolved = relion_dir.resolve()
    start = str(resolved.parent if resolved.name == "relion" else resolved)
    linked = 0
    missing = []
    for name, dest_rel in _tomogram_tilt_series_entries(relion_dir):
        dest = Path(dest_rel)
        dest_path = dest if dest.is_absolute() else relion_dir / dest
        if dest_path.exists():
            continue
        # Warp ts_export_particles writes this placeholder; it is linked from an
        # ancestor in prepare_tomo_relion_refine_upstream, not built from a tilt-series.
        if dest.name == "dummy_tiltseries.mrc":
            continue
        if dest.is_absolute():
            missing.append(f"{name} ({dest_rel})")
            continue
        src = _tilt_series_mrc_source(parameters, name, start=start)
        if src is None:
            missing.append(f"{name} ({dest_rel})")
            continue
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if dest_path.is_symlink() or dest_path.exists():
            dest_path.unlink()
        symlink_relative(str(Path(src).resolve()), str(dest_path))
        linked += 1
    if linked:
        logger.info("Linked %s Relion Movies tilt-series from upstream averages", linked)
    if missing:
        logger.warning(
            "Relion tomograms STAR references missing tilt-series: %s",
            ", ".join(missing),
        )
    return linked


def _ensure_tomo_relion_runtime_stacks(parameters=None):
    """Split section-range ImageNames into particle stacks before relion_refine."""
    if Path("matching_optimisation_set.star").is_file() or Path(_WORKING_OPT_SET_NAME).is_file():
        relion_dir = Path(".")
    elif (Path("relion") / "matching_optimisation_set.star").is_file():
        relion_dir = Path("relion")
    else:
        return
    materialize_relion5_particle_stacks(relion_dir)
    link_relion_tomo_movies(parameters, relion_dir)


def prepare_relion_tomo_star(parameters):
    """Symlink or export Relion tomography STAR inputs before initial refinement."""
    inherit_upstream_tomo_relion_params(parameters)
    relion_dir = Path("relion")
    relion_ios = relion_dir / "matching_optimisation_set.star"
    if relion_ios.exists():
        _link_upstream_warp_assets_for_relion_export(parameters, relion_dir)
        materialize_relion5_particle_stacks(relion_dir)
        link_relion_tomo_movies(parameters, relion_dir)
        return

    if project_params.glob_in_data_ancestors(
        parameters.get("data_parent"), "relion/matching_optimisation_set.star"
    ):
        link_upstream_relion_tomo(parameters)
        _link_upstream_warp_assets_for_relion_export(parameters, relion_dir)
        materialize_relion5_particle_stacks(relion_dir)
        link_relion_tomo_movies(parameters, relion_dir)
        return

    from pyp.inout.metadata.core import export_picking_relion_star

    data_set = parameters["data_set"]
    films_path = project_params.find_in_data_ancestors(
        parameters.get("data_parent"), f"{data_set}.films"
    )
    if films_path is None:
        films_path = project_params.find_in_data_ancestors(
            parameters.get("data_parent"), "*.films"
        )
    if films_path is None:
        films_path = Path(f"{data_set}.films")
    if not Path(films_path).exists():
        raise FileNotFoundError(
            f"Cannot find {data_set}.films for Relion tomography export"
        )

    with open(films_path) as f:
        imagelist = [line.strip() for line in f if line.strip()]
    if not imagelist:
        raise Exception("No tilt-series in .films file for Relion export")

    export_picking_relion_star(parameters, imagelist)
    materialize_relion5_particle_stacks(relion_dir)
    link_relion_tomo_movies(parameters, relion_dir)


def _relion_managed_gpu_ids(parameters):
    """GPU ids from Slurm / CUDA_VISIBLE_DEVICES, not from the Relion form."""
    gpu_ids = get_gpu_ids(parameters, base_zero=True, separator=",")
    if gpu_ids in (None, ""):
        return "0"
    return str(gpu_ids)


def _relion_gpu_options(parameters, mpi=False):
    """Return Relion --gpu CLI flags when GPU refinement is enabled."""
    if not relion_wants_gpu(parameters):
        return ""
    gpu_ids = _relion_managed_gpu_ids(parameters)
    mpi_n = _relion_refine_mpi_count(parameters) if mpi else 1
    if mpi_n > 1:
        gpu_ids = gpu_ids.split(",")
        gpu_ids = ":".join(gpu_ids[i % len(gpu_ids)] for i in range(mpi_n - 1))
    options = f' --gpu "{gpu_ids}"'
    free_memory = parameters.get("relion_refine_computation_free_gpu_memory", 0)
    if free_memory and free_memory > 0:
        options += f" --free_gpu_memory {free_memory}"
    return options


def _relion_refine_uses_random_halves(parameters):
    """Gold-standard FSC (auto-refine or explicit split) needs odd MPI >= 3."""
    if is_relion_class3d_block(parameters):
        return False
    if parameters.get("relion_refine_general_split_random_halves"):
        return True
    if parameters.get("relion_refine_orientations_auto_refine"):
        return True
    try:
        return int(parameters.get("relion_refine_general_k") or 1) <= 1
    except (TypeError, ValueError):
        return True


def _relion_refine_mpi_count(parameters):
    """MPI ranks for relion_refine_mpi, spread over the requested nodes.

    ``floor((slurm_relion_tasks / nodes) / slurm_relion_j)`` ranks per node is a reasonable
    packing when many cores are allocated, but --split_random_halves /
    --auto_refine require an odd count of at least 3 (leader + two half-sets).
    """
    return relion_slurm_allocation(parameters)["mpi_ranks"]


def _relion_initial_model_threads(parameters):
    """Thread count for InitialModel.

    The gradient-driven VDAM algorithm cannot run with multiple MPI processes,
    so this job scales only through threads. Give it the cores reserved on its
    node rather than the whole Threads value, which spans every node.
    """
    return relion_slurm_allocation(parameters)["cpus_per_task"]


def _new_relion_command_log_state():
    return {
        "current_iteration": None,
        "pre_iteration_lines": [],
        "iteration_lines": {},
        "minimum_iteration": 0,
        "expectation_headers": False,
    }


def _peek_relion_iteration(line, expectation_headers=False):
    if expectation_headers:
        match = re.search(r"Expectation\s+iteration\s+(\d+)\s+of\s+\d+", line, re.IGNORECASE)
        if match:
            return int(match.group(1))
    iter_match = re.search(r"Auto-refine:\s*Iteration=\s*(\d+)", line)
    if iter_match:
        return int(iter_match.group(1))
    iter_match = re.search(r"3D refinement,\s*iteration\s+(\d+)", line, re.IGNORECASE)
    if iter_match:
        return int(iter_match.group(1))
    iter_match = re.search(r"Gradient optimi[sz]ation iteration\s+(\d+)\s+of\s+\d+", line, re.IGNORECASE)
    if iter_match:
        return int(iter_match.group(1))
    return None


def _relion_log_append_line(line, log_state):
    iteration = _peek_relion_iteration(line, log_state.get("expectation_headers", False))
    if iteration is not None:
        log_state["current_iteration"] = iteration

    current_iteration = log_state.get("current_iteration")
    if current_iteration is None:
        log_state["pre_iteration_lines"].append(line)
    else:
        log_state["iteration_lines"].setdefault(current_iteration, []).append(line)


def _relion_log_lines_through_iteration(log_state, iteration):
    lines = list(log_state.get("pre_iteration_lines", []))
    for iter_num in sorted(log_state.get("iteration_lines", {})):
        if iter_num <= iteration:
            lines.extend(log_state["iteration_lines"][iter_num])
    return lines


def _write_relion_reconstruction_log(name, iteration, log_state):
    """Write Relion stdout for this iteration to frealign/log (Log tab)."""
    if log_state is None:
        return
    if iteration < log_state.get("minimum_iteration", 0):
        return
    lines = _relion_log_lines_through_iteration(log_state, iteration)
    if not lines:
        return
    log_dir = Path("../frealign/log")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}_mreconst.log"
    with open(log_path, "w") as f:
        f.write("\n".join(lines))
        f.write("\n")


def _pipeline_control_dir(command):
    match = re.search(r"--pipeline_control\s+(\S+)", command or "")
    if not match:
        return None
    return Path(match.group(1))


def _clear_relion_pipeline_control(control_dir):
    """Remove Relion --pipeline_control SUCCESS/FAILURE markers before a new run.

    A leftover RELION_JOB_EXIT_FAILURE from a killed or retried job otherwise
    makes the next successful Relion look failed to _require_relion_success.
    """
    control = Path(control_dir)
    if not control.is_dir() or control.is_symlink():
        return
    for name in ("RELION_JOB_EXIT_FAILURE", "RELION_JOB_EXIT_SUCCESS"):
        marker = control / name
        if marker.is_file() and not marker.is_symlink():
            marker.unlink()


def _tomo_relion_launch_directory(command):
    """Resolve the single owned output/control pair used by this TOMO attempt."""
    tokens = shlex.split(command)
    values = {}
    for flag in ("--o", "--pipeline_control"):
        positions = [index for index, token in enumerate(tokens) if token == flag]
        if len(positions) != 1 or positions[0] + 1 >= len(tokens):
            raise ValueError(f"TOMO RELION launch requires exactly one {flag}")
        values[flag] = Path(tokens[positions[0] + 1])
    control = values["--pipeline_control"]
    if values["--o"].resolve() != (control / "run").resolve():
        raise ValueError("TOMO RELION output and pipeline-control directory disagree")
    refinement_state.owned_directory(control)
    return control


def _begin_tomo_relion_launch(command):
    """Only the validated owned TOMO launch may clear its previous markers."""
    control = _tomo_relion_launch_directory(command)
    _clear_relion_pipeline_control(control)
    (control / "RELION_JOB_EXIT_ABORTED").unlink(missing_ok=True)


def _require_tomo_relion_success(command):
    """The owned launch cleared old markers before dispatch."""
    control = _tomo_relion_launch_directory(command)
    if (control / "RELION_JOB_EXIT_FAILURE").is_file():
        raise RuntimeError(f"Relion reported failure in {control / 'RELION_JOB_EXIT_FAILURE'}")
    if (control / "RELION_JOB_EXIT_ABORTED").is_file():
        raise RuntimeError(f"Relion reported an aborted job in {control}")


def _require_relion_success(proc, command):
    """Fail the PYP job when Relion itself failed.

    Relion's non-zero exit used to be ignored, so nextPYP still logged
    "finished successfully" and the website showed a green job.
    Relion also writes RELION_JOB_EXIT_FAILURE under --pipeline_control
    even when some MPI wrappers still return 0. A concurrent SUCCESS
    marker wins: Relion can leave both after a retry in the same folder.
    """
    local_run.require_shell_success(proc, command)
    control = _pipeline_control_dir(command)
    if control is not None:
        failure = control / "RELION_JOB_EXIT_FAILURE"
        success = control / "RELION_JOB_EXIT_SUCCESS"
        if failure.is_file() and not success.is_file():
            raise RuntimeError(f"Relion reported failure in {failure}")
    return proc


def _stream_relion_shell_command(command, inner_obs, resolution_tracker, log_state):
    """Run a Relion command, teeing stdout to the per-iteration log state."""

    def log(line):
        _relion_log_append_line(line, log_state)
        local_run._log_shell_message(logging.INFO, line)

    proc = local_run.stream_shell_command(
        command,
        log=log,
        observer=_make_relion_observer(inner_obs, resolution_tracker),
    )
    return _require_relion_success(proc, command)


def _new_relion_resolution_tracker():
    return {"iteration": None, "iterations": [], "resolutions": []}


def _parse_relion_resolution_log_line(line, tracker):
    """Track Relion iteration and CurrentResolution= values from stdout."""
    iter_match = re.search(r"Auto-refine:\s*Iteration=\s*(\d+)", line)
    if iter_match:
        tracker["iteration"] = int(iter_match.group(1))
        return

    iter_match = re.search(r"3D refinement,\s*iteration\s+(\d+)", line, re.IGNORECASE)
    if iter_match:
        tracker["iteration"] = int(iter_match.group(1))
        return

    if "CurrentResolution=" not in line:
        return

    res_match = re.search(r"CurrentResolution=\s*(\S+)", line)
    if not res_match:
        return

    try:
        resolution = float(res_match.group(1))
    except ValueError:
        return
    if not np.isfinite(resolution) or resolution <= 0:
        return
    iteration = tracker.get("iteration")
    if iteration is None:
        iteration = len(tracker["iterations"]) + 1

    if tracker["iterations"] and tracker["iterations"][-1] == iteration:
        tracker["resolutions"][-1] = resolution
    else:
        tracker["iterations"].append(iteration)
        tracker["resolutions"].append(resolution)


def _attach_relion_resolution_history(plots, resolution_tracker):
    if resolution_tracker is None or not resolution_tracker.get("iterations"):
        return plots
    plots = dict(plots)
    plots["relion_resolution_history"] = {
        "iterations": list(resolution_tracker["iterations"]),
        "resolutions": list(resolution_tracker["resolutions"]),
    }
    return plots


def _make_relion_observer(inner_obs, resolution_tracker):
    def obs(line):
        _parse_relion_resolution_log_line(line, resolution_tracker)
        inner_obs(line)

    return obs


def _empty_histogram():
    return {"n": [0, 0], "bins": [0, 1]}


def _empty_reconstruction_payload():
    """Minimal plots/metadata/FSC for de novo initial-model iterations."""
    plots = {
        "def_rot_histogram": [[0]],
        "def_rot_scores": [[0]],
        "rot_hist": _empty_histogram(),
        "def_hist": _empty_histogram(),
        "scores_hist": _empty_histogram(),
        "occ_hist": _empty_histogram(),
        "logp_hist": _empty_histogram(),
        "sigma_hist": _empty_histogram(),
        "relion_resolution_history": {"iterations": [], "resolutions": []},
    }
    metadata = {
        "particles_total": 0,
        "particles_used": 0,
        "phase_residual": 0,
        "occ": 0,
        "logp": 0,
        "sigma": 0,
    }
    fsc = np.array([[0, 0]], dtype=float)
    return plots, metadata, fsc


def _initial_model_map_radius(parameters):
    if is_relion_initial_block(parameters) or is_spa_relion_initial(parameters):
        radius_a = _spa_initial_particle_diameter(parameters) / 2.0
    else:
        radius_a = float(parameters.get("particle_rad") or 0)
        if radius_a <= 0:
            radius_a = 100.0
    extract_bin = float(parameters.get("extract_bin") or 1)
    data_bin = float(parameters.get("data_bin") or 1)
    pixel, _, _, _ = _required_scope_optics(
        parameters, context="initial model map radius"
    )
    if extract_bin <= 0:
        extract_bin = 1
    if data_bin <= 0:
        data_bin = 1
    return radius_a / extract_bin / data_bin / pixel


def _initial_model_angdist_bild(class_num):
    """Return the shared de novo angular distribution BILD for a class."""
    return Path(f"InitialModel/job001/run_it000_class{class_num:03d}_angdist.bild")


def _validate_tomo_initial_model_products(parameters, iteration):
    """Require the requested unsplit InitialModel maps and their own tables."""
    job_dir = Path("InitialModel/job001")
    count = _spa_initial_num_classes(parameters)
    maps = [job_dir / f"run_it{iteration:03d}_class{number:03d}.mrc"
            for number in range(1, count + 1)]
    incomplete = [str(path) for path in maps if not _mrc_volume_is_complete(path)]
    if incomplete:
        raise FileNotFoundError(f"Incomplete final InitialModel maps: {incomplete}")
    data_path = job_dir / f"run_it{iteration:03d}_data.star"
    model_path = job_dir / f"run_it{iteration:03d}_model.star"
    if not data_path.is_file() or not model_path.is_file():
        raise FileNotFoundError(f"Missing final InitialModel tables: {data_path}, {model_path}")
    classes = pyp_metadata.parse_star_tables(str(model_path)).get("data_model_classes")
    if classes is None or len(classes) != count or "rlnReferenceImage" not in classes.columns:
        raise ValueError(f"Incomplete final InitialModel classes: {model_path}")
    for number, path in enumerate(maps, start=1):
        reference = str(classes.iloc[number - 1]["rlnReferenceImage"])
        if Path(reference).name != path.name:
            raise ValueError(f"InitialModel references {reference}, expected {path}")
        header = mrc.readHeaderFromFile(str(path))
        if any(int(header[axis]) <= 0 for axis in ("nx", "ny", "nz")):
            raise ValueError(f"Invalid InitialModel map dimensions: {path}")
        _relion_map_pixels(path)
        if not np.isfinite(mrc.read(str(path))).all():
            raise ValueError(f"Nonfinite InitialModel map: {path}")
        _relion_class_resolution(model_path, number, False)
    _validate_tomo_initial_model_particles(parameters, iteration)


def _validate_tomo_initial_model_particles(
    parameters, iteration, job_dir="InitialModel/job001"
):
    """Keep VDAM class-zero rows unassigned, including after the last mini-batch."""
    data_path = Path(job_dir) / f"run_it{iteration:03d}_data.star"
    count = _spa_initial_num_classes(parameters)
    particles = pyp_metadata._particle_table_from_star_tables(
        pyp_metadata.parse_star_tables(str(data_path))
    )
    if particles.empty:
        raise ValueError(f"No final InitialModel particles: {data_path}")
    angles = [Relion.ANGLEROT, Relion.ANGLETILT, Relion.ANGLEPSI]
    if (not set(angles).issubset(particles.columns)
            or not np.isfinite(particles[angles].to_numpy(dtype=float)).all()):
        raise ValueError(f"Incomplete final InitialModel orientations: {data_path}")
    if Relion.CLASS not in particles.columns:
        if count != 1:
            raise ValueError(f"Missing final InitialModel class assignments: {data_path}")
    else:
        classes = particles[Relion.CLASS].to_numpy(dtype=float)
        if not np.isin(classes, np.arange(count + 1)).all():
            raise ValueError(f"Invalid final InitialModel class assignments: {data_path}")
        if iteration >= _spa_initial_iter_count(parameters) and not np.any(classes > 0):
            raise ValueError(f"No assigned final InitialModel particles: {data_path}")


def _load_initial_model_plots_and_metadata(
    iteration, name, parameters=None, class_num=1, job_dir="InitialModel/job001",
    history_dir=None,
):
    """Build orientation plots/metadata for one InitialModel iteration."""
    job_dir = Path(job_dir)
    if parameters and parameters.get("data_mode") == "tomo":
        _validate_tomo_initial_model_particles(parameters, iteration, job_dir=job_dir)
        map_path = job_dir / f"run_it{iteration:03d}_class{class_num:03d}.mrc"
        plots, metadata, _ = _load_auto_refine_plots_and_fsc(
            iteration, class_num, name, map_path, parameters, job_dir=job_dir,
            history_dir=history_dir,
        )
        return plots, metadata
    refine_star_file = _resolve_relion_refinement_star(job_dir, iteration)

    if refine_star_file is None:
        plots, metadata, _ = _empty_reconstruction_payload()
        return plots, metadata

    return _load_relion_reconstruction_plots(refine_star_file, name, parameters)


def _publish_initial_model_map(
    map_file, class_num, iteration, radius, resolution_tracker=None, log_state=None,
    plots=None, metadata=None, parameters=None,
    job_dir="InitialModel/job001", history_dir=None,
):
    """Build webp/map assets and notify the website for one de novo class map."""
    if parameters is None:
        parameters = project_params.load_parameters("..")
    tomo = bool(parameters and parameters.get("data_mode") == "tomo")
    dataset_name = Path.cwd().parent.stem
    name = f"{dataset_name}_r{class_num:02d}_{iteration:02d}"

    maps_dir = Path("../frealign/maps")
    maps_dir.mkdir(parents=True, exist_ok=True)

    if plots is None or metadata is None:
        loaded_plots, loaded_metadata = _load_initial_model_plots_and_metadata(
            iteration, name, parameters=parameters, class_num=class_num,
            job_dir=job_dir, history_dir=history_dir,
        )
        if plots is None:
            plots = loaded_plots
        if metadata is None:
            metadata = loaded_metadata

    output_png = maps_dir / f"{name}_map.png"
    lim = frealign.build_map_montage(map_file, radius, str(output_png))
    img2webp(str(output_png), str(output_png).replace(".png", ".webp"), "-resize 1024x")
    os.remove(output_png)

    rec = mrc.read(map_file)
    crop = slice(lim, -lim if lim else None)
    cropped_volume = rec[crop, crop, crop] if tomo else rec[lim:-lim, lim:-lim, lim:-lim]
    _write_relion_map(cropped_volume, map_file, maps_dir / f"{name}_crop.mrc")

    target_map = maps_dir / f"{name}.mrc"
    if target_map.exists():
        os.remove(target_map)
    symlink_relative(map_file, str(target_map))

    source_bld = _initial_model_angdist_bild(class_num)
    target_bld = maps_dir / f"{name}.bild"
    is_derived_tomo = tomo and Path(map_file).resolve().parent != Path("InitialModel/job001").resolve()
    if source_bld.exists() and not is_derived_tomo:
        if target_bld.exists():
            os.remove(target_bld)
        symlink_relative(str(source_bld), str(target_bld))
    elif is_derived_tomo and (target_bld.exists() or target_bld.is_symlink()):
        target_bld.unlink()

    _, _, fsc = _empty_reconstruction_payload()
    if tomo:
        fsc = np.empty((0, 2))
    else:
        plots = _attach_relion_resolution_history(plots, resolution_tracker)
    _write_relion_reconstruction_log(name, iteration, log_state)
    if tomo:
        _write_relion_product_metadata(
            name, iteration, class_num, map_file, Path(job_dir), metadata, fsc
        )
    save_reconstruction_to_website(name=name, fsc=fsc, plots=plots, metadata=metadata)


# A real Relion map stays far below this; relion_helix_inimodel2d can diverge to 1e14..1e23.
_RELION_MAP_ABS_LIMIT = 1e10


def _relion_map_value_problem(path):
    """Return a short reason when a map holds NaN/inf or absurd values, else None.

    A file that cannot be read as an MRC map is left to the program that uses it.
    """
    try:
        data = mrc.read(str(path))
    except MemoryError:
        raise
    except Exception as exc:
        logger.warning("Could not read %s to check its values: %s", path, exc)
        return None
    if not data.size:
        return None
    # Keep the stored dtype: no full-size copies. NaN propagates through max/min.
    peak = max(abs(float(data.max())), abs(float(data.min())))
    if not np.isfinite(peak):
        return "it contains NaN or infinite values"
    if peak > _RELION_MAP_ABS_LIMIT:
        return f"its values reach {peak:.3g} (a valid map stays far below {_RELION_MAP_ABS_LIMIT:g})"
    return None


def _mrc_volume_is_complete(path):
    """True when an MRC file on disk matches the size implied by its header."""
    path = Path(path)
    try:
        size = path.stat().st_size
        if size < 1024:
            return False
        with open(path, "rb") as handle:
            header = mrc.parseHeader(handle.read(1024))
        nx = int(header["nx"])
        ny = int(header["ny"])
        nz = int(header["nz"])
        nsymbt = int(header.get("nsymbt") or 0)
        if nsymbt < 0:
            nsymbt = 0
        itemsize = np.dtype(header["dtype"]).itemsize
        expected = 1024 + nsymbt + nx * ny * max(nz, 1) * itemsize
        return size >= expected
    except Exception:
        return False


def _publish_ready_initial_model_iterations(
    parameters, published_iterations, final=False, resolution_tracker=None, log_state=None,
    pending_iterations=None, defer_final_tomo=False,
):
    """Publish class maps; retry unavailable tomography products when files change."""
    num_classes = _spa_initial_num_classes(parameters)
    radius = _initial_model_map_radius(parameters)
    job_dir = Path("InitialModel/job001")
    tomo = parameters.get("data_mode") == "tomo"
    configured_terminal = _spa_initial_iter_count(parameters) if tomo else None
    final_iteration = _spa_initial_iter_count(parameters) if tomo and final else None
    deferred_iteration = _spa_initial_iter_count(parameters) if tomo and defer_final_tomo else None
    if final_iteration is not None:
        _validate_tomo_initial_model_products(parameters, final_iteration)

    iterations = sorted(
        {
            int(path.stem.split("_class")[0].replace("run_it", ""))
            for path in job_dir.glob("run_it*_class001.mrc")
            if int(path.stem.split("_class")[0].replace("run_it", "")) > 0
        }
    )

    for iteration in iterations:
        if iteration == deferred_iteration:
            continue
        if iteration in published_iterations and iteration != final_iteration:
            continue
        if tomo and not final:
            # The next iteration starts after this checkpoint's tables are written.
            current = (log_state or {}).get("current_iteration")
            if current is not None and iteration >= current:
                continue

        product_dir = (
            Path(initial_model.products(job_dir, iteration))
            if tomo else job_dir
        )
        class_files = [
            product_dir / f"run_it{iteration:03d}_class{class_num:03d}.mrc"
            for class_num in range(1, num_classes + 1)
        ]
        existing = [
            path for path in class_files
            if path.exists() and _mrc_volume_is_complete(path)
        ]
        if tomo and iteration != configured_terminal:
            dataset_name = Path.cwd().parent.stem
            existing = [
                path for path in existing
                if _published_aligned_initial_model_dir(
                    "../frealign/maps",
                    job_dir,
                    f"{dataset_name}_r{int(path.stem.split('_class')[-1]):02d}_{iteration:02d}",
                    int(path.stem.split("_class")[-1]),
                    iteration,
                ) is None
            ]
        if not existing:
            continue

        next_iter_started = (job_dir / f"run_it{iteration + 1:03d}_class001.mrc").exists()
        max_iteration = iterations[-1]
        iteration_finished = (
            len(existing) == num_classes
            or next_iter_started
            or (final and iteration == max_iteration)
        )
        if not iteration_finished:
            continue

        if tomo:
            signature = None
            if pending_iterations is not None and not final:
                paths = class_files + [
                    job_dir / f"run_it{iteration:03d}_data.star",
                    job_dir / f"run_it{iteration:03d}_model.star",
                ]
                signatures = []
                for path in paths:
                    try:
                        info = path.stat()
                        signatures.append((info.st_ino, info.st_size, info.st_mtime_ns,
                                           info.st_ctime_ns))
                    except OSError:
                        signatures.append(None)
                signature = tuple(signatures)
                if pending_iterations.get(iteration) == signature:
                    continue
            try:
                if iteration != final_iteration:
                    _validate_tomo_initial_model_products(parameters, iteration)
            except Exception as exc:
                if signature is not None:
                    # Remember the files attempted, not a newer snapshot written
                    # while validation was running. Final publication always retries.
                    pending_iterations[iteration] = signature
                logger.warning("InitialModel iteration %s is not ready to publish: %s", iteration, exc)
                continue
            if pending_iterations is not None:
                pending_iterations.pop(iteration, None)

        try:
            for map_path in existing:
                class_num = int(map_path.stem.split("_class")[-1])
                _publish_initial_model_map(
                    str(map_path),
                    class_num,
                    iteration,
                    radius,
                    resolution_tracker=resolution_tracker,
                    log_state=log_state,
                    job_dir=product_dir,
                    history_dir=job_dir,
                    **({"parameters": parameters} if tomo else {}),
                )
        except Exception as exc:
            if not tomo or iteration == final_iteration:
                raise
            logger.warning("InitialModel iteration %s is not ready to publish: %s", iteration, exc)
            continue
        published_iterations.add(iteration)


def _relion_refine_angpix(parameters):
    pixel, _, _, _ = _required_scope_optics(parameters, context="Relion refine angpix")
    data_bin = float(parameters.get("data_bin") or 1)
    extract_bin = float(parameters.get("extract_bin") or 1)
    if data_bin <= 0:
        data_bin = 1
    if extract_bin <= 0:
        extract_bin = 1
    return pixel * data_bin * extract_bin


def _relion_map_pixels(path):
    header = mrc.readHeaderFromFile(path)
    if any(header[f"m{axis}"] <= 0 for axis in "xyz"):
        raise ValueError(f"Invalid MRC sampling in {path}")
    pixels = tuple(header[f"{axis}len"] / header[f"m{axis}"] for axis in "xyz")
    if any(not np.isfinite(pixel) or pixel <= 0 for pixel in pixels):
        raise ValueError(f"Invalid MRC pixel size in {path}")
    return pixels


def _write_relion_map(data, source, output):
    """Write a derived RELION map with the source map's voxel size."""
    header = {
        f"{axis}len": pixel * size
        for axis, pixel, size in zip("xyz", _relion_map_pixels(source), data.shape[::-1])
    }
    mrc.write(data, str(output), header=header)


def _average_relion_half_maps(half1_path, half2_path, output_path, refresh=False):
    """Write the mean of two Relion half maps."""
    output_path = Path(output_path)
    if not refresh and output_path.exists() and _mrc_volume_is_complete(output_path):
        same_shape = (mrc.readHeaderFromFile(output_path)["shape"] == mrc.readHeaderFromFile(half1_path)["shape"])
        if same_shape and np.allclose(_relion_map_pixels(output_path), _relion_map_pixels(half1_path)):
            return str(output_path)

    if not _mrc_volume_is_complete(half1_path) or not _mrc_volume_is_complete(half2_path):
        raise FileNotFoundError(
            f"Incomplete Relion half maps: {half1_path}, {half2_path}"
        )
    rec1 = mrc.read(half1_path)
    rec2 = mrc.read(half2_path)

    if rec1.shape != rec2.shape or not np.allclose(_relion_map_pixels(half1_path), _relion_map_pixels(half2_path)):
        raise ValueError("RELION half maps have different dimensions or pixel sizes")

    _write_relion_map((rec1 + rec2) / 2.0, half1_path, output_path)
    return str(output_path)


def _update_relion_fsc_file(fsc_file, iteration_col, current_fsc):
    """Append or update one iteration column in a multi-column FSC file."""
    if os.path.isfile(fsc_file):
        old_fscs = np.loadtxt(fsc_file, ndmin=2, dtype=float)
        if current_fsc.shape[0] == old_fscs.shape[0]:
            if old_fscs.shape[1] < iteration_col + 1:
                fscs = np.zeros([old_fscs.shape[0], iteration_col + 1])
                fscs[:, : old_fscs.shape[1]] = old_fscs
            else:
                fscs = old_fscs
        else:
            logger.warning(
                "Size of FSC curve has changed from {0} to {1}. Not plotting past results.".format(
                    current_fsc.shape[0], old_fscs.shape[0]
                )
            )
            fscs = np.zeros([current_fsc.shape[0], iteration_col + 1])
            fscs[:, 0] = current_fsc[:, 0]
            if iteration_col > 1:
                fscs[:, 1:iteration_col] = old_fscs[: current_fsc.shape[0], 1:iteration_col]
        fscs[:, iteration_col] = current_fsc[:, 1]
    else:
        fscs = current_fsc
    np.savetxt(fsc_file, fscs, fmt="%10.5f")
    return fscs


def _resolve_relion_refinement_star(job_dir, iteration):
    """Return the best STAR file for one Relion refinement iteration."""
    job_dir = Path(job_dir)
    for suffix in ("data", "optimiser"):
        candidate = job_dir / f"run_it{iteration:03d}_{suffix}.star"
        if candidate.exists():
            return candidate

    data_matches = sorted(job_dir.glob("run_it*_data.star"))
    if data_matches:
        return data_matches[-1]

    optimiser_matches = sorted(job_dir.glob("run_it*_optimiser.star"))
    if optimiser_matches:
        return optimiser_matches[-1]

    return None


def _ios_star_candidates(ios_path, field_name):
    """Resolve STAR paths referenced from a Relion optimisation set file."""
    candidates = []
    if not ios_path.exists():
        return candidates

    with open(ios_path) as handle:
        for line in handle:
            if field_name not in line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            particle_name = parts[-1].strip()
            for root in (Path("."), Path("relion"), Path("stacks"), Path("..")):
                candidate = root / particle_name
                if candidate.exists():
                    candidates.append(str(candidate))
                candidate = root / "stacks" / Path(particle_name).name
                if candidate.exists():
                    candidates.append(str(candidate))
    return candidates


def _find_relion_tomo_particles_star(parameters=None):
    """Locate the tomography particles STAR file for Relion refinement plots."""
    candidates = []
    for ios_path in (
        Path("matching_optimisation_set.star"),
        Path("relion/matching_optimisation_set.star"),
    ):
        candidates.extend(_ios_star_candidates(ios_path, "TomoParticlesFile"))

    for pattern in (
        "matching.star",
        "relion/matching.star",
        "stacks/*_particles.star",
        "relion/stacks/*_particles.star",
        "../relion/stacks/*_particles.star",
        "*_particles.star",
    ):
        candidates.extend(sorted(glob.glob(pattern)))

    if parameters:
        data_set = parameters.get("data_set")
        if data_set:
            for pattern in (
                f"{data_set}_particles.star",
                f"relion/{data_set}_particles.star",
                f"../relion/{data_set}_particles.star",
            ):
                if Path(pattern).exists():
                    candidates.append(pattern)

        candidates.extend(
            project_params.glob_in_nearest_data_ancestor(
                parameters.get("data_parent"),
                (
                    "relion/stacks/*_particles.star",
                    "relion/*_particles.star",
                    "relion/matching.star",
                ),
            )
        )

    if candidates:
        return candidates[-1]

    return None


def _find_relion_tomograms_star(parameters=None):
    """Locate the tomography tomograms STAR file for per-tilt CTF enrichment."""
    candidates = []
    for ios_path in (
        Path("matching_optimisation_set.star"),
        Path("relion/matching_optimisation_set.star"),
    ):
        candidates.extend(_ios_star_candidates(ios_path, "TomoTomogramsFile"))

    for pattern in (
        "matching_tomograms.star",
        "relion/matching_tomograms.star",
        "*_tomograms.star",
        "relion/*_tomograms.star",
    ):
        candidates.extend(sorted(glob.glob(pattern)))

    if parameters:
        data_set = parameters.get("data_set")
        if data_set:
            for pattern in (
                f"{data_set}_tomograms.star",
                f"relion/{data_set}_tomograms.star",
                f"../relion/{data_set}_tomograms.star",
            ):
                if Path(pattern).exists():
                    candidates.append(pattern)

        candidates.extend(
            project_params.glob_in_nearest_data_ancestor(
                parameters.get("data_parent"),
                ("relion/matching_tomograms.star", "relion/*_tomograms.star"),
            )
        )

    if candidates:
        return candidates[-1]

    return None


def _scope_optics_fallback(parameters):
    """Scope optics for reconstruction plots; errors if parameters are incomplete."""
    if not parameters:
        return None
    pixel, voltage, cs, wgh = _required_scope_optics(
        parameters, context="reconstruction plot optics"
    )
    return [pixel, voltage, cs, wgh]


def _load_relion_reconstruction_plots(refine_star_file, name, parameters=None, class_num=None):
    """Build orientation/statistics plot payloads from a Relion refine STAR file."""
    particles_star_file = _find_relion_tomo_particles_star(parameters)
    tomograms_star_file = _find_relion_tomograms_star(parameters)
    if not particles_star_file and not tomograms_star_file:
        logger.warning(
            "No tomography STAR files found for CTF; orientation plots will use zero defocus"
        )

    try:
        plots, metadata = plot.load_reconstruction_plots_from_star(
            str(refine_star_file),
            name,
            ctf_starfile=particles_star_file,
            tomograms_starfile=tomograms_star_file,
            is_tomo=True,
            mcore=False,
            optics_fallback=_scope_optics_fallback(parameters),
            **({"class_num": class_num} if class_num is not None else {}),
        )
        if plots is not None and metadata is not None:
            return plots, metadata
    except Exception as exc:
        logger.warning(
            "Relion reconstruction plots failed for %s; continuing without them: %s",
            refine_star_file,
            exc,
        )

    return _metadata_from_refine_star(refine_star_file, class_num=class_num)


def backfill_relion_reconstruction_plots(job_dir, reconstruction_id, iteration, job_kind="initial"):
    """Regenerate plot payloads for one published Relion reconstruction."""
    job_dir = Path(job_dir)
    relion_dir = job_dir / "relion"
    if job_kind == "refine3d":
        star_job_dir = relion_dir / "Refine3D" / "job001"
    elif job_kind == "class3d":
        star_job_dir = relion_dir / "Class3D" / "job001"
    elif job_kind == "helix":
        parameters = project_params.load_parameters(str(job_dir))
        previous_dir = os.getcwd()
        try:
            os.chdir(str(relion_dir))
            return _load_helix_inimodel2d_plots(reconstruction_id, parameters)
        finally:
            os.chdir(previous_dir)
    else:
        star_job_dir = relion_dir / "InitialModel" / "job001"

    parameters = project_params.load_parameters(str(job_dir))
    if job_kind == "class3d" and parameters and parameters.get("data_mode") == "tomo":
        match = re.search(r"_r(\d+)_\d+$", reconstruction_id)
        if not match:
            raise ValueError(f"Cannot determine Class3D class from {reconstruction_id}")
        class_num = int(match.group(1))
        if class_num < 1:
            raise ValueError(f"Invalid Class3D class number in {reconstruction_id}")
        exact_data = (star_job_dir / f"run_it{iteration:03d}_data.star").resolve()
        exact_model = (star_job_dir / f"run_it{iteration:03d}_model.star").resolve()
        missing = [
            str(path)
            for path in (exact_data, exact_model)
            if not path.is_file() or path.stat().st_size <= 0
        ]
        if missing:
            raise FileNotFoundError(
                f"Missing or empty Class3D iteration {iteration} particle/model STAR: "
                f"{missing}"
            )
        previous_dir = os.getcwd()
        try:
            os.chdir(str(relion_dir))
            plots, metadata = _load_relion_reconstruction_plots(
                exact_data, reconstruction_id, parameters=parameters, class_num=class_num
            )
            metadata["sigma"] = _relion_class_resolution(
                exact_model, class_num, split_halves=False
            )
            return plots, metadata
        finally:
            os.chdir(previous_dir)
    if job_kind == "initial" and parameters and parameters.get("data_mode") == "tomo":
        match = re.search(r"_r(\d+)_\d+$", reconstruction_id)
        if not match:
            raise ValueError(f"Cannot determine InitialModel class from {reconstruction_id}")
        class_num = int(match.group(1))
        raw_job_dir = (relion_dir / "InitialModel" / "job001").resolve()
        maps_dir = (job_dir / "frealign" / "maps").resolve()
        published_dir = _published_aligned_initial_model_dir(
            maps_dir, raw_job_dir, reconstruction_id, class_num, iteration
        )
        # A current READY result is convenient for immediate backfill. For an
        # older iteration, retain the published map/data symlink pair above;
        # its request folder remains the authoritative aligned snapshot after
        # the job's single READY state advances.
        if published_dir is not None:
            product_dir = published_dir
        else:
            try:
                product_dir = Path(initial_model.products(raw_job_dir, iteration))
            except (OSError, ValueError, KeyError):
                product_dir = raw_job_dir
        previous_dir = os.getcwd()
        try:
            os.chdir(str(relion_dir))
            return _load_initial_model_plots_and_metadata(
                iteration, reconstruction_id, parameters, class_num=class_num,
                job_dir=product_dir, history_dir=raw_job_dir,
            )
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("InitialModel plots unavailable for %s: %s", reconstruction_id, exc)
            return None, None
        finally:
            os.chdir(previous_dir)

    refine_star_file = _resolve_relion_refinement_star(star_job_dir, iteration)
    if refine_star_file is None:
        return None, None

    previous_dir = os.getcwd()
    try:
        os.chdir(str(relion_dir))
        return _load_relion_reconstruction_plots(
            refine_star_file, reconstruction_id, parameters=parameters
        )
    finally:
        os.chdir(previous_dir)


def _metadata_from_refine_star(refine_star_file, class_num=None):
    """Best-effort metadata when orientation plots cannot be generated."""
    consolidated_plot_outputs, consolidated_metadata, _ = _empty_reconstruction_payload()
    try:
        star_metadata = pyp_metadata.parse_star_tables(str(refine_star_file))
        refinemeta = pyp_metadata._particle_table_from_star_tables(star_metadata)
        if class_num is not None:
            if Relion.CLASS in refinemeta.columns:
                refinemeta = refinemeta[refinemeta[Relion.CLASS].astype(int) == class_num]
            elif class_num != 1:
                raise ValueError(f"Missing particle class assignments in {refine_star_file}")
        particle_count = int(refinemeta.shape[0])
        consolidated_metadata["particles_used"] = particle_count
        consolidated_metadata["particles_total"] = particle_count
    except Exception as exc:
        logger.warning("Could not read particle count from %s: %s", refine_star_file, exc)
    return consolidated_plot_outputs, consolidated_metadata


def _relion_model_fsc(model_path, class_num):
    """Read the native gold-standard FSC; omit DC from finite-resolution plots."""
    tables = pyp_metadata.parse_star_tables(str(model_path))
    table = tables.get(f"data_model_class_{class_num}")
    fields = ["rlnAngstromResolution", "rlnGoldStandardFsc"]
    if table is None or not set(fields + ["rlnResolution"]).issubset(table.columns):
        raise ValueError(f"Missing split-half FSC for class {class_num}: {model_path}")
    values = table[fields].to_numpy(dtype=float)
    finite = np.isfinite(values).all(axis=1) & (values[:, 0] > 0)
    finite &= table["rlnResolution"].to_numpy(dtype=float) > 0
    if not finite.any():
        raise ValueError(f"No finite split-half FSC: {model_path}")
    return values[finite]


def _relion_class_resolution(model_path, class_num, split_halves):
    """Return an optional resolution estimate; zero means unavailable to the website."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing RELION model: {model_path}")
    if split_halves:
        value = _star_scalar(model_path, ("_rlnCurrentResolution",))
    else:
        table = pyp_metadata.parse_star_tables(str(model_path)).get("data_model_classes")
        if table is None or class_num > len(table):
            raise ValueError(f"Missing class {class_num}: {model_path}")
        value = table.iloc[class_num - 1].get("rlnEstimatedResolution")
    try:
        resolution = float(value)
    except (TypeError, ValueError):
        return 0.0
    # An unavailable estimate does not invalidate a complete map or its tables.
    # Keep the native value in the STAR; omit it from numerical web histories.
    return resolution if np.isfinite(resolution) and resolution > 0 else 0.0


def _validate_relion_final_products(job_dir, class_num):
    """Check one completed producer before replacing any current scientific links."""
    job_dir = Path(job_dir)
    full = job_dir / f"run_class{class_num:03d}.mrc"
    halves = [job_dir / f"run_half{half}_class{class_num:03d}_unfil.mrc" for half in (1, 2)]
    for path in [full] + halves:
        if not _mrc_volume_is_complete(path):
            raise FileNotFoundError(f"Missing/incomplete final RELION map: {path}")
    source = mrc.readHeaderFromFile(str(full))
    frame_keys = ("mapc", "mapr", "maps", "nxstart", "nystart", "nzstart",
                  "xorigin", "yorigin", "zorigin")
    for half in halves:
        header = mrc.readHeaderFromFile(str(half))
        if (header["shape"] != source["shape"]
                or not np.allclose(_relion_map_pixels(half), _relion_map_pixels(full))
                or not np.allclose([header[k] for k in frame_keys], [source[k] for k in frame_keys])):
            raise ValueError("Final RELION full map and halves have different grids")
    model_path = job_dir / "run_model.star"
    tables = pyp_metadata.parse_star_tables(str(model_path))
    classes = tables.get("data_model_classes")
    if classes is None or class_num > len(classes):
        raise ValueError(f"Missing final model class {class_num}: {model_path}")
    reference = str(classes.iloc[class_num - 1]["rlnReferenceImage"])
    if Path(_absolutize_relion_image(reference, model_path)).resolve() != full.resolve():
        raise ValueError(f"Final model references {reference}, expected {full}")
    _relion_class_resolution(model_path, class_num, True)
    _relion_model_fsc(model_path, class_num)
    particles = pyp_metadata._particle_table_from_star_tables(
        pyp_metadata.parse_star_tables(str(job_dir / "run_data.star"))
    )
    if Relion.CLASS in particles.columns:
        particles = particles[particles[Relion.CLASS].astype(int) == class_num]
    elif len(classes) != 1 or class_num != 1:
        raise ValueError(f"Missing final particle class assignments: {job_dir / 'run_data.star'}")
    if particles.empty:
        raise ValueError(f"No final particles for RELION class {class_num}")
    return full


def _publish_final_auto_refine_maps(parameters, iteration, radius, resolution_tracker, log_state, job_dir):
    """Replace the last display slot with the explicit final full-map product."""
    job_dir = Path(job_dir)
    if _is_tomo_relion_context(parameters) and job_dir.parent.name == "Refine3D":
        iteration = refinement_state.require_ready(job_dir)["iteration"]
    finals = [_validate_relion_final_products(job_dir, c)
              for c in range(1, _relion_class_count(parameters) + 1)]
    for class_num, full in enumerate(finals, start=1):
        _publish_auto_refine_map_assets(
            str(full), class_num, iteration, parameters, radius,
            resolution_tracker=resolution_tracker, log_state=log_state, job_dir=job_dir
        )
        name = f"{Path.cwd().parent.stem}_r{class_num:02d}_{iteration:02d}"
        maps_dir = Path("../frealign/maps")
        _link_refine3d_half_maps(
            job_dir / f"run_half1_class{class_num:03d}_unfil.mrc",
            job_dir / f"run_half2_class{class_num:03d}_unfil.mrc", maps_dir, name
        )
    _link_refine3d_current_half_maps(job_dir)


def _write_relion_product_metadata(name, iteration, class_num, map_file, job_dir, metadata, fsc):
    """Retain native definitions and producer tables beside the published map."""
    job_dir = Path(job_dir)
    final = Path(map_file).name == f"run_class{class_num:03d}.mrc"
    prefix = "run" if final else f"run_it{iteration:03d}"
    split = len(fsc) > 0
    initialization = iteration == 0 and not final and job_dir.parent.name == "Refine3D"
    model_suffix = "_half1_model.star" if (split or initialization) and not final else "_model.star"
    maps_dir = Path("../frealign/maps")
    for source, suffix in ((job_dir / f"{prefix}{model_suffix}", "model"),
                           (job_dir / f"{prefix}_data.star", "data")):
        _replace_frealign_map_link(source, maps_dir / f"{name}_{suffix}.star")
    if split:
        np.savetxt(maps_dir / f"{name}_fsc.txt", fsc,
                   header="rlnAngstromResolution rlnGoldStandardFsc (DC omitted)")
        definition = "rlnGoldStandardFsc (native split-half curve)"
        resolution_field = "rlnCurrentResolution (RELION current bandwidth)"
    else:
        definition = "unavailable without independent split halves"
        resolution_field = "rlnEstimatedResolution (class model estimate)"
    log_dir = Path("../frealign/log")
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / f"{name}_mreconst.log", "a") as handle:
        handle.write(f"Scientific map: {map_file}\nFSC: {definition}\n")
        if initialization:
            handle.write("Resolution: unavailable for initialization\n")
        elif metadata["sigma"] == 0:
            handle.write(f"Resolution: unavailable; {resolution_field}\n")
        else:
            handle.write(f"Resolution: {metadata['sigma']:.9g} A; {resolution_field}\n")


def _load_auto_refine_plots_and_fsc(
    iteration, class_num, name, half1_path, parameters, job_dir="Refine3D/job001",
    history_dir=None,
):
    """Use the exact map producer's particle/model tables for tomography."""
    job_dir = Path(job_dir)
    if parameters.get("data_mode") != "tomo":
        refine_star_file = _resolve_relion_refinement_star(job_dir, iteration)
        block_params = project_params.load_parameters("..")
        if refine_star_file is not None:
            plots, metadata = _load_relion_reconstruction_plots(
                refine_star_file, name, parameters=block_params
            )
        else:
            plots, metadata, _ = _empty_reconstruction_payload()
        _, _, fscs = _empty_reconstruction_payload()
        return plots, metadata, fscs

    final = Path(half1_path).name == f"run_class{class_num:03d}.mrc"
    if final and job_dir.parent.name == "Refine3D":
        completed = refinement_state.require_ready(job_dir)
        if iteration != completed["iteration"]:
            raise ValueError("Final Refine3D publication iteration differs from its completed attempt")
    prefix = "run" if final else f"run_it{iteration:03d}"
    data_path = job_dir / f"{prefix}_data.star"
    split_halves = final or (job_dir / f"{prefix}_half1_class{class_num:03d}.mrc").is_file()
    model_path = job_dir / f"{prefix}{'' if final or not split_halves else '_half1'}_model.star"
    if not data_path.is_file() or not model_path.is_file():
        raise FileNotFoundError(f"Missing publication tables: {data_path}, {model_path}")
    particles = pyp_metadata._particle_table_from_star_tables(pyp_metadata.parse_star_tables(str(data_path)))
    classes = pyp_metadata.parse_star_tables(str(model_path)).get("data_model_classes")
    if classes is None or (Relion.CLASS not in particles.columns and (len(classes) != 1 or class_num != 1)):
        raise ValueError(f"Missing particle class assignments: {data_path}")
    plots, metadata = _load_relion_reconstruction_plots(
        data_path, name, parameters=parameters, class_num=class_num
    )
    if iteration == 0 and not final and job_dir.parent.name == "Refine3D":
        # The starting reference has no measured refinement resolution or FSC.
        metadata["sigma"] = 0
        plots["relion_resolution_history"] = {"iterations": [], "resolutions": []}
        return plots, metadata, np.empty((0, 2))
    metadata["sigma"] = _relion_class_resolution(model_path, class_num, split_halves)
    fsc = _relion_model_fsc(model_path, class_num) if split_halves else np.empty((0, 2))
    history = {"iterations": [], "resolutions": []}
    suffix = "_half1_model.star" if split_halves else "_model.star"
    history_dir = Path(history_dir) if history_dir is not None else job_dir
    for previous in range(1, iteration + 1):
        previous_model = history_dir / f"run_it{previous:03d}{suffix}"
        if previous_model.is_file():
            try:
                resolution = _relion_class_resolution(previous_model, class_num, split_halves)
            except (OSError, ValueError, KeyError, IndexError) as exc:
                if history_dir.parent.name != "InitialModel" or previous == iteration:
                    raise
                logger.warning("Skipping unavailable InitialModel history %s: %s", previous_model, exc)
                continue
            if resolution > 0:
                history["iterations"].append(previous)
                history["resolutions"].append(resolution)
    if final and history["iterations"] and history["iterations"][-1] == iteration:
        history["resolutions"][-1] = metadata["sigma"]
    plots["relion_resolution_history"] = history
    return plots, metadata, fsc


def _is_refine3d_full_class_map(path):
    """True for run_itXXX_classYYY.mrc (excludes half/avg maps)."""
    return bool(re.fullmatch(r"run_it\d+_class\d+", Path(path).stem))


def _publish_auto_refine_map_assets(
    map_file,
    class_num,
    iteration,
    parameters,
    radius,
    source_bld=None,
    resolution_tracker=None,
    log_state=None,
    job_dir="Refine3D/job001",
):
    """Publish one Refine3D / Class3D class map to frealign/maps and the website."""
    dataset_name = Path.cwd().parent.stem
    name = f"{dataset_name}_r{class_num:02d}_{iteration:02d}"
    maps_dir = Path("../frealign/maps")
    maps_dir.mkdir(parents=True, exist_ok=True)

    if parameters.get("data_mode") == "tomo":
        plots, metadata, fscs = _load_auto_refine_plots_and_fsc(
            iteration, class_num, name, map_file, parameters, job_dir=job_dir
        )

    output_png = maps_dir / f"{name}_map.png"
    if parameters.get("data_mode") == "tomo":
        pixels = _relion_map_pixels(map_file)
        if not np.allclose(pixels, pixels[0]):
            raise ValueError("Tomography map crops require isotropic sampling")
        radius *= _relion_refine_angpix(parameters) / pixels[0]
    lim = frealign.build_map_montage(map_file, radius, str(output_png))
    img2webp(str(output_png), str(output_png).replace(".png", ".webp"), "-resize 1024x")
    os.remove(output_png)

    rec = mrc.read(map_file)
    crop = slice(lim, -lim if lim else None)
    cropped = rec[crop, crop, crop] if parameters.get("data_mode") == "tomo" else rec[lim:-lim, lim:-lim, lim:-lim]
    _write_relion_map(cropped, map_file, maps_dir / f"{name}_crop.mrc")

    target_map = maps_dir / f"{name}.mrc"
    if target_map.exists():
        os.remove(target_map)
    symlink_relative(map_file, str(target_map))

    if source_bld and Path(source_bld).exists():
        target_bld = maps_dir / f"{name}.bild"
        if target_bld.exists():
            os.remove(target_bld)
        symlink_relative(str(source_bld), str(target_bld))

    if parameters.get("data_mode") != "tomo":
        plots, metadata, fscs = _load_auto_refine_plots_and_fsc(
            iteration, class_num, name, map_file, parameters, job_dir=job_dir
        )
    if parameters.get("data_mode") != "tomo":
        plots = _attach_relion_resolution_history(plots, resolution_tracker)
    _write_relion_reconstruction_log(name, iteration, log_state)
    if parameters.get("data_mode") == "tomo":
        _write_relion_product_metadata(name, iteration, class_num, map_file, job_dir, metadata, fscs)
    save_reconstruction_to_website(
        name=name, fsc=fscs, plots=plots, metadata=metadata
    )


def _replace_frealign_map_link(src, dest):
    """Replace ``dest`` with a relative symlink to ``src``."""
    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    symlink_relative(src, dest)


def _link_refine3d_half_maps(half1_path, half2_path, maps_dir, stem):
    """Symlink a half-map pair into frealign/maps as ``{stem}_half1.mrc`` and ``_half2.mrc``."""
    maps_dir = Path(maps_dir)
    maps_dir.mkdir(parents=True, exist_ok=True)
    for src, suffix in ((half1_path, "_half1"), (half2_path, "_half2")):
        if not _mrc_volume_is_complete(src):
            continue
        _replace_frealign_map_link(src, maps_dir / f"{stem}{suffix}.mrc")


def _link_refine3d_current_half_maps(job_dir, maps_dir=None):
    """Link final ``run_half{1,2}_classNNN_unfil.mrc`` into frealign/maps.

    Also exposes that pair as ``{dataset}_rNN_half1.mrc`` and ``_half2.mrc``.
    Iteration half maps (``run_it*_half*.mrc``) are left in the Refine3D job.
    """
    job_dir = Path(job_dir)
    dataset_name = Path.cwd().parent.stem
    maps_dir = Path("../frealign/maps") if maps_dir is None else Path(maps_dir)
    for half1 in sorted(job_dir.glob("run_half1_class*_unfil.mrc")):
        class_token = half1.stem.split("_class", 1)[-1].replace("_unfil", "")
        try:
            class_num = int(class_token)
        except ValueError:
            continue
        half2 = job_dir / f"run_half2_class{class_num:03d}_unfil.mrc"
        if not _mrc_volume_is_complete(half1) or not _mrc_volume_is_complete(half2):
            continue
        _replace_frealign_map_link(half1, maps_dir / half1.name)
        _replace_frealign_map_link(half2, maps_dir / half2.name)
        _link_refine3d_half_maps(
            half1, half2, maps_dir, f"{dataset_name}_r{class_num:02d}"
        )


def _link_existing_refine3d_half_maps(job_dir="Refine3D/job001", maps_dir=None):
    """Link the final unfiltered Refine3D half maps already written in ``job_dir``."""
    _link_refine3d_current_half_maps(job_dir, maps_dir=maps_dir)


def _publish_auto_refine_class_map(
    iteration, class_num, parameters, radius, resolution_tracker=None, log_state=None,
    job_dir="Refine3D/job001",
):
    """Publish one Refine3D class map (half-map average) to frealign/maps and the website."""
    job_dir = Path(job_dir)
    half1_path = job_dir / f"run_it{iteration:03d}_half1_class{class_num:03d}.mrc"
    half2_path = job_dir / f"run_it{iteration:03d}_half2_class{class_num:03d}.mrc"
    if not _mrc_volume_is_complete(half1_path) or not _mrc_volume_is_complete(half2_path):
        return

    if iteration > 0 and parameters.get("data_mode") != "tomo":
        model_path = job_dir / f"run_it{iteration:03d}_half1_model.star"
        resolution = _star_scalar(model_path, ("_rlnCurrentResolution",))
        if resolution is None:
            raise FileNotFoundError(f"Incomplete Refine3D model: {model_path}")

        if iteration in resolution_tracker["iterations"]:
            index = resolution_tracker["iterations"].index(iteration)
            resolution_tracker["resolutions"][index] = float(resolution)
        else:
            resolution_tracker["iterations"].append(iteration)
            resolution_tracker["resolutions"].append(float(resolution))

    avg_map_path = job_dir / f"run_it{iteration:03d}_avg_class{class_num:03d}.mrc"
    avg_map = _average_relion_half_maps(
        str(half1_path), str(half2_path), avg_map_path,
        refresh=parameters.get("data_mode") == "tomo",
    )
    source_bld = str(half1_path).replace(".mrc", "_angdist.bild")
    _publish_auto_refine_map_assets(
        avg_map,
        class_num,
        iteration,
        parameters,
        radius,
        source_bld=source_bld,
        resolution_tracker=resolution_tracker,
        log_state=log_state,
        job_dir=job_dir,
    )


def _publish_auto_refine_full_class_map(
    map_file, class_num, iteration, parameters, radius, resolution_tracker=None, log_state=None,
    job_dir="Refine3D/job001",
):
    """Publish one Refine3D class map from 3D classification (K>1, no half maps)."""
    job_dir = Path(job_dir)
    if parameters.get("data_mode") != "tomo":
        model_path = job_dir / f"run_it{iteration:03d}_model.star"
        resolution = _star_scalar(model_path, ("_rlnCurrentResolution",))
        if resolution is None:
            raise FileNotFoundError(f"Incomplete Class3D model: {model_path}")

        if iteration in resolution_tracker["iterations"]:
            index = resolution_tracker["iterations"].index(iteration)
            resolution_tracker["resolutions"][index] = float(resolution)
        else:
            resolution_tracker["iterations"].append(iteration)
            resolution_tracker["resolutions"].append(float(resolution))

    source_bld = Path(str(map_file).replace(".mrc", "_angdist.bild"))
    _publish_auto_refine_map_assets(
        map_file,
        class_num,
        iteration,
        parameters,
        radius,
        source_bld=source_bld,
        resolution_tracker=resolution_tracker,
        log_state=log_state,
        job_dir=job_dir,
    )


def _publish_ready_auto_refine_iterations(
    parameters, published_iterations, final=False, resolution_tracker=None, log_state=None,
    job_dir="Refine3D/job001",
):
    """Publish maps for each finished Refine3D / Class3D iteration."""
    num_classes = _relion_class_count(parameters)
    radius = _initial_model_map_radius(parameters)
    job_dir = Path(job_dir)
    tomo_class3d = parameters.get("data_mode") == "tomo" and job_dir.parent.name == "Class3D"
    tomo_refine = parameters.get("data_mode") == "tomo" and job_dir.parent.name == "Refine3D"
    if final and parameters.get("data_mode") == "tomo" and job_dir.parent.name == "Refine3D":
        refinement_state.require_ready(job_dir)
        for class_num in range(1, num_classes + 1):
            _validate_relion_final_products(job_dir, class_num)

    half_iterations = sorted(
        {
            int(path.stem.split("_half1")[0].replace("run_it", ""))
            for path in job_dir.glob("run_it*_half1_class001.mrc")
        }
    )
    class_iterations = sorted(
        {
            int(path.stem.split("_class")[0].replace("run_it", ""))
            for path in job_dir.glob("run_it*_class001.mrc")
            if _is_refine3d_full_class_map(path)
            and int(path.stem.split("_class")[0].replace("run_it", "")) > 0
        }
    )

    # Prefer half-map publishing when available (auto-refine with split halves).
    # Otherwise publish full class maps (3D classification when K>1).
    use_half_maps = bool(half_iterations)
    iterations = half_iterations if use_half_maps else class_iterations

    final_class_iteration = None
    if final and parameters.get("data_mode") == "tomo" and job_dir.parent.name == "Class3D":
        # Refresh the requested completed iteration even if a partial table was previewed.
        final_class_iteration = _first_positive_param(parameters, RELION_ITER_KEYS, 25, cast=int)
        final_class_maps = [
            job_dir / f"run_it{final_class_iteration:03d}_class{class_num:03d}.mrc"
            for class_num in range(1, num_classes + 1)
        ]
        incomplete = [str(path) for path in final_class_maps if not _mrc_volume_is_complete(path)]
        if incomplete:
            raise FileNotFoundError(f"Incomplete final Class3D maps: {incomplete}")

    for iteration in iterations:
        if log_state is not None and iteration < log_state.get("minimum_iteration", 0):
            continue
        if iteration in published_iterations and iteration != final_class_iteration:
            continue
        if (tomo_class3d or tomo_refine) and not final:
            # A later native header closes this iteration's stdout bucket.
            current = (log_state or {}).get("current_iteration")
            if tomo_refine:
                current = (resolution_tracker or {}).get("iteration") or current
            if current is None or iteration >= current:
                continue

        if use_half_maps:
            class_nums = []
            for class_num in range(1, num_classes + 1):
                half1 = job_dir / f"run_it{iteration:03d}_half1_class{class_num:03d}.mrc"
                half2 = job_dir / f"run_it{iteration:03d}_half2_class{class_num:03d}.mrc"
                if _mrc_volume_is_complete(half1) and _mrc_volume_is_complete(half2):
                    class_nums.append(class_num)
            next_iter_started = (
                job_dir / f"run_it{iteration + 1:03d}_half1_class001.mrc"
            ).exists()
            ready_count = len(class_nums)
        else:
            class_files = [
                job_dir / f"run_it{iteration:03d}_class{class_num:03d}.mrc"
                for class_num in range(1, num_classes + 1)
            ]
            existing = [path for path in class_files if _mrc_volume_is_complete(path)]
            class_nums = [int(path.stem.split("_class")[-1]) for path in existing]
            next_iter_started = (
                job_dir / f"run_it{iteration + 1:03d}_class001.mrc"
            ).exists()
            ready_count = len(existing)

        if not class_nums:
            continue
        if tomo_class3d and ready_count != num_classes:
            continue

        max_iteration = iterations[-1]
        iteration_finished = (
            ready_count == num_classes
            or next_iter_started
            or (final and iteration == max_iteration)
        )
        if not iteration_finished:
            continue

        try:
            for class_num in class_nums:
                if use_half_maps:
                    _publish_auto_refine_class_map(
                        iteration,
                        class_num,
                        parameters,
                        radius,
                        resolution_tracker=resolution_tracker,
                        log_state=log_state,
                        job_dir=job_dir,
                    )
                else:
                    map_path = job_dir / f"run_it{iteration:03d}_class{class_num:03d}.mrc"
                    if not _mrc_volume_is_complete(map_path):
                        raise FileNotFoundError(f"Incomplete Refine3D map: {map_path}")
                    _publish_auto_refine_full_class_map(
                        str(map_path),
                        class_num,
                        iteration,
                        parameters,
                        radius,
                        resolution_tracker=resolution_tracker,
                        log_state=log_state,
                        job_dir=job_dir,
                    )
        except Exception as exc:
            if iteration == final_class_iteration:
                raise
            # Relion may still be writing the MRC; retry on a later log line.
            logger.warning(
                "Skipping incomplete Refine3D maps for iteration %s: %s",
                iteration,
                exc,
            )
            continue
        published_iterations.add(iteration)

    if final and parameters.get("data_mode") == "tomo" and job_dir.name == "job001" and job_dir.parent.name == "Refine3D":
        if not iterations:
            raise FileNotFoundError(f"No RELION refinement iterations in {job_dir}")
        _publish_final_auto_refine_maps(
            parameters, iterations[-1], radius, resolution_tracker, log_state, job_dir
        )
    elif final and use_half_maps:
        _link_refine3d_current_half_maps(job_dir)


def _spa_initial_gpu_options(parameters):
    """Relion 3D initial reference GPU flags; ids come from PYP, not the form."""
    if relion_wants_gpu(parameters):
        return f' --gpu "{_relion_managed_gpu_ids(parameters)}"'
    return ""


def _spa_initial_thread_count(parameters):
    if _param_is_set(parameters.get("slurm_relion_tasks")):
        return _relion_initial_model_threads(parameters)
    value = parameters.get("slurm_relion_j")
    if _param_is_set(value) and int(value) > 0:
        return int(value)
    return 1


def _align_spa_initial_symmetry(parameters, iter_count):
    """Run relion_align_symmetry as Relion's 3D initial reference job does."""
    model_star = Path(f"InitialModel/job001/run_it{iter_count:03d}_model.star")
    if not model_star.exists():
        matches = sorted(glob.glob("InitialModel/job001/run_it*_model.star"))
        if not matches:
            raise FileNotFoundError(
                f"Cannot find {model_star} for relion_align_symmetry"
            )
        model_star = Path(matches[-1])
    output_map = Path("InitialModel/job001/initial_model.mrc")
    sym = _spa_initial_symmetry(parameters)
    run_c1 = parameters.get("relion_initial_optimize_run_c1", True)
    align_sym = sym if run_c1 and str(sym).upper() != "C1" else "C1"
    command = (
        f"{get_relion_path(parameters)}/relion_align_symmetry"
        f" --i {model_star}"
        f" --o {output_map}"
        f" --sym {align_sym}"
        f" --apply_sym --select_largest_class"
    )
    logger.info("Align symmetry: %s", command)
    local_run.stream_shell_command(command)
    if not output_map.exists():
        raise FileNotFoundError(f"Symmetrised initial model not created: {output_map}")
    return str(output_map)


def _recenter_relion_input(parameters, ios, job_dir, reference=None):
    """Recenter tomography particles and matching reference along Z."""
    tab = "relion_initial_optimize" if reference is None else "relion_gui_optim"
    shift = float(parameters.get(f"{tab}_recenter_z") or 0)
    if not math.isfinite(shift):
        raise ValueError("Recenter Z must be finite")
    if not shift:
        return ios, reference

    sym = _spa_initial_symmetry(parameters) if reference is None else _relion_symmetry(parameters)
    if not re.fullmatch(r"C[1-9]\d*", str(sym).upper()):
        raise ValueError("Recenter Z requires cyclic symmetry")

    job_dir = Path(job_dir)
    members = _resolved_tomo_ios_members(ios)
    particles_star = members["_rlnTomoParticlesFile"]

    def run(command, output):
        output.unlink(missing_ok=True)
        result = local_run.stream_shell_command(command)
        local_run.require_shell_success(result, command)
        if not output.is_file() or not output.stat().st_size:
            raise FileNotFoundError(f"Recenter output missing: {output}")

    particles_out = job_dir / "recentered_particles.star"
    run(f"{get_relion_path(parameters)}/relion_star_handler --i {shlex.quote(str(particles_star))}"
        f" --o {particles_out} --center --center_Z {-shift:g}", particles_out)

    if reference:
        pixels = {float(row["_rlnImagePixelSize"]) for row in _iter_star_loop_rows(particles_star, "data_optics")}
        if len(pixels) != 1 or not all(math.isfinite(pixel) and pixel > 0 for pixel in pixels):
            raise ValueError("Recenter requires one valid particle pixel size")
        particle_pixel = pixels.pop()

        def shift_map(image, name):
            image = project_params.resolve_path(image)
            header = mrc.readHeaderFromFile(image)
            map_pixel = header["zlen"] / header["mz"] if header["mz"] else 0
            if not math.isfinite(map_pixel) or map_pixel <= 0:
                raise ValueError(f"Invalid Z pixel size in {image}")
            output = job_dir / f"recentered_{name}.mrc"
            run(f"{get_relion_path(parameters)}/relion_image_handler --i {shlex.quote(str(image))}"
                f" --o {output} --shift_z {shift * particle_pixel / map_pixel:g}", output)
            return str(output)

        reference = shift_map(reference, "reference")
        mask = parameters.get("relion_refine_general_solvent_mask")
        if mask and not parameters.get("relion_gui_optim_keep_mask_fixed"):
            mask = shift_map(mask, "mask")
            parameters["relion_gui_io_solvent_mask"] = mask
            parameters["relion_refine_general_solvent_mask"] = mask

    ios_out = job_dir / "recentered_optimisation_set.star"
    members["_rlnTomoParticlesFile"] = particles_out
    _write_tomo_ios(ios, ios_out, members)
    return str(ios_out), reference


def _initial_refine_relion_command(parameters, *, spa):
    """relion_refine argv for Initial Model: schema flags plus hardcoded extras."""
    _ensure_spa_initial_particle_params(parameters)
    iter_count = _spa_initial_iter_count(parameters)
    num_classes = _spa_initial_num_classes(parameters)
    particle_diameter = _spa_initial_particle_diameter(parameters)
    sym = _spa_initial_symmetry(parameters)
    run_c1 = _param_enabled(parameters.get("relion_initial_optimize_run_c1", True))
    # SPA and TOMO both run VDAM in C1 when requested; TOMO then applies the
    # symmetry in the separate pose-consistent native finalization step.
    if spa:
        refine_sym = "C1" if run_c1 else sym
    else:
        refine_sym = initial_model.effective_symmetry(
            _tomo_initial_model_settings(parameters)
        )
    tau2 = relion_schema_value(parameters, "--tau2_fudge")
    if not _param_is_set(tau2):
        tau2 = parameters.get("relion_initial_optimize_tau2_fudge")
    if not _param_is_set(tau2):
        tau2 = parameters.get("relion_refine_general_tau2_fudge", 4)
    pool = relion_schema_value(parameters, "--pool")
    if not _param_is_set(pool):
        pool = parameters.get("relion_initial_compute_pool")
    if not _param_is_set(pool):
        pool = parameters.get("relion_refine_computation_pool", 3)
    threads = (
        _spa_initial_thread_count(parameters)
        if spa
        else _relion_initial_model_threads(parameters)
    )

    command = (
        f"{get_relion_path(parameters)}/relion_refine"
        f" --o InitialModel/job001/run"
        f" --grad --denovo_3dref"
        f" --pipeline_control InitialModel/job001/"
        f" --j {threads}"
        f" --pad 1"
        f" --sym {refine_sym}"
        f" --particle_diameter {particle_diameter}"
        f" --tau2_fudge {tau2}"
        f" --K {num_classes}"
        f" --iter {iter_count}"
        f" --pool {pool}"
    )
    if spa:
        command += (
            f" --i {_spa_particles_arg(parameters)}"
            f" --zero_mask"
            f" --oversampling 1 --healpix_order 1 --offset_range 6 --offset_step 2 --auto_sampling"
        )
    else:
        if not relion_continue_requested(parameters):
            command += " --zero_mask"
        healpix = parameters.get("relion_refine_orientations_healpix_order", 2)
        offset_range = parameters.get("relion_refine_orientations_offset_range", 5)
        offset_step = parameters.get("relion_refine_orientations_offset_step", 1)
        oversampling = parameters.get("relion_refine_orientations_oversampling", 1)
        if not relion_continue_requested(parameters):
            ios = _tomo_relion_ios_arg(parameters)
            ios, _ = _recenter_relion_input(parameters, ios, "InitialModel/job001")
            command += f" --ios {ios}"
        command += (
            f" --healpix_order {healpix}"
            f" --offset_range {offset_range}"
            f" --offset_step {offset_step}"
            f" --oversampling {oversampling}"
            f" --dont_combine_weights_via_disc"
        )
    if parameters.get("relion_initial_ctf_ctf", True):
        command += " --ctf"
        if parameters.get("relion_initial_ctf_intact_first_peak"):
            command += " --ctf_intact_first_peak"
    if parameters.get("relion_initial_optimize_flatten_solvent", True):
        command += " --flatten_solvent"
    if spa:
        if not parameters.get("relion_initial_compute_combine_thru_disc"):
            command += " --dont_combine_weights_via_disc"
        if parameters.get("relion_initial_compute_parallel_disc_io", True) is False:
            command += " --no_parallel_disc_io"
        if parameters.get("relion_initial_compute_preread_images"):
            command += " --preread_images"
        else:
            command += _relion_pyp_scratch_option(
                parameters,
                _relion_flag_enabled(
                    parameters.get("relion_initial_compute_scratch_dir")
                ),
            )
        command += _spa_initial_gpu_options(parameters)
    else:
        command += _relion_gpu_options(parameters)
    command += _relion_blush_options(parameters)
    command = _merge_relion_schema_flags(
        command,
        parameters,
        skip_flags={"--sym", "--gpu", "--blush", "--ref", "--solvent_mask", "--zero_mask"},
    )
    prepared = prepare_relion_continue(parameters, "InitialModel/job001")
    if prepared is _CONTINUE_SKIP:
        return command
    return with_relion_continue(command, prepared)


def _initial_refine_relion_spa(parameters):
    """SPA 3D initial reference: Relion InitialModel VDAM + optional align_symmetry."""
    iter_count = _spa_initial_iter_count(parameters)
    class_map = f"InitialModel/job001/run_it{iter_count:03d}_class001.mrc"
    aligned_map = "InitialModel/job001/initial_model.mrc"
    os.makedirs("InitialModel/job001", exist_ok=True)
    if (
        not relion_continue_requested(parameters)
        and Path(aligned_map).exists()
        and Path(class_map).exists()
    ):
        logger.info("Initial model already exists: %s", aligned_map)
        return aligned_map

    command = _initial_refine_relion_command(parameters, spa=True)

    logger.info("Initial model (de novo): %s", command)

    published_iterations = set()
    resolution_tracker = _new_relion_resolution_tracker()
    log_state = _new_relion_command_log_state()

    def obs(line):
        _publish_ready_initial_model_iterations(
            parameters,
            published_iterations,
            final=False,
            resolution_tracker=resolution_tracker,
            log_state=log_state,
        )

    _stream_relion_shell_command(
        command, obs, resolution_tracker, log_state
    )
    _publish_ready_initial_model_iterations(
        parameters,
        published_iterations,
        final=True,
        resolution_tracker=resolution_tracker,
        log_state=log_state,
    )

    if not Path(class_map).exists():
        raise FileNotFoundError(f"Initial model not created: {class_map}")
    return _align_spa_initial_symmetry(parameters, iter_count)


def _initial_refine_relion_tomo(parameters):
    """Run/resume VDAM; publish aligned audit poses and preserve source input."""
    settings = _tomo_initial_model_settings(parameters)
    iteration = settings["iteration"]
    job_dir = Path("InitialModel/job001")
    if job_dir.is_symlink() or job_dir.parent.is_symlink():
        raise ValueError("InitialModel output must be owned by this block, not an upstream symlink")
    job_dir.mkdir(parents=True, exist_ok=True)
    with initial_model.output_lock(job_dir):
        raw_map = job_dir / f"run_it{iteration:03d}_class001.mrc"
        continuing = relion_continue_requested(parameters)
        request = initial_model.vdam_request(parameters, RELION_CONTINUE_ARG)
        extension_grant = None
        alignment_only = False
        alignment_needed = settings["run_c1"] and settings["symmetry"].upper() != "C1"

        if raw_map.is_file() and not continuing:
            optimiser = job_dir / f"run_it{iteration:03d}_optimiser.star"
            zero_mask = None
            if optimiser.is_file():
                zero_mask = _relion_scalar_values(
                    optimiser, "data_optimiser_general"
                ).get("_rlnDoZeroMask")
            if zero_mask != "1":
                raise ValueError(
                    "Existing InitialModel result was not generated with zero masking, "
                    "which is now the default for fresh runs. Use Continue to retain "
                    "its saved settings, or create a fresh ab-initio block."
                )

        _ensure_tomo_relion_runtime_stacks(parameters)

        if (not continuing and raw_map.is_file() and not alignment_needed
                and not (job_dir / initial_model.STATE).exists()
                and not (job_dir / initial_model.VDAM_REQUEST).exists()):
            # Preserve pre-patch, unaligned producers; no new frame is claimed.
            _publish_ready_initial_model_iterations(parameters, set(), final=True)
            return str(raw_map)

        if not continuing and not raw_map.is_file():
            native_outputs = [path for path in job_dir.iterdir()
                              if re.match(r"run_it\d{3,}_", path.name)]
            if native_outputs:
                raise ValueError(
                    "Existing InitialModel iteration outputs require explicit Continue or a fresh block; "
                    "a fresh VDAM launch would replace checkpoint evidence."
                )

        if continuing or raw_map.is_file():
            # Continue preparation can prune later iterations. Validate the
            # immutable source-particle snapshot before that mutation occurs.
            initial_model.input_record(job_dir)

        if continuing:
            checkpoint = validate_relion_continue(parameters.get(RELION_CONTINUE_ARG), tomo=True)
            if checkpoint.parent.resolve() != job_dir.resolve():
                raise ValueError(f"InitialModel Continue must be inside {job_dir.resolve()}")
            initial_model.validate_continue(checkpoint, initial_model.effective_symmetry(settings))
            checkpoint_iteration = int(_CONTINUE_OPTIMISER.match(checkpoint.name).group(1))
            alignment_only = checkpoint_iteration == iteration and raw_map.is_file()
            extension_grant = str(checkpoint.resolve()) + f"::iteration-{iteration}"

        if raw_map.is_file() and (not continuing or alignment_only):
            initial_model.check_vdam_request(
                job_dir, request,
                require_record=alignment_needed,
            )

        published, pending = set(), {}
        tracker, log_state = _new_relion_resolution_tracker(), _new_relion_command_log_state()
        if (continuing and not alignment_only) or not raw_map.is_file():
            # Invalidate before command preparation can prune later checkpoints.
            initial_model.begin(job_dir, settings)
            command = _initial_refine_relion_command(parameters, spa=False)
            if not continuing:
                argv = shlex.split(command)
                ios_positions = [index for index, value in enumerate(argv) if value == "--ios"]
                if len(ios_positions) != 1 or ios_positions[0] + 1 >= len(argv):
                    raise ValueError("Fresh TOMO InitialModel command must contain exactly one --ios input")
                source_ios = Path(argv[ios_positions[0] + 1]).resolve()
                initial_model.capture_input(job_dir, source_ios, _resolved_tomo_ios_members(source_ios))
            initial_model.save_vdam_request(job_dir, request)
            logger.info("Initial model (de novo): %s", command)

            def obs(line):
                _publish_ready_initial_model_iterations(
                    parameters, published, final=False, resolution_tracker=tracker,
                    log_state=log_state, pending_iterations=pending, defer_final_tomo=True,
                )

            _begin_tomo_relion_launch(command)
            _stream_relion_shell_command(command, obs, tracker, log_state)
            _require_tomo_relion_success(command)

        _validate_tomo_initial_model_products(parameters, iteration)
        initial_model.validate_continue(
            job_dir / f"run_it{iteration:03d}_optimiser.star",
            initial_model.effective_symmetry(settings),
        )
        cpus = _relion_initial_model_threads(parameters)
        final_map = initial_model.finish(
            job_dir, settings, get_relion_path(parameters), cpus,
            _tomo_initial_model_memory_bytes(cpus), _resolved_tomo_ios_members,
            extension_grant=extension_grant,
        )
        _publish_ready_initial_model_iterations(
            parameters, published, final=True, resolution_tracker=tracker,
            log_state=log_state, pending_iterations=pending,
        )
        return str(final_map)


def initial_refine_relion(parameters):
    """Run Relion de novo 3D reference generation (InitialModel only)."""
    print("AB_INITIO_PATCH: simple-symmetry-v6", flush=True)
    _enable_cuda_cache_disable()
    apply_relion_gui_aliases(parameters)
    inherit_upstream_tomo_relion_params(parameters)
    if is_spa_relion_initial(parameters):
        return _initial_refine_relion_spa(parameters)
    return _initial_refine_relion_tomo(parameters)


def _relion_helix_range_sigma(value):
    """Relion GUI range (deg) → --sigma_* (range/3), clamped to 0–90."""
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(90.0, val)) / 3.0


def _relion_helix_emits_angular_ranges(parameters):
    """Relion only applies Helix rot/tilt/psi ranges during global alignment."""
    if parameters.get("relion_gui_sampling_skip_align") or parameters.get(
        "relion_refine_orientations_skip_align"
    ):
        return False
    if parameters.get("relion_gui_sampling_local_searches"):
        return False
    return True


def _relion_helix_options(parameters):
    """Return Relion helical CLI flags matching the Relion 5.1 Helix tab."""
    if not (
        parameters.get("relion_gui_helix_helix")
        or parameters.get("relion_gui_io_helix")
    ):
        return ""
    options = " --helix"
    inner = parameters.get("relion_gui_helix_helical_inner_diameter")
    if inner not in (None, "", -1):
        options += f" --helical_inner_diameter {inner}"
    outer = parameters.get("relion_gui_helix_helical_outer_diameter")
    if outer not in (None, ""):
        options += f" --helical_outer_diameter {outer}"
    asu = parameters.get("relion_gui_helix_helical_nr_asu")
    if asu not in (None, "", 0):
        options += f" --helical_nr_asu {asu}"
    twist = parameters.get("relion_gui_helix_helical_twist_initial")
    if twist not in (None, ""):
        options += f" --helical_twist_initial {twist}"
    rise = parameters.get("relion_gui_helix_helical_rise_initial")
    if rise not in (None, ""):
        options += f" --helical_rise_initial {rise}"
    z_pct = parameters.get("relion_gui_helix_helical_z_percentage")
    if z_pct not in (None, "", -1):
        options += f" --helical_z_percentage {float(z_pct) / 100.0}"
    if parameters.get("relion_gui_helix_do_local_search_helical_symmetry"):
        options += " --helical_symmetry_search"
        twist_min = parameters.get("relion_gui_helix_helical_twist_min")
        if twist_min not in (None, ""):
            options += f" --helical_twist_min {twist_min}"
        twist_max = parameters.get("relion_gui_helix_helical_twist_max")
        if twist_max not in (None, ""):
            options += f" --helical_twist_max {twist_max}"
        twist_step = parameters.get("relion_gui_helix_helical_twist_inistep")
        if twist_step not in (None, "", 0, 0.0):
            options += f" --helical_twist_inistep {twist_step}"
        rise_min = parameters.get("relion_gui_helix_helical_rise_min")
        if rise_min not in (None, ""):
            options += f" --helical_rise_min {rise_min}"
        rise_max = parameters.get("relion_gui_helix_helical_rise_max")
        if rise_max not in (None, ""):
            options += f" --helical_rise_max {rise_max}"
        rise_step = parameters.get("relion_gui_helix_helical_rise_inistep")
        if rise_step not in (None, "", 0, 0.0):
            options += f" --helical_rise_inistep {rise_step}"
    if parameters.get("relion_gui_helix_helical_keep_tilt_prior_fixed", True):
        options += " --helical_keep_tilt_prior_fixed"
    if _relion_helix_emits_angular_ranges(parameters):
        for gui_key, flag in (
            ("relion_gui_helix_range_tilt", "--sigma_tilt"),
            ("relion_gui_helix_range_psi", "--sigma_psi"),
            ("relion_gui_helix_range_rot", "--sigma_rot"),
        ):
            sigma = _relion_helix_range_sigma(parameters.get(gui_key))
            if sigma is not None:
                options += f" {flag} {sigma}"
        distance = parameters.get("relion_gui_helix_helical_range_distance")
        try:
            distance = float(distance)
        except (TypeError, ValueError):
            distance = -1
        if distance > 0:
            options += f" --helical_sigma_distance {distance / 3.0}"
            nstart = parameters.get("relion_gui_helix_helical_nstart")
            if nstart not in (None, ""):
                options += f" --helical_nstart {nstart}"
    return options


def _relion_blush_options(parameters):
    if not relion_schema_value(parameters, "--blush"):
        return ""
    options = " --blush"
    version = _relion_block_value(parameters, "blush_version") or ""
    version = {
        "v1_0": "v1.0",
        "v1.0": "v1.0",
        "amy_v1_0": "amy-v1.0",
        "amy-v1.0": "amy-v1.0",
    }.get(version, version)
    if version:
        options += f" --blush_model {version}"
    if parameters.get("relion_refine_expert_blush_skip_spectral_trailing"):
        options += " --blush_skip_spectral_trailing"
    return options


def _relion_additional_args(parameters):
    extra = _relion_block_value(parameters, "additional_args") or ""
    return f" {extra}" if extra.strip() else ""


def _relion_compute_cli_options(parameters):
    """Relion Compute-tab flags shared by Class2D / Class3D / Refine3D."""
    apply_relion_gui_aliases(parameters)
    pool = parameters.get("relion_gui_compute_pool")
    if pool is None:
        pool = parameters.get("relion_refine_computation_pool", 3)
    options = f" --pool {pool}"
    options += f" --pad {_relion_pad_factor(parameters)}"
    if _relion_dont_combine_weights_via_disc(parameters):
        options += " --dont_combine_weights_via_disc"
    if _relion_no_parallel_disc_io(parameters):
        options += " --no_parallel_disc_io"
    options += _relion_preread_or_scratch_options(parameters)
    options += _relion_gpu_options(parameters, mpi=class2d_uses_em(parameters))
    options += _relion_additional_args(parameters)
    return options


_RELION_DEG_TO_HEALPIX = {
    "0.1": 8,
    "0_1": 8,
    "0.2": 7,
    "0_2": 7,
    "0.5": 6,
    "0_5": 6,
    "0.9": 5,
    "0_9": 5,
    "1.8": 4,
    "1_8": 4,
    "3.7": 3,
    "3_7": 3,
    "7.5": 2,
    "7_5": 2,
    "15": 1,
    "15.0": 1,
    "30": 0,
    "30.0": 0,
}


def _relion_degrees_to_healpix(value, default=2):
    """Degree labels or a saved healpix order (0–8) → Relion healpix order."""
    if value in (None, ""):
        return default
    if isinstance(value, str):
        mapped = _RELION_DEG_TO_HEALPIX.get(value.strip())
        if mapped is not None:
            return mapped
        try:
            value = float(value)
        except ValueError:
            return default
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    if numeric in (15, 30):
        return 1 if numeric == 15 else 0
    if numeric == int(numeric) and 0 <= int(numeric) <= 8:
        return int(numeric)
    mapped = _RELION_DEG_TO_HEALPIX.get(f"{numeric:g}")
    return mapped if mapped is not None else default


def _relion_sampling_healpix_order(parameters, default=2):
    """Sampling / Auto-sampling angular interval → --healpix_order."""
    apply_relion_gui_aliases(parameters)
    value = _relion_block_value(parameters, "healpix_order")
    return _relion_degrees_to_healpix(value, default)


def _relion_auto_local_healpix_order(parameters):
    """Relion GUI local-search degrees (or a saved healpix order) → --auto_local_healpix_order."""
    apply_relion_gui_aliases(parameters)
    value = parameters.get("relion_gui_autosampling_auto_local_healpix_order")
    if value in (None, ""):
        value = parameters.get("relion_refine_orientations_auto_local_healpix_order")
    return _relion_degrees_to_healpix(value, 4)


def _relion_pad_factor(parameters):
    """Relion GUI 'Skip padding?' → --pad 1; otherwise --pad 2. Accepts legacy int."""
    pad = parameters.get("relion_gui_compute_pad")
    if pad is None:
        pad = parameters.get("relion_refine_expert_pad")
    if pad is True or pad in ("true", "True", "yes", "1"):
        return 1
    if pad is False or pad in ("false", "False", "no"):
        return 2
    try:
        pad = int(pad)
    except (TypeError, ValueError):
        return 2
    return 1 if pad == 1 else 2


def _relion_no_parallel_disc_io(parameters):
    """Relion GUI 'Use parallel disc I/O?' No → --no_parallel_disc_io."""
    if "relion_gui_compute_parallel_disc_io" in parameters:
        return parameters.get("relion_gui_compute_parallel_disc_io") is False
    return bool(
        parameters.get("relion_gui_compute_no_parallel_disc_io")
        or parameters.get("relion_refine_computation_no_parallel_disc_io")
    )


def _relion_dont_combine_weights_via_disc(parameters):
    """Relion GUI 'Combine iterations through disc?' No → --dont_combine_weights_via_disc."""
    if parameters.get("relion_gui_compute_combine_thru_disc"):
        return False
    if parameters.get("relion_initial_compute_combine_thru_disc"):
        return False
    return True


def _relion_prior_sigma_tilt(parameters):
    """Tomography Sampling / Auto-sampling 'Prior width on tilt angle'."""
    val = relion_schema_value(parameters, "--sigma_tilt")
    try:
        if float(val) > 0:
            return val
    except (TypeError, ValueError):
        pass
    return None


def _relion_flag_enabled(value):
    if value in (True, 1, "1", "true", "True", "yes"):
        return True
    if isinstance(value, str) and value.strip() and value.strip().lower() not in (
        "false", "0", "none", "no",
    ):
        # Older jobs stored a user path; treat any non-empty path as enabled.
        return True
    return False


def _relion_copy_to_scratch_enabled(parameters):
    """Copy stacks to PYP_SCRATCH only when this block's Compute-tab checkbox is on.

    A non-empty legacy path string from older jobs also counts as enabled.
    Boolean leftovers on that string field (from a bad GUI alias) do not.
    """
    if _relion_flag_enabled(parameters.get("relion_gui_compute_scratch_dir")):
        return True
    legacy = parameters.get("relion_refine_computation_scratch_dir")
    if isinstance(legacy, bool):
        return False
    return _relion_flag_enabled(legacy)


def _relion_preread_or_scratch_options(parameters):
    """Preread into RAM, else --scratch_dir $PYP_SCRATCH when the checkbox is on."""
    if parameters.get("relion_gui_compute_preread_images") or parameters.get(
        "relion_refine_computation_preread_images"
    ):
        return " --preread_images"
    return _relion_pyp_scratch_option(
        parameters, _relion_copy_to_scratch_enabled(parameters)
    )


def _relion_pyp_scratch_option(parameters, enabled):
    """Pass Relion --scratch_dir using PYP_SCRATCH, not a user-supplied path."""
    if not enabled:
        return ""
    scratch = os.environ.get("PYP_SCRATCH") or ""
    if not str(scratch).strip():
        logger.warning("Copy particles to scratch is on, but PYP_SCRATCH is unset")
        return ""
    os.makedirs(scratch, exist_ok=True)
    if _is_tomo_relion_context(parameters):
        scratch = shlex.quote(scratch)
    return f" --scratch_dir {scratch}"


def _relion_class_count(parameters, default=1):
    apply_relion_gui_aliases(parameters)
    value = (
        parameters.get("relion_gui_optim_k")
        or parameters.get("relion_refine_general_k")
        or parameters.get("relion_initial_optimize_k")
    )
    try:
        return int(value) if value not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _relion_particle_diameter(parameters):
    """Mask diameter in Angstroms. An explicit negative value is RELION's -1 (use the box)."""
    apply_relion_gui_aliases(parameters)
    value = relion_schema_value(parameters, "--particle_diameter")
    if value is None:
        value = parameters.get("relion_gui_optim_particle_diameter")
    try:
        diameter = float(value)
    except (TypeError, ValueError):
        diameter = None
    # RELION treats a negative diameter as the image box (size × Å/pixel).
    # An empty or zero field still falls back to 2 * particle_rad.
    if diameter is not None and diameter < 0:
        return -1.0
    if diameter is None or diameter == 0:
        rad = parameters.get("particle_rad")
        if _param_has_value(rad) and rad not in (0, "0"):
            diameter = 2 * float(rad)
        else:
            default = relion_schema_default(parameters, "--particle_diameter")
            diameter = float(default) if default is not None else 200.0
    return diameter


def _relion_symmetry(parameters):
    apply_relion_gui_aliases(parameters)
    return (
        parameters.get("relion_gui_ref_sym")
        or parameters.get("relion_gui_io_sym")
        or parameters.get("particle_sym")
        or "C1"
    )


def _relion_reference_map(parameters, *, source_ios=None):
    apply_relion_gui_aliases(parameters)
    if _is_tomo_relion_context(parameters):
        # GUI auto is authoritative; the legacy alias is copied only if GUI is absent.
        reference = parameters.get("relion_gui_io_ref")
        if not _is_unresolved_relion_reference(reference):
            return _canonicalize_relion_reference_path(reference)
        selected = _tomo_selected_reference(parameters, source_ios)
        if selected:
            return selected
        return _discover_tomo_reference_map(parameters)
    # The Relion I/O "Reference map" field is the user-facing control. Honor a
    # concrete path as --ref, including nextPYP frealign/maps publish paths.
    # Only discover an upstream Relion map when the field is auto/empty.
    if _is_unresolved_relion_reference(parameters.get("relion_gui_io_ref")):
        discovered = _discover_relion_reference_map(parameters)
        if discovered:
            return discovered
    explicit = _explicit_relion_reference(
        parameters, "relion_gui_io_ref", "relion_refine_init_ref", "refine_model"
    )
    if not _is_unresolved_relion_reference(explicit):
        return _canonicalize_relion_reference_path(explicit)
    return _discover_relion_reference_map(parameters)


def _expected_refine3d_outputs(parameters, job_dir="Refine3D/job001"):
    """Return expected Refine3D / Class3D completion files."""
    job_dir = Path(job_dir)
    num_classes = _relion_class_count(parameters)
    if is_relion_class3d_block(parameters) or num_classes > 1:
        # 3D classification writes full class maps, not unfiltered half maps.
        class_maps = sorted(
            path
            for path in job_dir.glob("run_it*_class*.mrc")
            if _is_refine3d_full_class_map(path)
        )
        data_star = job_dir / "run_data.star"
        if not data_star.exists():
            data_matches = sorted(job_dir.glob("run_it*_data.star"))
            data_star = data_matches[-1] if data_matches else data_star

        if class_maps:
            latest_iter = max(
                int(path.stem.split("_class")[0].replace("run_it", ""))
                for path in class_maps
            )
            return [
                str(job_dir / f"run_it{latest_iter:03d}_class{class_num:03d}.mrc")
                for class_num in range(1, num_classes + 1)
            ] + [str(data_star)]
        return [
            str(job_dir / f"run_it001_class{class_num:03d}.mrc")
            for class_num in range(1, num_classes + 1)
        ] + [str(data_star)]

    return [
        str(job_dir / "run_half1_class001_unfil.mrc"),
        str(job_dir / "run_half2_class001_unfil.mrc"),
        str(job_dir / "run_data.star"),
    ]


def _gui_auto_refine_options(parameters):
    """Relion 5.1 GUI flags shared by SPA and tomo auto-refine (no --K, no --iter)."""
    apply_relion_gui_aliases(parameters)
    parameters["relion_refine_orientations_auto_refine"] = True
    parameters["relion_refine_general_k"] = 1
    parameters["relion_gui_optim_k"] = 1
    parameters["relion_refine_general_split_random_halves"] = True

    particle_diameter = _relion_particle_diameter(parameters)
    ini_high = _first_positive_param(parameters, RELION_INI_HIGH_KEYS, 60)
    low_join = parameters.get("relion_refine_general_low_resol_join_halves")
    try:
        low_join = float(low_join)
    except (TypeError, ValueError):
        low_join = -1
    if low_join <= 0:
        low_join = 40
    pad = _relion_pad_factor(parameters)
    mpi_j = parameters.get("slurm_relion_j") or 4
    if mpi_j <= 0:
        mpi_j = 4

    options = (
        f" --auto_refine"
        f" --split_random_halves"
        f" --ini_high {ini_high}"
        f" --particle_diameter {particle_diameter}"
        f" --sym {_relion_symmetry(parameters)}"
        f" --healpix_order {_relion_sampling_healpix_order(parameters, default=2)}"
        f" --auto_local_healpix_order {_relion_auto_local_healpix_order(parameters)}"
        f" --offset_range {parameters.get('relion_refine_orientations_offset_range', 5)}"
        f" --offset_step {parameters.get('relion_refine_orientations_offset_step', 1)}"
        f" --pool {parameters.get('relion_refine_computation_pool', 3)}"
        f" --pad {pad}"
        f" --low_resol_join_halves {low_join}"
        f" --j {mpi_j}"
    )
    if parameters.get("relion_refine_corrections_ctf", True):
        options += " --ctf"
        if parameters.get("relion_refine_corrections_ctf_intact_first_peak"):
            options += " --ctf_intact_first_peak"
    if parameters.get("relion_refine_general_zero_mask", True):
        options += " --zero_mask"
    if parameters.get("relion_refine_general_flatten_solvent", True):
        options += " --flatten_solvent"
    if parameters.get("relion_refine_init_firstiter_cc"):
        options += " --firstiter_cc"
    if parameters.get("relion_refine_expert_trust_ref_size", True):
        options += " --trust_ref_size"
    if parameters.get("relion_refine_expert_solvent_correct_fsc"):
        options += " --solvent_correct_fsc"
    if _relion_dont_combine_weights_via_disc(parameters):
        options += " --dont_combine_weights_via_disc"
    if _relion_no_parallel_disc_io(parameters):
        options += " --no_parallel_disc_io"
    options += _relion_preread_or_scratch_options(parameters)
    mask = parameters.get("relion_refine_general_solvent_mask")
    if mask:
        path = project_params.resolve_path(mask)
        if _is_tomo_relion_context(parameters):
            path = shlex.quote(str(path))
        options += f" --solvent_mask {path}"
    relax = parameters.get("relion_refine_orientations_relax_sym") or ""
    if relax:
        options += f" --relax_sym {relax}"
    if parameters.get("relion_refine_expert_auto_ignore_angles"):
        options += " --auto_ignore_angles --auto_resol_angles"
    elif parameters.get("relion_refine_expert_auto_resol_angles"):
        options += " --auto_resol_angles"
    sigma_tilt = _relion_prior_sigma_tilt(parameters)
    if sigma_tilt is not None:
        options += f" --sigma_tilt {sigma_tilt}"
    if parameters.get("relion_refine_corrections_norm", True):
        options += " --norm"
    if parameters.get("relion_refine_corrections_scale", True):
        options += " --scale"
    oversampling = parameters.get("relion_refine_orientations_oversampling")
    if oversampling not in (None, "", 1):
        options += f" --oversampling {oversampling}"
    options += _relion_gpu_options(parameters, mpi=True)
    options += _relion_helix_options(parameters)
    options += _relion_blush_options(parameters)
    options += _relion_additional_args(parameters)
    return _merge_relion_schema_flags(
        options,
        parameters,
        skip_flags={
            "--gpu",
            "--blush",
            "--ref",
            "--solvent_mask",
            "--K",
            "--iter",
            "--tau2_fudge",
            "--fast_subsets",
        },
    )


def auto_refine_relion(parameters):
    """Run Refine3D auto-refine for tomography (§5.3 outputs)."""
    if _is_tomo_relion_context(parameters):
        return _tomo_auto_refine_relion(parameters)
    _enable_cuda_cache_disable()
    apply_relion_gui_aliases(parameters)
    inherit_upstream_tomo_relion_params(parameters)
    _ensure_tomo_relion_runtime_stacks(parameters)
    parameters["relion_refine_general_k"] = 1
    parameters["relion_gui_optim_k"] = 1
    mpi_n = _relion_refine_mpi_count(parameters)

    os.makedirs("Refine3D/job001", exist_ok=True)
    continuing = prepare_relion_continue(parameters, "Refine3D/job001")
    if continuing is _CONTINUE_SKIP:
        return []

    refine_outputs = _expected_refine3d_outputs(parameters)
    if continuing is None and all(Path(path).exists() for path in refine_outputs):
        logger.info("Refine3D outputs already exist; skipping auto-refine")
        if parameters.get("data_mode") == "tomo":
            _publish_ready_auto_refine_iterations(
                parameters, set(), final=True,
                resolution_tracker=_new_relion_resolution_tracker(),
            )
        else:
            _link_existing_refine3d_half_maps()
        return refine_outputs

    refine_launcher = relion_mpi_command(
        parameters, mpi_n, f"{get_relion_path(parameters)}/relion_refine_mpi"
    )
    if continuing is None:
        initial_model = _relion_reference_map(parameters)
        if not initial_model or not Path(project_params.resolve_path(initial_model)).exists():
            raise FileNotFoundError(
                "Cannot find a reference map for Refine3D auto-refine "
                "(set the I/O reference or run Relion 3D initial reference first)"
            )
        initial_model = project_params.resolve_path(initial_model)
        source_reference = initial_model
        source_ios = _tomo_relion_ios_arg(parameters)
        ios, initial_model = _recenter_relion_input(
            parameters, source_ios, "Refine3D/job001", initial_model
        )
        command = (
            f"{refine_launcher}"
            f" --o Refine3D/job001/run"
            f" --ios {ios}"
            f" --ref {initial_model}"
            f"{_gui_auto_refine_options(parameters)}"
            f" --pipeline_control Refine3D/job001/"
        )
    else:
        command = with_relion_continue(
            f"{refine_launcher}"
            f" --o Refine3D/job001/run"
            f"{_gui_auto_refine_options(parameters)}"
            f" --pipeline_control Refine3D/job001/",
            continuing,
        )

    if continuing is None:
        _validate_tomo_reference_start(parameters, source_reference, command, source_ios=source_ios)

    published_iterations = set()
    resolution_tracker = _new_relion_resolution_tracker()
    log_state = _new_relion_command_log_state()

    def obs(line):
        _publish_ready_auto_refine_iterations(
            parameters,
            published_iterations,
            final=False,
            resolution_tracker=resolution_tracker,
            log_state=log_state,
        )

    _stream_relion_shell_command(
        command, obs, resolution_tracker, log_state
    )
    _publish_ready_auto_refine_iterations(
        parameters,
        published_iterations,
        final=True,
        resolution_tracker=resolution_tracker,
        log_state=log_state,
    )

    refine_outputs = _expected_refine3d_outputs(parameters)
    if not all(Path(path).exists() for path in refine_outputs):
        missing = [path for path in refine_outputs if not Path(path).exists()]
        raise FileNotFoundError(f"Refine3D outputs missing: {missing}")
    return refine_outputs


def _tomo_refine_image_signatures(particles, runtime=False):
    """Bind image and CTF files at the producer or RELION working directory."""
    names = {re.sub(r"^\d+@", "", str(row[label]))
             for row in _iter_star_loop_rows(particles, "data_particles")
             for label in ("_rlnImageName", "_rlnCtfImage")
             if row.get(label) not in (None, "", "None", "?", ".")}
    root = Path.cwd() if runtime else _tomo_ios_root(particles)
    signatures = {}
    for name in sorted(names):
        path = root / name
        if runtime and not path.is_file():
            raise ValueError(f"Missing native Refine3D image or CTF input {path}; check the input block")
        signatures[name] = refinement_state.file_signature(path) if path.is_file() else None
    return signatures


def _tomo_refine_native_masks(options):
    """Capture the effective files passed to the native launch after recentering."""
    tokens = shlex.split(options)
    masks = {}
    for flag, label in (("--solvent_mask", "_rlnSolventMaskName"),
                        ("--solvent_mask2", "_rlnSolventMask2Name")):
        values = []
        for index, token in enumerate(tokens):
            if token == flag:
                if index + 1 >= len(tokens) or tokens[index + 1].startswith("--"):
                    raise ValueError(f"Missing TOMO Refine3D mask file for {flag}")
                values.append(tokens[index + 1])
            elif token.startswith(flag + "="):
                values.append(token.split("=", 1)[1])
        if len(values) > 1:
            raise ValueError(f"TOMO Refine3D requires at most one {flag}")
        masks[label] = (refinement_state.file_signature(values[0])
                        if values and values[0] != "None" else None)
    return masks


def _tomo_refine_continue_options(options):
    """Retain the checkpoint's effective masks, including native recentering."""
    tokens, kept = shlex.split(options), []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in ("--solvent_mask", "--solvent_mask2"):
            index += 2
        elif token.startswith(("--solvent_mask=", "--solvent_mask2=")):
            index += 1
        else:
            kept.append(token)
            index += 1
    return " " + shlex.join(kept)


def _tomo_refine_request(parameters, options):
    """Fingerprint intended source tables/maps and effective scientific flags."""
    source = _tomo_particle_optimisation_set(parameters) or Path("matching_optimisation_set.star")
    source = source.resolve(strict=True)
    reference = _relion_reference_map(parameters, source_ios=source)
    if not reference:
        raise FileNotFoundError("Cannot find the Refine3D reference map")
    reference = project_params.resolve_path(reference)
    members = _resolved_tomo_ios_members(source)
    # Resource placement and the iteration limit may change on explicit Continue.
    resource_flags = {
        "--j", "--pool", "--gpu", "--cpu", "--scratch_dir", "--preread_images",
        "--no_parallel_disc_io", "--dont_combine_weights_via_disc",
        "--keep_free_scratch", "--reuse_scratch", "--keep_scratch", "--iter", "--auto_iter_max",
        "--flatten_solvent",
    }
    tokens = shlex.split(options)
    flags = []
    files = {}
    index = 0
    while index < len(tokens):
        flag = tokens[index]
        end = index + 1
        while end < len(tokens) and not tokens[end].startswith("--"):
            end += 1
        values = tokens[index + 1:end]
        if flag not in resource_flags:
            flags.append([flag, values])
        if flag in {"--solvent_mask", "--solvent_mask2", "--lowpass_mask", "--tau", "--local_symmetry"}:
            if len(values) != 1:
                raise ValueError(f"Refine3D requires one file for {flag}")
            if values[0] != "None":
                files[flag] = refinement_state.file_signature(project_params.resolve_path(values[0]))
        index = end
    for label, fingerprint in _tomo_refine_native_masks(options).items():
        if fingerprint is not None:
            flag = "--solvent_mask" if label == "_rlnSolventMaskName" else "--solvent_mask2"
            files[flag] = fingerprint
    return {
        "reference": refinement_state.file_signature(reference),
        "source_ios": initial_model._fingerprint(source),
        "members": {key: initial_model._fingerprint(path) for key, path in members.items()},
        "image_artifacts": _tomo_refine_image_signatures(members["_rlnTomoParticlesFile"]),
        "flags": flags, "files": files,
        "flatten": bool(parameters.get("relion_refine_general_flatten_solvent", True)),
        "recenter_z": float(parameters.get("relion_gui_optim_recenter_z") or 0),
        "keep_mask_fixed": bool(parameters.get("relion_gui_optim_keep_mask_fixed", False)),
    }


def _tomo_refine_geometry(paths, request):
    expected = {label: entry["sha256"] for label, entry in request["members"].items()
                if label != "_rlnTomoParticlesFile"}
    if {label: initial_model._fingerprint(path)["sha256"] for label, path in paths.items()} != expected:
        raise ValueError("Refine3D checkpoint or final optimisation set refers to different tomography geometry")
    return {label: refinement_state.file_signature(path) for label, path in paths.items()}


def _tomo_auto_refine_relion(parameters, include_leftovers=False):
    """Run one owned attempt; completion and downstream reuse share one record."""
    _enable_cuda_cache_disable()
    apply_relion_gui_aliases(parameters)
    inherit_upstream_tomo_relion_params(parameters)
    parameters["relion_refine_general_k"] = 1
    parameters["relion_gui_optim_k"] = 1
    job = Path("Refine3D/job001")
    refinement_state.owned_directory(job)
    options = _gui_auto_refine_options(parameters)
    if include_leftovers:
        options += _relion_leftover_cli_options(parameters)
    # Validate request and checkpoint before pruning or runtime input materialization.
    continuing = prepare_relion_continue(parameters, job, prune=False)
    tokens = shlex.split(options)
    limits = {}
    for flag in ("--iter", "--auto_iter_max"):
        if flag not in tokens:
            continue
        if tokens.count(flag) != 1:
            raise ValueError(f"Refine3D requires one explicit iteration limit for {flag}")
        index = tokens.index(flag)
        if index + 1 == len(tokens):
            raise ValueError(f"Missing Refine3D iteration limit for {flag}")
        target = limits[flag] = int(tokens[index + 1])
        if continuing is not None:
            saved = int(_CONTINUE_OPTIMISER.match(continuing.name).group(1))
            if target <= saved:
                raise ValueError("Refine3D Continue iteration limit must exceed the checkpoint iteration")
    if refinement_state.load(job) is None:
        refinement_state.check_request(job, {}, continuing is not None)
    request = _tomo_refine_request(parameters, options)
    with refinement_state.output_lock(job):
        reuse = refinement_state.check_request(job, request, continuing is not None, limits)
        previous = refinement_state.load(job)
        if previous is not None:
            changed = refinement_state.changed_input(previous.get("runtime_images", {}))
            if changed:
                raise ValueError(f"Refine3D native image or CTF input changed: {changed}. "
                                 "Create a fresh Refine3D block.")
        split = None
        if continuing is not None:
            _validate_tomo_refine_continue(continuing, parameters, request)
            selected_data = continuing.with_name(continuing.name.replace("_optimiser.star", "_data.star"))
            split = refinement_state.validate_population(request["members"]["_rlnTomoParticlesFile"]["path"],
                                                         selected_data, initial=True)
            if previous.get("split") and previous["split"] != split:
                raise ValueError("Checkpoint half assignments differ from the recorded Refine3D split")
        if reuse:
            _publish_ready_auto_refine_iterations(
                parameters, set(), final=True,
                resolution_tracker=_new_relion_resolution_tracker(),
            )
            return _expected_refine3d_outputs(parameters)
        # Materialize the pinned particle table below, leaving its source intact.
        link_relion_tomo_movies(parameters, Path("."))
        launcher = relion_mpi_command(
            parameters, _relion_refine_mpi_count(parameters),
            f"{get_relion_path(parameters)}/relion_refine_mpi",
        )
        if continuing is None:
            launch_parameters = dict(parameters)
            source_reference = request["reference"]["path"]
            source_ios = _materialize_tomo_ios(request["source_ios"]["path"])
            ios, reference = _recenter_relion_input(launch_parameters, source_ios, job, source_reference)
            launch_options = _gui_auto_refine_options(launch_parameters)
            if include_leftovers:
                launch_options += _relion_leftover_cli_options(launch_parameters)
            command = (f"{launcher} --o {job}/run --ios {shlex.quote(str(ios))} --ref {shlex.quote(str(reference))}"
                       f"{launch_options} --pipeline_control {job}/")
            native_masks = _tomo_refine_native_masks(launch_options)
            _validate_tomo_reference_start(parameters, source_reference, command, source_ios=source_ios)
            native_particles = _resolved_tomo_ios_members(ios)["_rlnTomoParticlesFile"]
            native_files = [ios, reference, native_particles]
        else:
            native_particles = selected_data
            receipt = refinement_state.checkpoint_receipt(continuing)
            native_masks = receipt["masks"]
            native_files = [continuing] + [entry["path"] for entry in receipt["members"].values()]
            command = with_relion_continue(
                f"{launcher} --o {job}/run{_tomo_refine_continue_options(options)}"
                f" --pipeline_control {job}/", continuing
            )
        runtime_images = _tomo_refine_image_signatures(native_particles, runtime=True)
        if previous is not None and runtime_images != previous.get("runtime_images", runtime_images):
            raise ValueError("Refine3D checkpoint image or CTF inputs changed; create a fresh Refine3D block")
        # Recheck inputs after command preparation and before invalidating old completion.
        if request != _tomo_refine_request(parameters, options):
            raise ValueError("Refine3D source inputs changed during launch preparation")
        _tomo_relion_launch_directory(command)
        native_files.extend(item["path"] for item in native_masks.values() if item)
        native_files.extend(item["path"] for item in request["files"].values())
        native_files.extend(item["path"] for item in request["members"].values())
        pinned = {str(path): refinement_state.file_signature(path) for path in native_files}
        pinned.update(runtime_images)
        attempt = refinement_state.begin(job, request, continuing, native_masks=native_masks,
                                         iteration_limits=limits, runtime_images=runtime_images, split=split)
        changed = None
        try:
            if continuing is not None:
                drop_later_relion_iterations(continuing)
            _begin_tomo_relion_launch(command)
            tracker = _new_relion_resolution_tracker()
            log_state = _new_relion_command_log_state()
            # Final publication waits for verified completion. Numbered previews
            # never make an interrupted attempt eligible downstream.
            published = set()
            if continuing is not None:
                log_state["minimum_iteration"] = int(_CONTINUE_OPTIMISER.match(continuing.name)[1]) + 1

            def observe(line):
                _publish_ready_auto_refine_iterations(parameters, published, resolution_tracker=tracker,
                                                       log_state=log_state)

            try:
                _stream_relion_shell_command(command, observe, tracker, log_state)
            finally:
                changed = refinement_state.changed_input(pinned)
                if changed:
                    raise ValueError(f"Refine3D input changed during processing: {changed}. "
                                     "Create a fresh Refine3D block.")
            _require_tomo_relion_success(command)
            _validate_relion_final_products(job, 1)
            ios = job / "run_optimisation_set.star"
            members = _resolved_tomo_ios_members(ios)
            if members["_rlnTomoParticlesFile"] != (job / "run_data.star").resolve():
                raise ValueError("Final Refine3D IOS does not name the final particle table")
            attempt["geometry"] = _tomo_refine_geometry(
                {label: path for label, path in members.items() if label != "_rlnTomoParticlesFile"}, request
            )
            iterations = [int(match.group(1)) for path in job.glob("run_it*_optimiser.star")
                          if (match := _CONTINUE_OPTIMISER.match(path.name))]
            if not iterations:
                raise FileNotFoundError("Refine3D completed without an iteration checkpoint")
            last = job / f"run_it{max(iterations):03d}_optimiser.star"
            if continuing and last.resolve() == continuing.resolve():
                # Immediate convergence can write only unnumbered final products.
                if not (job / "RELION_JOB_EXIT_SUCCESS").is_file():
                    raise ValueError("Refine3D produced neither a new checkpoint nor a native success marker")
            _validate_tomo_refine_continue(last, parameters, request)
            last_data = last.with_name(last.name.replace("_optimiser.star", "_data.star"))
            population = (selected_data if continuing else request["members"]["_rlnTomoParticlesFile"]["path"])
            refinement_state.validate_population(population, last_data, initial=continuing is None)
            attempt["split"] = refinement_state.validate_population(last_data, job / "run_data.star")
            refinement_state.finish(job, attempt, max(iterations))
        except BaseException:
            refinement_state.failed(job, attempt, inputs_changed=changed is not None)
            raise
        _publish_ready_auto_refine_iterations(
            parameters, published, final=True, resolution_tracker=tracker, log_state=log_state,
        )
        return _expected_refine3d_outputs(parameters)


def _tomo_class3d_correction_options(parameters, continuing):
    """Respect the pinned parser's asymmetric continuation controls."""
    flatten = parameters.get("relion_refine_general_flatten_solvent", True)
    scale = parameters.get("relion_refine_corrections_scale", True)
    no_scale = parameters.get("relion_refine_corrections_no_scale", False)
    options = ""
    if flatten:
        options += " --flatten_solvent"
    elif continuing is not None:
        values = _relion_scalar_values(continuing, "data_optimiser_general")
        previous = values.get("_rlnDoSolventFlattening")
        # readContinue can enable solvent flattening, but has no disabling flag.
        if previous != "0":
            raise ValueError(
                "RELION continuation cannot disable solvent flattening; "
                "start a new Class3D block to turn Mask references off"
            )
    if scale and not no_scale:
        options += " --scale"
    elif continuing is not None or no_scale:
        options += " --no_scale"
    return options



def class3d_relion(parameters):
    """Run Relion Class3D (no --auto_refine, writes Class3D/job001)."""
    _enable_cuda_cache_disable()
    apply_relion_gui_aliases(parameters)
    inherit_upstream_tomo_relion_params(parameters)
    _ensure_tomo_relion_runtime_stacks(parameters)

    os.makedirs("Class3D/job001", exist_ok=True)
    continuing = prepare_relion_continue(parameters, "Class3D/job001")
    if continuing is _CONTINUE_SKIP:
        return []
    num_classes = _relion_class_count(parameters, default=1)
    if num_classes < 1:
        num_classes = 1
    parameters["relion_refine_general_k"] = num_classes
    parameters["relion_gui_optim_k"] = num_classes
    iter_count = _first_positive_param(parameters, RELION_ITER_KEYS, 25, cast=int)
    parameters["relion_refine_general_iter"] = iter_count
    parameters["relion_gui_optim_iter"] = iter_count
    # Classification never uses gold-standard halves or auto-refine.
    parameters["relion_refine_orientations_auto_refine"] = False
    parameters["relion_refine_general_split_random_halves"] = False

    is_tomo = (
        parameters.get("data_mode") == "tomo"
        or (parameters.get("micromon_block") or "").startswith("tomo")
    )
    tau2 = parameters.get("relion_gui_optim_tau2_fudge_tomo") if is_tomo else None
    if tau2 in (None, ""):
        tau2 = parameters.get("relion_gui_optim_tau2_fudge")
    if tau2 in (None, ""):
        tau2 = parameters.get("relion_refine_general_tau2_fudge")
    try:
        tau2 = float(tau2)
    except (TypeError, ValueError):
        tau2 = -1
    if tau2 <= 0:
        tau2 = 1.0 if is_tomo else 4.0

    particle_diameter = _relion_particle_diameter(parameters)

    ini_high = _first_positive_param(parameters, RELION_INI_HIGH_KEYS, 60)

    refine_model = None
    source_ios = None
    if continuing is None:
        if is_tomo:
            producer = _tomo_particle_optimisation_set(parameters) or Path("matching_optimisation_set.star")
            refine_model = _relion_reference_map(parameters, source_ios=producer)
        else:
            refine_model = _relion_reference_map(parameters)
        if not refine_model or not Path(project_params.resolve_path(refine_model)).exists():
            raise FileNotFoundError(
                "Cannot find a reference map for Relion 3D classification "
                "(set the I/O reference or run Relion 3D initial reference first)"
            )
        refine_model = project_params.resolve_path(refine_model)
        source_reference = refine_model
        if not is_spa_relion_refine(parameters):
            source_ios = _materialize_tomo_ios(producer) if is_tomo else _tomo_class3d_ios_arg(parameters)
            ios, refine_model = _recenter_relion_input(
                parameters, source_ios, "Class3D/job001", refine_model
            )
    particle_sym = _relion_symmetry(parameters)
    mpi_j = parameters.get("slurm_relion_j") or 4
    if mpi_j <= 0:
        mpi_j = 4
    mpi_n = _relion_refine_mpi_count(parameters)
    refine_launcher = relion_mpi_command(
        parameters, mpi_n, f"{get_relion_path(parameters)}/relion_refine_mpi"
    )

    options = (
        f" --K {num_classes}"
        f" --iter {iter_count}"
        f" --tau2_fudge {tau2}"
        f" --ini_high {ini_high}"
        f" --particle_diameter {particle_diameter}"
        f" --sym {particle_sym}"
        f" --healpix_order {_relion_sampling_healpix_order(parameters, default=4)}"
        f" --offset_range {parameters.get('relion_refine_orientations_offset_range', 5)}"
        f" --offset_step {parameters.get('relion_refine_orientations_offset_step', 1)}"
        f" --pool {parameters.get('relion_refine_computation_pool', 3)}"
        f" --pad {_relion_pad_factor(parameters)}"
        f" --j {mpi_j}"
    )
    if parameters.get("relion_refine_corrections_ctf", True):
        options += " --ctf"
        if parameters.get("relion_refine_corrections_ctf_intact_first_peak"):
            options += " --ctf_intact_first_peak"
    if is_tomo:
        options += _tomo_class3d_correction_options(parameters, continuing)
    if parameters.get("relion_refine_general_zero_mask", True):
        options += " --zero_mask"
    if parameters.get("relion_refine_init_firstiter_cc"):
        options += " --firstiter_cc"
    if parameters.get("relion_refine_expert_trust_ref_size", True):
        options += " --trust_ref_size"
    if parameters.get("relion_refine_computation_fast_subsets"):
        options += " --fast_subsets"
    if parameters.get("relion_refine_orientations_skip_align"):
        options += " --skip_align"
    if parameters.get("relion_gui_sampling_local_searches"):
        sigma_ang = _relion_helix_range_sigma(
            parameters.get("relion_refine_orientations_sigma_ang")
        )
        if sigma_ang is not None and sigma_ang > 0:
            options += f" --sigma_ang {sigma_ang}"
    if parameters.get("relion_refine_expert_allow_coarser_sampling"):
        options += " --allow_coarser_sampling"
    relax = parameters.get("relion_refine_orientations_relax_sym") or ""
    if relax:
        options += f" --relax_sym {relax}"
    mask = parameters.get("relion_refine_general_solvent_mask")
    if mask:
        options += f" --solvent_mask {project_params.resolve_path(mask)}"
    highres = parameters.get("relion_refine_expert_strict_highres_exp")
    try:
        if highres is not None and float(highres) > 0:
            options += f" --strict_highres_exp {highres}"
    except (TypeError, ValueError):
        pass
    if _relion_dont_combine_weights_via_disc(parameters):
        options += " --dont_combine_weights_via_disc"
    if _relion_no_parallel_disc_io(parameters):
        options += " --no_parallel_disc_io"
    options += _relion_preread_or_scratch_options(parameters)
    sigma_tilt = _relion_prior_sigma_tilt(parameters)
    if sigma_tilt is not None:
        options += f" --sigma_tilt {sigma_tilt}"
    options += _relion_gpu_options(parameters, mpi=True)
    options += _relion_helix_options(parameters)
    options += _relion_blush_options(parameters)
    options += _relion_additional_args(parameters)
    options = _merge_relion_schema_flags(
        options,
        parameters,
        skip_flags={"--gpu", "--blush", "--ref", "--solvent_mask"}
        | ({"--flatten_solvent", "--scale", "--no_scale"} if is_tomo else set()),
    )

    if continuing is not None:
        command = with_relion_continue(
            f"{refine_launcher}"
            f" --o Class3D/job001/run"
            f"{options} --pipeline_control Class3D/job001/",
            continuing,
        )
    elif is_spa_relion_refine(parameters):
        particles_arg = _spa_particles_arg(parameters)
        command = (
            f"{refine_launcher}"
            f" --o Class3D/job001/run --i {particles_arg} --ref {refine_model}"
            f"{options} --pipeline_control Class3D/job001/"
        )
    else:
        command = (
            f"{refine_launcher}"
            f" --o Class3D/job001/run --ios {ios} --ref {refine_model}"
            f"{options} --pipeline_control Class3D/job001/"
        )
    if continuing is None:
        _validate_tomo_reference_start(parameters, source_reference, command, source_ios=source_ios)
    logger.info("Class3D: %s", command)

    published_iterations = set()
    resolution_tracker = _new_relion_resolution_tracker()
    log_state = _new_relion_command_log_state()
    if is_tomo:
        log_state["expectation_headers"] = True
        if continuing is not None:
            checkpoint_iteration = int(_CONTINUE_OPTIMISER.match(continuing.name).group(1))
            published_iterations.update(range(1, checkpoint_iteration + 1))
            log_state["minimum_iteration"] = checkpoint_iteration + 1

    def obs(line):
        if is_tomo and _peek_relion_iteration(line, expectation_headers=True) is None:
            return
        _publish_ready_auto_refine_iterations(
            parameters,
            published_iterations,
            final=False,
            resolution_tracker=resolution_tracker,
            log_state=log_state,
            job_dir="Class3D/job001",
        )

    if is_tomo:
        _begin_tomo_relion_launch(command)
    _stream_relion_shell_command(command, obs, resolution_tracker, log_state)
    if is_tomo:
        _require_tomo_relion_success(command)
    if is_tomo:
        # An earlier numbered iteration is resumable, not completed Class3D.
        prefix = Path(f"Class3D/job001/run_it{iter_count:03d}")
        outputs = [
            f"{prefix}_class{class_num:03d}.mrc"
            for class_num in range(1, num_classes + 1)
        ] + [f"{prefix}_data.star"]
        missing = [
            path for path in outputs
            if not Path(path).is_file() or Path(path).stat().st_size <= 0
        ]
        if missing:
            raise FileNotFoundError(
                f"Class3D requested iteration outputs missing: {missing}"
            )
    _publish_ready_auto_refine_iterations(
        parameters,
        published_iterations,
        final=True,
        resolution_tracker=resolution_tracker,
        log_state=log_state,
        job_dir="Class3D/job001",
    )
    if is_tomo:
        return outputs
    return _expected_refine3d_outputs(parameters, job_dir="Class3D/job001")


def _relion_leftover_cli_options(parameters):
    """Append CLI-only leftover flags when the user set them (Advanced toggle)."""
    options = ""

    def path_option(key):
        path = project_params.resolve_path(parameters[key])
        return shlex.quote(str(path)) if _is_tomo_relion_context(parameters) else path

    if parameters.get("relion_refine_general_tau2_fudge_scheme"):
        options += f" --tau2_fudge_scheme {parameters['relion_refine_general_tau2_fudge_scheme']}"
    if parameters.get("relion_refine_general_center_classes"):
        options += " --center_classes"
    if parameters.get("relion_refine_general_solvent_mask2"):
        options += f" --solvent_mask2 {path_option('relion_refine_general_solvent_mask2')}"
    if parameters.get("relion_refine_general_lowpass_mask"):
        options += f" --lowpass_mask {path_option('relion_refine_general_lowpass_mask')}"
    lowpass = parameters.get("relion_refine_general_lowpass")
    try:
        if lowpass is not None and float(lowpass) > 0:
            options += f" --lowpass {lowpass}"
    except (TypeError, ValueError):
        pass
    if parameters.get("relion_refine_general_tau"):
        options += f" --tau {path_option('relion_refine_general_tau')}"
    if parameters.get("relion_refine_general_local_symmetry"):
        options += f" --local_symmetry {path_option('relion_refine_general_local_symmetry')}"
    if parameters.get("relion_refine_init_denovo_3dref"):
        options += " --denovo_3dref"
    if parameters.get("relion_refine_orientations_auto_sampling"):
        options += " --auto_sampling"
    if parameters.get("relion_refine_orientations_skip_rotate"):
        options += " --skip_rotate"
    if parameters.get("relion_refine_corrections_pad_ctf"):
        options += " --pad_ctf"
    if parameters.get("relion_refine_computation_onthefly_shifts"):
        options += " --onthefly_shifts"
    if parameters.get("relion_refine_stochastic_grad_desc_grad"):
        options += " --grad"
    if parameters.get("relion_refine_stochastic_grad_desc_som"):
        options += " --som"
    leftover_iter = parameters.get("relion_refine_general_iter")
    try:
        leftover_iter = int(leftover_iter)
    except (TypeError, ValueError):
        leftover_iter = -1
    # Hidden Class3D default is 25; do not cap auto-refine with that.
    if leftover_iter > 0 and leftover_iter != 25:
        options += f" --iter {leftover_iter}"
    leftover_t = parameters.get("relion_refine_general_tau2_fudge")
    try:
        leftover_t = float(leftover_t)
    except (TypeError, ValueError):
        leftover_t = -1
    if leftover_t > 0 and leftover_t != 4.0:
        options += f" --tau2_fudge {leftover_t}"
    return options


def relion_refine(parameters):
    """Run Refine3D auto-refine using the Relion 5.1 GUI command (SPA or tomo)."""
    _enable_cuda_cache_disable()
    apply_relion_gui_aliases(parameters)
    if is_relion_class3d_block(parameters):
        return class3d_relion(parameters)
    if _is_tomo_relion_context(parameters):
        return _tomo_auto_refine_relion(parameters, include_leftovers=True)
    if (
        parameters.get("data_mode") == "tomo"
        or Path("matching_optimisation_set.star").is_file()
    ):
        _ensure_tomo_relion_runtime_stacks(parameters)
    parameters["relion_refine_general_k"] = 1
    parameters["relion_gui_optim_k"] = 1

    os.makedirs("Refine3D/job001", exist_ok=True)
    continuing = prepare_relion_continue(parameters, "Refine3D/job001")
    if continuing is _CONTINUE_SKIP:
        return []
    refine_outputs = _expected_refine3d_outputs(parameters)
    if continuing is None and all(Path(path).exists() for path in refine_outputs):
        logger.info("Refine3D outputs already exist; skipping auto-refine")
        if parameters.get("data_mode") == "tomo":
            _publish_ready_auto_refine_iterations(
                parameters, set(), final=True,
                resolution_tracker=_new_relion_resolution_tracker(),
            )
        else:
            _link_existing_refine3d_half_maps()
        return refine_outputs

    mpi_processes = _relion_refine_mpi_count(parameters)
    refine_launcher = relion_mpi_command(
        parameters, mpi_processes, f"{get_relion_path(parameters)}/relion_refine_mpi"
    )
    options = _gui_auto_refine_options(parameters) + _relion_leftover_cli_options(parameters)

    if continuing is not None:
        command = with_relion_continue(
            f"{refine_launcher}"
            f" --o Refine3D/job001/run"
            f"{options} --pipeline_control Refine3D/job001/",
            continuing,
        )
    else:
        refine_model = _relion_reference_map(parameters)
        if not refine_model or not Path(project_params.resolve_path(refine_model)).exists():
            raise FileNotFoundError(
                "Cannot find a reference map for Relion refinement "
                "(set the I/O reference or run Relion 3D initial reference first)"
            )
        refine_model = project_params.resolve_path(refine_model)
        if is_spa_relion_refine(parameters):
            particles_arg = _spa_particles_arg(parameters)
            command = (
                f"{refine_launcher}"
                f" --o Refine3D/job001/run --i {particles_arg} --ref {refine_model}"
                f"{options} --pipeline_control Refine3D/job001/"
            )
        else:
            command = (
                f"{refine_launcher}"
                f" --o Refine3D/job001/run --ios {_tomo_relion_ios_arg(parameters)} --ref {refine_model}"
                f"{options} --pipeline_control Refine3D/job001/"
            )

        _validate_tomo_reference_start(parameters, refine_model, command)

    # define observer to intersect relion standard output
    published_iterations = set()
    resolution_tracker = _new_relion_resolution_tracker()
    log_state = _new_relion_command_log_state()

    def obs(line):
        _publish_ready_auto_refine_iterations(
            parameters,
            published_iterations,
            final=False,
            resolution_tracker=resolution_tracker,
            log_state=log_state,
        )

    _stream_relion_shell_command(
        command, obs, resolution_tracker, log_state
    )
    _publish_ready_auto_refine_iterations(
        parameters,
        published_iterations,
        final=True,
        resolution_tracker=resolution_tracker,
        log_state=log_state,
    )
    refine_outputs = _expected_refine3d_outputs(parameters)
    if not all(Path(path).exists() for path in refine_outputs):
        missing = [path for path in refine_outputs if not Path(path).exists()]
        raise FileNotFoundError(f"Refine3D outputs missing: {missing}")
    return refine_outputs


def _relion_cli_relpath(path):
    """Return a Relion --i/--f path relative to cwd so user@host dirs are safe.

    Keep already-relative paths as-is. Resolving first can follow a symlink
    into ``users/name@host/...``, and Relion treats ``@`` as stack indexing.
    """
    path = Path(path)
    if not path.is_absolute():
        return str(path)
    cwd = Path.cwd()
    try:
        return str(path.relative_to(cwd))
    except ValueError:
        pass
    try:
        return str(path.resolve().relative_to(cwd.resolve()))
    except ValueError:
        return str(path)


def _is_local_relion_job_output(path, *job_dirs):
    path = Path(path).resolve()
    cwd = Path.cwd().resolve()
    for job_dir in job_dirs:
        for base in (cwd, cwd / "relion"):
            candidate = (base / job_dir).resolve()
            try:
                path.relative_to(candidate)
                return True
            except ValueError:
                continue
    return False


def _glob_relion_stars(parameters, patterns):
    found = []
    for pattern in patterns:
        kwargs = {"recursive": True} if "**" in pattern else {}
        found.extend(Path(path) for path in sorted(glob.glob(pattern, **kwargs)) if Path(path).is_file())
        ancestor_pattern = pattern if pattern.startswith("relion/") else f"relion/{pattern}"
        if "**" in ancestor_pattern:
            continue
        found.extend(
            Path(path)
            for path in project_params.glob_in_data_ancestors(
                parameters.get("data_parent"), ancestor_pattern
            )
            if Path(path).is_file()
        )
    return found


def _find_spa_ctf_or_polish_particles_star(parameters):
    """Particles STAR from Refine3D, CtfRefine, or Polish (not the local job)."""
    ranked = []
    for path in _glob_relion_stars(
        parameters,
        (
            "relion/Polish/*/shiny.star",
            "Polish/*/shiny.star",
            "relion/CtfRefine/*/particles_ctf_refine.star",
            "CtfRefine/*/particles_ctf_refine.star",
            "relion/Refine3D/*/run_data.star",
            "Refine3D/*/run_data.star",
            "relion/Refine3D/job001/run_it*_data.star",
            "Refine3D/job001/run_it*_data.star",
        ),
    ):
        if _is_local_relion_job_output(path, "CtfRefine/job001", "Polish/job001"):
            continue
        if _star_particle_count(path) <= 0:
            continue
        name = path.name
        if name == "shiny.star":
            rank = 3
        elif name == "particles_ctf_refine.star":
            rank = 2
        elif name == "run_data.star":
            rank = 1
        else:
            rank = 0
        ranked.append((rank, path.stat().st_mtime, path))
    if not ranked:
        return None
    ranked.sort()
    return ranked[-1][2]


def _find_spa_motioncorr_star(parameters):
    for path in _glob_relion_stars(
        parameters,
        (
            "relion/MotionCorr/*/corrected_micrographs.star",
            "MotionCorr/*/corrected_micrographs.star",
            "relion/**/corrected_micrographs.star",
            "**/corrected_micrographs.star",
        ),
    ):
        if path.is_file():
            return path
    motion = parameters.get("import_motion_star") or _lookup_param_in_ancestors(
        parameters, "import_motion_star"
    )
    if motion and Path(project_params.resolve_path(motion)).is_file():
        return Path(project_params.resolve_path(motion))
    return None


_SPA_MOVIE_EXTS = (".tif", ".tiff", ".mrc", ".mrcs", ".eer")


def _iter_spa_block_roots(parameters):
    """Current job (and its parent if cwd is relion/), then data_parent ancestors."""
    seen = set()
    cwd = Path.cwd()
    candidates = [cwd]
    if cwd.name == "relion":
        candidates.append(cwd.parent)
    for root in candidates:
        key = str(root)
        if key not in seen:
            seen.add(key)
            yield root
    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent") or ""):
        path = Path(root)
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        yield path


def _relion_safe_external_path(path):
    """Prefer a real path Relion can open (no ``user@host`` segments)."""
    path = Path(path)
    candidates = []
    if path.is_symlink():
        try:
            raw = Path(os.readlink(str(path)))
        except OSError:
            raw = None
        if raw is not None:
            if not raw.is_absolute():
                raw = path.parent / raw
            candidates.append(Path(os.path.normpath(str(raw))))
    try:
        candidates.append(path.resolve())
    except OSError:
        pass
    candidates.append(path)
    existing = [item for item in candidates if item.exists()]
    for item in existing + candidates:
        if "@" not in str(item):
            return item
    return existing[0] if existing else path


def _load_spa_pkl(path):
    path = Path(path)
    try:
        import pandas as pd

        return pd.read_pickle(path)
    except Exception:
        with open(path, "rb") as handle:
            return pickle.load(handle)


def _meta_table_value(table, key):
    if table is None:
        return None
    try:
        if hasattr(table, "columns") and key in getattr(table, "columns", []):
            value = table.iloc[0][key]
        elif hasattr(table, "index") and key in table.index:
            value = table.loc[key]
            if hasattr(value, "iloc"):
                value = value.iloc[0]
        else:
            value = table[key]
            if hasattr(value, "iloc"):
                value = value.iloc[0]
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        return value
    except Exception:
        return None


def _drift_xy_from_meta(meta):
    drift = None if meta is None else meta.get("drift")
    if drift is None:
        return None
    if hasattr(drift, "columns") and "dx" in drift.columns and "dy" in drift.columns:
        return np.asarray(drift[["dx", "dy"]], dtype=float)
    arr = np.asarray(drift)
    if arr.ndim == 2 and arr.shape[1] >= 6:
        return arr[:, 4:6].astype(float)
    if arr.ndim == 2 and arr.shape[1] == 2:
        return arr.astype(float)
    return None


def _image_xy_from_meta(meta):
    if meta is None:
        return None, None
    image = meta.get("image")
    x = _meta_table_value(image, "x")
    y = _meta_table_value(image, "y")
    if x is None or y is None:
        ctf = meta.get("ctf")
        x = _meta_table_value(ctf, "x")
        y = _meta_table_value(ctf, "y")
    if x is None or y is None:
        return None, None
    return int(float(x)), int(float(y))


def _find_spa_named_file(parameters, subdir, name, exts):
    for root in _iter_spa_block_roots(parameters):
        folder = Path(root) / subdir
        for ext in exts:
            candidate = folder / f"{name}{ext}"
            if candidate.exists() or candidate.is_symlink():
                return candidate
    return None


def _spa_film_names(parameters, particles_star=None):
    names = []
    seen = set()

    def add(name):
        # names arrive without their extension; .stem would also cut ".frames"
        name = Path(str(name)).name
        if name and name not in seen:
            seen.add(name)
            names.append(name)

    if particles_star and Path(particles_star).is_file():
        for name in _star_micrograph_basenames(particles_star):
            add(name)
        if names:
            return names
    data_set = parameters.get("data_set") or ""
    film_candidates = []
    if data_set:
        film_candidates.extend(
            (
                Path(f"{data_set}.films"),
                Path("..") / f"{data_set}.films",
            )
        )
    film_candidates.extend(
        Path(path)
        for path in project_params.glob_in_data_ancestors(
            parameters.get("data_parent"), "*.films"
        )
    )
    for films in film_candidates:
        if not films.is_file():
            continue
        for line in films.read_text(encoding="utf-8", errors="replace").splitlines():
            add(line.strip())
        if names:
            return names
    for root in _iter_spa_block_roots(parameters):
        pkl_dir = Path(root) / "pkl"
        if not pkl_dir.is_dir():
            continue
        for pkl in sorted(pkl_dir.glob("*.pkl")):
            add(pkl.stem)
        if names:
            break
    return names


def _star_micrograph_basenames(star_path):
    return _star_column_basenames(star_path, "_rlnMicrographName")


def _star_column_basenames(star_path, label):
    names = []
    seen = set()
    in_table = False
    in_loop = False
    headers_done = False
    col = None
    header_count = 0
    with open(star_path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            trimmed = line.strip()
            if trimmed.startswith("data_"):
                name = trimmed[5:]
                in_table = name in ("particles", "images", "micrographs") or name.endswith(
                    "_particles"
                )
                in_loop = False
                headers_done = False
                col = None
                header_count = 0
            elif trimmed == "loop_":
                in_loop = True
                headers_done = False
                col = None
                header_count = 0
            elif in_table and in_loop and trimmed.startswith("_"):
                token = trimmed.split()[0]
                if token == label:
                    col = header_count
                header_count += 1
                headers_done = True
            elif in_table and in_loop and headers_done and trimmed and not trimmed.startswith("#"):
                if col is None:
                    continue
                fields = trimmed.split()
                if col >= len(fields):
                    continue
                stem = Path(fields[col]).stem
                if stem and stem not in seen:
                    seen.add(stem)
                    names.append(stem)
    return names


def _star_micrograph_name_for(star_path, name):
    if not star_path or not Path(star_path).is_file():
        return f"Micrographs/{name}.mrc"
    in_table = False
    in_loop = False
    headers_done = False
    col = None
    header_count = 0
    with open(star_path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            trimmed = line.strip()
            if trimmed.startswith("data_"):
                table = trimmed[5:]
                in_table = table in ("particles", "images", "micrographs") or table.endswith(
                    "_particles"
                )
                in_loop = False
                headers_done = False
                col = None
                header_count = 0
            elif trimmed == "loop_":
                in_loop = True
                headers_done = False
                col = None
                header_count = 0
            elif in_table and in_loop and trimmed.startswith("_"):
                token = trimmed.split()[0]
                if token == "_rlnMicrographName":
                    col = header_count
                header_count += 1
                headers_done = True
            elif in_table and in_loop and headers_done and trimmed and not trimmed.startswith("#"):
                if col is None:
                    continue
                fields = trimmed.split()
                if col >= len(fields):
                    continue
                value = fields[col]
                if Path(value).stem == name:
                    return value
    return f"Micrographs/{name}.mrc"


def _spa_motion_optics(parameters, meta=None):
    pixel = _lookup_param_in_ancestors(parameters, "scope_pixel")
    voltage = _lookup_param_in_ancestors(parameters, "scope_voltage")
    cs = _lookup_param_in_ancestors(parameters, "scope_cs")
    ac = _lookup_param_in_ancestors(parameters, "scope_wgh", "scope_ac")
    if meta is not None:
        ctf = meta.get("ctf")
        if not _param_is_set(pixel):
            pixel = _meta_table_value(ctf, "pixel_size")
        if not _param_is_set(voltage):
            voltage = _meta_table_value(ctf, "voltage")
        if not _param_is_set(cs):
            cs = _meta_table_value(ctf, "cs")
        if not _param_is_set(ac):
            ac = _meta_table_value(ctf, "wgh")
            if not _param_is_set(ac):
                ac = _meta_table_value(ctf, "ac")
    merged = {
        "scope_pixel": pixel,
        "scope_voltage": voltage,
        "scope_cs": cs,
        "scope_wgh": ac,
    }
    return _required_scope_optics(merged, context="SPA motion/micrograph optics")


def _spa_dose_per_frame(parameters, nframes):
    """Per-frame dose from this job only; skip ancestor schema defaults."""
    for key in ("movie_dose", "scope_dose"):
        if key in parameters and _param_is_set(parameters.get(key)):
            try:
                return float(parameters[key])
            except (TypeError, ValueError):
                pass
    if "scope_dose_rate" in parameters and _param_is_set(parameters.get("scope_dose_rate")):
        try:
            return float(parameters["scope_dose_rate"]) / float(nframes)
        except (TypeError, ValueError, ZeroDivisionError):
            pass
    return None


def _stage_relion_gain(parameters, dest_dir, meta=None):
    gain = None
    if meta is not None:
        gain = meta.get("gain_reference")
    if not gain:
        gain = parameters.get("gain_reference") or _lookup_param_in_ancestors(
            parameters, "gain_reference"
        )
    if not gain:
        return None
    src = Path(project_params.resolve_path(gain))
    if not src.exists():
        return None
    flipv = bool(parameters.get("gain_flipv") or _lookup_param_in_ancestors(parameters, "gain_flipv"))
    fliph = bool(parameters.get("gain_fliph") or _lookup_param_in_ancestors(parameters, "gain_fliph"))
    rotation = parameters.get("gain_rotation") or _lookup_param_in_ancestors(
        parameters, "gain_rotation"
    )
    try:
        rotation = int(rotation or 0)
    except (TypeError, ValueError):
        rotation = 0
    dest = Path(dest_dir) / "gain.mrc"
    if flipv or fliph or abs(rotation) > 0:
        try:
            array = mrc.read(str(src))
            if fliph:
                array = np.fliplr(array)
            if flipv:
                array = np.flipud(array)
            if abs(rotation) > 0:
                array = np.rot90(array, rotation)
            dest.parent.mkdir(parents=True, exist_ok=True)
            mrc.write(array, str(dest))
            return Path("MotionCorr") / "job001" / "gain.mrc"
        except Exception as exc:
            logger.warning("Could not stage flipped Relion gain from %s: %s", src, exc)
    return _relion_safe_external_path(src)


def _write_spa_motion_metadata_star(
    path,
    movie,
    shifts,
    size_x,
    size_y,
    parameters,
    meta=None,
    gain=None,
):
    nframes = int(shifts.shape[0])
    pixel, voltage, _, _ = _spa_motion_optics(parameters, meta)
    dose = _spa_dose_per_frame(parameters, nframes)
    movie_path = _relion_safe_external_path(movie)
    lines = [
        "# version 30001",
        "",
        "data_general",
        "",
        f"_rlnImageSizeX                                {int(size_x)}",
        f"_rlnImageSizeY                                {int(size_y)}",
        f"_rlnImageSizeZ                                {nframes}",
        f"_rlnMicrographMovieName                      {movie_path}",
    ]
    if gain is not None:
        lines.append(f"_rlnMicrographGainName                       {gain}")
    lines.extend(
        [
            "_rlnMicrographBinning                         1.000000",
            f"_rlnMicrographOriginalPixelSize               {float(pixel):.6f}",
        ]
    )
    if dose is not None:
        lines.append(f"_rlnMicrographDoseRate                        {float(dose):.6f}")
    lines.extend(
        [
            "_rlnMicrographPreExposure                     0.000000",
            f"_rlnVoltage                                  {float(voltage):.6f}",
            "_rlnMicrographStartFrame                           1",
            "_rlnMotionModelVersion                             0",
            "",
            "data_global_shift",
            "",
            "loop_",
            "_rlnMicrographFrameNumber #1",
            "_rlnMicrographShiftX #2",
            "_rlnMicrographShiftY #3",
        ]
    )
    for frame, (shift_x, shift_y) in enumerate(shifts, start=1):
        lines.append(f"{frame:12d}  {float(shift_x):12.6f}  {float(shift_y):12.6f}")
    lines.extend(["", "data_hot_pixels", "", "loop_", "_rlnCoordinateX #1", "_rlnCoordinateY #2", ""])
    lines.extend(
        [
            "data_local_shift",
            "",
            "loop_",
            "_rlnMicrographFrameNumber #1",
            "_rlnCoordinateX #2",
            "_rlnCoordinateY #3",
            "_rlnMicrographShiftX #4",
            "_rlnMicrographShiftY #5",
            "",
        ]
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_spa_corrected_micrographs_star(path, rows, parameters, meta=None):
    pixel, voltage, cs, ac = _spa_motion_optics(parameters, meta)
    lines = [
        "# version 30001",
        "",
        "data_optics",
        "",
        "loop_",
        "_rlnOpticsGroupName #1",
        "_rlnOpticsGroup #2",
        "_rlnMicrographOriginalPixelSize #3",
        "_rlnVoltage #4",
        "_rlnSphericalAberration #5",
        "_rlnAmplitudeContrast #6",
        "_rlnMicrographPixelSize #7",
        (
            f"opticsGroup1            1     {pixel:.6f}   {voltage:.6f}     "
            f"{cs:.6f}     {ac:.6f}     {pixel:.6f}"
        ),
        "",
        "data_micrographs",
        "",
        "loop_",
        "_rlnMicrographName #1",
        "_rlnMicrographMetadata #2",
        "_rlnOpticsGroup #3",
    ]
    for mic_name, metadata in rows:
        lines.append(f"{mic_name} {metadata} 1")
    lines.append("")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _export_spa_motioncorr_from_pyp(parameters, particles_star=None):
    """Build Relion MotionCorr STARs from nextPYP preprocess drift pickles."""
    names = _spa_film_names(parameters, particles_star=particles_star)
    if not names:
        return None
    job_dir = _spa_relion_root() / "MotionCorr" / "job001"
    mic_dir = job_dir / "Micrographs"
    mic_dir.mkdir(parents=True, exist_ok=True)
    gain = None
    rows = []
    missing = []
    first_meta = None
    for name in names:
        pkl = _find_spa_named_file(parameters, "pkl", name, (".pkl",))
        movie = _find_spa_named_file(parameters, "raw", name, _SPA_MOVIE_EXTS)
        if pkl is None or movie is None:
            missing.append(name)
            continue
        meta = _load_spa_pkl(pkl)
        if first_meta is None:
            first_meta = meta
        shifts = _drift_xy_from_meta(meta)
        size_x, size_y = _image_xy_from_meta(meta)
        if shifts is None or size_x is None:
            missing.append(name)
            continue
        if gain is None:
            gain = _stage_relion_gain(parameters, job_dir, meta)
        metadata = mic_dir / f"{name}.star"
        _write_spa_motion_metadata_star(
            metadata,
            movie,
            shifts,
            size_x,
            size_y,
            parameters,
            meta=meta,
            gain=gain,
        )
        average = _find_spa_named_file(parameters, "mrc", name, (".mrc",))
        if average is not None:
            dest_avg = mic_dir / f"{name}.mrc"
            if not dest_avg.exists() and not dest_avg.is_symlink():
                symlink_relative(str(average), str(dest_avg))
        mic_name = _star_micrograph_name_for(particles_star, name)
        rows.append((mic_name, str(Path("MotionCorr") / "job001" / "Micrographs" / f"{name}.star")))
    if not rows:
        return None
    if missing:
        logger.warning(
            "Skipping %s micrograph(s) without nextPYP movie drift: %s",
            len(missing),
            ", ".join(missing[:8]) + ("..." if len(missing) > 8 else ""),
        )
    star = _write_spa_corrected_micrographs_star(
        job_dir / "corrected_micrographs.star",
        rows,
        parameters,
        meta=first_meta,
    )
    logger.info("Wrote Relion MotionCorr STAR from nextPYP drift: %s", star)
    return star


def _ensure_spa_motioncorr_star(parameters, particles_star=None):
    existing = _find_spa_motioncorr_star(parameters)
    if existing is not None:
        return existing
    exported = _export_spa_motioncorr_from_pyp(parameters, particles_star=particles_star)
    if exported is not None:
        return exported
    raise FileNotFoundError(
        "Cannot find MotionCorr corrected_micrographs.star. "
        "Bayesian polishing needs movie metadata from Relion MotionCorr, "
        "a STAR import, or nextPYP preprocess drift (pkl + raw movies)."
    )


def _spa_postprocess_star_usable(path):
    """True when CTF refine / Polish can read half maps and a mask from the STAR.

    Relion's ReferenceMap::load requires ``_rlnUnfilteredMapHalf1``,
    ``_rlnUnfilteredMapHalf2``, and ``_rlnMaskName``. Postprocess only writes
    the mask field when ``--mask`` was given.
    """
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return (
        "_rlnUnfilteredMapHalf1" in text
        and "_rlnUnfilteredMapHalf2" in text
        and "_rlnMaskName" in text
    )


def _find_spa_postprocess_star(parameters):
    for path in _glob_relion_stars(
        parameters,
        (
            "relion/PostProcess/*/postprocess.star",
            "PostProcess/*/postprocess.star",
        ),
    ):
        if _is_local_relion_job_output(path, "PostProcess/job001"):
            continue
        if path.is_file() and _spa_postprocess_star_usable(path):
            return path
    return None


def _paired_half2(half1):
    half2 = half1.parent / half1.name.replace("half1", "half2")
    return half2 if half2.is_file() else None


def _latest_paired_half1(paths):
    paired = [path for path in paths if _paired_half2(path) is not None]
    if not paired:
        return None
    return max(paired, key=lambda item: item.stat().st_mtime)


def _find_spa_refine3d_halfmaps(parameters):
    unfil = _latest_paired_half1(
        _glob_relion_stars(
            parameters,
            (
                "relion/Refine3D/*/run_half1_class001_unfil.mrc",
                "Refine3D/*/run_half1_class001_unfil.mrc",
            ),
        )
    )
    if unfil is not None:
        return unfil, _paired_half2(unfil)
    iteration = _latest_paired_half1(
        _glob_relion_stars(
            parameters,
            (
                "relion/Refine3D/*/run_it*_half1_class001.mrc",
                "Refine3D/*/run_it*_half1_class001.mrc",
            ),
        )
    )
    if iteration is None:
        return None, None
    return iteration, _paired_half2(iteration)


def _stage_spa_postprocess_halfmaps(half1, half2, dest_dir):
    """Link half-maps into dest_dir with Relion-standard names (half1 in the filename)."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    local1 = dest_dir / "run_half1_class001_unfil.mrc"
    local2 = dest_dir / "run_half2_class001_unfil.mrc"
    for src, dest in ((Path(half1), local1), (Path(half2), local2)):
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        symlink_relative(str(src.resolve()), str(dest))
    return local1, local2


def _find_spa_refine_mask(parameters):
    mask = parameters.get("relion_gui_io_solvent_mask") or parameters.get(
        "relion_refine_general_solvent_mask"
    )
    if mask:
        resolved = Path(project_params.resolve_path(mask))
        if resolved.is_file():
            return resolved
    for path in _glob_relion_stars(
        parameters,
        (
            "relion/MaskCreate/*/mask.mrc",
            "MaskCreate/*/mask.mrc",
        ),
    ):
        if path.is_file():
            return path
    return None


def _map_angpix_or_none(path):
    """Pixel size from a map header, or None if the header cannot be read."""
    try:
        return _helix_mrc_angpix(Path(path).resolve())
    except Exception:
        return None


def _default_mask_radius_px(parameters, box, pixel=None):
    rad = parameters.get("particle_rad")
    pixel = pixel or parameters.get("scope_pixel")
    try:
        if rad not in (None, "", 0, "0") and pixel not in (None, "", 0, "0"):
            radius = float(rad) / float(pixel)
            if radius > 1:
                return min(radius, box / 2.0 - 1.0)
    except (TypeError, ValueError):
        pass
    return max(box / 2.0 - 2.0, 1.0)


def _write_default_relion_mask(reference_map, dest, parameters):
    """Soft spherical mask matching the half-map box (for Relion ``--mask``)."""
    header = mrc.readHeaderFromFile(str(Path(reference_map).resolve()))
    nx, ny, nz = int(header["nx"]), int(header["ny"]), int(header["nz"])
    box = min(nx, ny, nz)
    # the map may be binned: use its own pixel size, not the detector's
    radius = _default_mask_radius_px(parameters, box, _map_angpix_or_none(reference_map))
    soft = min(6.0, max(radius / 4.0, 1.0))
    zz, yy, xx = np.ogrid[:nz, :ny, :nx]
    cz, cy, cx = (nz - 1) / 2.0, (ny - 1) / 2.0, (nx - 1) / 2.0
    dist = np.sqrt((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2)
    volume = np.clip((radius - dist) / soft, 0.0, 1.0).astype(np.float32)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    mrc.write(volume, str(dest), header=header)
    logger.info("Wrote default Relion solvent mask %s (radius %.1f px)", dest, radius)
    return dest


def _ensure_spa_refine_mask(parameters, reference_map, dest_dir):
    mask = _find_spa_refine_mask(parameters)
    if mask is not None:
        return mask
    return _write_default_relion_mask(reference_map, Path(dest_dir) / "mask.mrc", parameters)


def _ensure_spa_postprocess_star(parameters):
    existing = _find_spa_postprocess_star(parameters)
    if existing is not None:
        return existing
    half1, half2 = _find_spa_refine3d_halfmaps(parameters)
    if half1 is None or half2 is None:
        raise FileNotFoundError(
            "Cannot find a PostProcess STAR or Refine3D half-maps. "
            "Run Relion refinement (and optionally Post-processing) first."
        )
    job_dir = Path("PostProcess") / "job001"
    job_dir.mkdir(parents=True, exist_ok=True)
    half1, half2 = _stage_spa_postprocess_halfmaps(half1, half2, job_dir)
    mask = _ensure_spa_refine_mask(parameters, half1, job_dir)
    command = (
        f"{get_relion_path(parameters)}/relion_postprocess"
        f" --i {_relion_cli_relpath(half1)}"
        f" --i2 {_relion_cli_relpath(half2)}"
        f" --mask {_relion_cli_relpath(mask)}"
        f" --o {_relion_cli_relpath(job_dir / 'postprocess')}"
        " --auto_bfac"
    )
    # the half-maps may be binned: use their pixel size, not the detector's
    pixel = _map_angpix_or_none(half1) or parameters.get("scope_pixel")
    if pixel not in (None, "", 0, "0"):
        command += f" --angpix {float(pixel):.6f}"
    logger.info("Generating PostProcess STAR: %s", command)
    proc = local_run.stream_shell_command(command)
    _require_relion_success(proc, command)
    post = job_dir / "postprocess.star"
    if not post.is_file():
        raise FileNotFoundError(f"relion_postprocess did not write {post}")
    return post


def _ctf_fit_mode_char(value):
    token = str(value or "no").strip().lower().replace("-", "_").replace(" ", "_")
    if token in ("per_particle", "perparticle", "p"):
        return "p"
    if token in ("per_micrograph", "permicrograph", "m"):
        return "m"
    return "f"


def _spa_ctf_or_polish_particles_arg(parameters):
    particles = _find_spa_ctf_or_polish_particles_star(parameters)
    if particles is None:
        raise Exception(
            "Cannot find Refine3D run_data.star, CtfRefine particles_ctf_refine.star, "
            "or Polish shiny.star from an upstream Relion block"
        )
    logger.info("Using particles from %s", particles)
    return _relion_cli_relpath(particles)



def _write_relion_logfile_thumbnail(pdf):
    """Rasterize the first page of a Relion logfile.pdf for the website thumbnail.

    Do not use ImageMagick ``convert`` on the PDF: the container policy.xml
    blocks the PDF coder (IsCoderAuthorized). Ghostscript is installed in the
    pyp image and can write the first page directly.
    """
    pdf = Path(pdf)
    if not pdf.is_file():
        return
    png = pdf.with_suffix(".png")
    webp = pdf.with_suffix(".webp")
    prefix = pdf.with_suffix("")
    commands = [
        (
            "gs -dSAFER -dBATCH -dNOPAUSE -dFirstPage=1 -dLastPage=1 "
            f"-sDEVICE=png16m -r72 -sOutputFile='{png}' '{pdf}'"
        ),
        f"pdftoppm -png -f 1 -l 1 -singlefile -r 72 '{pdf}' '{prefix}'",
    ]
    for command in commands:
        if png.is_file():
            break
        local_run.run_shell_command(command)
    if png.is_file():
        img2webp(str(png), str(webp))
    else:
        logger.warning("Could not rasterize Relion logfile for thumbnail: %s", pdf)


def _rasterize_relion_eps(eps):
    """Write PNG/WebP next to a Relion EPS plot so the website can display it."""
    eps = Path(eps)
    if not eps.is_file():
        return None
    png = eps.with_suffix(".png")
    webp = eps.with_suffix(".webp")
    if png.is_file() and png.stat().st_mtime >= eps.stat().st_mtime:
        if not webp.is_file():
            try:
                img2webp(str(png), str(webp))
            except Exception as exc:
                logger.warning("Could not write WebP for %s: %s", png, exc)
        return png
    source = eps
    text = eps.read_text(encoding="utf-8", errors="replace")
    if re.search(r"(?i)-nan|\bnan\b", text):
        source = eps.with_suffix(".sanitized.eps")
        source.write_text(re.sub(r"(?i)-nan|\bnan\b", "0", text), encoding="utf-8")
    local_run.run_shell_command(
        "gs -dSAFER -dBATCH -dNOPAUSE -sDEVICE=png16m -r120 -dEPSCrop "
        f"-sOutputFile='{png}' '{source}'"
    )
    if png.is_file():
        try:
            img2webp(str(png), str(webp))
        except Exception as exc:
            logger.warning("Could not write WebP for %s: %s", png, exc)
        return png
    logger.warning("Could not rasterize Relion plot %s", eps)
    return None


def _publish_spa_polish_plots():
    """Convert Polish EPS figures so the block view can show them without logfile.pdf."""
    job = Path("Polish") / "job001"
    if not job.is_dir():
        return
    for eps in (job / "bfactors.eps", job / "scalefactors.eps"):
        _rasterize_relion_eps(eps)
    tracks = job / "Micrographs"
    if tracks.is_dir():
        for eps in sorted(tracks.glob("*_tracks.eps")):
            _rasterize_relion_eps(eps)
    plots = []
    if (job / "bfactors.eps").is_file():
        plots.append("bfactors")
    if (job / "scalefactors.eps").is_file():
        plots.append("scalefactors")
    if tracks.is_dir():
        for eps in sorted(tracks.glob("*_tracks.eps")):
            plots.append("track-" + eps.name[: -len("_tracks.eps")])
    if plots:
        from pyp.system.db_comm import save_block_summary_to_website
        save_block_summary_to_website(plots=plots)


def ctfrefine_relion(parameters):
    """Run Relion CtfRefine matching the Relion 5.1 GUI Fit tab."""
    _enable_cuda_cache_disable()
    os.makedirs("CtfRefine/job001", exist_ok=True)
    particles = _spa_ctf_or_polish_particles_arg(parameters)
    post = _ensure_spa_postprocess_star(parameters)
    mpi_n = _relion_refine_mpi_count(parameters)
    threads = parameters.get("slurm_relion_j") or 2
    try:
        threads = int(threads)
    except (TypeError, ValueError):
        threads = 2
    if threads <= 0:
        threads = 2
    if mpi_n > 1:
        launcher = relion_mpi_command(
            parameters, mpi_n, f"{get_relion_path(parameters)}/relion_ctf_refine_mpi"
        )
    else:
        launcher = f"{get_relion_path(parameters)}/relion_ctf_refine"
    command = (
        f"{launcher}"
        f" --i {particles}"
        f" --f {_relion_cli_relpath(post)}"
        " --o CtfRefine/job001/"
    )
    aniso = parameters.get("relion_gui_ctfrefine_fit_aniso_mag")
    minres = parameters.get("relion_gui_ctfrefine_fit_minres", 30)
    if aniso:
        command += f" --fit_aniso --kmin_mag {minres}"
    else:
        if parameters.get("relion_gui_ctfrefine_fit_ctf", True):
            fit_mode = (
                _ctf_fit_mode_char(parameters.get("relion_gui_ctfrefine_fit_phase"))
                + _ctf_fit_mode_char(parameters.get("relion_gui_ctfrefine_fit_defocus"))
                + _ctf_fit_mode_char(parameters.get("relion_gui_ctfrefine_fit_astig"))
                + "f"
                + _ctf_fit_mode_char(parameters.get("relion_gui_ctfrefine_fit_bfactor"))
            )
            if fit_mode == "fffff":
                raise Exception(
                    "You did not select any CTF parameter to fit. "
                    "Either switch off CTF parameter fitting, or select one to fit."
                )
            command += f" --fit_defocus --kmin_defocus {minres} --fit_mode {fit_mode}"
        if parameters.get("relion_gui_ctfrefine_fit_tilt"):
            command += f" --fit_beamtilt --kmin_tilt {minres}"
            if parameters.get("relion_gui_ctfrefine_fit_trefoil"):
                command += " --odd_aberr_max_n 3"
        if parameters.get("relion_gui_ctfrefine_fit_fourth_order"):
            command += " --fit_aberr"
        if (
            not parameters.get("relion_gui_ctfrefine_fit_ctf", True)
            and not parameters.get("relion_gui_ctfrefine_fit_tilt")
            and not parameters.get("relion_gui_ctfrefine_fit_fourth_order")
        ):
            raise Exception("You haven't selected to fit anything.")
    command += f" --j {threads}"
    command += " --pipeline_control CtfRefine/job001/"
    command += _relion_additional_args(parameters)
    logger.info("CtfRefine: %s", command)
    proc = local_run.stream_shell_command(command)
    _require_relion_success(proc, command)
    out = Path("CtfRefine/job001/particles_ctf_refine.star")
    if not out.is_file():
        raise FileNotFoundError(f"CtfRefine output missing: {out}")
    _write_relion_logfile_thumbnail(Path("CtfRefine/job001/logfile.pdf"))
    return out


def polish_relion(parameters):
    """Run Relion Bayesian polishing matching the Relion 5.1 GUI."""
    _enable_cuda_cache_disable()
    os.makedirs("Polish/job001", exist_ok=True)
    do_train = bool(parameters.get("relion_gui_polish_train_param_optim"))
    do_polish = bool(parameters.get("relion_gui_polish_polish_polish", True))
    if do_train and do_polish:
        raise Exception("Choose either parameter training or polishing, not both.")
    if not do_train and not do_polish:
        raise Exception("Nothing to do; choose either parameter training or polishing.")
    particles = _spa_ctf_or_polish_particles_arg(parameters)
    post = _ensure_spa_postprocess_star(parameters)
    movies = _ensure_spa_motioncorr_star(parameters, particles_star=particles)
    first_frame = parameters.get("relion_gui_polish_io_first_frame", 1)
    last_frame = parameters.get("relion_gui_polish_io_last_frame", -1)
    threads = parameters.get("slurm_relion_j") or 2
    try:
        threads = int(threads)
    except (TypeError, ValueError):
        threads = 2
    if threads <= 0:
        threads = 2
    mpi_n = 1
    if do_train:
        launcher = f"{get_relion_path(parameters)}/relion_motion_refine"
    else:
        mpi_n = _relion_refine_mpi_count(parameters)
        if mpi_n > 1:
            launcher = relion_mpi_command(
                parameters, mpi_n, f"{get_relion_path(parameters)}/relion_motion_refine_mpi"
            )
        else:
            launcher = f"{get_relion_path(parameters)}/relion_motion_refine"
    command = (
        f"{launcher}"
        f" --i {particles}"
        f" --f {_relion_cli_relpath(post)}"
        f" --corr_mic {_relion_cli_relpath(movies)}"
        f" --first_frame {first_frame}"
        f" --last_frame {last_frame}"
        " --o Polish/job001/"
    )
    if parameters.get("relion_gui_polish_io_float16", True):
        command += " --float16"
    if do_train:
        eval_frac = parameters.get("relion_gui_polish_train_eval_frac", 0.5)
        try:
            eval_frac = float(eval_frac)
        except (TypeError, ValueError):
            eval_frac = 0.5
        if eval_frac <= 0.1 or eval_frac > 0.9:
            raise Exception("The fraction of Fourier pixels used for evaluation should be between 0.1 and 0.9.")
        min_p = parameters.get("relion_gui_polish_train_optim_min_part", 10000)
        command += f" --min_p {min_p} --eval_frac {eval_frac} --align_frac {1.0 - eval_frac}"
        try:
            sigma_acc = float(parameters.get("relion_gui_polish_polish_sigma_acc", 2))
        except (TypeError, ValueError):
            sigma_acc = 2
        command += " --params2" if sigma_acc < 0 else " --params3"
    else:
        opt_params = parameters.get("relion_gui_polish_polish_opt_params") or ""
        if opt_params:
            command += f" --params_file {project_params.resolve_path(opt_params)}"
        else:
            if not parameters.get("relion_gui_polish_polish_own_params"):
                logger.info(
                    "No trained polish parameter file; using Relion default sigma values"
                )
            command += (
                f" --s_vel {parameters.get('relion_gui_polish_polish_sigma_vel', 0.2)}"
                f" --s_div {parameters.get('relion_gui_polish_polish_sigma_div', 5000)}"
                f" --s_acc {parameters.get('relion_gui_polish_polish_sigma_acc', 2)}"
            )
        command += (
            " --combine_frames"
            f" --bfac_minfreq {parameters.get('relion_gui_polish_polish_minres', 20)}"
            f" --bfac_maxfreq {parameters.get('relion_gui_polish_polish_maxres', -1)}"
        )
        window = parameters.get("relion_gui_polish_io_extract_size", -1)
        scale = parameters.get("relion_gui_polish_io_rescale", -1)
        try:
            window = int(window)
            scale = int(scale)
        except (TypeError, ValueError):
            window = scale = -1
        if window * scale <= 0 and (window > 0 or scale > 0):
            raise Exception(
                "Please specify both the extraction box size and the downsampled size, or leave both the default (-1)"
            )
        if window > 0 and scale > 0:
            if window % 2 != 0 or scale % 2 != 0:
                raise Exception("The extraction and downsampled box sizes must be even numbers.")
            if scale > window:
                raise Exception("The downsampled box size cannot be larger than the extraction size.")
            command += f" --window {window} --scale {scale}"
    command += f" --j {threads}"
    command += " --pipeline_control Polish/job001/"
    command += _relion_additional_args(parameters)
    logger.info("Bayesian polishing: %s", command)
    proc = local_run.stream_shell_command(command)
    if proc is not None and getattr(proc, "returncode", 0) in (137, -9):
        advice = "raise \"Relion, Memory per thread (GB)\""
        if mpi_n > 1:
            advice += (
                ", or run a single process: Nodes 1 and \"Relion, Threads per rank (J)\" "
                "equal to \"Relion, Threads\""
            )
        raise RuntimeError(
            f"Bayesian polishing ran out of memory: each of its {mpi_n} Relion process(es) "
            f"holds one whole movie in memory. Under Resources (with Advanced options on), {advice}."
        )
    _require_relion_success(proc, command)
    if do_train:
        out = Path("Polish/job001/opt_params_all_groups.txt")
    else:
        out = Path("Polish/job001/shiny.star")
    if not out.is_file():
        raise FileNotFoundError(f"Polish output missing: {out}")
    _publish_spa_polish_plots()
    return out


def relion_mask_create():
    
    command = f"relion_mask_create --i relion/Refine3D/job002/run_class001.mrc --o m/mask_4apx.mrc --ini_threshold 0.04"
    local_run.stream_shell_command(command)


# split
#######

def relion_split(parameters):

    # loop_ 
    # _rlnJobOptionVariable #1 
    # _rlnJobOptionValue #2 
    # dendrogram_minclass       1000 
    # dendrogram_threshold        0.8 
    # discard_label rlnImageName 
    # discard_sigma          4 
    # do_class_ranker         No 
    # do_discard         No 
    # do_filaments         No 
    #   do_queue         No 
    #  do_random         No 
    # do_recenter         No 
    # do_regroup         No 
    # do_remove_duplicates         No 
    # do_select_values         No 
    #   do_split        Yes 
    # duplicate_threshold         30 
    #    fn_data Schemes/amyproc/extract/particles.star 
    #     fn_mic         "" 
    #   fn_model         "" 
    # image_angpix         -1 
    # min_dedicated         24 
    #  nr_groups          1 
    #   nr_split         -1 
    # other_args         "" 
    # rank_threshold        0.5 
    # select_label rlnMicrographScoreSkewness 
    # select_maxval      9999. 
    # select_minval          1 
    # select_nr_classes         -1 
    # select_nr_parts         -1 
    # split_size     $$batchsize
    

    command = f"{get_relion_path(parameters)}/relion_filament_selection -i Class2D/run_it200_optimiser.star -o Select/ -t 0.85 -c -1000  --pipeline_control Select/"

    local_run.stream_shell_command("")
    
# refine helical
################

def relion_refine_helical(parameters):
    
    local_run.stream_shell_command("")


IMAGE_HANDLER_BLOCKS = (
    "sp-image-handler",
    "spr_tomo_image_handler",
    "sp-stack-handler",
    "spr_tomo_stack_handler",
)
_MAP_HANDLER_BLOCKS = ("sp-image-handler", "spr_tomo_image_handler")
_STACK_HANDLER_BLOCKS = ("sp-stack-handler", "spr_tomo_stack_handler")

# Relion's own no-op values. A flag left here is omitted from the command.
_IMAGE_HANDLER_TRUE = (True, "True", "true", "1", 1)


def image_handler_class_number(parameters):
    """Class index used only to choose the upstream map."""
    try:
        class_num = int(float(parameters.get("image_handler_class_num", 1)))
    except (TypeError, ValueError):
        class_num = 1
    return class_num if class_num >= 1 else 1


def image_handler_output_stem():
    """Fixed reconstruction name, the same slot masking uses when the website is up."""
    return os.path.basename(os.getcwd()) + "_r01_02"


def _image_handler_changed(value, disabled):
    if value is None:
        return False
    if isinstance(value, str):
        text = value.strip()
        if text == "" or text.lower() == "none":
            return False
        try:
            value = float(text)
        except ValueError:
            return True
    try:
        return float(value) != float(disabled)
    except (TypeError, ValueError):
        return bool(value)


def _image_handler_token(value):
    number = float(str(value).strip())
    if number.is_integer():
        return str(int(number))
    return str(number)


def _image_handler_second_image(parameters, key):
    """A second map is optional. A typed path that is not a file is an error."""
    raw = parameters.get(key)
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "" or text.lower() in ("none", "auto"):
        return None
    path = project_params.resolve_path(text)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{key} does not exist: {path}")
    return path


def image_handler_argv(parameters, input_path, output_path):
    """One relion_image_handler call. Flags left at Relion's identity default are omitted."""
    argv = [
        os.path.join(get_relion_path(parameters), "relion_image_handler"),
        "--i",
        input_path,
        "--o",
        output_path,
    ]

    def add_float(key, flag, disabled):
        value = parameters.get(key)
        if _image_handler_changed(value, disabled):
            argv.extend([flag, _image_handler_token(value)])

    def add_file(key, flag):
        path = _image_handler_second_image(parameters, key)
        if path is not None:
            argv.extend([flag, path])

    def add_bool(key, flag):
        if parameters.get(key) in _IMAGE_HANDLER_TRUE:
            argv.append(flag)

    add_float("image_handler_multiply_constant", "--multiply_constant", 1)
    add_float("image_handler_divide_constant", "--divide_constant", 1)
    add_float("image_handler_add_constant", "--add_constant", 0)
    add_float("image_handler_subtract_constant", "--subtract_constant", 0)
    add_float("image_handler_threshold_above", "--threshold_above", 999)
    add_float("image_handler_threshold_below", "--threshold_below", -999)
    add_file("image_handler_multiply", "--multiply")
    add_file("image_handler_divide", "--divide")
    add_file("image_handler_add", "--add")
    add_file("image_handler_subtract", "--subtract")
    add_file("image_handler_fourier_filter", "--fourier_filter")
    add_float("image_handler_bfactor", "--bfactor", 0)
    add_float("image_handler_lowpass", "--lowpass", -1)
    add_float("image_handler_highpass", "--highpass", -1)
    directional = str(parameters.get("image_handler_directional") or "").strip()
    if directional and directional.lower() != "none":
        argv.extend(["--directional", directional])
    add_float("image_handler_log", "--LoG", -1)
    add_float("image_handler_filter_edge_width", "--filter_edge_width", 2)
    add_float("image_handler_angpix", "--angpix", -1)
    add_float("image_handler_rescale_angpix", "--rescale_angpix", -1)
    add_float("image_handler_force_header_angpix", "--force_header_angpix", -1)
    new_box = parameters.get("image_handler_new_box")
    if _image_handler_changed(new_box, -1) and int(float(new_box)) > 0:
        box = int(float(new_box))
        # Odd boxes make relion_helix_inimodel2d write numerically exploded volumes
        # (std ~1e4–1e5 vs ~1e-2). Extract already requires even box sizes.
        if box % 2 != 0:
            raise Exception(
                f"New box size must be an even number (got {box}). "
                "Odd boxes break Relion helical initial model."
            )
        argv.extend(["--new_box", str(box)])
    add_bool("image_handler_flip_x", "--flipX")
    add_bool("image_handler_flip_y", "--flipY")
    add_bool("image_handler_flip_z", "--flipZ")
    add_bool("image_handler_invert_hand", "--invert_hand")
    add_bool("image_handler_shift_com", "--shift_com")
    add_float("image_handler_shift_x", "--shift_x", 0)
    add_float("image_handler_shift_y", "--shift_y", 0)
    add_float("image_handler_shift_z", "--shift_z", 0)
    add_bool("image_handler_remove_nan", "--remove_nan")
    if parameters.get("image_handler_remove_nan") in _IMAGE_HANDLER_TRUE:
        add_float("image_handler_replace_nan", "--replace_nan", 0)
    add_float("image_handler_phase_randomise", "--phase_randomise", -1)
    symmetry = str(parameters.get("image_handler_sym") or "").strip()
    if symmetry and symmetry.lower() != "none":
        argv.extend(["--sym", symmetry])
    add_bool("image_handler_float16", "--float16")
    return argv


_IMAGE_HANDLER_INPUT_SUFFIXES = (".mrc", ".mrcs", ".star")
_IMAGE_HANDLER_STACK_SUFFIXES = (".mrcs", ".star")
_IMAGE_HANDLER_NAME_LABELS = ("_rlnImageName", "_rlnReferenceImage")


def image_handler_is_stack(path):
    return str(path).lower().endswith(_IMAGE_HANDLER_STACK_SUFFIXES)


def _image_handler_block(parameters):
    if not parameters:
        return ""
    return str(parameters.get("micromon_block") or "")


def image_handler_is_stack_block(parameters):
    return _image_handler_block(parameters) in _STACK_HANDLER_BLOCKS


def image_handler_is_map_block(parameters):
    return _image_handler_block(parameters) in _MAP_HANDLER_BLOCKS


def image_handler_relion_subdir(source):
    """``relion/<folder>``, where folder is the input file's parent directory name.

    ``.../relion/Select/class_averages.star`` is written under ``relion/Select``.
    """
    parent = os.path.basename(os.path.dirname(os.path.abspath(str(source))))
    if not parent or parent in (".", "relion"):
        return "relion"
    return os.path.join("relion", parent)


def image_handler_result_path(source, parameters=None):
    """A STAR or MRCS input must be written as an MRCS stack. A single map stays MRC.

    Stack operations writes under ``relion/<input folder>`` and keeps the input
    file's own name, including ``.star`` or ``.mrcs``. Map operations keeps the
    fixed reconstruction name in ``frealign/maps``.
    """
    if image_handler_is_stack_block(parameters):
        return os.path.join(
            image_handler_relion_subdir(source),
            os.path.basename(str(source)),
        )
    suffix = ".mrcs" if image_handler_is_stack(source) else ".mrc"
    return os.path.join("frealign", "maps", image_handler_output_stem() + suffix)


def referenced_stack_basename(star_path):
    """Basename of the first MRC or MRCS named in a STAR file."""
    text = Path(star_path).read_text(encoding="utf-8", errors="replace")
    for token in text.split():
        name = token.split("@", 1)[-1].strip().strip("'\"")
        if name.lower().endswith((".mrcs", ".mrc")):
            return os.path.basename(name)
    return None


def relion_image_handler_star_output(handler_input, output_name):
    """STAR name Relion writes by inserting ``_`` + ``--o`` before ``.star``."""
    stem = os.path.splitext(os.path.basename(handler_input))[0]
    return f"{stem}_{output_name}.star"


def relion_relative_stack_path(star_path, stack_basename):
    """Stack path as seen with cwd=relion/.

    Helical reconstruction opens ``rlnImageName`` from that directory. A bare
    filename only works when the stack sits directly in ``relion/``.
    """
    star = Path(star_path)
    stack = star.parent / stack_basename
    parts = star.parts
    if "relion" in parts:
        index = len(parts) - 1 - parts[::-1].index("relion")
        relion_root = Path(*parts[: index + 1])
        try:
            return str(stack.relative_to(relion_root))
        except ValueError:
            pass
    return stack_basename


def rewrite_stack_star_image_names(star_path, stack_basename):
    """Point image columns at the stack relative to ``relion/``.

    Updates both ``rlnImageName`` and ``rlnReferenceImage``. Absolute paths whose
    basename matches the cropped stack are rewritten too, so helix cannot fall
    back to the uncropped Class2D averages.

    Relion's image_handler writes a new stack in STAR row order (1..N) and
    renumbers ``rlnImageName``, but leaves ``rlnReferenceImage`` at the old
    Class2D class numbers. Those indices are out of range on the N-image
    cropped stack, so both columns are renumbered to the 1-based row index.
    """
    rel_path = relion_relative_stack_path(star_path, stack_basename)
    lines = Path(star_path).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    out = []
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if stripped != "loop_":
            out.append(lines[index])
            index += 1
            continue
        out.append(lines[index])
        index += 1
        headers = []
        while index < len(lines) and lines[index].strip().startswith("_"):
            headers.append(lines[index])
            index += 1
        names = [header.split()[0] for header in headers]
        image_cols = [
            pos for pos, name in enumerate(names) if name in _IMAGE_HANDLER_NAME_LABELS
        ]
        out.extend(headers)
        row_number = 0
        while index < len(lines):
            row = lines[index]
            row_stripped = row.strip()
            if not row_stripped or row_stripped.startswith("data_") or row_stripped.startswith("loop_"):
                break
            if image_cols and not row_stripped.startswith("#"):
                row_number += 1
                parts = row_stripped.split()
                changed = False
                slice_prefix = f"{row_number:08d}"
                for image_col in image_cols:
                    if len(parts) <= image_col:
                        continue
                    token = parts[image_col]
                    if "@" in token:
                        _old_prefix, filename = token.split("@", 1)
                    else:
                        filename = token
                    if os.path.basename(filename) != stack_basename:
                        continue
                    parts[image_col] = f"{slice_prefix}@{rel_path}"
                    changed = True
                if changed:
                    row = " ".join(parts) + ("\n" if row.endswith("\n") else "")
            out.append(row)
            index += 1
    Path(star_path).write_text("".join(out), encoding="utf-8")
    return rel_path


def _absolutize_relion_image(value, star_path):
    """Make ``index@relative/path`` absolute, searching up from the STAR file.

    Class-selection stars live in ``relion/Select`` and point at ``Class2D/...``,
    which is the parent ``relion`` directory, not the STAR's own directory.
    """
    text = str(value).strip()
    if "@" in text:
        index, name = text.split("@", 1)
        prefix = index + "@"
    else:
        prefix, name = "", text
    name = name.strip()
    if not name:
        raise ValueError(f"STAR image name is empty in {star_path}")
    path = Path(name)
    if path.is_absolute():
        return prefix + str(path)
    start = Path(star_path).resolve().parent
    for base in (start, *start.parents):
        candidate = base / name
        if candidate.is_file():
            return prefix + str(candidate.resolve())
    raise FileNotFoundError(f"Could not find {name} referenced by {star_path}")


def prepare_image_handler_star(star_path, dest):
    """Copy a STAR and give Relion absolute ``rlnImageName`` values.

    ``relion_image_handler`` reads ``rlnImageName``. Class averages only store
    ``rlnReferenceImage``, so that column is copied across and made absolute.
    """
    lines = Path(star_path).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    out = []
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if stripped != "loop_":
            out.append(lines[index])
            index += 1
            continue
        out.append(lines[index])
        index += 1
        headers = []
        while index < len(lines) and lines[index].strip().startswith("_"):
            headers.append(lines[index])
            index += 1
        names = [header.split()[0] for header in headers]
        image_cols = [pos for pos, name in enumerate(names) if name in _IMAGE_HANDLER_NAME_LABELS]
        add_image_name = "_rlnImageName" not in names and bool(image_cols)
        if add_image_name:
            out.append("_rlnImageName\n")
        out.extend(headers)
        while index < len(lines):
            row = lines[index]
            row_stripped = row.strip()
            if not row_stripped or row_stripped.startswith("data_") or row_stripped.startswith("loop_"):
                break
            if image_cols and not row_stripped.startswith("#"):
                parts = row_stripped.split()
                source_col = image_cols[0]
                if len(parts) > source_col:
                    absolute = _absolutize_relion_image(parts[source_col], star_path)
                    for col in image_cols:
                        if len(parts) > col:
                            parts[col] = _absolutize_relion_image(parts[col], star_path)
                    if add_image_name:
                        parts.insert(0, absolute)
                    row = " ".join(parts) + ("\n" if row.endswith("\n") else "")
            out.append(row)
            index += 1
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    Path(dest).write_text("".join(out), encoding="utf-8")
    return str(dest)


def _image_handler_as_stack(stack):
    """A Relion MRCS of 2D images is stored with the image count in Z."""
    array = np.asarray(stack)
    if array.ndim == 2:
        return array.reshape((1,) + array.shape)
    if array.ndim != 3:
        raise ValueError(f"expected a stack of 2D images, got shape {array.shape}")
    return array


# A 3D map preview is two rows by three columns. Show that many images and
# no more; the .mrcs download still contains every image. Always pad to this
# grid so fewer images keep the same thumbnail / block size on the website.
_IMAGE_HANDLER_PREVIEW_ROWS = 2
_IMAGE_HANDLER_PREVIEW_COLS = 3
_IMAGE_HANDLER_PREVIEW_LIMIT = (
    _IMAGE_HANDLER_PREVIEW_ROWS * _IMAGE_HANDLER_PREVIEW_COLS
)


def _image_handler_stack_canvas(stack, rows=None, columns=None):
    images = _image_handler_as_stack(stack)
    count, height, width = images.shape
    if columns is None:
        columns = int(np.ceil(np.sqrt(count))) if count else 1
    if rows is None:
        rows = int(np.ceil(count / columns)) if count else 1
    canvas = np.zeros((rows * height, columns * width), dtype=np.float32)
    for number, image in enumerate(images):
        if number >= rows * columns:
            break
        row, column = divmod(number, columns)
        canvas[row * height:(row + 1) * height, column * width:(column + 1) * width] = image
    return canvas


def _image_handler_preview_canvas(stack):
    """Montage at most six images in a fixed 2×3 layout (same as a map preview).

    Empty slots stay blank so 1–5 images still produce the same canvas size as
    six, and the website block does not shrink.
    """
    images = _image_handler_as_stack(stack)
    if images.shape[0] > _IMAGE_HANDLER_PREVIEW_LIMIT:
        logger.info(
            "Preview shows the first %s of %s images",
            _IMAGE_HANDLER_PREVIEW_LIMIT,
            images.shape[0],
        )
        images = images[:_IMAGE_HANDLER_PREVIEW_LIMIT]
    return _image_handler_stack_canvas(
        images,
        rows=_IMAGE_HANDLER_PREVIEW_ROWS,
        columns=_IMAGE_HANDLER_PREVIEW_COLS,
    )


def image_handler_stack_stats(stack):
    """Describe a stack as 2D images, not as one 3D volume."""
    images = _image_handler_as_stack(stack)
    count, height, width = images.shape
    stats = {"map_size": f"{count} images, {width} × {height}"}
    finite = images[np.isfinite(images)]
    if finite.size:
        stats["density_min"] = float(finite.min())
        stats["density_max"] = float(finite.max())
    return stats


def resolve_image_handler_input(parameters):
    """A pasted MRC, MRCS, or STAR path is the input. ``auto`` is the parent's latest ``*_rNN_??.mrc``."""
    raw = parameters.get("image_handler_input")
    text = "auto" if raw is None else str(raw).strip()
    if text == "" or text.lower() == "none":
        text = "auto"
    if text.lower() != "auto":
        suffix = os.path.splitext(text)[1].lower()
        if image_handler_is_stack_block(parameters):
            allowed = _IMAGE_HANDLER_STACK_SUFFIXES
            label = "an MRCS or STAR file"
        elif image_handler_is_map_block(parameters):
            allowed = (".mrc",)
            label = "an MRC file"
        else:
            allowed = _IMAGE_HANDLER_INPUT_SUFFIXES
            label = "an MRC, MRCS, or STAR file"
        if suffix not in allowed:
            raise ValueError(f"Image handler input must be {label}: {text}")
        path = project_params.resolve_path(text)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Image handler input does not exist: {path}")
        return path

    if image_handler_is_stack_block(parameters):
        raise FileNotFoundError(
            "Stack operations needs an MRCS or STAR file. "
            "auto only selects an upstream MRC map."
        )

    parent = project_params.primary_data_parent(parameters.get("data_parent"))
    if not parent:
        raise FileNotFoundError("Image handler auto input needs an upstream block")
    class_num = image_handler_class_number(parameters)
    pattern = f"*_r{class_num:02d}_??.mrc"
    maps = sorted((Path(parent) / "frealign" / "maps").glob(pattern), key=lambda path: path.name)
    if not maps:
        raise FileNotFoundError(
            f"No {pattern} map in the upstream block {parent}/frealign/maps"
        )
    return str(maps[-1])


def _image_handler_website_payload():
    """The website row needs these keys. There is no FSC and no particle score."""
    output = {}
    output["def_rot_histogram"] = [[0]]
    output["def_rot_scores"] = [[0]]
    output["rot_hist"] = {}
    output["rot_hist"]["n"] = output["rot_hist"]["bins"] = [[0]]
    output["def_hist"] = {}
    output["def_hist"]["n"] = output["def_hist"]["bins"] = [[0]]
    output["scores_hist"] = {}
    output["scores_hist"]["n"] = output["scores_hist"]["bins"] = [[0]]
    output["occ_hist"] = {}
    output["occ_hist"]["n"] = output["occ_hist"]["bins"] = [[0]]
    output["logp_hist"] = {}
    output["logp_hist"]["n"] = output["logp_hist"]["bins"] = [[0]]
    output["sigma_hist"] = {}
    output["sigma_hist"]["n"] = output["sigma_hist"]["bins"] = [[0]]
    metadata = {
        "particles_total": 0,
        "particles_used": 0,
        "phase_residual": 0,
        "occ": 0,
        "logp": 0,
        "sigma": 0,
    }
    return output, metadata


def image_handler_map_stats(volume):
    """Box size and finite density range for the block status line."""
    shape = tuple(int(n) for n in getattr(volume, "shape", ()))
    if len(shape) >= 3:
        nz, ny, nx = shape[0], shape[1], shape[2]
        size = f"Size {nx} × {ny} × {nz}"
    elif len(shape) == 2:
        ny, nx = shape
        size = f"Size {nx} × {ny}"
    else:
        size = ""
    stats = {"map_size": size}
    finite = np.asarray(volume)[np.isfinite(volume)]
    if finite.size:
        stats["density_min"] = float(finite.min())
        stats["density_max"] = float(finite.max())
    return stats


def _image_handler_radius(parameters, map_path=None):
    try:
        if parameters.get("data_mode") == "tomo" and map_path is not None:
            radius = float(parameters["particle_rad"]) / _relion_map_pixels(map_path)[0]
        else:
            radius = (
                float(parameters["particle_rad"])
                / float(parameters["extract_bin"])
                / float(parameters["data_bin"])
                / float(parameters["scope_pixel"])
            )
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return 0
    if not np.isfinite(radius) or radius <= 0:
        return 0
    return radius


def publish_image_handler_map(output_mrc, parameters, extra_metadata=None):
    """Write the crop, the preview, and one reconstruction row. No mask files."""
    name = image_handler_output_stem()
    maps = os.path.join("frealign", "maps")
    os.makedirs(maps, exist_ok=True)
    suffix = ".mrcs" if str(output_mrc).lower().endswith(".mrcs") else ".mrc"
    final = os.path.join(maps, name + suffix)
    if os.path.abspath(output_mrc) != os.path.abspath(final):
        shutil.copy2(output_mrc, final)

    preview = os.path.join(maps, name + "_map.webp")
    volume = mrc.read(final)
    stack_stats = None
    if suffix == ".mrcs":
        # The stack stays .mrcs. The website serves name.mrc and name_crop.mrc,
        # so those are a 2D montage of the images rather than a fake volume.
        from pyp.inout.image.core import writepng
        canvas = _image_handler_preview_canvas(volume)
        png = os.path.join(maps, name + "_map.png")
        writepng(canvas, png, flip=False)
        img2webp(png, preview, "-resize 1024x")
        if os.path.exists(png):
            os.remove(png)
        mrc.write(canvas, os.path.join(maps, name + ".mrc"))
        mrc.write(canvas, os.path.join(maps, name + "_crop.mrc"))
        stack_stats = image_handler_stack_stats(volume)
    elif getattr(volume, "ndim", 0) < 3:
        crop = os.path.join(maps, name + "_crop.mrc")
        _write_relion_map(volume, final, crop)
        from pyp.inout.image.core import mrc2webp

        mrc2webp(final, preview)
    else:
        crop = os.path.join(maps, name + "_crop.mrc")
        png = os.path.join(maps, name + "_map.png")
        lim = frealign.build_map_montage(final, _image_handler_radius(parameters, final), png)
        img2webp(png, preview, "-resize 1024x")
        if os.path.exists(png):
            os.remove(png)
        _write_relion_map(volume[lim:-lim, lim:-lim, lim:-lim], final, crop)

    plots, metadata = _image_handler_website_payload()
    metadata.update(stack_stats or image_handler_map_stats(volume))
    if extra_metadata:
        metadata.update(extra_metadata)
    save_reconstruction_to_website(name, np.zeros((0, 2)), plots, metadata)
    return final


def _run_image_handler_map_reflections(parameters, source, output, reflections):
    """Process an MRC first, then reflect it without native flag precedence."""
    processing = dict(parameters)
    for option in ("flip_x", "flip_y", "flip_z", "invert_hand", "float16"):
        processing[f"image_handler_{option}"] = False
    with tempfile.TemporaryDirectory(prefix="map-flips-", dir=os.path.dirname(output) or ".") as work:
        current = source
        binary = os.path.join(get_relion_path(parameters), "relion_image_handler")
        for index, flag in enumerate([None] + reflections):
            target = os.path.join(work, f"step_{index}.mrc")
            if flag is None:
                argv = image_handler_argv(processing, current, target)
            else:
                argv = [binary, "--i", current, "--o", target, flag]
                if index == len(reflections) and parameters.get("image_handler_float16") in _IMAGE_HANDLER_TRUE:
                    argv.append("--float16")
            command = shlex.join(argv)
            logger.info("Map operations stage %s/%s: %s", index + 1, len(reflections) + 1, command)
            completed = local_run.stream_shell_command(
                command, log=lambda line: logger.debug("%s", line), report_failure=False,
            )
            local_run.require_shell_success(completed, command)
            if not _mrc_volume_is_complete(target):
                raise FileNotFoundError(f"relion_image_handler did not write a complete map: {target}")
            current = target
        os.replace(current, output)


def run_image_handler(parameters):
    """Process images; MRC maps apply requested reflections after processing."""
    source = resolve_image_handler_input(parameters)
    output = image_handler_result_path(source, parameters)
    if str(source).lower().endswith(".mrc") and not image_handler_is_stack_block(parameters):
        reflections = [flag for key, flag in (
            ("image_handler_flip_x", "--flipX"),
            ("image_handler_flip_y", "--flipY"),
            ("image_handler_flip_z", "--flipZ"),
            ("image_handler_invert_hand", "--invert_hand"),
        ) if parameters.get(key) in _IMAGE_HANDLER_TRUE]
        if "--invert_hand" in reflections and len(reflections) > 1:
            raise ValueError("Map operations: Invert hand cannot be combined with Flip X, Y or Z")
        if reflections:
            os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
            _run_image_handler_map_reflections(parameters, source, output, reflections)
            return publish_image_handler_map(output, parameters)
    if image_handler_is_stack_block(parameters):
        link_stack_parent_relion_folders(parameters, os.path.dirname(output) or "relion")
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    handler_input = source
    command_prefix = ""
    if str(source).lower().endswith(".star"):
        # Relion writes a sidecar by inserting _--o before the STAR extension.
        # An absolute --o becomes a path inside a directory that does not exist,
        # so both names stay inside the output directory. Stack operations then
        # renames that sidecar back to the input STAR name. --o itself is the
        # MRCS name, which stays the referenced stack's own filename.
        work = os.path.dirname(output) or "."
        handler_input = os.path.splitext(os.path.basename(source))[0] + "_input.star"
        prepare_image_handler_star(source, os.path.join(work, handler_input))
        if image_handler_is_stack_block(parameters):
            output_name = referenced_stack_basename(source) or (
                os.path.splitext(os.path.basename(source))[0] + ".mrcs"
            )
        else:
            output_name = os.path.basename(output)
        argv = image_handler_argv(parameters, handler_input, output_name)
        command_prefix = f"cd {shlex.quote(work)} && "
        output = os.path.join(work, output_name)
        if image_handler_is_stack_block(parameters):
            written_star = os.path.join(
                work,
                relion_image_handler_star_output(handler_input, output_name),
            )
            final_star = os.path.join(work, os.path.basename(source))
            # Renamed after the command, once Relion has written the sidecar.
            star_rename = (written_star, final_star)
        else:
            star_rename = None
    else:
        argv = image_handler_argv(parameters, handler_input, output)
        star_rename = None
    command = command_prefix + shlex.join(argv)
    logger.info("Running relion_image_handler")
    completed = local_run.stream_shell_command(
        command,
        log=lambda line: logger.debug("%s", line),
        report_failure=False,
    )
    local_run.require_shell_success(completed, command)
    if not os.path.isfile(output):
        raise FileNotFoundError(f"relion_image_handler did not write {output}")
    if star_rename is not None:
        written_star, final_star = star_rename
        if not os.path.isfile(written_star):
            raise FileNotFoundError(f"relion_image_handler did not write {written_star}")
        if os.path.abspath(written_star) != os.path.abspath(final_star):
            os.replace(written_star, final_star)
        rewrite_stack_star_image_names(final_star, os.path.basename(output))
    return publish_image_handler_map(output, parameters)


_HELIX_TOOLBOX_OPERATIONS = ("impose", "search")
_HELIX_SEARCH_RESULT = re.compile(
    r"Refined helical rise\s*=\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"\s*Angstroms,\s*twist\s*=\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"\s*degrees"
)


def helix_toolbox_operation(parameters):
    """``impose`` writes a symmetrized map. ``search`` only reports rise and twist."""
    operation = str((parameters or {}).get("helix_toolbox_operation") or "impose").strip().lower()
    if operation not in _HELIX_TOOLBOX_OPERATIONS:
        raise ValueError(
            f"Helix toolbox operation must be impose or search: {operation}"
        )
    return operation


def parse_helix_toolbox_search(text):
    """Rise and twist from ``Done! Refined helical rise = … Angstroms, twist = … degrees.``"""
    match = _HELIX_SEARCH_RESULT.search(text or "")
    if match is None:
        return None
    return float(match.group(1)), float(match.group(2))


def helix_toolbox_symmetry_metadata(rise, twist, refined):
    return {
        "helical_rise": float(rise),
        "helical_twist": float(twist),
        "helical_refined": bool(refined),
    }


def resolve_helix_toolbox_input(parameters):
    """Same MRC selection as Map operations, including ``auto`` and the class number."""
    adapted = dict(parameters or {})
    adapted["image_handler_input"] = (parameters or {}).get("helix_toolbox_input", "auto")
    if "helix_toolbox_class_num" in (parameters or {}):
        adapted["image_handler_class_num"] = parameters.get("helix_toolbox_class_num")
    adapted["micromon_block"] = "sp-image-handler"
    return resolve_image_handler_input(adapted)


def helix_toolbox_argv(parameters, input_path, output_path=None):
    """One relion_helix_toolbox call. Flags left at Relion's compiled default are omitted."""
    operation = helix_toolbox_operation(parameters)
    argv = [
        os.path.join(get_relion_path(parameters), "relion_helix_toolbox"),
        f"--{operation}",
        "--i",
        input_path,
    ]
    if operation == "impose":
        if not output_path:
            raise ValueError("Impose helical symmetry needs an output path")
        argv.extend(["--o", output_path])

    def add_float(key, flag, disabled):
        value = parameters.get(key)
        if _image_handler_changed(value, disabled):
            argv.extend([flag, _image_handler_token(value)])

    def require_float(key, flag):
        value = parameters.get(key)
        if value is None or str(value).strip() == "":
            raise ValueError(f"{key} is required for relion_helix_toolbox --{operation}")
        argv.extend([flag, _image_handler_token(value)])

    require_float("helix_toolbox_cyl_outer_diameter", "--cyl_outer_diameter")
    add_float("helix_toolbox_angpix", "--angpix", -1)
    add_float("helix_toolbox_cyl_inner_diameter", "--cyl_inner_diameter", -1)
    add_float("helix_toolbox_z_percentage", "--z_percentage", 0.3)
    if operation == "impose":
        require_float("helix_toolbox_rise", "--rise")
        require_float("helix_toolbox_twist", "--twist")
        add_float("helix_toolbox_sphere_percentage", "--sphere_percentage", 0.9)
        add_float("helix_toolbox_width", "--width", 5)
    else:
        require_float("helix_toolbox_rise_min", "--rise_min")
        require_float("helix_toolbox_rise_max", "--rise_max")
        require_float("helix_toolbox_twist_min", "--twist_min")
        require_float("helix_toolbox_twist_max", "--twist_max")
        add_float("helix_toolbox_rise_inistep", "--rise_inistep", -1)
        add_float("helix_toolbox_twist_inistep", "--twist_inistep", -1)
        if parameters.get("helix_toolbox_verb") in _IMAGE_HANDLER_TRUE:
            argv.append("--verb")
    return argv


def run_helix_toolbox(parameters):
    """Run one non-MPI helix toolbox call and publish the map plus rise and twist."""
    source = resolve_helix_toolbox_input(parameters)
    operation = helix_toolbox_operation(parameters)
    if operation == "impose":
        output = os.path.join("frealign", "maps", image_handler_output_stem() + ".mrc")
        os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
        argv = helix_toolbox_argv(parameters, source, output)
    else:
        output = None
        argv = helix_toolbox_argv(parameters, source)
    command = shlex.join(argv)
    logger.info("Running relion_helix_toolbox --%s", operation)
    lines = []

    def _capture(line):
        lines.append(line)
        logger.debug("%s", line)

    completed = local_run.stream_shell_command(
        command,
        log=_capture,
        report_failure=False,
    )
    local_run.require_shell_success(completed, command)
    if operation == "impose":
        if not os.path.isfile(output):
            raise FileNotFoundError(f"relion_helix_toolbox did not write {output}")
        metadata = helix_toolbox_symmetry_metadata(
            parameters["helix_toolbox_rise"],
            parameters["helix_toolbox_twist"],
            False,
        )
        return publish_image_handler_map(output, parameters, metadata)
    parsed = parse_helix_toolbox_search("\n".join(lines))
    if parsed is None:
        raise RuntimeError(
            "relion_helix_toolbox did not report a refined rise and twist"
        )
    rise, twist = parsed
    return publish_image_handler_map(
        source,
        parameters,
        helix_toolbox_symmetry_metadata(rise, twist, True),
    )
