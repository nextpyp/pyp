#!/usr/bin/env python

import os
import sys

sys.dont_write_bytecode = True

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["USE_SIMPLE_THREADED_LEVEL3"] = "1"

# prevent matplotlib warning
os.environ["MPLCONFIGDIR"] = "/tmp"
import matplotlib

matplotlib.use("Agg")

import argparse
import cProfile
import datetime
import filecmp
import glob
import math
import multiprocessing
import random
import shutil
import socket
import sys
import time
import threading
import logging
import pickle
import re
import toml
from tqdm import tqdm
from pathlib import Path
from uuid import uuid4
import numpy as np

from pyp import align
from pyp import ctf as ctf_mod
from pyp import detect, extract, merge, postprocess, preprocess
from pyp.analysis import plot
from pyp.analysis.image import (
    compute_running_avg,
    contrast_stretch,
    normalize_frames,
)
from pyp.analysis.occupancies import occupancy_extended, classification_initialization
from pyp.ctf import utils as ctf_utils
from pyp.detect import joint, topaz, cryocare, isonet_tools, MemBrain, Tardis
from pyp.detect import easymode
from pyp.detect import tomo as detect_tomo
from pyp.inout.image import mergeImagicFiles, mergeRelionFiles, mrc, img2webp, decompress
from pyp.inout.image.core import get_gain_reference, get_image_dimensions, get_image_mode, generate_aligned_tiltseries, get_tilt_axis_angle, cistem_mask_create, stage_single_frame_average
from pyp.inout.metadata import (
    compileDatabase,
    csp_extract_coordinates,
    frealign_parfile,
    pyp_metadata,
    generateGlobalFrameWeights,
    generateRelionParFileNew,
    get_new_input_list,
    use_existing_alignments,
    compute_global_weights,
    compute_global_weights_from_par,
    cistem_star_file,
    global_par2cistem,
)
from pyp.postprocess.pyp_fsc import fsc_cutoff
from pyp.refine.csp import particle_cspt
from pyp.refine.heterogeneity import cryoDRGN, tomoDRGN
from pyp.refine.eman import eman
from pyp.refine.frealign import frealign
from pyp.refine.relion import relion
from pyp.stream import pyp_daemon
from pyp.streampyp.params import (
    get_params_file_path,
    parse_params_from_file,
    ParamsConfig,
    inherit_unspecified_parent_parameters,
)
from pyp.streampyp.web import Web
from pyp.streampyp.logging import TQDMLogger
from pyp.system import background, local_run, mpi, project_params, set_up, slurm
from pyp.system.parent_micrographs import (
    RAW_METADATA_EXTENSIONS,
    apply_micrograph_rename_to_basename,
    associated_file_allowed_for_micrographs,
    build_cross_parent_micrograph_rename_map,
    finish_incomplete_parent_links,
    is_raw_metadata_file,
    merge_parent_list_files,
    part_allowed_micrograph_stems,
    raw_file_allowed_for_micrographs,
    resolve_allowed_micrograph_stems_by_part,
)
from pyp.system.db_comm import (
    load_config_files,
    load_csp_results,
    load_spr_results,
    load_tomo_results,
    save_csp_results,
    save_micrograph_to_website,
    save_spr_results,
    save_spr_results_lean,
    save_tiltseries_to_website,
    save_refinement_to_website,
    save_reconstruction_to_website,
    save_tomo_results,
    save_tomo_results_lean,
)
from pyp.system.logging import get_verbose_level
from pyp.system.slurm_mpi import slurm_allocated_hosts
from pyp.system.set_up import prepare_frealign_dir
from pyp.system.singularity import (
    get_mpirun_command,
    get_pyp_configuration,
    standalone_mode,
    run_pyp,
    run_slurm,
    run_ssh,
)
from pyp.system.utils import get_imod_path, get_topaz_path, get_multirun_path, get_parameter_files_path, get_gpu_queue, parse_logger_level, relion_wants_gpu
from pyp.postprocess import warptools, missalign_tools
from pyp.utils import timer, symlink_relative, symlink_relative_pattern, cuda_info, symlink_force, ensure_real_directory
from pyp.postprocess.warptools import warptools_noise2map

from pyp.refine.tomo_avg import sub_tomo_avg as sub_tomo_avg
from pyp.refine.tomo_avg.sva_chain import (
    apply_sva_mra_class_selection,
    apply_sva_refine_class_selection,
    centering_output_signature,
    centering_volumes_path,
    force_sva_mode,
    link_mode0_parfile,
    resolve_sva_iteration,
    stage_sva_list_files,
    stage_sva_parent_3davg,
    sva_filter_map_name,
    write_split_sva_protocol,
)
from pyp.refine.tomo_avg.sva_protocol import volumes_filename
from pyp.system.set_up import prepare_3davg_dir

__author__ = "Alberto Bartesaghi"
__maintainer__ = "Alberto Bartesaghi"
__email__ = "alberto.bartesaghi@duke.edu"

from pyp.system.logging import logger

# set seed
random.seed(11)

def spr_swarm_check_error(parameters, name):
    if "extract_box" in parameters.keys() and parameters["extract_box"] > 0 and os.path.exists("{}.boxx".format(name)):

        p_in_stack = 0
        if "frealign" in parameters["extract_fmt"].lower() and os.path.exists(
            name + "_stack.mrc"
        ):
            p_in_stack = int(mrc.readHeaderFromFile(name + "_stack.mrc")["nz"])
        elif "relion" in parameters["extract_fmt"].lower() and os.path.exists(
            name + "_particles.mrcs"
        ):
            p_in_stack = int(mrc.readHeaderFromFile(name + "_particles.mrcs")["nz"])
        elif "eman" in parameters["extract_fmt"].lower() and os.path.exists(
            name + "_phase_flipped_stack.mrc"
        ):
            p_in_stack = int(
                mrc.readHeaderFromFile(name + "_phase_flipped_stack.mrc")["nz"]
            )

        boxx = np.loadtxt("{}.boxx".format(name), ndmin=2)
        box = boxx[
            np.logical_and(
                boxx[:, 4] == 1, boxx[:, 5] >= int(parameters["extract_cls"])
            )
        ]
        # box = boxx[ boxx[:,5] >= int(parameters['extract_cls']) ]
        p_in_box = box.shape[0]

        if p_in_stack != p_in_box:
            logger.error(
                "Number of particles does not match %s, stack = %d, box = %d" % (
                    name,
                    p_in_stack,
                    p_in_box,
                )
            )
            return True
    return False


def unique_symlink_name(basename: str, used: set) -> str:
    """Pick a symlink name that is not already used."""
    if basename not in used:
        return basename
    stem, suffix = os.path.splitext(basename)
    n = 1
    while True:
        candidate = f"{stem}_{n}{suffix}"
        if candidate not in used:
            return candidate
        n += 1


def unique_project_basename(basename: str, used: set) -> str:
    """Pick a destination basename, adding _N only on exact basename collisions."""
    return unique_symlink_name(basename, used)


def project_root_from_data_path_part(part: str, raw_path: Path) -> Path:
    part_path = Path(part.strip())
    if part_path.suffix == "":
        return part_path
    if raw_path.parent.name == "raw":
        return raw_path.parent.parent
    return raw_path.parent


def mapped_associated_basename(source_basename: str, stem_map: dict, used: set) -> str:
    """Map an associated-file basename using raw stem renames (e.g. foo -> foo_1)."""
    source_stem, source_suffix = os.path.splitext(source_basename)
    for src_stem, dest_stem in sorted(stem_map.items(), key=lambda x: -len(x[0])):
        if source_stem == src_stem or source_stem.startswith(src_stem + "_"):
            remainder = source_stem[len(src_stem):]
            return unique_symlink_name(dest_stem + remainder + source_suffix, used)
    return unique_symlink_name(source_basename, used)


# Import blocks that reuse the source results as-is: they link the source files
# and only publish the existing metadata instead of re-processing each item.
LIGHTWEIGHT_IMPORT_BLOCKS = (
    "sp-merge",
    "sp-merge-particles",
    "tomo-merge",
    "tomo-merge-particles",
)


def is_lightweight_import(parameters):
    # keyed on the block alone: these blocks only ever import, and the merge step
    # clears data_import before it re-submits failed items
    return (parameters.get("micromon_block") or "") in LIGHTWEIGHT_IMPORT_BLOCKS


def associated_data_folders(parameters):
    folders = ["mrc", "webp"]
    if is_lightweight_import(parameters):
        # the per-item metadata is all an import needs; "log" stays unlinked so
        # this block's swarm logs never write through into the source's logs
        folders.append("pkl")
    if parameters.get("data_retrieve"):
        folders.extend(["pkl", "box", "log", "csp", "mod"])
        if "movie_ali" in parameters and not parameters["movie_ali"]:
            folders.extend(["ali", "ctf"])
    return list(dict.fromkeys(folders))


def is_gain_file(path):
    return "Gain" in path


def mrc_webp_whole_folder_link(parameters):
    return (
        not parameters["data_import"]
        and parameters["micromon_block"] != "tomo-denoising-eval"
        and parameters["micromon_block"] != "tomo-picking-open"
        and parameters["micromon_block"] != "tomo-picking-closed"
        and parameters["micromon_block"] != "tomo-segmentation-closed"
        and parameters["micromon_block"] != "tomo-segmentation-open"
        and parameters["micromon_block"] != "tomo-particles-eval"
        and parameters["micromon_block"] != "tomo-picking"
        and parameters["micromon_block"] != "tomo-denoising-train"
    )


def mapped_list_stem(source_stem: str, stem_map: dict) -> str:
    """Map a micrograph/film stem using raw-file stem renames."""
    for src_stem, dest_stem in sorted(stem_map.items(), key=lambda x: -len(x[0])):
        if source_stem == src_stem or source_stem.startswith(src_stem + "_"):
            remainder = source_stem[len(src_stem):]
            return dest_stem + remainder
    return source_stem


def block_skips_parent_file_links(block):
    """Map operations and Helix toolbox read one upstream map and do not need the parent's files."""
    return (block or "") in (
        "sp-image-handler",
        "spr_tomo_image_handler",
        "sp-helix-toolbox",
        "spr_helix_toolbox",
    )


_STACK_HANDLER_BLOCKS = ("sp-stack-handler", "spr_tomo_stack_handler")


def job_skips_parent_file_links(micromon_block, parse_block=None):
    """Whether this job should skip linking raw/ and the other parent folders.

    Image-handler launch parses both Map operations and Stack operations as
    ``spr_tomo_image_handler``. Only Map operations skips those links.
    Stack operations links them the same way Class Selection does.
    """
    if (micromon_block or "") in _STACK_HANDLER_BLOCKS:
        return False
    if block_skips_parent_file_links(micromon_block):
        return True
    if not micromon_block and block_skips_parent_file_links(parse_block):
        return True
    return False


def parent_auxiliary_folders(parameters):
    block = parameters.get("micromon_block") or ""
    if (
        block.endswith("-postprocessing")
        or block.endswith("-masking")
        or block_skips_parent_file_links(block)
    ):
        return []
    return ["pkl", "csp", "sva"]


def list_project_folder_files(src_dir, folder):
    if folder == "sva":
        return sorted(
            str(path)
            for path in src_dir.glob("*.txt")
            if path.is_file() and not is_gain_file(str(path))
        )
    return sorted(
        str(path)
        for path in src_dir.iterdir()
        if path.is_file() and not is_gain_file(str(path))
    )


def link_project_auxiliary_folders(
    parts,
    folders,
    allowed_stems_by_part=None,
    micrograph_rename_by_parent=None,
):
    """Link pkl/, csp/, and sva/ from multiple project roots with unique names."""
    if not folders:
        return
    used_basenames = {
        folder: set(os.listdir(folder)) if os.path.exists(folder) else set()
        for folder in folders
    }
    for path_idx, part in enumerate(parts):
        if Path(part.strip()).suffix != "":
            continue
        project_root = Path(part.strip())
        allowed_stems = part_allowed_micrograph_stems(part, allowed_stems_by_part)
        parent_micrograph_map = (
            (micrograph_rename_by_parent or {}).get(str(Path(part.strip()).resolve()))
        )
        for folder in folders:
            src_dir = project_root / folder
            if not src_dir.is_dir():
                continue
            matched = list_project_folder_files(src_dir, folder)
            if allowed_stems is not None:
                matched = [
                    src for src in matched
                    if associated_file_allowed_for_micrographs(os.path.basename(src), allowed_stems)
                ]
            if not matched:
                continue
            dest_dir = os.path.join(os.getcwd(), folder)
            os.makedirs(dest_dir, exist_ok=True)
            logger.info(f"Linking {len(matched):,} files from {src_dir} to {folder}/")
            if path_idx == 0 and allowed_stems is None and not parent_micrograph_map:
                if folder == "sva":
                    pattern = str(src_dir / "*.txt")
                else:
                    pattern = str(src_dir / "*.*")
                symlink_relative_pattern(pattern, dest_dir, exclude_substring="Gain")
                used_basenames[folder] = set(os.listdir(dest_dir))
            else:
                for src in matched:
                    base = apply_micrograph_rename_to_basename(
                        os.path.basename(src), parent_micrograph_map,
                    )
                    dest_name = unique_project_basename(base, used_basenames[folder])
                    symlink_force(src, os.path.join(dest_dir, dest_name))
                    used_basenames[folder].add(dest_name)


def prepare_raw_for_multi_link(multi_source):
    """Ensure raw/ is a real directory when merging multiple project sources."""
    raw = Path("raw")
    if not multi_source:
        raw.mkdir(exist_ok=True)
        return
    if raw.is_symlink():
        raw.unlink()
    elif raw.is_dir():
        for entry in raw.iterdir():
            if entry.is_symlink() or entry.is_file():
                entry.unlink()
    raw.mkdir(exist_ok=True)


def link_raw_from_project_roots(
    parts,
    used_basenames,
    combined_stem_map,
    gain_stem_map=None,
    gain_list=None,
    source_stems_by_idx=None,
    allowed_stems_by_part=None,
    micrograph_rename_by_parent=None,
):
    """Link every file in each project raw/ folder with unique names."""
    raw_dest = Path(os.getcwd()) / "raw"
    raw_dest.mkdir(exist_ok=True)

    for path_idx, part in enumerate(parts):
        part = part.strip()
        if Path(part).suffix != "":
            continue
        src_dir = Path(part) / "raw"
        if not src_dir.is_dir():
            logger.warning(f"Skipping missing raw/ folder: {src_dir}")
            continue
        allowed_stems = part_allowed_micrograph_stems(part, allowed_stems_by_part)
        parent_micrograph_map = (
            (micrograph_rename_by_parent or {}).get(str(Path(part.strip()).resolve()))
        )
        files = sorted(
            p for p in src_dir.iterdir()
            if p.is_file() and not is_gain_file(p.name)
        )
        if allowed_stems is not None:
            if not allowed_stems:
                logger.warning(f"Skipping raw/ link for {src_dir}: no parent micrograph list")
                continue
            files = [
                p for p in files
                if raw_file_allowed_for_micrographs(p.name, allowed_stems)
                and not is_raw_metadata_file(p.name)
            ]
        if not files and allowed_stems is None:
            continue
        if files:
            logger.info(f"Linking {len(files):,} files from {src_dir} to raw/")
        raw_names = [p.name for p in files]
        if path_idx == 0 and allowed_stems is None and not parent_micrograph_map:
            before = set(os.listdir(raw_dest))
            symlink_relative_pattern(str(src_dir / "*.*"), str(raw_dest), exclude_substring="Gain")
            linked_names = [n for n in os.listdir(raw_dest) if n not in before] or raw_names
            if gain_stem_map is not None and gain_list:
                project_params.assign_gain_reference_for_raw_names(
                    linked_names, path_idx, gain_list, gain_stem_map,
                )
            if source_stems_by_idx is not None:
                project_params.record_source_stems_for_raw_names(
                    linked_names, path_idx, source_stems_by_idx,
                )
            used_basenames.clear()
            used_basenames.update(os.listdir(raw_dest))
        elif files:
            for src in files:
                base = apply_micrograph_rename_to_basename(src.name, parent_micrograph_map)
                dest_name = unique_project_basename(base, used_basenames)
                symlink_force(str(src), str(raw_dest / dest_name))
                used_basenames.add(dest_name)
                if gain_stem_map is not None and gain_list:
                    project_params.assign_gain_reference_for_raw_names([dest_name], path_idx, gain_list, gain_stem_map)
                if source_stems_by_idx is not None:
                    project_params.record_source_stems_for_raw_names(
                        [dest_name], path_idx, source_stems_by_idx,
                    )
                if allowed_stems is None:
                    link_raw_sibling_metadata(str(src), dest_name, raw_dest)
        if allowed_stems:
            link_parent_series_metadata(
                src_dir,
                raw_dest,
                allowed_stems,
                parent_micrograph_map,
                used_basenames,
            )


def link_raw_sibling_metadata(src_data_file, dest_name, raw_dest):
    """Link per-movie metadata siblings (.order, .rawtlt, .xml) next to a data file."""
    src_path = Path(src_data_file)
    dest_stem = Path(dest_name).stem
    for ext in RAW_METADATA_EXTENSIONS:
        src = src_path.parent / f"{src_path.stem}{ext}"
        if src.is_file():
            dest = raw_dest / f"{dest_stem}{ext}"
            symlink_force(str(src), str(dest))


def link_parent_series_metadata(
    src_dir,
    raw_dest,
    series_stems,
    parent_micrograph_map,
    used_basenames,
):
    """Link tilt-series metadata (.order, .rawtlt, .xml) once per series, not per tilt."""
    for series_stem in sorted(series_stems):
        renamed_stem = (parent_micrograph_map or {}).get(series_stem, series_stem)
        for ext in RAW_METADATA_EXTENSIONS:
            src = src_dir / f"{series_stem}{ext}"
            if not src.is_file():
                continue
            dest_name = unique_project_basename(f"{renamed_stem}{ext}", used_basenames)
            symlink_force(str(src), str(raw_dest / dest_name))
            used_basenames.add(dest_name)


def link_raw_from_recursive_glob_patterns(
    parts,
    parameters,
    used_basenames,
    combined_stem_map,
    gain_stem_map=None,
    gain_list=None,
    source_stems_by_idx=None,
):
    """Link raw/ files matched by recursive data_path globs (paths containing **)."""
    raw_dest = Path(os.getcwd()) / "raw"
    raw_dest.mkdir(exist_ok=True)
    for path_idx, part in enumerate(parts):
        part = part.strip()
        if not project_params.is_recursive_data_path_pattern(part):
            continue
        data_files = [
            src for src in project_params.iter_data_path_file_matches(part)
            if not is_gain_file(src)
        ]
        if not data_files:
            logger.warning(f"No files found matching recursive pattern: {part}")
            continue
        logger.info(f"Linking {len(data_files):,} file(s) from {part}")
        with tqdm(desc="Linking files", total=len(data_files), file=TQDMLogger()) as pbar:
            for src in sorted(data_files):
                base = os.path.basename(src)
                dest_name = mapped_associated_basename(base, combined_stem_map, used_basenames)
                symlink_relative(src, str(raw_dest / dest_name))
                used_basenames.add(dest_name)
                src_stem, _ = os.path.splitext(base)
                dest_stem, _ = os.path.splitext(dest_name)
                if src_stem != dest_stem:
                    combined_stem_map[src_stem] = dest_stem
                if gain_stem_map is not None and gain_list:
                    project_params.assign_gain_reference_for_raw_names(
                        [dest_name], path_idx, gain_list, gain_stem_map,
                    )
                if source_stems_by_idx is not None:
                    project_params.record_source_stems_for_raw_names(
                        [dest_name], path_idx, source_stems_by_idx,
                    )
                link_raw_sibling_metadata(src, dest_name, raw_dest)
                pbar.update(1)


def link_raw_from_glob_specs(
    parts,
    raw_path_specs,
    parameters,
    used_basenames,
    combined_stem_map,
    gain_stem_map=None,
    gain_list=None,
    source_stems_by_idx=None,
):
    """Link raw/ files matched by explicit glob path specs (data_path mode)."""
    raw_dest = os.path.join(os.getcwd(), "raw")
    for path_idx, raw_path in enumerate(raw_path_specs):
        part = parts[path_idx]
        if Path(part.strip()).suffix == "":
            continue
        if project_params.is_recursive_data_path_pattern(part):
            continue
        raw_path_suffix = raw_path.suffix if raw_path.suffix != "" else Path(raw_path).name.split("*")[-1]
        raw_path_suffix_separator = "." if "." in raw_path_suffix else ""
        for ext in [
            raw_path.name,
            raw_path.name.replace(raw_path_suffix, raw_path_suffix_separator + "order"),
            raw_path.name.replace(raw_path_suffix, raw_path_suffix_separator + "rawtlt"),
            raw_path.name.replace(raw_path_suffix, raw_path_suffix_separator + "xml"),
        ]:
            pattern = os.path.join(raw_path.parent, ext)
            matched = [f for f in glob.glob(pattern) if not is_gain_file(f)]
            if not matched:
                continue
            logger.info(f"Linking {len(matched):,} files from {raw_path.parent}/{Path(ext).name})")
            if path_idx == 0:
                before = set(os.listdir(raw_dest))
                symlink_relative_pattern(pattern, raw_dest, exclude_substring="Gain")
                if ext == raw_path.name:
                    linked_names = [
                        os.path.basename(src)
                        for src in matched
                    ]
                    new_names = set(os.listdir(raw_dest)) - before
                    names_to_tag = list(new_names) if new_names else linked_names
                    if gain_stem_map is not None and gain_list:
                        project_params.assign_gain_reference_for_raw_names(
                            names_to_tag, path_idx, gain_list, gain_stem_map,
                        )
                    if source_stems_by_idx is not None:
                        project_params.record_source_stems_for_raw_names(
                            names_to_tag, path_idx, source_stems_by_idx,
                        )
            else:
                for src in sorted(matched):
                    base = os.path.basename(src)
                    dest_name = mapped_associated_basename(base, combined_stem_map, used_basenames)
                    symlink_relative(src, os.path.join(raw_dest, dest_name))
                    used_basenames.add(dest_name)
                    if ext == raw_path.name and gain_stem_map is not None and gain_list:
                        project_params.assign_gain_reference_for_raw_names([dest_name], path_idx, gain_list, gain_stem_map)
                    if ext == raw_path.name and source_stems_by_idx is not None:
                        project_params.record_source_stems_for_raw_names(
                            [dest_name], path_idx, source_stems_by_idx,
                        )
                    if ext == raw_path.name:
                        src_stem, _ = os.path.splitext(base)
                        dest_stem, _ = os.path.splitext(dest_name)
                        if src_stem != dest_stem:
                            combined_stem_map[src_stem] = dest_stem
            if parameters.get("data_mode") == "spr":
                break
        if path_idx == 0:
            used_basenames.clear()
            used_basenames.update(os.listdir(raw_dest))


def link_multi_project_files(
    parts,
    parameters,
    raw_path_specs=None,
    extra_folders=None,
    allowed_micrograph_stems_by_part=None,
    micrograph_rename_by_parent=None,
):
    """Link raw/ and associated folders from multiple sources with unique file names."""
    multi_source = len(parts) > 1
    prepare_raw_for_multi_link(multi_source)
    raw_dest = os.path.join(os.getcwd(), "raw")
    if raw_path_specs is None:
        raw_path_specs = [
            Path(os.path.join(part, "raw", "*.*")) if Path(part.strip()).suffix == "" else Path(part)
            for part in parts
        ]
    auxiliary_folders = list(dict.fromkeys(extra_folders or []))
    associated_folders = [
        folder
        for folder in dict.fromkeys(associated_data_folders(parameters))
        if folder not in auxiliary_folders
    ]
    used_raw_basenames = set(os.listdir(raw_dest)) if os.path.isdir(raw_dest) else set()
    used_associated_basenames = {
        folder: set(os.listdir(folder)) if os.path.exists(folder) else set()
        for folder in associated_folders
    }
    combined_stem_map = {}
    gain_stem_map = {}
    source_stems_by_idx = {}
    gain_list = (
        project_params.gain_reference_list_for_data_paths(parameters)
        if parameters.get("gain_reference")
        else []
    )

    link_raw_from_recursive_glob_patterns(
        parts, parameters, used_raw_basenames, combined_stem_map,
        gain_stem_map, gain_list, source_stems_by_idx,
    )
    link_raw_from_project_roots(
        parts, used_raw_basenames, combined_stem_map,
        gain_stem_map, gain_list, source_stems_by_idx,
        allowed_stems_by_part=allowed_micrograph_stems_by_part,
        micrograph_rename_by_parent=micrograph_rename_by_parent,
    )
    link_raw_from_glob_specs(
        parts, raw_path_specs, parameters, used_raw_basenames, combined_stem_map,
        gain_stem_map, gain_list, source_stems_by_idx,
    )

    for path_idx, part in enumerate(parts):
        part = part.strip()
        if Path(part).suffix != "":
            raw_path = raw_path_specs[path_idx]
            if raw_path.parent.name != "raw":
                continue
            project_root = project_root_from_data_path_part(part, raw_path)
        else:
            project_root = Path(part)
        allowed_stems = part_allowed_micrograph_stems(part, allowed_micrograph_stems_by_part)
        parent_micrograph_map = (
            (micrograph_rename_by_parent or {}).get(str(Path(part.strip()).resolve()))
        )
        for folder in associated_folders:
            src_dir = project_root / folder
            if not src_dir.is_dir():
                continue
            dest_dir = os.path.join(os.getcwd(), folder)
            os.makedirs(dest_dir, exist_ok=True)
            matched = sorted(
                str(path)
                for path in src_dir.iterdir()
                if path.is_file() and not is_gain_file(str(path))
            )
            if allowed_stems is not None:
                matched = [
                    src for src in matched
                    if associated_file_allowed_for_micrographs(os.path.basename(src), allowed_stems)
                ]
            if not matched:
                continue
            logger.info(f"Linking {len(matched):,} files from {src_dir} to {folder}/")
            if path_idx == 0 and allowed_stems is None and not parent_micrograph_map:
                symlink_relative_pattern(str(src_dir / "*.*"), dest_dir, exclude_substring="Gain")
                used_associated_basenames[folder] = set(os.listdir(dest_dir))
            else:
                for src in matched:
                    base = apply_micrograph_rename_to_basename(
                        os.path.basename(src), parent_micrograph_map,
                    )
                    dest_name = unique_project_basename(
                        base, used_associated_basenames[folder],
                    )
                    symlink_force(src, os.path.join(dest_dir, dest_name))
                    used_associated_basenames[folder].add(dest_name)

    link_project_auxiliary_folders(
        parts,
        auxiliary_folders,
        allowed_stems_by_part=allowed_micrograph_stems_by_part,
        micrograph_rename_by_parent=micrograph_rename_by_parent,
    )

    for name in os.listdir(raw_dest):
        if is_gain_file(name):
            os.unlink(os.path.join(raw_dest, name))
    for folder in associated_folders + auxiliary_folders:
        dest_dir = os.path.join(os.getcwd(), folder)
        if os.path.isdir(dest_dir):
            for name in os.listdir(dest_dir):
                if is_gain_file(name):
                    os.unlink(os.path.join(dest_dir, name))

    if parameters.get("gain_reference") and parameters.get("data_set"):
        # rebuild the authoritative per-micrograph gain map from the freshly
        # created raw/ symlinks (merging in the link-time assignments). For a
        # multi-source project, a micrograph from a source without a gain
        # reference simply gets no entry and is not gain-corrected.
        project_params.sync_gain_reference_map(
            parameters, extra_mapping=gain_stem_map or None,
        )

    return combined_stem_map


def link_from_data_parents(data_parent_parts, parameters):
    """Link raw/ and associated folders from one or more parent project directories."""
    logger.info(f"Linking data from {len(data_parent_parts):,} parent project(s)")
    allowed_micrograph_stems_by_part = resolve_allowed_micrograph_stems_by_part(
        data_parent_parts, parameters,
    )
    micrograph_rename_by_parent = None
    if len(data_parent_parts) > 1:
        micrograph_rename_by_parent = build_cross_parent_micrograph_rename_map(
            data_parent_parts,
        )
    if allowed_micrograph_stems_by_part and any(allowed_micrograph_stems_by_part.values()):
        total_stems = sum(len(stems) for stems in allowed_micrograph_stems_by_part.values())
        logger.info(
            f"Restricting parent links to {total_stems:,} micrograph(s)/tilt-series from .micrographs"
        )
    else:
        allowed_micrograph_stems_by_part = None
    stem_map = link_multi_project_files(
        data_parent_parts,
        parameters,
        extra_folders=parent_auxiliary_folders(parameters),
        allowed_micrograph_stems_by_part=allowed_micrograph_stems_by_part,
        micrograph_rename_by_parent=micrograph_rename_by_parent,
    )
    project_params.sync_gain_reference_map(parameters, source_roots=data_parent_parts)
    if stem_map:
        project_params.remap_gain_reference_map(parameters["data_set"], stem_map)
        project_params.remap_gain_source_stems(parameters["data_set"], stem_map)
    os.makedirs("log", exist_ok=True)
    return stem_map, micrograph_rename_by_parent


def create_links_to_files_spr(files,parameters):

    [ symlink_relative(file, os.path.join("raw", os.path.basename(file))) for file in files ]


def create_links_to_files(files,parameters):

    # check for duplicates
    for file in files:
        if os.path.exists("raw/" + os.path.basename(file)):
            time_stamp = time.strftime(
                "%Y%m%d_%H%M", time.gmtime(os.path.getmtime(file))
            )
            target = (
                os.path.splitext(os.path.basename(file))[0]
                + "_"
                + time_stamp
                + os.path.splitext(os.path.basename(file))[1]
            )
        else:
            target = os.path.basename(file)
        symlink_relative(file, os.path.join("raw", target))

        # copy all necessary metadata as well
        name = Path(target).stem
        mfiles = dict()
        mfiles["raw"] = ".xml .rawtlt .order"
        if "data_retrieve" in parameters.keys() and parameters["data_retrieve"]:
            if "movie_ali" in parameters and not parameters["movie_ali"]:
                mfiles["ali"] = ".xf .tlt .fid.txt _tiltalignScript.txt"
                mfiles["ctf"] = ".def .param .ctf _CTFprof.txt _avgrot.txt"
            mfiles["box"] = ".box .boxx"
            mfiles["log"] = "_RAPTOR.log"
            mfiles["csp"] = "_boxes3d.txt"
            mfiles["mod"] = ".spk _xray.mod _gold3d.mod _boxes.mod"
        # mfiles["tomo"] = ".rec _bin.ali _bin.mrc"
        for d in mfiles.keys():
            if not os.path.exists(d):
                os.mkdir(d)
            for f in mfiles[d].split():
                if d == "raw":
                    source = os.path.join(
                        Path(file).parents[0],
                        name + f,
                    )
                else:
                    source = os.path.join(
                        Path(file).parents[0],
                        d,
                        name + f,
                    )
                destination = d + "/" + name + f
                if os.path.isfile(source) and not os.path.exists(destination):
                    logger.debug("Retrieving " + source)
                    shutil.copy2(source, destination)

            # separately transfer .xml, .order and .rawtlt files when using movies
            for ext in mfiles["raw"].split():
                if len(glob.glob(f"raw/*{ext}")) == 0:
                    sources = glob.glob(f"{os.path.join(Path(file).parents[0],'*'+ext)}")
                    for source in sources:
                        destination = "raw/" + Path(source).name
                        if os.path.isfile(source) and not os.path.exists(destination):
                            shutil.copy2(source, destination)

def check_and_update_parameters(parent_parameters, parameters_existing):
    """Check consistency between current block and parent block parameters and reset force flags 

    Args:
        parent_parameters (_type_): current block parameters
        parameters_existing (_type_): upstream block parameters

    Returns:
        _type_: _description_
    """
    # detect errors
    if parent_parameters["data_import"]:
        if parent_parameters["micromon_block"] == "sp-import" and parameters_existing["data_mode"] != "spr":
            raise Exception(f"Cannot import tomography project as single-particle project")
        elif parent_parameters["micromon_block"] == "tomo-import" and parameters_existing["data_mode"] != "tomo":
            raise Exception(f"Cannot import single-particle project as tomography project")

    # if importing an spr session, reset all the "force" flags
    if parent_parameters["micromon_block"] == "sp-session":
        if parent_parameters["data_mode"] != "spr":
            raise Exception(f"Cannot import tomography session as single-particle session")
        parameters_existing['movie_force'] = parameters_existing['ctf_force'] = parameters_existing['detect_force'] = False

    # if importing a tomo session, reset all the "force" flags
    if parent_parameters["micromon_block"] == "tomo-session":
        if parent_parameters["data_mode"] != "tomo":
            raise Exception(f"Cannot import single-particle session as tomography session")
        parameters_existing['movie_force'] = parameters_existing['ctf_force'] = parameters_existing['tomo_ali_force'] = parameters_existing['tomo_rec_force'] = parameters_existing['detect_force'] = parameters_existing['tomo_vir_force'] = False

    return parameters_existing


def resolve_data_mode(parameters_existing, parent_parameters=None):
    """Resolve data_mode from saved parameters, CLI args, or upstream blocks."""
    sources = []
    if isinstance(parameters_existing, dict):
        sources.append(parameters_existing)
    if isinstance(parent_parameters, dict):
        sources.append(parent_parameters)

    for src in sources:
        mode = src.get("data_mode")
        if mode:
            return mode

    data_parent = None
    for src in sources:
        data_parent = src.get("data_parent")
        if data_parent:
            break
    if data_parent:
        parent_params = project_params.load_parameters(
            project_params.primary_data_parent(data_parent)
        )
        if parent_params and parent_params != 0 and parent_params.get("data_mode"):
            return parent_params["data_mode"]

    for src in sources:
        block_id = src.get("micromon_block", "")
        if block_id and block_id.startswith("tomo-"):
            return "tomo"

    return "spr"


def load_tomo_worker_parameters(block):
    """Use the launcher's TOMO snapshot; keep explicit CLI and SPA parsing."""
    if len(sys.argv) > 1:
        return parse_arguments(block)
    parameters = project_params.load_parameters()
    if parameters and resolve_data_mode(parameters) == "tomo":
        return parameters
    return parse_arguments(block)


def parse_arguments(block):

    # detect and reset failed runs
    # Map operations never fills raw/, so an empty raw/ plus a saved config is a normal re-run.
    if (
        not block_skips_parent_file_links(block)
        and len(glob.glob("raw/*")) == 0
        and os.path.exists(".pyp_config.toml")
    ):
        logger.warning("Re-starting failed run")
        os.remove(".pyp_config.toml")
        
    # read params from a params file instead of the CLI, if needed
    params_file_path = get_params_file_path()
    if params_file_path is not None:

        parameters_existing = project_params.load_parameters()
        config = ParamsConfig.from_file()
        parameters = parent_parameters = parse_params_from_file(config, params_file_path)

        # parse -csp_no_stacks option separately since this one is hardcoded in the csp command
        dummy_parser = argparse.ArgumentParser(add_help=False)
        dummy_parser.add_argument("-csp_no_stacks", "--csp_no_stacks",action="store_true",default=False)
        args, unknown = dummy_parser.parse_known_args()
        dummy_parameters = vars(args)
        parameters['csp_no_stacks'] = parent_parameters['csp_no_stacks'] = dummy_parameters['csp_no_stacks']

        # keep track of iteration number since website doesn't know about this parameter
        if parameters_existing and "refine_iter" in parameters_existing:
            parameters["refine_iter"] = parameters_existing.get("refine_iter")
            
        # handle data import case separately
        if parameters.get("data_parent"):
            data_parent = project_params.primary_data_parent(parameters.get("data_parent"))
            if os.path.exists(data_parent) and parameters_existing == 0:
                parameters_existing = project_params.load_parameters(data_parent)

            if parameters.get("data_import"):
                if not isinstance(parameters_existing, dict):
                    raise Exception(
                        f"Cannot import from {data_parent}: .pyp_config.toml was not found"
                    )
                stream_compress = parameters_existing.get("stream_compress")
                if stream_compress and stream_compress != "none" and parameters_existing.get("data_path"):
                    data_path = Path(project_params.resolve_data_path(parameters_existing["data_path"]))
                    if parameters_existing.get('movie_pattern'):
                        parameters_existing['movie_pattern'] = parameters_existing['movie_pattern'].replace( data_path.suffix, '.' + stream_compress )
                    parameters_existing['data_path'] = os.path.join( data_parent, "raw", '*.' + stream_compress )
                parameters_existing = check_and_update_parameters(parameters, parameters_existing)
                
                parameters_existing["data_parent"] = parameters.get("data_parent") or data_parent
                if "data_import" in parameters:
                    parameters_existing["data_import"] = parameters["data_import"]
                if "micromon_block" in parameters:
                    parameters_existing["micromon_block"] = parameters["micromon_block"]

                parameters = project_params.parse_parameters(parameters_existing, block, parameters_existing["data_mode"] ) 

                if parameters.get('micromon_block') == "tomo-import-pure":
                    parameters = project_params.inherit_from_parent(parameters_existing, params_file_path )

                # An import runs with its own block's Resources, not those of the session or
                # block it imports from: the source's values may break this site's per-job
                # limits, and the import's form is where they are set (defaults when left alone).
                else:
                    for k in parameters_existing.keys():
                        if k.startswith("slurm_") and k in parent_parameters:
                            parameters[k] = parent_parameters[k]

            elif parameters_existing and 'micromon_block' in parameters_existing and parameters_existing['micromon_block'].endswith("-session"):
                parameters = project_params.inherit_from_parent(parameters_existing, params_file_path )
                parameters['csp_no_stacks'] = dummy_parameters['csp_no_stacks']
                parameters["refine_iter"] = 2
                if parameters.get("micromon_block") == "tomo-fine-refinement":
                    for k in parent_parameters.keys():
                        if k.startswith("clean_"):
                            parameters[k] = parent_parameters[k]
            elif isinstance(parameters_existing, dict) and not parameters.get('scope_pixel'):
                for k in parameters_existing.keys():
                    if k not in parameters.keys() or not parameters.get(k) and ( k.startswith("scope_") or k.startswith("gain_") or k.startswith("data_") ):
                        parameters[k] = parameters_existing[k]

            if parameters_existing:
                if "data_set" in parameters_existing:
                    parent_dataset = parameters_existing.get("data_set")
            else:
                parent_dataset = parameters["data_set"]
            
            if parameters_existing:
                # transfer hidden parameters

                if "data_mode" in parameters_existing:
                    parameters["data_mode"] = parameters_existing["data_mode"]
                if "extract_cls" in parameters_existing:
                    parameters["extract_cls"] = parameters_existing["extract_cls"]
                
                if "movie_force" in parameters_existing:
                    parameters["movie_force"] = parameters_existing.get("movie_force")
                if "detect_force" in parameters_existing:
                    parameters["detect_force"] = parameters_existing.get("detect_force")
                if "ctf_force" in parameters_existing:
                    parameters["ctf_force"] = parameters_existing.get("ctf_force")
                if "tomo_ali_force" in parameters_existing:
                    parameters["tomo_ali_force"] = parameters_existing.get("tomo_ali_force")
                if "tomo_rec_force" in parameters_existing:
                    parameters["tomo_rec_force"] = parameters_existing.get("tomo_rec_force") 
                if "tomo_mem_force" in parameters_existing:
                    parameters["tomo_mem_force"] = parameters_existing.get("tomo_mem_force") 
                if "tomo_denoise_force" in parameters_existing:
                    parameters["tomo_denoise_force"] = parameters_existing.get("tomo_denoise_force") 
                if "tomo_vir_force" in parameters_existing:
                    parameters["tomo_vir_force"] = parameters_existing.get("tomo_vir_force")
                if "tomo_srf_force" in parameters_existing:
                    parameters["tomo_srf_force"] = parameters_existing.get("tomo_srf_force")

        else:
            
            parent_dataset = parameters.get("data_set")

        # always set dataset and refinement name based on current folder name
        parameters["data_set"] = parameters["refine_dataset"] = os.path.split(os.getcwd())[1]

        # make sure we are not missing any parent parameters
        for i in parent_parameters:
            if i not in parameters:
                parameters[i] = parent_parameters[i]
        parameters["data_mode"] = resolve_data_mode(parameters, parent_parameters)
    else:

        # load existing parameters or from data_parent
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("-data_parent", "--data_parent")
        parser.add_argument("-data_mode", "--data_mode")
        parser.add_argument("-data_import", "--data_import",action="store_true",default=False)
        parser.add_argument("-csp_no_stacks", "--csp_no_stacks",action="store_true",default=False)
        parser.add_argument("-micromon_block", "--micromon_block")
        args, unknown = parser.parse_known_args()
        parent_parameters = vars(args)

        # check if parent project is valid
        data_parent_parts = project_params.resolve_path_list(parent_parameters.get("data_parent"))
        valid_parent = len(data_parent_parts) > 0 and all(os.path.exists(p) for p in data_parent_parts)
        need_new_project = len(glob.glob("raw/*")) == 0 or project_params.load_parameters() == 0 or parent_parameters["data_import"] or "postproc" in os.environ
        if valid_parent and need_new_project:
            # copy parameter file from parent
            parameters_existing = project_params.load_parameters(data_parent_parts[0])
            # reset these parameters
            if parameters_existing:

                # read specification file
                specifications = toml.load("/opt/pyp/config/pyp_config.toml")

                # figure out which parameters need to be reset to their default values
                for t in specifications["tabs"].keys():
                    if not t.startswith("_"):
                        for p, specs in specifications["tabs"][t].items():
                            # skip tab metadata (_name/_description/_hidden) and non-parameter entries
                            if p.startswith("_") or not isinstance(specs, dict):
                                continue
                            if "copyToNewBlock" in specs and not specs["copyToNewBlock"]:
                                if "default" in specs:
                                    parameters_existing[f"{t}_{p}"] = specs["default"]
                                elif f"{t}_{p}" in parameters_existing:
                                    del parameters_existing[f"{t}_{p}"]

                parameters_existing = check_and_update_parameters(parent_parameters, parameters_existing)

        else:
            parameters_existing = project_params.load_parameters()

        # parse parameters
        try:
            resolved_data_mode = resolve_data_mode(
                parameters_existing if parameters_existing != 0 else None,
                parent_parameters if parent_parameters != 0 else None,
            )
            parameters = project_params.parse_parameters(
                parameters_existing, block, resolved_data_mode
            )
            parameters["data_mode"] = resolved_data_mode
        except:
            if block in ("tomo_initial_refine_relion", "relion_refine", "tomo_mcore_refine", "mcore_refine"):
                # Worker parsing failures must not fall through to a success message.
                raise
            type, value, traceback = sys.exc_info()
            if type == SystemExit:
                # argparse throws this error when user input is incorrect
                # it's safe to ignore these errors
                pass
            else:
                # but show other kinds of exceptions, those are usually bugs
                sys.__excepthook__(type, value, traceback)
            return 0

        # default to current directory if not provided
        parent_dataset = parameters["data_set"]

    parameters["data_mode"] = resolve_data_mode(parameters, parent_parameters)

    data_parent_input = project_params.data_parent_parameter(parameters, parent_parameters)
    if data_parent_input is not None:
        parameters["data_parent"] = data_parent_input

    if parameters["data_set"] == None or parent_parameters["data_parent"] is not None:
        parameters["data_set"] = parameters["refine_dataset"] = os.path.split(os.getcwd())[1]
        # rename .micrographs and .films files, if project was copied
        if parent_dataset and os.path.exists( parent_dataset + ".micrographs"):
            shutil.move( parent_dataset + ".micrographs", parameters["data_set"] + ".micrographs")
        if parent_dataset and os.path.exists( parent_dataset + ".films"):
            shutil.move( parent_dataset + ".films", parameters["data_set"] + ".films")

    # set slurm queues to default values if not provided
    if "slurm_queue" not in parameters.keys():
        parameters["slurm_queue"] = None

    if "slurm_queue_gpu" not in parameters.keys():
        parameters["slurm_queue_gpu"] = None

    if "slurm_merge_queue" not in parameters.keys():
        parameters["slurm_merge_queue"] = None

    # deal with the case of bnd defaulting to box
    if (
        "extract_bnd" in parameters.keys() and isinstance(parameters["extract_bnd"], dict)
        and "ref" in parameters["extract_bnd"].keys()
    ):
        parameters["extract_bnd"] = parameters["extract_box"]

    # in tomo mode, check if virion radius != 0 when doing virion detection 
    if ( parameters["data_mode"] == "tomo" and "tomo_vir_method" in parameters and parameters["tomo_vir_method"] != "none" and ( "tomo_vir_rad" not in parameters or "tomo_vir_rad" in parameters and parameters["tomo_vir_rad"] == 0)):
        raise Exception("Must specify non-zero virion radius (-tomo_vir_rad)")

    # initialize if no images are present
    data_parent_parts = project_params.resolve_path_list(
        project_params.data_parent_parameter(parameters, parent_parameters),
    )
    raw_is_parent_symlink = os.path.islink("raw")
    dataset_name = os.path.split(os.getcwd())[-1]
    need_parent_data_link = (
        len(data_parent_parts) > 0
        and parameters.get("data_parent") not in (None, ".")
        and '-preprocessing' not in parameters["micromon_block"]
        and not job_skips_parent_file_links(parameters.get("micromon_block"), block)
        and (
            len(glob.glob("raw/*")) == 0
            or (len(data_parent_parts) > 1 and raw_is_parent_symlink)
            or (
                len(data_parent_parts) > 1
                and not os.path.isfile(dataset_name + ".micrographs")
            )
            or (
                len(data_parent_parts) > 1
                and parameters.get("data_mode") == "tomo"
                and "import" in parameters.get("micromon_block", "")
            )
        )
    )
    if block != "export_session" and "pypgain" not in os.environ:
        if need_parent_data_link:
            stem_map, micrograph_rename_by_parent = link_from_data_parents(
                data_parent_parts, parameters,
            )

            # link micrographs and films
            dataset = os.path.split(os.getcwd())[-1]
            extensions = [".micrographs", ".films"]

            # check if using new .micrographs file
            reinitialize = False
            micrographs = dataset + extensions[0]
            using_all_parent_micrographs = False
            if len(data_parent_parts) > 1:
                merge_parent_list_files(
                    data_parent_parts,
                    dataset,
                    micrograph_rename_by_parent,
                )
                project_params.merge_parent_gain_reference_maps(
                    data_parent_parts, dataset, stem_map, parameters,
                )
                if parameters.get("data_mode") == "tomo":
                    project_params.merge_parent_movie_parameters(
                        data_parent_parts, dataset, stem_map,
                    )
                using_all_parent_micrographs = os.path.isfile(micrographs)
                if using_all_parent_micrographs and not os.path.exists(dataset + extensions[1]):
                    shutil.copy2(micrographs, dataset + extensions[1])
            elif os.path.exists(micrographs):
                shutil.copy2(micrographs, dataset + extensions[1])
                reinitialize = True
            else:
                for e in extensions:
                    if parent_dataset:
                        for parent_root in data_parent_parts:
                            parent_params = project_params.load_parameters(parent_root)
                            parent_name = (
                                (parent_params.get("data_set") if parent_params else None)
                                or parent_dataset
                            )
                            source = os.path.join(parent_root, parent_name + e)
                            target = dataset + e
                            if not os.path.exists(target) and os.path.exists(source):
                                symlink_relative(source, target)
                                using_all_parent_micrographs = True
                                break

            # copy configuration files
            files = [".pyp_config.toml"]
            for f in files:
                if os.path.exists(f):
                    shutil.copy2(os.path.join(data_parent_parts[0], f), f)

            # use default par file from block upstream if none specified
            if os.path.exists(micrographs) and (
                (
                not "refine_parfile" in parameters.keys()
                or parameters["refine_parfile"] is None
                or project_params.resolve_path(parameters["refine_parfile"]) == "auto"
                or not Path(
                    project_params.resolve_path(parameters["refine_parfile"])
                ).exists) and (
                not "refine_parfile_tomo" in parameters.keys()
                or parameters["refine_parfile_tomo"] is None
                or project_params.resolve_path(parameters["refine_parfile_tomo"]) == "auto"
                or not Path(
                    project_params.resolve_path(parameters["refine_parfile_tomo"])
                ).exists )
                or reinitialize
            ):
                # if not using all micrographs, we need to generate new .par file
                if not using_all_parent_micrographs and not os.path.islink(parameters["data_set"] + ".micrographs"):
                    os.mkdir("frealign")
                    spr_merge(parameters, check_for_missing_files=False)
                    reference_par_file = os.path.join(
                        os.getcwd(), "frealign", "maps", parameters["data_set"] + "_r01_02.par.bz2"
                    )
                    logger.warning("Generated new parameter file " + reference_par_file)
                    reference_par_file = 'none'
                    reference_model_file = 'none'
                    mask_file = 'none'
                # else, we can use existing .par file from parent
                else:
                    parent_project_name = Path(data_parent_parts[0]).name
                    reference_par_file = os.path.join(
                        project_params.primary_data_parent(parent_parameters["data_parent"]),
                        "frealign", "maps",
                        parent_project_name + "_r01_02.par.bz2",
                    )
                    # find out what is the most recent parameter file
                    potential_file_patterns = ["*_r01_??.bz2", "*_r01_??", "*_r01_clean.bz2", "*_r01_??_clean.bz2"]
                    potential_parameter_files = [Path(project_params.primary_data_parent(parent_parameters["data_parent"]), "frealign", "maps").glob(pattern) for pattern in potential_file_patterns]
                    potential_parameter_files = [str(file) for files in potential_parameter_files for file in files]
                    reference_par_file = sorted(potential_parameter_files)

                    if len(reference_par_file) > 0:
                        reference_par_file = reference_par_file[-1]
                        reference_model_file = reference_par_file.replace(".bz2","") + ".mrc"
                    elif parameters["data_mode"] == "tomo":
                        reference_par_file = sorted(glob.glob( os.path.join(project_params.primary_data_parent(parent_parameters["data_parent"]),"frealign","tomo-*_volumes.txt") ))
                        if len(reference_par_file) > 0:
                            reference_par_file = reference_par_file[-1]
                        else:
                            reference_par_file = ""
                        reference_model_file = ""
                    else:
                        reference_par_file = ""
                        reference_model_file = ""

                    mask_file = 'none'
                    if "refine_maskth" in parameters and parameters["refine_maskth"] is not None:
                        mask_path: str = project_params.resolve_path(parameters["refine_maskth"])
                        mask_file = project_params.get_mask_from_projects() if mask_path == 'auto' else mask_path

                if os.path.exists(reference_par_file):
                    if parameters["data_mode"] == "tomo":
                        parameters["refine_parfile_tomo"] = reference_par_file
                    else:
                        parameters["refine_parfile"] = reference_par_file
                    if block != "spr_tomo_post_process":
                        logger.info("Using parameter file " + reference_par_file)
                if os.path.exists(reference_model_file):
                    parameters["refine_model"] = reference_model_file
                    if block != "spr_tomo_post_process":
                        logger.info("Using initial model " + reference_model_file)
                if os.path.exists(mask_file):
                    parameters["refine_maskth"] = mask_file
                    if block != "spr_tomo_post_process":
                        logger.info("Using shape mask " + mask_file)

        elif len(data_parent_parts) > 1:
            dataset = os.path.split(os.getcwd())[-1]
            merge_parent_list_files(
                data_parent_parts,
                dataset,
                build_cross_parent_micrograph_rename_map(data_parent_parts),
            )
            micrographs = dataset + ".micrographs"
            if os.path.isfile(micrographs) and not os.path.exists(dataset + ".films"):
                shutil.copy2(micrographs, dataset + ".films")

        elif (
            len(glob.glob("raw/*")) == 0
            and parameters.get("data_path") is not None
            and not job_skips_parent_file_links(parameters.get("micromon_block"), block)
        ):

            # try to get parameters from autoprocessing daemon
            primary_path = project_params.primary_data_path(parameters["data_path"])
            if primary_path and '/raw' in primary_path:
                remote_project_path = os.path.split(primary_path)[0].replace("/raw", "")
            else:
                remote_project_path = primary_path

            logger.info(
                "Attempting to load existing parameters and metadata from: %s" % remote_project_path
            )

            if "data_retrieve" in parameters.keys() and parameters["data_retrieve"]:

                logger.info(
                    "Attempting to load parameter file from %s", remote_project_path
                )

                existing_parameters = project_params.load_parameters(remote_project_path)

                # use existing parameters
                if existing_parameters != 0:
                    for key in existing_parameters.keys():
                        if (
                            not "data_path" in key
                            and not "data_set" in key
                            and not "queue" in key
                        ):
                            parameters[key] = existing_parameters[key]

            # create and populate raw directory if data_path provided
            if not os.path.exists("raw"):
                os.mkdir("raw")

            files = []
            for part in project_params.resolve_path_list(parameters["data_path"]):
                files.extend(project_params.iter_data_path_file_matches(part))

            # remove gain reference from list
            files = [file for file in files if not is_gain_file(file)]

            logger.info(f"{', '.join(project_params.resolve_path_list(parameters['data_path']))} found {len(files):,} file(s) to link into raw/ folder")

            data_path_parts = project_params.resolve_path_list(parameters["data_path"])
            stem_map = link_multi_project_files(
                data_path_parts,
                parameters,
                extra_folders=parent_auxiliary_folders(parameters)
                if any(Path(part).suffix == "" for part in data_path_parts)
                else [],
            )
            project_params.sync_gain_reference_map(parameters, source_roots=data_path_parts)
            if stem_map:
                project_params.remap_gain_reference_map(parameters["data_set"], stem_map)
                project_params.remap_gain_source_stems(parameters["data_set"], stem_map)

            ctffile = "ctf/" + os.path.splitext(os.path.basename(files[0]))[0] + ".ctf"
            if os.path.isfile(ctffile):
                ctf = np.loadtxt(ctffile)
                if (
                    parameters["scope_pixel"] == "0"
                    or "auto" in str(parameters["scope_pixel"]).lower()
                ):
                    parameters["scope_pixel"] = str(ctf[9])
                if (
                    parameters["scope_voltage"] == "0"
                    or "auto" in str(parameters["scope_voltage"]).lower()
                ):
                    parameters["scope_voltage"] = str(ctf[10])
                if (
                    parameters["scope_mag"] == "0"
                    or "auto" in str(parameters["scope_mag"]).lower()
                ):
                    parameters["scope_mag"] = str(ctf[11])

        # raw/ already has links, so the bulk initializer did not run. Sync the
        # subset lists and create only symlink names that are still missing.
        if (
            not need_parent_data_link
            and parameters.get("data_parent") not in (None, ".")
            and "-preprocessing" not in (parameters.get("micromon_block") or "")
            and not job_skips_parent_file_links(parameters.get("micromon_block"), block)
        ):
            block_id = parameters.get("micromon_block") or ""
            if block_id:
                link_folders = list(dict.fromkeys(
                    associated_data_folders(parameters) + parent_auxiliary_folders(parameters)
                ))
            else:
                link_folders = ["mrc", "webp"]
            finish_incomplete_parent_links(data_parent_parts, parameters, link_folders)

    if "class_num" in parameters.keys() and parameters["class_num"] > 1 or parameters.get("data_mode") and "tomo" in parameters["data_mode"]:
        parameters["refine_metric"] = "new"

    # Schema defaults for settings this block does not own are not edits.
    # Keep the upstream values so the force check does not re-align tilt
    # series or rebuild tomograms after an import. Do this before
    # sync_parameters, which copies tomo_pick_* onto tomo_spk_*.
    if params_file_path is not None and isinstance(parameters, dict):
        explicit_keys = set(toml.load(params_file_path).keys())
        upstream = None
        if parameters.get("data_parent") and not parameters.get("data_import"):
            parent_dir = project_params.primary_data_parent(parameters.get("data_parent"))
            if parent_dir and os.path.exists(parent_dir):
                loaded = project_params.load_parameters(parent_dir)
                if isinstance(loaded, dict) and loaded:
                    upstream = loaded
        if upstream is not None:
            inherit_unspecified_parent_parameters(parameters, upstream, explicit_keys, config)
            if isinstance(parameters_existing, dict) and parameters_existing is not upstream:
                inherit_unspecified_parent_parameters(
                    parameters_existing, upstream, explicit_keys, config,
                )
        # a session's extraction settings must not make a picking block reload frames
        project_params.drop_inherited_extraction(parameters, explicit_keys)

    # ensure backwards compatibility
    parameters = sync_parameters(parameters=parameters)

    # enable _force depending on parameter changes
    if parameters_existing != 0 and block == "pre_process":
        if parameters.get('micromon_block') == "tomo-import-pure":
            parent_parameters['data_mode'] = parameters["data_mode"]
            for key in ['scope_pixel','scope_voltage','scope_tilt_axis','gain_reference', 'data_path', 'data_set']:
                if key in parameters_existing.keys():
                    parent_parameters[key] = parameters_existing[key]
            parameters = project_params.parameter_force_check(parameters_existing, parent_parameters)
        else:
            parameters = project_params.parameter_force_check(parameters_existing, parameters)

    if "extract_use_clean" in parameters.keys() and parameters["extract_use_clean"]:
        parameters["extract_cls"] = 1

    if (
        parameters.get("micromon_block") == "tomo-mcore-refine"
        and parameters.get("data_parent")
    ):
        from pyp.postprocess import warptools

        warptools.symlink_upstream_warp_root_from_parent(parameters)
        warptools.symlink_upstream_mcore_from_parent(parameters)
    elif (
        parameters.get("micromon_block") == "sp-mcore-refine"
        and parameters.get("data_parent")
    ):
        from pyp.postprocess import warptools

        # Frame-series Warp state is synthesized by the Launch step, not inherited here.
        warptools.symlink_upstream_mcore_from_parent(parameters)

    return parameters

@timer.Timer(
    "spr_merge", text="Total time elapsed (spr_merge): {}", logger=logger.info
)
def spr_merge(parameters, check_for_missing_files=True):
    """Compiles multiple out files from SPR swarm function.

    Parameters
    ----------
    parameters : dict
        Main configurations taken from .pyp_config

    Returns
    -------
    bool
        True when failed items were re-submitted. Those items still need the force
        flags, so the caller must not clear them yet.
    """

    try:
        data_set = parameters["data_set"]
    except KeyError:
        data_set = None
    micrographs = "{}.micrographs".format(data_set)
    with open(micrographs) as f:
        input_all_list = [line.strip() for line in f if line.strip()]

    if os.path.exists(micrographs + "_missing"):
        micrographs += "_missing"
        with open(micrographs) as f:
            inputlist = [line.strip() for line in f if line.strip()]
    else:
        inputlist = input_all_list

    retries = 0
    retry_flag = "{}.retries".format(data_set)
    if os.path.exists(retry_flag):
        with open(retry_flag) as f:
            retries = int(f.read())
    
    # increment retry counter
    retries += 1
    
    # check if all processes ended successfully
    if check_for_missing_files:
        missing_files = project_params.get_missing_files(parameters, inputlist)

        if len(missing_files) > 0:
            if retries > parameters.get("slurm_merge_retries"):
                if micrographs.endswith("_missing"):
                    # missing files remaining after retrying
                    try:
                        os.remove(micrographs)
                    except:
                        pass
                if os.path.exists(retry_flag):
                    try:
                        os.remove(retry_flag)
                    except:
                        pass
                raise Exception("Reached maximum number of retries. Please check for errors in the logs")
            else:
                logger.warning(
                    "{0} job(s) failed, attempt {1} of {2} to re-submit jobs".format(
                        len(missing_files), retries, parameters.get("slurm_merge_retries")
                    )
                )
                if micrographs.endswith("_missing"):
                    micrographs_file = micrographs
                else:
                    micrographs_file = micrographs + "_missing"
                with open(micrographs_file, "w") as f:
                    f.write("\n".join([m for m in missing_files]))

                # save retry counter
                with open(retry_flag,'w') as f:
                    f.write(str(retries))

                # re-submit only jobs that failed
                split(parameters)
                return True
        else:
            if micrographs.endswith("_missing"):
                # remove the missing file list 
                try:
                    os.remove(micrographs)
                except:
                    pass
            if os.path.exists(retry_flag):
                try:
                    os.remove(retry_flag)
                except:
                    pass
            logger.info("All jobs finished successfully")

    logger.info(f"Total number of micrograph(s) = {len(input_all_list):,}")

    inputlist = get_new_input_list(parameters, input_all_list)

    logger.info(f"Number of micrographs used = {len(inputlist):,}")

    # save final micrograph list (excluding micrographs with no boxes)
    if len(inputlist) > 0:
        films = "{}.films".format(data_set)
        if Path(films).is_symlink():
            os.remove(films)
        with open(films, "w") as f:
            f.write("\n".join(inputlist))
    else:
        inputlist = input_all_list
        raise Exception("Either all micrographs failed or no particles were found, stopping")

    if os.path.exists('relion/AutoPick') and not os.path.exists('relion/AutoPick/micrographs_autopick.star'):
        # merge relion metadata
        from pyp.refine.relion import relion5
        relion5.merge(inputlist, parameters)        

    # use given naming convention when extracting frames for relion
    if False:
        if (
            "extract_fmt" in parameters.keys()
            and "relion_frames" in parameters["extract_fmt"].lower()
            and len(parameters["extract_fmt"].split(":")) > 1
        ):
            timestamp = parameters["extract_fmt"].split(":")[-1].split(",")[0]
        else:
            timestamp = datetime.datetime.fromtimestamp(time.time()).strftime(
                "%Y%m%d_%H%M%S"
            )

        # figure out number of last frame
        last = project_params.find_last_frame(parameters, inputlist)

        new_name = "{0}_frames_{1}_{2}".format(
            data_set, "%02d" % int(parameters["movie_first"]), "%02d" % last,
        )

    # override with dataset name
    new_name = data_set

    frealign_stack = "frealign/{}_stack.mrc".format(new_name)
    relion_stack = "relion/{}_stack.mrcs".format(new_name)
    imagic_stack = "eman/{}_stack.mrc".format(new_name)

    if not Web.exists:
        # compile "database"
        compileDatabase(inputlist, "{}_dbase.txt".format(data_set))

        # select clean set of micrographs
        clean_list = project_params.select_clean_micrographs(
            parameters, micrographs, inputlist
        )

        # plot dataset results
        plot.plot_dataset(parameters)
    else:
        clean_list = inputlist

    pool = multiprocessing.Pool()
    if (
        "detect_rad" in parameters and parameters["detect_rad"] and parameters["detect_rad"] > 0
        # data imports carry no particles, so there is no particle parameter file to build
        and not project_params.imports_without_particles(parameters)
    ):

        # update/compute global frame weights
        # pool.apply_async( generateGlobalFrameWeights, args=( parameters['data_set'] ) )

        # pool.apply_async( frealign_parfile.Parameters.generateParameterFiles, args=( inputlist, parameters['data_set'], parameters['ctf_use_ast'] ) )
        if "extract_fmt" in parameters.keys():
            if "frealign" in parameters["extract_fmt"].lower():
                pool.apply_async(
                    frealign_parfile.Parameters.generateFrealignParFile,
                    args=(
                        clean_list,
                        data_set,
                        new_name,
                        parameters["ctf_use_ast"],
                        parameters["ctf_use_lcl"],
                        parameters["extract_cls"],
                    ),
                )
            if "relion" in parameters["extract_fmt"].lower():
                pool.apply_async(
                    generateRelionParFileNew,
                    args=(
                        clean_list,
                        new_name,
                        float(parameters["data_bin"]) * float(parameters["extract_bin"]),
                        parameters["scope_cs"],
                        parameters["scope_wgh"],
                        parameters,
                        parameters["ctf_use_ast"],
                    ),
                )
                # if not 'frames' in parameters['extract_fmt']:
                pool.apply_async(mergeRelionFiles, args=(clean_list, relion_stack))
            if "eman" in parameters["extract_fmt"].lower():
                pool.apply_async(mergeImagicFiles, args=(clean_list, imagic_stack))
    # pool.apply_async( compileDatabase, args=( inputlist, '{}_dbase.txt'.format( parameters['data_set'] ) ) )
    pool.close()

    # Wait for all processes to complete
    pool.join()

    generateGlobalFrameWeights(data_set)

    # cleanup
    stacklist = ["frealign/" + line + "_stack.mrc" for line in inputlist]
    null = [os.remove(i) for i in stacklist if os.path.isfile(i)]

    stacklist = ["relion/" + line + "_stack.mrcs" for line in inputlist]
    null = [os.remove(i) for i in stacklist if os.path.isfile(i)]

    stacklist = ["eman/" + line + "_phase_flipped_stack.mrc" for line in inputlist]
    null = [os.remove(i) for i in stacklist if os.path.isfile(i)]

    # launch processing jobs
    if False and int(parameters["extract_box"]) > 0:

        actual_pixel = (
            float(parameters["scope_pixel"])
            * float(parameters["data_bin"])
            * float(parameters["extract_bin"])
        )
        radius_in_A = np.array(parameters["particle_rad"].split(","), dtype=float).max()
        diameter = 2.5 * radius_in_A
        radius = int(radius_in_A / actual_pixel)

        # EMAN's 2D classification
        if (
            "eman" in parameters["extract_fmt"].lower()
            and int(parameters["class_num"]) > 0
        ):
            eman.eman_2d_classify(parameters, new_name, imagic_stack, radius)

        # RELION
        if (
            "relion" in parameters["extract_fmt"].lower()
            and not "relion_frames" in parameters["extract_fmt"].lower()
        ):
            relion.launch_relion_refinement(parameters, new_name, actual_pixel)

        # FREALIGN
        if "frealign" in parameters["extract_fmt"].lower() and os.path.exists(
            parameters["class_ref"]
        ):

            # use existing alignments if available
            if os.path.exists(parameters["class_par"]):
                use_existing_alignments(parameters, new_name)

            fp = project_params.load_fyp_parameters("frealign")

            # launch FREALIGN refinement
            frealign.launch_frealign_refinement(parameters, new_name, fp)

            # csp_final_merge
            tasks_per_arr = int(parameters["slurm_bundle_size"])
            if tasks_per_arr > 1 and "t" in parameters["csp_no_stacks"].lower():
                path = os.path.join(os.getcwd(), "frealign", "scratch")
                particle_cspt.run_merge(path)
def generate_list_of_all_subvolumes(parameters, particle_names=None):
    """Generate list of sub-volumes for sub-volume averaging

    Args:
        parameters (dict): pyp parameters

    Returns:
        _type_: _description_
    """
    from pyp.extract.tomo_extract import (
        _fulltilt_radius,
        initial_orientation_for_block,
        is_csp_first_iter_block,
        is_stack_extract_block,
        is_subvol_extract_block,
        resolve_initial_orientation,
    )

    if parameters.get("data_mode") == "tomo" and parameters.get("micromon_block") == "tomo-merge-particles":
        from pyp.extract.tomo_extract import write_imported_volumes

        return write_imported_volumes(parameters)

    if project_params.imports_without_particles(parameters):
        # data imports carry no particles, so there are no sub-volumes to list
        return None

    if (
        detect.tomo_spk_is_required(parameters)
        or is_subvol_extract_block(parameters)
        or is_stack_extract_block(parameters)
        or is_csp_first_iter_block(parameters)
    ):
        # produce .txt file for 3DAVG
        timestamp = datetime.datetime.fromtimestamp(time.time()).strftime(
            "%Y%m%d_%H%M%S"
        )
        new_volumes_file = "frealign/{0}_{1}_original_volumes.txt".format(
            timestamp, parameters["data_set"]
        )
        f = open(new_volumes_file, "w")
        f.write(
            """number  lwedge  uwedge  posX    posY    posZ    geomX   geomY   geomZ   normalX normalY normalZ matrix[0]       matrix[1]       matrix[2]        matrix[3]       matrix[4]       matrix[5]       matrix[6]       matrix[7]       matrix[8]       matrix[9]       matrix[10]       matrix[11]      matrix[12]      matrix[13]      matrix[14]      matrix[15]      magnification[0]       magnification[1]      magnification[2]        cutOffset       filename\n"""
        )

        count = 1
        # combine projections into one stack if they exist
        proj_stack = []

        policy = None
        if parameters.get("data_mode") == "tomo":
            policy = initial_orientation_for_block(parameters) or resolve_initial_orientation(parameters)
        elif is_subvol_extract_block(parameters):
            policy = resolve_initial_orientation(parameters)
        if policy is not None:
            radius = policy.radius
            if policy.block == parameters.get("micromon_block"):
                # Launch can derive a radius from the NN3D bounding box.
                radius = max(radius, float(parameters.get("tomo_spk_rad") or 0),
                             float(parameters.get("tomo_pick_rad") or 0))
            if parameters.get("micromon_block") == "tomo-fulltilt-eval":
                radius = _fulltilt_radius(parameters)
            randomize_in_plane_rotations = (
                policy.in_plane and radius > 0
                and parameters.get("tomo_pick_method") not in ("pytom", "warp")
            )
        else:
            if parameters.get("micromon_block") == "tomo-particles-eval":
                randomize_from_block = parameters.get("detect_nn3d_rand")
            elif parameters.get("micromon_block") == "tomo-milo":
                randomize_from_block = parameters.get("detect_milo_rand")
            elif parameters.get("micromon_block") == "tomo-fulltilt-eval":
                randomize_from_block = parameters.get("detect_fulltilt_rand")
            elif parameters.get("micromon_block") == "tomo-easymode-eval":
                randomize_from_block = parameters.get("detect_easymode_rand")
            else:
                randomize_from_block = parameters.get("tomo_pick_rand")

            if parameters.get("micromon_block") in ("tomo-fulltilt-eval", "tomo-easymode-eval"):
                randomize_in_plane_rotations = (
                    _fulltilt_radius(parameters) > 0
                    and bool(randomize_from_block)
                    and parameters.get("tomo_pick_method") not in ("pytom", "warp")
                )
            else:
                randomize_in_plane_rotations = (
                    parameters.get("tomo_vir_rad", 0) > 0 and parameters.get("tomo_vir_detect_rand")
                    or parameters.get("tomo_spk_rad", 0) > 0 and parameters.get("tomo_spk_rand")
                    or parameters.get("tomo_pick_rad", 0) > 0 and randomize_from_block
                ) and parameters.get("tomo_pick_method") not in ("pytom", "warp")
        if randomize_in_plane_rotations:
            logger.info(f"Randomizing in-plane rotations")

        files = sorted(glob.glob("sva/*_vir????.txt"))
        subvol = is_subvol_extract_block(parameters)
        if subvol:
            from pyp.extract.tomo_extract import tilt_series_names
            series = set(tilt_series_names(parameters))
            files = [file for file in files if file.endswith("_vir0000.txt")
                     and (not series or Path(file).name[:-len("_vir0000.txt")] in series)]
        remaining = set(particle_names) if particle_names is not None else None
        for file in files:
            for volume in [
                line
                for line in open(file).read().split("\n")
                if not line.startswith("number") and line != ""
            ]:
                vector = volume.split("\t")
                if remaining is not None:
                    particle = os.path.basename(vector[-1])
                    if particle not in remaining:
                        continue
                    remaining.remove(particle)
                vector[0] = str(count)
                fitted = (parameters.get("data_mode") == "tomo" and len(vector) == 33
                          and not np.array_equal(np.asarray(vector[12:28], dtype=float), np.eye(4).ravel()))
                if randomize_in_plane_rotations and not fitted:
                    # randomize phi angle in +/- 180
                    vector[10] = "%.4f" % (360 * (random.random() - 0.5))
                vector[-1] = os.getcwd() + "/sva/" + vector[-1]
                f.write("\t".join([v for v in vector]) + "\n")

                if os.path.exists(vector[-1].split(".")[0] + ".proj"):
                    proj_stack.append(vector[-1].split(".")[0] + ".proj")

                count += 1

            if not subvol:
                os.remove(file)
        f.close()
        if remaining:
            raise ValueError(f"Missing extraction rows for {sorted(remaining)}. Rerun Sub-volume Extraction.")

        # combine all projections (from sub-volumes) into one stack if they exist
        if len(proj_stack) != 0:
            mrc.merge(proj_stack, "sva/%s_proj.mrc" % (parameters["data_set"]))
            for proj in proj_stack:
                try:
                    os.remove(proj)
                except OSError:
                    logger.exception("Error while deleting files.")

        # create link(s) for compatibility with 3DAVG (only if extracting sub)
        volumes_file = "frealign/{0}_original_volumes.txt".format(parameters["data_set"])
        if os.path.exists(volumes_file):
            os.remove(volumes_file)
        shutil.move(os.path.join(os.getcwd(), new_volumes_file), volumes_file)
        return volumes_file
    else:
        return None

def tomo_merge(parameters, check_for_missing_files=True):
    """Compiles multiple out files from TOMO swarm function.

    Parameters
    ----------
    parameters : dict
        Main configurations taken from .pyp_config
    """

    try:
        data_set = parameters["data_set"]
    except KeyError:
        data_set = None
    micrographs = "{}.micrographs".format(data_set)
    with open(micrographs) as f:
        input_all_list = [line.strip() for line in f if line.strip()]

    if os.path.exists(micrographs + "_missing"):
        micrographs += "_missing"
        with open(micrographs) as f:
            inputlist = [line.strip() for line in f if line.strip()]
    else:
        inputlist = input_all_list

    retries = 0
    retry_flag = "{}.retries".format(data_set)
    if os.path.exists(retry_flag):
        with open(retry_flag) as f:
            retries = int(f.read())
    
    # increment retry counter
    retries += 1
    
    # check if all processes ended successfully
    if check_for_missing_files:
        missing_files = project_params.get_missing_files(parameters, inputlist)

        if len(missing_files) > 0:
            if retries > parameters.get("slurm_merge_retries"):
                if micrographs.endswith("_missing"):
                    # missing files remaining after retrying
                    try:
                        os.remove(micrographs)
                    except:
                        pass
                if os.path.exists(retry_flag):
                    try:
                        os.remove(retry_flag)
                    except:
                        pass
                raise Exception("Reached maximum number of retries. Not all tilt-series were processed successfully.")
            else:
                logger.warning(
                    "{0} job(s) failed, attempt {1} of {2} to re-submit jobs".format(
                        len(missing_files), retries, parameters.get("slurm_merge_retries")
                    )
                )
                if micrographs.endswith("_missing"):
                    micrographs_file = micrographs
                else:
                    micrographs_file = micrographs + "_missing"
                with open(micrographs_file, "w") as f:
                    f.write("\n".join([m for m in missing_files]))

                # save retry counter
                with open(retry_flag,'w') as f:
                    f.write(str(retries))

                # re-submit only jobs that failed
                split(parameters)
                return
        else:
            if micrographs.endswith("_missing"):
                # remove the missing file list 
                try:
                    os.remove(micrographs)
                except:
                    pass
            if os.path.exists(retry_flag):
                try:
                    os.remove(retry_flag)
                except:
                    pass
            logger.info("All jobs finished successfully")

    # save final micrograph list (excluding micrographs with no boxes)
    inputlist = get_new_input_list(parameters, input_all_list)

    if len(inputlist) > 0: 
        films = parameters["data_set"] + ".films"
        if Path(films).is_symlink():
            os.remove(films)
        with open(films, "w") as f:
            f.write("\n".join(inputlist))
            f.close()
    else:
        inputlist = input_all_list
        if parameters["tomo_vir_method"] != "manual" and parameters["tomo_pick_method"] != "manual" and parameters["micromon_block"] != "tomo-segmentation-closed":
            raise Exception("Either all tilt-series failed or no particles were found, stopping")

    generate_list_of_all_subvolumes(parameters)

    if parameters.get("micromon_block") == "tomo-particles-eval":
        out_parquet = f"train/coordinates_parquet.gzip"
        helper = f"""
import os, glob, numpy as np, pandas as pd
rows = []
for p in sorted(glob.glob("mod/*_spk_coords.txt")):
    n = os.path.basename(p).replace("_spk_coords.txt", "")
    for c in np.loadtxt(p, ndmin=2):
        rows.append({{"name": n, "coord": [str(int(c[0])), str(int(c[1])), str(int(c[2]))], "embeddings": [], "label": 0, "image": ""}})
if rows:
    df = pd.DataFrame(rows)
    df["label"] = df["label"].astype("int32")
    df.to_parquet("{out_parquet}", compression="gzip", index=False)
    print(f"Saved {{len(rows)}} coords to {out_parquet}")
"""
        with open("train/_write_parquet.py", "w") as f:
            f.write(helper)
        local_run.run_shell_command(f"{joint.NN_INIT_COMMANDS_3D} python train/_write_parquet.py")
        os.remove("train/_write_parquet.py")

    if not Web.exists:
        # compile "database"
        compileDatabase(inputlist, "{}_dbase.txt".format(parameters["data_set"]))

        # plot dataset results
        # plot.plot_dataset(parameters)

    # launch sub-tomogram averaging (not currently enabled)
    if False and "tomo_ext_size" in parameters and parameters["tomo_ext_size"] > 0:

        if "eman" in parameters["tomo_ext_fmt"].lower():
            eman.eman_3davg(parameters)

        else:
            pass
            # sub_tomo_avg.run_3davg(parameters)


def split(parameters):
    """Split function for both SPR and TOMO.

    Splits a large cryo-EM project with multiple movies into smaller chunks that are run
    using the swarm functions. Option to split jobs into array run via slurm or
    run locally using the multirun binary.

    Parameters
    ----------
    parameters : dict
        Main configurations taken from .pyp_config
    """

    # prepare directory structure

    if parameters["data_mode"] == "spr":
        set_up.prepare_spr_dir()
    else:
        set_up.prepare_tomo_dir()
        if parameters["tomo_ali_export"]:
            os.makedirs("ali", exist_ok=True)

    # create list of micrographs

    micrographs, files = project_params.create_micrographs_list(parameters)

    timestamp = datetime.datetime.fromtimestamp(time.time()).strftime("%Y%m%d_%H%M%S")

    # check parameter consistency before submitting jobs to swarm
    project_params.check_parameter_consistency(parameters)
    project_params.check_imported_coordinates(parameters, files)
    if parameters.get("micromon_block") == "sp-particles-eval":
        joint.check_eval_inputs(parameters)
    elif parameters.get("micromon_block") == "tomo-particles-eval":
        joint.check_tomo_eval_inputs(parameters)

    # launch pre-processing
    if not os.path.isfile("frealign/mpirun.mynodes"):

        cryocare_predict = parameters["data_mode"] == "tomo" and parameters["tomo_denoise_method"] == "cryocare" and parameters["micromon_block"] == "tomo-denoising-eval"
        isonet_predict = parameters["data_mode"] == "tomo" and parameters["tomo_denoise_method"] == "isonet" and parameters["micromon_block"] == "tomo-denoising-eval"
        isonet2_predict = parameters["data_mode"] == "tomo" and parameters["tomo_denoise_method"] == "isonet2" and parameters["micromon_block"] == "tomo-denoising-eval"
        membrain = parameters["data_mode"] == "tomo" and parameters["micromon_block"] == "tomo-segmentation-open"
        topaz = parameters["data_mode"] == "tomo" and parameters.get("tomo_denoise_method") == "topaz" and parameters["micromon_block"] == "tomo-denoising-eval"
        noise2map = parameters["data_mode"] == "tomo" and parameters.get("tomo_denoise_method") == "noise2map" and parameters["micromon_block"] == "tomo-denoising-eval"
        easymode_denoise = parameters["data_mode"] == "tomo" and parameters.get("tomo_denoise_method") == "easymode" and parameters["micromon_block"] == "tomo-denoising-eval"

        if cryocare_predict:
            run_mode = "cryocare"
            job_type = "cryocareswarm"
        elif isonet_predict:
            run_mode = "isonet"
            job_type = "isonetswarm"
        elif isonet2_predict:
            run_mode = "isonet2"
            job_type = "isonet2swarm"
        elif membrain:
            run_mode = "membrain"
            job_type = "membrainswarm"
        elif topaz:
            run_mode = "topaz"
            job_type = "topazswarm"
        elif noise2map:
            run_mode = "noise2map"
            job_type = "noise2mapswarm"
        elif easymode_denoise:
            run_mode = "easymode"
            job_type = "easymodeswarm"
        else:
            run_mode = parameters["data_mode"]
            job_type = parameters["data_mode"] + "swarm"

        swarm_file, gpu = slurm.create_pyp_swarm_file(parameters, files, timestamp, run_mode)

        config = get_pyp_configuration()

        if parameters["slurm_queue"] == None and "slurm" in config:

            try:
                parameters["slurm_queue"] = config["slurm"]["queues"][0]
            except:
                if not Web.exists and not standalone_mode():
                    logger.warning("No CPU partitions configured for this instance?")
                parameters["slurm_queue"] = ""
                pass

        spr_train = parameters["data_mode"] == "spr" and ( "train" in parameters["detect_method"] or parameters.get("micromon_block") == "sp-particles-train" )
        spr_denoise_train = parameters["data_mode"] == "spr" and parameters.get("micromon_block") == "sp-denoising-train"
        prism_train = parameters["data_mode"] == "spr" and parameters.get("micromon_block") == "sp-prismpyp"
        tomo_train = parameters["data_mode"] == "tomo" and ( parameters["micromon_block"] == "tomo-particles-train" or parameters["tomo_vir_method"] == "pyp-train" or parameters["tomo_spk_method"] == "pyp-train" and parameters["tomo_vir_method"] == "none" )
        milo_train = parameters["data_mode"] == "tomo" and parameters["micromon_block"] == "tomo-milo-train"
        milo_eval = parameters["data_mode"] == "tomo" and parameters["micromon_block"] == "tomo-milo"
        isonet_train = parameters["data_mode"] == "tomo" and parameters["tomo_denoise_method_train"] == "isonet" and parameters["micromon_block"] == "tomo-denoising-train" 
        isonet2_train = parameters["data_mode"] == "tomo" and parameters["tomo_denoise_method_train"] == "isonet2" and parameters["micromon_block"] == "tomo-denoising-train" 
        cryocare_train = parameters["data_mode"] == "tomo" and parameters["tomo_denoise_method_train"] == "cryocare" and parameters["micromon_block"] == "tomo-denoising-train"
        missalign_train = parameters["data_mode"] == "tomo" and parameters.get("micromon_block") == "tomo-missalign-train"
        missalign_infer = parameters["data_mode"] == "tomo" and parameters.get("micromon_block") == "tomo-missalign-infer"
        heterogeneity = "drgn" in parameters.get("micromon_block")
        relion_classify = parameters["data_mode"] == "spr" and parameters["micromon_block"] == "sp-class2d-refinement"
        relion_extract = parameters.get("micromon_block") in ("sp-relion-extract", "spr_relion_extract")
        from pyp.extract.tomo_extract import is_stack_extract_block, is_subvol_extract_block
        tomo_subvol_extract = is_subvol_extract_block(parameters)
        tomo_stack_extract = is_stack_extract_block(parameters)
        relion_class_ranker = parameters.get("micromon_block") in ("sp-class-selection", "spr_class_select")
        relion_class3d_select = parameters.get("micromon_block") in (
            "sp-class3d-selection",
            "spr_class3d_select",
            "tomo-class3d-selection",
            "tomo_class3d_select",
        )
        tomo_class_select = parameters.get("micromon_block") in ("tomo-class-selection", "tomo_class_select")
        relion_initial_spa = parameters.get("data_mode") == "spr" and parameters.get("micromon_block") in (
            "sp-initial-refine-relion",
            "spr_initial_refine_relion",
        )
        relion_helix_inimodel2d = parameters.get("data_mode") == "spr" and parameters.get("micromon_block") in (
            "sp-helix-inimodel2d",
            "spr_helix_inimodel2d",
        )

        if gpu:
            # try to get the gpu partition
            partition_name = get_gpu_queue(parameters)
            job_name = "Split (gpu)"
            gpu = True
        else:
            partition_name = parameters["slurm_queue"]
            job_name = "Split (cpu)"

        if ( tomo_train or spr_train or spr_denoise_train or isonet_train or isonet2_train or cryocare_train or missalign_train or heterogeneity or milo_train ):

            if not heterogeneity:
                # operate on all files in the .micrographs list since this is now a standalone block
                Path("train").mkdir(parents=True, exist_ok=True)
                if os.path.exists( micrographs + "_subset" ):
                    shutil.copy2( micrographs + "_subset", os.path.join("train","current_list.txt") )
                else:
                    shutil.copy2( micrographs, os.path.join("train","current_list.txt") )                    
                
                if os.path.exists(os.path.join("train","current_list.txt")):

                    if milo_train:
                        train_type = "milo"
                        train_jobtype = "milotrain"
                    elif isonet_train:
                        train_type = "isonet"
                        train_jobtype = "isonettrain"
                    elif isonet2_train:
                        train_type = "isonet2"
                        train_jobtype = "isonet2train"
                    elif cryocare_train:
                        train_type = "cryocare"
                        train_jobtype = "cryocaretrain"
                    elif missalign_train:
                        train_type = "missalign"
                        train_jobtype = "missaligntrain"
                    elif spr_denoise_train:
                        if not list(Path("mrc").glob("*_half1.mrc")):
                            raise Exception(
                                "Training a denoising model needs half-micrographs. Re-run the parent "
                                "Pre-processing with 'Save averages' and 'Generate half-micrographs' turned on."
                            )
                        train_type = "sprdenoise"
                        train_jobtype = "sprdenoisetrain"
                    else:
                        if spr_train:
                            # current_list.txt was just overwritten with the micrographs,
                            # so check the particle list and averages the trainers read
                            joint.check_training_inputs(parameters)
                        train_type = parameters["data_mode"]
                        train_jobtype = parameters["data_mode"] + "train"
                else:
                    raise Exception("Please select a list of coordinates for training")

            elif "drgn-train" in parameters["micromon_block"]:
                train_type = "heterogeneity"
                train_jobtype = "heterogeneitytrain"
            else:
                train_type = "heterogeneity"
                train_jobtype = "heterogeneityeval"
            
            train_swarm_file = slurm.create_train_swarm_file(timestamp, train_type=train_type, train_jobtype=train_jobtype)

            # MissAlign reuses the Warp/M resource section (slurm_warp_*).
            missalign_threads = int(parameters.get("slurm_warp_tasks") or parameters.get("slurm_tasks") or 1)
            missalign_mem_per = int(parameters.get("slurm_warp_memory_per_task") or parameters.get("slurm_memory_per_task") or 4)
            missalign_gres = parameters.get("slurm_warp_gres") or parameters.get("slurm_gres") or ""
            missalign_wall = parameters.get("slurm_warp_walltime") or parameters.get("slurm_walltime") or "1-00:00:00"
            missalign_queue = partition_name
            missalign_account = parameters.get("slurm_account")

            # submit swarm jobs
            id_train = slurm.submit_jobs(
                "swarm",
                train_swarm_file,
                jobtype=train_jobtype,
                jobname="MissAlign train (gpu)" if missalign_train else job_name,
                queue=missalign_queue if missalign_train else partition_name,
                scratch=0,
                threads=missalign_threads if missalign_train else parameters["slurm_tasks"],
                memory=(missalign_threads * missalign_mem_per) if missalign_train else parameters["slurm_tasks"]*parameters["slurm_memory_per_task"],
                gres=missalign_gres if missalign_train else parameters["slurm_gres"],
                account=missalign_account if missalign_train else parameters.get("slurm_account"),
                walltime=missalign_wall if missalign_train else parameters["slurm_walltime"],
                tasks_per_arr=parameters["slurm_bundle_size"],
                csp_no_stacks=parameters["csp_no_stacks"],
                use_gpu=True if missalign_train else gpu,
                nodes=1,
                ntasks=1,
            ).strip()

            
        elif milo_eval:
            milo_swarm_file = slurm.create_milo_swarm_file(parameters, timestamp)

            # submit swarm jobs
            id_train = slurm.submit_jobs(
                "swarm",
                milo_swarm_file,
                jobtype="miloeval",
                jobname="Milo-eval (gpu)" if parameters["detect_milo_use_gpu"] else "Milo-eval (cpu)",
                queue=partition_name,
                scratch=0,
                threads=parameters["slurm_tasks"],
                memory=parameters["slurm_tasks"]*parameters["slurm_memory_per_task"],
                gres=parameters["slurm_gres"],
                walltime=parameters["slurm_walltime"],
                tasks_per_arr=parameters["slurm_bundle_size"],
                csp_no_stacks=parameters["csp_no_stacks"],
                use_gpu=gpu
            ).strip()

        elif relion_extract:

            from pyp.refine.relion import relion5
            from pyp.inout.image.extract_gallery import delete_gallery_list

            delete_gallery_list()
            names = relion5.prepare_extract_workspace(parameters)
            Path("log").mkdir(exist_ok=True)
            Path("swarm").mkdir(exist_ok=True)
            merge_dep = ""
            if not parameters.get("slurm_merge_only"):
                swarm_file = slurm.create_relion_extract_swarm_file(names)
                split_tasks = int(parameters.get("slurm_tasks") or 1)
                split_mem = int(parameters.get("slurm_memory_per_task") or 4)
                array_id = slurm.submit_jobs(
                    "swarm",
                    swarm_file,
                    jobtype="relion_extract",
                    jobname="Extract",
                    queue=parameters.get("slurm_queue") or "",
                    scratch=0,
                    threads=split_tasks,
                    memory=split_tasks * split_mem,
                    gres=parameters.get("slurm_gres") or "",
                    account=parameters.get("slurm_account"),
                    walltime=parameters.get("slurm_walltime") or "1-00:00:00",
                    dependencies="",
                    tasks_per_arr=int(parameters.get("slurm_bundle_size") or 1),
                    csp_no_stacks=parameters["csp_no_stacks"],
                    use_gpu=False,
                )
                if array_id:
                    array_id = str(array_id).strip()
                    merge_dep = array_id if "_" in array_id.split()[0] else f"{array_id}_1"
            else:
                parameters["slurm_merge_only"] = False

            merge_tasks = int(parameters.get("slurm_merge_tasks") or 2)
            merge_mem = int(parameters.get("slurm_merge_memory_per_task") or 4)
            slurm.submit_jobs(
                ".",
                run_pyp(command="pyp", script=True),
                jobtype="relion_extract_merge",
                jobname="Merge",
                queue=parameters.get("slurm_merge_queue") or parameters.get("slurm_queue") or "",
                scratch=0,
                threads=merge_tasks,
                gres=parameters.get("slurm_merge_gres") or "",
                account=parameters.get("slurm_merge_account"),
                memory=merge_tasks * merge_mem,
                walltime=parameters.get("slurm_merge_walltime") or "1-00:00:00",
                dependencies=merge_dep,
                csp_no_stacks=parameters["csp_no_stacks"],
                use_gpu=False,
            )

        elif tomo_subvol_extract or tomo_stack_extract:

            from pyp.extract import tomo_extract

            names = tomo_extract.prepare_extract_launch(parameters)
            Path("log").mkdir(exist_ok=True)
            Path("swarm").mkdir(exist_ok=True)
            merge_dep = ""
            split_jobtype = "tomo_subvol_extract" if tomo_subvol_extract else "tomo_stack_extract"
            merge_jobtype = f"{split_jobtype}_merge"
            warp_export = tomo_extract.should_launch_warp_export(parameters)
            if warp_export:
                # One GPU job writes stacks, STAR files, volumes, and the gallery.
                if not parameters.get("slurm_merge_only"):
                    slurm.launch_warp_export_particles(parameters)
            else:
                if not parameters.get("slurm_merge_only"):
                    swarm_file = slurm.create_named_extract_swarm_file(
                        names, split_jobtype, f"{split_jobtype}.swarm"
                    )
                    split_tasks = int(parameters.get("slurm_tasks") or 1)
                    split_mem = int(parameters.get("slurm_memory_per_task") or 4)
                    array_id = slurm.submit_jobs(
                        "swarm",
                        swarm_file,
                        jobtype=split_jobtype,
                        jobname="Extract",
                        queue=parameters.get("slurm_queue") or "",
                        scratch=0,
                        threads=split_tasks,
                        memory=split_tasks * split_mem,
                        gres=parameters.get("slurm_gres") or "",
                        account=parameters.get("slurm_account"),
                        walltime=parameters.get("slurm_walltime") or "1-00:00:00",
                        dependencies="",
                        tasks_per_arr=int(parameters.get("slurm_bundle_size") or 1),
                        csp_no_stacks=parameters["csp_no_stacks"],
                        use_gpu=False,
                    )
                    if array_id:
                        # Bare id: merge waits for every split task. A trailing _1
                        # would start the merge when only the first array task ends.
                        merge_dep = str(array_id).strip()
                else:
                    parameters["slurm_merge_only"] = False

                merge_tasks = int(parameters.get("slurm_merge_tasks") or 2)
                merge_mem = int(parameters.get("slurm_merge_memory_per_task") or 4)
                slurm.submit_jobs(
                    ".",
                    run_pyp(command="pyp", script=True),
                    jobtype=merge_jobtype,
                    jobname="Merge",
                    queue=parameters.get("slurm_merge_queue") or parameters.get("slurm_queue") or "",
                    scratch=0,
                    threads=merge_tasks,
                    gres=parameters.get("slurm_merge_gres") or "",
                    account=parameters.get("slurm_merge_account"),
                    memory=merge_tasks * merge_mem,
                    walltime=parameters.get("slurm_merge_walltime") or "1-00:00:00",
                    dependencies=merge_dep,
                    csp_no_stacks=parameters["csp_no_stacks"],
                    use_gpu=False,
                )

        elif relion_classify:

            from pyp.refine.relion.resources import class2d_relion_allocation
            from pyp.refine.relion import relion5

            use_gpu = relion_wants_gpu(parameters)
            # VDAM ignores Relion Nodes and stays on one node; EM honors them.
            allocation = class2d_relion_allocation(parameters)
            nr_split = relion5.class2d_nr_split(parameters)
            if nr_split > 1:
                missing_file = "class2d_splits_missing"
                if not os.path.exists(missing_file):
                    relion5.split_class2d_particles(parameters)
                    split_indexes = list(range(1, nr_split + 1))
                else:
                    with open(missing_file) as f:
                        split_indexes = [int(x) for x in f.read().split() if x.strip().isdigit()]
                    if not split_indexes:
                        split_indexes = list(range(1, nr_split + 1))
                swarm_file = slurm.create_class2d_split_swarm_file(parameters, split_indexes)
                array_id = slurm.submit_jobs(
                    "swarm",
                    swarm_file,
                    jobtype="relion_classify",
                    jobname="Class2D (gpu)" if use_gpu else "Class2D",
                    queue=get_gpu_queue(parameters) if use_gpu else parameters.get("slurm_relion_queue", ""),
                    scratch=0,
                    threads=allocation["cpus_per_task"],
                    gres=parameters["slurm_relion_gres"],
                    account=parameters.get("slurm_relion_account"),
                    memory=allocation["mem_gb"],
                    walltime=parameters["slurm_relion_walltime"],
                    dependencies="",
                    tasks_per_arr=1,
                    csp_no_stacks=parameters["csp_no_stacks"],
                    use_gpu=use_gpu,
                    nodes=allocation["nodes"],
                    ntasks=allocation["ntasks"],
                    ntasks_per_node=allocation["ntasks_per_node"],
                )
                merge_tasks = int(parameters.get("slurm_merge_tasks") or 2)
                merge_mem = int(parameters.get("slurm_merge_memory_per_task") or 4)
                slurm.submit_jobs(
                    ".",
                    run_pyp(command="pyp", script=True),
                    jobtype="relion_classify_merge",
                    jobname="Merge",
                    queue=parameters.get("slurm_merge_queue") or parameters.get("slurm_queue") or "",
                    scratch=0,
                    threads=merge_tasks,
                    gres=parameters.get("slurm_merge_gres") or "",
                    account=parameters.get("slurm_merge_account"),
                    memory=merge_tasks * merge_mem,
                    walltime=parameters.get("slurm_merge_walltime") or "1-00:00:00",
                    dependencies=str(array_id).strip() if array_id else "",
                    csp_no_stacks=parameters["csp_no_stacks"],
                    use_gpu=False,
                )
            else:
                slurm.submit_jobs(
                    ".",
                    run_pyp(command="pyp", script=True),
                    jobtype="relion_classify",
                    jobname="Class2D (gpu)" if use_gpu else "Class2D",
                    queue=get_gpu_queue(parameters) if use_gpu else parameters.get("slurm_relion_queue", ""),
                    scratch=0,
                    threads=allocation["cpus_per_task"],
                    gres=parameters["slurm_relion_gres"],
                    account=parameters.get("slurm_relion_account"),
                    memory=allocation["mem_gb"],
                    walltime=parameters["slurm_relion_walltime"],
                    dependencies="",
                    csp_no_stacks=parameters["csp_no_stacks"],
                    use_gpu=use_gpu,
                    nodes=allocation["nodes"],
                    ntasks=allocation["ntasks"],
                    ntasks_per_node=allocation["ntasks_per_node"],
                )

        elif relion_class3d_select:

            from pyp.refine.relion.resources import class_selection_relion_reservation
            reservation = class_selection_relion_reservation(parameters)
            slurm.submit_jobs(
                ".",
                run_pyp(command="pyp", script=True),
                jobtype="relion_class3d_select",
                jobname="3D class selection",
                queue=parameters.get("slurm_relion_queue", ""),
                scratch=0,
                threads=reservation["threads"],
                gres=parameters["slurm_relion_gres"],
                account=parameters.get("slurm_relion_account"),
                memory=reservation["memory"],
                walltime=parameters["slurm_relion_walltime"],
                dependencies="",
                csp_no_stacks=parameters["csp_no_stacks"],
                use_gpu=False
            )

        elif relion_class_ranker:

            # One node. Threads is a total, so request Threads / Nodes cores.
            from pyp.refine.relion.resources import class_selection_relion_reservation
            reservation = class_selection_relion_reservation(parameters)
            slurm.submit_jobs(
                ".",
                run_pyp(command="pyp", script=True),
                jobtype="relion_class_ranker",
                jobname="Class ranker",
                queue=parameters.get("slurm_relion_queue", ""),
                scratch=0,
                threads=reservation["threads"],
                gres=parameters["slurm_relion_gres"],
                account=parameters.get("slurm_relion_account"),
                memory=reservation["memory"],
                walltime=parameters["slurm_relion_walltime"],
                dependencies="",
                csp_no_stacks=parameters["csp_no_stacks"],
                use_gpu=False
            )

        elif tomo_class_select:

            from pyp.refine.tomo_avg.class_select import run_tomo_class_select
            run_tomo_class_select(parameters)

        elif relion_initial_spa:

            use_gpu = relion_wants_gpu(parameters)
            slurm.submit_jobs(
                ".",
                run_pyp(command="rli", script=True),
                jobtype="relion_initial_refine",
                jobname="3D initial reference",
                queue=get_gpu_queue(parameters) if use_gpu else parameters.get("slurm_relion_queue", ""),
                scratch=0,
                threads=parameters["slurm_relion_tasks"],
                gres=parameters["slurm_relion_gres"],
                account=parameters.get("slurm_relion_account"),
                memory=parameters["slurm_relion_tasks"]*parameters["slurm_relion_memory_per_task"],
                walltime=parameters["slurm_relion_walltime"],
                dependencies="",
                csp_no_stacks=parameters["csp_no_stacks"],
                use_gpu=use_gpu
            )

        elif relion_helix_inimodel2d:

            slurm.submit_jobs(
                ".",
                run_pyp(command="pyp", script=True),
                jobtype="relion_helix_inimodel2d",
                jobname="Helix inimodel2d",
                queue=parameters.get("slurm_relion_queue", ""),
                scratch=0,
                threads=parameters["slurm_relion_tasks"],
                gres=parameters["slurm_relion_gres"],
                account=parameters.get("slurm_relion_account"),
                memory=parameters["slurm_relion_tasks"]*parameters["slurm_relion_memory_per_task"],
                walltime=parameters["slurm_relion_walltime"],
                dependencies="",
                csp_no_stacks=parameters["csp_no_stacks"],
                use_gpu=False
            )

        elif prism_train:

            # submit swarm jobs
            slurm.submit_jobs(
                ".",
                run_pyp(command="pyp", script=True),
                jobtype="prismpyp",
                jobname="prismPYP (gpu)",
                queue=parameters["slurm_queue"],
                scratch=0,
                threads=parameters["slurm_merge_tasks"],
                gres=parameters["slurm_merge_gres"],
                account=parameters.get("slurm_merge_account"),
                memory=parameters["slurm_merge_tasks"]*parameters["slurm_merge_memory_per_task"],
                walltime=parameters["slurm_merge_walltime"],
                dependencies="",
                csp_no_stacks=parameters["csp_no_stacks"],
                use_gpu=True
            )

        else:
            id_train = ""

            # MissAlign infer: dataset-level GPU alignment job, then Pre-processing-like swarm
            if missalign_infer:
                Path("train").mkdir(parents=True, exist_ok=True)
                Path("swarm").mkdir(parents=True, exist_ok=True)
                Path("log").mkdir(parents=True, exist_ok=True)
                if os.path.exists(micrographs + "_subset"):
                    shutil.copy2(micrographs + "_subset", os.path.join("train", "current_list.txt"))
                elif os.path.exists(micrographs):
                    shutil.copy2(micrographs, os.path.join("train", "current_list.txt"))
                missalign_swarm = slurm.create_train_swarm_file(
                    timestamp, train_type="missalign", train_jobtype="missaligninfer"
                )
                missalign_threads = max(int(parameters.get("slurm_warp_tasks") or parameters.get("slurm_tasks") or 1), 1)
                missalign_mem_per = int(parameters.get("slurm_warp_memory_per_task") or parameters.get("slurm_memory_per_task") or 4)
                missalign_gres = parameters.get("slurm_warp_gres") or parameters.get("slurm_gres") or "gpu:1"
                missalign_wall = parameters.get("slurm_warp_walltime") or parameters.get("slurm_walltime") or "1-00:00:00"
                missalign_queue = get_gpu_queue(parameters) or partition_name
                missalign_account = parameters.get("slurm_account")
                id_train = slurm.submit_jobs(
                    "swarm",
                    missalign_swarm,
                    jobtype="missaligninfer",
                    jobname="MissAlign infer (gpu)",
                    queue=missalign_queue,
                    scratch=0,
                    threads=missalign_threads,
                    memory=missalign_threads * missalign_mem_per,
                    gres=missalign_gres,
                    account=missalign_account,
                    walltime=missalign_wall,
                    tasks_per_arr=1,
                    csp_no_stacks=parameters["csp_no_stacks"],
                    use_gpu=True,
                    nodes=1,
                    ntasks=1,
                ).strip()
                if missalign_tools.missalign_export_enabled(parameters):
                    parameters["tomo_ali_export"] = True

            # submit swarm jobs
            if not parameters.get("slurm_merge_only"):
                id = slurm.submit_jobs(
                    "swarm",
                    swarm_file,
                    jobtype=job_type,
                    jobname=job_name,
                    queue=partition_name,
                    scratch=0,
                    threads=parameters["slurm_tasks"],
                    memory=parameters["slurm_tasks"]*parameters["slurm_memory_per_task"],
                    gres=parameters["slurm_gres"],
                    account=parameters.get("slurm_account"),
                    walltime=parameters["slurm_walltime"],
                    tasks_per_arr=parameters["slurm_bundle_size"],
                    dependencies=id_train,
                    csp_no_stacks=parameters["csp_no_stacks"],
                    use_gpu=gpu
                ).strip()
            else:
                parameters["slurm_merge_only"] = False
                id = ""
            
            # submit merge job dependent on swarm jobs
            slurm.submit_jobs(
                "swarm",
                run_pyp(command="pyp", script=True),
                jobtype=parameters["data_mode"] + "merge",
                jobname="Merge" if not prism_train else "Merge (gpu)",
                queue=parameters["slurm_queue"],
                scratch=0,
                threads=parameters["slurm_merge_tasks"],
                gres=parameters["slurm_merge_gres"],
                account=parameters.get("slurm_merge_account"),
                memory=parameters["slurm_merge_tasks"]*parameters["slurm_merge_memory_per_task"],
                walltime=parameters["slurm_merge_walltime"],
                dependencies=id,
                csp_no_stacks=parameters["csp_no_stacks"],
                use_gpu=prism_train
            )

    else:
        # initialize multirun

        machinefile = "frealign/mpirun.mynodes"

        nodes = len(open(machinefile, "r").read().split())

        mpirunfile = local_run.create_pyp_multirun_file(
            parameters, files, timestamp, nodes
        )

        local_run.run_shell_command("chmod u+x '{0}/{1}'".format(os.getcwd(), mpirunfile),logging.NOTSET)

        mpirun = get_mpirun_command()

        open("%s/mpirun.stopit" % os.environ["HOME"], "w").close()

        command = "{0} -machinefile {1} -np {2} {3}/multirun -m {4}/{5}".format(
            mpirun, machinefile, nodes, get_multirun_path(), os.getcwd(), mpirunfile,
        )
        local_run.run_shell_command(command)

        # Merge results
        command = "cd swarm; ( export {0}merge={0}merge && {1}/bin/pyp )".format(
            parameters["data_mode"], os.environ["PYP_DIR"]
        )
        local_run.run_shell_command(command)

        os.remove("%s/mpirun.stopit" % os.environ["HOME"])

def get_input_micrograph(current_path, filename, parameters):

    basename = str(current_path / filename)
    if os.path.exists(basename + ".tif"):
        extension = ".tif"
    elif os.path.exists(basename + ".tiff"):
        extension = ".tiff"
    elif os.path.exists(basename + ".mrc"):
        extension = ".mrc"
    elif os.path.exists(basename + ".mrcs"):
        extension = ".mrcs"
    elif os.path.exists(basename + ".eer"):
        extension = ".eer"
    elif os.path.exists(basename + ".ccp4"):
        extension = ".ccp4"
    elif os.path.exists(basename + ".dm3"):
        extension = ".dm3"
    elif os.path.exists(basename + ".dm4"):
        extension = ".dm4"
    elif os.path.exists(basename + ".dm"):
        extension = ".dm"
    elif os.path.exists(basename + ".tgz"):
        extension = ".tgz"
    elif os.path.exists(basename + ".bz2"):
        extension = ".bz2"
    elif os.path.exists(basename + ".tbz"):
        extension = ".tbz"
    elif os.path.exists(basename + ".tar.bz2"):
        extension = ".tar.bz2"
    else:
        raise Exception(f"Could not find a valid extension for {basename}")

    # copy raw images to working dir
    raw_name = str(current_path / filename) + extension
    if "z" in extension:
        raw_name = decompress(raw_name, threads=parameters["slurm_tasks"])
        extension = Path(raw_name).suffix
    else:
        shutil.copy2(raw_name, os.getcwd())

    # we can't really deal with dm4's properly, so we just convert to mrc and continue on (not the most efficient, but it works)
    if extension.lower() == ".dm4":
        stem = Path(filename).name
        local_run.run_shell_command(f"{get_imod_path()}/bin/newstack -quiet '{stem}{extension}' '{stem}.mrc'; rm -f '{stem}{extension}'")
        os.remove(stem+extension)
        extension = ".mrc"
        raw_name = stem + extension

    elif extension.lower() == ".eer":
        stem = Path(filename).name
        from pyp.preprocess.core import adjust_eer_frames
        parameters["movie_eer_frames"] = adjust_eer_frames(get_image_dimensions(stem+extension)[2], parameters)
        command = f"{get_imod_path()}/bin/clip flipx -es {parameters['movie_eer_reduce']-1} -ez {parameters['movie_eer_frames']} '{stem}{extension}' '{stem}.mrc'"
        local_run.run_shell_command(command)
        os.remove(stem+extension)
        extension = ".mrc"
        raw_name = stem + extension

    return raw_name, extension

def sprswarm_prologue(project_path, filename, keep=False, skip=False):
    """Set up the working environment and retrieve existing results for an SPR swarm task.

    Mirrors the setup performed at the start of the legacy spr_swarm function so it can
    be shared by the pre-processing, denoising and particle-picking phases (analogous to
    tomoswarm_prologue for tomography).

    Parameters
    ----------
    project_path : str, Path
        Path to main project directory
    filename : str, Path
        Movie filename
    keep : bool
        Whether to keep existing results in local scratch
    skip : bool
        Whether to ignore existing results

    Returns
    -------
    name : str
        Micrograph name
    current_path : Path
        Project directory
    working_path : Path
        Local scratch directory
    parameters : dict
        pyp parameters
    metadata : pyp_metadata.LocalMetadata or None
        Existing metadata (None when skip is True)
    """

    # manage directories
    os.chdir(project_path)

    parameters = project_params.load_parameters()

    # get file name
    name = os.path.basename(filename)

    # set-up working area
    current_path = Path.cwd()

    working_path = Path(os.environ["PYP_SCRATCH"]) / name

    logger.info(f"Running on directory {working_path}")

    if not keep:
        shutil.rmtree(working_path, "True")

    working_path.mkdir(parents=True, exist_ok=True)
    os.chdir(working_path)

    # use this to save intermediate files generated by NN particle picking
    with open("project_folder.txt", "w") as f:
        f.write(project_params.resolve_path(current_path))

    # retrieve available results
    metadata = None

    if "data_set" in parameters:
        dataset = parameters["data_set"]
    elif "stream_session_name" in parameters:
        dataset = parameters["stream_session_name"]
    elif os.path.exists(project_path):
        dataset = os.path.split(project_path)[-1]
    else:
        raise Exception("Unknown dataset or session name")
    load_config_files(dataset, current_path, working_path)
    if not skip:
        load_spr_results(name, parameters, current_path, working_path)

        # convert frame average to 32-bits
        if parameters.get("movie_depth") and os.path.exists(name+".avg"):
            command = "{0}/bin/newstack -quiet -mode 2 '{1}' '{1}~' && mv '{1}~' '{1}'".format(
                get_imod_path(), name + ".avg"
            )
            local_run.run_shell_command(command)

        # unpack pkl file
        metadata = pyp_metadata.LocalMetadata(f"{name}.pkl", is_spr=True)
        # clean entries according to _force in parameters
        metadata.refresh_entries(parameters=parameters, update_virion=False)

        metadata.meta2PYP(path=working_path)

    else:
        logger.info("Ignoring existing results")

    return name, current_path, working_path, parameters, metadata


def sprswarm_epilogue(name, current_path, working_path, parameters, auto_binning, debug=False, keep=False):
    """Store final metadata, update website images and clean up after an SPR swarm task.

    Mirrors the teardown performed at the end of the legacy spr_swarm function so it can
    be shared by the pre-processing, denoising and particle-picking phases (analogous to
    tomoswarm_epilogue for tomography).

    Parameters
    ----------
    name : str
        Micrograph name
    current_path : Path
        Project directory
    working_path : Path
        Local scratch directory
    parameters : dict
        pyp parameters
    auto_binning : int
        Binning factor used to generate the thumbnail
    debug : bool
        Whether to skip saving results to the project directory
    keep : bool
        Whether to keep results in local scratch
    """

    # store binning factor in CTF metadata
    ctf = np.loadtxt(f"{name}.ctf")
    ctf[11] = auto_binning
    np.savetxt("{}.ctf".format(name), ctf)

    # save average as mrc file
    if not os.path.exists(name + ".mrc") or not os.path.samefile(name + ".avg", name + ".mrc"):
        if parameters.get("movie_depth"):
            for file in [name + ".avg", name + "_half1.mrc", name + "_half2.mrc"]:
                if os.path.exists(file) and get_image_mode(file) != 12:
                    logger.info(f"Converting {file} to 16-bits")
                    command = "{0}/bin/newstack -quiet -mode 12 '{1}' '{2}~' && mv '{2}~' '{2}'".format(
                        get_imod_path(), file, Path(file).stem + ".mrc"
                    )
                    local_run.run_shell_command(command)
        elif os.path.exists(name + ".avg"):
            shutil.copy2(name + ".avg", name + ".mrc")
    else:
        logger.info("The average and the output are the same file, this is probably because the raw data has no frames")

    # save results
    if not debug:

        # pack all metadata into one pickle file
        data = pyp_metadata.LocalMetadata(f"{name}.pkl", is_spr=True)
        data.loadFiles()

        has_frames = len(data.data.get("drift")) > 1 if "drift" in data.data.keys() else False
        if Web.exists:
            save_spr_results_lean(name, parameters, current_path, has_frames=has_frames)
        else:
            save_spr_results(name, parameters, current_path, has_frames=has_frames)

        save_micrograph_to_website(name)

    # clean-up
    if not keep:
        shutil.rmtree(working_path)


def publish_imported_item(project_path, filename, is_spr):
    """Publish one micrograph/tilt-series of an import block without re-processing it.

    The import already linked the source's raw, mrc, webp and pkl files into this block,
    so frame averages, tilt-series alignments, tomograms and sub-volumes from the source
    are reused as they are. Only the metadata stored in the pkl file is sent to the website.

    Returns False (and leaves everything untouched) when this is not a lightweight import
    or the source has no metadata for this item, so the caller falls back to processing it.
    """

    project_path = Path(project_params.resolve_path(project_path))
    parameters = project_params.load_pyp_parameters(project_path)
    if not parameters or not is_lightweight_import(parameters):
        return False

    name = os.path.basename(filename)
    pkl_file = project_path / "pkl" / f"{name}.pkl"
    if not pkl_file.exists():
        logger.warning(f"No source metadata found for {name}, processing it from scratch")
        return False

    metadata = pyp_metadata.LocalMetadata(str(pkl_file), is_spr=is_spr)
    web_metadata = None if is_spr else metadata.data.get("web")
    if not is_spr and web_metadata is None:
        logger.warning(f"Source metadata for {name} has no tilt-series summary, processing it from scratch")
        return False

    if project_params.imports_without_particles(parameters):
        # Keep this block's own copy of the metadata without the source's particles.
        # write() replaces the link to the source with a file, so the source is untouched.
        for key in project_params.PARTICLE_METADATA_KEYS:
            metadata.data.pop(key, None)
        if web_metadata is not None:
            web_metadata = {
                key: value for key, value in web_metadata.items()
                if key not in project_params.PARTICLE_WEB_KEYS
            }
            metadata.data["web"] = web_metadata
        metadata.write()

    # meta2PYP writes some files (e.g. the tilt-series radial average) in the layout the
    # website expects only when parameters are set. refresh_entries() would also do this,
    # but it can rewrite the pkl, which here is a link into the source. Set them only
    # after the write above, which would otherwise also record gain references.
    metadata.parameters = parameters

    working_path = Path(os.environ["PYP_SCRATCH"]) / name
    shutil.rmtree(working_path, ignore_errors=True)
    working_path.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    try:
        os.chdir(working_path)
        logger.info(f"Reusing existing results for {name} from the import source")
        if is_spr:
            metadata.meta2PYP(path=working_path)
            save_micrograph_to_website(name)
        else:
            metadata.meta2PYP(path=working_path, data_path=str(project_path / "raw") + "/")
            save_tiltseries_to_website(name, web_metadata)
    finally:
        os.chdir(cwd)
        shutil.rmtree(working_path, ignore_errors=True)

    return True


@timer.Timer(
    "spr_swarm", text="Total time elapsed (spr_swarm): {}", logger=logger.info
)
def spr_swarm(project_path, filename, debug = False, keep = False, skip = False ):
    """Main workhorse function for SPR. Performs preprocessing, frame alignment, merging,
    ctf estimation, denoising, particle detection and extraction.

    The work is organized into three phases that are selected via the ``micromon_block``
    parameter so the operations can be run independently from separate blocks (similar to
    the tomography swarm functions which share tomoswarm_prologue/tomoswarm_epilogue):

    1. pre-processing (sp-pure-preprocessing): movie-frame alignment + CTF estimation
    2. denoising (sp-denoising-eval): eval a denoising model using Topaz
    3. particle picking (sp-picking)

    The legacy combined block (sp-preprocessing) and any other block run frame alignment,
    CTF estimation and particle picking together. Common set-up and tear-down logic is
    shared through sprswarm_prologue and sprswarm_epilogue.

    Pseudo code
    -----------
	dbase.pull()
    image.read_2d()
        image.import()
		image.gain_correct()
		image.remove_xrays()
	align.frame_alignment()
	merge.merge_2d() [implicit]
	ctf.ctffind_2d()
	particle.detect_2d()
	particle.extract_2d()
	dbase.push()

    Parameters
    ----------
    project_path : str, Path
        Path to main project directory
    filename : str, Path
        Movie filename
    debug : bool
        Whether to save results to storage/database
    keep : bool
        Whether to keep results in scratch
    skip : bool
        Whether to ignore existing results
    """

    if not skip and publish_imported_item(project_path, filename, is_spr=True):
        return

    # set-up working area and retrieve existing results
    name, current_path, working_path, parameters, metadata = sprswarm_prologue(
        project_path, filename, keep=keep, skip=skip
    )

    # determine which phases to run based on the micromon block:
    # - sp-pure-preprocessing: frame alignment + CTF estimation only
    # - sp-denoising:          denoising only
    # - sp-picking:            particle picking only
    # - sp-preprocessing (legacy) and any other block: frame alignment + CTF + particle picking
    # note: for the denoising and picking blocks the frame alignment and CTF estimation steps
    # below are skipped automatically since valid results are loaded from the parent block
    block = parameters.get("micromon_block", "")
    is_denoising = block == "sp-denoising-eval"
    is_picking = block == "sp-picking"
    is_pure_preprocessing = block == "sp-pure-preprocessing"
    do_picking = is_picking or ( not is_denoising and not is_pure_preprocessing )

    # align, pick, extract              -> image_boxed.png                        \__ montage
    # periodogram averaging, ctffind3   -> powers.png + radial.png + ctffind3.png /

    parameters_copy = parameters.copy()

    # ali step
    if not parameters["movie_force"] and project_params.spr_is_done(name) and os.path.exists(f"{name}.avg"):
        logger.info("Skipping frame alignment and using existing frame displacements")
        aligned_average = mrc.read(f"{name}.avg")
    else:
        with timer.Timer(
            "prepare_files", text="Copy raw and gain took: {}", logger=logger.info
        ):
            raw_name, extension = get_input_micrograph(current_path, filename, parameters)

        dims = get_image_dimensions(raw_name)
        expected_frames = preprocess.frames_after_eer_grouping(raw_name, dims[-1], parameters)
        xf_rows = preprocess.frame_alignment_rows(name + ".xf") if os.path.exists(name + ".xf") else None
        if xf_rows is not None and xf_rows != expected_frames:
            logger.warning(
                f"Frame alignments for {name} have {xf_rows} frames but the movie has {expected_frames} after EER grouping. Re-aligning."
            )
            os.remove(name + ".xf")
            xf_rows = None
        if xf_rows is not None and not os.path.exists(f"{name}.avg"):
            preprocess.regenerate_average_quick(
                name,
                parameters,
                dims,
                [raw_name],
                project_dir=str(current_path),
            )
            aligned_average = mrc.read(f"{name}.avg")
        else:
            with timer.Timer(
                "movie_alignment", text="Movie frame alignment took: {}", logger=logger.info
            ):
                # check raw image is movie or not
                frame_num = get_image_dimensions(raw_name)[-1]
                if frame_num == 1:
                    # TIFF and other non-MRC singles must be converted; mrc.read cannot parse them.
                    # Mode 12 (half-precision MRC) is promoted to float32. Other MRC files are linked.
                    stage_single_frame_average(name + extension, name + ".avg")
                    # assuming gain corrected for single frame image
                    aligned_average = mrc.read(name + ".avg")
                    # saving a xf file with 0 shifts for x, y
                    xfshifts = np.zeros((1, 6))
                    xfshifts[:, 0] = 1
                    xfshifts[:, 3] = 1
                    np.savetxt(name + ".xf", xfshifts, newline="", fmt="%13.7f")
                else:

                    if parameters.get("gain_reference"):
                        x, y, _ = get_image_dimensions(name + extension)
                        _, gain_reference_file = get_gain_reference(
                            parameters, x, y,
                            micrograph=name, project_dir=str(current_path),
                        )
                        if gain_reference_file and os.path.exists(gain_reference_file):
                            parameters["gain_reference"] = os.path.join(
                                os.getcwd(), gain_reference_file,
                            )
                            parameters["gain_rotation"] = 0
                            parameters["gain_flipv"] = parameters["gain_fliph"] = False
                        else:
                            parameters["gain_reference"] = None
                    logger.info("Aligning frames using: " + parameters['movie_ali'])
                    aligned_average = align.align_movie_frames(
                        parameters, name, extension
                    )

    if parameters.get("movie_generate_halves") and not ( os.path.exists(name + "_half1.mrc") and os.path.exists(name + "_half2.mrc") ):
        from pyp.merge.core import generate_half_micrographs
        if not os.path.exists(name + extension):
            raw_name, extension = get_input_micrograph(current_path, filename, parameters)
            shutil.copy2(raw_name, os.getcwd())
        generate_half_micrographs(raw_name, parameters_copy)

    auto_binning = align.generate_thumbnail(aligned_average, name, parameters)

    # ctf estimation step
    mpiF = []
    mpiARG = []
    if not parameters["ctf_force"] and ctf_mod.is_done(metadata.data, parameters, name=name, project_dir=current_path):
        logger.info("Skipping CTF estimation and using existing CTF parameters")
        ctf = np.loadtxt(f"{name}.ctf")

        # retrieve parameters if they were not set
        parameters = ctf_utils.update_pyp_params_using_ctf(parameters, ctf, save=False)

        # retrieve movie frames if we are doing movie processing
        if (
            "extract_fmt" in parameters.keys() and ( "relion_frames" in parameters["extract_fmt"]
            or "local" in parameters["extract_fmt"] )
        ):
            logger.info("Retrieving frames for movie processing")
            # TODO: a very costly way to read dims, can get from .ctf
            # x, y, z
            dims = ctf[6:9]

    else:
        # ctf = ctf_mod.ctffind4_quad(
        #    name, aligned_average, parameters, save_ctf=True, movie=0
        # )
        ctf_args = [(name, aligned_average, parameters, True, 0)]
        mpiF.append(ctf_mod.ctffind4_quad)
        mpiARG.append(ctf_args)
        # pctf = multiprocessing.Process(group=None,target=ctf_mod.ctffind4_quad, args=ctf_args)
        # pctf.start()
        
        if parameters["detect_method"] == "amyloid":
            mpi.submit_function_to_workers(mpiF, mpiARG)
            mpiF = []
            mpiARG = []

    actual_pixel = float(parameters["scope_pixel"]) * float(parameters["data_bin"])

    if is_denoising:
        # === denoising phase ===
        output = topaz.topaz_spr_denoise(name, parameters, raw_rec_location=Path.cwd(), working_path=working_path, training=False)
        align.generate_thumbnail(mrc.read(output), name + '_den', parameters)

    elif do_picking:
        # === particle picking phase ===
        # sp-picking: only re-pick when detect_force is set (param change / explicit
        # force). Missing boxes alone must not trigger a re-run of this block.
        # Other blocks: also pick when no coordinates exist yet (first-time run).
        should_pick = parameters["detect_force"] or (
            not is_picking and detect.is_required(parameters, name)
        )
        if (
            should_pick
            and parameters["detect_method"] != "pyp-train"
            and parameters["detect_method"] != "none"
        ):
            detect_args = [(name, aligned_average, parameters, actual_pixel)]
            mpiF.append(detect.pick_particles)
            mpiARG.append(detect_args)
        else:
            logger.info("Skipping particle picking and using existing positions, generating boxx from box files")
            if "extract_box" in parameters and parameters["extract_box"] > 0 and "extract_bin" in parameters:
                size = parameters["extract_box"] * parameters["extract_bin"]
            else:
                size = 0
            inside = 1
            selection = parameters["extract_cls"] = 0
            particles = name + ".box"
            if os.path.exists(particles):
                coord = np.loadtxt(name + ".box", ndmin=2)
                # box files top-left corner x, y, x-size, y-size
                if coord.shape[0] > 0:
                    sel_col = np.zeros((coord.shape[0], 2))
                    sel_col[:, 0] = inside
                    sel_col[:, 1] = selection

                    if coord.shape[1] > 2:
                        coord[:, 0] = coord[:, 0] + coord[:, 2]/2 - size/2 
                        coord[:, 1] = coord[:, 1] + coord[:, 2]/2 - size/2
                        coord[:, 2] = size
                        coord[:, 3] = size
                        boxx = np.hstack((coord, sel_col))
                    else:
                        size_col = np.full((coord.shape[0], 2), size)
                        coord[:, 0] = coord[:, 0] - size/2 
                        coord[:, 1] = coord[:, 1] - size/2
                        boxx = np.hstack((coord, size_col, sel_col))

                    np.savetxt(name + ".boxx", boxx, fmt='%.02f', delimiter='\t')
                else:
                    logger.warning("No particles from box for image " + name)
            else:
                logger.warning("No particles from box for image " + name)

    if len(mpiF) > 0:
        mpi.submit_function_to_workers(mpiF, mpiARG)

    # store final metadata, update website images and clean up
    sprswarm_epilogue(name, current_path, working_path, parameters, auto_binning, debug=debug, keep=keep)

@timer.Timer(
    "tomo_swarm", text="Total time in tomo_swarm {} seconds", logger=logger.info
)
def tomo_swarm(project_path, filename, debug = False, keep = False, skip = False ):
    """Main workhorse function for TOMO. Performs preprocessing (includes frame alignment),
    tilt-series alignment, ctf estimation & correction, TOMO reconstruction,
    particle detection and extraction.

    Pseudo code
    -----------
	dbase.pull()
	image.read_3d()
    for tilt in tilt_series:
        image.read_2d()
        image.import()
        image.gain_correct()
        image.remove_xrays()
        align.frame_alignment()
        merge.merge_2d()
    align.tilt_alignment()
    ctf.ctffind_tomo_estimate()
    ctf.ctffind_tomo_correct()
    merge.reconstruct_tomo()
    particle.detect_3d()
    particle.extract_3d()
    dbase.push()

    Parameters
    ----------
    project_path : str, Path
        Path to main project directory
    filename : str, Path
        Movie filename
    debug : bool
        Whether to save results to storage/database
    keep : bool
        Whether to keep results in scratch
    skip : bool
        Whether to ignore existing results
    """

    if not skip and publish_imported_item(project_path, filename, is_spr=False):
        return

    project_path = project_params.resolve_path(project_path)
    filename = project_params.resolve_path(filename)

    # manage directories
    os.chdir(project_path)

    parameters = project_params.load_pyp_parameters()

    # get file name
    name = os.path.basename(filename)
    # Per-series movie file settings, before a combined stack forces no frames.
    project_params.apply_movie_parameters_for_series(
        name, parameters, project_dir=project_path,
    )

    # set-up working area
    current_path = Path.cwd()

    working_path = Path(os.environ["PYP_SCRATCH"]) / name

    logger.info(f"Using temporary folder {working_path}")

    if not keep:
        shutil.rmtree(working_path, "True")

    working_path.mkdir(parents=True, exist_ok=True)
    os.chdir(working_path)

    metadata = None

    # use this to save intermediate files generated by NN particle picking
    with open("project_folder.txt", "w") as f:
        f.write(project_params.resolve_path(current_path))

    t = timer.Timer(text="Retrieving files took: {}", logger=logger.info)
    t.start()
    # retrieve available results
    if "data_set" in parameters:
        dataset = parameters["data_set"]
    elif "stream_session_name" in parameters:
        dataset = parameters["stream_session_name"]
    elif os.path.exists(project_path):
        dataset = os.path.split(project_path)[-1]
    else:
        raise Exception("Unknown dataset or session name")
    load_config_files(dataset, current_path, working_path)
    if not skip:
        load_tomo_results(name, parameters, current_path, working_path)

        if parameters.get("tomo_rec_depth") and "tomo-import" not in parameters.get("micromon_block"):
            if os.path.exists(name + ".rec") and get_image_mode(name + ".rec") != 2:
                logger.info("Converting tomogram to 32-bits")
                command = "{0}/bin/newstack -quiet -mode 2 {1} {1}~ && mv {1}~ {1}".format(
                    get_imod_path(), name + ".rec"
                )
                local_run.run_shell_command(command)

        if parameters["tomo_vir_method"] != "none" and os.path.exists("virion_thresholds.next") and os.stat("virion_thresholds.next").st_size > 0:
            # virion exlusion input from website
            seg_thresh = np.loadtxt("virion_thresholds.next", dtype=str, ndmin=2)
            TS_seg = seg_thresh[seg_thresh[:, 0] == name]
            if np.all(TS_seg[:, -1].astype(int) == 1):
                # defaut segmentation threshold
                updating_virion = False
            else:
                logger.info("Virion segmentation thresholds changed, will re-pick particles")
                updating_virion = True
                logger.info("Removing virion spike txt files")
                [ os.remove(f) for f in glob.glob( os.path.join(current_path, "sva", name + "*_cut.txt") ) ]
                [ os.remove(f) for f in glob.glob( os.path.join(working_path, name + "*_cut.txt") ) ]

        else:
            updating_virion = False

        # unpack pkl file
        if os.path.exists(f"{name}.pkl"):

            metadata_object = pyp_metadata.LocalMetadata(f"{name}.pkl", is_spr=False)

            # clean entries based on _force in parameters
            metadata_object.refresh_entries(parameters, update_virion=updating_virion)

            metadata = metadata_object.data

            if "tomo_rec_force" in parameters and parameters["tomo_rec_force"]:
                
                logger.info(
                    f"Tomogram will be recomputed"
                )
                if "gold" in metadata.keys():
                    del metadata["gold"]

            # convert metadata to files
            metadata_object.meta2PYP(path=working_path,data_path=os.path.join(current_path,"raw/"))

        # convert nextpyp coordinates to imod model
        new_angles = np.array([])
        if os.path.exists(f"{name}_exclude_views.next"):
            if os.path.getsize(f"{name}_exclude_views.next") > 0:
                # convert next file to imod model
                com = f"{get_imod_path()}/bin/point2model {name}_exclude_views.next {name}_exclude_views.mod -scat"
                local_run.run_shell_command(com)
                shutil.copy2(name+"_exclude_views.mod",name+"_exclude_views_manual.mod")
                new_angles = np.sort(np.loadtxt(f'{name}_exclude_views.next',ndmin=2)).astype('int')[:,2]+1
            elif os.path.exists(f"{name}_exclude_views.mod"):
                os.remove(f"{name}_exclude_views.mod")

        # detect if there were changes in the excluded tilts
        if metadata and 'exclude' in metadata:
            angles = np.sort(metadata.get('exclude').to_numpy()[:,1].astype('int') + 1)
        else:
            angles = np.array([])
        
        # detect if there were changes in the excluded tilts
        if metadata and 'exclude_manual' in metadata:
            previous_manual_angles = np.sort(metadata.get('exclude_manual').to_numpy()[:,1].astype('int') + 1)
        else:
            previous_manual_angles = np.array([])

        if "preprocessing" in parameters.get("micromon_block") and not np.array_equal(np.sort(previous_manual_angles), np.sort(new_angles)):
            logger.warning(f"Manually excluded tilts changed from: {previous_manual_angles} to: {new_angles}. Tilt-series will be re-aligned!")
            parameters["tomo_rec_force"] = True
            parameters["tomo_mem_force"] = True
            parameters["tomo_denoise_force"] = True
            parameters["tomo_ali_force"] = True
            parameters["ctf_force"] = True
            if "ali" in metadata.keys():
                del metadata["ali"]
            if "tlt" in metadata.keys():
                del metadata["tlt"]

    else:
        logger.info("Ignoring existing results")

    t.stop()

    # MissAlign infer: Warp staging symlinks the upstream .rec / _bin.ali into this
    # block's mrc/, so tomo_is_done() is True. Force alignment/reconstruction here,
    # *before* read_tilt_series(), so need_mrc_retrieval also builds the per-tilt
    # *_square.mrc stacks that generate_aligned_tiltseries() needs.
    if parameters.get("micromon_block") == "tomo-missalign-infer":
        parameters["tomo_ali_force"] = True
        parameters["tomo_rec_force"] = True

    # Read tilt-series (and imaging parameters)

    # if we already have the combined tilt-series, use that instead of the raw data
    if not os.path.exists(name+".mrc"):
        [
            x,
            y,
            scope_pixel,
            scope_voltage,
            scope_mag,
            tilt_axis,
            tilt_metadata,
        ] = preprocess.read_tilt_series(
            str(current_path / filename),
            parameters,
            metadata,
            current_path=current_path,
            working_path=working_path,
            project_path=project_path,
        )
    else:
        parameters['movie_no_frames'] = True
        shutil.copy( name + ".tlt", name + ".rawtlt")
        [
            x,
            y,
            scope_pixel,
            scope_voltage,
            scope_mag,
            tilt_axis,
            tilt_metadata,
        ] = preprocess.read_tilt_series(
            name,
            parameters,
            metadata,
            current_path=current_path,
            working_path=working_path,
            project_path=project_path,
        )

    # remove x-rays
    if 'movie_no_frames' in parameters and parameters['movie_no_frames'] and "gain_remove_hot_pixels" in parameters and parameters["gain_remove_hot_pixels"]:
        preprocess.remove_xrays_from_file(name)
    else:
        os.symlink(name + ".mrc", name + ".st")

    parameters = ctf_utils.update_pyp_scope_params(
        parameters, scope_pixel, scope_voltage, scope_mag, save=False
    )

    # binned reconstruction
    binning = parameters["tomo_rec_binning"]

    # TODO: write description
    if os.path.exists("IMOD/%s.zfac" % name):
        zfact = "-ZFACTORFILE IMOD/%s.zfac" % name
    else:
        zfact = ""

    # determine excluded views from user input
    exclude_views = merge.do_exclude_views(name)
    if len(exclude_views) > 0:
        logger.warning(f"The following manually selected tilts will be excluded: {exclude_views.split(' ')[-1]}")

    # tilt-series alignment
    if parameters.get("micromon_block") == "tomo-missalign-infer":
        # Alignments were refined by the dataset-level missaligninfer job into ali/
        logger.info("Loading MissAlign-refined tilt-series alignments")
        missalign_tools.load_missalign_alignments_for_series(
            name, Path("."), project_path=project_path
        )
        # Warp staging symlinks the upstream .rec / _bin.ali into this block's mrc/,
        # so tomo_is_done() would skip both steps and keep the pre-MissAlign outputs.
        # Force regeneration with the refined alignments (save_results replaces the
        # symlinks with real files, leaving the upstream block untouched).
        parameters["tomo_ali_force"] = True
        parameters["tomo_rec_force"] = True
        if missalign_tools.missalign_export_enabled(parameters):
            parameters["tomo_ali_export"] = True
        # per-iteration optimization loss, reported to the website with this series
        try:
            missalign_loss = missalign_tools.collect_missalign_loss(name, project_path)
        except Exception as exc:
            logger.warning(f"Could not read MissAlign loss for {name}: {exc}")
            missalign_loss = None
        if missalign_loss:
            tilt_metadata["missalign_loss"] = missalign_loss
            logger.info(
                "MissAlign loss for {}: decreased by {:.4f} over {} iterations ({} steps)".format(
                    name,
                    missalign_loss["improvement"],
                    len(missalign_loss["iterations"]),
                    missalign_loss["steps"],
                )
            )
        additional_exclude_views = exclude_views
    elif project_params.tiltseries_align_is_done(metadata):
        logger.info("Using existing tilt-series alignments")
        additional_exclude_views = exclude_views
    else:
        additional_exclude_views = align.align_tilt_series(name,parameters=parameters,rotation=tilt_axis,excluded_views=exclude_views)

    # save newly excluded views to .mod file, if needed
    if len(exclude_views) != len(additional_exclude_views):
        
        # get excluded indexes from string containing -EXCLUDELIST2 option
        exclude_views_indexes = sorted(list(map(int,additional_exclude_views.split(" ")[1].split(','))))
        
        # re-format indexes into 2D matrix (same format as one used by the website)
        exclude_views_coordinates = np.zeros((len(exclude_views_indexes),3),dtype=int)
        
        # indexes start at 0, so we substract 1
        exclude_views_coordinates[:,-1] = np.array(exclude_views_indexes) - 1
        
        # save matrix into temporary file so we can convert indexes to .imod model
        np.savetxt(name+"_exclude_views.next", exclude_views_coordinates)
        com = f"{get_imod_path()}/bin/point2model {name}_exclude_views.next {name}_exclude_views.mod -scat"
        local_run.run_shell_command(com)
        os.remove(name+"_exclude_views.next")
        
        # use new list of excluded views from now on
        exclude_views = additional_exclude_views
    
    # generate full-size aligned tiltseries only if we do not yet have binned tomogram OR 
    # we need .ali for either sub-volume or virion extraction
    tilt_metadata["tilt_axis_angle"] = get_tilt_axis_angle(name)
    logger.info(f"Detected tilt-axis angle: {tilt_metadata['tilt_axis_angle']} degree(s)")

    # Resize aligned tilt-seres depending on tilt-axis orientation
    if tilt_metadata["tilt_axis_angle"] % 180 > 45 and tilt_metadata["tilt_axis_angle"] % 180 < 135 and not parameters.get("tomo_ali_square") and x != y:
        x, y = y, x
        logger.info(f"Resizing aligned tilt-series to {x:,} x {y:,} to accomodate tilt-axis orientation")

    # force generation of aligned tilt-series for sessions since we aren't using the force parameters in this case
    parameters["detect_force"] = preprocess.need_recalculation_for_sessions(name,parameters)
    
    from pyp.detect import topaz, tomo_subvolume_extract_is_required, tomo_virions_need_tiltseries

    # same virion conditions as need_mrc_retrieval in read_tilt_series, which built the frame averages
    virions_need_tiltseries = tomo_virions_need_tiltseries(parameters, name)

    if not merge.tomo_is_done(name, os.path.join(project_path, "mrc")) or \
        ( parameters["tomo_vir_method"] != "none" and parameters["detect_force"] and virions_need_tiltseries ) or \
        ( parameters["tomo_vir_force"] and virions_need_tiltseries ) or \
        parameters["tomo_rec_force"] or \
        ( not os.path.exists(os.path.join(project_path,"sva",name+"_stack.mrc")) and parameters.get("class2d_enable") and parameters.get("micromon_block") not in ("tomo-session", "tomo-merge", "tomo-merge-particles") ) or \
        tomo_subvolume_extract_is_required(parameters) or \
        ( detect.tomo_vir_is_required(parameters) and virions_need_tiltseries ) or \
        not ctf_mod.is_done(metadata, parameters, name=name, project_dir=current_path):

        t = timer.Timer(text="Apply alignment to tiltseries took: {}", logger=logger.info)
        t.start()
        generate_aligned_tiltseries(name, parameters, x, y)
        t.stop()

    # Refined tilt angles
    tltfile = f"{name}.tlt"
    tilt_angles = np.loadtxt(tltfile) if os.path.exists(tltfile) else metadata["tlt"].to_numpy()

    exclude_virions = merge.do_exclude_virions(name)
    if len(exclude_virions) > 0:
        # redo spike picking
        [ os.remove(f) for f in glob.glob( os.path.join(current_path, name + "_vir????_cut.txt") ) ]
        logger.info("Excluded virions list from mod file:")
        logger.info(exclude_virions)

    # transfer over sub-tomogram extraction settings to tomo_rec
    if parameters.get("micromon_block") in ("tomo-picking", "tomo-particles-eval", "tomo-picking-open", "tomo-picking-closed", "tomo-subvol-extract", "tomo_subvol_extract") and not parameters.get("tomo_ext_default") and parameters.get("tomo_ext_fmt") != "none":
        keys = sorted([ k for k in parameters.keys() if k.startswith("tomo_ext_") and k.replace("tomo_ext_","tomo_rec_") in parameters.keys() ])
        for k in keys:
            logger.debug(f"Setting parameter {k.replace('tomo_ext_','tomo_rec_')} to {parameters[k]}")
            parameters[k.replace("tomo_ext_","tomo_rec_")] = parameters[k]

    # Reconstruction options # -RADIAL 0.125,0.15, -RADIAL 0.25,0.15 (autoem2), 0.35,0.05 (less stringent)
    tilt_options = merge.get_tilt_options(parameters,exclude_views)

    # Run the following steps in parallel
    # 1. per-tilt CTF estimation
    # 2. tomogram reconstruction
    mpi_funcs, mpi_args = [ ], [ ]

    # produce binned tomograms
    need_recalculation = parameters["tomo_rec_force"]
    need_half_tomogram_recalculation = False
    if not merge.tomo_is_done(name, os.path.join(project_path, "mrc")) or need_recalculation:
        mpi_funcs.append(merge.reconstruct_tomo)
        mpi_args.append( [(parameters, name, x, y, binning, zfact, tilt_options, need_recalculation)] )
        need_half_tomogram_recalculation = True
        need_recalculation = parameters["tomo_rec_erase_fiducials"]

    ctffind_tilt = False
    if ctf_mod.is_required_3d(parameters):
        if ctf_mod.is_done(metadata,parameters, name=name, project_dir=current_path):
            logger.info("Using existing CTF estimation")
            ctf = metadata["global_ctf"].to_numpy()
        else:
            # per-tilt CTF estimation
            ctf, ctffind_tilt_args = ctf_mod.ctffind_tomo_estimate(name, parameters)
            if len(ctffind_tilt_args) > 0:
                ctffind_tilt = True
                mpi_funcs.append(ctf_mod.ctffind_tilt_multiprocessing)
                mpi_args.append(ctffind_tilt_args)

        # write global ctf file
        ctf[6] = x
        ctf[7] = y
        ctf[8] = parameters['tomo_rec_thickness'] + parameters['tomo_rec_thickness'] % 2
        ctf[11] = parameters['tomo_rec_binning']
        # ctf[12] (estimated resolution) is updated from the per-tilt CTF fits below

        binning = parameters['tomo_rec_binning']
        size_x = round(x / binning)
        size_x -= size_x % 2
        size_y = round(y / binning)
        size_y -= size_y % 2
        thickness = round(parameters['tomo_rec_thickness'] / binning)
        thickness -= thickness % 2
        ctf[13] = plot.calculate_z_binning_from_size(size_x,size_y,thickness)
        np.savetxt("{}.ctf".format(name), ctf)

    if len(mpi_funcs) > 0:
        if need_half_tomogram_recalculation and ctffind_tilt:
            message = "Tomogram reconstruction + per-tilt CTF estimation took: {}"
        elif need_half_tomogram_recalculation:
            message = "Tomogram reconstruction took: {}"
        else:
            message = "Per-tilt CTF estimation took: {}"
        t = timer.Timer(text=message, logger=logger.info)
        t.start()
        mpi.submit_function_to_workers(mpi_funcs, mpi_args)
        t.stop()

    if ctffind_tilt:
        if parameters["ctf_tilt_axis_known"]:
            input_tilt_axis = parameters["ctf_tilt_axis"]
        else:
            input_tilt_axis = parameters["scope_tilt_axis"]
        ctf_mod.detect_handedness_tilt_range(name=name,
                                             input_tilt_axis=input_tilt_axis,
                                             tilt_angles=tilt_angles, 
                                             lower_tilt=parameters["ctf_handedness_mintilt"], 
                                             upper_tilt=parameters["ctf_handedness_maxtilt"],
                                             ctffind4=parameters.get("ctf_method") == "ctffind4")


    # package CTF metadata into dictionary
    ctf_profiles = {}
    ctf_values = {}
    all_defocus = []
    for index in range(len(tilt_angles)):
        profile_file = "%s_%04d_ctffind4_avrot.txt" % ( name, index )
        if os.path.exists(profile_file):
            ctf_profiles[index] = np.nan_to_num(np.loadtxt( profile_file, comments="#"))
        values_file = "%s_%04d.txt" % ( name, index )
        if os.path.exists(values_file):
            ctf_values[index] = np.nan_to_num(np.loadtxt( values_file, comments="#"))
            all_defocus.append(ctf_values[index][1])
            all_defocus.append(ctf_values[index][2])
    median_defocus = str(np.median(np.array(all_defocus)))
    with open(name+"_mean_defocus.txt",'w') as outf:
        outf.write(median_defocus)
    tilt_metadata["ctf_values"] = ctf_values
    tilt_metadata["ctf_profiles"] = ctf_profiles

    # report tilt-series resolution as the per-tilt CTF fit resolution at the tilt closest to 0 degrees
    if ctf_mod.is_required_3d(parameters) and len(ctf_values) > 0:
        tilt_res = {i: float(v[5]) for i, v in ctf_values.items() if np.size(v) > 5 and v[5] > 0}
        if tilt_res:
            flat_tilts = np.ravel(tilt_angles)
            zero_tilt = min(tilt_res, key=lambda i: abs(float(flat_tilts[i])))
            ctf[12] = tilt_res[zero_tilt]
            np.savetxt("{}.ctf".format(name), ctf)
            logger.info(f"Estimated CTF resolution (tilt {float(flat_tilts[zero_tilt]):.1f} degrees) = {tilt_res[zero_tilt]:.2f} A")

    # erase fiducials if needed
    if need_recalculation:

        merge.reconstruct_tomo(parameters, name, x, y, binning, zfact, tilt_options, force=True, erase_fiducials=True)

    # calculate/re-calculate half-tomograms, if needed
    if (
        need_half_tomogram_recalculation and parameters.get("tomo_rec_generate_halves")
        and parameters.get("micromon_block") not in ("tomo-merge", "tomo-merge-particles")
        or merge.half_tomograms_missing(name, parameters, project_path)
    ):
        merge.reconstruct_tomo_halves( name, parameters, project_path=project_path )

    # link binned tomogram to local scratch in case we need it for particle picking
    if not os.path.exists(f"{name}.rec"):
        symlink_relative(os.path.join(project_path, "mrc", f"{name}.rec"), f"{name}.rec")

    if parameters.get("micromon_block") == "tomo-particles-eval":
        if os.path.exists(name+".spk"):
            os.remove(name+".spk")
        parameters["tomo_spk_method"] = "pyp-eval"

    # virion segmentation and surface-constrained particle picking
    if parameters.get("micromon_block") == "tomo-segmentation-closed" or parameters.get("micromon_block") == "tomo-picking-closed":
        
        # use spike radius as virion radius
        if (
            parameters.get("micromon_block") == "tomo-picking-closed"
        ):
            parameters["tomo_spk_rad"] = parameters["tomo_srf_detect_rad"]
        
        elif (
            parameters.get("micromon_block") == "tomo-segmentation-closed" 
            and parameters["tomo_spk_rad"] == 0
        ):
            parameters["tomo_spk_rad"] = parameters["tomo_srf_detect_rad"]

    # map new to old parameters during virion detection
    if parameters.get("micromon_block") == "tomo-picking":
        if parameters["tomo_pick_method"] not in ("virions", "pytom", "warp"):
            parameters["tomo_spk_method"] = parameters["tomo_pick_method"]
        # use spike radius as virion radius
        if parameters.get("tomo_pick_method") == "virions":
            parameters["tomo_spk_rad"] = parameters["tomo_vir_rad"] = parameters["tomo_spk_vir_rad"] = parameters["tomo_pick_vir_rad"]
        elif parameters.get("tomo_pick_method") == "manual":
            parameters["tomo_spk_rad"] = parameters["tomo_vir_rad"] = parameters["tomo_spk_vir_rad"] = parameters["tomo_pick_rad"]
    elif parameters.get("micromon_block") == "tomo-segmentation-closed" and ( parameters.get("tomo_pick_method") == "manual" or parameters.get("tomo_pick_method") == "import" ) or parameters.get("micromon_block") == "tomo-picking-closed" and parameters["tomo_vir_rad"] == 0:
        parameters["tomo_vir_rad"] = parameters["tomo_spk_vir_rad"] = parameters["tomo_pick_rad"]
    elif parameters.get("micromon_block") == "tomo-picking-closed" and parameters.get("tomo_pick_method") == "manual":
        parameters["tomo_pick_vir_rad"] = parameters["tomo_vir_rad"] = parameters["tomo_spk_vir_rad"] = parameters["tomo_pick_rad"]

    # if in sessions or legacy pre-processing, run tomogram denoising and/or segmentation
    denoise_branch = None
    if parameters.get("micromon_block") == "tomo-preprocessing" or parameters.get("micromon_block") == "":

        # pack all metadata we have so far and save into a pickle file
        local_metadata = pyp_metadata.LocalMetadata(f"{name}.pkl", is_spr=False)
        local_metadata.loadFiles()

        # detection/extraction only read the raw tomogram here, so denoising + segmentation (GPU)
        # can run in a child process while the CPUs do particle detection and extraction
        overlap, reason = denoising_can_overlap_detection(name, parameters)
        if overlap:
            logger.info("Running denoising/segmentation in parallel with particle detection")
            # read the GPU type now: the forked child must not call into CUDA itself
            cuda_info.get_compute_capability()
            branch_dir = prepare_denoise_segment_dir(name, working_path)
            denoise_branch = background.start(
                denoise_and_segment, (name, project_path, branch_dir, parameters), branch_dir, DENOISE_SEGMENT_LABEL
            )
        elif _denoising_pending(name, parameters) or _segmentation_pending(name, parameters):
            logger.info(f"Running denoising/segmentation before particle detection: {reason}")
            denoise_and_segment(name, project_path, working_path, parameters)

        # if in sessions, set information for particle extraction according to current 2D classification settings
        if parameters.get("micromon_block") == "" and parameters.get("class2d_enable"): 
            parameters["tomo_ext_fmt"] = "3DAVG"
            parameters["tomo_ext_box"] = parameters["class2d_box"]
            parameters["tomo_ext_bin"] = parameters["class2d_bin"]
        else:
            parameters["tomo_ext_fmt"] = "none"
            parameters["tomo_ext_box"] = 0
            parameters["tomo_ext_bin"] = 1
 
    # particle detection and extraction
    t = timer.Timer(text="Virion/particle detection took: {}", logger=logger.info)
    t.start()
    try:
        virion_coordinates, spike_coordinates, virion_mode, spike_mode, surface_mode = detect_tomo.detect_and_extract_particles(
            name,
            parameters,
            current_path,
            project_path,
            binning,
            x, y,
            zfact,
            tilt_angles,
            tilt_options,
            exclude_virions )
    except BaseException:
        if denoise_branch is not None:
            background.stop(denoise_branch)
        raise
    t.stop()

    # wait for denoising/segmentation (raises if it failed, so the tilt-series fails as before)
    if denoise_branch is not None:
        background.join(denoise_branch, DENOISE_SEGMENT_LABEL)

    if (
        "tomo_vir_force" in parameters and parameters["tomo_vir_force"]
        or metadata is None or metadata is not None and "vir" not in metadata or parameters["data_import"] or parameters.get("micromon_block") == "tomo-segmentation-closed" or parameters.get("micromon_block") == "tomo-picking-closed"
    ):
        if virion_mode:
            tilt_metadata["virion_coordinates"] = virion_coordinates
            logger.info(f"Total number of virions = {len(virion_coordinates):,}")
            logger.debug(f"Virion coordinates = \n{virion_coordinates}")

    if spike_mode or surface_mode:
        tilt_metadata["spike_coordinates"] = spike_coordinates
        logger.info(f"Total number of particles = {len(spike_coordinates):,}")
        logger.debug(f"Particle coordinates = \n{spike_coordinates}")

    mpi_funcs, mpi_args = [ ], [ ]
    if ctffind_tilt:
        mpi_funcs.append(ctf_mod.plot_ctffind_tilt)
        mpi_args.append( [(name,parameters,ctf)] )

    if not os.path.exists(f"{name}_rec.webp") or not os.path.exists(f"{name}.webp") or not os.path.exists(f"{name}_mid.webp") or parameters["tomo_rec_force"]:
        mpi_funcs.append(plot.tomo_slicer_gif)
        mpi_args.append( [(f"{name}.rec", f"{name}_rec.webp", True)] )

    if parameters["tomo_rec_generate_halves"] and parameters.get("micromon_block") not in ("tomo-merge", "tomo-merge-particles"):
        if not os.path.exists(f"{name}_half1.webp") or not os.path.exists(f"{name}_half1_mid.webp"):
            mpi_funcs.append(plot.tomo_slicer_gif)
            mpi_args.append( [(f"{name}_half1.rec", f"{name}_half1.webp", True)] )

        if not os.path.exists(f"{name}_half2.webp") or not os.path.exists(f"{name}_half2_mid.webp"):
            mpi_funcs.append(plot.tomo_slicer_gif)
            mpi_args.append( [(f"{name}_half2.rec", f"{name}_half2.webp", True)] )

    if os.path.exists(f"{name}_bin.mrc") and not os.path.exists(name + "_raw.webp"):
        mpi_funcs.append(plot.tomo_montage)
        mpi_args.append( [(name + '_bin.mrc', name + "_raw.webp")] )

    if os.path.exists(f"{name}_bin.ali") and ( not os.path.exists(name + "_ali.webp") or parameters["tomo_ali_force"] or parameters["tomo_rec_force"] ):
        mpi_funcs.append(plot.tomo_montage)
        mpi_args.append( [(name + '_bin.ali', name + "_ali.webp")] )

    if len(mpi_funcs):
        t = timer.Timer(text="Generating tilt-series and tomogram previews took: {}", logger=logger.info)
        t.start()
        mpi.submit_function_to_workers(mpi_funcs, mpi_args, log_level=logging.NOTSET)
        t.stop()

    # convert to jpg to fool nextPYP
    if os.path.exists(name + ".webp"):
        local_run.run_shell_command(f"convert {name}.webp {name}.jpg", log_level=logging.TRACE)

    t = timer.Timer(text="Save result and clean scratch took: {}", logger=logger.info)
    t.start()

    # save results
    if not debug:
        # replace squared tiltseries with raw one (after frame alignment)
        if os.path.exists(f"{name}.raw.mrc"):
            os.replace(f"{name}.raw.mrc", f"{name}.mrc") 

        # do not save .mrc and .rec if in tomo-picking and segmentation blocks
        if parameters.get("micromon_block") in ( "tomo-picking", "tomo-segmentation-closed", "tomo-picking-closed", "tomo-picking-open", "tomo-particles-eval"):
            [ os.remove(name+f) for f in [".mrc", ".rec"] if os.path.exists(name+f) ]
    
        if parameters.get("micromon_block") in ( "tomo-picking-open"):
            file1 = f"{name}_vir0000_binned_nad_seg.mrc"
            # file2 = f"{name}_vir0000_ccc_0.vtp"
            for file in [ file1 ]:
                if os.path.exists(file):
                    os.remove(file)

        commands = []
        if parameters.get("micromon_block") in ( "tomo-pure-preprocessing", "tomo-preprocessing", "", "tomo-import-pure", "tomo-import", "tomo-import", "tomo-reliondata" ):
            files_to_process = []
            if parameters.get("movie_depth") and not parameters.get("movie_no_frames") and os.path.exists(name + ".mrc") and get_image_mode(name + ".mrc") != 12:
                logger.info("Converting tilt-series to 16-bits")
                files_to_process.append(name + ".mrc")
            process_tomogram = False
            process_half_tomogram = False
            if get_image_mode(name + ".rec") != 12 and parameters.get("tomo_rec_depth"):
                files_to_process.append(name + ".rec")
                process_tomogram = True
            if parameters.get("tomo_rec_generate_halves"):
                if os.path.exists(name + "_half1.rec") and get_image_mode(name + "_half1.rec") != 12:
                    files_to_process.append(name + "_half1.rec")
                    process_half_tomogram = True
                if os.path.exists(name + "_half2.rec") and get_image_mode(name + "_half2.rec") != 12:
                    files_to_process.append(name + "_half2.rec")
                    process_half_tomogram = True
            if process_tomogram and process_half_tomogram:
                logger.info("Converting tomogram and half-tomograms to 16-bits")
            elif process_tomogram:
                logger.info("Converting tomogram to 16-bits")
            elif process_half_tomogram:
                logger.info("Converting half-tomograms to 16-bits")
            for file in files_to_process:
                command = "{0}/bin/newstack -quiet -mode 12 {1} {1}~ && mv {1}~ {1}".format(
                    get_imod_path(), file
                )
                commands.append(command)
            mpi.submit_jobs_to_workers(commands)

        with open( f"{name}.pickle", 'wb') as f:
            pickle.dump(tilt_metadata, f, protocol=pickle.HIGHEST_PROTOCOL)

        # pack all metadata and save into one pickle file
        data = pyp_metadata.LocalMetadata(f"{name}.pkl", is_spr=False)
        data.loadFiles()

        if Web.exists:
            save_tomo_results_lean(name, parameters, current_path)
        else:
            save_tomo_results(name, parameters, current_path)

        save_tiltseries_to_website(name, tilt_metadata)

    # clean-up
    if not keep:
        shutil.rmtree(working_path)
    t.stop()

# this is a legacy method that may be needed for the moving average used by frame refinement
def write_current_particle_multiprocessing(
    parameters,
    stackfile,
    film,
    particle,
    sections,
    indexes,
    num_particles,
    actual_pixel,
):

    # write stack for current particle
    particle_stack = write_current_particle(
        parameters, stackfile, film, particle, sections
    )

    # compute running frame averages
    window_averaging = float(parameters["extract_wgh"].lower())
    if window_averaging > 0:
        frames = len(indexes)
        all_weights = compute_running_avg(
            particle, num_particles, frames, window_averaging
        )

        particle_frames = mrc.read(particle_stack)
        mrc.write(
            merge.weight_stack_array(particle_frames, all_weights), particle_stack,
        )
        replace_sections(particle_stack, stackfile, sections)

    # frame normalization
    if len(indexes) > 0:
        particle_frames = np.array(mrc.read(particle_stack), ndmin=3)
        normalize_frames(parameters, actual_pixel, indexes, particle_frames)
    # print 'after = ', particles[indexes,:,:].mean(0).mean(), particles[indexes,:,:].mean(0).std()

    # write out MRC file
    mrc.write(particle_frames, particle_stack)
    replace_sections(particle_stack, stackfile, sections)


def csp_split(parameters, iteration):
    """Split function for both SP SPR and SP TOMO.

    Splits a large cryo-EM project with multiple movies into smaller chunks that are run
    using the swarm functions.

    Parameters
    ----------
    parameters : dict
        Main configurations taken from .pyp_config
    """

    # the computed weights file is set again below for this run only; never reuse one inherited from a
    # parent's config or left by an earlier run (the per-ref section below can be skipped)
    parameters.pop(project_params.DOSE_WEIGHTING_GLOBAL_FILE, None)

    # read list of micrographs
    with open("{}.films".format(parameters["data_set"])) as f:
        files = [
            line.strip() for line in f
        ]
    workdir = os.getcwd()
    
    # cleanup any previous runs
    if not parameters["slurm_merge_only"]:
        try:
            shutil.rmtree(os.path.join("frealign", "scratch"))
        except:
            pass

    # clean-up csp logs and webp files
    path_to_logs = Path(os.getcwd(), "log")
    if path_to_logs.exists():
        [os.remove(path_to_logs / f) for f in os.listdir(path_to_logs) if f.endswith("_csp.log")]
    path_to_webps = Path(os.getcwd(), "frealign")
    if path_to_webps.exists():
        [os.remove(path_to_webps / f) for f in os.listdir(path_to_webps) if f.endswith("_weights_local.webp")]

    is_spr = "spr" in parameters["data_mode"]
    
    dataset = parameters["data_set"]
    use_frames = "local" in parameters["extract_fmt"].lower()
    current_dir = Path().cwd()
    
    if iteration == 2:
        classes = 1
    else:
        classes = int(project_params.param(parameters["class_num"], iteration))

    # keep track of tilt-series/micrographs without particles
    non_empty_films = files

    for ref in range(classes):
        
        if classes > 1:
            logger.info(f"## Initializing class {ref+1} of {classes} ##")
        
        name = f"{dataset}_r{ref+1:02d}"

        # Decompress parameter file if needed, and put them to the frealign/maps
        # so that csp_swarm() can get the corresponding parameter file 
        # parmaeter file can be specified in "refine_parfile" parameter or from the previous iteration in frealign/maps

        # decompress the file if needed
        parameter_file_folder = current_dir / "frealign" / "maps" / f"{name}_{iteration-1:02d}.bz2"
        decompressed_parameter_file_folder = current_dir / "frealign" / "maps" / f"{name}_{iteration-1:02d}"

        if iteration == 2:
            # if we have txt
            if ("refine_parfile_tomo" in parameters) and (parameters["refine_parfile_tomo"]) and (Path(project_params.resolve_path(parameters["refine_parfile_tomo"])).exists()):
                # only copy the path to txt file when first time running csp
                if "refine_parfile" not in parameters or not parameters["refine_parfile"] or not Path(project_params.resolve_path(parameters["refine_parfile"])).exists():
                    parameters["refine_parfile"] = parameters["refine_parfile_tomo"]

            # from the external parameter file (.txt or .bz2)
            # we only move .bz2 to frealign/maps
            if "refine_parfile" in parameters and parameters["refine_parfile"] is not None:
                external_parameter_file = Path(project_params.resolve_path(parameters["refine_parfile"]))
                assert external_parameter_file.exists(), f"{external_parameter_file} does not exist."
            else:
                external_parameter_file = ""

            if str(external_parameter_file).endswith(".bz2") and ".par" not in str(external_parameter_file):
                # if the file is already here
                if Path(str(external_parameter_file).replace(".bz2", "")).resolve() == decompressed_parameter_file_folder.resolve(): continue
                
                non_empty_films = frealign_parfile.Parameters.decompress_parameter_file_and_move(file=external_parameter_file, 
                                                                               new_file=decompressed_parameter_file_folder, 
                                                                               micrograph_list=[f"{f}_r{ref+1:02d}" for f in files],
                                                                               threads=parameters["slurm_tasks"])
            elif os.path.isdir(external_parameter_file):
                # if the file is already here
                if external_parameter_file.resolve() == decompressed_parameter_file_folder.resolve(): continue
                
                # if it is already a folder
                if decompressed_parameter_file_folder.exists():
                    shutil.rmtree(decompressed_parameter_file_folder)
                shutil.copytree(external_parameter_file, decompressed_parameter_file_folder)

            elif is_spr or str(external_parameter_file).endswith(".txt"):
                # single-particle does not need a txt file like tomo to start the refinement
                # However, if not provided, it will re-produce a new set of parameter files
                pass

            elif ".par.bz2" in str(external_parameter_file):
                decompressed_parfile = str(external_parameter_file).replace(".bz2", "")
                parameters["refine_parfile"] = decompressed_parfile
                os.chdir(external_parameter_file.parent)
                frealign_parfile.Parameters.decompress_file(str(external_parameter_file), threads=parameters["slurm_tasks"])
                os.chdir(current_dir)
                project_params.save_pyp_parameters(parameters=parameters, path=".")
            else:
                raise Exception("An initial particle orientation (txt file from pre-processing or bz2 file from particle refinement) is required.")

        else:
            if parameter_file_folder.exists():
                # from the previous iteration
                non_empty_films = frealign_parfile.Parameters.decompress_parameter_file_and_move(file=parameter_file_folder, 
                                                                            new_file=decompressed_parameter_file_folder, 
                                                                            micrograph_list=[f"{f}_r{ref+1:02d}" for f in files],
                                                                            threads=parameters["slurm_tasks"])
                
            elif decompressed_parameter_file_folder.exists():
                pass
            else:
                old_parfile = current_dir / "frealign" / "maps" / f"{name}_{iteration-1:02d}.par.bz2"
                if old_parfile.exists():
                    decompressed_parfile = str(old_parfile).replace(".bz2", "")
                    parameters["refine_parfile"] = decompressed_parfile
                    os.chdir("./frealign/maps")
                    frealign_parfile.Parameters.decompress_file(str(old_parfile), threads=parameters["slurm_tasks"])
                    global_par2cistem(decompressed_parfile, parameters)
                    os.chdir(current_dir)
                    project_params.save_pyp_parameters(parameters=parameters, path=".")

        if ref == 0 and len(files) > len(non_empty_films):

            # write new films and micrographs files without empty micrographs/tilt-series
            films_file = "{}.films".format(parameters["data_set"])
            os.remove(films_file)
            with open(films_file,'w') as f:
                for m in non_empty_films:
                    f.write(m+'\n')
            micrographs_file = "{}.micrographs".format(parameters["data_set"])
            os.remove(micrographs_file)
            shutil.copy2(films_file,micrographs_file)

            # use new micrograph from now on
            files = non_empty_films
            
        if parameters["reconstruct_dose_weighting_enable"] and ref == 0:
     
            # create weights folder for storing weights.txt
            weights_folder = Path.cwd() / "frealign" / "weights"
            if not weights_folder.exists():
                os.makedirs(weights_folder)

            # an External weights file chosen by the user wins over Global weights; the computed (or
            # "auto") file goes to a runtime key and never into the user's field
            global_weight_file = str(weights_folder / "global_weight.txt")
            external_weights = project_params.user_external_weights(parameters, global_weight_file)
            parameters.pop(project_params.DOSE_WEIGHTING_GLOBAL_FILE, None)
            if parameters["reconstruct_dose_weighting_global"] and external_weights:
                logger.warning(f"Global weights is ON but External weights is set: using {external_weights} and not computing global weights")

            # compute global weights using enitre parfile
            elif parameters["reconstruct_dose_weighting_global"]:

                if decompressed_parameter_file_folder.exists():
                    ref_files = [ os.path.join(decompressed_parameter_file_folder, file + "_r01.cistem" ) for file in files ]
                    merged_all_parameters = cistem_star_file.Parameters.merge(ref_files, input_extended_files=[])
                    par_data = merged_all_parameters.get_data()
                    compute_global_weights(par_data=par_data, weights_file=global_weight_file)
                elif os.path.exists(project_params.resolve_path(parameters["refine_parfile"])) and ".par" in project_params.resolve_path(parameters["refine_parfile"]):
                    compute_global_weights_from_par(parfile=project_params.resolve_path(parameters["refine_parfile"]), weights_file=global_weight_file)

                parameters[project_params.DOSE_WEIGHTING_GLOBAL_FILE] = global_weight_file

            elif "reconstruct_dose_weighting_weights" in parameters and parameters["reconstruct_dose_weighting_weights"] is not None and project_params.resolve_path(parameters["reconstruct_dose_weighting_weights"]) == "auto":
                weight_file = project_params.get_weight_from_projects(weight_folder=weights_folder, parameters=parameters)
                if weight_file is not None:
                    parameters[project_params.DOSE_WEIGHTING_GLOBAL_FILE] = weight_file

            # save, so the split jobs read the runtime key (and a stale inherited one is cleared)
            project_params.save_pyp_parameters(parameters=parameters, path=".")


        raw_stats_file = f"frealign/maps/{name}_{(iteration-1):02d}_statistics.txt_raw"
        smooth_stats_file = f"frealign/maps/{name}_{(iteration-1):02d}_statistics.txt"

        # smooth part FSC curves
        if parameters["refine_fssnr"]:
            plot_name = "frealign/maps/" + name + "_snr.png"

            if not os.path.exists(raw_stats_file) and os.path.exists(smooth_stats_file):
                postprocess.tanh_part_fsc(smooth_stats_file, plot_name)
            elif os.path.exists(raw_stats_file):
                postprocess.tanh_part_fsc(raw_stats_file, plot_name)

    if classes > 1 and iteration > 2:

        os.chdir("frealign")

        force_init = parameters["class_force_init"]

        # initialize classes if needed
        if not os.path.exists(
            os.path.join(
                "maps", "%s_r%02d_%02d.mrc" % (dataset, classes, iteration - 1),
            )
            or force_init
        ):
            decompressed_parameter_file_folder = os.path.join(current_dir, "frealign", "maps", f"{dataset}_r01_{iteration-1:02d}")
            use_frame = "local" in parameters["extract_fmt"]
            is_tomo = "tomo" in parameters["data_mode"]
            classification_initialization(
            dataset, classes, iteration, decompressed_parameter_file_folder, files, use_frame = use_frame, is_tomo = is_tomo
        )
            # skip occupancy calculation twice
            parameters["refine_skip"] = True
            parameters["class_force_init"] = False
            project_params.save_pyp_parameters(parameters=parameters, path="..")
        else:
            parameter_folders = decompressed_parameter_file_folder.parent.as_posix()
            occupancy_extended(
                parameters, dataset, classes, files, parameter_folders, local=False
            )

        os.chdir("..")

    # get the statistics for refine3d and reconstruct3d
    # TODO this part be a function
    if iteration > 2:

        for ref in range(classes):
            
            name = "%s_r%02d" % (dataset, ref + 1)
            
            decompressed_parameter_file_folder = os.path.join(current_dir, "frealign", "maps", f"{name}_{iteration-1:02d}")
            stat_file = os.path.join(decompressed_parameter_file_folder, name + "_stat.cistem")
            if not os.path.exists(stat_file):
                # read all images parameters for statistices 
                class_files = [ os.path.join(decompressed_parameter_file_folder, file + "_r%02d.cistem" % (ref + 1) ) for file in files ]
                merged_all_parameters = cistem_star_file.Parameters.merge(class_files, input_extended_files=[])
                
                projection_parameters = merged_all_parameters.get_data()
                stat_array_mean = np.mean(projection_parameters, axis=0)
                stat_array_var = np.var(projection_parameters, axis=0)
                
                # only projecton parameters here
                stat = cistem_star_file.Parameters()
                stat.set_data(np.vstack((stat_array_mean, stat_array_var)))
                stat.to_binary( stat_file )

    # ab initio 
    if "csp_abinitio" in parameters.keys() and parameters["csp_abinitio"]:
        if parameters["refine_maxiter"] > parameters["refine_first_iter"]:
            logger.info('Doing ab-initio refinement')
            ab_initio(parameters)    
        else:
            raise Exception("Ab-initio refinement requires more than one iteration")
    elif parameters["csp_automask"] and iter > 3 and classes == 1:
        logger.info('Doing auto masking')
        dataset = parameters["data_set"]
        # Auto masking the cisTEM way 
        current_ref = os.path.join(os.getcwd(), "frealign", "maps", "%s_r%02d_%02d.mrc" % (dataset, ref + 1, iter - 1) )
        voxel_size = float(parameters["scope_pixel"] * parameters["data_bin"] * parameters["extract_bin"])
        radius = parameters["particle_rad"]
        mask_file = mrc.auto_masking(current_ref, voxel_size, radius)
        parameters["refine_maskth"] = mask_file

    os.makedirs("swarm", exist_ok=True)
    os.chdir("swarm")

    job_id = slurm.launch_csp(micrograph_list=files,
                    parameters=parameters,
                    swarm_folder=Path().cwd(),
                    )

    os.chdir(workdir)
    return job_id


def csp_extract_frames(
    allparxs,
    parameters,
    filename,
    imagefile,
    stackfile,
    working_path,
    current_path,
):
    particles = 0
    totalboxes = allparxs[0].get_num_rows()
    iteration = parameters["refine_iter"]
    metric = project_params.param(parameters["refine_metric"], iteration)
    if totalboxes > 0:

        if not parameters["csp_parx_only"]:

            if os.path.exists(parameters["data_set"] + ".films"):

                film = 0

                os.chdir(working_path)

                actual_pixel = float(parameters["scope_pixel"]) * float(
                    parameters["data_bin"]
                )

                use_frames = "local" in parameters["extract_fmt"].lower()
                is_tomo = "tomo" in parameters["data_mode"].lower()

                if os.path.exists(f"{filename}.mrc"):
                    os.rename(f"{filename}.mrc", f"{filename}.avg")

                if is_tomo and ( use_frames or not os.path.exists(f"{filename}.avg") ):

                    # copy over all the frames
                    arguments = []
                    # [shutil.copy2(current_path + "/raw/" + f, f) for f in imagefile]
                    for f in imagefile:
                        arguments.append((current_path + "/raw/" + f, f))
                    mpi.submit_function_to_workers(shutil.copy2, arguments)

                    # convert eer files to mrc using movie_eer_reduce and movie_eer_frames parameters (flipping in x is required to match unblur/motioncorr convention)
                    from pyp.preprocess.core import adjust_eer_frames
                    parameters["movie_eer_frames"] = adjust_eer_frames(get_image_dimensions(imagefile[0])[2], parameters)
                    arguments = []
                    for f in imagefile:
                        if f.lower().endswith(".eer"):
                            # average eer frames
                            command = f"{get_imod_path()}/bin/clip flipx -es {parameters['movie_eer_reduce']-1} -ez {parameters['movie_eer_frames']} {f} {f.replace(Path(f).suffix,'.mrc')}; rm -f {f}"
                            arguments.append(command)
                    mpi.submit_jobs_to_workers(arguments)
                    if imagefile[0].lower().endswith(".eer"):
                        raw_image = [ i.replace(Path(i).suffix,'.mrc') for i in imagefile ]
                    else:
                        raw_image = imagefile

                    # calculate corrected frame averages
                    dims = get_image_dimensions(raw_image[0])
                    preprocess.regenerate_average_quick(
                        filename,
                        parameters,
                        dims,
                        raw_image,
                        make_square=False,
                        project_dir=str(current_path),
                    )
                    if os.path.exists(f"{filename}.mrc"):
                        symlink_force(f"{filename}.mrc", f"{filename}.avg")

                    if not use_frames:
                        raw_image = filename + ".mrc"

                    # use the gain corrected frames from now on
                    if use_frames:
                        if imagefile[0].lower().endswith(".tif") or imagefile[0].lower().endswith(".tiff"):
                            raw_image = [ i.replace(Path(i).suffix,'.mrc') for i in imagefile ]
                else:
                    if os.path.exists(os.path.join(current_path, imagefile + ".mrc")):
                        raw_image = filename + ".mrc"
                    elif os.path.exists(os.path.join(current_path, imagefile + ".tif")):
                        raw_image = filename + ".tif"
                    elif os.path.exists(os.path.join(current_path, imagefile + ".tiff")):
                        raw_image = filename + ".tiff"
                    else:
                        logger.error("Cannot figure out image filename")
                        raise

                    logger.info(f"Copying {imagefile + Path(raw_image).suffix} to local scratch")
                    # copy over all the frames
                    shutil.copy2(
                        os.path.join(current_path, imagefile + Path(raw_image).suffix),
                        raw_image,
                    )

                    # calculate aligned frame average, if needed
                    if not parameters.get("movie_save_averages") and os.path.exists(filename+".xf") and not os.path.exists(f"{filename}.avg"):
                        dims = get_image_dimensions(raw_image)
                        preprocess.regenerate_average_quick(
                            filename,
                            parameters,
                            dims,
                            [raw_image],
                            project_dir=str(current_path),
                        )
                        if not use_frames:
                            os.rename(f"{filename}.avg",f"{filename}.mrc")
                            os.remove(raw_image)
                            raw_image = filename + ".mrc"

                    # convert to 32-bits, if needed
                    elif parameters.get("movie_depth") and Path(raw_image).suffix.lower() == ".mrc":
                        logger.info("Converting micrograph/tilt-series to 32-bits")
                        command = "{0}/bin/newstack -quiet -mode 2 {1} {1}~ && mv {1}~ {1}".format(
                            get_imod_path(), raw_image
                        )
                        local_run.run_shell_command(command, log_level=logging.TRACE)

                    # pack it into list to adapt it into tomo extraction pipeline
                    if use_frames:
                        raw_image = [raw_image]

                # remove hot pixels
                if False:
                    preprocess.remove_xrays_from_movie_file(filename, True)

                # extract particles
                particles = extract.extract_particles(
                    raw_image,
                    stackfile,
                    allparxs,
                    parameters["particle_rad"],
                    parameters["extract_box"],
                    parameters["extract_bin"],
                    actual_pixel,
                    parameters["slurm_tasks"],
                    parameters,
                    normalize=True,
                    fixemptyframes=True,
                    method=parameters["extract_method"],
                    is_tomo=is_tomo,
                    use_frames=use_frames,
                )

                # check if all particles extracted correctly
                if totalboxes != particles:
                    logger.error(
                        "Only {0} particles extracted from requested {1}".format(
                            particles, totalboxes
                        )
                    )
                elif is_tomo or use_frames:
                    logger.info(
                        f"Total number of particle projections to be extracted = {totalboxes:,}"
                    )
                else:
                    logger.info(
                        f"Total number of particle projections extracted = {totalboxes:,}"
                    )
            else:
                logger.info("{}.films does not exist".format(parameters["data_set"]))

            return particles


def sva_initialize_and_run(parameters,dataset,iter,mode="0", observer=None):
    
    # Create directories if needed
    prepare_3davg_dir()

    # load 3DAVG parameters
    sva_parameters = {}
    for k in parameters.keys():
        if k.startswith('sva_'):
            sva_parameters[k.replace('sva_','')] = parameters[k]
    sva_parameters['iter'] = iter
    sva_parameters['mode'] = mode
    sva_parameters['dataset'] = dataset
    sva_parameters['classes'] = parameters['sva_class_num']
    sva_parameters['symmetry'] = parameters['sva_symmetry']
    filter_map = sva_filter_map_name(dataset, mode, iter, parameters.get('sva_class_num'))
    sva_parameters['filter_map'] = filter_map
    sva_parameters['slurm_queue'] = None
    
    sva_parameters['slurm_tasks'] = parameters['slurm_tasks']
    
    sub_tomo_avg.sva_iterate(parameters, sva_parameters, iter, submit = False, observer=observer)
    
    if os.path.exists(filter_map+'.filtered.mrc'):
        os.rename(filter_map+'.filtered.mrc',dataset+'_test_metric_filtered.mrc')
        from pyp.refine.heterogeneity.tomoDRGN import generate_map_thumbnail
        # Staging may have aliased this preview onto the parent webp. Unlink
        # the symlink (not its target) so convert writes a regular file here.
        webp_out = dataset + '_test_metric_filtered.webp'
        if os.path.lexists(webp_out):
            os.unlink(webp_out)
        generate_map_thumbnail(dataset + '_test_metric_filtered.mrc', 0, webp_out)

    # cleanup
    try:
        for file in glob.glob('mpi_*tmp'):
            os.remove(file)
    except:
        logger.warning(f"Failed to clean up after 3DAVG")
    
@timer.Timer(
    "sva_run", text="Total time elapsed (sva_run): {}", logger=logger.info
)
def sva_run(parameters,threed_avg_dir):

    os.chdir(threed_avg_dir)

    sva_mode = parameters.get("sva_mode")
    iteration = parameters.get("sva_refine_iter")
    dataset = parameters.get('data_set')
    
    if sva_mode == '0':
        logger.info(f"### Calculating global average and centering (mode 0) ###")
    elif sva_mode == '1':
        logger.info(f"### Running 3D classification (mode 1) ###")
    elif sva_mode == '2':
        logger.info(f"### Aligning class averages (mode 2) ###")

    # initial global average and centering if this is the first iteration (mode 0)
    # Mode 1 prints "Class N(count):" and then "Generating new references...".
    # Tell the website at that point so the gallery particle counts update
    # while the class maps are still being written.
    occupancy_published = {"done": False}

    def _observe_class_occupancy(line):
        if occupancy_published["done"] or "Generating new references" not in line:
            return True
        occupancy_published["done"] = True

        def _publish():
            try:
                from pyp.system.db_comm import save_parameters_to_website
                from pyp.system.project_params import sanitize_parameters

                save_parameters_to_website(sanitize_parameters(dict(parameters)))
                logger.info("Published STA classification particle counts")
            except Exception:
                logger.warning(
                    "Could not publish STA classification particle counts",
                    exc_info=True,
                )

        threading.Thread(target=_publish, name="sva-class-counts", daemon=True).start()
        return True

    if sva_mode == "0":
        if parameters.get("sva_permanent_recenter", False) and int(parameters.get("sva_centering_iterations", 0)) == 0:
            raise ValueError("Keeping mode-0 centers requires a centering iteration")
        centering_source = centering_volumes_path(".", dataset, parameters)
        centering_before = centering_output_signature(centering_source)
        # TODO: Evaluate a second centering pass against the trimmed reference
        # before changing the default.
        # TODO: In later passes, skip rejected rows when downstream filtering is enabled.

    sva_initialize_and_run(
        parameters=parameters,
        dataset=dataset,
        iter=iteration,
        mode=sva_mode,
        observer=_observe_class_occupancy if sva_mode == "1" else None,
        )

    pixel_size = parameters['scope_pixel'] * parameters.get('data_bin') * parameters.get('tomo_ext_binn')

    arguments = []

    if sva_mode == '0':
        
        global_average = f"{dataset}_global_average.mrc"
        global_average_zero = f"{dataset}_global_average_0.mrc"
        if os.path.exists(global_average):
            if os.path.exists(global_average_zero):
                os.remove(global_average_zero)
            symlink_relative( global_average, global_average_zero)
        global_average_symmetrized = f"{dataset}_global_average_symmetrized.mrc"
        global_average_symmetrized_zero = f"{dataset}_global_average_0_symmetrized.mrc"
        if os.path.exists(global_average_symmetrized):
            if os.path.exists(global_average_symmetrized_zero):
                os.remove(global_average_symmetrized_zero)
            symlink_relative( global_average_symmetrized, global_average_symmetrized_zero)

        # generate thumbnails
        for file in glob.glob(f"{dataset}_global_average*.mrc"):
            arguments.append((file, 0, file.replace(Path(file).suffix,'.webp'),pixel_size))

        target_volumes_file = f"{dataset}_volumes_pre_centered_clean.txt"
        if not centering_source.is_file():
            raise FileNotFoundError(f"Missing centering output: {centering_source}")
        if int(parameters.get("sva_centering_iterations", 0)) > 0 and (
            centering_output_signature(centering_source) == centering_before
        ):
            raise RuntimeError(f"Centering output was not updated: {centering_source}")
        if parameters.get("sva_permanent_recenter", False):
            from pyp.refine.tomo_avg.sva_origins import promote_sva_origins
            centering_source = promote_sva_origins(
                centering_source,
                f"{dataset}_volumes_pre_centered_promoted.txt",
                original_path=f"{dataset}_original_volumes.txt",
            )
        if os.path.lexists(target_volumes_file):
            os.unlink(target_volumes_file)
        symlink_relative(str(centering_source), target_volumes_file)
    
    elif sva_mode == '1':
        
        # generate thumbnails for classes
        arguments = []
        for file in glob.glob(f"{dataset}_iteration_{iteration:03}_level_{parameters.get('sva_class_num')}_average_???.mrc"):
            arguments.append((file, 0, file.replace(Path(file).suffix,'.webp'),pixel_size))
    
    elif sva_mode == '2':
        
        # generate thumbnails for aligned classes
        arguments = []
        for file in glob.glob(f"{dataset}_iteration_{iteration:03}_refined_level_{parameters.get('sva_class_num')}_average_???.mrc"):
            arguments.append((file, 0, file.replace(Path(file).suffix,'.webp'),pixel_size))
        
    logger.info(f"Producing webp files from each volume")
    from pyp.refine.heterogeneity.tomoDRGN import generate_map_thumbnail
    mpi.submit_function_to_workers(generate_map_thumbnail, arguments=arguments)                    

@timer.Timer(
    "sva_swarm", text="Total time elapsed (sva_swarm): {}", logger=logger.info
)
def sva_swarm(filename, parameters, iteration):
    """Sub-volume averaging.

    Parameters
    ----------
    filename : str, Path
        Movie filename
    parameters : dict
        Main configurations taken from .pyp_config
    """
    
    project_dir = Path.cwd().parents[0]
    
    dataset = parameters.get('data_set')
    continue_alignment = parameters.get("sva_reset_alignments", True) is False
    native_parameters = parameters
    pose_seed = None
    alignment_destination = (
        Path(project_dir) / "3DAVG"
        / f"{filename}_iteration_{iteration:03d}_alignments_to_reference_0.txt"
    )
    if continue_alignment:
        from pyp.refine.tomo_avg.sva_pose import (
            clear_alignment_result,
            publish_alignment_result,
            restore_total_pose,
            stage_continuation_pose,
        )
        # A failed continuation must not leave an inherited result for merge.
        clear_alignment_result(alignment_destination)
    
    # generate tilt-series specific parameter file in local scratch (make sure to use the correct alignments)
    if parameters.get("sva_reset_alignments"):
        input_file_name = os.path.join( project_dir, "3DAVG", f"{dataset}_iteration_{iteration:03d}_refined_volumes.txt")    
    else:
        input_file_name = os.path.join( project_dir, "3DAVG", f"{dataset}_iteration_{iteration:03d}_refined_classes.txt")
    os.makedirs(os.path.join(os.environ['PYP_SCRATCH'],'3DAVG'), exist_ok=True)
    output_file_name = f"{os.environ['PYP_SCRATCH']}/3DAVG/{dataset}_volumes_pre_centered_clean.txt"
    with open(input_file_name) as input:
        with open(output_file_name,'w') as output:
            particle_counter = 1
            from pyp.refine.tomo_avg.sva_chain import tilt_series_name_from_particle
            for line in input.readlines():
                # parse spike file name
                spike_file_name = Path(line.split('\t')[-1]).name
                ts_name = tilt_series_name_from_particle(spike_file_name)
                if line.startswith('number'):
                    output.write(line)
                elif ts_name == filename:
                    # update particle index number
                    output.write(str(particle_counter)+'\t'+'\t'.join(line.split('\t')[1:]))
                    particle_counter += 1
                    
    os.chdir(project_dir)
    
    # read list of micrographs
    with open("{}.films".format(dataset)) as f:
        files = [
            line.strip() for line in f
        ]
    
    # set volumes name accordingly
    if particle_counter > 1:
        logger.info(f"Refining {particle_counter-1:,} particles from {filename}")

        # run 3davg
        avg_directory = os.path.join(os.environ['PYP_SCRATCH'],'3DAVG')
        os.makedirs(os.path.join(avg_directory,"protocol"),exist_ok=True)
        os.chdir(avg_directory)

        # link files from 3DAVG
        prefix = f"{dataset}_iteration_{iteration:03d}_refined_"
        extensions = [ 'volumes.txt', 'averages.bin', 'averages.txt' ]
        for i in extensions:
            symlink_relative(os.path.join(project_dir,"3DAVG", prefix+i),prefix+i)
            
        xml_file = f"iteration_{iteration:03d}_mode_{parameters['sva_mode']}.xml"
        xml_src = os.path.join(project_dir, "3DAVG", "protocol", xml_file)
        if not os.path.exists(xml_src):
            xml_src = os.path.join(
                project_dir,
                "3DAVG",
                "protocol",
                f"iteration_{iteration:03d}_mode_{parameters['sva_mode']}.exe.xml",
            )
        if os.path.exists(xml_src):
            shutil.copy2(xml_src, os.path.join(avg_directory, "protocol", xml_file))
        logger.info(f"### Aligning all volumes to new reference ###")

        native_alignment = Path(
            f"{dataset}_iteration_{iteration:03d}_alignments_to_reference_0.txt"
        )
        if continue_alignment:
            clear_alignment_result(native_alignment)
            pose_seed = Path(f"{filename}_iteration_{iteration:03d}_pose_seed.txt")
            shutil.copy2(output_file_name, pose_seed)
            stage_continuation_pose(pose_seed, output_file_name)
            native_parameters = dict(parameters)
            # Working coordinates and angles carry the complete parent pose.
            # Native identity matrices give an unambiguous incremental output.
            native_parameters["sva_reset_alignments"] = True

        # MPI_Classification writes the reference, then logs
        # "Aligning N volumes to M references:" before the search. Publish on
        # that line so the block view updates while alignment is still running.
        from pyp.refine.tomo_avg.sva_chain import mra_reference_is_ready, publish_mra_reference
        reference_published = {"done": False}

        def _observe_mpi_classification(line):
            if reference_published["done"] or not mra_reference_is_ready(line):
                return True
            reference_published["done"] = True

            def _publish():
                try:
                    status = publish_mra_reference(
                        avg_directory,
                        Path(project_dir) / "3DAVG",
                        dataset,
                        iteration,
                    )
                except Exception:
                    logger.warning(
                        "Could not publish the STA alignment reference",
                        exc_info=True,
                    )
                    return
                if status != "published":
                    return
                logger.info(
                    "Published the STA alignment reference; volume alignment is still running"
                )
                try:
                    _refresh_mra_reference_view(parameters)
                except Exception:
                    logger.warning(
                        "STA alignment reference was saved, but the block view could not be refreshed yet",
                        exc_info=True,
                    )

            threading.Thread(target=_publish, name="mra-reference", daemon=True).start()
            return True

        sva_initialize_and_run(
            parameters=native_parameters,
            dataset=dataset,
            iter=iteration,
            mode="3",
            observer=_observe_mpi_classification,
            )

        if continue_alignment:
            alignment_to_save = Path(
                f"{filename}_iteration_{iteration:03d}_canonical_alignment.txt"
            )
            audit_dir = (
                Path(project_dir) / "3DAVG" / "pose_audit"
                / f"iteration_{iteration:03d}" / filename
            )
            audit_dir.mkdir(parents=True, exist_ok=True)
            # Preserve native evidence before validation can fail and scratch is removed.
            clear_alignment_result(audit_dir / "canonical_alignment.txt")
            for source_path, name in (
                (pose_seed, "parent_seed.txt"),
                (Path(output_file_name), "native_input.txt"),
                (native_alignment, "native_alignment.txt"),
            ):
                shutil.copy2(source_path, audit_dir / name)
            restore_total_pose(pose_seed, native_alignment, alignment_to_save)
            shutil.copy2(alignment_to_save, audit_dir / "canonical_alignment.txt")

        # convert current averages to webp
        maps_to_webp = [ f"{dataset}_iteration_{iteration:03d}_refined_selected_average_0.mrc", f"{dataset}_iteration_{iteration:03d}_refined_selected_average_0_filtered.mrc" ]
        arguments = []
        for map in maps_to_webp:
            assert os.path.exists(map), f"File {map} is missing, likely because 3DAVG refinement failed"
            arguments.append((map, 0, map.replace(Path(map).suffix,'.webp')))

        if len(arguments) > 0:
            from pyp.refine.heterogeneity.tomoDRGN import generate_map_thumbnail
            mpi.submit_function_to_workers(generate_map_thumbnail, arguments=arguments)

        # save results to project folder        
        files_to_save = []
        if len(files) > 0 and files[0] == filename:
            files_to_save.append(f"{dataset}_iteration_{iteration:03d}_refined_selected_average_0.mrc")
            files_to_save.append(f"{dataset}_iteration_{iteration:03d}_refined_selected_average_0.webp")
            files_to_save.append(f"{dataset}_iteration_{iteration:03d}_refined_selected_average_0_filtered.mrc")
            files_to_save.append(f"{dataset}_iteration_{iteration:03d}_refined_selected_average_0_filtered.webp")
            for name in (f"{dataset}_test_metric_filtered.mrc", f"{dataset}_test_metric_filtered.webp"):
                if os.path.exists(name):
                    files_to_save.append(name)

            arguments = []
            for f in files_to_save:
                assert os.path.exists(f), f"File {f} is missing, likely because 3DAVG refinement failed"
                arguments.append((f, Path(project_dir) / '3DAVG' / f))
            if len(arguments) > 0:
                mpi.submit_function_to_workers(shutil.copy2, arguments)
        
        if continue_alignment:
            publish_alignment_result(alignment_to_save, alignment_destination)
        else:
            shutil.copy2( f"{dataset}_iteration_{iteration:03d}_alignments_to_reference_0.txt", Path(project_dir) / '3DAVG' / f"{filename}_iteration_{iteration:03d}_alignments_to_reference_0.txt" )

    else:
        logger.warning(f"No particles to process for {filename}")

def _refresh_mra_reference_view(parameters):
    """Tell the website the mode-3 reference is on disk so the open view reloads."""
    from pyp.system.db_comm import save_parameters_to_website
    from pyp.system.project_params import sanitize_parameters

    save_parameters_to_website(sanitize_parameters(dict(parameters)))
    logger.info("STA alignment reference is ready; refreshing the block view")


def sva_merge(parameters):
    """Merge function that uses sub-volumes.

    Parameters
    ----------
    parameters : dict
        PYP parameters loaded from .pyp_config
    """
    # csp_final_merge
    
    dataset = parameters.get('data_set')
    
    # read list of tilt-series
    with open("{}.films".format(dataset)) as f:
        files = [
            line.strip() for line in f
        ]

    iteration = parameters.get('sva_refine_iter')
    
    os.chdir('3DAVG')
    
    # merge parameter files from all tilt-series
    merged_file = f"{dataset}_iteration_{iteration:03}_alignments_to_reference_0.txt"
    
    failed = []
    # Detach an inherited alias so the merged output belongs to this block.
    if os.path.lexists(merged_file):
        os.remove(merged_file)
    with open(merged_file,'w') as output:
        particle_counter = 1
        for m in files:
            refined_alignments = f"{m}_iteration_{iteration:03}_alignments_to_reference_0.txt"
            refined_alignments_log = f"../log/{m}_sva.log"
            if os.path.exists(refined_alignments):
                with open(refined_alignments) as input:
                    for line in input.readlines():
                        if not line.startswith('number'):
                            output.write(str(particle_counter)+'\t'+'\t'.join(line.split('\t')[1:]))
                            particle_counter += 1
                        elif particle_counter == 1:
                            output.write(line)
            elif os.path.exists(refined_alignments_log):
                with open(refined_alignments_log) as log:
                    log_content = log.read()
                if "No particles to process for" in log_content:
                    continue
                else:
                    failed.append(m)
            else:
                failed.append(m)

    retries = 0
    retry_flag = "{}.retries".format(dataset)
    if os.path.exists(retry_flag):
        with open(retry_flag) as f:
            retries = int(f.read())
    
    # increment retry counter
    retries += 1

    if len(failed) == 0:
        # clean up intermediate alignments
        for m in files:
            refined_alignments = f"{m}_iteration_{iteration:03}_alignments_to_reference_0.txt"
            if os.path.exists(refined_alignments):
                os.remove(refined_alignments)
        
        # reset retry flag:
        try:
            os.remove(retry_flag)
        except:
            pass        
    elif retries <= parameters.get("slurm_merge_retries"):
        logger.warning(
            "{0} job(s) failed, attempt {1} of {2} to re-submit jobs".format(
                len(failed), retries, parameters.get("slurm_merge_retries")
            )
        )
        try:
            os.remove(merged_file)
        except:
            logger.error(f"Failed to remove {merged_file}")
            pass

        # Persist the attempt so the next merge stops at slurm_merge_retries.
        # The flag lives in 3DAVG, which is the cwd here.
        with open(retry_flag, "w") as f:
            f.write(str(retries))

        # go back to slurm directory and launch jobs for missing tilt-series
        os.chdir("../swarm")

        slurm.launch_sva_mra(
            micrograph_list=failed,
            parameters=parameters,
            swarm_folder=Path.cwd()
            )
    else:
        raise Exception("Reached maximum number of retries. Please check for errors in the logs")

def sva_split(parameters):
    """Launch sva split.

    Parameters
    ----------
    parameters : dict
        PYP parameters loaded from .pyp_config
    """
    
    # go to 3DAVG directory
    project_dir = os.getcwd()

    force_sva_mode(parameters)
    resolve_sva_iteration(parameters)
    # Classification is the step that advances the iteration. The launch path
    # saved the form value before this resolve, and modes 0 and 1 never wrote
    # it back, so every later classification recomputed parent+1 from a stale
    # parent and stayed at 2. Persist the resolved value before workers reload it.
    project_params.save_parameters(parameters, path=project_dir)
    stage_sva_parent_3davg(parameters, dest_root=project_dir)
    stage_sva_list_files(parameters, dest_root=project_dir)
    if str(parameters.get("sva_mode") or "0") == "3":
        apply_sva_mra_class_selection(
            parameters,
            Path(project_dir) / "3DAVG",
            parameters.get("data_set"),
            parameters.get("sva_refine_iter"),
        )
        project_params.save_parameters(parameters, path=project_dir)
    write_split_sva_protocol(parameters, dest_root=project_dir)

    if not os.path.exists('3DAVG'):
        os.mkdir('3DAVG')
    if not os.path.exists('frealign'):
        symlink_relative('3DAVG','frealign')
    os.chdir('3DAVG')

    dataset = parameters.get('data_set')
    sva_mode = str(parameters.get('sva_mode') or '0')
    iteration = parameters.get('sva_refine_iter')

    if sva_mode == '0':
        link_mode0_parfile(parameters, dest_root=project_dir)
   
    if sva_mode == '0':
        
        assert parameters.get('sva_refine_iter') == 1, f"Mode 0 can only be run during Iteration 1"
    
    elif sva_mode == '1':
        
        required_volumes = volumes_filename(dataset, iteration, 1)
        assert os.path.exists(required_volumes), (
            f"Cannot run Mode 1, Iteration {iteration}: missing {required_volumes}. "
            "PYP stages this from the parent SVA-centering (iteration 1) or MRA (later iterations) 3DAVG folder."
        )

    elif sva_mode == '2':
        
        assert os.path.exists(f"{dataset}_iteration_{iteration:03}_level_{parameters['sva_class_num']}_average_000.mrc"), f"Cannot run Mode 2, Iteration {iteration} without running Mode 1, Iteration {iteration} first"

        if parameters.get("sva_reference_mode") == "external":
            external_reference = project_params.resolve_path(parameters["sva_external_reference_path"])
            assert os.path.exists(external_reference), f"Cannot find external reference at {external_reference}"
            assert get_image_dimensions(external_reference)[0] == parameters["tomo_ext_size"], f"External reference {external_reference} dimensions {get_image_dimensions(external_reference)} do not match sub-volume extraction size!"

        apply_sva_refine_class_selection(parameters, Path("."), dataset, iteration)
        project_params.save_parameters(parameters, path=project_dir)
        
    if sva_mode == '0' or sva_mode == '1' or sva_mode == '2':
        
        # go back to project directory
        os.chdir(project_dir)
        
        os.makedirs("swarm", exist_ok=True)
        os.chdir("swarm")

        logger.info(f"Launching sub-volume averaging iteration {iteration} (mode {sva_mode})")
        
        slurm.launch_sva_run(
            parameters=parameters
        )
        
    elif sva_mode == '3':

        assert os.path.exists(f"{dataset}_iteration_{iteration:03}_refined_level_{parameters['sva_class_num']}_average_000.mrc"), f"Cannot run Mode 3, Iteration {iteration} without running Mode 2, Iteration {iteration} first"

        # go back to project directory
        os.chdir(project_dir)

        films_file = "{}.films".format(parameters["data_set"])
        assert os.path.exists(films_file), (
            f"Cannot run Mode 3: missing {films_file}. "
            "PYP stages this from an upstream .films list (data_parent)."
        )

        # read list of micrographs
        with open(films_file) as f:
            files = [
                line.strip() for line in f
            ]

        swarm_folder = os.path.join(project_dir,'swarm')
        if not os.path.exists(swarm_folder):
            os.mkdir(swarm_folder)
        os.chdir(swarm_folder)

        slurm.launch_sva_mra(
            micrograph_list=files,
            parameters=parameters,
            swarm_folder=swarm_folder
            )

@timer.Timer(
    "csp_swarm", text="Total time elapsed (csp_swarm): {}", logger=logger.info
)
def csp_swarm(filename, parameters, iteration, skip, debug):
    """Workhorse function for CSP frames and metadata extraction.

    Parameters
    ----------
    filename : str, Path
        Movie filename
    parameters : dict
        Main configurations taken from .pyp_config
    """

    # store current project directory
    current_path = os.getcwd()

    use_frames = "local" in parameters["extract_fmt"].lower()
    is_tomo = "tomo" in parameters["data_mode"].lower()

    dataset = parameters["data_set"]

    # setup frealign enviroment in local scratch
    working_path = os.path.join(os.environ["PYP_SCRATCH"], filename)
    shutil.rmtree(working_path, ignore_errors=True)

    local_frealign_folder = os.path.join(working_path, "frealign")
    os.makedirs(local_frealign_folder)
    os.chdir(local_frealign_folder)
    prepare_frealign_dir()

    shutil.copy2(os.path.join(current_path, ".pyp_config.toml"), working_path)
    if iteration > 2 and parameters["refine_fssnr"]:
        for ref in range(parameters["class_num"]):
            try:
                shutil.copy2(
                    os.path.join(
                        current_path,
                        "frealign",
                        "maps",
                        f"{dataset}_r{(ref + 1):02d}_{(iteration - 1):02d}_statistics.txt",
                    ),
                    os.path.join(local_frealign_folder, "scratch", "statistics_r%02d.txt" % (ref + 1)),
                )
            except:
                if ref == 0:
                    logger.warning(
                        "Could not find frealign statistics file in maps/ folder"
                    )
                pass

    os.chdir(current_path)

    t = timer.Timer(text="Retrieve metadata took: {}", logger=logger.info)
    t.start()
    if not skip:
        load_csp_results(filename, parameters, Path(current_path), Path(working_path))

    metafile = os.path.join(working_path, filename + ".pkl")
    frame_list = []
    if os.path.exists(metafile):
        try:
            os.chdir(working_path) # local scratch

            is_spr = True if "spr" in parameters["data_mode"] else False
            metadata = pyp_metadata.LocalMetadata(metafile, is_spr=is_spr)
            metadata.meta2PYP()
            
            frame_list = metadata.data["frames"] if "frames" in metadata.data else frame_list

            os.chdir(current_path)
        except:
            logger.warning("Unable to retrieve metadata")
    
    if is_tomo:
        if use_frames and len(frame_list) > 0:
            imagefile = frame_list
        elif os.path.exists(os.path.join("mrc", filename + ".mrc")):
            # use tilt-series built from frame-averages
            imagefile = "mrc/" + filename
            parameters["gain_reference"] = None
        elif os.path.exists(os.path.join("raw", filename + ".mrc")):
            # use raw tilt-series
            imagefile = "raw/" + filename
        elif len(frame_list) > 0:
            imagefile = frame_list
        else:
            raise Exception("Data does not have frames or pre-processing was incomplete")
    elif use_frames:
        imagefile = "raw/" + filename
    elif os.path.exists(os.path.join("mrc", filename + ".mrc")):
        # use frame-average
        imagefile = "mrc/" + filename
        parameters["gain_reference"] = None
    else:
        # use raw micrograph
        imagefile = "raw/" + filename

    # extract/retrieve particle coordinates
    allparxs = csp_extract_coordinates(
        filename,
        parameters,
        working_path,
        current_path,
        skip,
        only_inside=False,
        use_frames=use_frames,
        use_existing_frame_alignments=True,
    )
    
    # if the project directory file is not written
    project_dir_file = os.path.join(os.environ["PYP_SCRATCH"], "project_dir.txt")
    if not os.path.exists(project_dir_file):
        with open(project_dir_file, "w") as f:
            f.write(str(current_path))

    if len(allparxs) > 0:

        stackfile = os.path.join(working_path, "frealign", filename + "_stack.mrc")

        os.chdir(current_path)

        # extract paticle frames and write parameter and stack files:
        # 1) parxfile's: working_path/frealign/maps/filename_r??_??.parx
        # 2) stackfile: working_path/filename_stack.mrc

        # show dedicated timer for spr
        if not is_tomo and not use_frames:
            t = timer.Timer(text="Projection extraction took: {}", logger=logger.info)
            t.start()

        actual_number_of_frames = csp_extract_frames(
            allparxs,
            parameters,
            filename,
            imagefile,
            stackfile,
            working_path,
            current_path,
        )

        if not is_tomo and not use_frames:
            t.stop()

        # refinement
        # outputs: working_path/frealign/maps/filename_r??_??.parx
        align.csp_refinement(
            parameters,
            filename,
            current_path,
            working_path,
            use_frames,
            allparxs, 
            iteration,
        )

        # save results
        if not debug:
            save_csp_results(
                filename, parameters, current_path
            )
            if "tomo" in parameters["data_mode"] or parameters["extract_fmt"] == "frealign_local":
                save_refinement_to_website(filename, iteration)
        
    else:
        
        # save configuration file neeed by csp_local_merge
        project_params.save_pyp_parameters(parameters, Path(working_path).parent )
        
    # clean-up unnecesary files
    try:
        [
            os.remove(f)
            for f in glob.glob(
                os.path.join(local_frealign_folder, "data", "*_stack.mrc*")
            )
        ]
        [
            os.remove(f)
            for f in glob.glob(
                os.path.join(working_path, filename, "{}.mrc*".format(filename))
            )
        ]
    except:
        logger.error("Failed to clean up local scratch")
        pass

    if warptools.should_generate_native_warp_assets_in_swarm(parameters):
        os.chdir(current_path)
        try:
            item = warptools.generate_native_warp_assets_for_series(parameters, filename)
            if item is None:
                logger.warning(
                    "Native Warp assets were not generated for %s; export job will retry",
                    filename,
                )
        except Exception:
            logger.exception(
                "Failed to generate native Warp assets for %s; export job will retry",
                filename,
            )


def csp_merge(parameters):
    """Merge function that uses the new stack-less paradigm.

    Parameters
    ----------
    parameters : dict
        PYP parameters loaded from .pyp_config
    """
    # csp_final_merge
    if parameters["csp_no_stacks"]:
        path = os.path.join(os.getcwd(), "frealign", "scratch")
        particle_cspt.run_merge(path)


def box_edit(skip, startat):
    parameters = project_params.load_pyp_parameters()

    micrographs = "{}.micrographs".format(parameters["data_set"])

    if not os.path.isfile(micrographs):
        logger.warning("Cannot find %s" % micrographs)
        files = [
            s.replace("mrc/", "").replace(".mrc", "") for s in glob.glob("mrc/*.mrc")
        ]
    else:
        files = open(micrographs, "r").read().split()

    for f in files:

        if startat != "":
            if f == startat:
                logger.info(f"Starting at micrograph {startat}")
                startat = ""
            else:
                continue

        ydim = mrc.readHeaderFromFile("mrc/{0}.mrc".format(f))["ny"]

        if ydim > 6096:
            factor = 8.0
        else:
            factor = 4.0

        if os.path.exists("box/{0}.box".format(f)):

            # extract coordinates from box file
            com = 'cat box/{0}.box | awk \'{{ print $1" "{1}-$2" "$3}}\' > {2}'.format(
                f, ydim, Path(os.environ["PYP_SCRATCH"]) / f"{f}.box"
            )
            local_run.run_shell_command(com)

            # convert box file to imod model
            com = "{0}/bin/point2model {3}.box {3}.mod -scat -circle 20 -pixel {2},{2},{2}".format(
                get_imod_path(), f, 1 / factor, Path(os.environ["PYP_SCRATCH"]) / str(f)
            )
            local_run.run_shell_command(com)

            # save copy for detecting change
            shutil.copy2(
                Path(os.environ["PYP_SCRATCH"]) / f"{f}.mod",
                Path(os.environ["PYP_SCRATCH"]) / "dummy.mod",
            )
            os.remove(Path(os.environ["PYP_SCRATCH"]) / f"{f}.box")

        if os.path.exists("box/{0}.jpg".format(f)):
            # load raw binned image and imod model
            local_run.run_shell_command(
                "{0}/bin/3dmod box/{1}.jpg {2}.mod".format(
                    get_imod_path(), f, Path(os.environ["PYP_SCRATCH"]) / str(f)
                )
            )

            # only of model updated
            if not filecmp.cmp(
                Path(os.environ["PYP_SCRATCH"]) / f"{f}.mod",
                Path(os.environ["PYP_SCRATCH"]) / "dummy.mod",
            ):

                # convert box file to imod model
                com = "{0}/bin/model2point {2}.mod {2}.txt -float".format(
                    get_imod_path(), f, Path(os.environ["PYP_SCRATCH"]) / str(f)
                )
                local_run.run_shell_command(com)

                coords = np.loadtxt(Path(os.environ["PYP_SCRATCH"]) / f"{f}.txt")
                coords[:, 0] = factor * coords[:, 0]
                coords[:, 1] = factor * (ydim / factor - coords[:, 1])
                coords = np.hstack((coords, np.zeros((coords.shape[0], 1))))
                logger.info("%d boxes saved to boxer/%s.box" % (coords.shape[0], f))
                np.savetxt("box/{0}.box".format(f), coords, delimiter="\t", fmt="%.0f")

                os.remove(Path(os.environ["PYP_SCRATCH"]) / f"{f}.txt")
            else:
                logger.info("No changes made to box/{}.box".format(f))
            os.remove(Path(os.environ["PYP_SCRATCH"]) / f"{f}.mod")
            os.remove(Path(os.environ["PYP_SCRATCH"]) / "dummy.mod")
        else:
            logger.warning(f"box/{f}.jpg no such file.")


def tomo_edit(startat, raw, ali, rec, reg, seg, vir, spk, skip, clean):
    parameters = project_params.load_pyp_parameters()

    micrographs = "{}.micrographs".format(parameters["data_set"])

    if not os.path.isfile(micrographs):
        logger.warning("Cannot find %s" % micrographs)
        files = [
            s.replace("raw/", "").replace(".tbz", "") for s in glob.glob("raw/*.tbz")
        ]
    else:
        files = open(micrographs, "r").read().split()

    keep_files = files[:]
    remove_files = []

    done = False

    # clean particles based on the parfile
    # clean[0, 1, 2] - clean, parx, dist
    if clean[0]:

        try:
            with open("{}.films".format(parameters["data_set"]), "r") as f:
                films = [film.strip() for film in f.readlines()]
        except:
            raise Exception(
                "{} does not exists".format("{}.films".format(parameters["data_set"]))
            )

        # if we're not discarding particles with 0 occ
        if not clean[3]:

            # check if re-computing pre-particle scores based on the parfile
            if clean[1] == "":
                logger.warning("Use existing scores in boxes3d for particle sorting")
            elif not os.path.exists(clean[1]):
                raise Exception(f"{clean[1]} does not exists")
            else:
                # parse metadata into numpy array
                par_data = frealign_parfile.Parameters.from_file(clean[1]).data
                # compute per-particle scores and store them into dictionary
                scores = score_particles_fromparx(par_data)

                # parse new scores into 3d boxes
                for film, tiltseries in enumerate(films):
                    box3dfile = "csp/{}_boxes3d.txt".format(tiltseries)
                    newbox3dfile = "csp/{}_boxes3d_clean.txt".format(tiltseries)
                    if not os.path.exists(box3dfile):
                        logger.warning("{} does not exist".format(box3dfile))
                    else:
                        newf = open(newbox3dfile, "w")
                        with open(box3dfile, "r") as f:
                            for line in f.readlines():
                                if line.strip().startswith("PTLIDX"):
                                    newf.write(line)
                                else:
                                    data = line.split()
                                    # PTLIDX, X, Y, Z, Score, Keep
                                    (
                                        data[0],
                                        data[1],
                                        data[2],
                                        data[3],
                                        data[4],
                                        data[5],
                                    ) = (
                                        int(data[0]),
                                        float(data[1]),
                                        float(data[2]),
                                        float(data[3]),
                                        float(data[4]),
                                        str(data[5]),
                                    )

                                    try:
                                        data[4] = scores[film][data[0]]
                                    except:
                                        data[4] = 0
                                        # logger.error(f"Parfile does not match {tiltseries} boxes3d.")

                                    newf.write(
                                        "%8d\t%8.1f\t%8.1f\t%8.1f\t%8.2f\t%8s\n"
                                        % tuple(data)
                                    )
                        newf.close()
                        shutil.copy2(newbox3dfile, box3dfile)
                        os.remove(newbox3dfile)

        # clean particles based on distance, scores ...etc, and update in boxes3d
        if clean[2] > 0:

            films_used_particles = [[film, 0] for film in films]
            film_count = 0
            particle_used_count = 0
            particle_all_count = 0

            for film, tiltseries in enumerate(films):
                box3dfile = "csp/{}_boxes3d.txt".format(tiltseries)
                newbox3dfile = "csp/{}_boxes3d_clean.txt".format(tiltseries)
                particle_used_film = 0

                if not os.path.exists(box3dfile):
                    logger.warning("{} does not exist".format(box3dfile))
                else:
                    newf = open(newbox3dfile, "w")
                    newf.write(
                        "%8s\t%8s\t%8s\t%8s\t%8s\t%8s\n"
                        % ("PTLIDX", "X", "Y", "Z", "Score", "Keep_CSP")
                    )
                    with open(box3dfile, "r") as f:
                        box3d = [line.split() for line in f.readlines()]
                        newbox3d = clean_particles_tomo(box3d, clean[2])

                        for line in newbox3d:
                            newf.write(
                                "%8d\t%8.1f\t%8.1f\t%8.1f\t%8.2f\t%8s\n" % tuple(line)
                            )
                            particle_all_count += 1
                            if "Yes" in line[5]:
                                particle_used_count += 1
                                particle_used_film += 1

                    newf.close()
                    shutil.copy2(newbox3dfile, box3dfile)
                    os.remove(newbox3dfile)

                films_used_particles[film][1] = particle_used_film
                film_count += 1

            logger.warning(
                "{} particles ({:.1f}%) from {} tilt-series will be left after filtering.".format(
                    particle_used_count,
                    (particle_used_count / particle_all_count * 100),
                    film_count,
                )
            )
            """
            # DO NOT update film file because it will mess up retrieving metadata from previous parfile
            # write a new .film file sorted by particle number (more to less) to make cspswarm more efficient
            films_used_particles = sorted(
                films_used_particles, key=lambda x: x[1], reverse=True
            )
            with open("{}.films".format(parameters["data_set"]), "w") as f:
                f.write("\n".join([film[0] for film in films_used_particles]))
            """

        # remove particles that have 0 occ from parx and corresponding lines in allboxes
        if os.path.exists(clean[1]) and clean[3]:

            FILM_COL = 8 - 1
            OCC_COL = 12 - 1
            ORI_TAG = "_original"
            parx_name, parx_format = os.path.splitext(clean[1])
            par = frealign_parfile.Parameters.from_file(clean[1])
            par_data = par.data

            par_data_clean = par_data[par_data[:, OCC_COL] != 0.0]
            allboxes_line_count = 0

            for idx, film in enumerate(films):
                # check which allboxes we should use: frame format (*local.allboxes) is the first priority
                if os.path.exists(os.path.join("csp", film + "_local.allboxes")):
                    allboxes_file = os.path.join("csp", film + "_local.allboxes")
                    allboxes = np.loadtxt(
                        os.path.join("csp", film + "_local.allboxes"), ndmin=2
                    )
                elif os.path.exists(os.path.join("csp", film + ".allboxes")):
                    allboxes_file = os.path.join("csp", film + ".allboxes")
                    allboxes = np.loadtxt(
                        os.path.join("csp", film + ".allboxes"), ndmin=2
                    )
                else:
                    raise Exception(f"{film} allboxes not found")

                allboxes_name, allboxes_format = os.path.splitext(allboxes_file)

                par_data_film = par_data[par_data[:, FILM_COL] == idx]

                if par_data_film.shape[0] != allboxes.shape[0]:
                    raise Exception(
                        f"The number of lines in {clean[1]} and {allboxes} does not match - {par_data_film.shape[0]} v.s. {allboxes.shape[0]}"
                    )

                allboxes = np.delete(
                    allboxes, np.argwhere(par_data_film[:, OCC_COL] == 0), axis=0
                )

                allboxes_line_count += allboxes.shape[0]

                os.rename(allboxes_file, allboxes_name + ORI_TAG + allboxes_format)
                np.savetxt(allboxes_file, allboxes.astype(int), fmt="%i")

            if par_data_clean.shape[0] != allboxes_line_count:
                [
                    os.rename(f, f.replace(ORI_TAG + allboxes_format, allboxes_format))
                    for f in [
                        os.path.join("csp", file)
                        for file in os.listdir("csp")
                        if file.endswith(ORI_TAG + allboxes_format)
                    ]
                ]
                raise Exception(
                    f"After cleaning the total number of lines in {clean[1]} and allboxes does not match - {par_data_clean.shape[0]} v.s. {allboxes_line_count}"
                )

            par_data_clean[:, 0] = np.array(
                [(_i + 1) % 10000000 for _i in range(par_data_clean.shape[0])]
            )
            par.data = par_data_clean
            os.rename(clean[1], clean[1].replace(parx_format, ORI_TAG + parx_format))
            par.write_file(clean[1])

            logger.info("Successfully remove particles from the parfile and allboxes!")

    for f in files:

        if startat != "":
            if f == startat:
                logger.info(f"Starting at tilt-series {startat}")
                startat = ""
            else:
                continue

        # load raw tilt series
        if raw:
            local_run.run_shell_command(
                "{0}/bin/3dmod mrc/{1}_bin.mrc".format(get_imod_path(), f)
            )

        # load aligned tilt series to select bad views
        if ali:
            try:
                if not os.path.isfile("mod/{0}_exclude_views.mod".format(f)):
                    shutil.copy2(
                        "{0}/xclude_model.mod".format(get_parameter_files_path()),
                        "mod/%s_exclude_views.mod" % f,
                    )
                local_run.run_shell_command(
                    "{0}/bin/3dmod mrc/{1}_bin.ali mod/{1}_exclude_views.mod".format(
                        get_imod_path(), f
                    )
                )
            except:
                local_run.run_shell_command(
                    "{0}/bin/3dmod mrc/{1}_bin.ali".format(get_imod_path(), f)
                )

        # load virion model to get rid of false positives
        if rec:
            local_run.run_shell_command(
                "{0}/bin/3dmod -Y -xyz mrc/{1}.rec mod/{1}.vir".format(
                    get_imod_path(), f
                )
            )

        # load tomograms and model with selected areas of interest
        if reg:
            if not os.path.isfile("mod/{0}_regions.mod".format(f)):
                shutil.copy2(
                    "{0}/xclude_regions.mod".format(get_parameter_files_path()),
                    "mod/%s_regions.mod" % f,
                )

            local_run.run_shell_command(
                "{0}/bin/3dmod -Y -xyz mrc/{1}.rec mod/{1}_regions.mod".format(
                    get_imod_path(), f
                )
            )
        # load segmented virions to select bad ones
        if seg:
            if not os.path.isfile("mod/{0}_segment.mod".format(f)):
                shutil.copy2(
                    "{0}/xclude_segment.mod".format(get_parameter_files_path()),
                    "mod/%s_segment.mod" % f,
                )
            local_run.run_shell_command(
                "{0}/bin/3dmod `ls mrc/{1}_vir????_binned_nad.mrc` mod/{1}_segment.mod".format(
                    get_imod_path(), f
                )
            )

        # load segmented virions to select bad ones
        # if os.path.exists( 'mod/{0}_exclude_virions.mod'.format(f) ):
        if vir:
            # HF: add -E 1,2 to enable model mode by deault
            if not os.path.isfile("next/{0}_exclude_virions.mod".format(f)):
                shutil.copy2(
                    "{0}/xclude_virions.mod".format(get_parameter_files_path()),
                    "next/%s_exclude_virions.mod" % f,
                )
            [ local_run.run_shell_command("convert %s %s" % (vir_img, vir_img.replace(".webp", ".png"))) 
                for vir_img in glob.glob(f"webp/{f}_vir????_binned_nad.webp") ]

            local_run.run_shell_command(
                "{0}/bin/3dmod -E 1,2 `ls webp/{1}_vir????_binned_nad.png` next/{1}_exclude_virions.mod".format(
                    get_imod_path(), f
                )
            )

        if spk:
            if not os.path.isfile("mod/{0}.spk".format(f)):
                shutil.copy2(
                    "{0}/xclude_regions.mod".format(get_parameter_files_path()),
                    "mod/%s.spk" % f,
                )
            local_run.run_shell_command(
                "{0}/bin/3dmod -Y -xyz mrc/{1}.rec mod/{1}.spk".format(
                    get_imod_path(), f
                )
            )

        if skip:
            happy = True
        else:
            happy = False

        while not happy:
            nb = input("Keep {0} (yes/no/done)? ".format(f))
            # print nb
            if nb == "n" or nb == "no":
                keep_files.remove(f)
                remove_files.append(f)
                logger.info(f"Removing {f}. {len(keep_files)} images left.")
                happy = True
            elif nb == "d" or nb == "done":
                done = True
                happy = True
            elif nb == "y" or nb == "yes":
                happy = True
            else:
                logger.info("Invalid entry. Please select from (yes,no,done,cancel).")

        if done:
            break

    if not skip:
        if len(remove_files) > 0:
            nb = input("Permanently save image selection (yes/no)?")
            if nb.lower() == "y" or nb.lower() == "yes":

                # backup previous micrograph list
                old_micrographs = (
                    micrographs
                    + "_"
                    + datetime.datetime.fromtimestamp(time.time()).strftime(
                        "%Y%m%d_%H%M%S"
                    )
                )
                shutil.move(micrographs, old_micrographs)

                # save new micrograph list
                f = open(micrographs, "w")
                for k in keep_files:
                    f.write("%s\n" % k)
                f.close()
                logger.info(
                    "%d files kept. Original micrograph list saved to %s",
                    len(keep_files),
                    old_micrographs,
                )

                # save bad micrograph list
                bad_micrographs = (
                    micrographs
                    + "_"
                    + datetime.datetime.fromtimestamp(time.time()).strftime(
                        "%Y%m%d_%H%M%S"
                    )
                    + "_bad"
                )
                f = open(bad_micrographs, "w")
                for k in remove_files:
                    f.write("%s\n" % k)
                f.close()
                logger.info(
                    "%d files removed and saved to %s",
                    len(remove_files),
                    bad_micrographs,
                )
        else:
            logger.info("No images have been discarded.")


def cryolo_3d(
    boxsize, flipyz, recdir, a, inputsize, lpcutoff, thr, tsr, tmem, tmin, skip
):
    config = get_pyp_configuration()
    if not 'cryolo' in config["pyp"]:
        raise Exception('Configuration for crYOLO not found. Please add the location to the cryolo conda environment in the configuration file (section: [pyp], entry: cryolo).')

    if not os.path.isdir("cryolo"):
        os.mkdir("cryolo")

    # flipyz tomo .rec files
    parameters = project_params.load_pyp_parameters()
    micrographs = "{}.reclist".format(parameters["data_set"])

    if not os.path.isfile(micrographs):
        logger.warning("Cannot find %s" % micrographs)
        files = [
            s.replace("mrc/", "").replace(".rec", "") for s in glob.glob("mrc/*.rec")
        ]
        with open(micrographs, "w") as reclist:
            for file in files:
                reclist.write("%s\n" % file)
    else:
        files = open(micrographs, "r").read().split()

    os.chdir("./cryolo")
    n = len(files)
    ## this part need to improve as parallel run. may be array is better.
    sysqueue = parameters["slurm_queue"]
    if not skip:

        header = f"""
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --partition={sysqueue}
#SBATCH --job-name=flipyz
#SBATCH --array=1-{n}
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --ntasks-per-core=1

"""
        with open("job_submit.sh", 'w') as f:
            f.write("#!/bin/bash" + "\n")
            f.write(header)
            f.write("eval `cat jobs.swarm | awk -v line=$SLURM_ARRAY_TASK_ID '{if (NR == line) print}'`")

        for recfile in files:
            folder_name = recfile + "_rec"
            if not os.path.isdir(folder_name):
                os.mkdir(folder_name)
            if flipyz:
                if not os.path.exists("%s/%s.rec" % (folder_name, recfile)):
                    # need version IMOD_4.11.12?
                    command_clip = "{0}/bin/clip flipyz ../{2}/{1}.rec {3}/{1}.rec".format(
                        get_imod_path(), recfile, recdir, folder_name
                    )

                    with open("jobs.swarm", 'a') as f:
                        f.write(command_clip + "\n")
                else:
                    logger.info(".rec files already exist, pass the flipyz step.")
                    pass


            else:
                os.symlink(
                    "../../{0}/{1}.rec".format(recdir, recfile),
                    "{0}/{1}.rec".format(folder_name, recfile),
                )
        if flipyz and os.path.isfile("jobs.swarm"):
            slurm.submit_jobs(".", "job_submit.sh", "flipyz", "flipyz", sysqueue)
            # wait the flipyz jobs finish
            slurm.check_sbatch_job_finish("flipyz")
            if os.path.isfile("jobs.swarm"):
                os.remove("jobs.swarm")

        yolo_ini_dir = "picked_input"
        if not os.path.isdir(yolo_ini_dir):
            os.makedirs(yolo_ini_dir)

        picked_files = [
            s.replace("../next/", "").replace(".next", "")
            for s in glob.glob("../next/*.next")
        ]
        name = picked_files[0]
        pwd = os.getcwd()
        logger.info(pwd)
        for file in picked_files:
            if not os.path.isfile("picked_input/" + file + ".rec"):
                symlink_relative(
                    os.path.join(pwd, file + "_rec", file + ".rec"),
                    os.path.join("picked_input","%s.rec" % file)
                )
            else:
                pass

        x = int(mrc.readHeaderFromFile(yolo_ini_dir + "/" + name + ".rec")["nx"])
        z = int(mrc.readHeaderFromFile(yolo_ini_dir + "/" + name + ".rec")["nz"])
        if not int(inputsize) == x:
            logger.warning(
                "The actual image size in x dimension is %s. Using actual size now." % x
            )
        inputsize = str(x)
        z_height = str(z)
        # convert mod to cryolo CBOX
        for file in picked_files:
            command = "python {3}/src/pyp/analysis/geometry/pyp_convert_coord.py -mod2cryolo -input ../next/{0}.next -output picked_input/{0}.cbox -boxsize {1} -z {2} -s 1".format(
                file, boxsize, z_height, os.environ["PYP_DIR"]
            )
            local_run.run_shell_command(command)

        # cryolo config
        ## do we need conda environment to run the cryolo_gui.py
        cryolo_path = config["pyp"]["cryolo"]
        command = "source activate {cryolo_path}; {cryolo_path}/bin/cryolo_gui.py --ignore-gooey config "\
            + f"--train_image_folder {yolo_ini_dir} --train_annot_folder {yolo_ini_dir} --saved_weights_name cryolo_model.h5 -a {a} --input_size {inputsize} "\
            + f"-nm STANDARD --num_patches 1 --overlap_patches 200 --filtered_output filtered_tmp -f LOWPASS --low_pass_cutoff {lpcutoff} --janni_overlap 24 "\
            + "--janni_batches 3 --train_times 10 --batch_size 4 --learning_rate 0.0001 --nb_epoch 200 --object_scale 5.0 --no_object_scale 1.0 --coord_scale 1.0 "\
            + f"--class_scale 1.0 --debug --log_path logs/ -- config_cryolo.json {boxsize}"

        local_run.run_shell_command(command)

        # cryolo train submit jobs to GPU node
        submit_script = "cryolo_train_submit.sh"
        with open(submit_script, "w") as s:
            header = f"#!/usr/bin/env bash\n#SBATCH --job-name cryolo_train\n#SBATCH -n {parameters['slurm_ntasks']}\n#SBATCH --gres=gpu:1\n#SBATCH -p {parameters['slurm_queue_gpu']}\n#SBATCH --mem={parameters['slurm_memory']}g\n#SBATCH --output cryolo_train.out\n#SBATCH --error cryolo_train.err\n"
            s.write(header)
            s.write(f"source activate {cryolo_path}\n")
            command = "cryolo_gui.py --ignore-gooey train -c config_cryolo.json -w 5 -nc -1 --gpu_fraction 1.0 -e 10 -lft 2 --seed 10 "\
            + """&& echo ${SLURM_JOB_ID} && squeue -j ${SLURM_JOB_ID} \n"""
            s.write(command)

        command = run_slurm(command="sbatch", path=os.getcwd()) + " " + submit_script
        command = run_ssh(command)
        local_run.run_shell_command(command)

        slurm.check_sbatch_job_finish("cryolo_train")

    else:
        picked_files = [
            s.replace("../next/", "").replace(".next", "")
            for s in glob.glob("../next/*.next")
        ]
        name = picked_files[0]
        yolo_ini_dir = "picked_input"
        z = int(mrc.readHeaderFromFile(yolo_ini_dir + "/" + name + ".rec")["nz"])
        z_height = str(z)
        logger.info("Skip cryolo configuration and training. Run prediction now:")

    # crylo_predict submit jobs to GPU nodes
    submit_script = "cryolo_predict_submit.sh"
    with open(submit_script, "w") as s:
        header = f"#!/usr/bin/env bash\n#SBATCH --job-name cryolo_predict\n#SBATCH -n {parameters['slurm_ntasks']}\n#SBATCH --gres=gpu:1\n#SBATCH -p {parameters['slurm_queue_gpu']}\n#SBATCH --mem={parameters['slurm_memory']}g\n#SBATCH --output cryolo_predict.out\n#SBATCH --error cryolo_predict.err\n"
        s.write(header)
        s.write(f"source activate {cryolo_path}\n")
        command = "ls -d *_rec | while read lines; do cryolo_gui.py predict -c config_cryolo.json -w cryolo_model.h5 -i $lines "\
            + f"-o cryolo_output -t {thr} -pbs 3 --gpu_fraction 1.0 -nc -1 -mw 100 -sr 1.41 --tomogram -tsr {tsr} -tmem {tmem} -tmin {tmin} ; done "\
            + """&& echo ${SLURM_JOB_ID} && squeue -j ${SLURM_JOB_ID}\n"""
        s.write(command)
    command = run_slurm(command="sbatch", path=os.getcwd()) + " " + submit_script
    command = run_ssh(command)
    local_run.run_shell_command(command)

    slurm.check_sbatch_job_finish("cryolo_predict")

    # convert back to model
    for boxfile in files:
        if os.path.isfile("cryolo_output/COORDS/%s.coords" % boxfile):
            com_format = (
                """awk '{printf("%4.1f\\t%4.1f\\t%4.1f\\n", $1,$2,$3)}' """
                + "cryolo_output/COORDS/%s.coords > cryolo_output/COORDS/%s.box"
                % (boxfile, boxfile)
            )
            local_run.run_shell_command(com_format)

            command = "python {3}/src/pyp/analysis/geometry/pyp_convert_coord.py -cryolo2mod -input cryolo_output/COORDS/{0}.box -output ../mod/{0}.mod -boxsize {1} -z {2} -s 1".format(
                boxfile, boxsize, z_height, os.environ["PYP_DIR"]
            )
            local_run.run_shell_command(command)
        else:
            pass

    # clean temporary files
    shutil.rmtree("filtered_tmp")
    os.chdir("..")


def ab_initio(parameters):
    # initilization of ab inito parameters
    iter = parameters["refine_iter"]
    running_particles = iter * int(parameters["csp_RandomParticles"])
    if iter == 2:
        all_iters = parameters["refine_maxiter"] - parameters["refine_iter"]
        # the highest resolution limit for ab inito is 16
        low_limit = parameters["csp_InitialResolution"]
        high_limit =  parameters["csp_ResolutionLimit"]
        res_range = low_limit - high_limit
        if res_range < 0:
            raise Exception("Initial resolution limit must be lower than final used resolution")
        else:
            step = round(res_range / all_iters, 2)
            res_limit = [f"{(low_limit - i * step):.1f}" for i in np.arange(all_iters + 1)]
            parameters["metric_rhref"] = parameters["refine_rhref"] = ":".join(res_limit)
            parameters["reconstruct_cutoff"] = "0.1"
            parameters["refine_skip"] = True
            parameters["refine_bsc"] = "0.0"
            parameters["csp_refine_particles"] = False
            parameters["refine_score_weighting"] = False

    else:
        parameters["reconstruct_cutoff"] = "1"
        if iter == 3:
            parameters["csp_refine_particles"] = True
            parameters["csp_tomo_init_InitialSkip"] = True
            parameters["csp_tomo_init_GridSearch"] = True
            parameters["csp_tomo_init_AngleStep"] = 36
            parameters["csp_tomo_init_ShiftStep"] = 20
            parameters["reconstruct_minscore"] = 1
            parameters["reconstruct_maxscore"] = 50
        else:
            parameters["csp_tomo_init_InitialSkip"] = False
        
        if parameters["metric_masking_method"] == "auto" and iter > 3:
            classes = int(project_params.param(parameters["csp_tomo_init_num"], iter))
            dataset = parameters["data_set"]
            # Auto masking the cisTEM way
            # TODO: Do we really need a mask for each class if we are saving into the same refine_maskth parameter? 
            for ref in range(classes):
                current_ref = os.path.join(os.getcwd(), "frealign", "maps", "%s_r%02d_%02d.mrc" % (dataset, ref + 1, iter - 1) )
                voxel_size = float(parameters["scope_pixel"] * parameters["data_bin"] * parameters["extract_bin"])
                radius = parameters["particle_rad"]
                mask_file = mrc.auto_masking(current_ref, voxel_size, radius)
                parameters["metric_maskth"] = mask_file

        if running_particles > 500:
            parameters["csp_tomo_init_ToleranceParticlesShifts"] = 30
            parameters["reconstruct_cutoff"] = "0"
            parameters["csp_tomo_init_ShiftStep"] = 10
            parameters["csp_tomo_init_AngleStep"] = 30
            parameters["refine_bsc"] = "2.0"
            parameters["metric_score_weighting"] = True
            # start to re-evaluate the score
            parameters["refine_skip"] = False

        if iter == 80:
            parameters["csp_tomo_init_ToleranceParticlesShifts"] = 6
            parameters["csp_tomo_init_ShiftStep"] = 6
            parameters["csp_tomo_init_AngleStep"] = 20
            parameters["csp_tomo_init_RandomParticles"] += 30
            parameters["refine_bsc"] = "2.0"
           
            # start to re-evaluate the score
            parameters["refine_skip"] = False

        elif iter == 140:
            parameters["csp_tomo_init_ToleranceParticlesShifts"] = 0
            parameters["csp_tomo_init_AngleStep"] = 10
            parameters["csp_tomo_init_RandomParticles"] += 30
    
    project_params.save_parameters(parameters)


def enable_profiler(parameters=None,path=None):
    if parameters == None:
        parameters = project_params.load_parameters(path)
    if "slurm_profile" in parameters.keys() and parameters["slurm_profile"]:
        pr = cProfile.Profile()
        pr.enable()
        return pr
    else:
        return None 

def disable_profiler(profiler,path=os.getcwd()):
    if profiler != None:
        profiler.disable()
        timestamp = datetime.datetime.fromtimestamp(time.time()).strftime('%Y%m-%d%H-%M%S-') + str(uuid4())
        filename = os.path.join( path, timestamp + ".prof" )
        profiler.dump_stats(filename)
        os.chdir(path)
        command = "/usr/local/envs/pyp/bin/gprof2dot -f pstats {0} | dot -Tpdf -o {1}".format(filename,filename.replace(".prof",".pdf"))
        local_run.run_shell_command(command)
        # os.remove(filename)

def get_free_space(scratch):
    # report space available on local scratch
    command = f"df -h {scratch} 2> /dev/null"
    [ output, error ] = local_run.run_shell_command(command, log_level=logging.NOTSET)
    for line in output.split("\n"):
        if len(line) > 0:
            logger.info(line)

# remove any leftover scratch directories that are older than 1 hour
def clear_scratch(scratch,timeout=60):
    # list all top level directories under scratch folder
    if os.path.exists(scratch):
        for dir in [ name for name in os.listdir(scratch) if os.path.isdir(os.path.join(scratch, name)) ]:
            # check if directory is in the form {SLURM_JOB_ID}_{SLURM_ARRAY_TASK_ID}
            if bool(re.match('[\\d/_]+$',dir)):
                # get list of all files in this directory
                list_of_files = glob.glob(f'{os.path.join(scratch,dir)}/**/*.*',recursive=True)
                if len(list_of_files) > 0:
                    try:
                        # get timestamp of most recent file
                        latest_file = max(list_of_files, key=os.path.getctime)
                        age_in_minutes = ( time.time() - os.path.getctime(latest_file) ) / 60.
                        # if age of most recent file is more than 1 hour, assume this is a zombie folder
                        if age_in_minutes > timeout:
                            try:
                                logger.warning(f"Detected zombie run at {dir}, clearing up files")
                                shutil.rmtree(os.path.join(scratch,dir), ignore_errors=True)
                            except:
                                logger.error(f"Failed to delete folder {dir}")
                                pass
                    except:
                        pass

def tomoswarm_prologue(convert_to_32 = True):
    """ Setup enviroment for running tasks that take a tomogram and produce another tomogram

    Returns
    -------
    args
        Command line arguments
    name
        Name of tilt-series
    project_path
        Project directory
    working_path
        Local scratch directory
    """   
     
    # clear local scratch and report free space
    clear_scratch(Path(os.environ["PYP_SCRATCH"]).parents[0])
    get_free_space(Path(os.environ["PYP_SCRATCH"]).parents[0])

    # figure out project and working directories
    project_path = Path.cwd().parents[0]

    # retrieve command line arguments
    args = project_params.parse_arguments("tomoswarm")
    name = os.path.basename(args.file)

    # read pyp parameters
    parameters = project_params.load_pyp_parameters(project_path)

    if parameters.get("tomo_mem_method") in ("membrain", "easymode") and parameters.get("tomo_mem_use_denoised") and os.path.exists(os.path.join(project_path, "mrc", name + "_den.rec")):
        suffix = "_den"
    else:
        suffix = ""

    working_path = Path(os.environ["PYP_SCRATCH"]) / name
    os.makedirs( working_path, exist_ok=True)

    # move to working directory
    os.chdir(working_path)
    
    rec = os.path.join(project_path, "mrc", name + suffix + ".rec")
    if os.path.exists(rec):
        if parameters.get("tomo_rec_depth") and get_image_mode(rec) != 2 and convert_to_32:
            logger.info("Converting tomogram to 32-bits")
            command = "{0}/bin/newstack -quiet -mode 2 {1} {2}".format(
                get_imod_path(), rec, name + suffix + ".rec"
            )
            local_run.run_shell_command(command)
        else:
            shutil.copy2(rec,working_path)
    
    return args, name, project_path, working_path, parameters
    
DENOISE_SEGMENT_LABEL = "denoise/segment"


def _model_found(parameters, key, step, method, warn):
    """Whether the trained model a method needs exists, warning (once per call site) when it doesn't."""
    model = parameters.get(key)
    if model and os.path.exists(project_params.resolve_path(model)):
        return True
    if warn:
        logger.warning(
            f"{step} is on, but the {method} trained model was not found ({model or 'not set'}): skipping {step.lower()}"
        )
    return False


def _denoising_pending(name, parameters, warn=False):
    """True when the session / pre-processing denoising step below has work to do.

    Runs only when "Denoise tomograms" (tomo_denoise_enable) is on. The denoising blocks
    don't offer that switch and don't come through here: they always denoise.
    """
    if not parameters.get("tomo_denoise_enable") or os.path.exists(name + "_den.rec"):
        return False
    method = parameters.get("tomo_denoise_method")
    model_keys = {
        "isonet": "tomo_denoise_isonet_model",
        "isonet2": "tomo_denoise_isonet2_predict_model",
        "cryocare": "tomo_denoise_cryocare_model",
    }
    if method in model_keys:
        return _model_found(parameters, model_keys[method], "Denoising", method, warn)
    return method in ("topaz", "noise2map", "easymode")


def _segmentation_pending(name, parameters, warn=False):
    """True when the session / pre-processing segmentation step below has work to do.

    Runs only when "Segment tomograms" (tomo_mem_enable) is on. The segmentation blocks
    don't offer that switch and don't come through here: they always segment.
    """
    if not parameters.get("tomo_mem_enable") or os.path.exists(name + "_seg.rec"):
        return False
    method = parameters.get("tomo_mem_method")
    if method == "membrain":
        return _model_found(parameters, "tomo_mem_model", "Segmentation", "MemBrain", warn)
    # easymode and tardis use pre-trained networks
    return True


def denoising_can_overlap_detection(name, parameters):
    """Whether denoising + segmentation can run alongside particle detection/extraction.

    Returns ``(overlap, reason)``; ``reason`` says why not (empty when there is nothing to do).
    Only called for sessions and pre-processing blocks, where detection/extraction read just the
    raw tomogram (MemBrain's _seg.rec is only used by surface picking in tomo-picking-open).
    """
    denoise = _denoising_pending(name, parameters, warn=True)
    segment = _segmentation_pending(name, parameters, warn=True)
    if not denoise and not segment:
        return False, ""
    if parameters.get("tomo_spk_method") == "pyp-eval":
        return False, "particle picking with a trained model also uses the GPU"
    # these run only external commands; others use the joblib worker pool, which does not survive a fork
    if denoise and parameters.get("tomo_denoise_method") != "isonet2":
        return False, f"parallel mode is not supported for denoising with {parameters.get('tomo_denoise_method')}"
    if segment and parameters.get("tomo_mem_method") != "membrain":
        return False, f"parallel mode is not supported for segmentation with {parameters.get('tomo_mem_method')}"
    return True, ""


def prepare_denoise_segment_dir(name, working_path):
    """Scratch folder for the background denoise/segment branch, with links to the inputs it reads.

    A separate folder keeps the branch's temporary files (corrected_tomos/, seg_out/, preview PNGs,
    fixed names such as CLUT.png) away from the files particle detection writes at the same time.
    """
    branch_dir = Path(working_path) / "denoise_segment"
    if branch_dir.exists():
        shutil.rmtree(branch_dir)
    branch_dir.mkdir()
    for suffix in (".rec", "_half1.rec", "_half2.rec", ".pkl", "_den.rec", "_seg.rec"):
        source = Path(working_path) / f"{name}{suffix}"
        if source.exists():
            (branch_dir / source.name).symlink_to(source.resolve())
    return branch_dir


def denoise_and_segment(name, project_path, work_dir, parameters):
    """Denoise and/or segment the tomogram for sessions and pre-processing blocks.

    Runs in ``work_dir`` (the scratch folder, or the background branch's own folder) and copies
    results to the project with tomoswarm_epilogue(cleanup=False).
    """
    t = timer.Timer(text="Denoising + segmentation took: {}", logger=logger.info)
    t.start()

    output = ""
    if _denoising_pending(name, parameters):
        match parameters.get("tomo_denoise_method"):
            case "isonet":
                if os.path.exists(project_params.resolve_path(parameters.get("tomo_denoise_isonet_model"))):
                    output = isonet_tools.isonet_predict( name, project_path, parameters)
                else:
                    logger.info("IsoNet model not found, skipping denoising")
            case "isonet2":
                if os.path.exists(project_params.resolve_path(parameters.get("tomo_denoise_isonet2_predict_model"))):
                    output = isonet_tools.isonet2_predict( name, project_path, parameters)
                else:
                    logger.info("IsoNet2 model not found, skipping denoising")
            case "topaz":
                topaz_temp = work_dir / "topaz_temp"
                os.makedirs( topaz_temp, exist_ok=True)
                output = topaz.topaz_tomo_denoise(name, parameters, raw_rec_location=Path.cwd(), working_path=topaz_temp)
            case "cryocare":
                if os.path.exists(project_params.resolve_path(parameters.get("tomo_denoise_cryocare_model"))):
                    output = cryocare.cryocare_predict( work_dir, project_path, name, parameters)
                else:
                    logger.info("cryoCARE model not found, skipping denoising")
            case "noise2map":
                first_half = name + "_half1.rec"
                second_half = first_half.replace("_half1.rec","_half2.rec")

                for half_map in [first_half, second_half]:
                    if not os.path.exists(half_map):
                        parent_mrc_location = project_params.find_in_data_parents(
                            parameters.get("data_parent"), "mrc", Path(half_map).name
                        )
                        assert parent_mrc_location is not None, f"Half-map {Path(half_map).name} not found in upstream block, please generate half-tomograms before running Noise2Map"

                        # link half tomogram to mrc/ directory
                        symlink_relative( parent_mrc_location, half_map )
                output = warptools_noise2map(first_half, parameters, tomogram=True)
            case "easymode":
                easymode_temp = work_dir / "easymode_temp"
                os.makedirs( easymode_temp, exist_ok=True)
                output = easymode.run_easymode_denoise(name, parameters, raw_rec_location=Path.cwd(), working_path=easymode_temp)
            case _:
                pass
        os.chdir(work_dir)
        if os.path.exists(output):
            tomoswarm_epilogue( output, name, project_path, work_dir, parameters, denoise = True, cleanup = False )

    if _segmentation_pending(name, parameters):
        new_reconstruction = ""
        match parameters.get("tomo_mem_method"):
            case "membrain":
                if os.path.exists(project_params.resolve_path(parameters.get("tomo_mem_model"))):
                    new_reconstruction = MemBrain.run_membrain( project_path, name, parameters )
                else:
                    logger.info("MemBrain model not found, skipping segmentation")
            case "easymode":
                new_reconstruction = easymode.run_easymode_segmentation( name, parameters, work_dir, project_path )
            case _:
                new_reconstruction = Tardis.run_tardis( name, parameters )
        os.chdir(work_dir)
        if os.path.exists(new_reconstruction):
            tomoswarm_epilogue( new_reconstruction, name, project_path, work_dir, parameters, segmentation = True, cleanup = False )

    t.stop()


def tomoswarm_epilogue( new_reconstruction, name, project_path, working_path, parameters, denoise=False, segmentation=False, cleanup = True ):
    """ Save resulting tomogram and update corresponding images and metadata

    Parameters
    ----------
    new_reconstruction
        Name of new reconstruction
    name
        Name of tilt-series
    project_path
        Project directory
    output
        Location to save the result in the project folder
    parameters :
        pyp parameters
    """
    
    if denoise:
        ext = "_den"
    elif segmentation:
        ext = "_seg"
    else:
        ext = "_rec"
    
    # generate webp files for visualization
    plot.tomo_slicer_gif( new_reconstruction, name + ext + ".webp", True )
    
    # copy outputs to project folder
    target = os.path.join( project_path, "mrc", name + ext + ".rec" )

    if os.path.exists(target):
        os.remove(target)

    if parameters.get("tomo_rec_depth") and not segmentation:
        logger.info("Converting tomogram to 16-bits")
        command = f"{get_imod_path()}/bin/newstack -quiet -mode 12 {new_reconstruction} {target}"
        local_run.run_shell_command(command)
    else:
        shutil.copy2( new_reconstruction, target )

    if segmentation and parameters.get("tomo_mem_store_probabilities"):
        scores_name = name + "_scores.rec"
        scores_target = os.path.join(project_path, "mrc", name + ext + "_scores.rec")

        shutil.copy2(scores_name, scores_target)

    if denoise or segmentation:
        extensions = [ ext + "_rec.webp", ext + "_sides.webp", ext + ".webp", ext + "_mid.webp" ]
        for pattern in extensions:
            if os.path.exists(name + pattern):
                target = os.path.join( project_path, 'webp', name + pattern )
                if os.path.exists(target):
                    os.remove(target)
                shutil.copy2( name + pattern, target )
    else:
        extensions = [ "_rec.webp", "_sides.webp", ".webp", "_mid.webp", "_half1.webp", "_half1_sides.webp", "_half1_mid.webp", "_half2.webp", "_half2_sides.webp", "_half2_mid.webp" ]
        for pattern in extensions:
            if os.path.exists(name + pattern):
                target = os.path.join( project_path, 'webp', name + pattern )
                if os.path.exists(target):
                    os.remove(target)
                shutil.copy2( name + pattern, target )

    # read metadata from pickle file
    pkl_file = os.path.join( project_path, "pkl", f"{name}.pkl" )
    if os.path.exists(pkl_file) and cleanup:
        metadata_object = pyp_metadata.LocalMetadata( os.path.join(project_path,"pkl", f"{name}.pkl"), is_spr=False)
    
        # dump files to local scratch
        metadata_object.meta2PYP( path=working_path, data_path=os.path.join(project_path, "raw/"))
        [ os.remove(i) for i in glob.glob(f"{name}*.*") if Path(i).suffix != ".ctf" ]

        # read metadata from pickle file and send to website
        import pandas as pd
        tilt_metadata = pd.read_pickle(f"{os.path.join(project_path,'pkl',name)}.pkl")
        save_tiltseries_to_website(name, tilt_metadata['web'])

# update particle metadata
def update_metadata_coordinates(parameters):
    """Update metadata files based on manual coordinate files generated by nextPYP

    Args:
        parameters (dict): pyp parameters
    """
    micrographs_file = f"{parameters.get('data_set')}.micrographs"
    micrograph_list = [line.strip() for line in open(micrographs_file, "r")]

    # detect all .next files in next/
    next_files = [Path(f).stem for f in glob.glob(os.path.join("next", "*.next")) if Path(f).name != "virion_thresholds.next"]

    is_spr = parameters.get("data_mode") == "spr"
    
    total_virions = 0
    for tilt_series_name in micrograph_list:
        
        # retrieve metadata from pkl file
        pkl_file = os.path.join("pkl", tilt_series_name + ".pkl")
        metadata = pyp_metadata.LocalMetadata(pkl_file, is_spr)
        
        # clear virion/spike coordinates, if any
        metadata.data.pop("box", None)
        metadata.data.pop("vir", None)

        # remove original pkl file to allow saving of modified metadata
        try:
            os.remove(pkl_file)
            [os.remove(f) for f in glob.glob(os.path.join("sva","*_vir????.txt"))]
        except:
            pass

        # retrieve tilt-series name and add to list
        if tilt_series_name in next_files:
    
            # read unbinned coordinates from website
            next_file = os.path.join("next",tilt_series_name+".next")
            coordinates = np.loadtxt(next_file,ndmin=2)

            if coordinates.size > 0:                

                logger.debug(f"Reading {coordinates.shape[0]:,} particle coordinates from {next_file}")

                if not is_spr:
                    # convert to binned coordinates
                    coordinates /= parameters.get("tomo_rec_binning")
                    
                    # swap y and z                
                    coordinates[:,-1] /= parameters.get("tomo_vir_binn")
                else:
                    # add extra columns for SPR                    
                    extra_columns = np.zeros( (coordinates.shape[0],3) )
                    extra_columns[:,1] = 1.0 # inside
                    coordinates = np.hstack( (coordinates, extra_columns) )
                    coordinates[:,2] = 0.0 # reset particle radius

                # add manual coordinates to metadata
                header = metadata.files["box"]["header"]
                import pandas as pd
                df = pd.DataFrame(coordinates, columns=header)
                
                if is_spr:
                    metadata.updateData({'box':df})
                else:
                    metadata.updateData({'vir':df})

                total_virions += coordinates.shape[0]

            # clean up
            os.remove(next_file)

        # save metadata to pkl file
        metadata.write()        

    logger.info(f"Detected a total of {total_virions:,} manually picked particles/virions")
                
def update_metadata_coordinates_and_merge(project_path,working_path,parameters):

    from pyp.extract.tomo_extract import resolve_initial_orientation

    orientation_policy = resolve_initial_orientation(parameters)
    micrographs_file = f"{os.path.join(project_path, parameters.get('data_set'))}.micrographs"
    micrograph_list = [line.strip() for line in open(micrographs_file, "r") if line.strip()]

    # keep track of used tilt-series
    films_list = []
    
    # detect all .next files in next/
    next_files = [Path(f).stem for f in glob.glob( os.path.join(project_path,"next", "*.next")) if Path(f).name != "virion_thresholds.next"]

    logger.warning(f"Updating metadata and reordering micrograph/tilt-series list")
    with tqdm(desc="Progress", total=len(micrograph_list), file=TQDMLogger()) as pbar:
        for tilt_series_name in micrograph_list:
            
            # retrieve metadata from pkl file
            pkl_file = os.path.join(project_path,"pkl", tilt_series_name + ".pkl")
            metadata = pyp_metadata.LocalMetadata(pkl_file, is_spr=False)
            
            # clear virion/spike coordinates, if any
            metadata.data.pop("box", None)
            metadata.data.pop("vir", None)

            # remove original pkl file to allow saving of modified metadata
            try:
                os.remove(pkl_file)
                [os.remove(f) for f in glob.glob(os.path.join("sva","*_vir????.txt"))]
            except:
                pass

            # go to working directory
            os.chdir(working_path)

            # retrieve tilt-series name and add to list
            if tilt_series_name in next_files:
        
                # read unbinned coordinates from website
                next_file = os.path.join(project_path,"next",tilt_series_name+".next")
                coordinates = np.loadtxt(next_file,ndmin=2)

                if len(coordinates) > 0:
                    # add to list of used tilt-series
                    films_list.append(tilt_series_name)
                    
                    # convert to binned coordinates
                    coordinates /= parameters.get("tomo_rec_binning")
                    
                    # swap y and z                
                    coordinates = coordinates.copy()[:,[0,2,1,3]]

                    # add manual coordinates to metadata
                    header = metadata.files["box"]["header"]
                    import pandas as pd
                    df = pd.DataFrame(coordinates, columns=header)
                    metadata.updateData({'box':df})

                    # dump to local scratch                
                    metadata.meta2PYP(path=working_path, data_path=os.path.join(project_path, "raw/"))
                                
                    # clean up
                    os.remove(next_file)

                # Identify manually ignored views
                excluded_views = []
                if "exclude" in metadata.data:
                    [ excluded_views.append(f + 1) for f in metadata.data["exclude"].to_numpy()[:,-1] ]

                # create link to tomogram in local scratch
                reconstruction_file = os.path.join( project_path,"mrc", tilt_series_name + ".rec" )
                if os.path.exists(reconstruction_file):
                    os.symlink( reconstruction_file, Path(reconstruction_file).name )

                x, y = metadata.data['global_ctf'].to_numpy().astype('int')[6:8,0]

                # create txt files
                detect_tomo.extract_spk_direct(
                    parameters=parameters, 
                    name=tilt_series_name, 
                    x=x,
                    y=y,
                    binning=parameters.get("tomo_rec_binning"), 
                    zfact="", 
                    tilt_angles=metadata.data["tlt"].to_numpy(),
                    tilt_options="-MODE 2 -OFFSET 0.00 -PERPENDICULAR -RADIAL {0},{1} -SCALE 0.0,0.002 -SUBSETSTART 0,0 -XAXISTILT 0.0 -FlatFilterFraction 0.0 {2}".format(parameters["tomo_rec_lpradial_cutoff"], parameters["tomo_rec_lpradial_falloff"], excluded_views),
                    calculate_normals=True,
                    orientation_policy=orientation_policy,
                )
                
                # save txt files to sva/
                txt_files = glob.glob("*_vir????.txt")
                for txt_file in txt_files:
                    shutil.copy2( txt_file, os.path.join(project_path, "sva", txt_file))

            # save metadata to pkl file
            metadata.write()
            pbar.update(1)
        
    # go back to project directory
    os.chdir(project_path)
    
    # create frealign directory, if needed
    os.makedirs('frealign',exist_ok=True)

    # set particle radius based on vir information, if needed
    if parameters["tomo_spk_rad"] == 0 and parameters["tomo_vir_rad"] > 0:
        parameters["tomo_spk_rad"] = parameters["tomo_vir_rad"]
    
    # generate *_volumes.txt file
    generate_list_of_all_subvolumes(parameters)

    # save sorted final micrograph list (excluding micrographs with no boxes)
    inputlist = get_new_input_list(parameters, films_list)

    if len(inputlist) > 0:
        films = parameters["data_set"] + ".films"
        if Path(films).is_symlink():
            os.remove(films)
        with open(films, "w") as f:
            f.write("\n".join(inputlist))
            f.close()

def sync_parameters(parameters):
    
    # read specification file to figure out default parameters
    import toml
    specifications = toml.load("/opt/pyp/config/pyp_config.toml")

    # SPA picking UI uses detect2d_*; runtime expects detect_*. Remap before
    # parameter_force_check so defaults like detect_method="none" do not look
    # like a user change relative to a previous detect2d_method value.
    if parameters.get("micromon_block") == "sp-picking":
        parameters = project_params.transfer_detect2d_to_detect(parameters)
        project_params.check_picking_radius(parameters)
    # Particle picking (train/eval) UI uses detect2d_nn_*; the trainers and
    # detect.pick_particles read detect_method, detect_nn2d_* and detect_topaz2d_*.
    elif parameters.get("micromon_block") in project_params.SPR_NN_PICKING_BLOCKS:
        parameters = project_params.transfer_detect2d_nn(parameters, specifications)

    # copy tomo_pick_vir to tomo_vir and tomo_spk_vir
    if parameters["micromon_block"] != "tomo-preprocessing" and parameters["micromon_block"] != "" and parameters["micromon_block"] != "tomo-pure-preprocessing" and parameters.get('data_mode') != "spr":
        new_parameters = parameters.copy()
        for k in parameters.keys():
            if k.startswith("tomo_pick_vir_") and k.replace("tomo_pick_","") in specifications.get("tabs").get("tomo_pick") and parameters.get("tomo_pick_method") == "virions":
                default = specifications.get("tabs").get("tomo_pick").get(k.replace("tomo_pick_","")).get("default")
                if parameters[k] != default:
                    logger.trace(f"Replacing {k.replace('tomo_pick_vir_','tomo_vir_')} <- {k} with value {parameters[k]}")
                    new_parameters[k.replace("tomo_pick_vir_","tomo_vir_")] = parameters[k]
            # map particle picking methods
            elif k == "tomo_pick_method":
                if parameters[k] not in ("virions", "pytom", "warp"):
                    new_parameters["tomo_spk_method"] = parameters[k]
            # copy tomo_pick_ to tomo_spk
            elif k.startswith("tomo_pick_") and k.replace("tomo_pick_","") in specifications.get("tabs").get("tomo_pick") and ( "_vir_" not in k or parameters.get("tomo_pick_method") == "virions" ):
                default = specifications.get("tabs").get("tomo_pick").get(k.replace("tomo_pick_","")).get("default")
                if parameters[k] != default and not k.endswith('_method'):
                    logger.trace(f"Replacing {k.replace('tomo_pick_','tomo_spk_')} <- {k} with value {parameters[k]}")
                    new_parameters[k.replace("tomo_pick_","tomo_spk_")] = parameters[k]
            # copy tomo_srf parameters to tomo_vir
            if k.startswith("tomo_srf_"):
                default = specifications.get("tabs").get("tomo_srf").get(k.replace("tomo_srf_","")).get("default")
                if parameters[k] != default:
                    logger.trace(f"Replacing {k.replace('tomo_srf_','tomo_vir_')} <- {k} with value {parameters[k]}")
                    new_parameters[k.replace("tomo_srf_","tomo_vir_")] = parameters[k]
            if k.startswith("tomo_sphere_"):
                default = specifications.get("tabs").get("tomo_sphere").get(k.replace("tomo_sphere_","")).get("default")
                if parameters[k] != default:
                    logger.trace(f"Replacing {k.replace('tomo_sphere_','tomo_vir_seg_')} <- {k} with value {parameters[k]}")
                    new_parameters[k.replace("tomo_sphere_","tomo_vir_seg_")] = parameters[k]

        parameters = new_parameters.copy()

    block = str(parameters.get("micromon_block") or "").replace("_", "-")
    if parameters.get("data_mode") == "tomo" and block in {
        "tomo-stack-extract", "sp-masking", "spr-tomo-map-mask",
        "sp-image-handler", "spr-tomo-image-handler", "tomo-mcore-refine",
    } and warptools.extract_particle_export_method(parameters) == "warp":
        try:
            diameter = float(parameters.get("extract_particle_diameter") or 0)
        except (TypeError, ValueError):
            diameter = 0
        if math.isfinite(diameter) and diameter > 0:
            # These blocks inherit extraction size, not an older picking radius.
            parameters["particle_rad"] = diameter / 2
    return parameters


def describe_allocation(tasks_per_node):
    """Say where this job is running and what SLURM gave it.

    SLURM counts tasks and memory per node, so a job spanning several nodes has
    that much on each one. Report the totals, since that is what was asked for
    in the Resources tab, and keep the per-node figures alongside them.
    """
    hosts = slurm_allocated_hosts()
    mem_mb = os.environ.get("SLURM_MEM_PER_NODE")
    memory_per_node = f"{int(mem_mb) / 1024:.0f} GB of RAM" if mem_mb else ""

    def resources(tasks, memory):
        return f"{tasks} task(s)" + (f" and {memory}" if memory else "")

    if len(hosts) <= 1:
        return socket.gethostname(), resources(tasks_per_node, memory_per_node)

    listed = ", ".join(hosts[:4])
    if len(hosts) > 4:
        listed += f", and {len(hosts) - 4} more"
    where = f"{len(hosts)} nodes ({listed})"

    memory_total = (
        f"{int(mem_mb) * len(hosts) / 1024:.0f} GB of RAM" if mem_mb else ""
    )
    used = resources(tasks_per_node * len(hosts), memory_total)
    return where, f"{used} ({resources(tasks_per_node, memory_per_node)} per node)"


if __name__ == "__main__":

    # nextpyp doctor --smoke and the upgrade's check before the switch run: pyp --version
    # Exit before logger/config setup so a bare container probe does not need a host config
    # or a project cwd. It stays outside the try below: that bare except turns any exit,
    # sys.exit(0) included, into a traceback and exit status 1.
    if len(sys.argv) == 2 and sys.argv[1] in ("--version", "-V"):
        if "PYP_DIR" not in os.environ:
            print("ERROR: You must define environment variable $PYP_DIR", file=sys.stderr)
            sys.exit(1)
        print(toml.load(os.path.join(os.environ["PYP_DIR"], "nextpyp.toml"))["version"])
        sys.exit(0)

    try:

        # set logging level
        log_level = parse_logger_level()
        logger.setLevel(log_level)
        for handler in logger.handlers:
            handler.setLevel(log_level)
        mpi_tasks = mpi.initialize_worker_pool()

        jobid = None
        if "SLURM_ARRAY_JOB_ID" in os.environ and "SLURM_ARRAY_TASK_ID" in os.environ:
            jobid = f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ['SLURM_ARRAY_TASK_ID']}"
        elif "SLURM_JOB_ID" in os.environ:
            jobid = os.environ["SLURM_JOB_ID"]
        else:
            jobid = f"{random.randint(100000000,999999999)}_1"
            os.environ["SLURM_JOB_ID"] = jobid

        # initialize various parameters
        if not "PYP_DIR" in os.environ:
            raise Exception("You must define environment variable $PYP_DIR")

        # retrieve version number
        version = toml.load(os.path.join(os.environ['PYP_DIR'],"nextpyp.toml"))['version']
        where, resources = describe_allocation(mpi_tasks)

        if jobid is None:
            logger.info(f"Running nextPYP v{version} on {where} using {resources}")
        else:
            logger.info(
                f"Job {jobid} running nextPYP v{version} on {where} using {resources}"
            )

        config = get_pyp_configuration()
        
        # display GPU info, if available
        cuda_info.get_gpu_info()
 
        os.environ["OMP_NUM_THREADS"] = os.environ["IMOD_PROCESSORS"] = "1"

        os.environ["PYTHONDIR"] = "{0}/src".format(os.environ["PYP_DIR"])
        os.environ["SHELLDIR"] = "{0}/shell".format(os.environ["PYP_DIR"])

        os.environ["PYP_PYTHON"] = "Anaconda2/2.7.13"
        scratch_config = config["pyp"]["scratch"]
        if "$" in scratch_config:
            os.environ["PYP_SCRATCH"] = os.path.expandvars(config["pyp"]["scratch"])
        else:
            os.environ["PYP_SCRATCH"] = scratch_config
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["PBS_O_WORKDIR"] = os.getcwd()

        os.environ["PYP_SCRATCH"] = str(
            Path(os.environ["PYP_SCRATCH"]) / os.environ["USER"] / jobid
        )

        # global variable to keep track of local scratch location
        LOCAL_SCRATCH = os.environ["PYP_SCRATCH"]
        
        # global variable to keep scratch after run
        KEEP_SCRATCH = False

        try:
            try:
                os.makedirs(LOCAL_SCRATCH, exist_ok=True)
                logger.info("Created temporary folder " + LOCAL_SCRATCH)
            except:
                logger.warning("Could not create temporary folder " + LOCAL_SCRATCH)

            # TODO: switch to pyp.system.utils.get_imod_path()
            os.environ["IMAGICDIR"] = "/usr/bin"
            os.environ["IMOD_DIR"] = get_imod_path()

            os.environ["LD_LIBRARY_PATH"] = "{0}:{1}".format(
                    os.environ["LD_LIBRARY_PATH"], '/usr/local/pkgs/fftw-3.3.10-nompi_hf0379b8_106/lib/'
                )

            os.environ["RELIONDIR"] = "{0}/relion-1.2".format(os.environ["PYP_DIR"])
            os.environ["JASPERDIR"] = "{0}/jasper".format(os.environ["PYP_DIR"])
            os.environ["MCR_CACHE_ROOT"] = os.environ[
                "PYP_SCRATCH"
            ]  # need to avoid problem with Matlab-related Jasper error
            if "PYTHONPATH" in os.environ:
                os.environ["PYTHONPATH"] = "{0}:{1}".format(
                    os.environ["PYTHONPATH"], os.environ["PYTHONDIR"]
                )
            else:
                os.environ["PYTHONPATH"] = os.environ["PYTHONDIR"]

            # configure IMOD not to save backup files
            os.environ["IMOD_NO_IMAGE_BACKUP"] = "1"

            current_directory = os.getcwd()
            job_name = None

            # if pyp was launched by the webserver, do some additional initialization
            if Web.exists:
                Web.init_env()
            else:
                # keep track of issued commands
                try:
                    with open(".pyp_history", "a") as f:
                        timestamp = datetime.datetime.fromtimestamp(time.time()).strftime(
                            "%Y/%m/%d %H:%M:%S "
                        )
                        f.write(timestamp + " ".join(sys.argv) + "\n")
                except:
                    logger.warning(f"Can't write to {os.getcwd()}/.pyp_history")
                    pass
            # daemon
            if "pypdaemon" in os.environ:

                try:
                    del os.environ["pypdaemon"]

                    # load existing parameters or from data_parent
                    parser = argparse.ArgumentParser(add_help=False)
                    parser.add_argument("-data_mode", "--data_mode")
                    args, unknown = parser.parse_known_args()
                    parent_parameters = vars(args)

                    # parse arguments (same as pyp parser)
                    parameters = project_params.load_parameters()
                    # keys the website sent explicitly (it omits values equal to their default)
                    web_keys = set(parameters.keys()) if parameters else set()
                    args = project_params.parse_parameters(parameters,"stream",parent_parameters["data_mode"])

                    # extract tilt-angles from dm4 header before compressing
                    if 'stream_compress' in args and args['stream_compress'] != "none":
                        output_dir = project_params.resolve_path(args["stream_transfer_target"])
                        if output_dir and os.path.exists(output_dir):
                            data_dir = output_dir
                        else:
                            data_dir = config["stream"]["target"]
                        if args.get("stream_session_group") != None and args.get("stream_session_name") != None:
                            session_dir = os.path.join(data_dir, args["stream_session_group"], args["stream_session_name"])
                        else:
                            session_dir = data_dir
                        data_path = Path(project_params.resolve_data_path(args["data_path"]))
                        args['movie_pattern'] = args['movie_pattern'].replace( data_path.suffix, '.' + args['stream_compress'] )
                        project_params.save_pyp_parameters(args,session_dir)

                    pyp_daemon.pyp_daemon(args, web_keys=web_keys)
                except:
                    raise

            # daemon
            elif "sess_img" in os.environ:

                try:
                    del os.environ["sess_img"]

                    # parse arguments (same as pyp parser)
                    parameters = project_params.load_parameters("..")
                    args = project_params.parse_parameters(parameters,"stream",parameters["data_mode"])

                    pyp_daemon.pyp_daemon_process(args)
                    logger.info("nextPYP (sess_img) finished successfully")
                except:
                    logger.error("nextPYP (sess_img) failed")
                    raise

            # merge
            elif "sprmerge" in os.environ:

                try:
                    del os.environ["sprmerge"]
                    # job_name = "sprmerge"

                    cwd = os.getcwd()
                    spa_Tlog = {}

                    if "PBS_O_WORKDIR" in os.environ:
                        if (
                            "swarm" in os.environ["PBS_O_WORKDIR"]
                            and not "swarm" in os.getcwd()
                        ):
                            os.chdir(os.environ["PBS_O_WORKDIR"])

                    os.chdir(os.pardir)

                    logger.info(f"Running merge from {os.getcwd()}")

                    parameters = project_params.load_parameters()
                    # the re-submitted items read the saved force flags, so clear them
                    # only once no item is waiting to be re-run
                    if not spr_merge(parameters):
                        parameters["movie_force"] = parameters["ctf_force"] = parameters["detect_force"] = False
                        project_params.save_pyp_parameters(parameters)

                    logger.info("nextPYP (sprmerge) finished successfully")
                except:
                    logger.error("nextPYP (sprmerge) failed")
                    raise

            # swarm
            elif "sprswarm" in os.environ:

                del os.environ["sprswarm"]
                job_name = "sprswarm"

                cwd = os.getcwd()
                args = project_params.parse_arguments("sprswarm")
                local_scratch = os.path.join(LOCAL_SCRATCH,os.path.basename(args.file))
                KEEP_SCRATCH = args.keep
                try:
                    parameters = project_params.load_pyp_parameters(path="../")

                    # clear local scratch and report free space
                    clear_scratch(Path(local_scratch).parents[0],parameters["slurm_zombie"])
                    get_free_space(Path(local_scratch).parents[0])

                    spr_swarm(args.path, args.file, args.debug, args.keep, args.skip)

                    logger.info("nextPYP (sprswarm) finished successfully")
                except:
                    logger.error("nextPYP (sprswarm) failed")
                    raise
                finally:
                    # we are done, clear local scratch
                    if os.path.exists(local_scratch) and not args.keep:
                        os.chdir(LOCAL_SCRATCH)
                        shutil.rmtree(local_scratch)

            # swarm
            elif "tomoswarm" in os.environ:

                del os.environ["tomoswarm"]
                job_name = "tomoswarm"

                args = project_params.parse_arguments("tomoswarm")
                local_scratch = os.path.join(LOCAL_SCRATCH,os.path.basename(args.file))
                KEEP_SCRATCH = args.keep
                try:
                    parameters = project_params.load_pyp_parameters(project_params.resolve_path(args.path))

                    # clear local scratch and report free space
                    clear_scratch(Path(local_scratch).parents[0])
                    get_free_space(Path(local_scratch).parents[0])

                    tomo_swarm(args.path, args.file, args.debug, args.keep, args.skip)

                    logger.info("nextPYP (tomoswarm) finished successfully")

                except:
                    logger.error("nextPYP (tomoswarm) failed")
                    raise

                finally:
                    # we are done, clear local scratch
                    if os.path.exists(local_scratch) and not args.keep:
                        os.chdir(LOCAL_SCRATCH)
                        shutil.rmtree(local_scratch)

            elif "tomomerge" in os.environ:

                try:
                    del os.environ["tomomerge"]
                    job_name = "tomomerge"

                    if "PBS_O_WORKDIR" in os.environ:
                        if (
                            "swarm" in os.environ["PBS_O_WORKDIR"]
                            and not "swarm" in os.getcwd()
                        ):
                            os.chdir(os.environ["PBS_O_WORKDIR"])

                    os.chdir(os.pardir)

                    parameters = project_params.load_pyp_parameters()
                    tomo_merge(parameters)
                    # reset all flags for re-calculation
                    parameters["movie_force"] = parameters["ctf_force"] = parameters["detect_force"] = parameters["tomo_vir_force"] = parameters["tomo_ali_force"] = parameters["tomo_rec_force"] = parameters["tomo_mem_force"] = parameters["tomo_denoise_force"] = parameters["data_import"] = False
                    project_params.save_pyp_parameters(parameters)
                    logger.info("nextPYP (tomomerge) finished successfully")
                except:
                    logger.info("nextPYP (tomomerge) failed")
                    raise

            elif "tomoedit" in os.environ:

                try:
                    del os.environ["tomoedit"]

                    args = project_params.parse_arguments("tomoedit")

                    if not (
                        args.raw
                        or args.ali
                        or args.rec
                        or args.vir
                        or args.reg
                        or args.seg
                        or args.spk
                        or args.clean
                    ):
                        raise Exception(
                            "You must specify at least one of -raw, -ali, -rec, -vir, -seg, -spk, -reg or -clean."
                        )

                    tomo_edit(
                        args.startat,
                        args.raw,
                        args.ali,
                        args.rec,
                        args.reg,
                        args.seg,
                        args.vir,
                        args.spk,
                        args.skip,
                        [args.clean, args.parx, args.dist, args.discard],
                    )
                    logger.info("nextPYP (tomoedit) finished successfully")
                except:
                    logger.error("nextPYP (tomoedit) failed")
                    raise

            elif "boxedit" in os.environ:

                try:
                    del os.environ["boxedit"]

                    args = project_params.parse_arguments("boxedit")

                    box_edit(args.skip, args.startat)
                    logger.info("nextPYP (boxedit) finished successfully")
                except:
                    logger.error("nextPYP (boxedit) failed")
                    raise

            elif "import_star" in os.environ:

                try:
                    del os.environ["import_star"]

                    parameters = parse_arguments("import_star")
                    project_params.save_parameters(parameters)

                    if parameters != 0:

                        if "import_read_star" in parameters.keys() and parameters["import_read_star"] and len(glob.glob("pkl/*")) == 0:

                            mode = parameters["data_mode"].lower()
                            if "spr" in mode:
                                set_up.prepare_spr_dir()
                            else:
                                set_up.prepare_tomo_dir()

                            dataset = parameters["data_set"]

                            globalmeta = pyp_metadata.GlobalMetadata(
                            dataset,
                            parameters,
                            imagelist="",
                            mode=mode,
                            getpickle=False,
                            parfile="",
                            path="./pkl"
                            )

                            refine_star_file = project_params.resolve_path(parameters["import_refine_star"])

                            rln_path = project_params.resolve_path(parameters["import_relion_path"])

                            if "spr" in mode:
                                if "import_motion_star" in parameters and parameters["import_motion_star"] is not None:
                                    motion_star_file = project_params.resolve_path(parameters["import_motion_star"])
                                else:
                                    motion_star_file = None
                                new_imagelist, parameters = globalmeta.SpaStar2meta(refine_star_file, motion_star_file, rln_path=rln_path, linkavg=True, parameters=parameters)
                            else:
                                tomo_star_file = project_params.resolve_path(parameters["import_tomo_star"])
                                if "import_tomo_motion_star" in parameters and parameters["import_tomo_motion_star"] is not None:
                                    motion_star_file = project_params.resolve_path(parameters["import_tomo_motion_star"])
                                else:
                                    motion_star_file = None
                                if parameters["import_tomo_star_version"] == "version4":
                                    new_imagelist, parameters = globalmeta.TomoStar2meta(tomo_star_file, refine_star_file, rln_path=rln_path, parameters=parameters)
                                elif parameters["import_tomo_star_version"] == "version5":
                                    tilt_series_star_file = project_params.resolve_path(parameters["import_tilt_series_star"])
                                    new_imagelist, parameters = globalmeta.TomoStar2metaV5(
                                        tomo_star_file=tomo_star_file, 
                                        tilt_series_star_file=tilt_series_star_file, 
                                        refine_star_file=refine_star_file,
                                        motion_star_file=motion_star_file,
                                        rln_path=rln_path,
                                        parameters=parameters)
                                else:
                                    raise Exception(f"Unknown version of relion: {parameters['import_tomo_star_version']}")

                            # write new film file to PYP
                            filmname = dataset + ".films"
                            micrographs = dataset + ".micrographs"
                            filmarray = np.array(new_imagelist).reshape(-1, 1)
                            np.savetxt(filmname, filmarray, fmt="%s", comments="")
                            shutil.copy2(filmname, micrographs)

                            if "spr" in mode:
                                # mag = parameters["scope_mag"]
                                globalmeta.star2par(refine_star_file, new_imagelist, path="frealign/maps")

                            project_params.save_parameters(parameters)

                            globalmeta.WritePickle(path="./pkl")

                            # generate image for display
                            binning = 8
                            if len(glob.glob("mrc/*.*")) > 0:
                                input_file = glob.glob("mrc/*.*")[0]
                            elif len(glob.glob("raw/*.*")) > 0:
                                input_file = glob.glob("raw/*.*")[0]
                            else:
                                raise Exception("Cannot find images to create thumbnail")
                            output_file = os.path.join( os.environ["PYP_SCRATCH"], Path(input_file).name )
                            x, y, slices = get_image_dimensions(input_file)
                            if y > x:
                                rotate = "-rotate 90"
                            else:
                                rotate = ""
                            slice = math.floor( slices / 2 )
                            com = f"{get_imod_path()}/bin/newstack -quiet {input_file} {output_file} -bin {binning} -float 2 -secs {slice} {rotate}"
                            local_run.run_shell_command(com)
                            com = f"{get_imod_path()}/bin/mrc2tif -j -q 100 {output_file} gain_corrected.jpg"
                            local_run.run_shell_command(com)
                            contrast_stretch("gain_corrected.jpg")

                            img2webp("gain_corrected.jpg","gain_corrected.webp")
                            os.remove("gain_corrected.jpg")

                    logger.info("nextPYP (import_star) finished successfully")
                except:
                    logger.error("nextPYP (import_star) failed")
                    raise

            elif "export_session" in os.environ:

                try:
                    del os.environ["export_session"]

                    args = parse_arguments("export_session")

                    if args != 0:

                        # assume we are in export directory
                        current_dir = os.getcwd()

                        session_path = args["data_parent"]
                        session_parameters = project_params.load_pyp_parameters(session_path)
                        data_set = session_parameters["data_set"]

                        # find .micrographs file in export directory
                        micrographs = glob.glob("*.micrographs")[0]
                        micrograph_list = [line.strip() for line in open(micrographs, "r") if line.strip()]

                        os.chdir(session_path)
                        pickle_files = glob.glob(os.path.join("pkl", "*.pkl"))
                        imagelist = [x.split("/")[-1].replace(".pkl", "") for x in pickle_files if x.split("/")[-1].replace(".pkl", "") in micrograph_list]

                        from pyp.inout.metadata import pyp_metadata

                        globalmeta = pyp_metadata.GlobalMetadata(
                            data_set,
                            session_parameters,
                            imagelist=imagelist,
                            mode=args["data_mode"],
                            getpickle=True,
                            parfile='',
                            path="./pkl"
                            )
                        output_dir = os.path.join( current_dir, "relion" )
                        os.makedirs( output_dir, exist_ok=True)
                        output = os.path.join( output_dir, data_set + ".star")

                        os.chdir(current_dir)
                        if ("detect_method" in session_parameters and not "none" in session_parameters["detect_method"] and not "train" in session_parameters["detect_method"] and session_parameters["detect_rad"] > 0
                            or "tomo_vir_method" in session_parameters and not "none" in session_parameters["tomo_vir_method"] and not "train" in session_parameters["tomo_vir_method"]
                            ):
                            coords = True
                        else:
                            coords = False
                        globalmeta.weak_meta2Star(imagelist, output, session_path, coords=coords)

                        logger.info("nextPYP (export_session) finished successfully")
                except:
                    logger.error("nextPYP (export_session) failed")
                    raise

            elif "export_star" in os.environ:

                try:
                    del os.environ["export_star"]

                    parameters = parse_arguments("import_star")

                    if parameters != 0:

                        mode = parameters["data_mode"].lower()
                        iteration = parameters["refine_iter"]
                        micrographs = {}
                        all_micrographs_file = parameters["data_set"] + ".films"
                        with open(all_micrographs_file) as f:
                            index = 0
                            for line in f.readlines():
                                micrographs[line.strip()] = index
                                index += 1

                        parfiles = "frealign/maps/" + parameters["data_set"] + "_r01" + "_%02d.bz2" % iteration
                        imagelist = list(micrographs.keys())

                        globalmeta = pyp_metadata.GlobalMetadata(
                            parameters["data_set"],
                            parameters,
                            imagelist=imagelist,
                            mode=mode,
                            getpickle=True,
                            parfile=parfiles,
                            path="./pkl"
                            )
                        select = parameters["extract_cls"]
                        globalmeta.meta2Star(parameters["data_set"] + ".star", imagelist, select=select, stack="stack.mrc", parfile=parfile)

                    logger.info("nextPYP (export_star) finished successfully")
                except:
                    logger.error("nextPYP (export_star) failed")
                    raise

            elif "relion_extract" in os.environ:
                try:
                    del os.environ["relion_extract"]

                    parameters = parse_arguments("pre_process")

                    if parameters != 0:
                        os.makedirs("relion/Extract", exist_ok=True)
                        from pyp.refine.relion import relion5
                        cwd = os.getcwd()
                        os.chdir("relion")
                        try:
                            relion5.extract(parameters)
                        finally:
                            os.chdir(cwd)

                    logger.info("nextPYP (relion_extract) finished successfully")
                except:
                    logger.error("nextPYP (relion_extract) failed")
                    raise

            elif "relion_extract_merge" in os.environ:
                try:
                    del os.environ["relion_extract_merge"]

                    parameters = parse_arguments("pre_process")
                    if parameters == 0:
                        raise Exception("Failed to load Particle Extraction merge parameters; check the job folder and pyp_params.toml")

                    from pyp.refine.relion import relion5
                    job_root = os.path.abspath(os.getcwd())
                    missing = relion5.live_merge_extract(parameters)
                    retry_flag = "{}.retries".format(parameters.get("data_set") or "extract")
                    retries = 0
                    if os.path.exists(retry_flag):
                        with open(retry_flag) as f:
                            retries = int(f.read() or 0)
                    retries += 1
                    missing_file = "{}.micrographs_missing".format(parameters.get("data_set") or "extract")
                    if missing:
                        max_retries = parameters.get("slurm_merge_retries", 1)
                        if retries > max_retries:
                            raise Exception(
                                "Reached maximum number of retries. Please check for errors in the Particle Extraction split logs"
                            )
                        logger.warning(
                            "%s extract job(s) failed, attempt %s of %s to re-submit jobs",
                            len(missing),
                            retries,
                            max_retries,
                        )
                        with open(missing_file, "w") as f:
                            f.write("\n".join(missing) + "\n")
                        with open(retry_flag, "w") as f:
                            f.write(str(retries))
                        split(parameters)
                    else:
                        if os.path.exists(missing_file):
                            os.remove(missing_file)
                        if os.path.exists(retry_flag):
                            os.remove(retry_flag)
                        extract_count = relion5._star_particle_count(
                            os.path.join(job_root, "relion", "Extract", "particles.star")
                        )
                        if extract_count <= 0:
                            extract_count = relion5._star_particle_count(
                                os.path.join(job_root, "Extract", "particles.star")
                            )
                        relion5.publish_particle_count(extract_count)
                    logger.info("nextPYP (relion_extract_merge) finished successfully")
                except:
                    logger.error("nextPYP (relion_extract_merge) failed")
                    raise

            elif "tomo_subvol_extract" in os.environ:
                try:
                    del os.environ["tomo_subvol_extract"]
                    parameters = parse_arguments("pre_process")
                    if parameters != 0:
                        from pyp.extract import tomo_extract
                        tomo_extract.run_subvol_split(parameters)
                    logger.info("nextPYP (tomo_subvol_extract) finished successfully")
                except:
                    logger.error("nextPYP (tomo_subvol_extract) failed")
                    raise

            elif "tomo_stack_extract" in os.environ:
                try:
                    del os.environ["tomo_stack_extract"]
                    parameters = parse_arguments("pre_process")
                    if parameters != 0:
                        from pyp.extract import tomo_extract
                        tomo_extract.run_stack_split(parameters)
                    logger.info("nextPYP (tomo_stack_extract) finished successfully")
                except:
                    logger.error("nextPYP (tomo_stack_extract) failed")
                    raise

            elif "tomo_subvol_extract_merge" in os.environ or "tomo_stack_extract_merge" in os.environ:
                merge_env = "tomo_subvol_extract_merge" if "tomo_subvol_extract_merge" in os.environ else "tomo_stack_extract_merge"
                try:
                    del os.environ[merge_env]
                    parameters = parse_arguments("pre_process")
                    if parameters == 0:
                        raise Exception("Failed to load tomography extract merge parameters")
                    from pyp.extract import tomo_extract
                    merge_fn = (
                        tomo_extract.merge_subvol_extract
                        if merge_env == "tomo_subvol_extract_merge"
                        else tomo_extract.merge_stack_extract
                    )
                    retry_flag = "{}.retries".format(parameters.get("data_set") or "extract")
                    retries = 0
                    if os.path.exists(retry_flag):
                        with open(retry_flag) as f:
                            retries = int(f.read() or 0)
                    missing = merge_fn(parameters, keep_gallery=os.path.exists(retry_flag))
                    retries += 1
                    missing_file = "{}.micrographs_missing".format(parameters.get("data_set") or "extract")
                    if missing:
                        max_retries = parameters.get("slurm_merge_retries", 1)
                        if retries > max_retries:
                            raise Exception(
                                "Reached maximum number of retries. Please check for errors in the extract split logs"
                            )
                        logger.warning(
                            "%s extract job(s) failed, attempt %s of %s to re-submit jobs",
                            len(missing),
                            retries,
                            max_retries,
                        )
                        with open(missing_file, "w") as f:
                            f.write("\n".join(missing) + "\n")
                        with open(retry_flag, "w") as f:
                            f.write(str(retries))
                        split(parameters)
                    else:
                        if os.path.exists(missing_file):
                            os.remove(missing_file)
                        if os.path.exists(retry_flag):
                            os.remove(retry_flag)
                    logger.info("nextPYP (%s) finished successfully", merge_env)
                except:
                    logger.error("nextPYP (%s) failed", merge_env)
                    raise

            elif "relion_classify" in os.environ:
                try:
                    del os.environ["relion_classify"]

                    parameters = parse_arguments("pre_process")
                    if parameters == 0:
                        raise Exception("Failed to load Class2D parameters; check the job folder and pyp_params.toml")

                    if parameters != 0:

                        if "particle_rad" not in parameters.keys() and not "import_mode" in parameters.keys() or parameters["extract_box"] == 0:
                            logger.error("You need to pick particles before running refinement")
                            raise

                        from pyp.refine.relion import relion5
                        job_root = os.path.abspath(os.getcwd())
                        split_index = relion5.class2d_split_index_from_argv()
                        if not split_index:
                            # Single Class2D job: set up Relion links here.
                            # Split arrays do this once in the launch job instead.
                            relion5.prepare_class2d_workspace(parameters)
                        relion5.classify(parameters, split_index=split_index)
                        if not split_index:
                            relion5.publish_particle_count(
                                relion5.class2d_displayed_particle_count(job_root, parameters)
                            )
                            relion5.publish_class2d_summary(parameters, job_root)
                        if relion5.class2d_classifies_helical_segments(parameters):
                            if split_index:
                                parameters["_class2d_dir"] = f"Class2D/split{split_index}"
                            relion5.filament_selection(parameters)

                    logger.info("nextPYP (relion_classify) finished successfully")
                except:
                    logger.error("nextPYP (relion_classify) failed")
                    raise

            elif "relion_classify_merge" in os.environ:
                try:
                    del os.environ["relion_classify_merge"]

                    parameters = parse_arguments("pre_process")
                    if parameters == 0:
                        raise Exception("Failed to load Class2D merge parameters; check the job folder and pyp_params.toml")

                    if parameters != 0:
                        from pyp.refine.relion import relion5
                        missing = relion5.missing_class2d_splits(parameters)
                        retry_flag = "{}.class2d_retries".format(parameters.get("data_set") or "class2d")
                        retries = 0
                        if os.path.exists(retry_flag):
                            with open(retry_flag) as f:
                                retries = int(f.read() or 0)
                        retries += 1
                        missing_file = "class2d_splits_missing"
                        if missing:
                            max_retries = parameters.get("slurm_merge_retries", 1)
                            if retries > max_retries:
                                raise Exception(
                                    "Reached maximum number of retries. Please check for errors in the Class2D split logs"
                                )
                            logger.warning(
                                "%s Class2D split(s) failed, attempt %s of %s to re-submit jobs",
                                len(missing),
                                retries,
                                max_retries,
                            )
                            with open(missing_file, "w") as f:
                                f.write("\n".join(str(k) for k in missing))
                            with open(retry_flag, "w") as f:
                                f.write(str(retries))
                            split(parameters)
                            logger.info("nextPYP (relion_classify_merge) finished successfully")
                        else:
                            if os.path.exists(missing_file):
                                os.remove(missing_file)
                            if os.path.exists(retry_flag):
                                os.remove(retry_flag)
                            relion5.write_class2d_splits_manifest(parameters)
                            relion5.publish_particle_count(
                                relion5.class2d_displayed_particle_count(
                                    os.path.abspath(os.getcwd()), parameters
                                )
                            )
                            relion5.publish_class2d_summary(parameters, os.path.abspath(os.getcwd()))
                            logger.info("nextPYP (relion_classify_merge) finished successfully")
                except:
                    logger.error("nextPYP (relion_classify_merge) failed")
                    raise

            elif "relion_class3d_select" in os.environ:
                try:
                    del os.environ["relion_class3d_select"]

                    parameters = load_tomo_worker_parameters("pre_process")

                    if parameters != 0:
                        from pyp.refine.relion import relion5
                        job_root = os.path.abspath(os.getcwd())
                        kept = relion5.run_class3d_selection(parameters)
                        relion5.publish_particle_count(kept)
                        relion5.publish_class_selection_summary(job_root, include_scores=False)

                    logger.info("nextPYP (relion_class3d_select) finished successfully")
                except:
                    logger.error("nextPYP (relion_class3d_select) failed")
                    raise

            elif "relion_class_ranker" in os.environ:
                try:
                    del os.environ["relion_class_ranker"]

                    parameters = parse_arguments("pre_process")

                    if parameters != 0:
                        from pyp.refine.relion import relion5
                        job_root = os.path.abspath(os.getcwd())
                        relion5.run_class_selection(parameters)
                        selected = relion5._star_particle_count(
                            os.path.join(job_root, "relion", "Select", "particles.star")
                        )
                        if selected <= 0:
                            selected = relion5._star_particle_count(
                                os.path.join(job_root, "Select", "particles.star")
                            )
                        relion5.publish_particle_count(selected)
                        relion5.publish_class_selection_summary(
                            job_root,
                            include_scores=relion5.class_ranker_requested(parameters),
                        )

                    logger.info("nextPYP (relion_class_ranker) finished successfully")
                except:
                    logger.error("nextPYP (relion_class_ranker) failed")
                    raise

            elif "tomo_class_select" in os.environ:
                try:
                    del os.environ["tomo_class_select"]

                    parameters = parse_arguments("pre_process")

                    if parameters != 0:
                        from pyp.refine.tomo_avg.class_select import run_tomo_class_select
                        run_tomo_class_select(parameters)

                    logger.info("nextPYP (tomo_class_select) finished successfully")
                except:
                    logger.error("nextPYP (tomo_class_select) failed")
                    raise

            elif "relion_helix_inimodel2d" in os.environ:
                try:
                    del os.environ["relion_helix_inimodel2d"]

                    parameters = parse_arguments("pre_process")

                    if parameters != 0:
                        from pyp.refine.relion import relion5
                        relion5.helix_inimodel2d(parameters)

                    logger.info("nextPYP (relion_helix_inimodel2d) finished successfully")
                except:
                    logger.error("nextPYP (relion_helix_inimodel2d) failed")
                    raise

            elif "relion_initial_refine" in os.environ:

                try:
                    del os.environ["relion_initial_refine"]

                    parameters = load_tomo_worker_parameters("tomo_initial_refine_relion")

                    if parameters != 0:

                        from pyp.refine.relion import relion5
                        os.makedirs("relion", exist_ok=True)
                        if relion5.is_spa_relion_initial(parameters):
                            relion5.prepare_spa_relion_initial_upstream(parameters)
                        os.chdir("relion")
                        os.makedirs("InitialModel/job001", exist_ok=True)
                        relion5.initial_refine_relion(parameters)

                    logger.info("nextPYP (relion_initial_refine) finished successfully")
                except:
                    logger.error("nextPYP (relion_initial_refine) failed")
                    raise

            elif "relion_ctfrefine" in os.environ:

                try:
                    del os.environ["relion_ctfrefine"]
                    os.environ.pop("relion_refine", None)

                    parameters = parse_arguments("relion_refine")

                    if parameters != 0:
                        from pyp.refine.relion import relion5
                        os.chdir("relion")
                        os.makedirs("CtfRefine/job001", exist_ok=True)
                        relion5.ctfrefine_relion(parameters)

                    logger.info("nextPYP (relion_ctfrefine) finished successfully")
                except:
                    logger.error("nextPYP (relion_ctfrefine) failed")
                    raise

            elif "relion_polish" in os.environ:

                try:
                    del os.environ["relion_polish"]
                    os.environ.pop("relion_refine", None)

                    parameters = parse_arguments("relion_refine")

                    if parameters != 0:
                        from pyp.refine.relion import relion5
                        os.chdir("relion")
                        os.makedirs("Polish/job001", exist_ok=True)
                        relion5.polish_relion(parameters)

                    logger.info("nextPYP (relion_polish) finished successfully")
                except:
                    logger.error("nextPYP (relion_polish) failed")
                    raise

            elif "relion_class3d" in os.environ:

                try:
                    del os.environ["relion_class3d"]
                    os.environ.pop("relion_refine", None)

                    parameters = load_tomo_worker_parameters("relion_refine")

                    if parameters != 0:

                        if "particle_rad" not in parameters.keys() and not "import_mode" in parameters.keys() or parameters["extract_box"] == 0:
                            logger.error("You need to pick particles before running 3D classification")
                            raise

                        from pyp.refine.relion import relion5
                        os.chdir("relion")
                        os.makedirs("Class3D/job001", exist_ok=True)
                        relion5.class3d_relion(parameters)

                    logger.info("nextPYP (relion_class3d) finished successfully")
                except:
                    logger.error("nextPYP (relion_class3d) failed")
                    raise

            elif "relion_refine" in os.environ:
                
                try:
                    del os.environ["relion_refine"]

                    parameters = load_tomo_worker_parameters("relion_refine")

                    if parameters != 0:

                        if "particle_rad" not in parameters.keys() and not "import_mode" in parameters.keys() or parameters["extract_box"] == 0:
                            logger.error("You need to pick particles before running refinement")
                            raise

                        # run relion refinement
                        from pyp.refine.relion import relion5
                        os.chdir("relion")
                        os.makedirs("Refine3D/job001", exist_ok=True)
                        if (
                            parameters.get("data_mode") == "tomo"
                            or parameters.get("micromon_block") == "tomo-relion-refinement"
                            or Path("matching_optimisation_set.star").exists()
                        ):
                            relion5.auto_refine_relion(parameters)
                        else:
                            relion5.relion_refine(parameters)

                    logger.info("nextPYP (relion_refine) finished successfully")
                except:
                    logger.error("nextPYP (relion_refine) failed")
                    raise

            elif "csp" in os.environ:

                try:
                    del os.environ["csp"]

                    parameters = parse_arguments("refine")

                    if parameters != 0:

                        if parameters.get("micromon_block") in (
                            "tomo-initial-refine-relion",
                            "tomo-relion-refinement",
                            "tomo-relion-class3d",
                        ):
                            from pyp.refine.relion import relion5

                            parameters = relion5.inherit_upstream_tomo_relion_params(parameters)
                        elif parameters.get("micromon_block") in (
                            "sp-relion-refinement",
                            "spr_relion_refine",
                            "sp-relion-class3d",
                            "spr_relion_class3d",
                        ):
                            from pyp.refine.relion import relion5

                            parameters = relion5.prepare_spa_relion_refine_upstream(parameters)
                        elif parameters.get("micromon_block") in (
                            "sp-relion-ctfrefine",
                            "spr_relion_ctfrefine",
                            "sp-relion-polish",
                            "spr_relion_polish",
                        ):
                            from pyp.refine.relion import relion5

                            parameters = relion5.prepare_spa_relion_ctf_or_polish_upstream(parameters)

                        if "particle_rad" not in parameters.keys() and not "import_mode" in parameters.keys() or parameters.get("extract_box", 0) == 0:
                            logger.error("You need to pick particles before running refinement")
                            raise

                        # Manage csp parameters from the multiple refinement blocks
                        parameters_copy = parameters.copy()
                        
                        # ab-initio
                        if parameters.get("micromon_block") == "tomo-initial-refinement":
        
                            # transfer iteration parameters
                            parameters['refine_resume'] = parameters['csp_tomo_init_resume']
                            parameters['refine_maxiter'] = parameters['csp_tomo_init_maxiter']
                            parameters['refine_first_iter'] = parameters['csp_tomo_init_first_iter']
                            
                            # transfer classification parameters
                            parameters['class_num'] = parameters['csp_tomo_init_num']
                            parameters['class_rhcls'] = parameters['csp_tomo_init_rhcls']
                            
                            # enable ab-initio mode
                            parameters["csp_abinitio"] = True
                            
                            # transfer refinement parameters
                            for key in parameters_copy.keys():
                                if key.startswith("csp_tomo_init_"):
                                    new_key = key.replace("csp_tomo_init_","csp_")
                                    if new_key in parameters:
                                        parameters[new_key] = parameters_copy.get(key)
                            
                            # transfer ctf handedness parameters
                            parameters["csp_ctf_handedness"] = parameters["extract_ctf_handedness"]

                            # create inital model if needed
                            if parameters.get("refine_iter") == 2:
                                boxsize = parameters.get('extract_box')
                                A = np.ones([boxsize, boxsize, boxsize], dtype=np.float32)
                                dummy_reference = os.path.join( os.getcwd(), "frealign", "maps", parameters["data_set"] + "_r01" + "_01.mrc" )
                                os.makedirs(Path(dummy_reference).parents[0], exist_ok=True)
                                mrc.write(A, dummy_reference)
                                parameters["refine_model"] = dummy_reference
                            else:
                                parameters["refine_model"] = os.path.join( os.getcwd(), "frealign", "maps", parameters["data_set"] + "_r01" + "_%02d.mrc" % ( parameters.get("refine_iter") - 1 ) )
                            assert os.path.exists(parameters["refine_model"]), f"Could not find reference file {parameters['refine_model']}!"
                            
                            from pyp.refine.tomo_avg.class_select import (
                                parent_is_sva_classify,
                                run_tomo_class_select,
                            )
                            if parent_is_sva_classify(parameters):
                                dest, _ = run_tomo_class_select(parameters)
                                parameters["refine_parfile_tomo"] = str(Path(dest).resolve())
                            else:
                                # resolve parameter file (*.txt from parent block)
                                parfile, _ = project_params.get_latest_refinement_reference(project_params.primary_data_parent(parameters["data_parent"]))
                                if parfile:
                                    parameters["refine_parfile_tomo"] = parfile
                                from pyp.extract.tomo_extract import ensure_first_iter_csp_volumes
                                volumes = ensure_first_iter_csp_volumes(parameters)
                                assert volumes and os.path.exists(volumes), "Could not find metadata file!"
                                parameters["refine_parfile_tomo"] = volumes
                        
                        # reference-based
                        elif parameters.get("micromon_block") == "tomo-reference-refinement":

                            # always do a single interation
                            parameters["refine_iter"] = parameters["refine_maxiter"] = 2

                            # calculate number of random iterations based on range and step size if doing reference-based alignment
                            if parameters.get("csp_tomo_reference_ToleranceParticlesShifts") > 0 and parameters.get("csp_tomo_reference_ShiftStep") > 0:
                                translations = 2 * parameters.get("csp_tomo_reference_ToleranceParticlesShifts") / parameters.get("csp_tomo_reference_ShiftStep")
                            else:
                                translations = 1
                            if parameters.get("csp_tomo_reference_ToleranceParticlesPhi") > 0 and parameters.get("csp_tomo_reference_AngleStep") > 0:
                                rotations_phi = 2 * parameters.get("csp_tomo_reference_ToleranceParticlesPhi") / parameters.get("csp_tomo_reference_AngleStep")
                            else:
                                rotations_phi = 1
                            if parameters.get("csp_tomo_reference_ToleranceParticlesPsi") > 0 and parameters.get("csp_tomo_reference_AngleStep") > 0:
                                rotations_psi = 2 * parameters.get("csp_tomo_reference_ToleranceParticlesPsi") / parameters.get("csp_tomo_reference_AngleStep")
                            else:
                                rotations_psi = 1
                            if parameters.get("csp_tomo_reference_ToleranceParticlesTheta") > 0 and parameters.get("csp_tomo_reference_AngleStep") > 0:
                                rotations_theta = 2 * parameters.get("csp_tomo_reference_ToleranceParticlesTheta") / parameters.get("csp_tomo_reference_AngleStep")
                            else:
                                rotations_theta = 1
                            parameters['csp_NumberOfRandomIterations'] = math.ceil(rotations_phi * rotations_psi * rotations_theta * translations)
                            
                            logger.warning(f"Number of exhaustive score evaluations based on search range and step size: {parameters.get('csp_NumberOfRandomIterations'):,}")
                            
                            # transfer refinement parameters
                            for key in parameters_copy.keys():
                                if key.startswith("csp_tomo_reference_"):
                                    new_key = key.replace("csp_tomo_reference_","csp_")
                                    if new_key in parameters:
                                        parameters[new_key] = parameters_copy.get(key)
                            
                            # transfer ctf handedness parameters
                            parameters["csp_ctf_handedness"] = parameters["extract_ctf_handedness"]
                            parameters["csp_refine_particles"] = True
                            parameters["csp_refine_micrographs"] = False
                            parameters["csp_refine_ctf"] = False

                            # resolve initial model
                            assert parameters.get("csp_tomo_reference_model") and os.path.exists(project_params.resolve_path(parameters.get("csp_tomo_reference_model"))), f"Reference is missing!"
                            parameters["refine_model"] = parameters.get("csp_tomo_reference_model")
                            
                            from pyp.refine.tomo_avg.class_select import (
                                parent_is_sva_classify,
                                run_tomo_class_select,
                            )
                            if parent_is_sva_classify(parameters):
                                dest, _ = run_tomo_class_select(parameters)
                                parameters["refine_parfile_tomo"] = str(Path(dest).resolve())
                            else:
                                # resolve parameter file (*.txt from parent block)
                                parfile, _ = project_params.get_latest_refinement_reference(project_params.primary_data_parent(parameters["data_parent"]))
                                if parfile:
                                    parameters["refine_parfile_tomo"] = parfile
                                from pyp.extract.tomo_extract import ensure_first_iter_csp_volumes
                                volumes = ensure_first_iter_csp_volumes(parameters)
                                assert volumes and os.path.exists(volumes), "Could not find metadata file!"
                                parameters["refine_parfile_tomo"] = volumes

                        # reference-free
                        elif parameters.get("micromon_block") == "tomo-initial-reconstruct":

                            # transfer refinement parameters
                            for key in parameters_copy.keys():
                                new_key = key.replace("csp_tomo_free_","csp_")
                                if new_key in parameters:
                                    parameters[new_key] = parameters_copy.get(key)
                            
                            # always do a single interation
                            parameters["refine_iter"] = parameters["refine_maxiter"] = 2

                            # transfer ctf handedness parameters
                            parameters["csp_ctf_handedness"] = parameters["extract_ctf_handedness"]

                            # create inital model
                            boxsize = parameters.get('extract_box')
                            A = np.ones([boxsize, boxsize, boxsize], dtype=np.float32)
                            dummy_reference = os.path.join( os.getcwd(), "frealign", "maps", parameters["data_set"] + "_r01" + "_01.mrc" )
                            os.makedirs(Path(dummy_reference).parents[0], exist_ok=True)
                            mrc.write(A, dummy_reference)
                            parameters["refine_model"] = dummy_reference
                            
                            from pyp.refine.tomo_avg.class_select import (
                                parent_is_sva_classify,
                                run_tomo_class_select,
                            )
                            if parent_is_sva_classify(parameters):
                                dest, _ = run_tomo_class_select(parameters)
                                parameters["refine_parfile_tomo"] = str(Path(dest).resolve())
                            elif parameters.get("csp_tomo_free_format") == "bz2":
                                assert parameters["csp_tomo_free_parfile"], f"Metadata file is missing!"
                                parameters["refine_parfile"] = project_params.resolve_path(parameters["csp_tomo_free_parfile"])
                            elif parameters.get("csp_tomo_free_format") == "txt":
                                parameters["refine_parfile_tomo"] = project_params.resolve_path(parameters.get("csp_tomo_free_parfile_tomo"))
                                from pyp.extract.tomo_extract import ensure_first_iter_csp_volumes
                                volumes = ensure_first_iter_csp_volumes(parameters)
                                assert volumes and os.path.exists(volumes), "3DAVG parameter file is missing!"
                                parameters["refine_parfile_tomo"] = volumes
                            else:
                                # find *.txt file from parent block
                                parfile, _ = project_params.get_latest_refinement_reference(project_params.primary_data_parent(parameters["data_parent"]))
                                if parfile:
                                    parameters["refine_parfile_tomo"] = project_params.resolve_path(parfile)
                                from pyp.extract.tomo_extract import ensure_first_iter_csp_volumes
                                volumes = ensure_first_iter_csp_volumes(parameters)
                                assert volumes and os.path.exists(volumes), "3DAVG parameter file is missing!"
                                parameters["refine_parfile_tomo"] = volumes
                                
                        elif parameters.get("micromon_block") == "tomo-new-coarse-refinement":

                            for key in parameters_copy.keys():
                                if key.startswith("csp_tomo_coarse_"):
                                    new_key = key.replace("csp_tomo_coarse_","csp_")
                                    if new_key in parameters:
                                        parameters[new_key] = parameters_copy.get(key)
                            parameters["refine_model"] = parameters["csp_tomo_coarse_parfile"].replace("_clean.bz2",".mrc").replace(".bz2",".mrc")
                            parameters["refine_parfile"] = parameters["csp_tomo_coarse_parfile"]
                            parameters['refine_resume'] = parameters['csp_tomo_coarse_resume']

                            # transfer iteration parameters
                            if not parameters.get('csp_tomo_coarse_resume'):
                                parameters['refine_iter'] = parameters['csp_tomo_coarse_first_iter']
                            parameters['refine_maxiter'] = parameters['csp_tomo_coarse_maxiter']
                            parameters['refine_first_iter'] = parameters['csp_tomo_coarse_first_iter']

                        elif parameters.get("micromon_block") == "tomo-new-coarse-classification":
                            for key in parameters_copy.keys():
                                if key.startswith("csp_tomo_classification_"):
                                    new_key = key.replace("csp_tomo_classification_","csp_")
                                    if new_key in parameters:
                                        parameters[new_key] = parameters_copy.get(key)

                            # transfer classification parameters                    
                            parameters['class_num'] = parameters['csp_tomo_classification_num']
                            parameters['class_rhcls'] = parameters['csp_tomo_classification_rhcls']
                            parameters['class_force_init'] = parameters['csp_tomo_classification_force_init']
                            parameters['class_bin'] = parameters['csp_tomo_classification_bin']
                            parameters['class_refineeulers'] = parameters['csp_tomo_classification_refineeulers']
                            parameters['class_refineshifts'] = parameters['csp_tomo_classification_refineshifts']
                            parameters['class_focusmask'] = parameters['csp_tomo_classification_focusmask']
                            # parameters['class_refine_poses'] = parameters['csp_tomo_classification_refine_poses']
                            
                            parameters['refine_resume'] = parameters['csp_tomo_classification_resume']
                            
                            # transfer iteration parameters
                            if not parameters.get('csp_tomo_classification_resume'):
                                parameters['refine_iter'] = parameters['csp_tomo_classification_first_iter']
                            parameters['refine_maxiter'] = parameters['csp_tomo_classification_maxiter']
                            parameters['refine_first_iter'] = parameters['csp_tomo_classification_first_iter']
                            
                            assert parameters.get("csp_tomo_classification_parfile"), f"An input parameter file (*.bz2) is required"
                            parameters["refine_parfile"] = parameters["csp_tomo_classification_parfile"]
                            parameters["refine_model"] = parameters["csp_tomo_classification_parfile"].replace("_clean.bz2",".mrc").replace(".bz2",".mrc")

                        elif parameters.get("micromon_block") == "tomo-flexible-refinement":
                            for key in parameters_copy.keys(): 
                                if key.startswith("csp_tomo_movie_"):
                                    new_key = key.replace("csp_tomo_movie_","csp_")
                                    if new_key in parameters:
                                        parameters[new_key] = parameters_copy.get(key)

                            assert parameters.get("csp_tomo_movie_parfile"), f"An input parameter file (*.bz2) is required"
                            parameters["refine_parfile"] = parameters["csp_tomo_movie_parfile"]
                            parameters["refine_model"] = parameters["csp_tomo_movie_parfile"].replace("_clean.bz2",".mrc").replace(".bz2",".mrc")
                            parameters['refine_resume'] = parameters['csp_tomo_movie_resume']

                            # transfer iteration parameters
                            if not parameters.get('csp_tomo_movie_resume'):
                                parameters['refine_iter'] = parameters['csp_tomo_movie_first_iter']
                            parameters['refine_maxiter'] = parameters['csp_tomo_movie_maxiter']
                            parameters['refine_first_iter'] = parameters['csp_tomo_movie_first_iter']

                            # turn on frame refinement and everything else off
                            parameters['csp_refine_micrographs'] = False
                            parameters['csp_refine_particles'] = False
                            parameters['csp_refine_ctf'] = False
                            parameters['csp_frame_refinement'] = True

                        elif parameters.get("micromon_block") == "tomo-flexible-refinement-after":
                            for key in parameters_copy.keys(): 
                                if key.startswith("csp_tomo_movie_after_"):
                                    parameters[key.replace("csp_tomo_movie_after_","csp_")] = parameters_copy.get(key)
                            parameters["refine_parfile"] = parameters["csp_tomo_movie_after_parfile"]
                            parameters["refine_model"] = parameters["csp_tomo_movie_parfile"].replace("_clean.bz2",".mrc").replace(".bz2",".mrc")
                            parameters['refine_resume'] = parameters['csp_tomo_movie_resume']
                        
                            # transfer iteration parameters
                            if not parameters.get('csp_tomo_movie_after_resume'):
                                parameters['refine_iter'] = parameters['csp_tomo_movie_after_first_iter']
                            parameters['refine_maxiter'] = parameters['csp_tomo_movie_after_maxiter']
                            parameters['refine_first_iter'] = parameters['csp_tomo_movie_after_first_iter']
                            
                            # turn off frame refinement
                            parameters['csp_frame_refinement'] = False
                            
                        elif Path(parameters.get("data_parent")).name.startswith('sp-prismpyp'):
                                                     
                            # parse prismppyp selection
                            real_classes = np.array([])
                            real_classes_file = f"{parameters.get('data_set')}.real.classes"
                            if os.path.exists(real_classes_file):
                                real_classes = np.loadtxt(real_classes_file, dtype=int) - 1
                                os.remove(real_classes_file)
                            fft_classes = np.array([])
                            fft_classes_file = f"{parameters.get('data_set')}.fft.classes"
                            if os.path.exists(fft_classes_file):
                                fft_classes = np.loadtxt(fft_classes_file, dtype=int) - 1
                                os.remove(fft_classes_file)
                            
                            preprocess.prism.intersect(parameters,real_classes.astype(str).tolist(),fft_classes.astype(str).tolist())
                                
                            output_file = "files_in_common.txt"
                            assert os.path.exists(output_file), "No images left after prismPYP filtering!"
                            
                            left_after_prismpyp = np.loadtxt(output_file,dtype='str').tolist()
                            
                            # read micrograph list in case table filters were used
                            micrograph_file = "{}.micrographs".format(parameters.get("data_set"))
                            films_file = "{}.films".format(parameters.get("data_set"))
                            assert os.path.exists(micrograph_file), f"No .micrographs file found in {os.getcwd()}"
                            
                            micrograph_list = [line.strip() for line in open(micrograph_file, "r") if line.strip()]

                            clean_micrographs = [f.strip('.webp') for f in left_after_prismpyp if f.strip('.webp') in micrograph_list]                            
                            assert len(clean_micrographs) > 0, "No micrographs left after filtering!"

                            logger.info(f"{len(clean_micrographs):,} micrographs left after table and prismpyp filtering")
                            os.remove(micrograph_file)
                            with open(micrograph_file,'w') as f:
                                for m in clean_micrographs:
                                    f.write(m+'\n')
                            
                            # also update .films file
                            symlink_force(micrograph_file,films_file)    
                            
                        if parameters.get("micromon_block") in (
                            "tomo-relion-refinement",
                            "tomo-relion-class3d",
                        ):
                            from pyp.refine.relion import relion5

                            if not relion5.relion_continue_requested(parameters):
                                parameters["refine_model"] = relion5._relion_reference_map(parameters)
                            parameters["refine_parfile"] = "auto"
                            parameters["extract_stacks"] = True
                            parameters["reconstruct_export_enable"] = True
                            parameters["refine_iter"] = 2

                        # check if relion tomography refinement inputs exist
                        relion_tomo_inputs_ready = False
                        if parameters.get("data_mode") == "tomo":
                            from pyp.refine.relion import relion5

                            relion_tomo_inputs_ready = relion5.relion_tomo_refinement_inputs_ready(
                                "relion"
                            )

                        # transfer metric parameters from new tomo pipeline to old one
                        if parameters.get("data_mode") == "tomo" and parameters.get("micromon_block") != "tomo_coarse_refinement":
                            for key in parameters_copy.keys():
                                if key.startswith("metric_"):
                                    if key.replace("metric_","refine_") in parameters:
                                        parameters[key.replace("metric_","refine_")] = parameters_copy.get(key)
                                    elif key.replace("metric_","csp_") in parameters:
                                        parameters[key.replace("metric_","csp_")] = parameters_copy.get(key)
                                    elif key == "metric_masking_method":
                                        if parameters.get(key) == "auto":
                                            parameters["csp_automask"] = True
                                        elif parameters.get(key) == "file":
                                            assert os.path.exists(project_params.resolve_path(parameters.get("metric_maskth"))) or parameters.get("metric_maskth") == "auto", f"Mask file {parameters.get('metric_maskth')} does not exist"
                                            parameters["refine_maskth"] = project_params.resolve_path(parameters_copy.get("metric_maskth"))

                        if not parameters["refine_resume"]:
                            parameters["refine_iter"] = parameters["refine_first_iter"]

                        # normal csp procedure
                        iteration = parameters["refine_iter"]
                        if iteration < 2:
                            iteration = parameters["refine_iter"] = 2

                        if parameters["data_mode"] == "spr":
                            set_up.prepare_spr_dir()
                        else:
                            set_up.prepare_tomo_dir()

                        # prepare directory structure
                        folders = [
                            "frealign",
                            "frealign/maps",
                            "frealign/log",
                        ]
                        null = [os.makedirs(f) for f in folders if not os.path.exists(f)]

                        if parameters["refine_iter"] == 2:

                            # if using particles from manual picking, we need to populate the metadata manually
                            if parameters.get("data_parent"):
                                parent_parameters = project_params.load_pyp_parameters(project_params.primary_data_parent(parameters.get("data_parent")))
                                if len(glob.glob("next/*.next")) > 1 and parameters.get("data_mode") == "tomo" and parent_parameters.get("micromon_block") == "tomo-picking":
                                    if parameters.get("csp_tomo_free_format") == "txt":
                                        refinement_file = project_params.resolve_path(parameters.get("csp_tomo_free_parfile_tomo"))
                                        assert os.path.exists(refinement_file), f"File not found: {refinement_file}"
                                    else:
                                        update_metadata_coordinates_and_merge(project_path=os.getcwd(),working_path=os.environ["PYP_SCRATCH"],parameters=parameters)
                                        # set the volumes files we just calculated as reference
                                        from pyp.extract.tomo_extract import ensure_first_iter_csp_volumes
                                        matches = glob.glob("frealign/*_volumes.txt")
                                        if matches:
                                            parameters["refine_parfile_tomo"] = matches[0]
                                        volumes = ensure_first_iter_csp_volumes(parameters)
                                        assert volumes, "Could not write particle volumes from picks"
                                        parameters["refine_parfile_tomo"] = volumes

                                elif len(project_params.glob_in_data_parents(parameters.get("data_parent"), "next/*.next")) > 1 and parameters.get("data_mode") == "spr" and parent_parameters.get("micromon_block") == "sp-preprocessing":
                                    os.makedirs( "next", exist_ok=True )
                                    for i in project_params.glob_in_data_parents(parameters.get("data_parent"), "next/*.next"):
                                        shutil.copy2(i, os.path.join( "next", Path(i).name ))
                                    update_metadata_coordinates(parameters=parameters)
 
                                latest_parfile, latest_reference = None, None
                                # data_parent is None if running CLI
                                if "data_parent" in parameters and parameters["data_parent"] is not None:
                                    latest_parfile, latest_reference = project_params.get_latest_refinement_reference(project_params.primary_data_parent(parameters["data_parent"]))

                                parameters["refine_model"] = latest_reference if project_params.resolve_path(parameters["refine_model"]) == "auto" else parameters["refine_model"]

                                # NOTE: spr does not really require a parfile first time we run csp
                                if "refine_parfile" in parameters and parameters["refine_parfile"] is not None:
                                    parameters["refine_parfile"] = latest_parfile if project_params.resolve_path(parameters["refine_parfile"]) == "auto" else parameters["refine_parfile"]
                                elif "refine_parfile_tomo" in parameters and parameters["refine_parfile_tomo"] is not None:
                                    parameters["refine_parfile_tomo"] = latest_parfile if project_params.resolve_path(parameters["refine_parfile_tomo"]) == "auto" else parameters["refine_parfile_tomo"]
                                    
                        else:
                                latest_parfile, latest_reference = project_params.get_latest_refinement_reference(os.getcwd(), parameters["refine_parfile_compress"])
                                parameters["refine_model"] = latest_reference if project_params.resolve_path(parameters["refine_model"]) == "auto" else parameters["refine_model"]
                                parameters["refine_parfile"] = latest_parfile if project_params.resolve_path(parameters["refine_parfile"]) == "auto" else parameters["refine_parfile"]
                            
                        # ensure backwards compatibility
                        parameters = sync_parameters(parameters=parameters)

                        # Warp export only when the user asked to save particle stacks.
                        # extract_particle_export can persist as "warp" after stacks is unchecked.
                        launch_warp_export = (
                            parameters.get("micromon_block")
                            in ("tomo-stack-extract", "tomo_stack_extract")
                            and warptools.extract_particle_export_method(parameters) == "warp"
                        )

                        direct_relion_warp_export = False
                        if launch_warp_export:
                            from pyp.refine.relion import relion5

                            direct_relion_warp_export = relion5._tomo_particle_optimisation_set(parameters) is not None

                        csp_job_id = ""
                        if parameters.get("micromon_block") == "tomo-initial-refine-relion":
                            from pyp.refine.relion import relion5

                            relion5.validate_tomo_relion_upstream(parameters)
                            relion5.prepare_relion_tomo_star(parameters)
                            project_params.save_parameters(parameters)
                            slurm.launch_relion_initial_refine(parameters)
                        elif parameters.get("micromon_block") == "tomo-relion-refinement":
                            from pyp.refine.relion import relion5

                            relion5.prepare_tomo_relion_refine_upstream(parameters)
                            reference = relion5.require_tomo_launch_reference(parameters, "Relion refinement")
                            if reference:
                                parameters["refine_model"] = reference
                            parameters["refine_parfile"] = "auto"
                            parameters["extract_stacks"] = True
                            parameters["reconstruct_export_enable"] = True
                            parameters["refine_iter"] = 2
                            if not relion5.relion_tomo_refinement_inputs_ready("relion"):
                                raise Exception(
                                    "Relion tomography refinement inputs missing; need "
                                    "relion/stacks/*.mrcs or relion/matching_optimisation_set.star "
                                    "from upstream calculate reconstruction / Warp export"
                                )
                            project_params.save_parameters(parameters)
                            slurm.launch_relion_refine(parameters)
                        elif parameters.get("micromon_block") == "tomo-relion-class3d":
                            from pyp.refine.relion import relion5

                            relion5.prepare_tomo_relion_refine_upstream(parameters)
                            os.makedirs("relion/Class3D/job001", exist_ok=True)
                            reference = relion5.require_tomo_launch_reference(parameters, "Relion 3D classification")
                            if reference:
                                parameters["refine_model"] = reference
                            parameters["refine_parfile"] = "auto"
                            parameters["extract_stacks"] = True
                            parameters["reconstruct_export_enable"] = True
                            parameters["refine_iter"] = 2
                            if not relion5.relion_tomo_refinement_inputs_ready("relion"):
                                raise Exception(
                                    "Relion tomography classification inputs missing; need "
                                    "relion/stacks/*.mrcs or relion/matching_optimisation_set.star "
                                    "from upstream calculate reconstruction / Warp export"
                                )
                            project_params.save_parameters(parameters)
                            slurm.launch_relion_class3d(parameters)
                        elif parameters.get("micromon_block") in (
                            "sp-relion-refinement",
                            "spr_relion_refine",
                        ):
                            # Launch-only Relion Refine3D (no CSP split/merge), like tomo Relion refine.
                            from pyp.refine.relion import relion5

                            # prepare_spa_relion_refine_upstream already ran above
                            parameters["refine_model"] = relion5._relion_reference_map(parameters)
                            parameters["refine_parfile"] = "auto"
                            parameters["refine_iter"] = 2
                            project_params.save_parameters(parameters)
                            slurm.launch_relion_refine(parameters)
                        elif parameters.get("micromon_block") in (
                            "sp-relion-class3d",
                            "spr_relion_class3d",
                        ):
                            from pyp.refine.relion import relion5

                            parameters["refine_model"] = relion5._relion_reference_map(parameters)
                            parameters["refine_parfile"] = "auto"
                            parameters["refine_iter"] = 2
                            os.makedirs("relion/Class3D/job001", exist_ok=True)
                            project_params.save_parameters(parameters)
                            slurm.launch_relion_class3d(parameters)
                        elif parameters.get("micromon_block") in (
                            "sp-relion-ctfrefine",
                            "spr_relion_ctfrefine",
                        ):
                            os.makedirs("relion/CtfRefine/job001", exist_ok=True)
                            project_params.save_parameters(parameters)
                            slurm.launch_relion_ctfrefine(parameters)
                        elif parameters.get("micromon_block") in (
                            "sp-relion-polish",
                            "spr_relion_polish",
                        ):
                            os.makedirs("relion/Polish/job001", exist_ok=True)
                            project_params.save_parameters(parameters)
                            slurm.launch_relion_polish(parameters)
                        elif direct_relion_warp_export:
                            from pyp.extract import tomo_extract

                            tomo_extract.prepare_extract_launch(parameters)
                        elif parameters.get("refine_model") is None:
                            raise Exception(
                                "No reference provided. Cannot run refinement without an initial reference."
                            )
                        elif not Path(project_params.resolve_path(parameters["refine_model"])).exists():
                            raise Exception(
                                f"Reference {parameters['refine_model']} not found."
                            )
                        else:
                            project_params.save_parameters(parameters)

                            try:
                                data_set = parameters["data_set"]
                            except KeyError:
                                data_set = None

                            parxfile = f"frealign/{data_set}_frames_01.parx"
                            stackfile = f"frealign/{data_set}_frames_stack.mrc"

                            # resize reference and copy to frealign/maps
                            reference = (
                                "frealign/maps/" + parameters["data_set"] + "_r01_01.mrc"
                            )
                            if parameters["refine_iter"] == 2:
                                initial_model = project_params.resolve_path(
                                    parameters["refine_model"]
                                )
                                preprocess.resize_initial_model(
                                    parameters, initial_model, reference
                                )

                            films_csp = f"{data_set}.films_csp"
                            if os.path.exists(films_csp):
                                os.remove(films_csp)
                            if not os.path.isfile(stackfile) or not os.path.isfile(
                                parxfile
                            ):
                                if relion_tomo_inputs_ready and parameters.get("micromon_block") == "tomo-relion-refinement":
                                    slurm.launch_relion_refine(parameters)
                                else:
                                    csp_job_id = csp_split(parameters, iteration) or ""
                            else:
                                logger.warning(
                                    "CSPT files already exist. Please delete if you want to re-create them."
                                )
                                logger.info("\t %s" % parxfile)
                                logger.info("\t %s" % stackfile)

                        if launch_warp_export:
                            project_params.save_parameters(parameters)
                            slurm.launch_warp_export_particles(
                                parameters, dependencies=csp_job_id
                            )

                        logger.info("nextPYP (csp) finished successfully")
                except:
                    logger.error("nextPYP (csp) failed")
                    raise

            elif "cspswarm" in os.environ:

                try:
                    del os.environ["cspswarm"]

                    args = project_params.parse_arguments("cspswarm")
                    parameters = project_params.load_pyp_parameters(project_params.resolve_path(args.path))

                    KEEP_SCRATCH = True
                    
                    # clear local scratch and report free space
                    clear_scratch(Path(os.environ["PYP_SCRATCH"]).parents[0],parameters["slurm_zombie"])
                    get_free_space(Path(os.environ["PYP_SCRATCH"]).parents[0])

                    working_path = os.path.join(os.environ["PYP_SCRATCH"], args.file)
                    cwd = os.getcwd()
                    csp_Tlog = {}
                    # manage directories
                    os.chdir(args.path)

                    parameters = project_params.load_pyp_parameters()

                    # pr = enable_profiler(parameters)

                    csp_swarm(args.file, parameters, int(args.iter), args.skip, args.debug)

                    # disable_profiler(pr)
                    logger.info("nextPYP (cspswarm) finished successfully")
                except:
                    logger.error("nextPYP (cspswarm) failed")
                    raise

            elif "classmerge" in os.environ:

                try:
                    del os.environ["classmerge"]

                    args = project_params.parse_arguments("classmerge")
                    path = os.path.join(os.getcwd(), "..", "frealign", "scratch")
                    particle_cspt.csp_class_merge(class_index=args.classId, input_dir=path)
                    logger.info("nextPYP (classmerge) finished successfully")
                except:
                    logger.error("nextPYP (classmerge) failed")
                    raise

            elif "cspmerge" in os.environ:

                try:
                    del os.environ["cspmerge"]

                    os.chdir(os.environ["PBS_O_WORKDIR"] + "/..")
                    parameters = project_params.load_pyp_parameters()

                    cwd = os.getcwd()
                    csp_Tlog = {}

                    csp_merge(parameters)

                    logger.info("nextPYP (cspmerge) finished successfully")
                except:
                    logger.error("nextPYP (cspmerge) failed")
                    raise

            elif "csp_local_merge" in os.environ:

                try:
                    # merge multiple files in scratch
                    del os.environ["csp_local_merge"]

                    args = project_params.parse_arguments("csp_local_merge")
                    # for time
                    cwd = os.getcwd()
                    cspm_Tlog = {}

                    os.chdir(args.path)

                    # for time
                    parameters = project_params.load_pyp_parameters()

                    particle_cspt.merge_movie_files_in_job_arr(
                        args.stacks_files,
                        args.par_files,
                        args.ordering_file,
                        args.project_path_file,
                        args.output_basename,
                        args.save_stacks,
                    )

                    logger.info("nextPYP (csp_local_merge) finished successfully")
                except:
                    logger.error("nextPYP (csp_local_merge) failed")
                    raise

            elif any(cmd in os.environ for cmd in ("sva", "svc", "svr", "svm")):

                try:
                    sva_command = next(cmd for cmd in ("svc", "svr", "svm", "sva") if cmd in os.environ)
                    del os.environ[sva_command]

                    """
                    if iter == 2:
                        calculate global average 
                        launch mode 0 to center particles against global average
                    else:
                        run mode 2 to align selected classes to selected reference and produce new reference
                        launch mode 3 to align all particles to new reference
                    """
                    
                    args = parse_arguments("sva")
                    if args != 0:
                        force_sva_mode(args, command=sva_command)
                    project_params.save_parameters(args)

                    if args != 0:
                        
                        sva_split(args)
                            
                        logger.info(f"nextPYP ({sva_command}) finished successfully")
                except:
                    logger.error(f"nextPYP ({sva_command if 'sva_command' in locals() else 'sva'}) failed")
                    raise

            elif "svarun" in os.environ:
                
                try:
                    del os.environ["svarun"]

                    parameters = project_params.load_pyp_parameters(project_params.resolve_path('..'))

                    # clear local scratch and report free space
                    clear_scratch(Path(os.environ["PYP_SCRATCH"]).parents[0],parameters["slurm_zombie"])
                    get_free_space(Path(os.environ["PYP_SCRATCH"]).parents[0])

                    """
                    Run modes 0, 1, or 2
                    """
                    sva_run(parameters,Path.cwd().parents[0]/"3DAVG")

                    logger.info("nextPYP (svarun) finished successfully")
                except:
                    logger.error("nextPYP (svarun) failed")
                    raise
                                    
            elif "svaswarm" in os.environ:
                
                try:
                    del os.environ["svaswarm"]

                    args = project_params.parse_arguments("cspswarm")
                    parameters = project_params.load_pyp_parameters(project_params.resolve_path(args.path))

                    # clear local scratch and report free space
                    clear_scratch(Path(os.environ["PYP_SCRATCH"]).parents[0],parameters["slurm_zombie"])
                    get_free_space(Path(os.environ["PYP_SCRATCH"]).parents[0])

                    """
                    Run mode 3 to align all particles to most recent reference
                    """
                    sva_swarm(args.file, parameters, int(args.iter))

                    logger.info("nextPYP (svaswarm) finished successfully")
                except:
                    logger.error("nextPYP (svaswarm) failed")
                    raise
                
            elif "svamerge" in os.environ:

                try:
                    del os.environ["svamerge"]

                    # go back to project directory
                    os.chdir(Path.cwd().parents[0])
                    
                    parameters = project_params.load_pyp_parameters()

                    """"
                    Merge all _volumes.txt files into a single file
                    Run mode 1 to classifify particles based on most recent alignments
                    Produce png plots (so users can select the new reference and which classes to keep)
                    """
                    
                    sva_merge(parameters)

                    logger.info("nextPYP (svamerge) finished successfully")
                except:
                    logger.error("nextPYP (svamerge) failed")
                    raise

            # cryolo_picking tomo
            elif "cryolo3d" in os.environ:

                try:
                    del os.environ["cryolo3d"]
                    """
                    usage: cryolo_gui.py config [-h] [--train_image_folder TRAIN_IMAGE_FOLDER]
                                                [--train_annot_folder TRAIN_ANNOT_FOLDER]
                                                [--saved_weights_name SAVED_WEIGHTS_NAME]
                                                [-a {PhosaurusNet,YOLO,crYOLO}]
                                                [--input_size INPUT_SIZE [INPUT_SIZE ...]]
                                                [-nm {STANDARD,GMM}] [--num_patches NUM_PATCHES]
                                                [--overlap_patches OVERLAP_PATCHES]
                                                [--filtered_output FILTERED_OUTPUT]
                                                [-f {NONE,LOWPASS,JANNI}]
                                                [--low_pass_cutoff LOW_PASS_CUTOFF]
                                                [--janni_model JANNI_MODEL]
                                                [--janni_overlap JANNI_OVERLAP]
                                                [--janni_batches JANNI_BATCHES]
                                                [--pretrained_weights PRETRAINED_WEIGHTS]
                                                [--train_times TRAIN_TIMES]
                                                [--batch_size BATCH_SIZE]
                                                [--learning_rate LEARNING_RATE]
                                                [--nb_epoch NB_EPOCH]
                                                [--object_scale OBJECT_SCALE]
                                                [--no_object_scale NO_OBJECT_SCALE]
                                                [--coord_scale COORD_SCALE]
                                                [--class_scale CLASS_SCALE] [--debug]
                                                [--valid_image_folder VALID_IMAGE_FOLDER]
                                                [--valid_annot_folder VALID_ANNOT_FOLDER]
                                                [--log_path LOG_PATH]
                                                config_out_path boxsize

                    usage: cryolo_gui.py train [-h] -c CONF -w WARMUP [-g GPU [GPU ...]]
                                            [-nc NUM_CPU] [--gpu_fraction GPU_FRACTION]
                                            [-e EARLY] [--fine_tune] [-lft LAYERS_FINE_TUNE]
                                            [--cleanup] [--seed SEED] [--warm_restarts]
                                            [--skip_augmentation]

                    usage: cryolo_gui.py predict [-h] -c CONF -w WEIGHTS -i INPUT [INPUT ...] -o
                                                OUTPUT [-t THRESHOLD] [-g GPU [GPU ...]]
                                                [-d DISTANCE] [--minsize MINSIZE]
                                                [--maxsize MAXSIZE] [-pbs PREDICTION_BATCH_SIZE]
                                                [--gpu_fraction GPU_FRACTION] [-nc NUM_CPU]
                                                [--norm_margin NORM_MARGIN] [--monitor] [--otf]
                                                [--cleanup] [--skip] [--filament] [--nosplit]
                                                [--nomerging] [-fw FILAMENT_WIDTH]
                                                [-mw MASK_WIDTH] [-bd BOX_DISTANCE]
                                                [-mn MINIMUM_NUMBER_BOXES]
                                                [-sr SEARCH_RANGE_FACTOR] [--tomogram]
                                                [-tsr TRACING_SEARCH_RANGE]
                                                [-tmem TRACING_MEMORY] [-tmin TRACING_MIN_LENGTH]
                                                [-p PATCH] [--write_empty]
                    """

                    args = project_params.parse_arguments("cryolo3d")

                    cryolo_3d(
                        args.boxsize,
                        args.flipyz,
                        args.recdir,
                        args.a,
                        args.inputsize,
                        args.lpcutoff,
                        args.thr,
                        args.tsr,
                        args.tmem,
                        args.tmin,
                        args.skip,
                    )
                    logger.info("nextPYP (cryolo3d) finished successfully")
                except:
                    logger.error("nextPYP (cryolo3d) failed")
                    raise

            elif "sprtrain" in os.environ:
                
                try:
                    del os.environ["sprtrain"]

                    args = project_params.load_pyp_parameters()

                    # clear local scratch and report free space
                    clear_scratch(Path(os.environ["PYP_SCRATCH"]).parents[0],args["slurm_zombie"])
                    get_free_space(Path(os.environ["PYP_SCRATCH"]).parents[0])

                    if args["detect_method"].startswith("topaz"):
                        topaz.sprtrain(args)
                    else:
                        joint.sprtrain(args)
                    logger.info("nextPYP (sprtrain) finished successfully")
                except:
                    logger.error("nextPYP (sprtrain) failed")
                    raise

            elif "sprdenoisetrain" in os.environ:
                
                try:
                    del os.environ["sprdenoisetrain"]

                    args = project_params.load_pyp_parameters()

                    # clear local scratch and report free space
                    clear_scratch(Path(os.environ["PYP_SCRATCH"]).parents[0],args["slurm_zombie"])
                    get_free_space(Path(os.environ["PYP_SCRATCH"]).parents[0])

                    working_path = os.environ["PYP_SCRATCH"]
                    os.makedirs(working_path, exist_ok=True)

                    # === denoising phase ===
                    output = topaz.topaz_spr_denoise(name=None, parameters=args, raw_rec_location=Path.cwd(), working_path=working_path, training=True)

                    logger.info("nextPYP (sprdenoisetrain) finished successfully")
                except:
                    logger.error("nextPYP (sprdenoisetrain) failed")
                    raise

            elif "tomotrain" in os.environ:

                try:
                    del os.environ["tomotrain"]

                    # clear local scratch and report free space
                    args = project_params.load_pyp_parameters()

                    clear_scratch(Path(os.environ["PYP_SCRATCH"]).parents[0],args["slurm_zombie"])
                    get_free_space(Path(os.environ["PYP_SCRATCH"]).parents[0])

                    joint.tomotrain(args)
                    logger.info("nextPYP (tomotrain) finished successfully")
                except:
                    logger.error("nextPYP (tomotrain) failed")
                    raise

            elif "milotrain" in os.environ:

                try:
                    del os.environ["milotrain"]

                    # clear local scratch and report free space
                    clear_scratch(Path(os.environ["PYP_SCRATCH"]).parents[0])
                    get_free_space(Path(os.environ["PYP_SCRATCH"]).parents[0])

                    args = project_params.load_pyp_parameters()
                    joint.milotrain(args)
                    logger.info("nextPYP (milotrain) finished successfully")
                except:
                    logger.error("nextPYP (milotrain) failed")
                    raise
            
            elif "miloeval" in os.environ:

                try:
                    del os.environ["miloeval"]

                    # clear local scratch and report free space
                    clear_scratch(Path(os.environ["PYP_SCRATCH"]).parents[0])
                    get_free_space(Path(os.environ["PYP_SCRATCH"]).parents[0])

                    project_path = Path.cwd()

                    args = project_params.load_pyp_parameters()
                    all_coordinates = joint.miloeval(args)

                    os.chdir(os.environ["PYP_SCRATCH"])

                    os.chdir(project_path)
                    generate_list_of_all_subvolumes(args)
                    args['tomo_spk_method'] = 'pyp-eval'
                    args['tomo_spk_rad'] = args["detect_milo_bbox"] / 2 * args["tomo_rec_binning"] / args["scope_pixel"] * args["data_bin"]
                    project_params.save_parameters(args)

                    logger.info("nextPYP (miloeval) finished successfully")
                except:
                    logger.error("nextPYP (miloeval) failed")
                    raise
            
            elif "prismpyp" in os.environ:

                try:
                    del os.environ["prismpyp"]

                    # clear local scratch and report free space
                    clear_scratch(Path(os.environ["PYP_SCRATCH"]).parents[0])
                    get_free_space(Path(os.environ["PYP_SCRATCH"]).parents[0])

                    parameters = project_params.load_pyp_parameters()
                    preprocess.prism.run(parameters)

                    logger.info("nextPYP (prismpyp) finished successfully")
                except:
                    logger.error("nextPYP (prismpyp) failed")
                    raise

            elif "cryocaretrain" in os.environ:

                try:
                    del os.environ["cryocaretrain"]

                    # clear local scratch and report free space
                    clear_scratch(Path(os.environ["PYP_SCRATCH"]).parents[0])
                    get_free_space(Path(os.environ["PYP_SCRATCH"]).parents[0])

                    parameters = project_params.load_pyp_parameters()
                    project_path = Path.cwd()
                    output = os.path.join(project_path, "train")
                    
                    micrographs = "{}.micrographs".format(parameters.get("data_set"))
                    micrograph_list = [line.strip() for line in open(micrographs, "r") if line.strip()]

                    working_path = Path(os.environ["PYP_SCRATCH"])
                    shutil.rmtree(working_path, "True")
                    working_path.mkdir(parents=True, exist_ok=True)
                    os.chdir(working_path)

                    # try to catch cryocare errors early
                    assert len(micrograph_list) > 0, "No tomograms found, please run pre-processing first"
                    sample_tomogram = os.path.join(project_path,"mrc",micrograph_list[0] + ".rec")
                    assert os.path.exists(sample_tomogram), f"Tomogram {sample_tomogram} not found, please run pre-processing first"
                    x, y, z = get_image_dimensions(sample_tomogram)
                    assert y > 2 * parameters.get("tomo_denoise_cryocare_patch"), f"Tomogram depth is smaller than twice the patch size ({y}<={2*parameters.get('tomo_denoise_cryocare_patch')}), please reduce the cryoCARE patch size"

                    # generate half-tomograms and save to train/ folder, if needed
                    commands = []
                    for name in micrograph_list:
                        
                        first_half = os.path.join(project_path,"mrc",name+"_half1.rec")
                        second_half = first_half.replace("_half1.rec","_half2.rec")

                        for half_map in [first_half, second_half]:

                            # flip yz coordinates to match isonet2 convention
                            if parameters.get("tomo_rec_depth") and os.path.exists(half_map) and get_image_mode(half_map) != 2:
                                command = f"{get_imod_path()}/bin/newstack -quiet -mode 2 {half_map} {Path(half_map).name}"
                            else:
                                command = f"cp -p {half_map} {Path(half_map).name}"
                            commands.append(command)
                    mpi.submit_jobs_to_workers(commands)
                    
                    cryocare.cryocare_train(project_path, output=output, parameters=parameters)
                    logger.info("nextPYP (cryocare train) finished successfully")
                except:
                    logger.error("nextPYP (cryocare train) failed")
                    raise

            elif "cryocareswarm" in os.environ:
                try:
                    del os.environ["cryocareswarm"]

                    args, name, project_path, working_path, parameters = tomoswarm_prologue()

                    first_half = os.path.join(project_path,"mrc",name+"_half1.rec")
                    second_half = first_half.replace("_half1.rec","_half2.rec")

                    commands = []
                    for half_map in [first_half, second_half]:
                        # flip yz coordinates to match isonet2 convention
                        if parameters.get("tomo_rec_depth") and os.path.exists(half_map) and get_image_mode(half_map) != 2:
                            command = f"{get_imod_path()}/bin/newstack -quiet -mode 2 {half_map} {Path(half_map).name}"
                            commands.append(command)
                        else:
                            command = f"cp -p {half_map} {Path(half_map).name}"
                            
                    mpi.submit_jobs_to_workers(commands)
                    
                    new_reconstruction = cryocare.cryocare_predict( working_path, project_path, name, parameters)

                    tomoswarm_epilogue( new_reconstruction, name, project_path, working_path, parameters, denoise=True)

                    logger.info("nextPYP (cryocare) finished successfully")
                except:
                    logger.error("nextPYP (cryocare) failed")
                    raise

            elif "noise2mapswarm" in os.environ:

                try:
                    del os.environ["noise2mapswarm"]

                    args, name, project_path, working_path, parameters = tomoswarm_prologue()

                    os.chdir(working_path)

                    # generate half-tomograms and save to train/ folder, if needed
                    first_half = os.path.join( project_path, "mrc", name + "_half1.rec" )
                    second_half = first_half.replace("_half1.rec","_half2.rec")

                    for half_map in [first_half, second_half]:
                        if not os.path.exists(half_map):
                            parent_mrc_location = project_params.find_in_data_parents(
                                parameters.get("data_parent"), "mrc", Path(half_map).name
                            )
                            assert parent_mrc_location is not None, f"Half-map {Path(half_map).name} not found in upstream block, please generate half-tomograms before running Noise2Map"

                            # link half tomogram to mrc/ directory
                            symlink_relative( parent_mrc_location, half_map )
                    
                    output = warptools_noise2map(first_half,parameters,tomogram=True)
                    
                    tomoswarm_epilogue( output, name, project_path, working_path, parameters, denoise=True)
                    logger.info("nextPYP (noise2map) finished successfully")
                    
                except:
                    logger.error("nextPYP (noise2map) failed")
                    raise

            elif "isonettrain" in os.environ:

                try:
                    del os.environ["isonettrain"]

                    # clear local scratch and report free space
                    clear_scratch(Path(os.environ["PYP_SCRATCH"]).parents[0])
                    get_free_space(Path(os.environ["PYP_SCRATCH"]).parents[0])

                    parameters = project_params.load_pyp_parameters()
                    project_dir = os.getcwd()
                    isonet_tools.isonet_train(project_dir, parameters=parameters)
                    logger.info("nextPYP (isonet train) finished successfully")
                except:
                    logger.error("nextPYP (isonet train) failed")
                    raise

            elif "missaligntrain" in os.environ:

                try:
                    del os.environ["missaligntrain"]

                    clear_scratch(Path(os.environ["PYP_SCRATCH"]).parents[0])
                    get_free_space(Path(os.environ["PYP_SCRATCH"]).parents[0])

                    parameters = project_params.load_pyp_parameters()
                    missalign_tools.run_missalign_train(parameters)
                    logger.info("nextPYP (missalign train) finished successfully")
                except:
                    logger.error("nextPYP (missalign train) failed")
                    raise

            elif "missaligninfer" in os.environ:

                try:
                    del os.environ["missaligninfer"]

                    clear_scratch(Path(os.environ["PYP_SCRATCH"]).parents[0])
                    get_free_space(Path(os.environ["PYP_SCRATCH"]).parents[0])

                    parameters = project_params.load_pyp_parameters()
                    if missalign_tools.missalign_export_enabled(parameters):
                        parameters["tomo_ali_export"] = True
                    missalign_tools.run_missalign_infer(parameters)
                    logger.info("nextPYP (missalign infer) finished successfully")
                except:
                    logger.error("nextPYP (missalign infer) failed")
                    raise
                    
            elif "isonetswarm" in os.environ:

                try:
                    del os.environ["isonetswarm"]

                    args, name, project_path, working_path, parameters = tomoswarm_prologue()

                    new_reconstruction = isonet_tools.isonet_predict( name, project_path, parameters)

                    tomoswarm_epilogue( new_reconstruction, name, project_path, working_path, parameters, denoise=True)

                    logger.info("nextPYP (isonet predict) finished successfully")
                except:
                    logger.error("nextPYP (isonet predict) failed")
                    raise
            
            elif "isonet2train" in os.environ:

                try:
                    del os.environ["isonet2train"]

                    # clear local scratch and report free space
                    clear_scratch(Path(os.environ["PYP_SCRATCH"]).parents[0])
                    get_free_space(Path(os.environ["PYP_SCRATCH"]).parents[0])

                    parameters = project_params.load_pyp_parameters()
                    project_dir = Path.cwd()

                    micrographs = "{}.micrographs".format(parameters.get("data_set"))
                    micrograph_list = [line.strip() for line in open(micrographs, "r") if line.strip()]

                    working_path = Path(os.environ["PYP_SCRATCH"])
                    shutil.rmtree(working_path, "True")
                    working_path.mkdir(parents=True, exist_ok=True)
                    os.chdir(working_path)

                    mask_mode = ""
                    if parameters.get("tomo_denoise_isonet2_mask"):
                        if str(parameters.get("tomo_denoise_isonet2_mask_preprocessing")) == "denoise":
                            mask_mode = "denoise"
                        else:
                            mask_mode = "deconv"

                    halves_needed = "n2n" in str(parameters.get("tomo_denoise_isonet2_refine_method")) or mask_mode == "denoise"
                    original_needed = "n2n" not in str(parameters.get("tomo_denoise_isonet2_refine_method")) or mask_mode == "deconv"

                    commands = []

                    # copy/generate tomograms and half-tomograms to scratch folder
                    for name in micrograph_list:
                        if original_needed:
                            tomogram = os.path.join(project_dir,"mrc",name+".rec")
                            command = f"{get_imod_path()}/bin/clip flipyz {tomogram} {Path(tomogram).name}"
                            commands.append(command)

                        if halves_needed:
                            first_half = os.path.join(project_dir,"mrc",name+"_half1.rec")
                            second_half = first_half.replace("_half1.rec","_half2.rec")

                            for half_map in [first_half, second_half]:
                                assert os.path.exists(half_map), f"Half-map {half_map} not found, please generate half-tomograms in the pre-processing block first"
                                # flip yz coordinates to match isonet2 convention
                                command = f"{get_imod_path()}/bin/clip flipyz {half_map} {Path(half_map).name}"
                                commands.append(command)

                    if len(commands) > 0:
                        mpi.submit_jobs_to_workers(commands)

                    isonet_tools.isonet2_train(project_dir, parameters=parameters)
                    logger.info("nextPYP (isonet2 train) finished successfully")
                except:
                    logger.error("nextPYP (isonet2 train) failed")
                    raise
                    
            elif "isonet2swarm" in os.environ:

                try:
                    del os.environ["isonet2swarm"]

                    project_dir = Path.cwd().parents[0]
                    working_path = Path(os.environ["PYP_SCRATCH"])
                    shutil.rmtree(working_path, "True")

                    # convert or transfer tomogram to local scratch and change directory to pyp_scratch/name
                    args, name, project_path, working_path, parameters = tomoswarm_prologue(convert_to_32=False)

                    # Resolve "auto" first. Noise-to-noise checkpoints read half
                    # tomograms, and that is only visible in the checkpoint name.
                    model = isonet_tools.resolve_isonet2_predict_model(parameters, project_path)
                    halves_needed = "n2n_" in os.path.basename(model)

                    if halves_needed:
                        # generate half-tomograms and save to train/ folder, if needed
                        first_half = os.path.join(project_dir,"mrc",name+"_half1.rec")
                        second_half = first_half.replace("_half1.rec","_half2.rec")

                        for half_map in [first_half, second_half]:
                            assert os.path.exists(half_map), f"Half-map {half_map} not found, please generate half-tomograms before running IsoNet2 from the pre-processing block"

                            # flip yz coordinates to match isonet2 convention
                            command = f"{get_imod_path()}/bin/clip flipyz {half_map} {Path(half_map).name}"
                            local_run.run_shell_command(command)
                    else:
                        # tomogram should already be in local scracth
                        tomogram = name + ".rec"
                        command = f"{get_imod_path()}/bin/clip flipyz {tomogram} {tomogram}~; mv {tomogram}~ {tomogram}"
                        local_run.run_shell_command(command)

                    new_reconstruction = isonet_tools.isonet2_predict( name, project_path, parameters)

                    command = f"{get_imod_path()}/bin/clip flipzy {new_reconstruction} {new_reconstruction}~; mv {new_reconstruction}~ {new_reconstruction}"
                    local_run.run_shell_command(command)

                    tomoswarm_epilogue( new_reconstruction, name, project_path, working_path, parameters, denoise=True)

                    logger.info("nextPYP (isonet2 predict) finished successfully")
                except:
                    logger.error("nextPYP (isonet2 predict) failed")
                    raise

            elif "membrainswarm" in os.environ:

                try:
                    del os.environ["membrainswarm"]

                    args, name, project_path, working_path, parameters = tomoswarm_prologue()
                    
                    if parameters.get("tomo_mem_method") == "membrain":
                        new_reconstruction = MemBrain.run_membrain( project_path, name, parameters )
                    elif parameters.get("tomo_mem_method") == "easymode":
                        new_reconstruction = easymode.run_easymode_segmentation( name, parameters, working_path )
                    else:
                        new_reconstruction = Tardis.run_tardis( name, parameters )
                    tomoswarm_epilogue( new_reconstruction, name, project_path, working_path, parameters, segmentation=True)

                    logger.info("nextPYP (segmentation) finished successfully")
                except:
                    logger.error("nextPYP (segmentation) failed")
                    raise
            
            elif "easymodeswarm" in os.environ:
                try:
                    del os.environ["easymodeswarm"]

                    args, name, project_path, working_path, parameters = tomoswarm_prologue()

                    # always use "raw" input .rec file from parent block
                    raw_rec_location = project_params.find_in_data_parents(parameters.get("data_parent"), "mrc") or Path("mrc")

                    new_reconstruction = easymode.run_easymode_denoise(name, parameters, raw_rec_location, working_path)

                    tomoswarm_epilogue( new_reconstruction, name, project_path, working_path, parameters, denoise=True)

                    logger.info("nextPYP (easymode denoising) finished successfully")
                except:
                    logger.error("nextPYP (easymode denoising) failed")
                    raise

            elif "topazswarm" in os.environ:
                try:
                    del os.environ["topazswarm"]

                    args, name, project_path, working_path, parameters = tomoswarm_prologue()

                    if "data_set" in parameters:
                        dataset = parameters["data_set"]
                    else:
                        raise Exception("Unknown dataset or session name")

                    # always use "raw" input .rec file from parent block
                    raw_rec_location = project_params.find_in_data_parents(parameters.get("data_parent"), "mrc") or Path("mrc")
                    denoised_rec_location = project_path / "mrc"

                    new_reconstruction = topaz.topaz_tomo_denoise(name, parameters, raw_rec_location, working_path)

                    tomoswarm_epilogue( new_reconstruction, name, project_path, working_path, parameters, denoise=True)

                    logger.info("nextPYP (topaz denoising) finished successfully")
                except:
                    logger.error("nextPYP (topaz denoising) failed")
                    raise
            
            elif "heterogeneitytrain" in os.environ:
                
                try:
                    del os.environ["heterogeneitytrain"]

                    parameters = parse_arguments("pre_process")

                    if "drgn" in parameters.get("micromon_block"):

                        if parameters["data_mode"] == "spr":
                            set_up.prepare_spr_dir()
                        else:
                            set_up.prepare_tomo_dir()

                        # prepare directory structure
                        folders = [
                            "frealign"
                        ]
                        null = [os.makedirs(f) for f in folders if not os.path.exists(f)]

                        if "tomodrgn_vae_train_input_star" in parameters and parameters.get("tomodrgn_vae_train_input_star") == "auto":
                            # Particle Stack Extraction writes a RELION 5 optimisation set; older
                            # projects saved per-tilt STAR files from a refinement block.
                            found = project_params.glob_in_data_parents(parameters.get("data_parent"), "relion/matching_optimisation_set.star")
                            if not found:
                                found = project_params.glob_in_data_parents(parameters.get("data_parent"), "relion/stacks/*_particles.star")
                            assert len(found) > 0, "Cannot find particle stacks. Connect this block to a Particle Stack Extraction block."
                            input_star = found[-1]
                            parameters["tomodrgn_vae_train_input_star"] = input_star
                            project_params.save_parameters(parameters)
                        if "data_parent" in parameters and parameters["data_parent"] is not None: 
                            input_source = Path(project_params.primary_data_parent(parameters['data_parent'])) / "frealign" / "stacks"
                            input = Path(os.getcwd()) / "frealign" / "stacks" 
                            if not input.exists() and input_source.exists():               
                                os.symlink( input_source, input ) 
                        elif parameters.get("tomodrgn_vae_train_input_star") and os.path.exists( project_params.resolve_path(parameters["tomodrgn_vae_train_input_star"]) ):
                            input_source = Path(parameters['tomodrgn_vae_train_input_star']).parent
                            input = Path(os.getcwd()) / "frealign" / "stacks" 
                            # check particle stacks
                            assert len(glob.glob(str(input_source) + "/*.mrc")) > 0, "Can not find any particle stacks from input folder.\n \
                                Please include particles stacks in the same path of the input star file. "
                            if not input.exists():               
                                os.symlink( input_source, input ) 
                        else:
                            logger.info("Taking current project stacks as input to cryoDRGN")

                        # clear local scratch and report free space
                        clear_scratch(Path(os.environ["PYP_SCRATCH"]).parents[0])
                        get_free_space(Path(os.environ["PYP_SCRATCH"]).parents[0])

                        project_dir = os.getcwd()

                        if parameters["data_mode"] == "spr":
                            cryoDRGN.run_cryodrgn_train(project_dir, parameters=parameters)
                        else:
                            tomoDRGN.run_tomodrgn_train(project_dir, parameters=parameters)

                        logger.info("nextPYP (DRGN train) finished successfully")
                except:
                    logger.error("nextPYP (DRGN train) failed")
                    raise

            elif "heterogeneityeval" in os.environ:
                
                try:
                    del os.environ["heterogeneityeval"]

                    parameters = parse_arguments("pre_process")

                    if "drgn" in parameters.get("micromon_block"):

                        if parameters["data_mode"] == "spr":
                            set_up.prepare_spr_dir()
                        else:
                            set_up.prepare_tomo_dir()

                        # prepare directory structure
                        folders = [
                            "frealign"
                        ]
                        null = [os.makedirs(f) for f in folders if not os.path.exists(f)]
                        if parameters["data_mode"] == "spr" and project_params.resolve_path(parameters.get("cryodrgn_input_star")) in ("", "None", "auto"):
                            # Particle Extraction writes the particles with their poses; older
                            # projects exported a STAR and relion/stacks/ from a refinement block.
                            input_star = cryoDRGN.find_extract_star(parameters)
                            if input_star is None:
                                found = sorted(glob.glob(os.path.join(project_params.primary_data_parent(parameters.get("data_parent")), "relion", "stacks", "*_particles.star")))
                                input_star = found[-1] if found else None
                            assert input_star is not None, "Cannot find particles. Connect this block to a Particle Extraction block."
                            parameters["cryodrgn_input_star"] = str(input_star)
                            project_params.save_parameters(parameters)
                        if "data_parent" in parameters and parameters["data_parent"] is not None: 
                            input_source = Path(project_params.primary_data_parent(parameters['data_parent'])) / "frealign" / "stacks"
                            input = Path(os.getcwd()) / "frealign" / "stacks" 
                            if not input.exists() and input_source.exists():               
                                os.symlink( input_source, input ) 
                        elif parameters.get("tomodrgn_vae_train_input_star") and os.path.exists( project_params.resolve_path(parameters["tomodrgn_vae_train_input_star"]) ):
                            input_source = Path(parameters['tomodrgn_vae_train_input_star']).parent
                            input = Path(os.getcwd()) / "frealign" / "stacks" 
                            # check particle stacks
                            assert len(glob.glob(str(input_source) + "/*.mrc")) > 0, "Can not find any particle stacks from input folder.\n \
                                Please include particles stacks in the same path of the input star file. "
                            if not input.exists():               
                                os.symlink( input_source, input ) 
                        else:
                            logger.info("Taking current project stacks as input to cryoDRGN")

                        # clear local scratch and report free space
                        clear_scratch(Path(os.environ["PYP_SCRATCH"]).parents[0])
                        get_free_space(Path(os.environ["PYP_SCRATCH"]).parents[0])

                        project_dir = os.getcwd()

                        if parameters["data_mode"] == "spr":
                            cryoDRGN.run_cryodrgn_eval(project_dir, parameters=parameters)
                        else:
                            tomoDRGN.run_tomodrgn_eval(project_dir, parameters=parameters,analyze_volumes=parameters.get("micromon_block")=="tomo-drgn-eval-vols")

                        logger.info("nextPYP (DRGN eval) finished successfully")
                    else:
                        raise Exception("No heterogeneity analysis methods selected?")
                except:
                    logger.error("nextPYP (DRGN eval) failed")
                    raise

            # check gain reference
            elif "pypgain" in os.environ:

                try:
                    # Attempt to apply gain reference and save result as jpg file: gain_corrected.jpg
                    parameters = parse_arguments("import")

                    if parameters is not None and "data_path" in parameters.keys():

                        if parameters.get("gain_reference"):
                            project_params.sync_gain_reference_map(parameters)

                        all_files = project_params.glob_data_paths(parameters["data_path"])

                        if len(all_files) > 0:
                            image_file = all_files[np.random.randint(0,high=len(all_files))]
                            logger.info("Previewing randomly selected file: " + image_file)

                            x, y, z = get_image_dimensions(image_file)
                            logger.info(f"Original image dimensions: {x:,} x {y:,} ({z:,} frames/tilts)")
                            if parameters.get("data_bin", 1) > 1:
                                # the previews below ignore this, but it is what the rest of the
                                # pipeline will bin the data to
                                logger.info(f"Image dimensions after binning: {x//parameters['data_bin']:,} x {y//parameters['data_bin']:,} ({z:,} frames/tilts)")

                            micrograph_stem = project_params.micrograph_stem_from_raw_name(
                                os.path.basename(image_file),
                            )
                            project_dir = project_params.resolve_project_dir()

                            def write_preview(mrc_file, webp_file, stretch=True):
                                # every preview goes through the same binning and contrast
                                # chain, since the website shows them side-by-side and any
                                # difference in treatment reads as a difference in the data
                                jpg_file = str(Path(webp_file).with_suffix(".jpg"))
                                px = get_image_dimensions(mrc_file)[0]
                                binning = max(1, int(math.floor(px / 768)))
                                # -mode 2 keeps the binning in float without touching the values.
                                # Floating them, which is what -float 2 did here, rescaled the
                                # image to a nominal mean and spread, and the range measured below
                                # went out to the website as the gain's real multipliers - a gain
                                # averaging 1.01 was being reported as averaging 36.
                                com = f"{get_imod_path()}/bin/newstack -quiet {mrc_file} {mrc_file}~ -bin {binning} -mode 2 && mv {mrc_file}~ {mrc_file}"
                                local_run.run_shell_command(com)

                                # mrc2tif spreads the full value range over 8 bits, so a handful
                                # of dead or hot pixels is enough to collapse everything else onto
                                # one level. A gain reference always has some, and its real
                                # variation is only a few percent, so clipping to the bulk of the
                                # distribution here is what makes the preview show anything at
                                # all. Doing it in float also beats the 8-bit stretch below, which
                                # can only work with levels that survived the conversion. Counting
                                # detectors store unsigned integers, where clipping a percentile
                                # range would otherwise round differently for each preview.
                                data = mrc.read(mrc_file).astype(np.float32)
                                low, high = [
                                    float(v) for v in np.percentile(data, [0.1, 99.9])
                                ]
                                if high <= low:
                                    low, high = float(np.min(data)), float(np.max(data))
                                if high > low:
                                    data = np.clip(data, low, high)
                                # mrc2tif reads the file, not this array, so the clipping above
                                # only counts if it gets written back
                                mrc.write(data, mrc_file)

                                com = f"{get_imod_path()}/bin/mrc2tif -j -q 100 {mrc_file} {jpg_file}"
                                local_run.run_shell_command(com)
                                if stretch:
                                    contrast_stretch(jpg_file)
                                img2webp(jpg_file, webp_file)
                                return low, high

                            # The website lets users flip/rotate the gain reference against an
                            # uncorrected frame average to find the right orientation. Without a
                            # gain reference there is nothing to orient, and the uncorrected
                            # average would just duplicate the output below, so skip both.
                            gain_file = project_params.gain_reference_for_source_file(
                                image_file, parameters, project_dir,
                            ) if parameters.get("gain_reference") else None

                            gain_check = {
                                "movie": os.path.basename(image_file),
                                "movieDimensions": [x, y],
                                "frames": z,
                            }

                            if gain_file:
                                # snapshot the gain reference as stored on disk. must run before
                                # the corrected pass, which overwrites gain.mrc with the
                                # transformed copy.
                                untransformed = dict(parameters)
                                untransformed["gain_fliph"] = False
                                untransformed["gain_flipv"] = False
                                untransformed["gain_rotation"] = 0
                                raw_gain_values, raw_gain = get_gain_reference(
                                    untransformed, x, y,
                                    micrograph=micrograph_stem,
                                    project_dir=project_dir,
                                    source_file=image_file,
                                )
                                if raw_gain is not None and os.path.exists(raw_gain):
                                    gx, gy, _ = get_image_dimensions(raw_gain)
                                    logger.info(f"Gain reference dimensions: {gx:,} x {gy:,}")
                                    gain_check["gain"] = os.path.basename(gain_file)
                                    gain_check["gainDimensions"] = [gx, gy]
                                    shutil.move(raw_gain, "gain_reference_raw.mrc")
                                    # The website multiplies this preview with the frame average
                                    # to predict the correction, which needs grey levels that
                                    # still mean something. So no 8-bit stretch on top of the
                                    # clipping, and the clipped range travels with the image so
                                    # the levels can be read back as multipliers.
                                    write_preview(
                                        "gain_reference_raw.mrc", "gain_reference.webp",
                                        stretch=False,
                                    )
                                    # Measured on the gain as stored, not on the binned preview
                                    # write_preview leaves behind. The website reads the preview's
                                    # grey levels back into multipliers through this range to
                                    # predict the correction, and the correction it is predicting
                                    # multiplies every full-resolution pixel, so this has to be the
                                    # full-resolution spread. Binning averages most of it away:
                                    # this gain runs 0.75 to 1.43 per pixel but only 0.97 to 1.06
                                    # once binned for display, which would understate the
                                    # correction to the point of it barely showing.
                                    low, high = [
                                        float(v) for v in np.percentile(raw_gain_values, [0.1, 99.9])
                                    ]
                                    logger.info(f"Gain reference multipliers: {low:.3f} to {high:.3f} (mean {float(np.mean(raw_gain_values)):.3f})")
                                    gain_check["gainDisplayRange"] = [low, high]
                                else:
                                    logger.warning("Could not read gain reference, skipping orientation previews")
                                    gain_file = None

                            # Average the movie once and take both previews from the result: the
                            # corrected one is this same average multiplied by the gain. Averaging
                            # twice, which is what producing them separately meant, cost a second
                            # pass over a movie that can be thousands of frames, and left the two
                            # previews with no shared origin to guarantee their contrast ran the
                            # same way - a guarantee they need, because the website shows them side
                            # by side and multiplies the uncorrected one by the gain to predict the
                            # other. Sharing one array makes that hold by construction.
                            average_file = "frame_average_raw.mrc"
                            unbinned = dict(parameters)
                            # data_bin would shrink the average before write_preview bins it again
                            # for display, and would leave the gain the wrong size to multiply by
                            unbinned["data_bin"] = 1
                            align.sum_gain_correct_frames(
                                image_file, average_file, unbinned,
                                micrograph=micrograph_stem, apply_gain=False,
                            )

                            output_file = "gain_corrected_image.mrc"
                            shutil.copy2(average_file, output_file)

                            if gain_file:
                                # the gain the block's parameters actually ask for. overwrites the
                                # gain.mrc left behind by the untransformed snapshot above, which
                                # has already been moved aside.
                                _, transformed_gain = get_gain_reference(
                                    parameters, x, y,
                                    micrograph=micrograph_stem,
                                    project_dir=project_dir,
                                    source_file=image_file,
                                )
                                com = f'{get_imod_path()}/bin/clip multiply "{output_file}" "{transformed_gain}" "{output_file}~" && mv {output_file}~ {output_file}'
                                out, _ = local_run.run_shell_command(com)
                                if "error" in out.lower():
                                    logger.error(out)
                                    if "sizes must be equal" in out.lower():
                                        ax, ay, _ = get_image_dimensions(average_file)
                                        tx, ty, _ = get_image_dimensions(transformed_gain)
                                        logger.error(f"Transformed gain reference is {tx:,} x {ty:,} but the frame average is {ax:,} x {ay:,}. Did you apply the correct transformation to the gain reference?")
                                    raise Exception("Failed to apply gain reference")

                                # only worth showing when there is a correction to compare against
                                write_preview(average_file, "frame_average.webp")

                            write_preview(output_file, "gain_corrected.webp")

                            # the previewed movie is picked at random and each data path can
                            # carry its own gain reference, so tell the website what it is showing
                            import json
                            with open("gain_check.json", "w") as f:
                                json.dump(gain_check, f)

                            keep = {
                                "gain_corrected.webp",
                                "frame_average.webp",
                                "gain_reference.webp",
                                "gain_check.json",
                            }
                            [
                                os.remove(f)
                                for f in glob.glob("*.*")
                                if f not in keep
                            ]
                            # remove previously cached image
                            if os.path.exists("www/image.small.jpg"):
                                os.remove("www/image.small.jpg")
                                
                            project_params.save_parameters(parameters,website=False)
                        else:
                            message = f"No files found matching pattern: {', '.join(project_params.resolve_path_list(parameters['data_path']))}"
                            logger.error(message)
                            raise
                    logger.info("nextPYP (pypgain) finished successfully")
                except:
                    logger.error("nextPYP (pypgain) failed")
                    raise

            elif "clean" in os.environ:

                try:
                    del os.environ["clean"]

                    parameters = parse_arguments("spr_tomo_map_clean")

                    # clear local scratch and report free space
                    clear_scratch(Path(os.environ["PYP_SCRATCH"]).parents[0],parameters["slurm_zombie"])
                    get_free_space(Path(os.environ["PYP_SCRATCH"]).parents[0])

                    # prepare frealign directory
                    os.makedirs("csp", exist_ok=True)
                    os.makedirs("frealign", exist_ok=True)
                    os.chdir("frealign")
                    prepare_frealign_dir()
                    os.chdir("..")

                    if project_params.resolve_path(parameters["clean_parfile"]) == "auto":
                        reference_par_file = sorted(
                            project_params.glob_in_data_parents(
                                parameters["data_parent"], "frealign/maps/*_r01_??.bz2"
                            )
                            + project_params.glob_in_data_parents(
                                parameters["data_parent"], "frealign/maps/*_r01_??"
                            )
                        )
                        if len(reference_par_file) > 0:
                            parameters["clean_parfile"] = reference_par_file[-1]
                            parameters["refine_parfile"] = reference_par_file[-1]
                            parameters["refine_model"] = reference_par_file[-1].replace(".bz2","") + ".mrc"

                    if parameters.get("micromon_block") == "tomo-drgn-filter":
                        # run filter_star
                        project_dir = os.getcwd()
                        os.makedirs(os.path.join(project_dir, "train"), exist_ok=True)
                        parent_project_dir = project_params.primary_data_parent(parameters["data_parent"])
                        parent_parameters = project_params.load_pyp_parameters(os.path.join(project_params.primary_data_parent(parameters.get("data_parent"))))
                        if "tomodrgn_vae_train_input_star" in parameters:
                            if parameters.get("tomodrgn_vae_train_input_star") == "auto":
                                # input_star = sorted(glob.glob( os.path.join( project_params.resolve_path(parameters.get("data_parent")), "relion", "stacks", "*_particles.star" )))[-1]
                                input_star = parent_parameters["tomodrgn_vae_train_input_star"]
                                parameters["tomodrgn_vae_train_input_star"] = input_star
                            else:
                                input_star = parameters["tomodrgn_vae_train_input_star"]

                        pre_processed_star_file = project_params.glob_in_data_parents(
                            parent_parameters["data_parent"], "train/*_preprocessed.star"
                        )[0]
                        if tomoDRGN.is_optimisation_set(pre_processed_star_file):
                            # tomoDRGN names filtered optimisation sets *_optimisation_set.star
                            filtered_star_file = os.path.join(project_dir, "train", "filtered_optimisation_set.star")
                        else:
                            filtered_star_file = os.path.join(project_dir, "train", "filtered_star_file.star")
                        tomoDRGN.filtering_with_labels(args=parameters, input_star=pre_processed_star_file, filtered_star_file=filtered_star_file, parent_project_dir=parent_project_dir)
                    else:
                        assert (Path(parameters.get("clean_parfile")).exists()), f"{parameters.get('clean_parfile')} does not exist"

                        # copy reconstruction to current frealign/maps
                        filename_init = parameters["data_set"] + "_r01_01"
                        parfile = project_params.resolve_path(parameters["clean_parfile"])
                        reference = parfile.replace(".bz2",".mrc")
                        if os.path.exists(reference):
                            shutil.copy2(reference, Path("frealign", "maps", f"{filename_init}.mrc"))
                        elif os.path.exists(parfile.replace("_clean.bz2",".mrc")):
                            shutil.copy2(parfile.replace("_clean.bz2",".mrc"), Path("frealign", "maps", f"{filename_init}.mrc"))
                        else:
                            raise Exception(f"Cannot find reference file {reference}")

                        from pyp.analysis.scores import particle_cleaning

                        # do the actual cleaning
                        parameters = particle_cleaning(parameters)

                    # automatically run reconstruction using clean particles without any refinement 
                    # use clean_parfile as refine_parfile
                    parameters["refine_skip"] = True
                    if not parameters["clean_class_selection"]:
                        parameters["refine_parfile"] = project_params.resolve_path(parameters["clean_parfile"])
                        parameters["refine_model"] = parameters["refine_parfile"].replace("*.bz2",".mrc")
                    
                    parameters["csp_refine_particles"] = False
                    parameters["csp_refine_micrographs"] = False
                    parameters["csp_refine_ctf"] = False
                    parameters["csp_frame_refinement"] = False
                    parameters["refine_iter"] = 2
                    parameters["refine_first_iter"] = 2
                    parameters["refine_maxiter"] = 2
                    parameters["class_num"] = 1

                    project_params.save_parameters(parameters)

                    # run csp only if user wants to
                    if parameters["clean_check_reconstruction"]:
                        csp_split(parameters, parameters["refine_iter"])
                    else:
                        with open("{}.films".format(parameters["data_set"])) as f:
                            files = [
                                line.strip() for line in f
                            ]
                            for filename in files:
                                save_refinement_to_website(filename, parameters["refine_iter"])

                    logger.info("nextPYP (particle filtering) finished successfully")
                except:
                    logger.error("nextPYP (particle filtering) failed")
                    raise

            elif "image_handler_launch" in os.environ:

                try:
                    del os.environ["image_handler_launch"]
                    parameters = parse_arguments("spr_tomo_image_handler")
                    if parameters == 0:
                        raise Exception("Could not read image handler parameters")
                    project_params.save_parameters(parameters)
                    slurm.launch_relion_image_handler(parameters)
                    logger.info("nextPYP (relion_image_handler) submitted")
                except:
                    logger.error("nextPYP (relion_image_handler) failed")
                    raise

            elif "relion_image_handler" in os.environ:

                try:
                    del os.environ["relion_image_handler"]
                    parameters = parse_arguments("spr_tomo_image_handler")
                    if parameters == 0:
                        raise Exception("Could not read image handler parameters")
                    from pyp.refine.relion import relion5
                    relion5.run_image_handler(parameters)
                    project_params.save_parameters(parameters)
                    logger.info("nextPYP (relion_image_handler) finished successfully")
                except:
                    logger.error("nextPYP (relion_image_handler) failed")
                    raise

            elif "helix_toolbox_launch" in os.environ:

                try:
                    del os.environ["helix_toolbox_launch"]
                    parameters = parse_arguments("spr_helix_toolbox")
                    if parameters == 0:
                        raise Exception("Could not read helix toolbox parameters")
                    project_params.save_parameters(parameters)
                    slurm.launch_relion_helix_toolbox(parameters)
                    logger.info("nextPYP (relion_helix_toolbox) submitted")
                except:
                    logger.error("nextPYP (relion_helix_toolbox) failed")
                    raise

            elif "relion_helix_toolbox" in os.environ:

                try:
                    del os.environ["relion_helix_toolbox"]
                    parameters = parse_arguments("spr_helix_toolbox")
                    if parameters == 0:
                        raise Exception("Could not read helix toolbox parameters")
                    from pyp.refine.relion import relion5
                    relion5.run_helix_toolbox(parameters)
                    project_params.save_parameters(parameters)
                    logger.info("nextPYP (relion_helix_toolbox) finished successfully")
                except:
                    logger.error("nextPYP (relion_helix_toolbox) failed")
                    raise

            elif "mask" in os.environ:
                
                try:
                    del os.environ["mask"]

                    parameters = parse_arguments("spr_tomo_map_mask")
                    parameters["refine_iter"] = 2
                    reference = project_params.resolve_path(parameters["mask_model"])

                    if reference == "auto":
                        maps = project_params.glob_in_data_parents(parameters["data_parent"], "frealign/maps/*_r01_??.mrc")
                        if len(maps) > 0:
                            reference = maps[-1]

                    os.makedirs("frealign/maps", exist_ok=True)

                    if Web.exists:
                        name = os.path.split(os.getcwd())[-1]
                        name += "_r01_02"
                    else:
                        name = Path(reference).stem + "_masked"
                    masked_map =  os.path.join( "frealign", "maps", name + ".mrc" )

                    if parameters.get("data_mode") == "tomo":
                        mask_map = cistem_mask_create(
                            parameters, reference, masked_map,
                            output_mask=masked_map.replace(".mrc", "_mask.mrc"),
                        )
                    else:
                        mask_map = cistem_mask_create(parameters, reference, masked_map)
                    project_params.save_parameters(parameters)

                    # save png file
                    map_header = mrc.readHeaderFromFile(masked_map)
                    pixel_size = map_header["xlen"] / map_header["mx"]
                    radius = float(parameters["particle_rad"]) / pixel_size
                    
                    mask_png = os.path.join( "frealign", "maps", name + "_map.png" )
                    lim = frealign.build_map_montage( mask_map, radius, mask_png, is_mask=True )
                    img2webp(mask_png,mask_png.replace(".png",".webp"),"-resize 1024x")
                    os.rename(mask_png.replace(".png",".webp"),mask_png.replace("_map.png","_mask.webp"))
                    if mask_map != masked_map.replace(".mrc", "_mask.mrc"):
                        os.rename(mask_map,masked_map.replace(".mrc","_mask.mrc"))

                    output_png = os.path.join( "frealign", "maps", name + "_map.png" )
                    lim = frealign.build_map_montage( masked_map, radius, output_png )

                    img2webp(output_png,output_png.replace(".png",".webp"),"-resize 1024x")

                    # produce cropped version of map
                    rec = mrc.read(masked_map)
                    cropped_volume = rec[ lim:-lim, lim:-lim, lim:-lim ]
                    crop_header = {
                        f"{axis}len": size * map_header[f"{axis}len"] / map_header[f"m{axis}"]
                        for axis, size in zip("xyz", cropped_volume.shape[::-1])
                    }
                    mrc.write(cropped_volume, masked_map.replace(".mrc","_crop.mrc"), header=crop_header)

                    mask_crop_path = Path(masked_map.replace(".mrc", "_mask_crop.mrc"))
                    mask_crop_path.unlink(missing_ok=True)
                    mask = mrc.read(masked_map.replace(".mrc", "_mask.mrc"))
                    mrc.write(mask[lim:-lim, lim:-lim, lim:-lim], str(mask_crop_path), header=crop_header)

                    # send sharpened map to website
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

                    metadata = {}
                    metadata["particles_total"] = metadata["particles_used"] = metadata["phase_residual"] = 0
                    metadata["occ"] = metadata["logp"] = metadata["sigma"] = 0

                    fsc = np.random.rand(10,1)
                    save_reconstruction_to_website( name=Path(masked_map).stem, fsc=fsc, plots=output, metadata=metadata )
                    logger.info("nextPYP (mask) finished successfully")
                except:
                    logger.error("nextPYP (mask) failed")
                    raise

            elif "postprocessing" in os.environ:

                try:
                    parameters = parse_arguments("spr_tomo_post_process")

                    if not os.path.exists("frealign"):
                        os.mkdir("frealign")
                    if not os.path.exists("frealign/maps"):
                        os.mkdir("frealign/maps")

                    if Web.exists:
                        name = os.path.split(os.getcwd())[-1] + "_r01_02"
                        output =  name 
                    else:
                        name = Path(project_params.resolve_path(parameters["sharpen_input_map"])).stem.replace("_half1","")
                        output = name + "_postprocessing"
                    output_map = output + "-masked.mrc"
                    project_params.save_parameters(parameters)

                    # set-up working area
                    current_path = Path.cwd()

                    working_path = Path(os.environ["PYP_SCRATCH"]) / name
                    logger.info(f"Running on directory {working_path}")
                    shutil.rmtree(working_path, "True")
                    working_path.mkdir(parents=True, exist_ok=True)
                    os.chdir(working_path)

                    """
                    model_file = sorted(glob.glob( os.path.join(parameters["data_parent"],"frealign","maps","*_r01*.mrc") ))
                    if len(model_file) > 0:
                        parameters["sharpen_cistem_input_map"] = model_file[-1]
                    else:
                        logger.error('Could not figure out input to map sharpening')

                    postprocess.cistem_postprocess(parameters, output)
                    """
                    half1 = project_params.resolve_path(parameters["sharpen_input_map"])

                    # get it from the previous block automatically (last iteration)
                    if half1 == "auto":
                        half1_list = project_params.glob_in_data_parents(
                            parameters["data_parent"], "frealign/maps/*_r01_half1.mrc"
                        )
                        half1 = half1_list[-1] # we should only have 1 pair of half maps, unless we change in the future 

                    half2 = half1.replace('half1', 'half2')

                    mask = automask = ""
                    if parameters.get("sharpen_masking_method") == "external" and parameters.get("sharpen_mask") != None and \
                        (project_params.resolve_path(parameters["sharpen_mask"]) == "auto" or os.path.isfile(project_params.resolve_path(parameters["sharpen_mask"]))):
                        mask_file = project_params.resolve_path(parameters["sharpen_mask"])
                        if mask_file == "auto":
                            os.chdir(current_path)
                            mask_file = project_params.get_mask_from_projects()
                            os.chdir(working_path)
                        mask = "--mask %s " % mask_file
                    elif parameters.get("sharpen_masking_method") == "auto":
                        automask_lp = parameters["sharpen_automask_lp"]

                        if parameters["sharpen_masking_threshold_method"] == "intensity":
                            automask_threshold = "--automask_threshold %.2f " % parameters["sharpen_automask_threshold"]
                            automask_fraction = ""
                            automask_sigma = ""
                        elif parameters["sharpen_masking_threshold_method"] == "volume":
                            automask_threshold = ""
                            automask_fraction = "--automask_fraction %.2f " % parameters["sharpen_automask_fraction"]
                            automask_sigma = ""
                        elif parameters["sharpen_masking_threshold_method"] == "sigma":
                            automask_threshold = ""
                            automask_fraction = ""
                            automask_sigma = "--automask_sigma %.1f " % parameters["sharpen_automask_sigma"]
                        else:
                            automask_threshold = automask_fraction = automask_sigma = ""

                        automask = f"--automask --automask_input 0 --automask_lp {automask_lp} " +  f"{automask_threshold}{automask_fraction}{automask_sigma}"

                    lowpass = parameters["sharpen_lowpass"]
                    highpass = parameters["sharpen_highpass"]

                    if parameters["sharpen_gaussian"]:
                        filter = f"--gaussian --lowpass {lowpass} --highpass {highpass} "
                    else:
                        filter = f"--lowpass {lowpass} --highpass {highpass} "

                    if parameters["sharpen_skip_fsc_weighting"]: 
                        skip_fsc_weighting = "--skip_fsc_weighting "
                    else:
                        skip_fsc_weighting = ""

                    if parameters["sharpen_apply_fsc2"]:
                        apply_fsc2 = "--apply_fsc2 "
                    else:
                        apply_fsc2 = ""
                    fsc = f"{skip_fsc_weighting} {apply_fsc2}"

                    if parameters["sharpen_bfactor_method"] == "adhoc":
                        auto_bfac = ""
                        adhoc_bfac = "--adhoc_bfac %i " % parameters["sharpen_adhoc_bfac"]
                    elif parameters["sharpen_bfactor_method"] == "auto":
                        auto_bfac = "--auto_bfac %s,%s " %  (parameters["sharpen_auto_bfac_low"],parameters["sharpen_auto_bfac_high"])
                        adhoc_bfac = ""
                    else:
                        auto_bfac = adhoc_bfac = ""
                    bfac = f"{auto_bfac}{adhoc_bfac}"

                    randomize_below_fsc = randomize_beyond = ""
                    if parameters["sharpen_randomize_method"] == "fsc":
                        randomize_below_fsc = "--randomize_below_fsc %.2f " % parameters["sharpen_randomize_below_fsc"]
                    elif parameters["sharpen_randomize_method"] == "resolution":
                        randomize_beyond = "--randomize_beyond %.2f " % parameters["sharpen_randomize_beyond"]
                    randomize_phase = f"{randomize_below_fsc}{randomize_beyond} " 

                    pixel_size = parameters["scope_pixel"] * parameters["extract_bin"]
                    if parameters["sharpen_flip_x"]:
                        flip_x = "--flip_x "
                    else:
                        flip_x = ""
                    if parameters["sharpen_flip_y"]:
                        flip_y = "--flip_y "
                    else:
                        flip_y = ""
                    if parameters["sharpen_flip_z"]:
                        flip_z = "--flip_z "
                    else:
                        flip_z = ""
                    if "sharpen_mtf" in parameters and parameters["sharpen_mtf"] != None and os.path.isfile(project_params.resolve_path(parameters["sharpen_mtf"])):
                        mtf = "--mtf %s " % parameters["sharpen_mtf"]
                    else:
                        mtf = ""
                    if parameters["sharpen_plot_rhref"]:
                        refine_res_lim = "--refine_res_lim %.1f " % parameters["refine_rhref"]
                    else:
                        refine_res_lim = ""

                    comm_exe = os.environ["PYP_DIR"] + "/external/postprocessing/postprocessing.py "
                    basic = f"{half1} {half2} {mask} --angpix {pixel_size} --out {output} {flip_x}{flip_y}{flip_z}{mtf}{refine_res_lim}--xml "
                    comm = comm_exe + basic + bfac + filter + fsc + automask + randomize_phase
                    local_run.run_shell_command(comm)
                    if not os.path.exists(output_map):
                        raise Exception("Post-processing failed to run")

                    # produce map slices
                    radius = (
                        float(parameters["particle_rad"])
                        / float(parameters["extract_bin"])
                        / float(parameters["data_bin"])
                        / float(parameters["scope_pixel"])
                    )

                    output_png = output + "_map.png"
                    lim = frealign.build_map_montage( output_map, radius, output_png )

                    output_path = Path(current_path) / "frealign" / "maps"
                    output_path.mkdir(parents=True, exist_ok=True)

                    img2webp(output_png, os.path.join(output_path, output_png.replace(".png",".webp")),options="-resize 1024x")

                    # produce cropped version of map
                    rec = mrc.read(output_map)
                    cropped_volume = rec[ lim:-lim, lim:-lim, lim:-lim ]
                    map_pixel = (
                        float(parameters["scope_pixel"])
                        * float(parameters["data_bin"])
                        * float(parameters["extract_bin"])
                    )
                    mrc.write(
                        cropped_volume,
                        output_map.replace(".mrc", "_crop.mrc"),
                        header=mrc.voxel_size_header(cropped_volume.shape, map_pixel),
                    )

                    # save useful maps and metadata to project directory
                    shutil.move( output + "-unmasked.mrc", os.path.join( output_path, output + ".mrc") )
                    shutil.move( output + "-masked_crop.mrc", os.path.join( output_path, output + "_crop.mrc") )
                    shutil.copy( output + "_data.fsc", os.path.join( output_path, output + "_fsc.txt") )

                    # send sharpened map to website
                    plots = {}
                    plots["def_rot_histogram"] = [[0]]
                    plots["def_rot_scores"] = [[0]]

                    plots["rot_hist"] = {}
                    plots["rot_hist"]["n"] = plots["rot_hist"]["bins"] = [[0]]
                    plots["def_hist"] = {}
                    plots["def_hist"]["n"] = plots["def_hist"]["bins"] = [[0]]
                    plots["scores_hist"] = {}
                    plots["scores_hist"]["n"] = plots["scores_hist"]["bins"] = [[0]]
                    plots["occ_hist"] = {}
                    plots["occ_hist"]["n"] = plots["occ_hist"]["bins"] = [[0]]
                    plots["logp_hist"] = {}
                    plots["logp_hist"]["n"] = plots["logp_hist"]["bins"] = [[0]]
                    plots["sigma_hist"] = {}
                    plots["sigma_hist"]["n"] = plots["sigma_hist"]["bins"] = [[0]]

                    metadata = {}
                    metadata["particles_total"] = metadata["particles_used"] = metadata["phase_residual"] = 0
                    metadata["occ"] = metadata["logp"] = metadata["sigma"] = 0

                    # retrieve Part_FSC curve from cisTEM
                    # part_fsc_file = glob.glob( os.path.join( project_params.resolve_path(parameters["data_parent"]), "frealign", "maps", "*_" + name.split("_")[-1] + "_statistics.txt") )[-1]
                    # part_fsc = np.transpose( np.atleast_2d( np.append( 1, np.loadtxt( part_fsc_file, comments="C" )[:,4] ) ) )

                    # only use frequency and FSC curves from fsc file
                    masked_fsc = np.loadtxt(output + '_data.fsc', comments="#")[:,[0,2,3,4,5]]

                    cutoff = fsc_cutoff(masked_fsc[:,[0,-1]], 0.143)

                    # Estimate local resolution using ResMap
                    if parameters["sharpen_resmap"]:
                        if os.path.exists(project_params.resolve_path(parameters["sharpen_mask"])):
                            mask_option = f"--maskVol {project_params.resolve_path(parameters['sharpen_mask'])}"
                        else:
                            mask_option = ""
                            
                        with open('resmap.sh','w') as bash_script:
                            bash_script.write("#!/bin/bash\n")
                            bash_script.write("Xvfb -shmem -screen 0 1280x1024x24 > /dev/null 2>&1 &\n")
                            bash_script.write("export DISPLAY=':0'\n")  
                            command = f"/opt/pyp/external/ResMap/ResMap-1.95-cuda-Centos7x64 --noguiSplit --vxSize {pixel_size} --doBenchMarking --pVal {parameters['sharpen_resmap_pval']} --minRes={parameters['sharpen_resmap_min_res']} --maxRes={parameters['sharpen_resmap_max_res']} --stepRes={parameters['sharpen_resmap_step_size']} {mask_option} {half1} {half2}\n"
                            bash_script.write(command)
                            
                        logger.info(command)
                        local_run.stream_shell_command(". ./resmap.sh")

                        local_res = half1.replace(Path(half1).suffix,"_ori_resmap"+Path(half1).suffix)

                        # set correct pixel size in mrc header
                        command = "{0}/bin/alterheader -o 0,0,0 -del {1},{1},{1} {2}".format(get_imod_path(), "%.2f" % (pixel_size), local_res)
                        [ output, error ] = local_run.run_shell_command(command)

                        assert os.path.exists(local_res), f"ResMap did not generate the expected output file {local_res}"
                        shutil.move( local_res, os.path.join( output_path, name + "_resmap.mrc") )

                        chimera = half1.replace(Path(half1).suffix,"_ori_resmap_chimera.cmd")
                        with open(chimera) as f:
                            chimera_script = f.read()
                        logger.info(f"ResMap Chimera script:\n{chimera_script}")

                    logger.info(f"FINAL RESOLUTION (after mask correction) = {1/cutoff:.1f} A ({1/cutoff:.3f} A)")

                    save_reconstruction_to_website( name, masked_fsc, plots, metadata )

                    if not Web.exists:
                        # plot all curves
                        import matplotlib.pyplot as plt

                        fig, ax = plt.subplots(figsize=(10, 6))

                        ax.plot(1./masked_fsc[:, 0], masked_fsc[:, 1], label="Unmasked")
                        ax.plot(1./masked_fsc[:, 0], masked_fsc[:, 2], label="Masked")
                        ax.plot(1./masked_fsc[:, 0], masked_fsc[:, 3], label="Phase-randomized")
                        ax.plot(1./masked_fsc[:, 0], masked_fsc[:, 4], label="Corrected")

                        ax.plot(1./masked_fsc[:, 0], 0.143 * np.ones(masked_fsc[:, 1].shape), "k:")
                        ax.plot(1./masked_fsc[:, 0], 0.5 * np.ones(masked_fsc[:, 1].shape), "k:")
                        ax.plot(1./masked_fsc[:, 0], np.zeros(masked_fsc[:, 1].shape), "k")

                        legend = ax.legend(loc="upper right", shadow=True, fontsize=10)
                        ax.set_ylim(( min(-0.01, masked_fsc[:, 4].min()), 1.01))
                        ax.set_xlim((1./masked_fsc[0, 0], 1 * 1./masked_fsc[-1, 0]))
                        plt.title(f"FSC for {name}, Final resolution = {1/cutoff:.1f} A ({1/cutoff:.3f} A)")
                        plt.xlabel("Frequency (1/" + "\u00c5" + ")")
                        plt.ylabel("FSC")
                        plt.savefig( os.path.join( output_path, output + ".pdf") )

                    shutil.rmtree(working_path)

                    logger.info("nextPYP (postprocessing) finished successfully")
                except:
                    logger.error("nextPYP (postprocessing) failed")
                    raise

            # class selection
            elif "kselection" in os.environ:
                
                try:
                    del os.environ["kselection"]

                    args = project_params.parse_arguments("kselection")
                    sel = args.selection
                    selist = sel.split(",")
                    selection = [int(x) for x in selist]
                    iteration = args.iteration

                    parameters = project_params.load_pyp_parameters()

                    from pyp.inout.metadata.pyp_metadata import merge_par_selection
                    merge_par_selection(
                        selection,
                        parameters,
                        iteration,
                        merge_align=args.merge_alignment
                    )

                    logger.info("nextPYP (kselection) finished successfully")
                except:
                    logger.error("nextPYP (kselection) failed")
                    raise

            elif "warptools_preprocessing" in os.environ:
                
                try:
                    del os.environ["warptools_preprocessing"]

                    args = project_params.parse_arguments("tomo_warp_preprocess")

                    warptools.pre_processing(args)
                
                    logger.info("nextPYP (warptools_preprocessing) finished successfully")
                except:
                    logger.error("nextPYP (warptools_preprocessing) failed")
                    raise
                
            elif "warptools_picking" in os.environ:
                
                try:
                    del os.environ["warptools_picking"]

                    args = project_params.parse_arguments("tomo_warp_particle_picking")

                    warptools.particle_picking(args)
                
                    logger.info("nextPYP (warptools_picking) finished successfully")
                except:
                    logger.error("nextPYP (warptools_picking) failed")
                    raise
                
            elif "warptools_export_particles" in os.environ:

                try:
                    del os.environ["warptools_export_particles"]

                    # The launcher saved the complete parameters. Reinitializing
                    # here can delete that config when raw/ is empty.
                    parameters = project_params.load_parameters()
                    if parameters == 0:
                        raise Exception("Failed to load Warp particle export parameters")
                    warptools.export_particles_relion(parameters)

                    logger.info("nextPYP (warptools_export_particles) finished successfully")
                except:
                    logger.error("nextPYP (warptools_export_particles) failed")
                    raise

            elif "warptools_mcore_launch" in os.environ:

                try:
                    del os.environ["warptools_mcore_launch"]

                    # "mcore_refine" selects tomo_mcore_refine or spr_mcore_refine by data mode.
                    parameters = parse_arguments("mcore_refine")

                    if parameters != 0:
                        if warptools.mcore_frame_series(parameters):
                            from pyp.postprocess import warptools_fs

                            warptools_fs.prepare_spa_mcore_refine(parameters)
                        else:
                            warptools.prepare_mcore_refine(parameters)
                        project_params.save_parameters(parameters)
                        slurm.launch_mcore_refine(parameters)

                    logger.info("nextPYP (warptools_mcore_launch) finished successfully")
                except:
                    logger.error("nextPYP (warptools_mcore_launch) failed")
                    raise

            elif "warptools_refine" in os.environ:
                
                try:
                    del os.environ["warptools_refine"]

                    parameters = load_tomo_worker_parameters("mcore_refine")

                    if parameters != 0:
                        if warptools.mcore_frame_series(parameters):
                            from pyp.postprocess import warptools_fs

                            warptools_fs.refinement(parameters)
                        else:
                            warptools.refinement(parameters)
                
                    logger.info("nextPYP (warptools_refine) finished successfully")
                except:
                    logger.error("nextPYP (warptools_refine) failed")
                    raise

            # split
            else:
                try:
                    # initialize
                    if (
                        os.environ.get("PBS_O_WORKDIR")
                        and not "frealign" in os.environ["PBS_O_WORKDIR"]
                    ):
                        os.chdir(os.environ["PBS_O_WORKDIR"])

                    machinefile = "frealign/mpirun.mynodes"
                    if os.environ.get("MYNODES"):
                        shutil.copy(os.environ["MYNODES"], machinefile)
                    elif os.environ.get("PBS_NODEFILE"):
                        shutil.copy(os.environ["PBS_NODEFILE"], machinefile)

                    logger.info(f"Running on directory {os.getcwd()}")

                    parameters = parse_arguments("pre_process")

                    if parameters != 0:

                        # turn off csp mode
                        parameters["csp_no_stacks"] = False

                        if "extract_cls" not in parameters.keys():
                            parameters["extract_cls"] = 0

                        # set particle radius based on bbox size                
                        if parameters.get("micromon_block") == "tomo-particles-eval":
                            if parameters.get("detect_nn3d_rad") > 0:
                                parameters["tomo_spk_rad"] = parameters["tomo_pick_rad"] = parameters["tomo_vir_rad"] =parameters.get("detect_nn3d_rad")
                            elif parameters.get("tomo_spk_rad") == 0:
                                parameters["tomo_spk_rad"] = parameters["tomo_pick_rad"] = parameters["tomo_vir_rad"] = parameters["detect_nn3d_bbox"] * parameters["data_bin"] * parameters["tomo_rec_binning"] * parameters["scope_pixel"]


                        # if using particles from manual picking, we need to populate the metadata manually
                        if parameters.get("data_parent"):
                            parent_parameters = project_params.load_pyp_parameters(project_params.primary_data_parent(parameters.get("data_parent")))
                            if parent_parameters and len(glob.glob("next/*.next")) > 1 and parameters.get("data_mode") == "tomo" and parent_parameters.get("micromon_block") == "tomo-picking" and parameters.get("micromon_block") == "tomo-segmentation-closed" and parameters.get("tomo_pick_method") == "manual":
                                update_metadata_coordinates(parameters=parameters)

                        # set particle picking streategy when doing fulltilt
                        if parameters["data_mode"] == "tomo" and parameters["micromon_block"] == "tomo-fulltilt-eval":
                            next_files = [ f for f in glob.glob(os.path.join("next", "*.next")) if "virion_thresholds.next" not in f ]
                            prompts = np.array([])
                            if os.path.exists('train'):
                                [os.remove(f) for f in glob.glob(os.path.join("train", "*_prompts.npy"))]
                            else:
                                os.makedirs('train',exist_ok=True)
                            for next_file in next_files:
                                coordinates = np.loadtxt(next_file,ndmin=2,dtype='float') / parameters.get('tomo_rec_binning')
                                if coordinates.size > 0:
                                    prompts = coordinates[:,:3]
                                os.remove(next_file)
                                np.save(f'train/{Path(next_file).stem}_prompts.npy',prompts)
                            parameters["tomo_pick_method"] = "pyp-eval"
                            parameters["tomo_spk_rad"] = parameters["tomo_pick_rad"] = parameters["detect_fulltilt_rad"]

                        # easymode picking: propagate particle radius to the generic picking parameters
                        if parameters["data_mode"] == "tomo" and parameters["micromon_block"] == "tomo-easymode-eval":
                            parameters["tomo_spk_rad"] = parameters["tomo_pick_rad"] = parameters["detect_easymode_rad"]

                        # detect2d_* -> detect_* is applied in sync_parameters
                        # (before parameter_force_check) for sp-picking blocks
                        # save configuration
                        project_params.save_parameters(parameters)

                        split(parameters)

                        logger.info("nextPYP (launch) finished successfully")
                except:
                    logger.error("nextPYP (launch) failed")
                    raise
        except:
            if os.path.exists(LOCAL_SCRATCH):
                get_free_space(LOCAL_SCRATCH)
            raise
        finally:
            try:
                # clean up local scratch, if needed
                if KEEP_SCRATCH:
                    logger.info(f"Keeping temporary folder {LOCAL_SCRATCH}")
                elif os.path.exists(LOCAL_SCRATCH):
                    shutil.rmtree(LOCAL_SCRATCH)
                    logger.info("Deleted temporary folder " + LOCAL_SCRATCH)
            except:
                logger.info("Failed to delete temporary folder " + LOCAL_SCRATCH)
                raise

    except:
        type, value, traceback = sys.exc_info()
        sys.__excepthook__(type, value, traceback)
        if Web.exists:
            Web().failed()
        sys.exit(1)
