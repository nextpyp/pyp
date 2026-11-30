import glob
import json
import logging
import math
import os
import re
import shlex
import shutil
import struct
import threading
import time
import tempfile
import numpy as np
from pathlib import Path

from pyp.inout.image import mrc, img2webp
from pyp.inout.image.core import get_image_dimensions
from pyp.inout.metadata import cistem_star_file, frealign_parfile, pyp_metadata
from pyp.inout.metadata.pyp_metadata import (
    LocalMetadata,
    _relion5_centered_coords_angst,
    _relion5_origin_angst_from_cistem,
    _tilt_from_extended,
)
from pyp.analysis import plot
from pyp.analysis.geometry import (
    cistem2_alignment2Relion,
    getRelionMatrix,
    spk2Relion,
    mean_rotation_matrix,
    parse_relion_proj_rows,
    relion_angles_from_matrix,
    relion_rotation_matrix,
    rotation_geodesic_deg,
)
from pyp.postprocess.star_loop import (
    read_star_loop_rows as _read_star_loop_rows,
    scan_star_loop_rows as _scan_star_loop_rows,
)
from pyp.postprocess.tomo_geometry import (
    centered_native_position,
    initial_native_image_positions,
    initial_native_particle_position,
    coordinate_grids_match,
    ctf_at_tomogram_center,
    read_warp_geometry,
    relion_particle_pose,
    warp_coordinate_grid,
    warp_ctf_uv,
)
from pyp.refine.frealign import frealign
from pyp.postprocess import mcore_weights
from pyp.system.db_comm import save_reconstruction_to_website
from pyp.system.logging import logger
from pyp.system import local_run, mpi
from pyp.system import project_params
from pyp.system.utils import get_imod_path, get_gpu_ids
from pyp.utils import symlink_force, symlink_relative
from pyp.utils.mdoc_frames import as_bool

CUDA_CACHE_DISABLE_EXPORT = "export CUDA_CACHE_DISABLE=1; "


def _enable_cuda_cache_disable():
    """Stop the CUDA driver from writing ~/.nv/ComputeCache into the block dir."""
    os.environ["CUDA_CACHE_DISABLE"] = "1"

def _mtools_cli_number(value):
    """Format numeric MTools CLI values (integers without a trailing '.0')."""
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return str(number)


def _mcore_angpix_resample(parameters):
    """Return angpix resampling target; config default 0 means use scope pixel size."""
    value = parameters.get("mcore_species_angpix_resample")
    if value is None or float(value or 0) <= 0:
        value = parameters.get("scope_pixel", 0.7894)
    if float(value or 0) <= 0:
        raise ValueError(
            "Cannot resolve M-core species angpix resampling: "
            "set mcore_species_angpix_resample or scope_pixel"
        )
    return _mtools_cli_number(value)


def get_warptools_path(libs_first=False):
    """Expose Warp/M binaries without shadowing Apptainer/NVIDIA CUDA libraries.

    libs_first puts Warp's lib folder ahead of the container's. Noise2Map, MTools, MCore and
    EstimateWeights need it: they load libtorch, which wants GLIBCXX_3.4.31, and the
    container's LD_LIBRARY_PATH already lists /lib/x86_64-linux-gnu, whose older libstdc++
    the .NET host loads first. Warp's lib folder holds no CUDA driver libraries, so nothing
    from Apptainer's --nv binds is shadowed.
    """
    warptools_path = '/opt/pixi/warp/.pixi/envs/default'
    if libs_first:
        library_path = f"export LD_LIBRARY_PATH={warptools_path}/lib:$LD_LIBRARY_PATH; "
    else:
        library_path = f"export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:{warptools_path}/lib; "
    return (
        f"{CUDA_CACHE_DISABLE_EXPORT}"
        f"export PATH={warptools_path}/bin:$PATH; "
        f"{library_path}"
    )


def _format_warp_gpu_ids(gpu_ids):
    """Format GPU IDs as a space-separated Warp/M device list argument."""
    if gpu_ids in (None, "", "none"):
        return ""
    if isinstance(gpu_ids, (list, tuple)):
        return " ".join(str(item).strip() for item in gpu_ids if str(item).strip())
    if isinstance(gpu_ids, int):
        return str(gpu_ids)
    text = str(gpu_ids).strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    return " ".join(
        part.strip()
        for part in text.replace(",", " ").split()
        if part.strip()
    )


def _warp_device_list_arg(parameters):
    """Format GPU IDs as a space-separated WarpTools --device_list value."""
    return _format_warp_gpu_ids(get_gpu_ids(parameters))


def _warp_perdevice(parameters, task_key=None):
    """Warp --perdevice from the Resources-tab thread count for this job.

    Warp/M jobs use slurm_warp_tasks; split/preprocess jobs use slurm_tasks.
    Particle Stack Extraction uses slurm_warp_perdevice instead; see
    _warp_export_perdevice.
    """
    keys = []
    if task_key:
        keys.append(task_key)
    keys.extend(("slurm_warp_tasks", "slurm_tasks"))
    seen = set()
    for key in keys:
        if key in seen:
            continue
        seen.add(key)
        value = parameters.get(key)
        if value in (None, "", "none"):
            continue
        try:
            return max(1, int(value))
        except (TypeError, ValueError):
            continue
    return 1


def _warp_export_perdevice(parameters):
    """Processes per GPU for Warp/M ts_export_particles.

    Particle Stack Extraction reads Processes per GPU from the Warp/M section
    of the Resources tab. Other callers keep the thread-count fallback.
    """
    from pyp.extract.tomo_extract import is_stack_extract_block

    if not is_stack_extract_block(parameters):
        return _warp_perdevice(parameters, "slurm_warp_tasks")
    value = parameters.get("slurm_warp_perdevice", 1)
    if value in (None, "", "none"):
        return 1
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return 1


def _warp_devicelist_arg(parameters):
    """Format GPU IDs as a space-separated MCore --devicelist value."""
    configured = parameters.get("mcore_resources_devicelist")
    if configured not in (None, "", "none"):
        return _format_warp_gpu_ids(configured)
    return _warp_device_list_arg(parameters)


def _mcore_optional_arg(flag, value):
    """Return an MCore CLI flag only when value is set."""
    if value in (None, "", "none"):
        return ""
    if isinstance(value, (list, tuple)):
        value = " ".join(str(item) for item in value if str(item).strip())
        if not value:
            return ""
    return f" --{flag} {value}"


def _mcore_perdevice_value(parameters):
    """Worker processes per GPU. MCore 2.0 has one --perdevice count."""
    perdevice = parameters.get("mcore_resources_perdevice_refine", 1)
    if perdevice in (None, "", "none"):
        perdevice = 1
    perdevice = int(perdevice)
    if perdevice < 1:
        raise ValueError("MCore processes per GPU must be at least 1")
    for phase in ("preprocess", "postprocess"):
        requested = parameters.get(f"mcore_resources_perdevice_{phase}")
        if requested not in (None, "", "none") and int(requested) != perdevice:
            raise ValueError(
                f"MCore has one --perdevice setting; independent {phase} "
                "process counts are unavailable. Leave that field blank or "
                "use the refinement process count."
            )
    return perdevice


def _mcore_external_provisioner_arg(parameters):
    """Map a saved worker host list onto --external_provisioner.

    MCore 2.0 no longer takes hostname:port lists. A non-empty list means
    workers are provisioned outside this process.
    """
    worker_keys = (
        "mcore_resources_workers_preprocess",
        "mcore_resources_workers_refine",
        "mcore_resources_workers_postprocess",
    )
    if not any(
        _mcore_optional_arg("workers", parameters.get(key))
        for key in worker_keys
    ):
        return ""
    logger.warning(
        "MCore no longer accepts worker host lists; using --external_provisioner"
    )
    return " --external_provisioner"


def _mcore_resource_options(parameters):
    """Resource flags accepted by MCore 2.0."""
    return (
        f" --port {parameters.get('mcore_resources_port', 14300)}"
        f" --devicelist {_warp_devicelist_arg(parameters)}"
        f" --perdevice {_mcore_perdevice_value(parameters)}"
        f"{_mcore_external_provisioner_arg(parameters)}"
    )


def _warptools_output_indicates_cli_failure(output):
    """Return True when Warp/M printed its banner but never started a subcommand."""
    if not output:
        return True
    if "Running command " in output:
        return False
    if (
        "WarpTools - a collection of tools for EM data pre-processing" in output
        and "Version 2.0.0" in output
    ):
        return True
    return False


def _run_warptools_command(command, observer=None):
    output_lines = []

    def _collect_line(line):
        output_lines.append(line)
        if observer is not None:
            observer(line)
        return True

    # this reports the failure itself, since it also catches the crashes Warp/M exits 0 on
    proc = local_run.stream_shell_command(
        command, observer=_collect_line, report_failure=False
    )
    output = "\n".join(output_lines)
    crash_markers = (
        "cuFFT error",
        "terminate called",
        "Aborted (core dumped)",
        "ERROR(S):",
        "Unhandled exception",
        "must be positive",
    )
    if (
        proc.returncode != 0
        or any(marker in output for marker in crash_markers)
        or _warptools_output_indicates_cli_failure(output)
    ):
        # The output is not repeated here. It was streamed into the log as it arrived, so a tail meant
        # the same crash appeared twice - once live and once as a 4000 character line whose newlines the
        # .NET side had escaped, which no reader, human or otherwise, could make sense of.
        reason = "no output" if not output else _describe_warptools_failure(proc.returncode)
        logger.error("Warp/M command failed (%s), see the output above", reason)
        raise RuntimeError(f"Warp/M command failed ({reason})")
    return proc, output


def _describe_warptools_failure(returncode):
    """Warp/M sometimes crashes and exits 0 anyway, so the exit code alone can be misleading."""
    if returncode == 0:
        return "reported an error while exiting cleanly"
    return f"exit {returncode}"

def _population_has_species(population_path):
    """Return True when the population XML lists at least one M species."""
    if not os.path.exists(population_path):
        return False
    import re

    with open(population_path, encoding="utf-8") as handle:
        content = handle.read()

    block_match = re.search(r"<Species>(.*?)</Species>", content, re.DOTALL)
    if not block_match:
        return False

    return bool(re.search(r"\bGUID=", block_match.group(1)))


def _population_has_sources(population_path):
    """Return True when the population XML lists at least one M data source."""
    if not os.path.exists(population_path):
        return False
    import re

    with open(population_path, encoding="utf-8") as handle:
        content = handle.read()

    block_match = re.search(r"<Sources>(.*?)</Sources>", content, re.DOTALL)
    if not block_match:
        return False

    return bool(re.search(r"\bGUID=", block_match.group(1)))

def _noise2map_map_pixel(half1, parameters):
    """Pixel size of the half map, from its header; from the parameters if the header has none."""
    try:
        header = mrc.readHeaderFromFile(half1)
        pixel = float(header["xlen"]) / float(header["mx"])
        if pixel > 0:
            return pixel
    except Exception:
        pass
    # the same pixel frealign reconstructs at
    return (
        float(parameters.get("scope_pixel"))
        * float(parameters.get("data_bin") or 1)
        * float(parameters.get("extract_bin") or 1)
    )


def warptools_noise2map(half1, parameters, tomogram=False):
    """
    Noise2Map training
    Will take all the *half1.rec from mrc folder as list to train and run denoise
    """

    assert os.path.exists(half1), "Cannot proceed without a valid half map"
            
    """
    Noise2Map 2.0.0+844343b6327c7775ae56e82e409e82da715c646d
    Copyright (C) 2025 Noise2Map

    -a, --observation1         Relative path to a folder containing files with the first observation of the objects (e.g. first half-maps).
    -b, --observation2         Relative path to a folder containing files with the second observation of the objects (e.g. second half-maps). Names of the files must match those of the first observation.
    --observation_combined     (Default: ) Relative path to a folder containing maps that combine first and second observations in a way that is more complex than simple averaging. This is especially
                                relevant for raw tomograms. Names of the files must match those of the first observation.
    -h, --half1                Relative path to the first single half-map (use this when you have only one set of half-maps, use --observation1/2 otherwise).
    -f, --half2                Relative path to the second single half-map (use this when you have only one set of half-maps, use --observation1/2 otherwise).
    --3dctf                    Relative path to a folder containing 3D CTFs for tomograms.
    --denoise_separately       (Default: false) If true, both observations will be denoised separately in the end. If false, their average will be denoised.
    --mini_model               (Default: false) Use a really shallow and slim model to avoid overfitting with very little data.
    --start_model              (Default: ) Name of the file with the initial (pre-trained) model.
    --old_model                (Default: ) Name of the folder with the pre-trained model. Leave empty to train a new one.
    --learningrate_start       (Default: 0.0001) Initial learning rate that will be decreased exponentially to reach the final learning rate.
    --learningrate_finish      (Default: 1E-06) Final learning rate, after exponential decrease from the initial rate.
    --window                   (Default: 64) Size of the cubic window used during training and denoising. Should be a multiple of 16. Bigger = needs more memory.
    --dont_flatten_spectrum    (Default: false) Don't flatten the spectrum of the maps beyond 10 Angstrom to sharpen them. Pixel size must be specified for flattening.
    --dont_augment             (Default: false) Don't augment data through random rotations. Only rotations by multiples of 180 degrees will be used.
    --overflatten_factor       (Default: 1) Overflattening (oversharpening) factor in case a flat spectrum isn't enough. 1.0 = flat
    --angpix                   (Default: -1) Pixel size used for spectrum flattening.
    --mask                     (Default: ) Relative path to a common mask for all maps. It can be used for spectrum flattening and map trimming.
    --lowpass                  (Default: -1) Low-pass filter to be applied to denoised maps (in Angstroms).
    --crop_map                 (Default: false) If true, the denoised result will be cropped to only contain the masked area.
    --mask_output              (Default: false) Masks the denoised maps with the supplied mask. Requires keep_dimensions to be enabled.
    --iterations               (Default: 1500) Number of iterations. 600–1200 for SPA half-maps, 10 000+ for raw tomograms.
    --batchsize                (Default: 4) Batch size for model training. Decrease if you run out of memory. The number of iterations will be adjusted automatically. Should be a multiple of the number of
                                GPUs used in training.
    --gpuid_network            (Default: 0) Comma-separated GPU IDs used for network training.
    --gpuid_preprocess         (Default: 1) GPU ID used for data preprocessing. Ideally not the GPU used for training
    --help                     Display this help screen.
    --version                  Display version information.
    """

    output = []
    def obs(line):
        output.append(line)
    
    options = ""

    if tomogram:
        prefix = "tomo_denoise"
        options += " --dont_flatten_spectrum"
    else:
        prefix = "reconstruct_denoise"
        map_pixel = _noise2map_map_pixel(half1, parameters)
        # Noise2Map also uses the pixel size for --lowpass, so it is given even without flattening
        options += f" --angpix {map_pixel}"
        if not parameters.get(f"reconstruct_denoise_flatten_spectrum"):
            options += f" --dont_flatten_spectrum"
        elif map_pixel >= 5.0:
            # Noise2Map flattens beyond 10 A. With Nyquist at 10 A or coarser, the index it computes
            # for the 10 A shell is past the end of the spectrum and it crashes (IndexOutOfRangeException).
            logger.warning(
                f"Map pixel size {map_pixel:.2f} A puts Nyquist at {2 * map_pixel:.1f} A, so the map has nothing "
                "finer than the 10 A where Noise2Map starts flattening the spectrum; flattening is skipped"
            )
            options += f" --dont_flatten_spectrum"
        else:
            options += f" --overflatten_factor {parameters.get(f'reconstruct_denoise_overflatten_factor')}"

    if parameters.get(f"{prefix}_denoise_separately",False):
        options += " --denoise_separately"

    if parameters.get(f"{prefix}_mini_model",False):
        options += " --mini_model"

    if parameters.get(f"{prefix}_start_model",False):
        options += f" --start_model {project_params.resolve_path(parameters[f'{prefix}_start_model'])}"

    if parameters.get(f"{prefix}_old_model",False):
        options += f" --old_model {project_params.resolve_path(parameters[f'{prefix}_old_model'])}"

    if parameters.get(f"{prefix}_learningrate_start",False):
        options += f" --learningrate_start {parameters[f'{prefix}_learningrate_start']}"

    if parameters.get(f"{prefix}_learningrate_finish",False):
        options += f" --learningrate_finish {parameters[f'{prefix}_learningrate_finish']}"

    if parameters.get(f"{prefix}_window",False):
        options += f" --window {parameters[f'{prefix}_window']}"

    if parameters.get(f"{prefix}_dont_augment",False):
        options += " --dont_augment"

    if parameters.get(f"{prefix}_lowpass",False) and parameters.get(f'{prefix}_lowpass') > 0:
        options += f" --lowpass {parameters[f'{prefix}_lowpass']}"

    if parameters.get(f"{prefix}_iterations",False):
        options += f" --iterations {parameters[f'{prefix}_iterations']}"

    if parameters.get(f"{prefix}_batchsize",False):
        options += f" --batchsize {parameters[f'{prefix}_batchsize']}"

    command = f"{get_warptools_path(libs_first=True)}Noise2Map --half1 {half1} --half2 {half1.replace('half1','half2')} {options}"
    # raises when Noise2Map crashes, so the job stops here instead of failing later on a missing map
    _run_warptools_command(command)

    result = f"./denoised/{Path(half1).stem}.mrc"
    if not os.path.exists(result):
        raise RuntimeError(f"Noise2Map finished but did not write {result}")

    # convert to 32 bits for compatibility
    command = f"{get_imod_path()}/bin/newstack -quiet -mode 2 {result} {result}~ && mv {result}~ {result}"
    local_run.run_shell_command(command)
    
    return result


# All WarpTools assets live under warp/ so block roots stay tidy. Relion STARs
# use ../warp/warp_tiltseries/... and M settings default to warp/warp_tiltseries.settings.
# Legacy blocks may still use warpem/ (see WARP_NESTED_NAMES).
WARP_ROOT = Path("warp")
WARP_LEGACY_ROOT = Path("warpem")
WARP_NESTED_NAMES = (WARP_ROOT.name, WARP_LEGACY_ROOT.name)
WARP_EXPORT_SETTINGS = "warp/warp_tiltseries.settings"
WARP_FRAMESERIES_SETTINGS = "warp/warp_frameseries.settings"
WARP_TILTSERIES_DIR = WARP_ROOT / "warp_tiltseries"
WARP_FRAMESERIES_DIR = WARP_ROOT / "warp_frameseries"
WARP_TOMOSTAR_DIR = WARP_ROOT / "tomostar"
WARP_MDOC_DIR = WARP_ROOT / "mdoc"
WARP_MATCHING_DIR = WARP_TILTSERIES_DIR / "matching"
WARP_NATIVE_ALIGNMENTS_DIR = WARP_TILTSERIES_DIR / "alignments"
WARP_PICK_SUFFIX = "native_clean"
WARP_INPUT_PATTERN = "*_native_clean.star"
WARP_INTERNAL_PARTICLES_STAR = Path("relion/matching.star")
WARP_INTERNAL_TOMOGRAMS_STAR = Path("relion/matching_tomograms.star")
# Runtime-only key: restrict native->Warp helpers to a list of tilt-series names.
WARP_IMAGELIST_OVERRIDE = "_warp_imagelist_override"

# Closed-form Warp export (no per-dataset fudge constants). Particle orientations
# come from mean_f(P_f^T · R_f) over cisTEM per-image rows; matching STAR picks are
# the refined 3D positions; Relion origins are zero because Warp crops on those
# positions; coordinates are written as Relion-5 centered Å.


def _warp_import_options(parameters):
    """Gain, flip and EER options shared by every Warp settings file."""
    extra_options = ""
    if parameters.get("gain_fliph"):
        extra_options += " --gain_flip_x"

    if parameters.get("gain_flipv"):
        extra_options += " --gain_flip_y"

    # pyp gain_rotation is # of 90° turns; odd values swap axes (Warp --gain_transpose).
    if abs(int(parameters.get("gain_rotation") or 0)) % 2 == 1:
        extra_options += " --gain_transpose"

    # pyp movie_eer_frames = successive EER frames per virtual frame.
    # Warp --eer_ngroups: negative value specifies frames per virtual frame.
    data_suffix = Path(
        project_params.resolve_data_path(parameters.get("data_path"))
    ).suffix.lower()
    if data_suffix == ".eer":
        eer_frames = int(parameters.get("movie_eer_frames") or 1)
        if eer_frames > 0:
            extra_options += f" --eer_ngroups {-eer_frames}"

    primary_gain = project_params.primary_gain_reference(parameters.get("gain_reference")) or ""
    if primary_gain:
        extra_options += f" --gain_path {shlex.quote(primary_gain)}"
    return extra_options


def _frameseries_exposure_option(parameters, frames=None):
    """WarpTools --exposure value for a frame series.

    pyp ``scope_dose_rate`` is the total dose per movie (e/A^2); pyp's own frame
    alignment divides it by the number of frames. WarpTools takes a positive value as
    the overall exposure and stores it as a negative DosePerAngstromFrame, which M's
    refinement then uses as is (Movie.MPARefinement.cs, GridDoseBfacs =
    -(i + 0.5) * DosePerAngstromFrame * 4), giving growing positive B-factors. With the
    frame count known, pass the dose per frame as a negative value instead, so Warp
    stores the positive per-frame dose.
    """
    dose = parameters.get("scope_dose_rate")
    try:
        total = float(dose)
    except (TypeError, ValueError):
        total = 0.0
    if total <= 0:
        logger.warning(
            "scope_dose_rate is not set (%s): Warp/M get --exposure %s and no real dose weighting",
            dose, dose,
        )
        return f"{dose}"
    if not frames or int(frames) <= 0:
        return f"{dose}"
    # Warp counts the movie's raw frames; the drift rows match them only without grouping
    # or cropping, so the per-frame dose is approximate otherwise
    grouped = {k: parameters.get(k) for k in ("movie_group", "movie_first", "movie_last")}
    if (grouped["movie_group"] not in (None, 1, "1")
            or grouped["movie_first"] not in (None, 0, "0")
            or grouped["movie_last"] not in (None, -1, "-1")):
        logger.warning(
            "Frames are grouped or cropped (%s): the per-frame dose given to Warp/M assumes %d frames",
            grouped, int(frames),
        )
    per_frame = total / int(frames)
    logger.info(
        "Warp frame-series exposure: %g e/A^2 over %d frames = %g e/A^2 per frame",
        total, int(frames), per_frame,
    )
    return f"{-per_frame:.6g}"


def frameseries_settings_command(parameters, folder_data, output, extension,
                                 folder_processing="warp_frameseries", frames=None):
    """WarpTools create_settings for frame series.

    Without ``frames`` the overall exposure per movie is passed (Warp's own motion and
    CTF jobs handle that); with ``frames`` the per-frame dose is passed (needed by M).
    """
    return (
        f"{get_warptools_path()}WarpTools create_settings "
        f"--folder_data {shlex.quote(str(folder_data))} "
        f"--folder_processing {folder_processing} "
        f"--output {output} "
        f"--extension '{extension}' "
        f"--angpix {parameters.get('scope_pixel')} "
        f"{_warp_import_options(parameters)} "
        f"--exposure {_frameseries_exposure_option(parameters, frames)}"
    )


def create_settings(parameters, tomo_dimensions=None):
    
    """
    WarpTools - a collection of tools for EM data pre-processing
    Version 2.0.0
    Showing all available options for command create_settings:
    ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    -o, --output           REQUIRED Path to the new settings file
    --folder_processing    Processing folder location
    --folder_data          REQUIRED Raw data folder location
    --recursive            Recursively search for files in sub-folders (only when processing and raw data locations are different)
    --extension            Import file search term: Use e.g. *.mrc to process all MRC files, or something more specific like FoilHole1_*.mrc
    --angpix               REQUIRED Unbinned pixel size in Angstrom. Alternatively specify the path to an image or MDOC file to read the value from. If a wildcard pattern is specified, the first file will be used
    --bin                  2^x pre-binning factor, applied in Fourier space when loading raw data. 0 = no binning, 1 = 2x2 binning, 2 = 4x4 binning, supports non-integer values
    --bin_angpix           Choose the binning exponent automatically to match this target pixel size in Angstrom
    --gain_path            Path to gain file, relative to import folder
    --defects_path         Path to defects file, relative to import folder
    --gain_flip_x          Flip X axis of the gain image
    --gain_flip_y          Flip Y axis of the gain image
    --gain_transpose       Transpose gain image (i.e. swap X and Y axes)
    --exposure             Default: 1. Overall exposure per Angstrom^2; use negative value to specify exposure/frame instead
    --eer_ngroups          Default: 40. Number of groups to combine raw EER frames into, i.e. number of 'virtual' frames in resulting stack; use negative value to specify the number of frames per virtual frame instead
    --eer_groupexposure    As an alternative to --eer_ngroups, fractionate the frames so that a group will have this exposure in e-/A^2; this overrides --eer_ngroups
    --tomo_dimensions      X, Y, and Z dimensions of the full tomogram in unbinned pixels, separated by 'x', e.g. 4096x4096x1000
    """

    extra_options = _warp_import_options(parameters)
    data_suffix = Path(
        project_params.resolve_data_path(parameters.get("data_path"))
    ).suffix.lower()
    import_extension = f"*{data_suffix}" if data_suffix else "*.tif"
    WARP_ROOT.mkdir(parents=True, exist_ok=True)
    command = frameseries_settings_command(
        parameters,
        folder_data=str(Path(project_params.resolve_data_path(parameters.get('data_path'))).parents[0]),
        output=WARP_FRAMESERIES_SETTINGS,
        extension=import_extension,
    )
    local_run.stream_shell_command(command)
    
    # create tilt series settings file
    dims = (
        tomo_dimensions
        or parameters.get("mcore_warp_tomo_dimensions")
        or "4400x6000x1000"
    )
    command = (
        f"{get_warptools_path()}WarpTools create_settings "
        f"--output {WARP_EXPORT_SETTINGS} "
        f"--folder_processing warp_tiltseries "
        f"--folder_data tomostar "
        f"--extension '*.tomostar' "
        f"--angpix {parameters.get('scope_pixel')} "
        f"{extra_options} "
        f"--exposure {parameters.get('scope_dose_rate')} "
        f"--tomo_dimensions {dims}"
    )
    local_run.stream_shell_command(command)

def fs_motion_and_ctf(parameters):
    
    """
    WarpTools - a collection of tools for EM data pre-processing
    Version 2.0.0
    Showing all available options for command fs_motion_and_ctf:                                                                                                        [23/2032]
    -------------------------------------------------------------------------------------------Data import settings--------------------------------------------------------------
    --settings                REQUIRED Path to Warp's .settings file, typically located in the processing folder. Default file name is 'previous.settings'.
    -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    --m_range_min             Default: 500. Minimum resolution in Angstrom to consider in fit
    --m_range_max             Default: 10. Maximum resolution in Angstrom to consider in fit
    --m_bfac                  Default: -500. Downweight higher spatial frequencies using a B-factor, in Angstrom^2
    --m_grid                  Resolution of the motion model grid in X, Y, and temporal dimensions, separated by 'x': e.g. 5x5x40; empty = auto
    --c_window                Default: 512. Patch size for CTF estimation in binned pixels
    --c_range_min             Default: 30. Minimum resolution in Angstrom to consider in fit
    --c_range_max             Default: 4. Maximum resolution in Angstrom to consider in fit
    --c_defocus_min           Default: 0.5. Minimum defocus value in um to explore during fitting
    --c_defocus_max           Default: 5. Maximum defocus value in um to explore during fitting
    --c_voltage               Default: 300. Acceleration voltage of the microscope in kV
    --c_cs                    Default: 2.7. Spherical aberration of the microscope in mm
    --c_amplitude             Default: 0.07. Amplitude contrast of the sample, usually 0.07-0.10 for cryo
    --c_fit_phase             Fit the phase shift of a phase plate
    --c_use_sum               Use the movie average spectrum instead of the average of individual frames' spectra. Can help in the absence of an energy filter, or when signal is low.
    --c_grid                  Resolution of the defocus model grid in X, Y, and temporal dimensions, separated by 'x': e.g. 5x5x40; empty = auto; Z > 1 is purely experimental
    --out_averages            Export aligned averages
    --out_average_halves      Export aligned averages of odd and even frames separately, e.g. for denoiser training
    --out_thumbnails          Export thumbnails, scaled so that the long edge has this length in pixels
    --out_skip_first          Default: 0. Skip first N frames when exporting averages
    --out_skip_last           Default: 0. Skip last N frames when exporting averages
    --------------------------------------------------------------------------------------------Work distribution----------------------------------------------------------------
    --device_list             Space-separated list of GPU IDs to use for processing. Default: all GPUs in the system
    --perdevice               Default: 1. Number of processes per GPU
    -----------------------------------------------------------------------------------Advanced data import & flow options------------------------------------------------------------------------------------
    --input_data              Overrides the list of input files specified in the .settings file. Accepts a space-separated list of files, wildcard patterns, or .txt files with one file name per line.
    --input_data_recursive    Enables recursive search for files matching the wildcard pattern specified in --input_data. Only applicable when processing and directories are separate. All file names must be unique.
    --input_processing        Specifies an alternative directory containing pre-processed results. Overrides the processing directory in the .settings file.
    --output_processing       Specifies an alternative directory to save processing results. Overrides the processing directory in the .settings file.
    --input_norawdata         Ignore the existence of raw data and look for XML metadata in the processing directory instead.
    --strict                  Ensures that progress report formatting stays the same across all tools.
    ------------------------------------------------------------------------------------Advanced remote work distribution-------------------------------------------------------------------------------------
    --workers                 List of remote workers to be used instead of locally spawned processes. Formatted as hostname:port, separated by spaces
    """

    # Frame Series Motion and CTF Estimation
    command = f"{get_warptools_path()}WarpTools fs_motion_and_ctf --settings {WARP_FRAMESERIES_SETTINGS} --m_grid 1x1x3 --c_grid 2x2x1 --c_range_max 7 --c_defocus_max 8 --c_use_sum --out_averages --out_average_halves"
    command += f" --device_list {_warp_device_list_arg(parameters)}"
    command += f" --perdevice {_warp_perdevice(parameters, 'slurm_tasks')}"
    local_run.stream_shell_command(command)
    
def ts_import(parameters):
    
    """
    WarpTools - a collection of tools for EM data pre-processing
    Version 2.0.0
    Showing all available options for command ts_import:
    -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    --mdocs              REQUIRED Path to the folder containing MDOC files
    --pattern            Default: *.mdoc. File name pattern to search for in the MDOC folder
    --exclude_pattern    Default: . Don't import MDOC files that contain this pattern in their name, e.g. 'unsorted'
    --frameseries        REQUIRED Path to a folder containing frame series processing results and their aligned averages
    --tilt_exposure      REQUIRED Per-tilt exposure in e-/A^2
    --dont_invert        Don't invert tilt angles compared to IMOD's convention (inversion is usually needed to match IMOD's geometric handedness). This will flip the geometric handedness
    --override_axis      Override the tilt axis angle with this value
    --auto_zero          Adjust tilt angles so that the tilt with the highest average intensity becomes the 0-tilt
    --tilt_offset        Subtract this value from all tilt angle values to compensate pre-tilt
    --max_tilt           Default: 90. Exclude all tilts above this (absolute) tilt angle
    --min_intensity      Default: 0. Exclude tilts if their average intensity is below MinIntensity * cos(angle) * 0-tilt intensity; set to 0 to not exclude anything
    --max_mask           Default: 1. Exclude tilts if more than this fraction of their pixels is masked; needs frame series with BoxNet masking results
    --min_ntilts         Default: 1. Only import tilt series that have at least this many tilts after all the other filters have been applied
    -o, --output         REQUIRED Path to a folder where the created .tomostar files will be saved
    --strict             Ensures that progress report formatting stays the same across all tools.
    """

    mdoc_dir = WARP_MDOC_DIR if WARP_MDOC_DIR.is_dir() else Path("mdoc")
    command = (
        f"{get_warptools_path()}WarpTools ts_import "
        f"--mdocs {mdoc_dir} "
        f"--frameseries {WARP_FRAMESERIES_DIR} "
        f"--tilt_exposure {parameters.get('scope_dose_rate')} "
        f"--min_intensity 0.3 --dont_invert "
        f"--output {WARP_TOMOSTAR_DIR}"
    )
    local_run.stream_shell_command(command)


def ts_etomo_patches(parameters):
    
    """
    WarpTools - a collection of tools for EM data pre-processing
    Version 2.0.0
    Showing all available options for command ts_etomo_patches:
    ----------------------------------------------------------------------------Data import settings-----------------------------------------------------------------------------
    --settings                REQUIRED Path to Warp's .settings file, typically located in the processing folder. Default file name is 'previous.settings'.
    -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    --angpix                  Rescale tilt images to this pixel size; normally 10–15 for cryo data; leave out to keep the original pixel size
    --mask                    Apply mask to each image if available; masked areas will be filled with Gaussian noise
    --min_fov                 Default: 0. Disable tilts that contain less than this fraction of the tomogram's field of view due to excessive shifts
    --initial_axis            Override initial tilt axis angle with this value
    --do_axis_search          Fit a new tilt axis angle for the whole dataset
    --patch_size              Default: 500. patch size for patch tracking in Angstroms
    --delete_intermediate     Delete tilt series stacks generated for Etomo
    --thumbnails              Create thumbnails for each tilt image using the same pixel size as the stack; only makes sense without delete_intermediate
    ------------------------------------------------------------------------------Work distribution------------------------------------------------------------------------------
    --device_list             Space-separated list of GPU IDs to use for processing. Default: all GPUs in the system
    --perdevice               Default: 1. Number of processes per GPU
    ---------------------------------------------------------------------Advanced data import & flow options---------------------------------------------------------------------
    --input_data              Overrides the list of input files specified in the .settings file. Accepts a space-separated list of files, wildcard patterns, or .txt files with one file name per line.
    --input_data_recursive    Enables recursive search for files matching the wildcard pattern specified in --input_data. Only applicable when processing and directories are separate. All file names must be unique.
    --input_processing        Specifies an alternative directory containing pre-processed results. Overrides the processing directory in the .settings file.
    --output_processing       Specifies an alternative directory to save processing results. Overrides the processing directory in the .settings file.
    --input_norawdata         Ignore the existence of raw data and look for XML metadata in the processing directory instead.
    --strict                  Ensures that progress report formatting stays the same across all tools.
    ----------------------------------------------------------------------Advanced remote work distribution----------------------------------------------------------------------
    --workers                 List of remote workers to be used instead of locally spawned processes. Formatted as hostname:port, separated by spaces
    """
    
    binned_pixel_size = parameters.get('scope_pixel') * parameters.get('tomo_rec_binning')
    
    # produce single patch size (in A)
    patch_size_in_A = ( parameters.get('tomo_ali_patches_size_x') + parameters.get('tomo_ali_patches_size_y') ) / 2.0 / parameters.get('scope_pixel')
    
    command = f"{get_warptools_path()}WarpTools ts_etomo_patches --settings {WARP_EXPORT_SETTINGS} --angpix {binned_pixel_size} --patch_size {patch_size_in_A} --initial_axis {parameters.get('scope_tilt_axis')}"
    command += f" --device_list {_warp_device_list_arg(parameters)}"
    command += f" --perdevice {_warp_perdevice(parameters, 'slurm_tasks')}"
    local_run.stream_shell_command(command)
    
def ts_defocus_hand(parameters, mode="check"):
    
    """
    WarpTools - a collection of tools for EM data pre-processing
    Version 2.0.0
    Showing all available options for command ts_defocus_hand:
    ----------------------------------------------------------------------------Data import settings-----------------------------------------------------------------------------
    --settings                REQUIRED Path to Warp's .settings file, typically located in the processing folder. Default file name is 'previous.settings'.
    -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    --check                   Only check the defocus handedness, but don't set anything
    --set_auto                Check the defocus handedness and set the determined value for all tilt series
    --set_flip                Set handedness to 'flip' for all tilt series
    --set_noflip              Set handedness to 'no flip' for all tilt series
    --set_switch              Switch whatever handedness value each tilt series has to the opposite value
    ---------------------------------------------------------------------Advanced data import & flow options---------------------------------------------------------------------
    --input_data              Overrides the list of input files specified in the .settings file. Accepts a space-separated list of files, wildcard patterns, or .txt files with one file name per line.
    --input_data_recursive    Enables recursive search for files matching the wildcard pattern specified in --input_data. Only applicable when processing and directories are separate. All file names must be unique.
    --input_processing        Specifies an alternative directory containing pre-processed results. Overrides the processing directory in the .settings file.
    --output_processing       Specifies an alternative directory to save processing results. Overrides the processing directory in the .settings file.
    --input_norawdata         Ignore the existence of raw data and look for XML metadata in the processing directory instead.
    --strict                  Ensures that progress report formatting stays the same across all tools.
    """
    mode_flags = {
        "check": "--check",
        "set_auto": "--set_auto",
        "set_flip": "--set_flip",
        "set_noflip": "--set_noflip",
        "set_switch": "--set_switch",
    }
    flag = mode_flags.get(mode)
    if flag is None:
        raise ValueError(f"Unsupported ts_defocus_hand mode: {mode}")
    settings = WARP_EXPORT_SETTINGS if Path(WARP_EXPORT_SETTINGS).is_file() else str(WARP_ROOT / "warp_tiltseries.settings")
    command = (
        f"{get_warptools_path()}WarpTools ts_defocus_hand "
        f"--settings {settings} {flag}"
    )
    logger.info("Warp ts_defocus_hand (%s): %s", mode, command)
    _run_warptools_command(command)


def _export_ctf_handedness(parameters):
    """One inherited choice for premultiplication and subsequent CTF models."""
    values = [as_bool(parameters[key])
              for key in ("extract_ctf_handedness", "csp_ctf_handedness")
              if parameters.get(key) is not None]
    if len(set(values)) > 1:
        raise ValueError("Conflicting extract_ctf_handedness and csp_ctf_handedness")
    return values[0] if values else False


def _relion_tomo_hand(parameters):
    """Scalar depth sign for the paired native-basis camera P = H W H."""
    return 1.0 if _export_ctf_handedness(parameters) else -1.0


def _maybe_set_warp_defocus_hand_for_export(parameters):
    """Apply the inherited depth hand when generating premultiplied 2D crops.

    Original Warp uses H r and W; RELION uses r and H W H. This flag and
    rlnTomoHand must describe the same choice before images are generated.
    """
    settings = Path(WARP_EXPORT_SETTINGS)
    if not settings.is_file():
        raise FileNotFoundError(
            f"Cannot set Warp defocus handedness: missing {settings}"
        )
    mode = "set_flip" if _relion_tomo_hand(parameters) > 0 else "set_noflip"
    logger.info(
        "Warp defocus hand from extract_ctf_handedness=%s => %s (rlnTomoHand=%+.0f)",
        _export_ctf_handedness(parameters),
        mode,
        _relion_tomo_hand(parameters),
    )
    ts_defocus_hand(parameters, mode=mode)


def _write_tomograms_star_hand(tomograms_star, hand):
    """Set ``rlnTomoHand`` of every row in the ``global`` loop to ``hand``."""
    tomograms_star = Path(tomograms_star)
    columns, _rows = _read_star_loop_rows(tomograms_star, "global")
    if not columns or "rlnTomoHand" not in columns:
        raise ValueError(
            f"{tomograms_star} has no rlnTomoHand column in its global loop"
        )
    hand_at = columns.index("rlnTomoHand")

    def transform(block, cols, tokens):
        if block != "global":
            return tokens
        tokens = list(tokens)
        tokens[hand_at] = f"{float(hand):.6f}"
        return tokens

    _rewrite_star_loop_rows(tomograms_star, transform, blocks=lambda b: b == "global")

def ts_ctf(parameters):
    
    
    """
    WarpTools - a collection of tools for EM data pre-processing
    Version 2.0.0
    Showing all available options for command ts_ctf:
    ----------------------------------------------------------------------------Data import settings-----------------------------------------------------------------------------
    --settings                REQUIRED Path to Warp's .settings file, typically located in the processing folder. Default file name is 'previous.settings'.
    -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    --window                  Default: 512. Patch size for CTF estimation in binned pixels
    --range_low               Default: 30. Lowest (worst) resolution in Angstrom to consider in fit
    --range_high              Default: 4. Highest (best) resolution in Angstrom to consider in fit
    --defocus_min             Default: 0.5. Minimum defocus value in um to explore during fitting (positive = underfocus)
    --defocus_max             Default: 5. Maximum defocus value in um to explore during fitting (positive = underfocus)
    --voltage                 Default: 300. Acceleration voltage of the microscope in kV
    --cs                      Default: 2.7. Spherical aberration of the microscope in mm
    --amplitude               Default: 0.07. Amplitude contrast of the sample, usually 0.07-0.10 for cryo
    --fit_phase               Fit the phase shift of a phase plate
    --auto_hand               Run defocus handedness estimation based on this many tilt series (e.g. 10), then estimate CTF with the correct handedness
    ------------------------------------------------------------------------------Work distribution------------------------------------------------------------------------------
    --device_list             Space-separated list of GPU IDs to use for processing. Default: all GPUs in the system
    --perdevice               Default: 1. Number of processes per GPU
    ---------------------------------------------------------------------Advanced data import & flow options---------------------------------------------------------------------
    --input_data              Overrides the list of input files specified in the .settings file. Accepts a space-separated list of files, wildcard patterns, or .txt files with one file name per line.
    --input_data_recursive    Enables recursive search for files matching the wildcard pattern specified in --input_data. Only applicable when processing and directories are separate. All file names must be unique.
    --input_processing        Specifies an alternative directory containing pre-processed results. Overrides the processing directory in the .settings file.
    --output_processing       Specifies an alternative directory to save processing results. Overrides the processing directory in the .settings file.
    --input_norawdata         Ignore the existence of raw data and look for XML metadata in the processing directory instead.
    --strict                  Ensures that progress report formatting stays the same across all tools.
    ----------------------------------------------------------------------Advanced remote work distribution----------------------------------------------------------------------
    --workers                 List of remote workers to be used instead of locally spawned processes. Formatted as hostname:port, separated by spaces
    """
    command = f"{get_warptools_path()}WarpTools ts_ctf --settings {WARP_EXPORT_SETTINGS} --range_high {parameters.get('ctf_max_res')} --defocus_max {parameters.get('ctf_max_def')/10000}"
    command += f" --device_list {_warp_device_list_arg(parameters)}"
    command += f" --perdevice {_warp_perdevice(parameters, 'slurm_tasks')}"

    local_run.stream_shell_command(command)
    
def ts_reconstruct(parameters, angpix=10, input_data=None, settings=None, checked=False, dont_invert=False):
    """
    WarpTools - a collection of tools for EM data pre-processing
    Version 2.0.0
    Showing all available options for command ts_reconstruct:
    ----------------------------------------------------------------------------Data import settings-----------------------------------------------------------------------------
    --settings                REQUIRED Path to Warp's .settings file, typically located in the processing folder. Default file name is 'previous.settings'.
    -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    --angpix                  REQUIRED Pixel size of the reconstructed tomograms in Angstrom
    --halfmap_frames          Also produce two half-tomograms, each reconstructed from half of the frames (requires running align_frameseries with --average_halves previously)
    --halfmap_tilts           Also produce two half-tomograms, each reconstructed from half of the tilts (doesn't work quite as well as --halfmap_frames)
    --deconv                  Also produce a deconvolved version; all half-tomograms, if requested, will also be deconvolved
    --deconv_strength         Default: 1. Strength of the deconvolution filter, if requested
    --deconv_falloff          Default: 1. Fall-off of the deconvolution filter, if requested
    --deconv_highpass         Default: 300. High-pass value (in Angstrom) of the deconvolution filter, if requested
    --keep_full_voxels        Mask out voxels that aren't contained in some of the tilt images (due to excessive sample shifts); don't use if you intend to run template matching
    --dont_invert             Don't invert the contrast; contrast inversion is needed for template matching on cryo data, i.e. when the density is dark in original images
    --dont_normalize          Don't normalize the tilt images
    --dont_mask               Don't apply a mask to each tilt image if available; otherwise, masked areas will be filled with Gaussian noise
    --dont_overwrite          Don't overwrite existing tomograms in output directory
    --subvolume_size          Default: 64. Reconstruction is performed locally using sub-volumes of this size in pixel
    --subvolume_padding       Default: 3. Padding factor for the reconstruction sub-volumes (helps with aliasing effects at sub-volume borders)
    ------------------------------------------------------------------------------Work distribution------------------------------------------------------------------------------
    --device_list             Space-separated list of GPU IDs to use for processing. Default: all GPUs in the system
    --perdevice               Default: 1. Number of processes per GPU
    ---------------------------------------------------------------------Advanced data import & flow options---------------------------------------------------------------------
    --input_data              Overrides the list of input files specified in the .settings file. Accepts a space-separated list of files, wildcard patterns, or .txt files with one file name per line.
    --input_data_recursive    Enables recursive search for files matching the wildcard pattern specified in --input_data. Only applicable when processing and directories are separate. All file names must be unique.
    --input_processing        Specifies an alternative directory containing pre-processed results. Overrides the processing directory in the .settings file.
    --output_processing       Specifies an alternative directory to save processing results. Overrides the processing directory in the .settings file.
    --input_norawdata         Ignore the existence of raw data and look for XML metadata in the processing directory instead.
    --strict                  Ensures that progress report formatting stays the same across all tools.
    ----------------------------------------------------------------------Advanced remote work distribution----------------------------------------------------------------------
    --workers                 List of remote workers to be used instead of locally spawned processes. Formatted as hostname:port, separated by spaces
    """
    
    command = (
        f"{get_warptools_path()}WarpTools ts_reconstruct"
        f" --settings {settings or WARP_EXPORT_SETTINGS} --angpix {float(angpix):g}"
    )
    if input_data:
        command += f" --input_data {shlex.quote(str(input_data))}"
    if dont_invert:
        command += " --dont_invert"
    command += f" --device_list {_warp_device_list_arg(parameters)}"
    command += f" --perdevice {_warp_perdevice(parameters, 'slurm_tasks')}"
    if checked:
        _run_warptools_command(command)
    else:
        local_run.stream_shell_command(command)

# optional
def ts_import_alignments(parameters):
    
    """
    WarpTools - a collection of tools for EM data pre-processing
    Version 2.0.0
    Showing all available options for command ts_import_alignments:
    ----------------------------------------------------------------------------Data import settings-----------------------------------------------------------------------------
    --settings                REQUIRED Path to Warp's .settings file, typically located in the processing folder. Default file name is 'previous.settings'.
    -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    --alignments              REQUIRED Path to a folder containing one sub-folder per tilt series with alignment results from IMOD or AreTomo
    --alignment_angpix        REQUIRED Pixel size (in Angstrom) of the images used to create the alignments (used to convert the alignment shifts from pixels to Angstrom)
    --min_fov                 Default: 0. Disable tilts that contain less than this fraction of the tomogram's field of view due to excessive shifts
    ---------------------------------------------------------------------Advanced data import & flow options---------------------------------------------------------------------
    --input_data              Overrides the list of input files specified in the .settings file. Accepts a space-separated list of files, wildcard patterns, or .txt files with one file name per line.
    --input_data_recursive    Enables recursive search for files matching the wildcard pattern specified in --input_data. Only applicable when processing and directories are separate. All file names must be unique.
    --input_processing        Specifies an alternative directory containing pre-processed results. Overrides the processing directory in the .settings file.
    --output_processing       Specifies an alternative directory to save processing results. Overrides the processing directory in the .settings file.
    --input_norawdata         Ignore the existence of raw data and look for XML metadata in the processing directory instead.
    --strict                  Ensures that progress report formatting stays the same across all tools.
    """
    
    command = f"{get_warptools_path()}WarpTools ts_import_alignments --settings {WARP_EXPORT_SETTINGS} --alignments {WARP_TILTSERIES_DIR}/tiltstack/TS_1 --alignment_angpix {parameters.get('tomo_ali_binning')}"
    local_run.stream_shell_command(command)


# Particle picking

def ts_template_match(parameters, options=None, settings=None, checked=False):
    
    """    
    WarpTools - a collection of tools for EM data pre-processing
    Version 2.0.0
    Showing all available options for command ts_template_match:
    ----------------------------------------------------------------------------Data import settings-----------------------------------------------------------------------------
    --settings                REQUIRED Path to Warp's .settings file, typically located in the processing folder. Default file name is 'previous.settings'.
    -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    --tomo_angpix             REQUIRED Pixel size of the reconstructed tomograms in Angstrom
    --template_path           Path to the template file
    --template_emdb           Instead of providing a local map, download the EMDB entry with this ID and use its main map
    --template_angpix         Pixel size of the template; leave empty to use value from map header
    --template_diameter       REQUIRED Template diameter in Angstrom
    --template_flip           Mirror the template along the X axis to flip the handedness; '_flipx' will be added to the template's name
    --symmetry                Default: C1. Symmetry of the template, e.g. C1, D7, O
    --subdivisions            Default: 3. Number of subdivisions defining the angular search step: 2 = 15° step, 3 = 7.5°, 4 = 3.75° and so on
    --tilt_range              Limit the range of angles between the reference's Z axis and the tomogram's XY plane to plus/minus this value, in °; useful for matching filamentslying flat in the XY plane
    --batch_angles            Default: 32. How many orientations to evaluate at once; memory consumption scales linearly with this; higher than 32 probably won't lead to speed-ups
    --peak_distance           Minimum distance (in Angstrom) between peaks; leave empty to use template diameter
    --npeaks                  Default: 2000. Maximum number of peak positions to save
    --dont_normalize          Don't set score distribution to median = 0, stddev = 1
    --whiten                  Perform spectral whitening to give higher-resolution information more weight; this can help when the alignments are already good and you need moreselective matching
    --lowpass                 Default: 1. Gaussian low-pass filter to be applied to template and tomogram, in fractions of Nyquist; 1.0 = no low-pass, <1.0 = low-pass
    --lowpass_sigma           Default: 0.1. Sigma (i.e. fall-off) of the Gaussian low-pass filter, in fractions of Nyquist; larger value = slower fall-off
    --max_missing_tilts       Default: 2. Dismiss positions not covered by at least this many tilts; set to -1 to disable position culling
    --reuse_results           Reuse correlation volumes from a previous run if available, only extract peak positions
    --check_hand              Default: 0. Also try a flipped version of the template on this many tomograms to see what geometric hand they have
    --subvolume_size          Default: 192. Matching is performed locally using sub-volumes of this size in pixel
    --override_suffix         Override the default STAR file suffix derived from the template name; must include the leading underscore if you want to have it
    ------------------------------------------------------------------------------Work distribution------------------------------------------------------------------------------
    --device_list             Space-separated list of GPU IDs to use for processing. Default: all GPUs in the system
    --perdevice               Default: 1. Number of processes per GPU
    ---------------------------------------------------------------------Advanced data import & flow options---------------------------------------------------------------------
    --input_data              Overrides the list of input files specified in the .settings file. Accepts a space-separated list of files, wildcard patterns, or .txt files with one file name per line.
    --input_data_recursive    Enables recursive search for files matching the wildcard pattern specified in --input_data. Only applicable when processing and directories are separate. All file names must be unique.
    --input_processing        Specifies an alternative directory containing pre-processed results. Overrides the processing directory in the .settings file.
    --output_processing       Specifies an alternative directory to save processing results. Overrides the processing directory in the .settings file.
    --input_norawdata         Ignore the existence of raw data and look for XML metadata in the processing directory instead.
    --strict                  Ensures that progress report formatting stays the same across all tools.
    ----------------------------------------------------------------------Advanced remote work distribution----------------------------------------------------------------------
    --workers                 List of remote workers to be used instead of locally spawned processes. Formatted as hostname:port, separated by spaces
    """
    
    if options is None:
        # EMPIAR-10491 tutorial defaults (apoferritin, EMD-15854)
        options = ("--tomo_angpix 10 --subdivisions 3 --template_emdb 15854"
                   " --template_diameter 130 --symmetry O --whiten --check_hand 2")
    command = (
        f"{get_warptools_path()}WarpTools ts_template_match"
        f" --settings {settings or WARP_EXPORT_SETTINGS} {options}"
    )
    command += f" --device_list {_warp_device_list_arg(parameters)}"
    command += f" --perdevice {_warp_perdevice(parameters, 'slurm_tasks')}"
    if checked:
        _run_warptools_command(command)
    else:
        local_run.stream_shell_command(command)

def threshold_picks(parameters):
    
    """
    WarpTools - a collection of tools for EM data pre-processing
    Version 2.0.0
    Showing all available options for command threshold_picks:
    ----------------------------------------------------------------------------Data import settings-----------------------------------------------------------------------------
    --settings                REQUIRED Path to Warp's .settings file, typically located in the processing folder. Default file name is 'previous.settings'.
    -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    --in_suffix               REQUIRED Suffix for the names of the input STAR files (file names will be assumed to match {item name}_{--in_suffix}.star pattern)
    --out_suffix              REQUIRED Suffix for the names of the output STAR files (file names will be {item name}_{--in_suffix}_{--outsuffix}.star)
    --out_combined            Path to a single STAR file into which all results will be combined; internal paths will be made relative to this location
    --minimum                 Remove all particles below this threshold
    --maximum                 Remove all particles above this threshold
    --top_series              Keep this many top-scoring series
    --top_picks               Keep this many top-scoring particles for each series
    ---------------------------------------------------------------------Advanced data import & flow options---------------------------------------------------------------------
    --input_data              Overrides the list of input files specified in the .settings file. Accepts a space-separated list of files, wildcard patterns, or .txt files with one file name per line.
    --input_data_recursive    Enables recursive search for files matching the wildcard pattern specified in --input_data. Only applicable when processing and directories are separate. All file names must be unique.
    --input_processing        Specifies an alternative directory containing pre-processed results. Overrides the processing directory in the .settings file.
    --output_processing       Specifies an alternative directory to save processing results. Overrides the processing directory in the .settings file.
    --input_norawdata         Ignore the existence of raw data and look for XML metadata in the processing directory instead.
    --strict                  Ensures that progress report formatting stays the same across all tools.
    """
    
    command = f"{get_warptools_path()}WarpTools threshold_picks --settings {WARP_EXPORT_SETTINGS} --in_suffix 15854 --out_suffix clean --minimum 3"
    local_run.stream_shell_command(command)

def _load_native_pick_rows(parameters, micrograph):
    """Load selected native particle coordinates for one tilt series.

    Coordinates are absolute voxels in the native tomogram (not normalized).
    Corner-based boxes (Xsize/Ysize/Zsize) are converted to centers.
    """
    pkl_path = Path(f"pkl/{micrograph}.pkl")
    if not pkl_path.exists():
        found = project_params.find_in_data_ancestors(
            parameters.get("data_parent"), "pkl", f"{micrograph}.pkl"
        )
        if found:
            pkl_path = Path(found)
    if not pkl_path.exists():
        return []

    meta = LocalMetadata(str(pkl_path), is_spr=False)
    if "box" not in meta.data:
        from pyp.extract.tomo_extract import _load_series_coordinates, is_stack_extract_block

        if is_stack_extract_block(parameters):
            coords = _load_series_coordinates(micrograph, parameters, meta.data)
            if coords is not None:
                return [dict(x=x, y=y, z=z, rot=0.0, tilt=90.0, psi=0.0, score=1.0)
                        for x, y, z in coords]
        meta.loadFiles(write=False)
    if "box" not in meta.data:
        return []

    box = meta.data["box"]
    selected = box
    if "inside" in box.columns:
        selected = selected[selected["inside"] >= 1]
    if "selection" in box.columns:
        selected = selected[selected["selection"] >= 0]
    if selected.empty:
        return []

    rows = []
    for _, row in selected.iterrows():
        # Prefer corner+size -> center when present; otherwise treat x/y/z as centers.
        if "Xsize" in selected.columns:
            cx = float(row["x"]) + float(row["Xsize"]) / 2
            cy = float(row["y"]) + float(row["Ysize"]) / 2
            cz = float(row.get("z", 0)) + float(row.get("Zsize", 0)) / 2
        else:
            cx = float(row["x"])
            cy = float(row["y"])
            cz = float(row.get("z", 0))
        score = row.get("score", row.get("ccc", 1.0))
        rows.append(
            {
                "x": cx,
                "y": cy,
                "z": cz,
                "rot": 0.0,
                "tilt": 90.0,
                "psi": 0.0,
                "score": float(score) if score is not None else 1.0,
            }
        )
    return rows


def _write_warp_matching_star(path, coords, tomostar_name):
    """Write a Warp template-matching-style STAR file for ts_export_particles."""
    lines = [
        "",
        "data_",
        "",
        "loop_",
        "_rlnCoordinateX #1",
        "_rlnCoordinateY #2",
        "_rlnCoordinateZ #3",
        "_rlnAngleRot #4",
        "_rlnAngleTilt #5",
        "_rlnAnglePsi #6",
        "_rlnMicrographName #7",
        "_rlnAutopickFigureOfMerit #8",
    ]
    for coord in coords:
        lines.append(
            f"  {coord['x']:.8g}  {coord['y']:.8g}  {coord['z']:.8g}  "
            f"{coord['rot']:.8g}  {coord['tilt']:.8g}  {coord['psi']:.8g}  "
            f"{tomostar_name}  {coord['score']:.8g}"
        )
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def extract_particle_export_method(parameters):
    """Return particle export method from extract tab (with legacy warp_export fallback)."""
    return parameters.get(
        "extract_particle_export",
        parameters.get("warp_export_particle_export", "native"),
    )

def save_native_relion_stacks(parameters):
    """Whether CSP should write particle stacks under relion/.

    When Warp export is selected, Relion stacks and STAR files come from
    ts_export_particles instead; native CSP reconstruction still runs.
    """
    if extract_particle_export_method(parameters) == "warp":
        return False
    return bool(parameters.get("extract_stacks"))


def export_native_relion_metadata(parameters):
    """Whether CSP should export native Relion STAR metadata after reconstruction.

    Web refinement blocks hide reconstruct.export_enable; Particle Extraction and
    Particle Stack Extraction write Relion STAR instead. This flag remains for
    CLI ``csp -export_enable`` and saved legacy args.
    """
    if extract_particle_export_method(parameters) == "warp":
        return False
    return bool(parameters.get("reconstruct_export_enable"))




def _warp_export_particle_radius(parameters):
    """Particle radius (Å) used when Warp export has no explicit diameter.

    Particle Stack Extraction does not use this. Callers without the Particle
    extraction diameter fall back to the Sample radius, then the picking radius.
    """
    for key in ("particle_rad", "tomo_pick_rad", "tomo_spk_rad", "tomo_vir_rad"):
        value = parameters.get(key)
        if value not in (None, "", 0, "0"):
            return float(value)
    raise ValueError(
        "Particle radius is required for Warp particle export "
        "(particle_rad, tomo_pick_rad, or tomo_spk_rad)"
    )


def _configured_extract_particle_diameter(parameters):
    """Particle diameter (Å) from the Particle extraction tab, or None if unset."""
    value = parameters.get("extract_particle_diameter")
    if value in (None, "", 0, "0"):
        return None
    try:
        diameter = float(value)
    except (TypeError, ValueError):
        return None
    if diameter <= 0:
        return None
    return diameter


def _warp_export_diameter(parameters):
    """Particle diameter (Å) for Warp/M ts_export_particles --diameter.

    Particle Stack Extraction requires the Particle extraction tab value.
    Other Warp export callers still derive a diameter from the particle radius.
    """
    configured = _configured_extract_particle_diameter(parameters)
    if configured is not None:
        return configured
    from pyp.extract.tomo_extract import is_stack_extract_block

    if is_stack_extract_block(parameters):
        raise ValueError(
            "Particle diameter (Å) is required on the Particle extraction tab "
            "for Warp/M particle export"
        )
    return 2 * _warp_export_particle_radius(parameters)


def _warp_export_output_angpix(parameters):
    """Export pixel size (Å) for Warp ts_export_particles.

    Same convention as native extraction: scope_pixel * data_bin * extract_bin.
    """
    pixel = float(parameters.get("scope_pixel") or 0)
    if pixel <= 0:
        raise ValueError("scope_pixel is required for Warp particle export")
    data_bin = float(parameters.get("data_bin") or 1)
    extract_bin = float(parameters.get("extract_bin") or 1)
    if data_bin <= 0:
        data_bin = 1
    if extract_bin <= 0:
        extract_bin = 1
    if _movie_data_extension(parameters) == ".eer":
        return _native_alignment_angpix(parameters) * extract_bin
    return pixel * data_bin * extract_bin


def _replace_export_path(src, dst):
    dst = Path(dst)
    src = Path(src)
    if not src.is_file():
        raise FileNotFoundError(f"Expected Warp export file missing: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    src.rename(dst)
    return dst


def _rewrite_relion_star_warp_paths(star_path):
    """Point Relion ImageNames at warp/warp_tiltseries when stacks live there.

    Warp ``--relative_output_paths`` may emit legacy ``../warp_tiltseries/...``
    even when ProcessingFolder is nested under ``warp/``. Rewrite to the nested
    form when that tree exists (and leave legacy flat paths alone otherwise).
    """
    star_path = Path(star_path)
    if not star_path.is_file():
        return
    nested = WARP_TILTSERIES_DIR / "particleseries"
    if not nested.exists():
        return
    content = star_path.read_text(encoding="utf-8")
    updated = content.replace(
        "../warp_tiltseries/",
        f"../{WARP_ROOT.name}/warp_tiltseries/",
    )
    # Also migrate previous nested name (warpem/) to warp/
    updated = updated.replace(
        "../warpem/warp_tiltseries/",
        f"../{WARP_ROOT.name}/warp_tiltseries/",
    )
    if updated == content:
        return
    updated = updated.replace(
        f"../{WARP_ROOT.name}/{WARP_ROOT.name}/warp_tiltseries/",
        f"../{WARP_ROOT.name}/warp_tiltseries/",
    )
    star_path.write_text(updated, encoding="utf-8")
    logger.info(
        "Rewrote Warp particle paths in %s to use %s/warp_tiltseries/",
        star_path,
        WARP_ROOT.name,
    )


def _rewrite_star_loop_rows(star_path, transform, blocks=None):
    """Rewrite the data rows of STAR loops in place, preserving everything else.

    ``transform(block, columns, tokens)`` receives the block name, the loop's
    column names (without the leading underscore) and the row split on
    whitespace, and returns the replacement tokens, or None to drop the row.
    ``blocks`` optionally limits the rewrite to a predicate over block names.
    """
    star_path = Path(star_path)
    lines = star_path.read_text(encoding="utf-8").splitlines()

    dropped = set()
    for index, block, columns, tokens in _scan_star_loop_rows(lines):
        if blocks is not None and not blocks(block):
            continue
        result = transform(block, columns, tokens)
        if result is None:
            dropped.add(index)
        else:
            lines[index] = "  ".join(result)

    output = [line for index, line in enumerate(lines) if index not in dropped]
    star_path.write_text("\n".join(output) + "\n", encoding="utf-8")


def _star_column_index(columns, name, star_path):
    try:
        return columns.index(name)
    except ValueError:
        raise ValueError(
            f"{star_path} has no _{name} column, which is needed to write refined "
            f"poses; the loop only has: {', '.join(columns)}"
        )


def _series_from_tomo_name(name):
    """Strip the .tomostar suffix Warp puts on rlnTomoName."""
    return name[: -len(".tomostar")] if name.endswith(".tomostar") else name


def _lookup_refined_particle(refined, series, pind, star_path):
    """Return the parfile record for one box index, or None if it was not refined."""
    if series not in refined:
        raise KeyError(
            f"Tilt series {series} appears in {star_path} but has no alignments "
            f"in the parfile (available: {', '.join(sorted(refined))})"
        )
    particle = refined[series].get(pind)
    if particle is None:
        # Box index may be a float key from the extended cistem file.
        particle = refined[series].get(float(pind))
    return particle



# Maximum mean geodesic spread (degrees) of P_f^T R_f across a particle's visible
# tilts before falling back to the cisTEM 3D pose. A consistent frame is << 1 deg; a wrong
# projection convention is tens of degrees.
WARP_ORIENTATION_SPREAD_FAIL_DEG = 5.0


def _parse_star_matrix3(proj_x, proj_y, proj_z):
    return parse_relion_proj_rows(proj_x, proj_y, proj_z)


def _tomogram_proj_matrices(tomograms_star, series):
    """List of 3x3 P_f for one tilt series from the exported tomograms STAR."""
    tomograms_star = Path(tomograms_star)
    block = f"{series}.tomostar"
    columns, rows = _read_star_loop_rows(tomograms_star, block)
    if not columns:
        columns, rows = _read_star_loop_rows(tomograms_star, series)
    if not columns:
        return []
    ix = _star_column_index(columns, "rlnTomoProjX", tomograms_star)
    iy = _star_column_index(columns, "rlnTomoProjY", tomograms_star)
    iz = _star_column_index(columns, "rlnTomoProjZ", tomograms_star)
    return [
        _parse_star_matrix3(tokens[ix], tokens[iy], tokens[iz]) for tokens in rows
    ]


def _global_tomo_sizes(tomograms_star):
    """{series: (size_x, size_y, size_z, tilt_angpix, hand)} from data_global."""
    columns, rows = _read_star_loop_rows(tomograms_star, "global")
    result = {}
    if not columns:
        return result
    name_at = _star_column_index(columns, "rlnTomoName", tomograms_star)
    for tokens in rows:
        series = _series_from_tomo_name(tokens[name_at])
        result[series] = (
            float(tokens[_star_column_index(columns, "rlnTomoSizeX", tomograms_star)]),
            float(tokens[_star_column_index(columns, "rlnTomoSizeY", tomograms_star)]),
            float(tokens[_star_column_index(columns, "rlnTomoSizeZ", tomograms_star)]),
            float(
                tokens[
                    _star_column_index(
                        columns, "rlnTomoTiltSeriesPixelSize", tomograms_star
                    )
                ]
            ),
            float(tokens[_star_column_index(columns, "rlnTomoHand", tomograms_star)]),
        )
    return result


def _match_tilt_index_by_angle(query_deg, angles, used=None, tol=0.51):
    best = None
    for index, angle in enumerate(angles):
        if used is not None and index in used:
            continue
        delta = abs(((float(angle) - float(query_deg) + 180.0) % 360.0) - 180.0)
        if best is None or delta < best[0]:
            best = (delta, index)
    if best is None or best[0] > tol:
        return None
    if used is not None:
        used.add(best[1])
    return best[1]


def _warp_xml_tilt_angles(series):
    import xml.etree.ElementTree as ET

    xml_path = WARP_TILTSERIES_DIR / f"{series}.xml"
    if not xml_path.is_file():
        return []
    node = ET.parse(xml_path).getroot().find("Angles")
    if node is None or not node.text:
        return []
    return [float(x) for x in node.text.split()]


def _refined_position_pick_voxels(particle, binning, pick_angpix, include_shifts=True,
                                 initial_bin=None):
    """Refined 3D position in reconstructed-tomogram (pick) voxels.

    With initial_bin, decode the initial producer's recentering in native
    pixels. Otherwise use extended-parfile ``x_position_3d - shift / pixel``: cisTEM's shift
    is the translation that centres the particle, so the particle itself sits on
    the opposite side of the stored position (the same convention pyp applies in
    ``analysis/scores.py`` and that Relion's ``OriginAngst = +shift`` encodes).
    Prefer :func:`_backproject_particle_positions`, which is derived from the
    per-image crop positions and does not depend on how a given pyp block stored
    the 3D position/shift pair.
    """
    if include_shifts and initial_bin is not None:
        return tuple(initial_native_particle_position(
            (particle.x_position_3d, particle.y_position_3d, particle.z_position_3d),
            (particle.shift_x, particle.shift_y, particle.shift_z), initial_bin,
        ) / binning)
    x = float(particle.x_position_3d) / binning
    y = float(particle.y_position_3d) / binning
    z = float(particle.z_position_3d) / binning
    if include_shifts:
        x -= float(particle.shift_x) / pick_angpix
        y -= float(particle.shift_y) / pick_angpix
        z -= float(particle.shift_z) / pick_angpix
    return x, y, z


def _native_ali_tlt_arrays(meta):
    """``(ali[N, 6], tlt[N])`` float arrays from native pickle metadata."""
    ali = meta.data["ali"]
    tlt = meta.data["tlt"]
    if hasattr(ali, "columns"):
        ali_cols = ["m00", "m01", "m02", "m03", "dx", "dy"]
        if all(col in ali.columns for col in ali_cols):
            ali = ali[ali_cols].to_numpy()
        else:
            ali = ali.to_numpy()
    elif hasattr(ali, "to_numpy"):
        ali = ali.to_numpy()
    if hasattr(tlt, "columns") and "tilt_angle" in tlt.columns:
        tlt = tlt["tilt_angle"].to_numpy()
    elif hasattr(tlt, "to_numpy"):
        tlt = tlt.to_numpy()
    ali = np.asarray(ali, dtype=float)
    if ali.ndim == 1:
        ali = ali.reshape(1, -1)
    tlt = np.asarray(tlt, dtype=float).reshape(-1)
    return ali, tlt


def _native_scan_order(meta, count):
    """Acquisition index (cisTEM TIND) of each angle-ordered tilt image."""
    order = meta.data.get("order") if hasattr(meta.data, "get") else None
    if order is None:
        return np.arange(count, dtype=int)
    order = np.asarray(order.to_numpy() if hasattr(order, "to_numpy") else order)
    return order.reshape(-1)[:count].astype(int)


def _mrc_header_dims(path):
    """``(nx, ny, nz)`` of an MRC file from its header."""
    with open(path, "rb") as handle:
        nx, ny, nz = np.frombuffer(handle.read(12), dtype="<i4", count=3)
    return int(nx), int(ny), int(nz)


def _native_image_size(parameters, micrograph, meta):
    """Raw tilt-image ``(nx, ny)`` the cisTEM per-image positions refer to."""
    image = meta.data.get("image") if hasattr(meta.data, "get") else None
    if image is not None:
        try:
            if hasattr(image, "at"):
                return int(image.at[0, "x"]), int(image.at[0, "y"])
            values = np.asarray(image).reshape(-1)
            return int(values[0]), int(values[1])
        except Exception:  # pragma: no cover - fall through to the header
            pass
    mrc_path = _find_native_sidecar_file(parameters, micrograph, "mrc", subdirs=("mrc",))
    if mrc_path is None:
        return None
    nx, ny, _nz = _mrc_header_dims(mrc_path)
    return nx, ny


def _backproject_particle_positions(parameters, micrograph, images, meta=None):
    """Refined 3D particle positions from the per-image cisTEM rows.

    Inverts, by least squares, the exact model pyp used to place each crop
    (``tomo_extract_coordinates``)::

        [u, v] = T_f^-1 · [(X - cX) cos t_f + (Z - cZ) sin t_f, Y - cY] + s_f + image_centre

    where ``T_f, s_f`` is the IMOD ``.xf`` of tilt ``f``, ``t_f`` its angle and
    ``c*`` the centre of the reconstructed tomogram in unbinned pixels. Each crop
    position is first moved by ``+(X_SHIFT, Y_SHIFT) / pixel``: cisTEM's shift
    is the translation ``reconstruct3d`` applies to the image to centre the
    particle, so the particle sits at ``+shift`` from the crop centre (the same
    reading as pyp's ``x_position_3d - shift`` in ``analysis/scores.py``). The
    result is the position the native map was actually built around,
    independent of how the block stored ``x_position_3d`` versus ``PSHIFT``
    (refinement blocks keep the crop centre plus a shift, imported-parfile blocks
    store an already-recentred point).

    Returns ``{pind: (x, y, z, rms_px)}`` in unbinned tomogram pixels, the same
    frame as ``Particle.x_position_3d``. Particles with fewer than two usable
    rows are omitted.
    """
    if images is None:
        return {}
    if meta is None:
        meta = _load_native_tilt_series_metadata(parameters, micrograph)
    if "tomo" not in meta.data:
        return {}
    image_size = _native_image_size(parameters, micrograph, meta)
    if image_size is None:
        return {}

    pixel = _native_alignment_angpix(parameters)
    if pixel <= 0:
        raise ValueError("scope_pixel is required to back-project particle positions")
    binning = _native_pick_binning(parameters)

    ali, tlt = _native_ali_tlt_arrays(meta)
    count = min(len(ali), len(tlt))
    order = _native_scan_order(meta, count)
    frame_of_tind = {int(tind): index for index, tind in enumerate(order)}

    tomo = np.asarray(meta.data["tomo"]).reshape(-1)[:3].astype(float) * binning
    c_x, c_y, c_z = tomo / 2.0
    half_nx, half_ny = image_size[0] / 2.0, image_size[1] / 2.0

    inverse = np.zeros((count, 6))
    for index in range(count):
        m = np.array([[ali[index, 0], ali[index, 1]], [ali[index, 2], ali[index, 3]]])
        m_inv = np.linalg.inv(m)
        shift = -m_inv @ np.array([ali[index, 4], ali[index, 5]])
        inverse[index] = [m_inv[0, 0], m_inv[0, 1], m_inv[1, 0], m_inv[1, 1], *shift]

    data = images.get_data()
    pind_c = images.get_index_of_column(cistem_star_file.PIND)
    tind_c = images.get_index_of_column(cistem_star_file.TIND)
    x_c = images.get_index_of_column(cistem_star_file.ORIGINAL_X_POSITION)
    y_c = images.get_index_of_column(cistem_star_file.ORIGINAL_Y_POSITION)
    sx_c = images.get_index_of_column(cistem_star_file.X_SHIFT)
    sy_c = images.get_index_of_column(cistem_star_file.Y_SHIFT)

    equations = {}
    for row in data:
        frame = frame_of_tind.get(int(row[tind_c]))
        if frame is None:
            continue
        t = np.radians(tlt[frame])
        ca, sa = np.cos(t), np.sin(t)
        m00, m01, m10, m11, s_x, s_y = inverse[frame]
        u = float(row[x_c]) + float(row[sx_c]) / pixel
        v = float(row[y_c]) + float(row[sy_c]) / pixel
        # Move the known centre terms to the right-hand side.
        base = m00 * (c_x * ca + c_z * sa) + m01 * c_y
        base_v = m10 * (c_x * ca + c_z * sa) + m11 * c_y
        rows_a, rhs = equations.setdefault(int(row[pind_c]), ([], []))
        rows_a.append([m00 * ca, m01, m00 * sa])
        rhs.append(u - s_x - half_nx + base)
        rows_a.append([m10 * ca, m11, m10 * sa])
        rhs.append(v - s_y - half_ny + base_v)

    positions = {}
    for pind, (rows_a, rhs) in equations.items():
        if len(rows_a) < 4:
            continue
        a = np.asarray(rows_a)
        b = np.asarray(rhs)
        solution, _res, rank, _sv = np.linalg.lstsq(a, b, rcond=None)
        if rank < 3:
            continue
        rms = float(np.sqrt(np.mean(np.square(a @ solution - b))))
        positions[pind] = (
            float(solution[0]),
            float(solution[1]),
            float(solution[2]),
            rms,
        )
    return positions


def _initial_native_image_binning(parameters, selected_archive=None):
    """Return the matched initial producer's bin, or None for other sources."""
    configs = [project_params.load_parameters(root) for root in
               project_params.iter_data_ancestor_roots(parameters.get("data_parent"))]
    if not any(config and config.get("micromon_block") == "tomo-initial-reconstruct"
               for config in configs):
        return None
    if selected_archive is None:
        try:
            selected_archive = _warp_export_parfile(parameters, create_if_missing=False)
        except FileNotFoundError:
            return None
    match = re.fullmatch(r'(.+)_r01_\d+\.bz2', Path(selected_archive).name)
    if not match:
        return None
    producer_name = match.group(1)
    matches = []
    for config in configs:
        if config and config.get('data_set') == producer_name:
            matches.append(config)
    if len(matches) > 1:
        raise ValueError("Ambiguous parameter lineage for the selected CSP archive")
    if not matches:
        return None
    config = matches[0]
    if config.get('micromon_block') != 'tomo-initial-reconstruct':
        return None
    binning = float(config.get('extract_bin') or 0)
    if not np.isfinite(binning) or binning < 1:
        raise ValueError('Initial producer extract_bin must be positive and known')
    return binning


def _validate_initial_native_image_rows(images, particles, cameras, offsets,
                                        order, image_dims, volume_dims, pixel,
                                        producer_bin, max_error_px=0.05):
    """Validate every parent observation against its stored raw 3D pose.

    Cameras are physical native-frame cameras; offsets are raw, without the
    inherited crop correction. image_dims/volume_dims and initial particle
    shifts are native pixels; offsets and per-image shifts are Angstrom.
    Raise rather than silently changing semantics when
    a recognized initial parent fails its geometric contract.
    """
    if pixel <= 0 or producer_bin <= 0 or len(order) != len(cameras) or len(set(order)) != len(order):
        raise ValueError('Invalid initial-producer geometry or native sampling')
    frame_of = {int(t): n for n, t in enumerate(order)}
    cols = [images.get_index_of_column(code) for code in
            (cistem_star_file.PIND, cistem_star_file.TIND,
             cistem_star_file.ORIGINAL_X_POSITION, cistem_star_file.ORIGINAL_Y_POSITION,
             cistem_star_file.X_SHIFT, cistem_star_file.Y_SHIFT)]
    largest = 0.0
    count = 0
    for row in images.get_data()[:, cols]:
        p = particles.get(int(row[0]))
        if p is None or int(row[1]) not in frame_of:
            raise ValueError('Initial image row lacks its particle or tilt')
        center = initial_native_particle_position(
            (p.x_position_3d, p.y_position_3d, p.z_position_3d),
            (p.shift_x, p.shift_y, p.shift_z), producer_bin,
        )
        frame = frame_of[int(row[1])]
        expected = initial_native_image_positions(row[2:4], row[4:6], pixel, producer_bin)
        actual = (cameras[frame, :2] @ (center - np.asarray(volume_dims)/2)
                  + offsets[frame]/pixel + np.asarray(image_dims)/2)
        error = float(np.linalg.norm(actual-expected))
        if not np.isfinite(error):
            raise ValueError('Nonfinite initial-parent projection')
        largest = max(largest, error)
        count += 1
    if not count or largest > max_error_px:
        raise ValueError(f'Initial parent image geometry fails closure: rows={count}, max={largest:.6g} px')
    return count, largest


def _backproject_warp_particle_positions(
    parameters, series, images, series_tilts=None, meta=None, xml_path=None,
    selected_archive=None
):
    """Triangulate observed particle centers through the actual fresh Warp camera.

    Unlike the native crop-grid helper, this includes staged CSP tilt angles
    and shifts, XML level angles and movement. Per-image ORIGINAL_X/Y are in
    imported-image pixels; X/Y_SHIFT are Angstrom offsets from those crops.
    The crop-frame offset translates those observations into Warp's image
    index frame. Return native uncentered pixels plus the image-fit RMS (px),
    so existing pick-coordinate callers keep their input/output units.
    """
    import xml.etree.ElementTree as ET

    if images is None:
        return {}
    if meta is None:
        meta = _load_native_tilt_series_metadata(parameters, series)
    xml_path = Path(xml_path or WARP_TILTSERIES_DIR / f"{series}.xml")
    cameras, offsets, _inverted = read_warp_geometry(xml_path)
    if "order" not in meta.data:
        raise ValueError(f"Missing native acquisition-to-stack order for {series}")
    native_order = _native_scan_order(meta, len(cameras))
    angles = np.fromstring(ET.parse(xml_path).getroot().findtext("Angles"), sep=" ")
    pixel = _native_alignment_angpix(parameters)
    dimensions = _native_tomo_dimensions_pixels(parameters, meta)
    image_size = _native_image_size(parameters, series, meta)
    if image_size is None:
        raise ValueError(f"Missing actual native image dimensions for {series}")
    image_center = np.asarray(image_size, dtype=float) * pixel / 2
    initial_bin = _initial_native_image_binning(parameters, selected_archive)
    crop_offset = (np.zeros(2) if initial_bin is not None else
                   np.array(_native_crop_frame_offset(parameters, image_size)) * pixel)
    xy_at = [images.get_index_of_column(code) for code in
             (cistem_star_file.ORIGINAL_X_POSITION, cistem_star_file.ORIGINAL_Y_POSITION)]
    shift_at = [images.get_index_of_column(code) for code in
                (cistem_star_file.X_SHIFT, cistem_star_file.Y_SHIFT)]
    groups = _image_rows_by_particle(images)
    positions = {}
    for pind, rows in groups.items():
        design, observations = [], []
        for row, frame in _warp_frames_for_image_rows(
            rows, images, angles.tolist(), series_tilts, len(cameras), native_order
        ):
            position = np.array([float(row[index]) for index in xy_at]) * pixel
            shift = np.array([float(row[index]) for index in shift_at])
            if initial_bin is not None:
                position = initial_native_image_positions(position / pixel, shift, pixel, initial_bin) * pixel
                shift = np.zeros(2)
            design.extend(cameras[frame][:2])
            observations.extend(position + shift + crop_offset - image_center - offsets[frame])
        if len(design) < 4:
            continue
        design, observations = np.asarray(design), np.asarray(observations)
        centered, _res, rank, _singular = np.linalg.lstsq(design, observations, rcond=None)
        if rank < 3:
            continue
        rms = float(np.sqrt(np.mean((design @ centered - observations) ** 2)) / pixel)
        position = centered / pixel + dimensions / 2
        positions[pind] = (*map(float, position), rms)
    return positions


def _backprojected_positions_by_series(parameters, refined, images_by_series, tilts_by_series=None):
    """``{series: {pind: (x, y, z, rms)}}`` for every series with per-image rows.

    Logs how far the back-projected positions sit from the extended-parfile
    ``x_position_3d - shift`` so blocks that store the pair differently are
    visible in the export log.
    """
    result = {}
    if not images_by_series:
        return result
    if _initial_native_image_binning(parameters) is not None:
        # Initial parent rows encode floor errors, not learned physical shifts.
        # Their stored 3D poses also cover particles with rank-poor tilt views.
        return result
    pick_angpix = _native_pick_coords_angpix(parameters)
    binning = _native_pick_binning(parameters)
    for series, images in images_by_series.items():
        try:
            positions = _backproject_warp_particle_positions(
                parameters, series, images, (tilts_by_series or {}).get(series)
            )
        except FileNotFoundError as error:
            logger.warning(
                "Cannot back-project particle positions for %s (%s); "
                "falling back to x_position_3d - shift",
                series,
                error,
            )
            continue
        if not positions:
            continue
        result[series] = positions
        deltas = []
        for pind, (x, y, z, _rms) in positions.items():
            particle = (refined.get(series) or {}).get(pind)
            if particle is None:
                particle = (refined.get(series) or {}).get(float(pind))
            if particle is None:
                continue
            px, py, pz = _refined_position_pick_voxels(
                particle, binning, pick_angpix, include_shifts=True
            )
            deltas.append(
                np.hypot.reduce(
                    [x / binning - px, y / binning - py, z / binning - pz]
                )
                * pick_angpix
            )
        fit_rms = float(np.mean([v[3] for v in positions.values()]))
        if deltas:
            logger.info(
                "%s: back-projected %d particle positions (fit rms %.2f px); "
                "median |pos - (x3d - shift)| = %.1f A, max %.1f A",
                series,
                len(positions),
                fit_rms,
                float(np.median(deltas)),
                float(np.max(deltas)),
            )
    return result


def _refined_pick_position(
    particle, pind, backprojected, binning, pick_angpix, include_shifts=True,
    initial_bin=None,
):
    """Refined position in pick voxels, from back-projection when available.

    Back-projected positions already contain the refined shifts, so they are
    only used when the caller wants shifts baked into the coordinate.
    """
    if include_shifts and backprojected:
        entry = backprojected.get(int(pind))
        if entry is not None:
            return entry[0] / binning, entry[1] / binning, entry[2] / binning
    return _refined_position_pick_voxels(
        particle, binning, pick_angpix, include_shifts=include_shifts,
        initial_bin=initial_bin,
    )


def _warp_matching_z(z_pick, tomo_dimensions, binning):
    """Z of a pyp pick as Warp's matching STAR must state it, in pick voxels.

    ``ts_export_particles`` projects a coordinate with Z pointing the opposite
    way from pyp's / IMOD's reconstruction: measured with synthetic frames on
    three datasets, Warp's crop of a pick at ``Z`` lands where pyp's crop model
    (``tomo_extract_coordinates``) puts ``D_z - Z``, independent of the
    ``AreAnglesInverted`` (defocus-hand) flag, which only changes Warp's CTF
    model. Mirroring Z about the volume centre here makes Warp crop the same
    pixels pyp did. Corrected RELION coordinates retain the native/reference
    basis; the reflection belongs only at this original-Warp boundary.
    """
    z_size = float(str(tomo_dimensions).split("x")[2]) / float(binning)
    return z_size - float(z_pick)


def _warp_frames_for_image_rows(
    image_rows, images, warp_angles, series_tilts, frame_count, native_order=None
):
    """Pair each cisTEM image row with the Warp frame index it was taken from.

    Fresh native exports require every row's TIND in the acquisition-order
    table: its row index is the angle-ordered Warp frame, even when refined
    tilt records are absent. Without that table, frames are matched by the
    refined stage angle (extended ``Tilt.angle`` keyed
    by TIND) against Warp's per-frame angles. Falling back to TIND as a frame
    index is only correct when acquisition order equals angle order, which
    dose-symmetric schemes violate. Unplaced rows in this legacy fallback
    are skipped.
    """
    if not image_rows:
        return []
    tind_c = images.get_index_of_column(cistem_star_file.TIND)
    if native_order is not None:
        if len(native_order) != frame_count or len(set(native_order)) != frame_count:
            raise ValueError("Native acquisition order must identify every Warp frame exactly once")
        frame_by_tind = {int(tind): frame for frame, tind in enumerate(native_order)}
        try:
            return [(row, frame_by_tind[int(row[tind_c])]) for row in image_rows]
        except KeyError as error:
            raise ValueError(
                f"Native image TIND {error.args[0]} is absent from the acquisition-to-stack order"
            ) from error
    pairs = []
    used = set()
    for row in image_rows:
        tind = int(row[tind_c])
        frame = None
        stage_angle = None
        if series_tilts:
            tilt_obj = _tilt_from_extended(series_tilts, tind)
            if tilt_obj is not None:
                stage_angle = float(tilt_obj.angle)
        if stage_angle is not None and warp_angles:
            frame = _match_tilt_index_by_angle(stage_angle, warp_angles, used=used)
        if frame is None and 0 <= tind < frame_count and tind not in used:
            frame = tind
        if frame is None or frame >= frame_count:
            continue
        used.add(frame)
        pairs.append((row, frame))
    return pairs


def _orientation_from_image_rows(
    image_rows, images, proj_matrices, warp_angles, series_tilts=None, native_order=None
):
    """A_i = mean_f(P_f^T · R_relion(PHI,THETA,PSI)) and mean geodesic spread.

    Tilts are matched to Warp frames by stage angle (see
    ``_warp_frames_for_image_rows``).
    """
    if not image_rows or not proj_matrices:
        return None, float("nan")
    psi_c = images.get_index_of_column(cistem_star_file.PSI)
    theta_c = images.get_index_of_column(cistem_star_file.THETA)
    phi_c = images.get_index_of_column(cistem_star_file.PHI)
    recovered = []
    for row, frame in _warp_frames_for_image_rows(
        image_rows, images, warp_angles, series_tilts, len(proj_matrices), native_order
    ):
        rot = float(row[phi_c])
        tilt = float(row[theta_c])
        psi = float(row[psi_c])
        r_img = relion_rotation_matrix(rot, tilt, psi)
        recovered.append(proj_matrices[frame].T @ r_img)
    if not recovered:
        return None, float("nan")
    mean = mean_rotation_matrix(recovered)
    spread = float(np.mean([rotation_geodesic_deg(mean, r) for r in recovered]))
    return mean, spread


def _load_series_image_rows(unpacked_dir):
    """{series: Parameters} for per-image cisTEM rows in an unpacked parfile."""
    result = {}
    for path in sorted(Path(unpacked_dir).glob("*_r??.cistem")):
        if path.name.endswith("_extended.cistem"):
            continue
        if "_stat" in path.name:
            continue
        series = re.sub(r"_r\d+\.cistem$", "", path.name)
        if series == path.name:
            continue
        result[series] = cistem_star_file.Parameters.from_file(str(path))
    return result


def _read_refined_bundle(parameters, keep_dir=None):
    """Particles, tilts and per-image rows from the CSP archive.

    Returns ``(particles, tilts, images, unpacked_dir_or_None)``. When
    ``keep_dir`` is set the unpacked tree is left there for the caller to remove;
    otherwise it is deleted before returning.
    """
    archive = _warp_export_parfile(parameters)
    decompressed = Path(str(archive)[: -len(".bz2")])
    threads = int(
        parameters.get("slurm_warp_tasks") or parameters.get("slurm_tasks") or 1
    )
    already_unpacked = decompressed.is_dir() and any(
        decompressed.glob("*_extended.cistem")
    )
    remove_on_exit = False
    try:
        if not already_unpacked:
            frealign_parfile.Parameters.decompress_parameter_file_and_move(
                archive, decompressed, threads=threads
            )
            # Only remove trees we just unpacked; leave a pre-existing project
            # unpack alone so later export steps can re-read it.
            remove_on_exit = True
        else:
            remove_on_exit = False
        particles = {}
        tilts = {}
        for path_ext in sorted(decompressed.glob("*_extended.cistem")):
            series = re.sub(r"_r\d+_extended\.cistem$", "", path_ext.name)
            if series == path_ext.name:
                continue
            extended = cistem_star_file.ExtendedParameters.from_file(str(path_ext))
            part = extended.get_particles()
            if part:
                particles[series] = part
            tilt = extended.get_tilts()
            if tilt:
                tilts[series] = tilt
        images = _load_series_image_rows(decompressed)
        if not particles:
            raise FileNotFoundError(
                f"No particle alignments found in {archive}; expected "
                "*_extended.cistem entries with a particle block"
            )
        logger.info(
            "Read refined poses for %d particles across %d tilt series from %s",
            sum(len(v) for v in particles.values()),
            len(particles),
            archive,
        )
        if keep_dir is not None:
            keep_dir = Path(keep_dir)
            if decompressed.resolve() != keep_dir.resolve():
                if keep_dir.exists():
                    shutil.rmtree(keep_dir, ignore_errors=True)
                shutil.move(str(decompressed), str(keep_dir))
                remove_on_exit = False
                return particles, tilts, images, keep_dir
            remove_on_exit = False
            return particles, tilts, images, decompressed
        return particles, tilts, images, None
    finally:
        if remove_on_exit:
            shutil.rmtree(decompressed, ignore_errors=True)



def _image_rows_by_particle(images):
    """Index cisTEM image rows by zero-based PIND, retaining their source order."""
    groups = {}
    if images is not None:
        pind_at = images.get_index_of_column(cistem_star_file.PIND)
        for row in images.get_data():
            groups.setdefault(int(row[pind_at]), []).append(row)
    return groups


def _image_rows_for_particle(images, pind):
    groups = _image_rows_by_particle(images)
    return groups.get(int(pind), []) if groups else []


def _apply_native_poses_to_particles_star(
    star_path,
    refined,
    parameters,
    tomograms_star=None,
    images_by_series=None,
    tilts_by_series=None,
    use_native_spk_coords=False,
    bake_shifts_into_coords=True,
):
    """Write closed-form poses and Relion-5 centered coordinates into the STAR.

    Orientation is the mean of ``P_f^T · R_f`` over the particle's cisTEM image
    rows (matched to Warp frames by tilt index / angle). Origins are zero because
    the matching STAR steered Warp to crop on the refined 3D position. Falls back
    to ``cistem2_alignment2Relion`` (without any frame conjugation) when per-image
    rows or projection matrices are unavailable.
    """
    star_path = Path(star_path)
    tomograms_star = Path(
        tomograms_star
        or Path("relion") / f"{parameters['data_set']}_tomograms.star"
    )
    sizes = _global_tomo_sizes(tomograms_star) if tomograms_star.is_file() else {}
    proj_cache = {}
    angle_cache = {}
    native_meta_cache = {}
    initial_bin = _initial_native_image_binning(parameters) if use_native_spk_coords else None
    image_rows_cache = {}
    binning = _native_pick_binning(parameters)
    pick_angpix = _native_pick_coords_angpix(parameters)
    backprojected = (
        _backprojected_positions_by_series(parameters, refined, images_by_series, tilts_by_series)
        if bake_shifts_into_coords
        else {}
    )

    counts = {"updated": 0, "series": set(), "fallback": 0, "spread_fail": 0}
    skipped = 0

    # Rewrite the particles loop: drop Coordinate*, write CenteredCoordinate*Angst,
    # zero origins, inject eulers. Done by rebuilding the file so the header can
    # change.
    columns, rows = _read_star_loop_rows(star_path, "particles")
    if not columns:
        return 0

    name_at = _star_column_index(columns, "rlnTomoName", star_path)
    id_at = _star_column_index(columns, "rlnTomoParticleId", star_path)
    pose_columns = (
        ["rlnCenteredCoordinate" + axis + "Angst" for axis in "XYZ"]
        + ["rlnAngle" + axis for axis in ("Rot", "Tilt", "Psi")]
        + ["rlnOrigin" + axis + "Angst" for axis in "XYZ"]
    )
    drop = set(pose_columns) | {"rlnCoordinate" + axis for axis in "XYZ"}
    kept = [column for column in columns if column not in drop]
    # Particle ID was required above, so this insertion point always exists.
    insert_at = kept.index("rlnTomoParticleId") + 1
    out_columns = kept[:insert_at] + pose_columns + kept[insert_at:]

    out_rows = []
    for tokens in rows:
        series = _series_from_tomo_name(tokens[name_at])
        pind = int(float(tokens[id_at])) - 1
        particle = _lookup_refined_particle(refined, series, pind, star_path)
        if particle is None:
            skipped += 1
            continue

        # Refined position in pick voxels (shifts baked so crop == pose).
        x_pick, y_pick, z_pick = _refined_pick_position(
            particle,
            pind,
            backprojected.get(series),
            binning,
            pick_angpix,
            include_shifts=bake_shifts_into_coords,
            initial_bin=initial_bin,
        )
        # Tomogram size in unbinned tilt pixels.
        if series in sizes:
            size_x, size_y, size_z, tilt_angpix, _hand = sizes[series]
        else:
            raise ValueError(f"{tomograms_star} has no coordinate grid for {series}")

        if use_native_spk_coords:
            # Each native reconstruction may have a different extent. Its
            # center maps to the common Warp/RELION coordinate-grid center.
            if series not in native_meta_cache:
                native_meta_cache[series] = _load_native_tilt_series_metadata(parameters, series)
            native_size = _native_tomo_dimensions_pixels(parameters, native_meta_cache[series])
            cx, cy, cz = centered_native_position(
                (x_pick, y_pick, z_pick), pick_angpix, native_size,
                _native_alignment_angpix(parameters),
            )
        else:
            cx, cy, cz = centered_native_position(
                (x_pick, y_pick, z_pick), pick_angpix,
                (size_x, size_y, size_z), tilt_angpix,
            )

        rot = tilt = psi = None
        images = (images_by_series or {}).get(series)
        if series not in image_rows_cache:
            # Keep one series index; interleaved series safely rebuild it.
            image_rows_cache.clear()
            image_rows_cache[series] = _image_rows_by_particle(images)
        image_rows = image_rows_cache[series].get(pind, [])
        if series not in proj_cache and tomograms_star.is_file():
            proj_cache[series] = _tomogram_proj_matrices(tomograms_star, series)
        if series not in angle_cache:
            angle_cache[series] = _warp_xml_tilt_angles(series)
        proj = proj_cache.get(series) or []
        if image_rows and proj:
            series_tilts = (tilts_by_series or {}).get(series)
            mean_r, spread = _orientation_from_image_rows(
                image_rows,
                images,
                proj,
                angle_cache[series],
                series_tilts=series_tilts,
                native_order=(_native_scan_order(native_meta_cache[series], len(proj))
                              if use_native_spk_coords else None),
            )
            if mean_r is not None and spread <= WARP_ORIENTATION_SPREAD_FAIL_DEG:
                rot, tilt, psi = relion_angles_from_matrix(mean_r)
            elif mean_r is not None:
                counts["spread_fail"] += 1

        if rot is None:
            # Fallback: 3D cisTEM pose mapped to Relion, no frame conjugation.
            rot, tilt, psi, _dx, _dy, _dz = cistem2_alignment2Relion(
                particle.psi,
                particle.theta,
                particle.phi,
                particle.shift_x,
                particle.shift_y,
                particle.shift_z,
            )
            counts["fallback"] += 1

        if bake_shifts_into_coords:
            ox = oy = oz = 0.0
        else:
            _r, _t, _p, dx, dy, dz = cistem2_alignment2Relion(
                particle.psi,
                particle.theta,
                particle.phi,
                particle.shift_x,
                particle.shift_y,
                particle.shift_z,
            )
            ox, oy, oz = _relion5_origin_angst_from_cistem(dx, dy, dz)
        values = dict(zip(columns, tokens))
        values.update({"rlnTomoSubtomogram" + axis: "0" for axis in ("Rot", "Tilt", "Psi")})
        values.update({
            "rlnCenteredCoordinateXAngst": "%.6f" % cx,
            "rlnCenteredCoordinateYAngst": "%.6f" % cy,
            "rlnCenteredCoordinateZAngst": "%.6f" % cz,
            "rlnAngleRot": "%.6f" % rot,
            "rlnAngleTilt": "%.6f" % tilt,
            "rlnAnglePsi": "%.6f" % psi,
            "rlnOriginXAngst": "%.6f" % ox,
            "rlnOriginYAngst": "%.6f" % oy,
            "rlnOriginZAngst": "%.6f" % oz,
        })
        out_rows.append([values[col] for col in out_columns])
        counts["updated"] += 1
        counts["series"].add(series)

    # Rewrite the particles block in place, preserving other blocks.
    _rewrite_particles_block(star_path, out_columns, out_rows)

    logger.info(
        "Wrote closed-form poses for %d particles across %d tilt series into %s "
        "(%d used cisTEM 3D fallback)",
        counts["updated"],
        len(counts["series"]),
        star_path,
        counts["fallback"],
    )
    if skipped:
        logger.warning(
            "Dropped %d exported particles that have no refined pose in the parfile",
            skipped,
        )
    return counts["updated"]


def _rewrite_particles_block(star_path, columns, rows):
    """Replace the data_particles loop with the given columns/rows."""
    star_path = Path(star_path)
    lines = star_path.read_text(encoding="utf-8").splitlines()
    out = []
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped in ("data_particles", "data_"):
            # Only rewrite data_particles (Warp always names it).
            if stripped == "data_" and i + 1 < len(lines):
                # Could be an unnamed block; leave alone unless followed by particles cols.
                out.append(lines[i])
                i += 1
                continue
            if stripped != "data_particles":
                out.append(lines[i])
                i += 1
                continue
            out.append("data_particles")
            out.append("")
            out.append("loop_")
            for index, col in enumerate(columns, start=1):
                out.append(f"_{col} #{index}")
            for tokens in rows:
                out.append("  " + "  ".join(tokens))
            out.append("")
            # Skip the old loop.
            i += 1
            # advance past old loop_
            while i < len(lines) and lines[i].strip() != "loop_":
                # stop if another data_ block begins
                if lines[i].strip().startswith("data_"):
                    break
                i += 1
            if i < len(lines) and lines[i].strip() == "loop_":
                i += 1
                while i < len(lines) and lines[i].strip().startswith("_"):
                    i += 1
                while i < len(lines):
                    s = lines[i].strip()
                    if not s:
                        i += 1
                        # blank may end the loop or just separate
                        if i < len(lines) and lines[i].strip().startswith("data_"):
                            break
                        # continue consuming trailing blanks belonging to this block
                        continue
                    if s.startswith("data_") or s.startswith("loop_"):
                        break
                    if s.startswith("_") or s.startswith("#"):
                        break
                    i += 1
            continue
        out.append(lines[i])
        i += 1
    star_path.write_text("\n".join(out) + "\n", encoding="utf-8")



def _overwrite_tomograms_with_native_matrices(parameters, tomograms_star, tilts_by_series):
    """Write P = H W H and the actual injected CTF for cropped 2D stacks.

    The common coordinate grid is the full Warp settings volume at movie-header
    sampling, independent of the particle-image sampling. Native series
    extents are centered into this grid by the particle/matching writers.
    Translations stay zero: RELION subtracts the projected tomo center for
    depth and uses only the linear camera for the existing image stacks.
    """
    import xml.etree.ElementTree as ET

    tomograms_star = Path(tomograms_star)
    sizes = _global_tomo_sizes(tomograms_star)
    dimensions, pixel = warp_coordinate_grid(WARP_EXPORT_SETTINGS)
    hand = _relion_tomo_hand(parameters)
    cameras, ctf, microscope = {}, {}, {}
    for series in sizes:
        path = WARP_TILTSERIES_DIR / f"{series}.xml"
        cameras[series], _offset, inverted = read_warp_geometry(path)
        if inverted != _export_ctf_handedness(parameters):
            raise ValueError(f"Warp/RELION CTF hand disagrees for {series}")
        root = ET.parse(path).getroot()
        count = len(cameras[series])
        if any(len(root.findall(tag + "/Node")) != count for tag in
               ("GridCTF", "GridCTFDefocusDelta", "GridCTFDefocusAngle")):
            raise ValueError(f"CTF/camera counts disagree for {series}")
        uv = warp_ctf_uv(root)
        angles = np.array([float(n.get("Value")) for n in root.findall("GridCTFDefocusAngle/Node")])
        ctf[series] = np.column_stack([uv, angles])
        microscope[series] = {n.get("Name"): n.get("Value") for n in root.findall("CTF/Param")}
        columns, rows = _read_star_loop_rows(tomograms_star, series + ".tomostar")
        if not columns:
            columns, rows = _read_star_loop_rows(tomograms_star, series)
        required = {"rlnTomoProj" + axis for axis in "XYZW"} | {"rlnDefocusU", "rlnDefocusV", "rlnDefocusAngle", "rlnPhaseShift"}
        if not columns or not required.issubset(columns) or len(rows) != count:
            raise ValueError(f"Incomplete exported tilt camera/CTF table for {series}")

    counters = {series: 0 for series in sizes}

    def transform(block, columns, tokens):
        values = {}
        if block == "global":
            series = _series_from_tomo_name(tokens[columns.index("rlnTomoName")])
            values.update({"rlnTomoSize" + axis: f"{size:g}" for axis, size in zip("XYZ", dimensions)})
            values.update({"rlnTomoTiltSeriesPixelSize": f"{pixel:.9g}", "rlnTomoHand": f"{hand:.6f}"})
            values.update({"rlnVoltage": microscope[series]["Voltage"],
                           "rlnSphericalAberration": microscope[series]["Cs"],
                           "rlnAmplitudeContrast": microscope[series]["Amplitude"]})
        elif _series_from_tomo_name(block) in cameras:
            series = _series_from_tomo_name(block)
            index = counters[series]
            matrix = np.eye(4)
            matrix[:3, :3] = cameras[series][index]
            values.update({"rlnTomoProj" + axis: "[" + ",".join(f"{v:.9g}" for v in row) + "]"
                           for axis, row in zip("XYZW", matrix)})
            values.update({"rlnDefocus" + axis: f"{v:.9f}" for axis, v in zip(("U", "V", "Angle"), ctf[series][index])})
            values["rlnPhaseShift"] = "0"
            counters[series] += 1
        return [values.get(col, value) for col, value in zip(columns, tokens)]

    _rewrite_star_loop_rows(tomograms_star, transform)


def _reconcile_relion_coordinate_sampling(particles_star, tomograms_star):
    """Set coordinate sampling and binning, checking microscope consistency."""
    fields = ("rlnSphericalAberration", "rlnAmplitudeContrast", "rlnVoltage")
    oc, optics = _read_star_loop_rows(particles_star, "optics")
    pc, particles = _read_star_loop_rows(particles_star, "particles")
    tc, tomograms = _read_star_loop_rows(tomograms_star, "global")
    oi = _star_column_index(oc, "rlnOpticsGroup", particles_star)
    pi = _star_column_index(pc, "rlnOpticsGroup", particles_star)
    pn = _star_column_index(pc, "rlnTomoName", particles_star)
    tn = _star_column_index(tc, "rlnTomoName", tomograms_star)
    ps = _star_column_index(oc, "rlnImagePixelSize", particles_star)
    tilt = "rlnTomoTiltSeriesPixelSize"
    _star_column_index(oc, tilt, particles_star)
    ti = _star_column_index(tc, tilt, tomograms_star)
    by_optics = {row[oi]: row for row in optics}
    by_tomo = {_series_from_tomo_name(row[tn]): row for row in tomograms}
    if len(by_optics) != len(optics) or len(by_tomo) != len(tomograms):
        raise ValueError("Duplicate optics group or tomogram name")

    group_pixels = {}
    pairs = {(row[pi], _series_from_tomo_name(row[pn])) for row in particles}
    for group, name in sorted(pairs):
        if group not in by_optics or name not in by_tomo:
            raise ValueError(f"Unknown optics group {group} or tomogram {name}")
        opt, tomo = by_optics[group], by_tomo[name]
        pixel, image_pixel = float(tomo[ti]), float(opt[ps])
        if not np.all(np.isfinite([pixel, image_pixel])) or min(pixel, image_pixel) <= 0:
            raise ValueError(f"Invalid sampling for optics group {group}, tomogram {name}")
        if group in group_pixels and abs(group_pixels[group] - pixel) >= 0.001:
            raise ValueError(f"Optics group {group} has incompatible tomogram pixel sizes")
        group_pixels.setdefault(group, pixel)
        for field in fields:
            if field in oc:
                value = float(opt[oc.index(field)])
                actual = float(tomo[_star_column_index(tc, field, tomograms_star)])
                if not np.all(np.isfinite([value, actual])) or abs(value - actual) >= 0.001:
                    raise ValueError(f"Optics group {group}, tomogram {name}: "
                                     f"{field} particle={value:g}, tomogram={actual:g}")

    def rewrite(block, columns, row):
        group = row[oi]
        if group not in group_pixels:
            return row
        pixel = group_pixels[group]
        values = {tilt: f"{pixel:.9g}",
                  "rlnTomoSubtomogramBinning": f"{float(row[ps]) / pixel:.9g}"}
        return [values.get(column, value) for column, value in zip(columns, row)]

    _rewrite_star_loop_rows(particles_star, rewrite, blocks=lambda block: block == "optics")


def apply_native_poses_to_warp_export(parameters):
    """Write closed-form CSP poses into the Warp Relion export."""
    data_set = parameters["data_set"]
    particles_star = Path("relion") / f"{data_set}_particles.star"
    tomograms_star = Path("relion") / f"{data_set}_tomograms.star"

    refined, tilts, images, _unpacked = _read_refined_bundle(parameters)
    orders = {}
    for series in images:
        meta = _load_native_tilt_series_metadata(parameters, series)
        orders[series] = _native_scan_order(meta, len(_native_ali_tlt_arrays(meta)[1]))
    _intersect_visible_frames_with_cistem(particles_star, images, tilts, orders)
    _reconcile_warp_visible_frames(particles_star)
    _overwrite_tomograms_with_native_matrices(parameters, tomograms_star, tilts)
    updated = _apply_native_poses_to_particles_star(
        particles_star,
        refined,
        parameters,
        tomograms_star=tomograms_star,
        images_by_series=images,
        tilts_by_series=tilts,
        use_native_spk_coords=True,
    )
    if not updated:
        raise ValueError(
            f"{particles_star} has no rows in its data_particles block, so no refined "
            "poses could be written; the Warp export produced an empty STAR"
        )
    _reconcile_relion_coordinate_sampling(particles_star, tomograms_star)


def write_native_picks_to_warp_matching(parameters):
    """Write refined 3D positions into Warp matching STAR files.

    Warp crops on these coordinates, so they carry the cisTEM shifts and the
    Relion STAR can leave origins at zero. Box order is preserved so
    ``rlnTomoParticleId - 1`` stays equal to ``PIND``. Z is mirrored about the
    tomogram centre because Warp's volume frame is Z-flipped with respect to
    pyp's reconstruction (see ``_warp_matching_z``).
    """
    imagelist = _read_native_imagelist(parameters)
    if not imagelist:
        raise FileNotFoundError(
            "Cannot find tilt-series imagelist for native Warp particle export"
        )

    refined, tilts, images, _ = _read_refined_bundle(parameters)
    binning = _native_pick_binning(parameters)
    pick_angpix = _native_pick_coords_angpix(parameters)
    backprojected = _backprojected_positions_by_series(parameters, refined, images, tilts)
    initial_bin = _initial_native_image_binning(parameters)
    # Z is mirrored about the volume Warp itself will crop in, so the settings
    # file is the authority; keep it in step with pyp's reconstruction first.
    matching_dir = WARP_MATCHING_DIR
    matching_dir.mkdir(parents=True, exist_ok=True)

    suffix = WARP_PICK_SUFFIX
    particle_count = 0
    for micrograph in imagelist:
        box_rows = _load_native_pick_rows(parameters, micrograph)
        if not box_rows:
            logger.warning("No native picks for %s; skipping", micrograph)
            continue

        meta = _load_native_tilt_series_metadata(parameters, micrograph)
        native_dimensions = _native_tomo_dimensions_pixels(parameters, meta)
        warp_dimensions, warp_pixel = warp_coordinate_grid(WARP_EXPORT_SETTINGS)
        series_refined = refined.get(micrograph, {})
        series_backprojected = backprojected.get(micrograph)
        coords = []
        for pind, row in enumerate(box_rows):
            particle = series_refined.get(pind)
            if particle is None:
                particle = series_refined.get(float(pind))
            if particle is not None:
                x, y, z = _refined_pick_position(
                    particle,
                    pind,
                    series_backprojected,
                    binning,
                    pick_angpix,
                    include_shifts=True,
                    initial_bin=initial_bin,
                )
                score = float(particle.score) if particle.score is not None else row["score"]
            else:
                x, y, z = row["x"], row["y"], row["z"]
                score = row["score"]
            centered = centered_native_position(
                (x, y, z), pick_angpix, native_dimensions,
                _native_alignment_angpix(parameters),
            )
            matching = (warp_dimensions * warp_pixel / 2 + centered * [1, 1, -1]) / pick_angpix
            coords.append(
                {
                    "x": matching[0],
                    "y": matching[1],
                    "z": matching[2],
                    "rot": 0.0,
                    "tilt": 90.0,
                    "psi": 0.0,
                    "score": score,
                }
            )

        star_path = matching_dir / f"{micrograph}_{suffix}.star"
        _write_warp_matching_star(star_path, coords, f"{micrograph}.tomostar")
        particle_count += len(coords)

    if particle_count == 0:
        raise FileNotFoundError(
            "No native particle coordinates found for Warp ts_export_particles"
        )

    logger.info(
        "Wrote %d refined particles across %s for Warp export",
        particle_count,
        matching_dir,
    )
    return particle_count



MRC_HEADER_BYTES = 1024
MRC_MODE_ITEMSIZE = {0: 1, 1: 2, 2: 4, 6: 2, 12: 2}


def _mrc_stack_depth(path):
    """Slice count of an MRC stack, from the header alone."""
    with open(path, "rb") as handle:
        return int(np.frombuffer(handle.read(16), dtype="<i4", count=4)[2])


def _keep_mrc_slices(path, keep):
    """Rewrite an MRC stack in place holding only ``keep``, in the given order."""
    path = Path(path)
    with open(path, "rb") as handle:
        header = bytearray(handle.read(MRC_HEADER_BYTES))
        if len(header) < MRC_HEADER_BYTES:
            raise ValueError(f"{path} is too short to be an MRC file")
        nx, ny, nz, mode = np.frombuffer(bytes(header[:16]), dtype="<i4", count=4)
        nsymbt = int(np.frombuffer(bytes(header[92:96]), dtype="<i4", count=1)[0])
        extended = handle.read(nsymbt)
        if int(mode) not in MRC_MODE_ITEMSIZE:
            raise ValueError(f"{path} has unsupported MRC mode {int(mode)}")
        plane = int(nx) * int(ny) * MRC_MODE_ITEMSIZE[int(mode)]
        payload = handle.read()

    depth = int(nz)
    if len(payload) < depth * plane:
        raise ValueError(f"{path} is truncated: {len(payload)} bytes for {depth} slices")
    kept = b"".join(payload[index * plane : (index + 1) * plane] for index in keep)

    header[8:12] = np.asarray(len(keep), dtype="<i4").tobytes()
    mz = int(np.frombuffer(bytes(header[36:40]), dtype="<i4", count=1)[0])
    if mz == depth and depth:
        header[36:40] = np.asarray(len(keep), dtype="<i4").tobytes()
        cella_z = float(np.frombuffer(bytes(header[48:52]), dtype="<f4", count=1)[0])
        header[48:52] = np.asarray(
            cella_z * len(keep) / depth, dtype="<f4"
        ).tobytes()

    temporary = path.with_suffix(path.suffix + ".trim")
    with open(temporary, "wb") as handle:
        handle.write(bytes(header))
        handle.write(extended)
        handle.write(kept)
    os.replace(temporary, path)


def _visible_frame_flags(token):
    """Booleans from a rlnTomoVisibleFrames token such as ``[1,0,1]``."""
    inner = token.strip().strip("[]")
    if not inner:
        return []
    return [value.strip() not in ("0", "") for value in inner.split(",")]


def _reconcile_warp_visible_frames(star_path):
    """Make each Warp 2D stack hold exactly the frames its mask calls visible."""
    star_path = Path(star_path)
    columns, rows = _read_star_loop_rows(star_path, "particles")
    if not columns or "rlnTomoVisibleFrames" not in columns:
        return
    image_at = _star_column_index(columns, "rlnImageName", star_path)
    mask_at = _star_column_index(columns, "rlnTomoVisibleFrames", star_path)

    trimmed = 0
    consistent = 0
    dropped_slices = 0
    for tokens in rows:
        flags = _visible_frame_flags(tokens[mask_at])
        visible = [index for index, flag in enumerate(flags) if flag]
        image = tokens[image_at]
        if not visible:
            raise ValueError(f"{star_path}: particle stack {image} has no visible tilt frames")
        if "@" in image:
            raise ValueError(
                f"{star_path} points at a shared stack ({image}); slices cannot be "
                "dropped per particle"
            )
        path = (star_path.parent / image).resolve()
        depth = _mrc_stack_depth(path)
        if depth == len(visible):
            consistent += 1
            continue
        if depth != len(flags):
            raise ValueError(
                f"{path} has {depth} slices, which is neither the {len(visible)} "
                f"frames {star_path.name} marks visible nor the {len(flags)} frames "
                "of the tilt series, so slices cannot be paired with tilts"
            )
        _keep_mrc_slices(path, visible)
        dropped_slices += depth - len(visible)
        trimmed += 1

    logger.info(
        "Reconciled Warp 2D stacks with rlnTomoVisibleFrames: trimmed %d of %d "
        "particles (%d slices dropped), %d already consistent",
        trimmed,
        trimmed + consistent,
        dropped_slices,
        consistent,
    )


def _intersect_visible_frames_with_cistem(
    star_path, images_by_series, tilts_by_series=None, orders_by_series=None
):
    """AND Warp's visibility mask with the tilts present in the cisTEM rows.

    cisTEM rows are keyed by TIND (acquisition order); Warp frames are in angle
    order, so the two are matched by stage angle. Each particle's 2D stack is
    trimmed in step with its mask so that slice k always corresponds to the k-th
    visible frame, which is what Relion 5 assumes for 2D stacks.
    """
    if not images_by_series:
        return
    star_path = Path(star_path)
    columns, rows = _read_star_loop_rows(star_path, "particles")
    if not columns or "rlnTomoVisibleFrames" not in columns:
        return
    name_at = _star_column_index(columns, "rlnTomoName", star_path)
    id_at = _star_column_index(columns, "rlnTomoParticleId", star_path)
    mask_at = _star_column_index(columns, "rlnTomoVisibleFrames", star_path)
    image_at = _star_column_index(columns, "rlnImageName", star_path)
    warp_angles_cache = {}
    image_rows_cache = {}

    stats = {"particles": 0, "frames_dropped": 0, "unmatched": 0}

    def transform(block, cols, tokens):
        series = _series_from_tomo_name(tokens[name_at])
        images = images_by_series.get(series)
        if images is None:
            return tokens
        pind = int(float(tokens[id_at])) - 1
        if series not in image_rows_cache:
            image_rows_cache.clear()
            image_rows_cache[series] = _image_rows_by_particle(images)
        image_rows = image_rows_cache[series].get(pind, [])
        if not image_rows:
            return tokens
        flags = _visible_frame_flags(tokens[mask_at])
        if not flags:
            return tokens
        if series not in warp_angles_cache:
            warp_angles_cache[series] = _warp_xml_tilt_angles(series)
        series_tilts = (tilts_by_series or {}).get(series) or {}
        pairs = _warp_frames_for_image_rows(
            image_rows, images, warp_angles_cache[series], series_tilts, len(flags),
            (orders_by_series or {}).get(series),
        )
        if not pairs:
            stats["unmatched"] += 1
            return tokens
        used = {frame for _row, frame in pairs}
        new_flags = [flag and index in used for index, flag in enumerate(flags)]
        if new_flags == flags:
            return tokens

        old_visible = [index for index, flag in enumerate(flags) if flag]
        new_visible = [index for index, flag in enumerate(new_flags) if flag]
        if not new_visible:
            raise ValueError(
                f"{star_path}: particle {tokens[id_at]} in {series} has no tilt frames "
                "shared by Warp visibility and native selection"
            )
        image = tokens[image_at]
        if "@" in image:
            raise ValueError(
                f"{star_path} points at a shared stack ({image}); slices cannot be "
                "dropped per particle"
            )
        stack = (star_path.parent / image).resolve()
        depth = _mrc_stack_depth(stack)
        if depth == len(old_visible):
            # slice k <-> old_visible[k]
            keep = [k for k, frame in enumerate(old_visible) if new_flags[frame]]
        elif depth == len(flags):
            keep = new_visible
        else:
            raise ValueError(
                f"{stack} has {depth} slices, which is neither the "
                f"{len(old_visible)} frames Warp marked visible nor the "
                f"{len(flags)} frames of the tilt series"
            )
        if len(keep) != depth:
            _keep_mrc_slices(stack, keep)
        stats["particles"] += 1
        stats["frames_dropped"] += len(old_visible) - len(new_visible)
        tokens[mask_at] = "[" + ",".join("1" if f else "0" for f in new_flags) + "]"
        return tokens

    _rewrite_star_loop_rows(star_path, transform, blocks=lambda b: b == "particles")
    logger.info(
        "Intersected Warp visibility with cisTEM used images: %d particles changed, "
        "%d frames dropped, %d particles had no matchable tilts",
        stats["particles"],
        stats["frames_dropped"],
        stats["unmatched"],
    )


def _finalize_warp_export_native_outputs(parameters):
    """Rename Warp export STAR files to match native meta2Star layout."""
    data_set = parameters["data_set"]
    relion_dir = Path("relion")
    stacks_dir = relion_dir / "stacks"
    stacks_dir.mkdir(parents=True, exist_ok=True)

    particles_native = relion_dir / f"{data_set}_particles.star"
    tomograms_native = relion_dir / f"{data_set}_tomograms.star"
    optimisation_set = relion_dir / "matching_optimisation_set.star"

    _replace_export_path(WARP_INTERNAL_PARTICLES_STAR, particles_native)

    if WARP_INTERNAL_TOMOGRAMS_STAR.is_file():
        _replace_export_path(WARP_INTERNAL_TOMOGRAMS_STAR, tomograms_native)
    elif not tomograms_native.is_file():
        raise FileNotFoundError(
            "Warp ts_export_particles did not create relion/matching_tomograms.star"
        )

    _rewrite_relion_star_warp_paths(particles_native)
    _rewrite_relion_star_warp_paths(tomograms_native)
    _reconcile_warp_visible_frames(particles_native)

    optimisation_set.write_text(
        "data_\n\n"
        f"_rlnTomoParticlesFile   {data_set}_particles.star\n"
        f"_rlnTomoTomogramsFile   {data_set}_tomograms.star\n",
        encoding="utf-8",
    )

    logger.info(
        "Warp export aligned to native Relion layout: %s, %s, %s",
        particles_native,
        tomograms_native,
        optimisation_set,
    )



def _native_alignment_angpix(parameters):
    """Sampling (Å/pixel) of final native XF shifts and imported tilt images.

    Native alignment already undoes its working binning in the final XF
    (xfproduct -scale, or AreTomo shift scaling). Applying tomo_ali_binning
    here again would scale the imported translations twice.
    """
    scope = float(parameters.get("scope_pixel") or 0)
    data_bin = float(parameters.get("data_bin") or 1)
    if not np.all(np.isfinite([scope, data_bin])) or min(scope, data_bin) <= 0:
        raise ValueError("Positive scope_pixel and data_bin are required for TOMO export")
    sampling = 1
    if _movie_data_extension(parameters) == ".eer":
        sampling = int(parameters.get("movie_eer_reduce") or 1)
        if sampling not in (1, 2, 4):
            raise ValueError("EER sampling must be 1, 2 or 4")
    return scope * data_bin / sampling


def _native_pick_binning(parameters):
    """Binning of the reconstructed tomogram nextpyp box/spk picks live in."""
    binning = parameters.get("tomo_rec_binning")
    if not binning:
        for root in project_params.iter_data_ancestor_roots(
            parameters.get("data_parent") or ""
        ):
            if not root:
                continue
            parent = project_params.load_parameters(root)
            if not parent or parent == 0:
                continue
            if parent.get("tomo_rec_binning"):
                binning = parent["tomo_rec_binning"]
                break
    binning = float(binning or 1)
    if not np.isfinite(binning) or binning <= 0:
        raise ValueError("Positive finite tomo_rec_binning is required for TOMO export")
    return binning


def _native_pick_coords_angpix(parameters):
    """Pixel size (Å) of native particle coordinates exported to Warp matching STARs.

    nextpyp box/spk picks live in the reconstructed tomogram frame
    (``tomo_rec_binning``), not the unbinned / alignment pixel size.
    """
    scope = parameters.get("scope_pixel")
    if not scope:
        raise ValueError("scope_pixel is required for Warp particle export")

    return _native_alignment_angpix(parameters) * _native_pick_binning(parameters)


def _warp_export_parfile(parameters, *, create_if_missing=True):
    """Locate the CSP parfile holding the poses to export.

    Same convention as the native export in ``particle_cspt.csp_merge``: the
    alignments come from the iteration before the current one. Falls back to the
    highest numbered archive so the export still works when ``refine_iter`` is
    missing from the Warp job parameters.

    Particle stack extraction uses the upstream block's refined ``.bz2`` when
    one exists. Only when the parent has no CSP archive is a first-iter
    ``_r01_01.bz2`` built from ``*_original_volumes.txt``.
    """
    # Absolute, because decompression runs from the local scratch directory.
    maps_dir = (Path("frealign") / "maps").resolve()
    data_set = parameters["data_set"]

    from pyp.extract.tomo_extract import (
        is_stack_extract_block,
        picker_initial_archive,
        stack_extract_alignment_archive,
        write_extract_parfile_from_volumes,
    )

    if is_stack_extract_block(parameters):
        upstream = stack_extract_alignment_archive(parameters)
        if upstream:
            return upstream
        initial = picker_initial_archive(parameters, create_if_missing)
        if initial:
            return initial

    refine_iter = parameters.get("refine_iter")
    if refine_iter:
        candidate = maps_dir / ("%s_r01_%02d.bz2" % (data_set, int(refine_iter) - 1))
        if candidate.is_file():
            return candidate

    archives = sorted(maps_dir.glob(f"{data_set}_r01_[0-9][0-9].bz2"))
    if archives:
        return archives[-1]

    if create_if_missing and is_stack_extract_block(parameters):
        return write_extract_parfile_from_volumes(parameters)

    raise FileNotFoundError(
        f"Cannot find a CSP parfile in {maps_dir} to read particle alignments from; "
        "the Warp export needs refined poses from an upstream refinement"
    )


def _resolve_native_pkl_path(parameters, micrograph, upstream_only=False):
    """Find the pickle metadata for one tilt series.

    By default the block's own ``pkl/`` wins. ``upstream_only`` skips it and reads
    from the data ancestors: blocks such as MissAlign write their refined result
    back into their own ``pkl/``, so re-running them would otherwise start from
    the previous run's output instead of the upstream alignment.
    """
    local = Path(f"pkl/{micrograph}.pkl")
    if not upstream_only:
        if local.is_file():
            return local
        found = project_params.find_in_data_ancestors(
            parameters.get("data_parent"), "pkl", f"{micrograph}.pkl"
        )
        return Path(found) if found and Path(found).is_file() else None

    # iter_data_ancestor_roots() yields the current block first; skip it explicitly
    # (compare resolved paths: the same folder is reachable via /nfs and /fastrs).
    here = Path.cwd().resolve()
    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent")):
        if not root or Path(root).resolve() == here:
            continue
        candidate = Path(root) / "pkl" / f"{micrograph}.pkl"
        if candidate.is_file():
            return candidate
    return None


def _find_native_sidecar_file(parameters, micrograph, suffix, subdirs=("ali", "mrc")):
    for subdir in subdirs:
        found = project_params.find_in_data_ancestors(
            parameters.get("data_parent"), subdir, f"{micrograph}.{suffix}"
        )
        if found:
            return Path(found)
    local = Path(f"{micrograph}.{suffix}")
    return local if local.is_file() else None


def _load_native_tilt_series_metadata(parameters, micrograph, upstream_only=False):
    """Load native alignment/CTF metadata for one tilt series."""
    pkl_path = _resolve_native_pkl_path(parameters, micrograph, upstream_only=upstream_only)
    if pkl_path is None:
        raise FileNotFoundError(
            f"Cannot find pickle metadata for native Warp export: {micrograph}"
        )

    meta = LocalMetadata(str(pkl_path), is_spr=False)
    if "ali" not in meta.data:
        xf_path = _find_native_sidecar_file(parameters, micrograph, "xf")
        if xf_path is None:
            raise FileNotFoundError(
                f"Cannot find IMOD alignment transforms for {micrograph} "
                "(expected ali/{name}.xf or metadata in pkl)"
            )
        ali = np.loadtxt(xf_path, ndmin=2, dtype=float)
        meta.data["ali"] = ali

    if "tlt" not in meta.data:
        tlt_path = _find_native_sidecar_file(parameters, micrograph, "tlt")
        if tlt_path is None:
            raise FileNotFoundError(
                f"Cannot find tilt angles for {micrograph} "
                "(expected ali/{name}.tlt or metadata in pkl)"
            )
        tlt = np.loadtxt(tlt_path, ndmin=1, dtype=float)
        meta.data["tlt"] = tlt.reshape(-1, 1)

    if "ctf" not in meta.data:
        def_path = _find_native_sidecar_file(parameters, micrograph, "def")
        if def_path is not None:
            meta.data["ctf"] = np.loadtxt(def_path, ndmin=2, dtype=float)

    return meta


def _write_imod_alignment_files(xf_path, tlt_path, ali, tlt):
    ali = np.asarray(ali, dtype=float)
    tlt = np.asarray(tlt, dtype=float).reshape(-1)
    if ali.ndim == 1:
        ali = ali.reshape(1, -1)
    if ali.shape[0] != tlt.shape[0]:
        count = min(ali.shape[0], tlt.shape[0])
        ali = ali[:count]
        tlt = tlt[:count]

    if ali.shape[1] >= 6:
        xf = ali[:, :6]
    else:
        raise ValueError(f"Expected 6 IMOD transform columns, got shape {ali.shape}")

    xf_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(xf_path, xf, fmt="%13.7f")
    np.savetxt(tlt_path, tlt, fmt="%13.7f")


def _nearest_rigid_2x2(matrices):
    """Project each 2x2 matrix to the nearest rotation (SVD / polar factor)."""
    out = np.empty_like(matrices)
    for index, matrix in enumerate(matrices):
        u, _s, vh = np.linalg.svd(matrix)
        rigid = u @ vh
        if np.linalg.det(rigid) < 0:
            u = u.copy()
            u[:, -1] *= -1
            rigid = u @ vh
        out[index] = rigid
    return out


def _stage_native_imod_alignments(parameters, *, require_rigid=True, upstream_only=False):
    """Write native IMOD .xf/.tlt files for Warp ts_import_alignments.

    CSP-refined tilt angles and shifts from the extended parfile are folded into
    the staged alignments when a CSP archive is available (same convention as
    native ``meta2Star``). After pure Pre-processing there is no archive; then
    only the pickle alignments are written, which is what MissAlign and other
    tilt-series-only Warp consumers need.

    When ``require_rigid`` is False (MissAlign), near-rigid preprocess transforms
    are snapped to the nearest rotation instead of aborting on a tiny residual.

    ``upstream_only`` (MissAlign) ignores this block's own ``pkl/``, which holds the
    previous run's refined alignment, so every run starts from the upstream block.
    """
    imagelist = _read_native_imagelist(parameters)
    if not imagelist:
        raise FileNotFoundError(
            "Cannot find tilt-series imagelist for native Warp alignment import"
        )

    try:
        _particles, tilts_by_series, _images, _ = _read_refined_bundle(parameters)
    except FileNotFoundError:
        logger.info(
            "No CSP parfile available; staging native IMOD alignments without "
            "CSP-refined tilt geometry"
        )
        tilts_by_series = {}
    pixel_size = _native_alignment_angpix(parameters)
    if pixel_size <= 0:
        raise ValueError("scope_pixel is required to stage refined IMOD alignments")

    WARP_NATIVE_ALIGNMENTS_DIR.mkdir(parents=True, exist_ok=True)
    refined_series = 0
    for micrograph in imagelist:
        meta = _load_native_tilt_series_metadata(
            parameters, micrograph, upstream_only=upstream_only
        )
        ali = meta.data["ali"]
        tlt = meta.data["tlt"]
        if hasattr(ali, "columns"):
            ali_cols = ["m00", "m01", "m02", "m03", "dx", "dy"]
            if all(col in ali.columns for col in ali_cols):
                ali = ali[ali_cols].to_numpy()
            else:
                ali = ali.to_numpy()
        elif hasattr(ali, "to_numpy"):
            ali = ali.to_numpy()
        if hasattr(tlt, "columns") and "tilt_angle" in tlt.columns:
            tlt = tlt["tilt_angle"].to_numpy()
        elif hasattr(tlt, "to_numpy"):
            tlt = tlt.to_numpy()
        if hasattr(tlt, "shape") and len(tlt.shape) == 2 and tlt.shape[1] == 1:
            tlt = tlt[:, 0]
        ali = np.asarray(ali, dtype=float).copy()
        tlt = np.asarray(tlt, dtype=float).reshape(-1).copy()

        if not np.all(np.isfinite(ali)) or not np.all(np.isfinite(tlt)):
            raise ValueError(f"Native alignments must be finite: {micrograph}")
        if len(ali) != len(tlt):
            raise ValueError(f"Alignment/tilt counts disagree for {micrograph}")
        matrices = ali[:, :4].reshape(-1, 2, 2)
        residual = np.max(np.abs(matrices @ matrices.transpose(0, 2, 1) - np.eye(2)))
        dets_ok = bool(np.all(np.linalg.det(matrices) > 0))
        if not np.isfinite(residual) or not dets_ok:
            raise ValueError(
                f"Warp fresh export requires rigid native alignments: {micrograph} "
                f"(residual {residual:g})"
            )
        if residual > 1e-5:
            if require_rigid:
                raise ValueError(
                    f"Warp fresh export requires rigid native alignments: {micrograph} "
                    f"(residual {residual:g})"
                )
            logger.warning(
                "Snapping near-rigid native alignments for %s to nearest rotation "
                "(residual %g)",
                micrograph,
                residual,
            )
            matrices = _nearest_rigid_2x2(matrices)
            ali[:, :4] = matrices.reshape(-1, 4)
        series_tilts = tilts_by_series.get(micrograph) or {}
        scanords = None
        if "order" in meta.data:
            order = meta.data["order"]
            if hasattr(order, "to_numpy"):
                scanords = np.asarray(order).reshape(-1)
            else:
                scanords = np.asarray(order).reshape(-1)

        if series_tilts:
            for index in range(min(len(ali), len(tlt))):
                scanord = scanords[index] if scanords is not None else index
                tilt_obj = _tilt_from_extended(series_tilts, scanord)
                if tilt_obj is None:
                    continue
                ali[index, 4] -= float(tilt_obj.shift_x) / pixel_size
                ali[index, 5] -= float(tilt_obj.shift_y) / pixel_size
                tlt[index] = float(tilt_obj.angle)
            refined_series += 1

        series_dir = WARP_NATIVE_ALIGNMENTS_DIR / micrograph
        _write_imod_alignment_files(
            series_dir / f"{micrograph}.xf",
            series_dir / f"{micrograph}.tlt",
            ali,
            tlt,
        )

    logger.info(
        "Staged native IMOD alignments for %d tilt series under %s "
        "(%d with CSP-refined tilt geometry)",
        len(imagelist),
        WARP_NATIVE_ALIGNMENTS_DIR,
        refined_series,
    )



def _import_native_alignments_to_warp(parameters):
    """Import native IMOD alignments into Warp tilt-series metadata."""
    angpix = _native_alignment_angpix(parameters)
    # Do not pass --input_norawdata: Warp then enumerates warp_tiltseries/*.xml and
    # constructs Movie items, causing InvalidCastException in ts_import_alignments.
    _run_warptools_command(
        f"{get_warptools_path()}WarpTools ts_import_alignments"
        f" --settings {WARP_EXPORT_SETTINGS}"
        f" --alignments {WARP_NATIVE_ALIGNMENTS_DIR}"
        f" --alignment_angpix {angpix}"
    )


def _native_crop_frame_offset(parameters, image_size):
    """Offset ``(dx, dy)`` in unbinned pixels from pyp's binned crop frame to the raw image.

    CSP crops from the tilt series downsampled with IMOD ``newstack -ftreduce B``
    (``extract.extract_particles_mpi`` -> ``downsample_stack``), and the cisTEM
    ``ORIGINAL_*_POSITION`` / ``*_SHIFT`` describe positions in that binned image
    as ``B * (binned index)``. IMOD's Fourier reduction keeps the image centre in
    IMOD's pixel-edge convention, so binned pixel ``j`` holds the raw content at
    index ``B*j + (B-1)/2``, plus another ``B/2`` when the reduced size is odd
    (the centre then falls on a pixel centre instead of a pixel edge). Warp
    resamples and crops in the raw index frame, so its crops have to be moved by
    this constant for the particle to sit where pyp's refinement put it.
    Measured on K3 4092x5760 data with ``B=4``: ``(3.5, 1.5)`` px.

    When ``n/B`` is not an integer IMOD also rescales by ``round(n/B)/(n/B)``;
    that part cannot be expressed as a per-tilt offset and is only logged.
    """
    binning = int(round(float(parameters.get("extract_bin") or 1)))
    if binning <= 1 or image_size is None:
        return 0.0, 0.0
    offsets = []
    for size in image_size[:2]:
        reduced = int(math.floor(float(size) / binning + 0.5))
        offset = (binning - 1) / 2.0
        if reduced % 2 == 1:
            offset += binning / 2.0
        offsets.append(offset)
    return offsets[0], offsets[1]


def _shift_warp_axis_offsets(xml_path, dx_angstrom, dy_angstrom):
    """Add a constant (Å, image frame) to every ``AxisOffsetX/Y`` entry of a Warp XML."""
    import xml.etree.ElementTree as ET

    tree = ET.parse(xml_path)
    root = tree.getroot()
    count = 0
    for tag, delta in (("AxisOffsetX", dx_angstrom), ("AxisOffsetY", dy_angstrom)):
        node = root.find(tag)
        if node is None or not (node.text or "").strip():
            raise ValueError(f"{xml_path} has no {tag} entries after alignment import")
        values = [float(v) + delta for v in node.text.split()]
        node.text = "\n".join(f"{v:.6g}" for v in values)
        count = len(values)
    tree.write(xml_path, encoding="utf-8", xml_declaration=True)
    return count


def _apply_native_crop_frame_offset_to_warp(parameters):
    """Move Warp's per-tilt image offsets into pyp's binned crop frame.

    Must run after :func:`_import_native_alignments_to_warp`, which rewrites the
    ``AxisOffset`` entries from the staged ``.xf`` every export.
    """
    imagelist = _read_native_imagelist(parameters)
    initial_bin = _initial_native_image_binning(parameters)
    if initial_bin is not None:
        particles, tilts, images, _ = _read_refined_bundle(parameters)
        for series in imagelist:
            if not particles.get(series):
                logger.info("%s: no initial parent poses; nothing to validate", series)
                continue
            if series not in images:
                raise ValueError(f"Missing per-image metadata for initial native series {series}")
            meta = _load_native_tilt_series_metadata(parameters, series)
            cameras, offsets, _ = read_warp_geometry(WARP_TILTSERIES_DIR / f"{series}.xml")
            count, largest = _validate_initial_native_image_rows(
                images[series], particles[series], cameras, offsets,
                _native_scan_order(meta, len(cameras)), _native_image_size(parameters, series, meta),
                _native_tomo_dimensions_pixels(parameters, meta), _native_alignment_angpix(parameters),
                initial_bin)
            logger.info("%s: validated %d initial raw-image positions (max %.5g px)",
                        series, count, largest)
        # Fresh Warp images are cropped at raw geometric centres. Do not copy
        # the old native stack's IMOD sampling phase into this extraction.
        return
    pixel = _native_alignment_angpix(parameters)
    if pixel <= 0:
        raise ValueError("scope_pixel is required to place Warp crops in pyp's frame")
    binning = int(round(float(parameters.get("extract_bin") or 1)))
    applied = {}
    for micrograph in imagelist:
        meta = _load_native_tilt_series_metadata(parameters, micrograph)
        image_size = _native_image_size(parameters, micrograph, meta)
        if image_size is None:
            logger.warning(
                "Cannot determine raw image size for %s; Warp crops stay in the raw index frame",
                micrograph,
            )
            continue
        dx, dy = _native_crop_frame_offset(parameters, image_size)
        if dx == 0 and dy == 0:
            continue
        if binning > 1:
            for size in image_size[:2]:
                if float(size) / binning != math.floor(float(size) / binning + 0.5):
                    logger.warning(
                        "%s: %d px is not a multiple of extract_bin=%d; IMOD rescales the "
                        "binned tilt series and Warp crops will drift by up to %.2f px "
                        "towards the image edges",
                        micrograph,
                        int(size),
                        binning,
                        abs(float(size) / binning - math.floor(float(size) / binning + 0.5))
                        * binning
                        / 2.0,
                    )
        xml_path = WARP_TILTSERIES_DIR / f"{micrograph}.xml"
        if not xml_path.is_file():
            raise FileNotFoundError(
                f"Warp tilt-series XML missing after alignment import: {xml_path}"
            )
        _shift_warp_axis_offsets(xml_path, dx * pixel, dy * pixel)
        applied[(dx, dy)] = applied.get((dx, dy), 0) + 1
    for (dx, dy), count in sorted(applied.items()):
        logger.info(
            "Moved Warp crop positions by (%.2f, %.2f) unbinned px (%.2f, %.2f Å) into pyp's "
            "extract_bin=%d crop frame for %d tilt series",
            dx,
            dy,
            dx * pixel,
            dy * pixel,
            binning,
            count,
        )


def _set_warp_ctf_grid(root, tag, values, depth):
    """Replace one constant-spatial CTF grid, retaining Warp's grid schema."""
    import xml.etree.ElementTree as ET

    existing = root.find(tag)
    if existing is not None:
        root.remove(existing)
    grid = ET.SubElement(root, tag, {
        "Width": "1", "Height": "1", "Depth": str(depth),
        "MarginX": "0", "MarginY": "0", "MarginZ": "0",
    })
    for index, value in enumerate(values):
        ET.SubElement(grid, "Node", {
            "X": "0", "Y": "0", "Z": str(index), "Value": f"{value:.7g}",
        })


def _set_warp_ctf_params(root, tag, values):
    """Replace CTF/OptionsCTF Params without discarding other XML children."""
    import xml.etree.ElementTree as ET

    block = root.find(tag)
    if block is None:
        block = ET.SubElement(root, tag)
    for param in block.findall("Param"):
        block.remove(param)
    for name, value in values.items():
        ET.SubElement(block, "Param", {"Name": name, "Value": str(value)})


def _inject_native_ctf_into_warp_xml(parameters, micrograph, ctf_values):
    """Write central U/V/astigmatism and microscope constants into fresh XML."""
    import xml.etree.ElementTree as ET

    xml_path = WARP_TILTSERIES_DIR / f"{micrograph}.xml"
    if not xml_path.is_file():
        raise FileNotFoundError(f"Warp tilt-series XML missing after alignment import: {xml_path}")
    ctf_values = np.asarray(ctf_values, dtype=float)
    if (ctf_values.ndim != 2 or not len(ctf_values) or ctf_values.shape[1] < 3
            or not np.all(np.isfinite(ctf_values))):
        raise ValueError(f"Unexpected native CTF shape for {micrograph}: {ctf_values.shape}")

    tree = ET.parse(xml_path)
    root = tree.getroot()
    mean_um = (ctf_values[:, 0] + ctf_values[:, 1]) / 20000
    # Warp halves this signed full U−V spread inside its image-axis CTF.
    spread_um = (ctf_values[:, 0] - ctf_values[:, 1]) / 10000
    angles = ctf_values[:, 2]
    for tag, values in (("GridCTF", mean_um), ("GridCTFDefocusDelta", spread_um),
                        ("GridCTFDefocusAngle", angles), ("GridCTFPhase", [])):
        _set_warp_ctf_grid(root, tag, values, len(ctf_values))

    microscope = {
        "Voltage": parameters.get("scope_voltage", 300),
        "Cs": parameters.get("scope_cs", 2.7),
        "Amplitude": parameters.get("scope_wgh", 0.07),
    }
    middle = len(ctf_values) // 2
    _set_warp_ctf_params(root, "CTF", {
        "Defocus": f"{mean_um[middle]:.7g}",
        "DefocusDelta": f"{spread_um[middle]:.7g}",
        "DefocusAngle": f"{angles[middle]:.7g}",
        "PhaseShift": "0", **microscope,
    })
    _set_warp_ctf_params(root, "OptionsCTF", {"DoPhase": "False", **microscope})
    root.set("CTFResolutionEstimate", str(parameters.get("ctf_max_res", 7)))
    tree.write(xml_path, encoding="utf-8", xml_declaration=True)


def _inject_native_ctf_for_warp_export(parameters, center_plane_fallback=False):
    """Transfer original input-image-center fits onto the estimated plane.

    Synthesized Warp averages are sections of the native motion-corrected
    tilt stack. CTFFIND used those per-movie averages before tilt alignment;
    their physical image centers coincide, including centered square padding.
    This route does not import externally cropped/resampled CTF references.

    ``center_plane_fallback`` (template matching, before any picks exist)
    places the specimen plane at the tomogram centre when no vir/box Z is known.
    """
    pixel = _native_alignment_angpix(parameters)
    binning = _native_pick_binning(parameters)
    for series in _read_native_imagelist(parameters):
        meta = _load_native_tilt_series_metadata(parameters, series)
        if "tomo" not in meta.data:
            raise ValueError(f"Missing actual native tomogram grid for {series}")
        if "ctf" not in meta.data:
            raise FileNotFoundError(f"Missing original native CTF fits for {series}")
        native = np.asarray(meta.data["ctf"], dtype=float)
        _ali, original_tilts = _native_ali_tlt_arrays(meta)
        if native.ndim != 2 or len(native) != len(original_tilts) or native.shape[1] < 4:
            raise ValueError(f"Expected angle/U/V/astigmatism fits for every {series} tilt")
        if not np.isfinite(native[:, :4]).all() or not np.isfinite(original_tilts).all():
            raise ValueError(f"Original CTF fits and tilt angles must be finite for {series}")
        if not np.allclose(native[:, 0], original_tilts, atol=1e-5, rtol=0):
            # Alignment can update tilt angles without changing image order.
            # The original CTFFIND section counters identify the fitted images.
            fits = meta.data.get("ctf_tilt", {})
            if not isinstance(fits, dict) or set(fits) != set(range(len(native))):
                raise ValueError(f"CTF/tilt angles differ and indexed original fits are missing for {series}")
            rows = [np.asarray(fits[index], dtype=float) for index in range(len(native))]
            if any(row.ndim != 2 or row.shape[0] != 1 or row.shape[1] < 4 for row in rows):
                raise ValueError(f"Invalid indexed original CTF fits for {series}")
            indexed = np.array([row[0, :4] for row in rows])
            # The .def writer rounds these original fit values to six decimals.
            if (not np.array_equal(indexed[:, 0], np.arange(len(native)))
                    or not np.allclose(indexed[:, 1:4], native[:, 1:4], atol=1e-6, rtol=0)):
                raise ValueError(f"Original CTF/frame identity disagrees for {series}")
            logger.info("%s: verified original CTF fits by image index; tilt angles differ by up to %.4g deg",
                        series, float(np.max(np.abs(native[:, 0] - original_tilts))))
        if "vir" in meta.data:
            coords = meta.data["vir"]
        else:
            # Match the original native plane estimator's input precedence.
            coordinates_file = _find_native_sidecar_file(parameters, series, "txt", subdirs=("mod",))
            coords = (np.loadtxt(coordinates_file, comments="particle_x", usecols=(0, 1, 2), ndmin=2)
                      if coordinates_file else meta.data.get("box"))
            if coords is None:
                from pyp.extract.tomo_extract import _load_series_coordinates, is_stack_extract_block

                if is_stack_extract_block(parameters):
                    coords = _load_series_coordinates(series, parameters, meta.data)
        coords = np.asarray(coords, dtype=float) if coords is not None else np.empty((0, 0))
        dimensions = _native_tomo_dimensions_pixels(parameters, meta)
        if coords.ndim != 2 or not len(coords) or coords.shape[1] < 3 or not np.all(np.isfinite(coords[:, 2])):
            if not center_plane_fallback:
                raise ValueError(f"Missing native specimen-plane estimate (vir/box Z) for {series}")
            logger.info("%s: no specimen-plane estimate; assuming the tomogram centre for CTF", series)
            height = 0.0
        else:
            height = (dimensions[2] / 2 - binning * (coords[:, 2].min() + coords[:, 2].max()) / 2) * pixel
        cameras, offsets, inverted = read_warp_geometry(WARP_TILTSERIES_DIR / f"{series}.xml")
        if len(cameras) != len(native) or inverted != _export_ctf_handedness(parameters):
            raise ValueError(f"Warp/native tilt count or CTF hand disagrees for {series}")
        corrected = native[:, 1:4].copy()
        for index, (camera, offset) in enumerate(zip(cameras, offsets)):
            corrected[index, :2] = ctf_at_tomogram_center(
                native[index, 1:3], camera, offset, height,
                _relion_tomo_hand(parameters), fit_image_position=(0., 0.),
            )
        _inject_native_ctf_into_warp_xml(parameters, series, corrected)


def _prepare_native_warp_tiltseries_for_export(parameters):
    """Convert native alignment/CTF metadata to Warp format without rerunning etomo/CTF."""
    _ensure_native_warp_tiltseries_xml(parameters)
    _stage_native_imod_alignments(parameters)
    _import_native_alignments_to_warp(parameters)
    _apply_native_crop_frame_offset_to_warp(parameters)
    _maybe_set_warp_defocus_hand_for_export(parameters)
    _inject_native_ctf_for_warp_export(parameters)


def _sync_native_warp_sampling(parameters, imagelist):
    """Check same-center source images and set the common Warp physical grid.

    Raw movies use detector sampling; a single-frame stack fallback uses
    imported-image sampling. The native-derived averages must cover the same
    physical image. Mixing these source samplings in one M source is unsupported.
    """
    import xml.etree.ElementTree as ET

    pixels = set()
    native_dimensions = []
    native_pixel = _native_alignment_angpix(parameters)
    detector_pixel = float(parameters["scope_pixel"])
    for series in imagelist:
        meta = _load_native_tilt_series_metadata(parameters, series)
        native_dimensions.append(_native_tomo_dimensions_pixels(parameters, meta))
        native_size = np.array(_native_image_size(parameters, series, meta), dtype=float)
        root = ET.parse(WARP_TILTSERIES_DIR / f"{series}.xml").getroot()
        paths = root.findtext("MoviePath", "").split()
        order = np.asarray(meta.data.get("order", [])).reshape(-1)
        if len(order) != len(paths) or len(set(order)) != len(paths):
            raise ValueError(f"Missing or ambiguous native acquisition-to-stack order for {series}")
        if len(paths) != len(_native_ali_tlt_arrays(meta)[1]):
            raise ValueError(f"Missing Warp/native image association for {series}")
        for path in paths:
            movie = WARP_TOMOSTAR_DIR / path
            if movie.suffix.lower() == ".eer":
                # Compare physical detector pixels, independent of IMOD's EER default.
                command = (f"IMOD_READ_EER_SUPER_RES=0 {get_imod_path()}/bin/header"
                           f" -size {shlex.quote(str(movie))}")
                output, _ = local_run.run_shell_command(command, log_level=logging.NOTSET)
                try:
                    dimensions = np.asarray(output.split(), dtype=int)
                    if dimensions.shape != (3,) or np.any(dimensions <= 0):
                        raise ValueError("Expected three positive image dimensions")
                except ValueError as error:
                    raise ValueError(f"Cannot read EER detector dimensions: {movie}") from error
                raw_size = dimensions[:2].astype(float)
            else:
                raw_size = np.array(_mrc_header_dims(movie)[:2] if _is_mrc_image(movie)
                                    else get_image_dimensions(str(movie))[:2], dtype=float)
            average = WARP_FRAMESERIES_DIR / "average" / _frame_average_mrc_name(path)
            average_size = np.array(_mrc_header_dims(average)[:2], dtype=float)
            if not np.array_equal(average_size, native_size):
                raise ValueError(f"Warp average does not match the native CTF image grid: {average}")
            if np.array_equal(raw_size, native_size) and movie.suffix.lower() != ".eer":
                pixel = native_pixel
            elif np.allclose(raw_size * detector_pixel, native_size * native_pixel, atol=1e-6, rtol=0):
                pixel = detector_pixel
            else:
                raise ValueError(f"Warp movie/average physical extents disagree: {movie}")
            pixels.add(pixel)
    if len(pixels) != 1:
        raise ValueError("One Warp/M source requires a consistent movie-header sampling")
    pixel = pixels.pop()
    # Enclose every physical extent in one integer coordinate grid. Keep
    # each series' unrounded native extent for particle and CTF centering.
    dimensions = np.ceil(np.max(native_dimensions, axis=0) * (native_pixel / pixel))
    tree = ET.parse(WARP_EXPORT_SETTINGS)
    for name, value in zip(("PixelSize", "DimensionsX", "DimensionsY", "DimensionsZ"), [pixel, *dimensions]):
        tree.getroot().find(f".//Param[@Name='{name}']").set("Value", f"{value:.9g}")
    tree.write(WARP_EXPORT_SETTINGS, encoding="utf-8", xml_declaration=True)
    parameters["mcore_warp_tomo_dimensions"] = "x".join(f"{value:g}" for value in dimensions)


def prepare_warp_export_particles(parameters):
    """Stage Warp assets and matching STAR inputs before ts_export_particles."""
    from pyp.extract.tomo_extract import is_stack_extract_block

    if is_stack_extract_block(parameters) and parameters.get("extract_ctf_handedness") is not None:
        # Stack extraction owns this choice; CSP consumes its working alias.
        parameters["csp_ctf_handedness"] = as_bool(parameters["extract_ctf_handedness"])
    settings_path = Path(WARP_EXPORT_SETTINGS)

    preprocess_root = _find_native_preprocess_root(parameters)
    if preprocess_root is not None:
        _merge_preprocess_parameters(parameters, preprocess_root)

    if not settings_path.exists() or not WARP_TOMOSTAR_DIR.is_dir():
        if generate_native_warp_assets(parameters) is None:
            raise FileNotFoundError(
                "Cannot generate Warp tilt-series assets from native preprocess"
            )
    _ensure_native_warp_tiltseries_xml(parameters)
    _sync_native_warp_sampling(parameters, _read_native_imagelist(parameters))
    _prepare_native_warp_tiltseries_for_export(parameters)
    write_native_picks_to_warp_matching(parameters)

    if not list(WARP_MATCHING_DIR.glob(WARP_INPUT_PATTERN)):
        raise FileNotFoundError(
            f"No matching STAR files in {WARP_MATCHING_DIR} matching {WARP_INPUT_PATTERN}"
        )

    return parameters


def _warp_lexical_image_paths(tomostar_dir, movie_path):
    """Warp uses the lexical processing folder even when the movie is a symlink."""
    movie = Path(os.path.abspath(os.path.join(str(tomostar_dir), movie_path)))
    return movie, movie.parent / "average" / (movie.stem + ".mrc"), movie.parent / "mask" / (movie.stem + ".tif")


def _warp_padded_size(size, native_pixel, output_pixel):
    """Smallest nonshrinking native pixel width at an even Warp output size."""
    if size <= 0 or not np.isfinite([native_pixel, output_pixel]).all() or min(native_pixel, output_pixel) <= 0:
        raise ValueError("Image dimensions and sampling must be positive and finite")
    ratio = output_pixel / native_pixel
    # Integer UI bins are the ordinary case. Refuse fractional grids instead of
    # searching potentially unboundedly or silently changing the requested FOV.
    binning = round(ratio)
    if binning < 1 or not math.isclose(ratio, binning, abs_tol=1e-8, rel_tol=0):
        raise ValueError(f"Padded export requires integer native binning, got {ratio}")
    step = 2 * binning
    return ((size + step - 1) // step) * step


def _stage_warp_padded_series(series, source_tomostar_dir, source_xml, source_settings,
                 destination, native_pixel, output_pixel):
    """Write one proxy source and return settings and original image dimensions.

    Call one series at a time; don't reuse a destination. Original files are
    never written. Masks retain their original physical image extent; masks
    on a coarser grid are interpolated before adding the same image border.
    """
    import xml.etree.ElementTree as ET

    root = Path(destination)
    if root.exists():
        raise FileExistsError(root)
    read_warp_geometry(source_xml)  # Existing rigid native-geometry policy.
    tree = ET.parse(source_xml)
    tilt = tree.getroot()
    originals = (tilt.findtext("MoviePath") or "").split()
    if not originals:
        raise ValueError(f"No movie paths for {series}")
    originals_paths = [_warp_lexical_image_paths(source_tomostar_dir, item) for item in originals]
    shape = None
    for _, avg, mask in originals_paths:
        if not avg.is_file():
            raise FileNotFoundError(avg)
        if mask.exists() and not mask.is_file():
            raise ValueError(f"Invalid mask path {mask}")
        with avg.open("rb") as f:
            hdr = f.read(12)
        if len(hdr) != 12:
            raise ValueError(f"Short image header: {avg}")
        nx, ny, nz = np.frombuffer(hdr, dtype="<i4")
        if nz != 1 or min(nx, ny) <= 0:
            raise ValueError(f"Expected a single native average: {avg}")
        if shape is None:
            shape = (int(ny), int(nx))
        elif shape != (ny, nx):
            raise ValueError(f"Average dimensions vary within {series}")
    ny, nx = shape
    target_y, target_x = _warp_padded_size(ny, native_pixel, output_pixel), _warp_padded_size(nx, native_pixel, output_pixel)
    left, top = (target_x - nx) // 2, (target_y - ny) // 2
    right, bottom = target_x - nx - left, target_y - ny - top
    padding = ((top, bottom), (left, right))
    frames = root / "warp_frameseries"
    for directory in (frames, frames / "average", frames / "mask", root / "tomostar", root / "warp_tiltseries"):
        directory.mkdir(parents=True, exist_ok=True)
    proxy_movies = []
    for index, (_, avg, mask) in enumerate(originals_paths):
        proxy = frames / f"{series}_proxy_{index:05d}.mrc"
        data = np.asarray(mrc.read(str(avg)), dtype=np.float32)
        if data.shape != shape or not np.isfinite(data).all():
            raise ValueError(f"Invalid average pixels: {avg}")
        padded = np.pad(data, padding, mode="constant", constant_values=float(data.mean(dtype=np.float64)))
        mrc.write(padded, str(proxy), header={"xlen": target_x * native_pixel,
                                             "ylen": target_y * native_pixel,
                                             "zlen": native_pixel})
        os.link(proxy, frames / "average" / proxy.name)
        if mask.is_file():
            import tifffile
            from scipy.signal import resample

            image = np.asarray(tifffile.imread(mask), dtype=np.float32)
            if image.ndim != 2 or not np.all(np.isfinite(image)):
                raise ValueError(f"Expected a finite 2D Warp dirt mask: {mask}")
            if image.shape != shape:
                # Mask pixels span the original full-image physical extent.
                # Interpolate that field before adding the same border; Warp
                # retains its own final scaling and 0.7 binarization threshold.
                image = resample(resample(image, ny, axis=0), nx, axis=1)
            tifffile.imwrite(frames / "mask" / (proxy.stem + ".tif"), np.pad(image, padding))
        proxy_movies.append(f"../warp_frameseries/{proxy.name}")
    tilt.set("DataDirectory", str((root / "tomostar").absolute()))
    tilt.find("MoviePath").text = "\n".join(proxy_movies)
    for tag, delta in (("AxisOffsetX", (left - right) * native_pixel / 2),
                       ("AxisOffsetY", (top - bottom) * native_pixel / 2)):
        node = tilt.find(tag)
        values = [float(v) + delta for v in (node.text or "").split()]
        if len(values) != len(proxy_movies):
            raise ValueError(f"Wrong {tag} count in {source_xml}")
        node.text = "\n".join(f"{value:.9g}" for value in values)
    tree.write(root / "warp_tiltseries" / f"{series}.xml", encoding="utf-8", xml_declaration=True)
    original_star = Path(source_tomostar_dir) / f"{series}.tomostar"
    content = original_star.read_text(encoding="utf-8")
    for old, new in zip(originals, proxy_movies):
        if content.count(old) != 1:
            raise ValueError(f"Ambiguous tomostar path {old}")
        content = content.replace(old, new)
    (root / "tomostar" / original_star.name).write_text(content, encoding="utf-8")
    settings = ET.parse(source_settings)
    params = {node.get("Name"): node for node in settings.getroot().iter("Param")}
    source_pixel = float(params["PixelSize"].get("Value"))
    for axis in "XYZ":
        node = params["Dimensions" + axis]
        physical = float(node.get("Value")) * source_pixel
        size = physical / native_pixel
        integer = round(size)
        if not math.isclose(size, integer, abs_tol=1e-5, rel_tol=0):
            raise ValueError(f"Proxy volume {axis} is not integral: {size}")
        node.set("Value", str(integer))
    params["PixelSize"].set("Value", f"{native_pixel:.12g}")
    for name in ("CorrectGain", "CorrectDefects"):
        if name in params:
            params[name].set("Value", "False")  # Native averages are already corrected.
    params["DataFolder"].set("Value", str((root / "tomostar").absolute()))
    params["ProcessingFolder"].set("Value", str((root / "warp_tiltseries").absolute()))
    settings_path = root / "warp_tiltseries.settings"
    settings.write(settings_path, encoding="utf-8", xml_declaration=True)
    return settings_path, (nx, ny), (left, right, top, bottom)


def _warp_original_visibility(flags, centered_warp_position, cameras, offsets, image_size,
                        native_pixel, diameter, max_missing=5):
    """Intersect proxy flags with original Warp physical image bounds.

    cameras are P=HWH from read_warp_geometry; centered_warp_position is the
    matching STAR's physical position minus the original volume center.
    Apply before the cisTEM frame intersection. False means remove particle.
    """
    flags = np.asarray(flags, dtype=bool)
    if len(flags) != len(cameras) or len(flags) != len(offsets):
        raise ValueError("Tilt visibility and native geometry differ in length")
    h = np.diag([1., 1., -1.])
    center = np.asarray(image_size, dtype=float) * native_pixel / 2
    radius = diameter / 2
    valid = []
    for camera, offset in zip(cameras, offsets):
        xy = (h @ camera @ h @ centered_warp_position)[:2] + offset + center
        valid.append(bool(np.all(xy > radius) and np.all(xy < 2 * center - radius)))
    result = flags & valid
    return result, bool(result.any() and len(result) - result.sum() <= max_missing)


def _warp_padding_required(parameters, series_names=None):
    import xml.etree.ElementTree as ET

    box = int(parameters.get("extract_box") or 64)
    if box <= 0 or box % 2:
        raise ValueError("Warp particle export requires a positive even box")
    pixel = _native_alignment_angpix(parameters)
    output = _warp_export_output_angpix(parameters)
    for series in (series_names if series_names is not None else _read_native_imagelist(parameters)):
        root = ET.parse(WARP_TILTSERIES_DIR / f"{series}.xml").getroot()
        movie = root.findtext("MoviePath").split()[0]
        _, average, _ = _warp_lexical_image_paths(WARP_TOMOSTAR_DIR, movie)
        size = np.asarray(_mrc_header_dims(average)[:2]) * pixel / output
        if not np.allclose(size / 2, np.rint(size / 2), atol=1e-6, rtol=0):
            return True
    return False


def _warp_export_tables(path):
    """Read Warp's loop tables, including empty per-series particle tables."""
    tables, block, current = {}, None, None
    for line in Path(path).read_text().splitlines():
        value = line.strip()
        if value.startswith("data_"):
            block, current = value[5:], None
        elif value == "loop_":
            current = ([], [])
            tables[block] = current
        elif current is not None and value.startswith("_"):
            current[0].append(value.split()[0][1:])
        elif current is not None and value and not value.startswith("#"):
            row = value.split()
            if len(row) != len(current[0]):
                raise ValueError(f"Malformed Warp table {block}: {path}")
            current[1].append(row)
    return tables


def _write_warp_export_tables(path, tables, particles=False):
    text = "data_general\n\n_rlnTomoSubTomosAre2DStacks 1\n\n" if particles else ""
    for block, (columns, rows) in tables.items():
        text += f"data_{block}\n\nloop_\n"
        text += "".join(f"_{name} #{i + 1}\n" for i, name in enumerate(columns))
        text += "\n".join("  ".join(row) for row in rows) + "\n\n"
    Path(path).write_text(text, encoding="utf-8")


def _export_padded_warp_particles(parameters, series_names=None, coords_angpix=None):
    """Export one isolated series at a time, keeping original M assets intact."""
    import xml.etree.ElementTree as ET

    particle_tables, tomogram_tables = {}, {}
    source_dimensions, source_pixel = warp_coordinate_grid(WARP_EXPORT_SETTINGS)
    native_pixel = _native_alignment_angpix(parameters)
    output_pixel = _warp_export_output_angpix(parameters)
    scratch = Path(os.environ.get("PYP_SCRATCH") or tempfile.gettempdir())
    # PYP_SCRATCH is the scheduler's job scratch, not a retained second set of
    # full tilt images. Only extracted stacks/STARs leave each temporary tree.
    direct = series_names is not None
    for series in (series_names if direct else _read_native_imagelist(parameters)):
        matching = WARP_MATCHING_DIR / f"{series}_{WARP_PICK_SUFFIX}.star"
        if not matching.is_file():
            continue  # Same empty-series policy as the native export manager.
        original_xml = WARP_TILTSERIES_DIR / f"{series}.xml"
        root = ET.parse(original_xml).getroot()
        count = len(root.findtext("MoviePath").split())
        with tempfile.TemporaryDirectory(prefix="warp-export-", dir=scratch) as temporary:
            temporary = Path(temporary)
            settings, image_size, _padding = _stage_warp_padded_series(
                series, WARP_TOMOSTAR_DIR, original_xml, WARP_EXPORT_SETTINGS,
                temporary / "source", native_pixel, output_pixel)
            output = temporary / "relion" / "matching.star"
            output.parent.mkdir()
            ts_export_particles(parameters, settings=settings, input_pattern=matching.name,
                                output_star=output, max_missing_tilts=count,
                                coords_angpix=coords_angpix)
            parts = _warp_export_tables(output)
            tomos = _warp_export_tables(output.with_name("matching_tomograms.star"))
            oc, optics = parts["optics"]
            pc, rows = parts["particles"]
            gc, globals_ = tomos["global"]
            if len(optics) != 1 or len(globals_) != 1:
                raise ValueError(f"Expected one Warp optics/tomogram group for {series}")
            group = str(len(particle_tables.get("optics", ([], []))[1]) + 1)
            optics[0][oc.index("rlnOpticsGroup")] = group
            if "rlnOpticsGroupName" in oc:
                optics[0][oc.index("rlnOpticsGroupName")] = "opticsGroup" + group
            globals_[0][gc.index("rlnOpticsGroupName")] = "opticsGroup" + group
            dummy = Path("relion/dummy_tiltseries.mrc")
            dummy.parent.mkdir(exist_ok=True)
            shutil.copyfile(output.parent / "dummy_tiltseries.mrc", dummy)
            globals_[0][gc.index("rlnTomoTiltSeriesName")] = dummy.name

            mc, matching_rows = _read_star_loop_rows(matching, "")
            if direct:
                _validate_relion_warp_crop_slots(output, {series: len(matching_rows)},
                                                 temporary / "source" / "warp_tiltseries")
            matching_positions = np.array([[float(row[mc.index("rlnCoordinate" + axis)])
                                           for axis in "XYZ"] for row in matching_rows])
            matching_positions *= (coords_angpix if coords_angpix is not None
                                   else _native_pick_coords_angpix(parameters))
            matching_positions -= source_dimensions * source_pixel / 2
            cameras, offsets, _ = read_warp_geometry(original_xml)
            image_at, mask_at = pc.index("rlnImageName"), pc.index("rlnTomoVisibleFrames")
            kept = []
            for row in rows:
                index = int(row[pc.index("rlnTomoParticleId")]) - 1
                if index < 0 or index >= len(matching_positions):
                    raise ValueError(f"Warp particle ID does not match native picks: {series}")
                old = _visible_frame_flags(row[mask_at])
                flags, include = _warp_original_visibility(
                    old, matching_positions[index], cameras, offsets, image_size,
                    native_pixel, int(round(_warp_export_diameter(parameters))),
                    max_missing=count if direct else 5)
                if not include:
                    continue
                original = Path(row[image_at])
                if not original.is_absolute():
                    original = output.parent / original
                destination = WARP_TILTSERIES_DIR / "particleseries" / series / original.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                if _mrc_stack_depth(original) != sum(old):
                    raise ValueError(f"Warp stack depth and visibility disagree: {original}")
                shutil.copyfile(original, destination)
                keep = [i for i, frame in enumerate(np.flatnonzero(old)) if flags[frame]]
                if len(keep) != sum(old):
                    _keep_mrc_slices(destination, keep)
                row[mask_at] = "[" + ",".join("1" if f else "0" for f in flags) + "]"
                row[image_at] = os.path.relpath(destination, Path(WARP_INTERNAL_PARTICLES_STAR).parent)
                row[pc.index("rlnOpticsGroup")] = group
                kept.append(row)
            average = temporary / "source" / "warp_tiltseries" / "particleseries" / series
            for path in average.glob(f"{series}_*_average.mrcs"):
                destination = WARP_TILTSERIES_DIR / "particleseries" / series / path.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
            parts["particles"] = (pc, kept)
            for incoming, accumulated in ((parts, particle_tables), (tomos, tomogram_tables)):
                for block, (columns, values) in incoming.items():
                    if block in accumulated and accumulated[block][0] != columns:
                        raise ValueError(f"Warp STAR columns differ for block {block}")
                    accumulated.setdefault(block, (columns, []))[1].extend(values)
            logger.info("Padded Warp export %s: retained %d of %d particles in original bounds",
                        series, len(kept), len(rows))
    if not particle_tables:
        raise ValueError("No native matching particles for padded Warp export")
    _write_warp_export_tables(WARP_INTERNAL_PARTICLES_STAR, particle_tables, particles=True)
    _write_warp_export_tables(WARP_INTERNAL_TOMOGRAMS_STAR, tomogram_tables)


def _stage_relion_warp_assets(parameters, series_names):
    """Own export metadata/output folders; reuse upstream frame pixels read-only."""
    import xml.etree.ElementTree as ET

    from pyp.refine.relion import relion5

    # Child settings are derived output and may cover only an earlier selection.
    source_settings = None
    for root in relion5._tomo_data_ancestors(parameters):
        candidate = root / WARP_EXPORT_SETTINGS
        if candidate.is_file():
            source_settings = candidate
            break
    if source_settings is None:
        raise FileNotFoundError("RELION re-extraction requires upstream Warp settings")
    source_settings = Path(source_settings).resolve()
    source = source_settings.parent
    tree = ET.parse(source_settings)
    # Retain small source files before replacing inherited directory symlinks.
    files = {Path("warp_tiltseries.settings"): source_settings.read_bytes()}
    for series in series_names:
        for relative in (Path("tomostar") / f"{series}.tomostar",
                         Path("warp_tiltseries") / f"{series}.xml"):
            files[relative] = (source / relative).read_bytes()
    frames = (source / "warp_frameseries").resolve()
    if not frames.is_dir():
        raise FileNotFoundError(frames)
    for path in (WARP_ROOT, WARP_TOMOSTAR_DIR, WARP_TILTSERIES_DIR):
        if path.is_symlink():
            path.unlink()
        path.mkdir(parents=True, exist_ok=True)
    for relative, content in files.items():
        path = WARP_ROOT / relative
        if path.is_symlink():
            path.unlink()
        path.write_bytes(content)
    if not WARP_FRAMESERIES_DIR.exists():
        WARP_FRAMESERIES_DIR.symlink_to(frames, target_is_directory=True)
    outputs = WARP_TILTSERIES_DIR / "particleseries"
    if outputs.is_symlink():
        outputs.unlink()
    for name, directory in (("DataFolder", WARP_TOMOSTAR_DIR),
                            ("ProcessingFolder", WARP_TILTSERIES_DIR)):
        node = tree.getroot().find(f".//Param[@Name='{name}']")
        if node is None:
            raise ValueError(f"Warp settings lack {name}: {source_settings}")
        node.set("Value", str(directory.absolute()))
    tree.write(WARP_EXPORT_SETTINGS, encoding="utf-8", xml_declaration=True)


def _prepare_relion_warp_particles(parameters, opt_set):
    """Create compact Warp crop slots from the selected latest RELION rows."""
    import xml.etree.ElementTree as ET
    from pyp.refine.relion import relion5

    members = relion5._resolved_tomo_ios_members(opt_set)
    source = members["_rlnTomoParticlesFile"]
    columns, rows = _read_star_loop_rows(source, "particles")
    if not rows:
        raise ValueError(f"No selected tomography particles in {source}")
    by_series, identities = {}, set()
    # Refine3D output carries half labels and they must stay valid; 3D classification,
    # class selection and initial models have none, and a later refinement splits them
    has_halves = "rlnRandomSubset" in columns
    for row in rows:
        values = dict(zip(columns, row))
        series = _series_from_tomo_name(values["rlnTomoName"])
        particle_id = int(values["rlnTomoParticleId"])
        identity = (series, particle_id)
        if identity in identities or particle_id < 1:
            raise ValueError(f"Invalid or duplicate source particle ID: {identity}")
        identities.add(identity)
        if has_halves and float(values["rlnRandomSubset"]) not in (1, 2):
            raise ValueError(f"Source particle {identity} requires a valid RELION half label")
        center, _basis = relion_particle_pose(columns, row)
        values.update({"rlnCenteredCoordinate" + axis + "Angst": f"{value:.12g}"
                       for axis, value in zip("XYZ", center)})
        values.update({"rlnOrigin" + axis + "Angst": "0" for axis in "XYZ"})
        by_series.setdefault(series, []).append((values, center))
    _stage_relion_warp_assets(parameters, list(by_series))
    dimensions, coordinate_pixel = warp_coordinate_grid(WARP_EXPORT_SETTINGS)
    WARP_MATCHING_DIR.mkdir(parents=True, exist_ok=True)
    # A rerun's discarded series must not re-enter the input wildcard.
    for path in WARP_MATCHING_DIR.glob(WARP_INPUT_PATTERN):
        path.unlink()
    frame_counts = []
    for series, particles in by_series.items():
        xml = WARP_TILTSERIES_DIR / f"{series}.xml"
        count = len((ET.parse(xml).getroot().findtext("Angles") or "").split())
        if count < 1:
            raise ValueError(f"No Warp tilt frames for {series}")
        frame_counts.append(count)
        coords = []
        for values, center in particles:
            flags = _visible_frame_flags(values["rlnTomoVisibleFrames"])
            if len(flags) != count:
                raise ValueError(f"RELION/Warp frame count differs for {series}")
            position = dimensions / 2 + center * [1, 1, -1] / coordinate_pixel
            coords.append(dict(x=position[0], y=position[1], z=position[2],
                               rot=float(values["rlnAngleRot"]),
                               tilt=float(values["rlnAngleTilt"]),
                               psi=float(values["rlnAnglePsi"]), score=1.0))
        _write_warp_matching_star(WARP_MATCHING_DIR / f"{series}_{WARP_PICK_SUFFIX}.star",
                                  coords, f"{series}.tomostar")
    return columns, by_series, coordinate_pixel, max(frame_counts)


def _validate_relion_warp_crop_slots(particles_star, counts, processing_dir):
    """Only zero-visible worker rows may disappear in the Warp manager filter."""
    columns, rows = _read_star_loop_rows(particles_star, "particles")
    returned = {}
    for row in rows:
        series = _series_from_tomo_name(row[columns.index("rlnTomoName")])
        returned.setdefault(series, set()).add(int(row[columns.index("rlnTomoParticleId")]))
    for series, count in counts.items():
        worker_star = Path(processing_dir) / "particleseries" / series / f"{series}_temp.star"
        wc, worker_rows = _read_star_loop_rows(worker_star, "")
        slots = {}
        for row in worker_rows:
            slot = int(row[wc.index("rlnTomoParticleId")])
            if slot in slots:
                raise ValueError(f"Duplicate Warp worker slot: {series}/{slot}")
            slots[slot] = _visible_frame_flags(row[wc.index("rlnTomoVisibleFrames")])
        if set(slots) != set(range(1, count + 1)):
            raise ValueError(f"Warp worker did not report every selected crop slot: {series}")
        actual = returned.get(series, set())
        expected = {slot for slot, flags in slots.items() if any(flags)}
        if actual != expected:
            raise ValueError(f"Warp manager dropped eligible crop slots or added unknown rows: {series}; "
                             f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}")


def _restore_relion_warp_particles(parameters, source_columns, by_series):
    """Pair Warp row slots to source identity, pose, half and compact frame bytes."""
    path = Path("relion") / f"{parameters['data_set']}_particles.star"
    tables = _warp_export_tables(path)
    columns, rows = tables["particles"]
    # Crop-dependent columns regenerate; source alignment/class data stay paired.
    generated = {"rlnImageName", "rlnTomoVisibleFrames", "rlnOpticsGroup"}
    redundant = {"rlnCoordinate" + axis for axis in "XYZ"}
    output_columns = [name for name in columns if name not in redundant]
    output_columns += [name for name in source_columns
                       if name not in output_columns and name not in redundant]
    output_columns += ["rlnOrigin" + axis + "Angst" for axis in "XYZ"
                       if "rlnOrigin" + axis + "Angst" not in output_columns]
    restored, seen, excluded = [], set(), []
    for row in rows:
        values = dict(zip(columns, row))
        series = _series_from_tomo_name(values["rlnTomoName"])
        slot = int(values["rlnTomoParticleId"]) - 1
        if series not in by_series or slot < 0 or slot >= len(by_series[series]):
            raise ValueError(f"Unknown Warp extraction slot: {series}/{slot + 1}")
        key = (series, slot)
        if key in seen:
            raise ValueError(f"Duplicate Warp extraction slot: {key}")
        seen.add(key)
        original, _center = by_series[series][slot]
        old_flags = _visible_frame_flags(values["rlnTomoVisibleFrames"])
        allowed = _visible_frame_flags(original["rlnTomoVisibleFrames"])
        if len(old_flags) != len(allowed):
            raise ValueError(f"RELION/Warp frame count differs for {key}")
        flags = [visible and keep for visible, keep in zip(old_flags, allowed)]
        if not any(flags):
            excluded.append(original.get("rlnTomoParticleName", f"{series}/{original['rlnTomoParticleId']}"))
            continue  # Deliberate exclusion/zero full crops is an empty selection.
        stack = (path.parent / values["rlnImageName"]).resolve()
        if _mrc_stack_depth(stack) != sum(old_flags):
            raise ValueError(f"Warp compact stack and visibility disagree: {stack}")
        slices = [i for i, frame in enumerate(np.flatnonzero(old_flags)) if flags[frame]]
        if len(slices) != sum(old_flags):
            _keep_mrc_slices(stack, slices)
        values.update({name: value for name, value in original.items() if name not in generated})
        values["rlnTomoVisibleFrames"] = "[" + ",".join(str(int(f)) for f in flags) + "]"
        restored.append([values.get(name, "0") for name in output_columns])
    tables["particles"] = (output_columns, restored)
    _write_warp_export_tables(path, tables, particles=True)
    missing = [values.get("rlnTomoParticleName", f"{series}/{values['rlnTomoParticleId']}")
               for series, particles in by_series.items()
               for slot, (values, _center) in enumerate(particles) if (series, slot) not in seen]
    if missing:
        logger.info("Source particles excluded by Warp crop eligibility: %s", ", ".join(missing))
    if excluded:
        logger.info("Source particles excluded by retained frame selection: %s", ", ".join(excluded))
    return len(restored)


def export_relion_particles_to_warp(parameters, opt_set):
    """Re-extract RELION centers with original Warp W and corrected P output."""
    columns, by_series, coordinate_pixel, frame_count = _prepare_relion_warp_particles(parameters, opt_set)
    if Path(opt_set).parent.name == "Select3D" and (Path(opt_set).parent / "current").is_symlink():
        raise ValueError("The legacy Class Selection changed during export. Run Particle Stack Extraction again.")
    series_names = list(by_series)
    if _warp_padding_required(parameters, series_names=series_names):
        _export_padded_warp_particles(parameters, series_names=series_names,
                                      coords_angpix=coordinate_pixel)
    else:
        ts_export_particles(parameters, coords_angpix=coordinate_pixel,
                            max_missing_tilts=frame_count)
        _validate_relion_warp_crop_slots(WARP_INTERNAL_PARTICLES_STAR,
                                         {name: len(rows) for name, rows in by_series.items()},
                                         WARP_TILTSERIES_DIR)
    _finalize_warp_export_native_outputs(parameters)
    count = _restore_relion_warp_particles(parameters, columns, by_series)
    particles = Path("relion") / f"{parameters['data_set']}_particles.star"
    tomograms = Path("relion") / f"{parameters['data_set']}_tomograms.star"
    _overwrite_tomograms_with_native_matrices(parameters, tomograms, {})
    _reconcile_relion_coordinate_sampling(particles, tomograms)
    from pyp.extract.tomo_extract import finalize_warp_stack_extract

    if count:
        finalize_warp_stack_extract(parameters)
    logger.info("Warp re-extraction complete from latest RELION particles: %s", opt_set)


def export_particles_relion(parameters):
    """Export particles to Relion STAR via Warp ts_export_particles."""
    from pyp.extract.tomo_extract import should_launch_warp_export
    from pyp.refine.relion import relion5

    _enable_cuda_cache_disable()
    if should_launch_warp_export(parameters):
        opt_set = relion5._tomo_particle_optimisation_set(parameters)
        if opt_set is not None:
            export_relion_particles_to_warp(parameters, opt_set)
            return
    prepare_warp_export_particles(parameters)
    if _warp_padding_required(parameters):
        _export_padded_warp_particles(parameters)
    else:
        ts_export_particles(parameters)
    _finalize_warp_export_native_outputs(parameters)

    data_set = parameters["data_set"]
    for rel_path in (
        f"relion/{data_set}_particles.star",
        f"relion/{data_set}_tomograms.star",
        "relion/matching_optimisation_set.star",
    ):
        if not Path(rel_path).exists():
            raise FileNotFoundError(
                f"Warp particle export did not create required file: {rel_path}"
            )

    apply_native_poses_to_warp_export(parameters)

    try:
        from pyp.postprocess.relion_export_check import check_warp_export

        report = check_warp_export(Path("."), parameters=parameters, max_particles_per_series=100)
        logger.info("Warp export consistency check:\n%s", report.text())
    except Exception as exc:
        logger.warning("Warp export consistency check failed: %s", exc, exc_info=True)

    from pyp.extract.tomo_extract import finalize_warp_stack_extract, is_stack_extract_block

    if is_stack_extract_block(parameters):
        finalize_warp_stack_extract(parameters)

    logger.info("Warp particle export complete (native Relion layout)")


def _resolve_warp_export_particles_star(expected_path):
    """Return the particles STAR path, checking common Warp output locations."""
    expected_path = Path(expected_path)
    if expected_path.is_file():
        return expected_path

    candidates = [
        Path("matching.star"),
        Path("relion") / "matching.star",
        WARP_MATCHING_DIR / "relion" / "matching.star",
        WARP_MATCHING_DIR.parent / "relion" / "matching.star",
    ]
    for candidate in candidates:
        if candidate.is_file():
            expected_path.parent.mkdir(parents=True, exist_ok=True)
            if expected_path.exists():
                expected_path.unlink()
            candidate.rename(expected_path)
            logger.info("Found Warp export STAR at %s; moved to %s", candidate, expected_path)
            return expected_path
    return None


def ts_export_particles(parameters, *, settings=None, input_pattern=None,
                        output_star=None, max_missing_tilts=None, coords_angpix=None):
    
    """
    WarpTools - a collection of tools for EM data pre-processing
    Version 2.0.0
    Showing all available options for command ts_export_particles:
    ----------------------------------------------------------------------------Data import settings-----------------------------------------------------------------------------
    --settings                 REQUIRED Path to Warp's .settings file, typically located in the processing folder. Default file name is 'previous.settings'.
    --------------------------------------------------------------------STAR files with particle coordinates---------------------------------------------------------------------
    --input_star               Single STAR file containing particle poses to be exported
    --input_directory          Directory containing multiple STAR files each with particle poses to be exported
    --input_pattern            Default: *.star. Wildcard pattern to search for from the input directory
    -----------------------------------------------------------------------------Coordinate scaling------------------------------------------------------------------------------
    --coords_angpix            Pixel size for particles coordinates in input star file(s)
    --normalized_coords        Are coordinates normalised to the range [0, 1] (e.g. from Warp's template matching)
    -----------------------------------------------------------------------------------Output------------------------------------------------------------------------------------
    --output_star              REQUIRED STAR file for exported particles
    --output_angpix            REQUIRED Pixel size at which to export particles
    --box                      REQUIRED Output has this many pixels/voxels on each side
    --diameter                 REQUIRED Particle diameter in angstroms
    --relative_output_paths    Make paths in output STAR file relative to the location of the STAR file. They will be relative to the working directory otherwise.
    -----------------------------------------------------------------Export type (REQUIRED, mutually exclusive)------------------------------------------------------------------
    --2d                       Output particles as 2d image series centered on the particle (particle series)
    --3d                       Output particles as 3d images (subtomograms)
    -------------------------------------------------------------------------------Expert options--------------------------------------------------------------------------------
    --dont_normalize_input     Don't normalize the entire field of view in input 2D images after high-pass filtering
    --dont_normalize_3d        Don't normalize output particle volumes (only works with --3d)
    --n_tilts                  Number of tilt images to include in the output, images with the lowest overall exposure will be included first
    --max_missing_tilts        Default: 5. Particles not visible in more than this number of tilts will be excluded (only works with --2d)
    ------------------------------------------------------------------------------Work distribution------------------------------------------------------------------------------
    --device_list              Space-separated list of GPU IDs to use for processing. Default: all GPUs in the system
    --perdevice                Default: 1. Number of processes per GPU
    ---------------------------------------------------------------------Advanced data import & flow options---------------------------------------------------------------------
    --input_data               Overrides the list of input files specified in the .settings file. Accepts a space-separated list of files, wildcard patterns, or .txt files withone file name per line.
    --input_data_recursive     Enables recursive search for files matching the wildcard pattern specified in --input_data. Only applicable when processing and directories are separate. All file names must be unique.
    --input_processing         Specifies an alternative directory containing pre-processed results. Overrides the processing directory in the .settings file.
    --output_processing        Specifies an alternative directory to save processing results. Overrides the processing directory in the .settings file.
    --input_norawdata          Ignore the existence of raw data and look for XML metadata in the processing directory instead.
    --strict                   Ensures that progress report formatting stays the same across all tools.
    ----------------------------------------------------------------------Advanced remote work distribution----------------------------------------------------------------------
    --workers                  List of remote workers to be used instead of locally spawned processes. Formatted as hostname:port, separated by spaces
    """
    
    settings = settings or WARP_EXPORT_SETTINGS
    input_dir = WARP_MATCHING_DIR
    input_pattern = input_pattern or WARP_INPUT_PATTERN
    custom_output = output_star is not None
    output_star = Path(output_star or WARP_INTERNAL_PARTICLES_STAR)
    output_angpix = _warp_export_output_angpix(parameters)
    if coords_angpix is None:
        coords_angpix = _native_pick_coords_angpix(parameters)
    box = int(parameters.get("extract_box") or 64)
    diameter = _warp_export_diameter(parameters)
    perdevice = _warp_export_perdevice(parameters)

    os.makedirs("relion", exist_ok=True)
    diameter_int = int(round(float(diameter)))

    command = (
        f"{get_warptools_path()}WarpTools ts_export_particles"
        f" --settings {shlex.quote(str(settings))}"
        f" --input_directory {shlex.quote(str(input_dir))}"
        f" --input_pattern {shlex.quote(input_pattern)}"
        f" --2d"
        f" --coords_angpix {float(coords_angpix)}"
        f" --output_star {shlex.quote(str(output_star))}"
        f" --output_angpix {float(output_angpix)}"
        f" --box {int(box)}"
        f" --diameter {diameter_int}"
        f" --relative_output_paths"
        f" --device_list {_warp_device_list_arg(parameters)}"
        f" --perdevice {int(perdevice)}"
    )
    if max_missing_tilts is not None:
        command += f" --max_missing_tilts {int(max_missing_tilts)}"
    logger.info(
        "Warp ts_export_particles: box=%s output_angpix=%.6g coords_angpix=%.6g diameter=%s extract_bin=%s",
        box,
        output_angpix,
        coords_angpix,
        diameter_int,
        parameters.get("extract_bin"),
    )
    logger.info("Warp ts_export_particles: %s", command)
    _proc, output = _run_warptools_command(command)

    created = output_star.is_file() if custom_output else _resolve_warp_export_particles_star(output_star)
    if not created:
        tail = output[-4000:] if output else "(no output)"
        raise RuntimeError(
            f"Warp ts_export_particles did not create {output_star}. Output tail:\n{tail}"
        )
    
# 3D refinement

def create_population(parameters):

    """
    MTools 2.0.0+844343b6327c7775ae56e82e409e82da715c646d
    Copyright (C) 2025 MTools
    -d, --directory    Required. Path to the directory where the new population will be located. All future species will also go there, so make sure there is enough space.
    -n, --name         Required. Name of the new population.
    --help             Display this help screen.
    --version          Display version information.
    """
        
    command = f"{get_warptools_path(libs_first=True)}MTools create_population --directory m --name {parameters.get('data_set')}"
    _run_warptools_command(command)

def create_source(parameters):
    
    """
    MTools 2.0.0+844343b6327c7775ae56e82e409e82da715c646d
    Copyright (C) 2025 MTools
    -p, --population             Required. Path to the .population file to which to add the new data source.
    -s, --processing_settings    Required. Path to a .settings file used to pre-process the frame or tilt series this source should include; desktop Warp will usually generate a previous.settings file
    -n, --name                   Required. Name of the new data source.
    --nframes                    Maximum number of tilts or frames to use in refinements. Leave empty or set to 0 to use the maximum number available.
    --files                      Optional STAR file with a list of files to intersect with the full list of frame or tilt series referenced by the settings.
    -o, --output                 Optionally, override the default path where the .source file will be saved.
    --dont_version               If set, the source will not be versioned.
    --help                       Display this help screen.
    --version                    Display version information.
    """
    
    _run_warptools_command(_mtools_create_source_command(parameters))

def _mcore_relion_job(parameters):
    job = Path(parameters.get("mcore_relion_job", "job001"))
    if len(job.parts) != 1 or job.name == ".." or job.is_absolute():
        raise ValueError("M input job must name one directory under relion/Refine3D")
    return job.name


MCORE_RELION_STAGED = (
    "run_half1_class001_unfil.mrc",
    "run_half2_class001_unfil.mrc",
    "run_data.star",
    "run_class001.mrc",
)
MCORE_IMPORT_PENDING = Path("m/relion_import.pending.json")
MCORE_TOMO_BLOCKS = ("tomo-mcore-refine", "tomo_mcore_refine")
MCORE_SPA_BLOCKS = ("sp-mcore-refine", "spr_mcore_refine")
MCORE_BLOCKS = MCORE_TOMO_BLOCKS + MCORE_SPA_BLOCKS


def mcore_frame_series(parameters):
    """True when this M block refines single-particle frame series, not tilt series."""
    block = str(parameters.get("micromon_block") or "")
    if block in MCORE_SPA_BLOCKS:
        return True
    if block in MCORE_TOMO_BLOCKS:
        return False
    return parameters.get("data_mode") == "spr"


def _mcore_series_dir(parameters):
    """Warp processing folder that holds the M source and per-item XML."""
    return WARP_FRAMESERIES_DIR if mcore_frame_series(parameters) else WARP_TILTSERIES_DIR


def _is_materialized_file(path):
    """True when path is a readable regular file, not a symlink."""
    path = Path(path)
    if path.is_symlink():
        return False
    return path.is_file()


def _symlink_mcore_map_to_frealign(src, dst):
    """Symlink an M-core map under m/ into frealign/maps using a relative path."""
    src = Path(src).resolve()
    dst = Path(dst)
    if not src.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    symlink_relative(src, dst)


def _materialize_local_file(src, dst):
    """Copy or hardlink upstream data into the block dir for container-visible inputs."""
    src = Path(src).resolve()
    dst = Path(dst)
    if not src.is_file():
        raise FileNotFoundError(f"Upstream file not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _relion_refine3d_path(parameters, filename):
    job = _mcore_relion_job(parameters)
    return f"relion/Refine3D/{job}/{filename}"


def inherit_upstream_mcore_params(parameters):
    """Copy scope, particle, and M settings from upstream blocks when unset."""
    prefixes = (
        "mcore_",
        "scope_",
        "particle_",
        "data_",
        "ctf_",
        "tomo_rec_",
        "tomo_ext_",
    )
    for root in project_params.iter_data_ancestor_roots(
        parameters.get("data_parent") or ""
    ):
        if not root or not os.path.exists(root):
            continue
        parent_params = project_params.load_parameters(root)
        if not parent_params or parent_params == 0:
            continue

        for key, value in parent_params.items():
            if not key.startswith(prefixes):
                continue
            if key.startswith("mcore_"):
                # Loaded form values include False, zero and blank grid controls.
                if parameters.get(key) is None and value is not None:
                    parameters[key] = value
            elif key not in parameters or parameters.get(key) in (None, 0, "", "none"):
                if value not in (None, 0, "", "none"):
                    parameters[key] = value

        if not parameters.get("particle_rad"):
            for fallback in ("tomo_spk_rad", "tomo_pick_rad", "tomo_vir_rad"):
                if parent_params.get(fallback):
                    parameters["particle_rad"] = parent_params[fallback]
                    break

        if not parameters.get("mcore_species_diameter") and parameters.get("particle_rad"):
            parameters["mcore_species_diameter"] = 2 * parameters["particle_rad"]

    if _find_upstream_mcore_root(parameters) is not None:
        _ensure_mcore_species_name(parameters)

    job = _mcore_relion_job(parameters)
    relion_base = f"relion/Refine3D/{job}"
    defaults = {
        "mcore_relion_half1": f"{relion_base}/run_half1_class001_unfil.mrc",
        "mcore_relion_half2": f"{relion_base}/run_half2_class001_unfil.mrc",
        "mcore_relion_particles": f"{relion_base}/run_data.star",
    }
    for key, value in defaults.items():
        if not parameters.get(key):
            parameters[key] = value

    return parameters


def link_upstream_relion_refine3d(parameters):
    """Stage one complete owned Refine3D input set; retry every partial copy."""
    kind, root = _mcore_input_producer(parameters)
    if kind != "Refine3D":
        raise FileNotFoundError("First M setup requires a completed upstream Refine3D block")
    job = _mcore_relion_job(parameters)
    source = root / "relion" / "Refine3D" / job
    if not source.is_dir():
        jobs = sorted((root / "relion/Refine3D").glob("*/run_data.star"))
        jobs = [path.parent for path in jobs if root in path.resolve().parents]
        if len(jobs) != 1:
            raise FileNotFoundError(f"Cannot identify completed Refine3D job in {root}")
        source = jobs[0]
    from pyp.refine.relion import refinement_state

    for name in MCORE_RELION_STAGED:
        path = source / name
        if not path.is_file() or root not in path.resolve().parents:
            raise FileNotFoundError(f"Missing owned Refine3D input for M: {path}")
    completed = refinement_state.completed_source(source)
    inputs = {Path(entry["path"]).name: {"path": entry["path"], "sha256": entry["sha256"]}
              for entry in completed["outputs"]
              if Path(entry["path"]).name in MCORE_RELION_STAGED}
    dest_dir = Path("relion") / "Refine3D" / job
    receipt = dest_dir / "mcore_inputs.json"
    _use_mcore_staged_paths(parameters, dest_dir, inputs)
    # Auxiliary staging can leave any level as an inherited directory symlink.
    for path in (Path("relion"), Path("relion/Refine3D"), dest_dir):
        _materialize_mcore_warp_path(path)
    dest_dir.mkdir(parents=True, exist_ok=True)
    if _is_materialized_file(receipt):
        try:
            previous = json.loads(receipt.read_text())
        except ValueError:
            previous = None
        if previous == inputs and _mcore_staged_files_match(dest_dir, inputs):
            return
    # No caller may consume a partially replaced set as a completed staging.
    receipt.unlink(missing_ok=True)
    for name in MCORE_RELION_STAGED:
        _materialize_local_file(source / name, dest_dir / name)
    if not _mcore_staged_files_match(dest_dir, inputs):
        raise RuntimeError("Refine3D inputs changed during M staging; retry after Refine3D finishes")
    _validate_mcore_relion_inputs(dest_dir)
    with tempfile.TemporaryDirectory(prefix="m-stage-", dir=dest_dir) as tmp:
        temporary = Path(tmp) / receipt.name
        temporary.write_text(json.dumps(inputs, sort_keys=True), encoding="utf-8")
        temporary.replace(receipt)


def _use_mcore_staged_paths(parameters, directory, inputs):
    """Keep native consumers on the exact particles and halves authorized at Launch."""
    for key, name in zip(("mcore_relion_half1", "mcore_relion_half2", "mcore_relion_particles"),
                         MCORE_RELION_STAGED):
        local = directory / name
        configured = parameters.get(key)
        if configured and Path(configured).absolute() != local.absolute():
            if Path(configured).resolve() != Path(inputs[name]["path"]):
                raise ValueError(f"{key} must belong to the intended Refine3D producer")
        parameters[key] = str(local)


def _mcore_staged_files_match(directory, inputs):
    from pyp.refine.relion.initial_model import _fingerprint

    for name in MCORE_RELION_STAGED:
        path = directory / name
        if not _is_materialized_file(path) or _fingerprint(path)["sha256"] != inputs[name]["sha256"]:
            return False
    return True


def _validate_mcore_staged_relion(parameters):
    """The queued worker accepts only the complete, unchanged launch inputs."""
    directory = Path(_relion_refine3d_path(parameters, "run_data.star")).parent
    receipt = directory / "mcore_inputs.json"
    if directory.resolve() != directory.absolute() or not _is_materialized_file(receipt):
        raise ValueError("First M inputs were not completely staged; rerun the M Launch job")
    try:
        recorded = json.loads(receipt.read_text())
        if set(recorded) != set(MCORE_RELION_STAGED):
            raise ValueError("Missing staged inputs")
        paths = [Path(recorded[name]["path"]) for name in MCORE_RELION_STAGED]
        if (len({path.parent for path in paths}) != 1
                or any(path.name != name for path, name in zip(paths, MCORE_RELION_STAGED))):
            raise ValueError("Mixed Refine3D producers")
        matches = _mcore_staged_files_match(directory, recorded)
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("Incomplete first M input receipt; rerun the M Launch job") from exc
    if not matches:
        raise ValueError("Incomplete first M setup: staged input changed after launch; rerun the M Launch job")
    _use_mcore_staged_paths(parameters, directory, recorded)
    return recorded


def _validate_mcore_relion_inputs(directory):
    """Require paired maps and a nonempty uniquely identified split population."""
    directory = Path(directory)
    _validate_mcore_relion_maps(directory)
    _validate_mcore_tomo_particles(directory)


def _validate_mcore_relion_maps(directory):
    """Require staged Refine3D maps on one physical grid, complete and nonempty."""
    directory = Path(directory)
    grid = None
    for name in MCORE_RELION_STAGED:
        path = directory / name
        if path.suffix != ".mrc":
            continue
        header = mrc.readHeaderFromFile(str(path))
        shape, pixel = _mcore_mask_grid(path)
        frame = tuple(header[key] for key in (
            "mapc", "mapr", "maps", "nxstart", "nystart", "nzstart",
            "xorigin", "yorigin", "zorigin"))
        if grid is not None and (shape != grid[0] or not np.isclose(pixel, grid[1]) or frame != grid[2]):
            raise ValueError(f"Refine3D maps for M do not share one physical grid: {directory}")
        grid = shape, pixel, frame
        with path.open("rb") as handle:
            handle.seek(1024 + int(header["nsymbt"]))
            signal = False
            for _ in range(int(header["nz"])):
                count = int(header["nx"]) * int(header["ny"])
                values = np.fromfile(handle, dtype=header["dtype"], count=count)
                if len(values) != count or not np.isfinite(values).all():
                    raise ValueError(f"Incomplete or nonfinite Refine3D map for M: {path}")
                signal = signal or np.any(values != 0)
        if not signal:
            raise ValueError(f"Empty Refine3D map for M: {path}")


def _validate_mcore_tomo_particles(directory):
    """Tilt-series Refine3D particles need unique identities and both halves."""
    directory = Path(directory)
    columns, rows = _read_star_loop_rows(directory / "run_data.star", "particles")
    required = ("rlnTomoName", "rlnTomoParticleId", "rlnRandomSubset")
    if not rows or not set(required).issubset(columns):
        raise ValueError(f"Refine3D input for M needs identified particles and established halves: {directory}")
    identities, halves = set(), set()
    for row in rows:
        values = dict(zip(columns, row))
        identity = (_series_from_tomo_name(values["rlnTomoName"]), int(values["rlnTomoParticleId"]))
        if identity in identities or identity[1] < 1 or values["rlnRandomSubset"] not in ("1", "2"):
            raise ValueError(f"Invalid Refine3D particle identity/half for M: {identity}")
        identities.add(identity)
        halves.add(values["rlnRandomSubset"])
        center, basis = relion_particle_pose(columns, row)
        if not np.isfinite(center).all() or not np.isfinite(basis).all():
            raise ValueError(f"Nonfinite Refine3D particle pose for M: {identity}")
    if halves != {"1", "2"}:
        raise ValueError("First M import requires particles in both established RELION halves")


WARP_SETTINGS_NAMES = (
    "warp/warp_tiltseries.settings",
    "warpem/warp_tiltseries.settings",  # previous nested layout
    "warp_tiltseries.settings",  # legacy flat layout
)
WARP_COMPANION_DIRS = ("warp_tiltseries", "tomostar", "warp_frameseries", "mdoc")


def _find_native_preprocess_root(parameters):
    """Return the nearest ancestor block with native nextpyp tilt-series metadata."""
    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent")):
        if not root:
            continue
        root_path = Path(root)
        if not list(root_path.glob("pkl/*.pkl")):
            continue
        if (root_path / "mrc").is_dir() or list(root_path.glob("mrc/*.mrc")):
            return root_path
    return None


def _merge_preprocess_parameters(parameters, preprocess_root):
    """Fill scope and tomography parameters from the native preprocess block."""
    parent_params = project_params.load_parameters(str(preprocess_root))
    if not parent_params or parent_params == 0:
        return parameters

    prefixes = ("scope_", "gain_", "data_", "ctf_", "tomo_rec_", "movie_")
    for key, value in parent_params.items():
        if key.startswith(prefixes) or key in ("gain_reference", "data_path"):
            if key not in parameters or parameters.get(key) in (None, 0, "", "none"):
                if value not in (None, 0, "", "none"):
                    parameters[key] = value
    return parameters


def _read_native_imagelist(parameters):
    """Read tilt-series names from upstream .films or .micrographs lists.

    ``WARP_IMAGELIST_OVERRIDE`` in ``parameters`` restricts every native->Warp
    helper to those series (per-tilt-series template matching in a swarm task).
    """
    override = parameters.get(WARP_IMAGELIST_OVERRIDE)
    if override:
        return list(override)
    data_set = parameters.get("data_set", "")
    patterns = (
        f"{data_set}.films",
        f"{data_set}.micrographs",
        "*.films",
        "*.micrographs",
    )
    for pattern in patterns:
        matches = project_params.glob_in_nearest_data_ancestor(
            parameters.get("data_parent"), pattern
        )
        if not matches:
            continue
        lines = []
        for line in Path(matches[-1]).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            lines.append(line.split()[0])
        if lines:
            return lines
    return []


def _native_tomo_dimensions_pixels(parameters, meta):
    """Unrounded native XYZ extent in imported-image pixels.

    A reconstructed voxel spans tomo_rec_binning imported-image pixels;
    fractional binning must not shift the physical tomogram/plane center.
    """
    if "tomo" not in meta.data:
        raise ValueError("Missing actual native tomogram grid")
    dimensions = np.asarray(meta.data["tomo"], dtype=float).reshape(-1)[:3]
    if dimensions.shape != (3,) or not np.all(np.isfinite(dimensions)) or min(dimensions) <= 0:
        raise ValueError("Native tomogram dimensions must be three positive finite values")
    return dimensions * _native_pick_binning(parameters)


def _native_tomo_dimensions(parameters, imagelist):
    """Unbinned dimensions of the tomogram nextpyp's picks are defined in.

    Warp turns an exported pick into a position relative to the centre of the
    volume named here, so this has to describe the reconstructed tomogram
    (``tomo`` * ``tomo_rec_binning``, the same frame the native Relion export
    reports as rlnTomoSize*) rather than the raw tilt-image size. The two differ
    whenever the image is not a whole number of binned voxels wide, and half of
    that difference shifts every crop in every tilt.

    The thickness likewise has to be the reconstructed volume's (``tomo[2]`` *
    binning): pyp's crop model centres Z on that, and ``tomo_rec_thickness`` of
    the current block can differ from the thickness the inherited ``.rec`` was
    actually built with. Half of any mismatch becomes a tilt-dependent crop
    error, so ``tomo_rec_thickness`` is only a fallback.
    """
    thickness = parameters.get("tomo_rec_thickness")
    if imagelist:
        pkl_path = Path(f"pkl/{imagelist[0]}.pkl")
        if not pkl_path.exists():
            found = project_params.find_in_data_ancestors(
                parameters.get("data_parent"), "pkl", f"{imagelist[0]}.pkl"
            )
            if found:
                pkl_path = Path(found)
        if pkl_path.exists():
            meta = LocalMetadata(str(pkl_path), is_spr=False)
            if "tomo" in meta.data:
                tomo = np.asarray(meta.data["tomo"]).reshape(-1)
                binning = _native_pick_binning(parameters)
                if tomo.size > 2:
                    x = int(round(float(tomo[0]) * binning))
                    y = int(round(float(tomo[1]) * binning))
                    z = int(round(float(tomo[2]) * binning))
                    if thickness and int(thickness) != z:
                        logger.warning(
                            "tomo_rec_thickness=%s differs from the reconstructed "
                            "volume thickness %d (tomo z %s * binning %g) for %s; "
                            "using the reconstructed value so Warp centres Z like pyp",
                            thickness,
                            z,
                            tomo[2],
                            binning,
                            imagelist[0],
                        )
                    return f"{x}x{y}x{z}"
            # global_ctf[6]=x, [7]=y, [8]=z is the raw tilt-image size, which only
            # matches the reconstruction when it divides evenly by the binning.
            if "global_ctf" in meta.data:
                ctf = np.asarray(meta.data["global_ctf"]).reshape(-1)
                if ctf.size > 8:
                    return f"{int(ctf[6])}x{int(ctf[7])}x{int(ctf[8])}"
            if "image" in meta.data:
                row = meta.data["image"].iloc[0]
                x, y = int(row["x"]), int(row["y"])
                if thickness:
                    return f"{x}x{y}x{int(thickness)}"
                if "tomo" in meta.data:
                    z = int(meta.data["tomo"].iloc[0]["z"])
                    return f"{x}x{y}x{z}"
            rec_path = Path(f"mrc/{imagelist[0]}.rec")
            if rec_path.exists():
                command = f"{get_imod_path()}/bin/header -size '{rec_path}'"
                output, _ = local_run.run_shell_command(command, log_level=logging.NOTSET)
                x, y, z = map(int, output.split())
                return f"{x}x{y}x{z}"
    if thickness:
        return f"4400x6000x{int(thickness)}"
    return parameters.get("mcore_warp_tomo_dimensions", "4400x6000x1000")


def _warp_settings_tomo_dimensions(settings_path=WARP_EXPORT_SETTINGS):
    """``XxYxZ`` from the Dimensions* params of a Warp settings file, or None."""
    settings_path = Path(settings_path)
    if not settings_path.exists():
        return None
    text = settings_path.read_text(encoding="utf-8")
    dims = []
    for axis in "XYZ":
        match = re.search(rf'<Param Name="Dimensions{axis}" Value="([^"]*)"', text)
        if match is None:
            return None
        dims.append(match.group(1).strip())
    return "x".join(dims)


def _sync_warp_settings_tomo_dimensions(parameters, imagelist, settings_path=WARP_EXPORT_SETTINGS):
    """Make the settings' Dimensions* agree with the tomogram pyp's picks live in.

    Warp crops every particle relative to the centre of the volume named in
    ``warp_tiltseries.settings`` and mirrors Z about it (``_warp_matching_z``).
    Settings inherited from an older block (or written before the reconstruction
    thickness was known) can name a different volume, and half of that
    difference lands in every crop. Rewrite the params in place and return the
    dimensions Warp will use.
    """
    settings_path = Path(settings_path)
    native = _native_tomo_dimensions(parameters, imagelist)
    current = _warp_settings_tomo_dimensions(settings_path)
    if current is None:
        return native
    if current.split("x") == native.split("x"):
        return native
    logger.warning(
        "Warp settings %s name a %s tomogram but pyp's picks live in %s; "
        "rewriting the settings so Warp crops in the same volume",
        settings_path,
        current,
        native,
    )
    text = settings_path.read_text(encoding="utf-8")
    for axis, value in zip("XYZ", native.split("x")):
        text = re.sub(
            rf'(<Param Name="Dimensions{axis}" Value=")[^"]*(")',
            rf"\g<1>{value}\g<2>",
            text,
        )
    settings_path.write_text(text, encoding="utf-8")
    parameters["mcore_warp_tomo_dimensions"] = native
    return native


_FRAME_MOVIE_SUFFIXES = (".tif", ".tiff", ".mrc", ".mrcs", ".eer")
_MRC_MOVIE_SUFFIXES = (".mrc", ".mrcs")


def _uses_single_file_tilt_series(parameters):
    """True when each tilt-series is one stack instead of per-tilt movies."""
    return bool(parameters.get("movie_no_frames"))


def _movie_data_extension(parameters):
    """Return the raw movie suffix from data_path (.tif, .eer, …); default .tif."""
    if _uses_single_file_tilt_series(parameters):
        return ".mrc"
    data_path = parameters.get("data_path") or ""
    if not data_path:
        return ".tif"
    suffix = Path(project_params.resolve_data_path(data_path)).suffix.lower()
    if suffix in _FRAME_MOVIE_SUFFIXES:
        return suffix
    return ".tif"


def _extracted_tilt_movie_name(frame_name):
    """MRC name used when a tilt is extracted from a single-file stack."""
    return Path(frame_name).with_suffix(".mrc").name


def _frame_names_for_tilts(metadata, micrograph, num_tilts, parameters=None):
    """Prefer native frame_list.txt names; otherwise synthesize per-tilt filenames."""
    parameters = parameters or {}
    default_ext = _movie_data_extension(parameters)
    single_file = _uses_single_file_tilt_series(parameters)
    if "frames" in metadata.data and not single_file:
        frames = metadata.data["frames"]
        if isinstance(frames, list) and len(frames) >= num_tilts:
            names = []
            for frame in frames[:num_tilts]:
                base = Path(str(frame).strip()).name
                if not base.lower().endswith(_FRAME_MOVIE_SUFFIXES):
                    base = f"{base}{default_ext}"
                names.append(base)
            return names
    return [f"{micrograph}_tilt_{index:03d}{default_ext}" for index in range(num_tilts)]


def _native_frames_dir(parameters):
    """Return the directory containing raw tilt movies (TIFF/EER) when known."""
    # data_path is type=path, so argparse stores a Path. Membership tests need a string.
    data_path = project_params.resolve_path(parameters.get("data_path") or "")
    if "*" in data_path:
        return Path(data_path.split("*", 1)[0].rstrip("/"))
    if data_path:
        path = Path(data_path)
        return path.parent if path.suffix else path
    return None


def _resolve_native_frame_path(parameters, frame_name):
    """Locate a raw tilt movie (TIFF/EER) referenced by native nextpyp metadata."""
    frame_name = Path(str(frame_name).strip()).name
    frames_dir = _native_frames_dir(parameters)
    if frames_dir:
        candidate = frames_dir / frame_name
        if candidate.is_file():
            return candidate.resolve()

    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent") or ""):
        if not root:
            continue
        for subdir in ("frames", "raw/frames", "warp/warp_frameseries", "warpem/warp_frameseries", "warp_frameseries"):
            candidate = Path(root) / subdir / frame_name
            if candidate.is_file():
                return candidate.resolve()
    return None


def _mrc_header_bytes(path, nbytes=212):
    path = Path(path)
    if not path.is_file():
        return b""
    try:
        with open(path, "rb") as handle:
            return handle.read(nbytes)
    except OSError:
        return b""


def _is_mrc_image(path):
    """True when a file looks like an MRC/CCP4 image (MAP tag or plausible header)."""
    header = _mrc_header_bytes(path)
    if len(header) < 12:
        return False
    if len(header) >= 212 and header[208:212] == b"MAP ":
        return True
    nx = int.from_bytes(header[:4], byteorder="little", signed=True)
    return 1 <= nx <= 100_000


def _mrc_section_count(path):
    """Return NZ from an MRC header, or None if the file is not readable MRC."""
    header = _mrc_header_bytes(path, 12)
    if len(header) < 12 or not _is_mrc_image(path):
        return None
    return int.from_bytes(header[8:12], byteorder="little", signed=True)


def _is_warp_frame_movie(path):
    """True when a file is TIFF, EER, or MRC data Warp can use as a tilt movie."""
    path = Path(path)
    if path.is_symlink():
        path = path.resolve()
    if not path.is_file():
        return False
    suffix = path.suffix.lower()
    if suffix in _MRC_MOVIE_SUFFIXES:
        return _is_mrc_image(path)
    with open(path, "rb") as handle:
        magic = handle.read(4)
    # EER uses the TIFF container; both little- and big-endian magic are accepted.
    return magic[:2] in (b"II", b"MM")


def _extract_tilts_as_single_frame_movies(stack_path, frame_names, output_dir, z_indexes=None):
    """Write each tilt from a single-file stack as a one-frame MRC movie."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stack_path = Path(stack_path)
    if z_indexes is None:
        z_indexes = list(range(len(frame_names)))
    commands = []
    movie_names = []

    for z, name in zip(z_indexes, frame_names):
        out_name = _extracted_tilt_movie_name(name)
        movie_names.append(out_name)
        out_file = output_dir / out_name
        if out_file.is_file() and _is_warp_frame_movie(out_file):
            continue
        if out_file.exists() or out_file.is_symlink():
            out_file.unlink()
        commands.append(
            f"{get_imod_path()}/bin/newstack -quiet -input '{stack_path}' "
            f"-output '{out_file}' -mode 2 -secs {z}"
        )

    if commands:
        logger.info(
            "Extracting %d tilts from %s as single-frame movies",
            len(commands),
            stack_path,
        )
        mpi.submit_jobs_to_workers(commands)
    return movie_names


def _materialize_frame_movies(frame_names, output_dir, parameters, stack_path=None):
    """Stage tilt movies for Warp/M as relative links, or extract them from a stack.

    Per-tilt TIFF/EER movies are preferred. When the tilt-series is a single MRC
    (no frames), each tilt is extracted as a one-frame movie.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stack_path = Path(stack_path) if stack_path else None
    extract_from_stack = (
        stack_path is not None
        and stack_path.is_file()
        and _uses_single_file_tilt_series(parameters)
    )

    if extract_from_stack:
        movie_names = _extract_tilts_as_single_frame_movies(
            stack_path, frame_names, output_dir
        )
        return [f"../warp_frameseries/{name}" for name in movie_names]

    rel_paths = []
    missing = []
    missing_indexes = []

    for index, name in enumerate(frame_names):
        dst = output_dir / Path(name).name
        rel = f"../warp_frameseries/{dst.name}"
        rel_paths.append(rel)

        frame_name = Path(name).name
        raw_src = Path("raw") / frame_name
        if raw_src.exists() or raw_src.is_symlink():
            link_target = raw_src
        else:
            link_target = _resolve_native_frame_path(parameters, name)
            if link_target is None:
                missing.append(name)
                missing_indexes.append(index)
                continue

        if not _is_warp_frame_movie(link_target):
            missing.append(name)
            missing_indexes.append(index)
            continue

        desired_rel = os.path.relpath(link_target, dst.parent)
        if dst.is_symlink() and os.readlink(dst) == desired_rel and _is_warp_frame_movie(dst):
            continue
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        symlink_relative(str(link_target), str(dst))

    if missing and stack_path is not None and stack_path.is_file():
        extract_names = [frame_names[i] for i in missing_indexes]
        movie_names = _extract_tilts_as_single_frame_movies(
            stack_path, extract_names, output_dir, z_indexes=missing_indexes
        )
        for index, movie_name in zip(missing_indexes, movie_names):
            rel_paths[index] = f"../warp_frameseries/{movie_name}"
        return rel_paths

    if missing:
        raise FileNotFoundError(
            "Missing native tilt movies (TIFF/EER/MRC) required by Warp/M: "
            f"{missing[:5]}"
            + (f" ... and {len(missing) - 5} more" if len(missing) > 5 else "")
        )
    return rel_paths


def _frame_average_mrc_name(frame_name):
    """Return the Warp fs_motion_and_ctf average filename for a frame movie."""
    return Path(frame_name).with_suffix(".mrc").name


def _reuse_single_frame_movie_as_average(movie_path, average_path):
    """Reuse an extracted one-frame MRC movie as the Warp frame average."""
    movie_path = Path(movie_path)
    average_path = Path(average_path)
    if _mrc_section_count(movie_path) != 1:
        return False
    if average_path.exists() or average_path.is_symlink():
        average_path.unlink()
    try:
        os.link(movie_path, average_path)
    except OSError:
        shutil.copy2(movie_path, average_path)
    return True


def _materialize_frame_averages(stack_path, frame_names, output_dir):
    """Write aligned tilt images as Warp frame averages expected by MCore."""
    frames_dir = Path(output_dir)
    output_dir = frames_dir / "average"
    output_dir.mkdir(parents=True, exist_ok=True)
    stack_path = Path(stack_path)
    commands = []

    for z, name in enumerate(frame_names):
        out_file = output_dir / _frame_average_mrc_name(name)
        if out_file.is_file():
            continue
        movie = frames_dir / _extracted_tilt_movie_name(name)
        if _reuse_single_frame_movie_as_average(movie, out_file):
            continue
        commands.append(
            f"{get_imod_path()}/bin/newstack -quiet -input '{stack_path}' "
            f"-output '{out_file}' -mode 2 -secs {z}"
        )

    if commands:
        mpi.submit_jobs_to_workers(commands)


def _native_warp_averages_invalid():
    """Return True when Warp/M frame averages are missing under warp/warp_frameseries/average/."""
    tomostar_dir = WARP_TOMOSTAR_DIR
    if not tomostar_dir.is_dir():
        # Legacy flat layout at block root
        tomostar_dir = Path("tomostar")
        frames_avg = Path("warp_frameseries/average")
    else:
        frames_avg = WARP_FRAMESERIES_DIR / "average"
    if not tomostar_dir.is_dir():
        return True

    checked = 0
    for tomostar in sorted(tomostar_dir.glob("*.tomostar")):
        for line in tomostar.read_text(encoding="utf-8").splitlines():
            if not line.strip().startswith("../warp_frameseries/"):
                continue
            frame_name = Path(line.split()[0]).name
            average = frames_avg / _frame_average_mrc_name(frame_name)
            checked += 1
            if not average.is_file():
                return True
            if checked >= 3:
                return False
    return checked == 0


def _native_warp_assets_need_regeneration():
    """Return True when native Warp assets must be rebuilt for MCore."""
    return _native_warp_frames_invalid() or _native_warp_averages_invalid()


def _native_warp_frames_invalid():
    """Detect missing movies or MRC slices saved with .tif extensions."""
    tomostar_dir = WARP_TOMOSTAR_DIR if WARP_TOMOSTAR_DIR.is_dir() else Path("tomostar")
    if not tomostar_dir.is_dir():
        return True

    checked = 0
    for tomostar in sorted(tomostar_dir.glob("*.tomostar")):
        for line in tomostar.read_text(encoding="utf-8").splitlines():
            if not line.strip().startswith("../warp_frameseries/"):
                continue
            rel = line.split()[0]
            frame = (tomostar.parent / rel).resolve()
            checked += 1
            if not _is_warp_frame_movie(frame):
                return True
            if checked >= 3:
                return False
    return checked == 0


def _tilt_stack_slice_count(stack_path):
    """Return the number of z-sections in an aligned tilt stack via IMOD."""
    _x, _y, z = get_image_dimensions(str(stack_path))
    return int(z)


def _write_native_tomostar(path, tilt_entries):
    """Write a minimal Warp .tomostar descriptor from native tilt metadata."""
    lines = [
        "",
        "data_",
        "",
        "loop_",
        "_wrpMovieName #1",
        "_wrpAngleTilt #2",
        "_wrpAxisAngle #3",
        "_wrpDose #4",
        "_wrpAverageIntensity #5",
        "_wrpMaskedFraction #6",
    ]
    for entry in tilt_entries:
        lines.append(
            f"  {entry['movie']}  {entry['angle']:.2f}  {entry['axis']:.3f}  "
            f"{entry['dose']:.6g}  {entry['intensity']:.3f}  {entry['masked']:.3f}"
        )
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_minimal_tiltseries_xml(xml_path, angles, movie_paths, data_directory):
    """Write a minimal Warp tilt-series XML stub for WarpTools item registration.

    WarpTools expects ``MoviePath`` (tilt movie list), not ``TomogramPath``. Using
    ``TomogramPath`` causes Warp to resolve items as ``Movie`` and fail commands
    like ``ts_stack`` / ``ts_import_alignments`` with InvalidCastException.
    """
    angle_lines = "\n".join(f"{float(angle):.2f}" for angle in angles)
    movie_lines = "\n".join(str(path) for path in movie_paths)
    content = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        f'<TiltSeries DataDirectory="{data_directory}" AreAnglesInverted="False" '
        'LevelAngleX="0" LevelAngleY="0" Bfactor="0" Weight="1" '
        'MagnificationCorrection="1, 0, 0, 1" UnselectFilter="False" UnselectManual="">\n'
        f"\t<Angles>{angle_lines}\n</Angles>\n"
        f"\t<MoviePath>{movie_lines}</MoviePath>\n"
        "</TiltSeries>\n"
    )
    Path(xml_path).write_text(content, encoding="utf-8")


def _native_tilt_angles_array(tlt):
    """Normalize native tilt-angle metadata to a 1D float array."""
    if hasattr(tlt, "columns") and "tilt_angle" in tlt.columns:
        tlt = tlt["tilt_angle"].to_numpy()
    elif hasattr(tlt, "to_numpy"):
        tlt = tlt.to_numpy()
    tlt = np.asarray(tlt, dtype=float).reshape(-1)
    return tlt


def _native_alignment_binning(parameters):
    """Integer binning factor between scope pixel size and native alignment angpix."""
    scope = float(parameters.get("scope_pixel"))
    angpix = _native_alignment_angpix(parameters)
    return max(1, int(round(angpix / scope)))


def _ensure_native_warp_tiltseries_xml(parameters):
    """Upgrade or create Warp tilt-series XML with MoviePath entries."""
    imagelist = _read_native_imagelist(parameters)
    if not imagelist:
        return

    data_directory = str(WARP_TOMOSTAR_DIR.resolve())
    for micrograph in imagelist:
        xml_path = WARP_TILTSERIES_DIR / f"{micrograph}.xml"
        tomostar_path = WARP_TOMOSTAR_DIR / f"{micrograph}.tomostar"
        if not tomostar_path.is_file():
            continue

        movie_paths = []
        for line in tomostar_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("../warp_frameseries/"):
                movie_paths.append(stripped.split()[0])

        if not movie_paths:
            continue

        meta = _load_native_tilt_series_metadata(parameters, micrograph)
        angles = _native_tilt_angles_array(meta.data["tlt"])
        if len(angles) != len(movie_paths):
            count = min(len(angles), len(movie_paths))
            angles = angles[:count]
            movie_paths = movie_paths[:count]

        needs_rewrite = True
        if xml_path.is_file():
            existing = xml_path.read_text(encoding="utf-8")
            needs_rewrite = (
                "<TomogramPath>" in existing
                or "<MoviePath>" not in existing
            )

        if needs_rewrite:
            _write_minimal_tiltseries_xml(
                xml_path,
                angles,
                movie_paths,
                data_directory,
            )

    logger.info(
        "Ensured native Warp tilt-series XML uses MoviePath for %d series",
        len(imagelist),
    )


def _load_native_tilt_angles(metadata, micrograph, num_slices):
    """Load tilt angles from pickle metadata or companion .tlt file."""
    if "tlt" in metadata.data:
        return metadata.data["tlt"]["tilt_angle"].to_numpy().flatten()

    tlt_file = Path(f"mrc/{micrograph}.tlt")
    if tlt_file.exists():
        return np.loadtxt(tlt_file, ndmin=1, dtype=float)

    if num_slices > 0:
        logger.warning(
            "No tilt angles for %s; using placeholder indices", micrograph
        )
        return np.arange(num_slices, dtype=float)
    return np.array([], dtype=float)


def _load_native_tilt_orders(metadata, micrograph, num_slices):
    """Load per-tilt acquisition order indices (scanord) for cumulative dose."""
    if "order" in metadata.data:
        return metadata.data["order"]["order"].to_numpy().flatten()

    for candidate in (
        Path(f"{micrograph}.order"),
        Path(f"mrc/{micrograph}.order"),
        Path(f"raw/{micrograph}.order"),
    ):
        if candidate.exists():
            return np.loadtxt(candidate, ndmin=1, dtype=float).flatten()

    if num_slices > 0:
        logger.warning(
            "No acquisition order for %s; using stack index for _wrpDose", micrograph
        )
        return np.arange(num_slices, dtype=float)
    return np.array([], dtype=float)


def _ensure_native_warp_asset_dirs():
    WARP_ROOT.mkdir(parents=True, exist_ok=True)
    WARP_TOMOSTAR_DIR.mkdir(parents=True, exist_ok=True)
    WARP_FRAMESERIES_DIR.mkdir(parents=True, exist_ok=True)
    WARP_TILTSERIES_DIR.mkdir(parents=True, exist_ok=True)


def _native_warp_series_processed_path(micrograph):
    return WARP_TILTSERIES_DIR / f"{micrograph}.processed.json"


def _write_native_warp_series_processed_item(micrograph, item):
    path = _native_warp_series_processed_path(micrograph)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(item, indent=2), encoding="utf-8")


def _processed_item_from_tomostar(micrograph):
    tomostar = WARP_TOMOSTAR_DIR / f"{micrograph}.tomostar"
    if not tomostar.is_file():
        return None
    tilts = []
    for line in tomostar.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("../warp_frameseries/"):
            tilts.append(stripped.split()[0])
    return {
        "Path": f"{micrograph}.tomostar",
        "ProcessingStatus": 1,
        "Tilts": tilts,
    }


def _load_native_warp_series_processed_item(micrograph):
    path = _native_warp_series_processed_path(micrograph)
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return _processed_item_from_tomostar(micrograph)


def _native_warp_series_assets_ready(micrograph):
    """True when this series already has a tomostar, Warp movies, and averages."""
    tomostar = WARP_TOMOSTAR_DIR / f"{micrograph}.tomostar"
    if not tomostar.is_file():
        return False
    frames_avg = WARP_FRAMESERIES_DIR / "average"
    checked = 0
    for line in tomostar.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped.startswith("../warp_frameseries/"):
            continue
        rel = stripped.split()[0]
        frame = (tomostar.parent / rel).resolve()
        average = frames_avg / _frame_average_mrc_name(Path(rel).name)
        checked += 1
        if not average.is_file() or not _is_warp_frame_movie(frame):
            return False
    return checked > 0


def should_generate_native_warp_assets_in_swarm(parameters):
    """True when CSP swarm should materialize per-series Warp companions."""
    return (
        "tomo" in str(parameters.get("data_mode", "")).lower()
        and parameters.get("micromon_block")
        in ("tomo-initial-reconstruct", "tomo-new-coarse-refinement")
        and parameters.get("extract_stacks")
        and extract_particle_export_method(parameters) == "warp"
    )


def generate_native_warp_assets_for_series(parameters, micrograph):
    """Materialize Warp companions for one tilt-series under ``warp/``.

    Safe to run concurrently from a Slurm array: each series writes uniquely
    named tomostar, XML, frame-movie links, averages, and a per-series JSON
    stub. Settings and ``processed_items.json`` are written later by
    ``generate_native_warp_assets``.
    """
    preprocess_root = _find_native_preprocess_root(parameters)
    if preprocess_root is None:
        logger.warning(
            "Cannot generate native Warp assets for %s: no preprocess metadata",
            micrograph,
        )
        return None

    _merge_preprocess_parameters(parameters, preprocess_root)
    if not parameters.get("scope_pixel"):
        raise ValueError(
            "Cannot generate Warp assets without scope_pixel in upstream parameters"
        )

    _ensure_native_warp_asset_dirs()
    if _native_warp_series_assets_ready(micrograph):
        item = _load_native_warp_series_processed_item(micrograph)
        if item is not None:
            _write_native_warp_series_processed_item(micrograph, item)
        return item

    from pyp.inout.metadata.core import _symlink_upstream_tilt_series_assets

    _symlink_upstream_tilt_series_assets(parameters, micrograph)

    pkl_path = Path(f"pkl/{micrograph}.pkl")
    if not pkl_path.exists():
        logger.warning("Skipping %s: missing pickle metadata", micrograph)
        return None

    metadata = LocalMetadata(str(pkl_path), is_spr=False)
    if (
        "tlt" not in metadata.data
        or "frames" not in metadata.data
        or "order" not in metadata.data
    ):
        metadata.loadFiles(write=False)

    stack_path = Path(f"mrc/{micrograph}.mrc")
    if not stack_path.exists():
        logger.warning("Skipping %s: missing aligned tilt stack", micrograph)
        return None

    num_slices = _tilt_stack_slice_count(stack_path)

    tilts = _load_native_tilt_angles(metadata, micrograph, num_slices)
    if len(tilts) != num_slices:
        logger.warning(
            "Tilt count mismatch for %s (angles=%s, stack=%s); truncating",
            micrograph,
            len(tilts),
            num_slices,
        )
        count = min(len(tilts), num_slices)
        tilts = tilts[:count]
        num_slices = count

    scanords = _load_native_tilt_orders(metadata, micrograph, num_slices)
    if len(scanords) != num_slices:
        logger.warning(
            "Acquisition order count mismatch for %s (order=%s, stack=%s); truncating",
            micrograph,
            len(scanords),
            num_slices,
        )
        count = min(len(scanords), num_slices)
        scanords = scanords[:count]
        tilts = tilts[:count]
        num_slices = count

    frame_names = _frame_names_for_tilts(
        metadata, micrograph, num_slices, parameters=parameters
    )
    if _uses_single_file_tilt_series(parameters):
        logger.info(
            "Single-file tilt-series %s: extracting %d tilts as one-frame movies/averages",
            micrograph,
            num_slices,
        )
    tilt_paths = _materialize_frame_movies(
        frame_names, WARP_FRAMESERIES_DIR, parameters, stack_path=stack_path
    )
    _materialize_frame_averages(stack_path, frame_names, WARP_FRAMESERIES_DIR)

    axis_angle = float(parameters.get("scope_tilt_axis", -93.5))
    dose_rate = abs(float(parameters.get("scope_dose_rate", 2.64) or 2.64))
    tomostar_name = f"{micrograph}.tomostar"
    tilt_entries = []
    for scanord, angle, rel_path in zip(scanords, tilts, tilt_paths):
        tilt_entries.append(
            {
                "movie": rel_path,
                "angle": float(angle),
                "axis": axis_angle,
                "dose": float(scanord * dose_rate),
                "intensity": 0.0,
                "masked": 0.0,
            }
        )

    _write_native_tomostar(WARP_TOMOSTAR_DIR / tomostar_name, tilt_entries)

    xml_path = WARP_TILTSERIES_DIR / f"{micrograph}.xml"
    if not xml_path.exists():
        _write_minimal_tiltseries_xml(
            xml_path,
            tilts,
            [entry["movie"] for entry in tilt_entries],
            str(WARP_TOMOSTAR_DIR.resolve()),
        )

    item = {
        "Path": tomostar_name,
        "ProcessingStatus": 1,
        "Tilts": [entry["movie"] for entry in tilt_entries],
    }
    _write_native_warp_series_processed_item(micrograph, item)
    return item


def generate_native_warp_assets(parameters):
    """Build Warp tilt-series settings and companion folders from native nextpyp metadata.

    Hybrid workflows (native preprocess + Relion + M-core) do not run tomo_warp_preprocess,
    so warp/warp_tiltseries.settings must be synthesized from pickles, aligned stacks, and
    scope parameters found in upstream native blocks. All companions live under ``warp/``.

    Per-series movies/averages/tomostar/XML may already have been written by
    ``csp_swarm``; this gather step skips those series and only writes settings.
    """
    settings_src = Path(WARP_EXPORT_SETTINGS)
    if (
        settings_src.exists()
        and WARP_TOMOSTAR_DIR.is_dir()
        and not _native_warp_assets_need_regeneration()
    ):
        return settings_src

    if settings_src.exists() and WARP_TOMOSTAR_DIR.is_dir():
        logger.info(
            "Regenerating native Warp assets (frame movies and/or frame averages missing)"
        )

    preprocess_root = _find_native_preprocess_root(parameters)
    if preprocess_root is None:
        return None

    logger.info(
        "Generating Warp assets from native preprocess metadata in %s",
        preprocess_root,
    )
    _merge_preprocess_parameters(parameters, preprocess_root)
    imagelist = _read_native_imagelist(parameters)
    if not imagelist:
        logger.warning("No tilt-series imagelist found for native Warp export")
        return None

    if not parameters.get("scope_pixel"):
        raise ValueError(
            "Cannot generate Warp settings without scope_pixel in upstream parameters"
        )

    _ensure_native_warp_asset_dirs()

    processed_items = []
    for micrograph in imagelist:
        item = generate_native_warp_assets_for_series(parameters, micrograph)
        if item is not None:
            processed_items.append(item)

    if not processed_items:
        return None

    processed_json = WARP_TILTSERIES_DIR / "processed_items.json"
    processed_json.write_text(json.dumps(processed_items, indent=2), encoding="utf-8")

    tomo_dims = _native_tomo_dimensions(parameters, imagelist)
    parameters["mcore_warp_tomo_dimensions"] = tomo_dims
    create_settings(parameters, tomo_dimensions=tomo_dims)

    if not settings_src.exists():
        return None

    logger.info(
        "Generated native Warp assets for %d tilt series (%s)",
        len(processed_items),
        settings_src,
    )
    return settings_src


def _upstream_block_root(settings_path):
    """Return the block root that owns a Warp settings file.

    New layout: ``<block>/warp/warp_tiltseries.settings`` → ``<block>``.
    Previous nested: ``<block>/warpem/...`` or ``<block>/warp/...`` → ``<block>``.
    Legacy flat: ``<block>/warp_tiltseries.settings`` → ``<block>``.
    """
    settings_path = Path(settings_path)
    if settings_path.parent.name in WARP_NESTED_NAMES:
        return settings_path.parent.parent
    return settings_path.parent


def _warp_asset_root(block_root=None):
    """Directory containing Warp companions (warp/ preferred, else warpem/ or flat)."""
    block_root = Path(block_root or ".")
    for name in WARP_NESTED_NAMES:
        nested = block_root / name
        if (nested / "tomostar").is_dir() or (nested / "warp_tiltseries").is_dir():
            return nested
    if (block_root / "tomostar").is_dir() or (block_root / "warp_tiltseries").is_dir():
        return block_root
    preferred = block_root / WARP_ROOT.name
    return preferred if preferred.is_dir() else block_root


def _mirror_warp_companion_dirs(settings_path, asset_root=None):
    """Ensure Warp companions sit next to the settings file (no-op for new layout).

    WarpTools resolves ``DataFolder`` / ``ProcessingFolder`` relative to the
    directory containing the settings file. With assets owned by ``warp/`` and
    settings at ``warp/warp_tiltseries.settings``, companions are already
    co-located. This remains for legacy flat assets mirrored into ``warp/``.
    """
    settings_path = Path(settings_path)
    companion_root = settings_path.parent
    asset_root = Path(asset_root or _warp_asset_root(_upstream_block_root(settings_path.resolve())))
    if companion_root.resolve() == asset_root.resolve():
        return

    companion_root.mkdir(parents=True, exist_ok=True)
    for subdir in WARP_COMPANION_DIRS:
        src = asset_root / subdir
        if not src.is_dir():
            # Also accept companions already under block-root warp/
            alt = _upstream_block_root(settings_path.resolve()) / WARP_ROOT.name / subdir
            if alt.is_dir():
                src = alt
            else:
                continue
        dst = companion_root / subdir
        if dst.exists():
            continue
        symlink_relative(str(src.resolve()), str(dst))


def _canonical_mcore_warp_settings():
    return Path(WARP_EXPORT_SETTINGS)


def _find_upstream_warp_settings(parameters):
    """Find warp tilt-series settings anywhere in ancestor blocks."""
    data_parent = parameters.get("data_parent")

    for pattern in WARP_SETTINGS_NAMES:
        matches = project_params.glob_in_nearest_data_ancestor(data_parent, pattern)
        if matches:
            return Path(matches[-1])

    for root in project_params.iter_data_ancestor_roots(data_parent):
        root_path = Path(root)
        for rel in WARP_SETTINGS_NAMES:
            direct = root_path / rel
            if direct.is_file():
                return direct
        for match in sorted(root_path.rglob("warp_tiltseries.settings")):
            if match.is_file():
                return match

    return None


def _symlink_warp_companion_dirs(upstream_root):
    """Symlink Warp processing folders from the block that owns the settings file.

    Prefer the nested ``warp/`` asset root. Local companions are placed under
    ``warp/`` (new layout); legacy flat block-root names are only used when the
    upstream itself is flat.
    """
    upstream_root = Path(upstream_root)
    asset_root = _warp_asset_root(upstream_root)
    local_root = WARP_ROOT if asset_root.name in WARP_NESTED_NAMES or any((upstream_root / name).is_dir() for name in WARP_NESTED_NAMES) else Path(".")
    local_root.mkdir(parents=True, exist_ok=True)
    for subdir in WARP_COMPANION_DIRS:
        local = local_root / subdir
        if local.exists():
            continue
        src = asset_root / subdir
        if not src.exists():
            src = upstream_root / subdir
        if src.exists():
            symlink_relative(str(src.resolve()), str(local))


def _bootstrap_warp_assets_from_native(parameters):
    """Reuse Warp folders from an ancestor when settings were not saved explicitly."""
    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent")):
        root_path = Path(root)
        asset_root = _warp_asset_root(root_path)
        tomostar = asset_root / "tomostar"
        warp_ts = asset_root / "warp_tiltseries"
        if not (tomostar.is_dir() and warp_ts.is_dir()):
            continue

        _symlink_warp_companion_dirs(root_path)
        settings = _find_warp_settings_in_root(root_path)
        if settings is not None:
            return settings

        if parameters.get("scope_pixel"):
            logger.info(
                "Creating %s from upstream Warp folders in %s",
                WARP_EXPORT_SETTINGS,
                root_path,
            )
            create_settings(parameters)
            created = Path(WARP_EXPORT_SETTINGS)
            if created.is_file():
                return created

    return None


def _find_warp_settings_in_root(root_path):
    """Return warp_tiltseries.settings under a specific block root."""
    root_path = Path(root_path)
    for rel in WARP_SETTINGS_NAMES:
        candidate = root_path / rel
        if candidate.is_file():
            return candidate
    for match in sorted(root_path.rglob("warp_tiltseries.settings")):
        if match.is_file():
            return match
    return None


def _symlink_upstream_entry(src, dst):
    """Symlink one upstream file or directory when the local path is absent."""
    src = Path(src)
    dst = Path(dst)
    if dst.exists() or dst.is_symlink():
        return
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    symlink_relative(str(src.resolve()), str(dst))


def _symlink_upstream_dir_individually(upstream_dir, local_dir, skip_names=frozenset()):
    """Symlink upstream directory children one-by-one.

    Linking the parent directory would cause local writes to mutate upstream files.
    """
    upstream_dir = Path(upstream_dir)
    local_dir = Path(local_dir)
    if not upstream_dir.is_dir():
        return
    local_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(upstream_dir.iterdir()):
        if item.name in skip_names:
            continue
        _symlink_upstream_entry(item, local_dir / item.name)


def link_upstream_warp_assets_from_mcore(parameters, upstream_root):
    """Symlink Warp assets from an upstream M-core block without regenerating them."""
    upstream_root = Path(upstream_root).resolve()
    settings_rel = parameters.get("mcore_warp_settings", WARP_EXPORT_SETTINGS)
    local_settings = Path(settings_rel)

    upstream_settings = _find_warp_settings_in_root(upstream_root)
    if upstream_settings is None:
        raise FileNotFoundError(
            "Cannot find Warp tilt-series settings in upstream M-core block "
            f"{upstream_root.name} (expected warp/warp_tiltseries.settings, "
            "warpem/warp_tiltseries.settings, or warp_tiltseries.settings)."
        )

    if not local_settings.exists():
        local_settings.parent.mkdir(parents=True, exist_ok=True)
        symlink_force(str(upstream_settings.resolve()), str(local_settings))

    parameters["mcore_warp_settings"] = str(local_settings)

    _symlink_warp_companion_dirs(upstream_root)

    upstream_warp = _warp_asset_root(upstream_root)
    local_warp = WARP_ROOT
    child_source = f"{parameters.get('data_set')}.source"
    local_warp.mkdir(exist_ok=True)
    if upstream_warp.is_dir():
        for item in sorted(upstream_warp.iterdir()):
            # Settings files co-located under warp/ (not only companion dirs).
            dst = local_warp / item.name
            if item.name == "warp_tiltseries" and item.is_dir():
                _symlink_upstream_dir_individually(
                    item,
                    dst,
                    skip_names=frozenset({child_source}),
                )
            else:
                _symlink_upstream_entry(item, dst)

    _mirror_warp_companion_dirs(local_settings, asset_root=upstream_warp)
    _isolate_mcore_warp_state(parameters)

    logger.info(
        "Symlinked Warp assets from upstream M-core block %s",
        upstream_root.name,
    )
    return str(local_settings)


def _block_has_warp_tiltseries(root):
    root = Path(root)
    return (
        (root / "warp" / "warp_tiltseries").exists()
        or (root / "warpem" / "warp_tiltseries").exists()
        or (root / "warp_tiltseries").exists()
    )


def link_upstream_warp_assets_for_relion(parameters):
    """Symlink parent Warp folders for Relion without regenerating assets.

    Particle ImageNames from Warp export point at
    ``../warp/warp_tiltseries/particleseries/...`` (or legacy
    ``../warpem/warp_tiltseries/...`` or ``../warp_tiltseries/particleseries/...``).
    The Relion block only needs those paths to resolve; do not recreate tomostar /
    frame movies locally.
    """
    _ensure_canonical_warp_root()
    upstream_root = None
    # Prefer the block that produced the Relion optimisation set (particle export).
    matches = project_params.glob_in_nearest_data_ancestor(
        parameters.get("data_parent"), "relion/matching_optimisation_set.star", skip_start=True
    )
    if matches:
        candidate = Path(matches[0]).parent.parent  # .../relion/file -> block root
        if _block_has_warp_tiltseries(candidate):
            upstream_root = candidate

    if upstream_root is None:
        found = _find_upstream_warp_settings(parameters)
        if found is not None:
            upstream_root = _upstream_block_root(Path(found).resolve())

    if upstream_root is None:
        for root in project_params.iter_data_ancestor_roots(
            parameters.get("data_parent") or ""
        ):
            if not root:
                continue
            root_path = Path(root)
            if _block_has_warp_tiltseries(root_path):
                upstream_root = root_path
                break

    if upstream_root is None:
        logger.warning(
            "Relion Warp particle paths were detected, but no upstream warp_tiltseries "
            "folder was found to symlink"
        )
        return None

    linked = []
    already_present = []
    nested_src = None
    for nested_name in WARP_NESTED_NAMES:
        candidate = upstream_root / nested_name
        if candidate.exists():
            nested_src = candidate
            break

    if nested_src is not None:
        local = WARP_ROOT
        if local.is_symlink() or _warp_root_is_usable(local):
            already_present.append(local.name)
        elif local.exists():
            if local.is_dir():
                particleseries = local / "warp_tiltseries" / "particleseries"
                if not particleseries.exists():
                    shutil.rmtree(local)
                else:
                    already_present.append(local.name)
            else:
                already_present.append(local.name)
        if local.name not in already_present:
            symlink_relative(str(nested_src.resolve()), str(local))
            linked.append(local.name)

    for name in (
        "warp_tiltseries",
        "tomostar",
        "warp_frameseries",
        "warp_tiltseries.settings",
        "warp_frameseries.settings",
    ):
        if nested_src is not None:
            continue
        if not (upstream_root / name).exists():
            continue

        local = Path(name)
        src = upstream_root / name

        if local.is_symlink():
            already_present.append(name)
            continue
        if local.exists():
            if local.is_dir() and name in (
                *WARP_NESTED_NAMES,
                "warp_tiltseries",
                "tomostar",
                "warp_frameseries",
            ):
                particleseries = (
                    (local / "warp_tiltseries" / "particleseries")
                    if name in WARP_NESTED_NAMES
                    else (local / "particleseries")
                )
                incomplete = name in (*WARP_NESTED_NAMES, "warp_tiltseries") and not particleseries.exists()
                if incomplete or name != "warp_tiltseries":
                    shutil.rmtree(local)
                else:
                    already_present.append(name)
                    continue
            else:
                already_present.append(name)
                continue

        symlink_relative(str(src.resolve()), str(local))
        linked.append(name)

    if linked:
        logger.info(
            "Symlinked Warp assets for Relion from %s: %s",
            upstream_root.name,
            ", ".join(linked),
        )
    elif already_present:
        logger.debug(
            "Warp assets for Relion already present from %s: %s",
            upstream_root.name,
            ", ".join(already_present),
        )
    return str(upstream_root)


def _ensure_canonical_warp_root():
    """Expose legacy warpem/ assets under warp/ when only the old name exists locally."""
    if _warp_root_is_usable(WARP_ROOT):
        return
    if _warp_root_is_usable(WARP_LEGACY_ROOT) and not WARP_ROOT.exists():
        symlink_relative(str(WARP_LEGACY_ROOT.resolve()), str(WARP_ROOT))
        logger.info(
            "Symlinked legacy %s as %s",
            WARP_LEGACY_ROOT.name,
            WARP_ROOT.name,
        )


def _warp_root_is_usable(local_root=WARP_ROOT):
    """Return True when local warp/ already has usable Warp tilt-series assets."""
    local_root = Path(local_root)
    if local_root.is_symlink():
        return True
    if not local_root.is_dir():
        return False
    return (local_root / "warp_tiltseries" / "particleseries").exists()


def _nested_warp_asset_dir():
    """Return warp/ or warpem/ when Warp companions live nested under the block root."""
    asset_root = _warp_asset_root(Path.cwd())
    block_root = Path.cwd()
    try:
        if asset_root.resolve() == block_root.resolve():
            return None
    except OSError:
        if asset_root == block_root:
            return None
    if asset_root.name in WARP_NESTED_NAMES:
        return asset_root.name
    return None


def _remove_stale_block_root_warp_companion_links():
    """Drop flat companion symlinks when the canonical tree lives under warp/."""
    nested_name = _nested_warp_asset_dir()
    if nested_name is None:
        return
    asset_root = (Path.cwd() / nested_name).resolve()
    removed = []
    for subdir in WARP_COMPANION_DIRS:
        local = Path(subdir)
        if not local.is_symlink():
            continue
        try:
            if str(local.resolve()).startswith(str(asset_root)):
                local.unlink()
                removed.append(subdir)
        except OSError:
            continue
    if removed:
        logger.info(
            "Removed stale block-root Warp companion symlinks (use %s/ only): %s",
            nested_name,
            ", ".join(removed),
        )


def _write_mtools_block_settings(src_settings, nested_name):
    """Write MTools settings under m/ with folders relative to the block root."""
    os.makedirs("m", exist_ok=True)
    dst = Path("m") / "mtools.settings"
    _materialize_mcore_warp_path(dst)
    src_settings = Path(src_settings)
    if dst.is_file() and dst.stat().st_mtime >= src_settings.stat().st_mtime:
        content = dst.read_text(encoding="utf-8")
        if f"{nested_name}/tomostar" in content and f"{nested_name}/warp_tiltseries" in content:
            return dst

    content = src_settings.read_text(encoding="utf-8")
    content = re.sub(
        r'(<Param Name="DataFolder" Value=")[^"]*(" />)',
        rf"\1{nested_name}/tomostar\2",
        content,
        count=1,
    )
    content = re.sub(
        r'(<Param Name="ProcessingFolder" Value=")[^"]*(" />)',
        rf"\1{nested_name}/warp_tiltseries\2",
        content,
        count=1,
    )
    dst.write_text(content, encoding="utf-8")
    return dst


def _materialize_mcore_warp_path(path, link_file=False, prepare=None):
    """Detach inherited paths, optionally preparing complete directory contents."""
    path = Path(path)
    if not path.is_symlink() and (not path.is_file() or (path.stat().st_nlink == 1 and path.stat().st_mode & 0o200)):
        return
    source = path.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix=".mcore-", dir=path.parent) as temporary:
        staged = Path(temporary)
        if source.is_dir():
            # Sibling directories keep these relative links valid after rename.
            if prepare is None:
                _symlink_upstream_dir_individually(source, staged)
            else:
                prepare(path, source, staged)
            path.unlink()
            try:
                staged.replace(path)
            except OSError:
                symlink_relative(str(source), str(path))
                raise
        else:
            staged /= path.name
            if link_file:
                _materialize_local_file(source, staged)
            else:
                _copy_mcore_entry(source, staged)
                staged.chmod(staged.stat().st_mode | 0o200)
            staged.replace(path)


def _isolate_mcore_warp_state(parameters):
    """Keep writable Warp state local, including regenerated frame outputs."""
    import xml.etree.ElementTree as ET

    root = _warp_asset_root(Path.cwd())
    frames = root / "warp_frameseries"
    series = root / "warp_tiltseries"
    refine_frames = bool(parameters.get("mcore_refine_tiltmovies"))

    def file_action(path):
        if path.suffix.lower() not in _FRAME_MOVIE_SUFFIXES:
            return "copy"
        if frames not in path.parents or path.parent == frames:
            return "link"
        return "copy" if refine_frames else "snapshot"

    def copy_tree(path, source, destination):
        with os.scandir(Path(source).resolve()) as entries:
            for entry in entries:
                src = Path(entry.path)
                src = src.resolve() if entry.is_symlink() else src
                dst = destination / entry.name
                target = path / entry.name
                action = "directory" if entry.is_dir() else file_action(target)
                if target == series / "particleseries" or action == "link":
                    symlink_relative(str(src), str(dst))
                elif action == "directory":
                    dst.mkdir()
                    copy_tree(target, src, dst)
                elif action == "snapshot":
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)
                else:
                    shutil.copy2(entry, dst)
                    dst.chmod(dst.stat().st_mode | 0o200)

    def materialize(path):
        if not path.exists() or path == series / "particleseries":
            return
        if path.is_dir():
            if path.is_symlink():
                _materialize_mcore_warp_path(path, prepare=copy_tree)
            else:
                for item in path.iterdir():
                    materialize(item)
        else:
            action = file_action(path)
            if action == "copy" or (action == "snapshot" and path.is_symlink()):
                _materialize_mcore_warp_path(path, link_file=(action == "snapshot"))

    _materialize_mcore_warp_path(root)
    for name in ("tomostar", "warp_tiltseries", "warp_frameseries"):
        materialize(root / name)
    for pattern in ("*.xml", "*.source", "*.settings", "*.json"):
        for path in root.glob(pattern):
            _materialize_mcore_warp_path(path)
    for path in series.glob("*.xml"):
        tree = ET.parse(path)
        element = tree.getroot()
        movies = element.find("MoviePath")
        if element.tag != "TiltSeries" or movies is None:
            continue
        names = [Path(line.strip()).name for line in (movies.text or "").splitlines() if line.strip()]
        if not names or not all((frames / name).is_file() for name in names):
            if refine_frames:
                raise ValueError(f"Cannot isolate frame-refinement inputs for {path}")
            continue
        directory = str((root / "tomostar").absolute())
        paths = "\n".join(f"../warp_frameseries/{name}" for name in names)
        if element.get("DataDirectory") != directory or (movies.text or "").strip() != paths:
            element.set("DataDirectory", directory)
            movies.text = paths
            tree.write(path, encoding="utf-8", xml_declaration=True)


def _mtools_create_source_command(parameters):
    """Build MTools create_source command for nested or flat Warp layouts."""
    data_set = parameters.get("data_set")
    population = _population_path(parameters)
    settings = Path(parameters.get("mcore_warp_settings", WARP_EXPORT_SETTINGS))
    if not settings.is_file():
        settings = Path(WARP_EXPORT_SETTINGS)

    warp_prefix = get_warptools_path(libs_first=True)
    nested_name = _nested_warp_asset_dir() or "."
    if settings.is_file():
        # MTools resolves DataFolder from the block cwd. Do not cd into warp/
        # when it is a symlink, or ../m would point at an upstream block.
        mtools_settings = _write_mtools_block_settings(settings, nested_name)
        source_output = f"{nested_name}/warp_tiltseries/{data_set}.source"
        return (
            f"{warp_prefix}MTools create_source --name {data_set} "
            f"--population {population} "
            f"--processing_settings {mtools_settings} "
            f"--output {source_output}"
        )
    return (
        f"{warp_prefix}MTools create_source --name {data_set} "
        f"--population {population} "
        f"--processing_settings {settings}"
    )


def symlink_upstream_warp_root_from_parent(parameters):
    """Symlink warp/ (or legacy warpem/) from parent work for downstream blocks."""
    # The M argument parser stages Warp before M itself on Launch and worker entry.
    _mcore_input_producer(parameters)
    _remove_stale_block_root_warp_companion_links()
    _ensure_canonical_warp_root()
    local = WARP_ROOT
    if _warp_root_is_usable(local) or any((local / "warp_tiltseries").glob("*.xml")):
        return False

    if local.exists() or local.is_symlink():
        if local.is_symlink():
            local.unlink()
        elif local.is_dir():
            shutil.rmtree(local)

    ancestor_warp = None
    for nested_name in WARP_NESTED_NAMES:
        found = project_params.find_in_data_parents(
            parameters.get("data_parent"), nested_name
        )
        if found and Path(found).is_dir():
            ancestor_warp = Path(found)
            break

    if ancestor_warp is None:
        cwd = Path.cwd().resolve()
        for nested_name in WARP_NESTED_NAMES:
            for root in project_params.iter_data_ancestor_roots(
                parameters.get("data_parent") or ""
            ):
                candidate = Path(root).joinpath(nested_name)
                if candidate.is_dir() and candidate.resolve() != (cwd / nested_name).resolve():
                    ancestor_warp = candidate
                    break
            if ancestor_warp is not None:
                break

    if ancestor_warp is None:
        return False

    symlink_relative(str(ancestor_warp.resolve()), str(local))
    logger.info(
        "Symlinked Warp assets for M-core from %s: %s",
        ancestor_warp.parent.name,
        local.name,
    )
    return True


def link_upstream_warp_assets(parameters):
    """Symlink Warp tilt-series settings (and warp tree) from upstream blocks."""
    settings_rel = parameters.get("mcore_warp_settings", WARP_EXPORT_SETTINGS)
    local_settings = Path(settings_rel)

    symlink_upstream_warp_root_from_parent(parameters)

    if not local_settings.exists():
        found_local = _find_warp_settings_in_root(Path.cwd())
        if found_local is not None:
            local_settings.parent.mkdir(parents=True, exist_ok=True)
            symlink_force(str(found_local.resolve()), str(local_settings))

    if not local_settings.exists():
        found = _find_upstream_warp_settings(parameters)
        if found is None:
            found = _bootstrap_warp_assets_from_native(parameters)
        if found is None:
            found = generate_native_warp_assets(parameters)
        if found is None:
            raise FileNotFoundError(
                "Cannot find Warp tilt-series settings for M data source "
                f"(expected {settings_rel} or warp_tiltseries.settings in upstream blocks). "
                "Run tomo_warp_preprocess upstream, ensure an ancestor block contains "
                f"{WARP_EXPORT_SETTINGS} with warp/warp_tiltseries/ and warp/tomostar/, "
                "or use a hybrid workflow with native preprocess (pkl/ + mrc/ metadata)."
            )
        if not local_settings.exists():
            local_settings.parent.mkdir(parents=True, exist_ok=True)
            symlink_force(str(Path(found).resolve()), str(local_settings))

    parameters["mcore_warp_settings"] = str(local_settings)

    _isolate_mcore_warp_state(parameters)
    if _native_warp_assets_need_regeneration():
        logger.info("Refreshing Warp frame movies from native raw TIFFs")
        if generate_native_warp_assets(parameters) is None:
            raise FileNotFoundError(
                "Warp frame movies are invalid and could not be regenerated from native metadata."
            )

    if not WARP_ROOT.is_symlink() and not _warp_root_is_usable(WARP_ROOT):
        settings_source = local_settings.resolve()
        block_root = _upstream_block_root(settings_source)
        asset_root = _warp_asset_root(block_root)
        _symlink_warp_companion_dirs(block_root)
        _mirror_warp_companion_dirs(local_settings, asset_root=asset_root)

    _remove_stale_block_root_warp_companion_links()
    return str(local_settings)


MCORE_STATE_SKIP_NAMES = frozenset({"refinement_temp"})
MCORE_M_SKIP_NAMES = MCORE_STATE_SKIP_NAMES
MCORE_M_SKIP_FILE_PREFIXES = ("mask",)
MCORE_SPECIES_NAME_DEFAULT = "apoferritin"
MCORE_FIRST_ITERATION = 2


def _find_upstream_mcore_population(root_path):
    """Identify the single owned population that this M block can pass on."""
    root_path = Path(root_path).resolve()
    populations = [path for path in (root_path / "m").glob("*.population")
                   if root_path in path.resolve().parents]
    if len(populations) > 1:
        raise ValueError(f"Cannot identify a unique M population in {root_path}")
    return populations[0] if populations else None


def _find_upstream_mcore_root(parameters):
    """Return the nearest ancestor block with a refined M population (for M→M chaining)."""
    kind, root = _mcore_input_producer(parameters)
    return root if kind == "M" else None


def _mcore_input_producer(parameters):
    """Stop at the nearest 3D producer, including blocked or unfinished ones."""
    from pyp.refine.relion import relion5

    cwd = Path.cwd().resolve()
    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent") or ""):
        root_path = Path(root).resolve()
        if root_path == cwd:
            continue
        parent = project_params.load_parameters(str(root_path)) or {}
        block = parent.get("micromon_block", "")
        family = relion5._relion_ref_family_for_block(block)
        if block in relion5.CLASS3D_SELECT_BLOCKS or family in ("Class3D", "InitialModel"):
            raise ValueError("M requires a new completed Refine3D after Class3D, Class Selection or InitialModel")
        if family == "Refine3D":
            return "Refine3D", root_path
        population = _find_upstream_mcore_population(root_path)
        m = root_path / "m"
        pending = (root_path / MCORE_IMPORT_PENDING).exists()
        geometry = (m / "relion_geometry.ready").exists()
        if block in MCORE_BLOCKS or population or pending or geometry:
            if pending:
                raise ValueError(f"Nearest M producer has unfinished first-import setup; rerun that M block: {root_path}")
            if geometry and not (m / "relion_curvature.ready").is_file():
                raise ValueError(f"Unrecorded incomplete first M setup in {root_path}; create a fresh first M block from its Refine3D")
            if population is None or not _population_has_species(population):
                raise ValueError(f"Nearest M producer has no completed population; finish that M block first: {root_path}")
            return "M", root_path
        # Legacy blocks without recorded type still cannot bypass owned newer outputs.
        for family in ("Select3D", "Class3D", "InitialModel", "Refine3D"):
            outputs = list((root_path / "relion" / family).glob("**/*.star"))
            if any(root_path in path.resolve().parents for path in outputs):
                if family != "Refine3D":
                    raise ValueError("M requires a new completed Refine3D after Class3D, Class Selection or InitialModel")
                return family, root_path
    return None, None


def _mcore_species_name_placeholder(value):
    return value in (None, "", "none", MCORE_SPECIES_NAME_DEFAULT)


def _read_species_name_from_population(population_path):
    """Return the registered species' display Name."""
    relative = _read_population_reference(population_path, "Species/Species")
    if relative is None:
        return None
    return _read_warp_xml_param(Path(population_path).parent / relative, "Name")


def _resolve_mcore_species_name(parameters):
    """Return the M-core species name: data_set on first create, then inherited."""
    configured = parameters.get("mcore_species_name")
    if not _mcore_species_name_placeholder(configured):
        return configured

    upstream_root = _find_upstream_mcore_root(parameters)
    if upstream_root is not None:
        parent_params = project_params.load_parameters(str(upstream_root))
        if parent_params and parent_params != 0:
            parent_name = parent_params.get("mcore_species_name")
            if not _mcore_species_name_placeholder(parent_name):
                return parent_name

        upstream_population = _find_upstream_mcore_population(upstream_root)
        if upstream_population:
            inherited_name = _read_species_name_from_population(upstream_population)
            if inherited_name:
                return inherited_name

    return parameters.get("data_set") or MCORE_SPECIES_NAME_DEFAULT


def _ensure_mcore_species_name(parameters):
    """Persist the resolved species name on the block parameters."""
    parameters["mcore_species_name"] = _resolve_mcore_species_name(parameters)
    return parameters["mcore_species_name"]


def _symlink_mcore_entry(src, dst):
    """Symlink one upstream m/ file when the local path is absent or stale."""
    src = Path(src).resolve()
    dst = Path(dst)
    if dst.exists() or dst.is_symlink():
        try:
            if dst.is_symlink() and dst.resolve() == src:
                return
        except OSError:
            pass
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    symlink_relative(str(src), str(dst))


def _copy_mcore_entry(src, dst):
    """Copy one upstream m/ file so local writes do not mutate the parent."""
    src = Path(src).resolve()
    dst = Path(dst)
    if dst.exists() or dst.is_symlink():
        if not dst.is_symlink() and dst.is_file():
            try:
                if (
                    dst.stat().st_nlink == 1
                    and dst.stat().st_mtime >= src.stat().st_mtime
                    and dst.stat().st_size == src.stat().st_size
                ):
                    return
            except OSError:
                pass
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _symlink_mcore_tree(src, dst, *, skip_names=MCORE_M_SKIP_NAMES):
    """Recursively stage upstream m/ contents into this block.

    - Live working files under ``species/<name>/`` are copied so MCore can
      overwrite them locally without mutating the parent.
    - ``mtools.settings`` is copied so downstream blocks keep an independent
      MTools settings file.
    - Top-level mask files (e.g. ``mask.mrc``) are not staged; chained
      blocks reuse the species mask already under ``species/``.
    - Parent version snapshots under ``species/*/versions/<id>/`` are not
      staged. Publishing those at Launch/GPU start made inherited
      reconstructions appear before this block produced any maps.
    - Everything else is linked file-by-file.
    """
    src = Path(src)
    if src.name in skip_names or src.name.endswith(".population"):
        return
    if src.is_file():
        # Do not propagate the Relion/MTools create_mask output into children.
        if src.parent.name == "m" and src.name.startswith(MCORE_M_SKIP_FILE_PREFIXES) and src.suffix == ".mrc":
            return
        # species/<name>/* live maps/metadata — copy, don't symlink.
        if (src.parent.parent.name == "species"
                or src.name in ("mtools.settings", mcore_weights.RECEIPT_NAME)):
            _copy_mcore_entry(src, dst)
        else:
            _symlink_mcore_entry(src, dst)
        return
    if not src.is_dir():
        return
    # Keep an empty local versions/ folder; do not import parent snapshots.
    if src.name == "versions" and src.parent.parent.name == "species":
        dst.mkdir(parents=True, exist_ok=True)
        return
    if src.parent.name == "versions":
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.iterdir()):
        _symlink_mcore_tree(item, dst / item.name, skip_names=skip_names)


def _mcore_has_local_version_snapshots(parameters):
    """Return True when this block already owns version snapshots under species/versions."""
    species_dir, species_name = _mcore_species_dir(parameters)
    if species_dir is None or not species_name:
        return False
    species_resolved = Path(species_dir).resolve()
    for path in _list_local_mcore_version_dirs(species_dir, species_name):
        if Path(path).resolve() != species_resolved:
            return True
    return False


def _clear_mcore_frealign_artifacts(parameters=None, *, force=False):
    """Remove staged/published reconstruction files so inherited maps cannot reappear.

    On re-runs of a block that already has local M-core version snapshots, keep
    existing ``frealign/maps`` artifacts so reconstructions accumulate instead of
    being wiped and overwritten.
    """
    if not force and parameters is not None and _mcore_has_local_version_snapshots(parameters):
        logger.info(
            "Keeping existing M-core reconstructions so re-run iterations accumulate"
        )
        return
    removed = 0
    for directory in (Path("frealign") / "maps", Path("frealign") / "log"):
        if not directory.is_dir():
            continue
        for path in directory.iterdir():
            try:
                if path.is_symlink() or path.is_file():
                    path.unlink()
                    removed += 1
                elif path.is_dir():
                    shutil.rmtree(path)
                    removed += 1
            except OSError as exc:
                logger.warning("Could not remove M-core artifact %s: %s", path, exc)
    if removed:
        logger.info("Cleared %d staged M-core reconstruction artifact(s)", removed)


def _strip_inherited_mcore_versions():
    """Remove any leftover parent version snapshots under local species/versions."""
    removed = 0
    for versions_dir in Path("m").glob("species/*/versions"):
        if not versions_dir.is_dir():
            continue
        for path in list(versions_dir.iterdir()):
            if not path.is_symlink():
                continue
            try:
                path.unlink()
                removed += 1
            except OSError as exc:
                logger.warning("Could not remove inherited M-core version %s: %s", path, exc)
    if removed:
        logger.info("Removed %d inherited M-core version symlink(s)", removed)


def _stage_upstream_mcore_m_folder(upstream_root):
    """Stage inherited working state; native temporary work is rebuilt locally."""
    upstream_m = Path(upstream_root) / "m"
    if not upstream_m.is_dir():
        return False
    local_m = Path("m")
    local_m.mkdir(exist_ok=True)
    for item in sorted(upstream_m.iterdir()):
        _symlink_mcore_tree(item, local_m / item.name)
    _strip_inherited_mcore_versions()
    return True


def symlink_upstream_mcore_from_parent(parameters):
    """Symlink parent m/ tree when this block continues upstream M-core refinement."""
    population = _population_path(parameters)
    if Path(population).is_file() and _population_has_species(population):
        return False

    upstream_root = _find_upstream_mcore_root(parameters)
    if upstream_root is None:
        return False
    upstream_population = _find_upstream_mcore_population(upstream_root)
    _validate_mcore_population(upstream_population)
    if not _stage_upstream_mcore_m_folder(upstream_root):
        return False

    # _symlink_mcore_tree skips .population files, so propagate the parent
    # population explicitly to carry its refinement settings downstream.
    if upstream_population is not None:
        _write_adapted_mcore_population(parameters, upstream_population)

    _ensure_mcore_species_name(parameters)
    logger.info(
        "Symlinked M-core state from upstream block %s into m/ (species %s)",
        upstream_root.name,
        parameters.get("mcore_species_name"),
    )
    return True


def _read_population_reference(population_path, xml_path):
    """Return the first registered Source/Species path, decoded from native XML."""
    import xml.etree.ElementTree as ET

    population = Path(population_path)
    if not population.is_file():
        return None
    entry = ET.parse(population).find(xml_path)
    return entry.get("Path") if entry is not None else None


def _read_warp_xml_param(path, name):
    """Read a native XML parameter when its file and value are present."""
    import xml.etree.ElementTree as ET

    path = Path(path)
    if not path.is_file():
        return None
    setting = ET.parse(path).find(f"Param[@Name='{name}']")
    return setting.get("Value") if setting is not None else None


def _read_population_source_path(population_path):
    """Return the first registered Source path."""
    return _read_population_reference(population_path, "Sources/Source")


def _read_warp_xml_guid(path):
    """Return the GUID parameter from a native .source or .species file."""
    return _read_warp_xml_param(path, "GUID")


def _resolve_population_relative_path(population_path, relative_path):
    """Resolve a population Source/Species path relative to the population file."""
    return (Path(population_path).parent / relative_path).resolve()


def _sync_population_guids(population_path):
    """Align registered Source/Species GUIDs with their local native files."""
    import xml.etree.ElementTree as ET

    population = Path(population_path)
    if not population.is_file():
        return False
    tree = ET.parse(population)
    changed = False
    entries = tree.findall("Sources/Source") + tree.findall("Species/Species")
    for entry in entries:
        relative = entry.attrib["Path"]
        target = _resolve_population_relative_path(population, relative)
        file_guid = _read_warp_xml_guid(target)
        if file_guid and file_guid != entry.get("GUID"):
            logger.info("Syncing population %s GUID for %s (%s -> %s)",
                        entry.tag.lower(), relative, entry.get("GUID"), file_guid)
            entry.set("GUID", file_guid)
            changed = True
    if changed:
        tree.write(population, encoding="utf-8", xml_declaration=True)
    return changed


def _validate_population_guids(population_path):
    """Raise when registered Source/Species GUIDs disagree with their files."""
    import xml.etree.ElementTree as ET

    population = Path(population_path)
    if not population.is_file():
        return
    tree = ET.parse(population)
    entries = tree.findall("Sources/Source") + tree.findall("Species/Species")
    for entry in entries:
        target = _resolve_population_relative_path(population, entry.attrib["Path"])
        file_guid = _read_warp_xml_guid(target)
        if file_guid and file_guid != entry.get("GUID"):
            raise ValueError(
                f"M population {entry.tag} GUID {entry.get('GUID')} does not match "
                f"{target} ({file_guid})"
            )


def _adapt_population_for_block(content, population_name, source_path):
    """Keep population identity while pointing its source at this child's file."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(content)
    root.find("Param[@Name='Name']").set("Value", str(population_name))
    if source_path:
        source = root.find("Sources/Source")
        if source is None:
            raise ValueError("M population has no registered source to adapt")
        source.set("Path", str(source_path))
    return ET.tostring(root, encoding="unicode")


def _read_source_name_from_population(population_path):
    """Read the first registered source's actual native Name."""
    population = Path(population_path)
    relative = _read_population_source_path(population)
    if relative is None:
        raise ValueError(f"M population has no registered source: {population}")
    path = population.parent / relative
    name = _read_warp_xml_param(path, "Name")
    if not name:
        raise ValueError(f"M source has no Name: {path}")
    return name


def _chained_mcore_source_rel(data_set, series_dir=None):
    series_dir = Path(series_dir or WARP_TILTSERIES_DIR)
    return f"../{WARP_ROOT.name}/{series_dir.name}/{data_set}.source"


def _write_adapted_mcore_population(parameters, upstream_population):
    """Propagate the parent population into this block's m/ folder.

    Writes an adapted copy of the upstream ``.population`` (preserving its
    population Name, ``<LastRefinementOptions>``, and species/source references)
    rather than symlinking it, so downstream blocks keep the same population
    identity as the parent while pointing the data source at this block's own
    warp tree.
    """
    data_set = parameters.get("data_set")
    population_name = _resolve_mcore_population_name(parameters)
    source_rel = _chained_mcore_source_rel(data_set, _mcore_series_dir(parameters))
    content = Path(upstream_population).read_text(encoding="utf-8")
    local_population = Path(_population_path(parameters))
    local_population.parent.mkdir(parents=True, exist_ok=True)
    # Drop any stale child-named population left by older chaining logic.
    stale = Path(f"m/{data_set}.population")
    if stale != local_population and (stale.is_file() or stale.is_symlink()):
        stale.unlink()
    local_population.write_text(
        _adapt_population_for_block(content, population_name, source_rel),
        encoding="utf-8",
    )
    return local_population


def _materialize_chained_mcore_source(parameters, upstream_population):
    """Copy the registered source, keeping its Name, GUID and item inventory intact."""
    local_source = _mcore_series_dir(parameters) / f"{parameters.get('data_set')}.source"
    if not _is_materialized_file(local_source):
        relative = _read_population_source_path(upstream_population)
        if not relative:
            raise FileNotFoundError(f"Upstream M population has no data source: {upstream_population}")
        source = (Path(upstream_population).parent / relative).resolve()
        _copy_mcore_entry(source, local_source)
    return str(local_source)


def link_upstream_mcore_state(parameters, upstream_root=None):
    """Continue M-core refinement from an upstream block's population and species."""
    upstream_root = upstream_root or _find_upstream_mcore_root(parameters)
    population = _population_path(parameters)
    if _population_has_species(population):
        parameters["mcore_skip_mtools_setup"] = True
        return True

    if upstream_root is None:
        return False

    upstream_population = _find_upstream_mcore_population(upstream_root)
    if upstream_population is None:
        return False
    _validate_mcore_population(upstream_population)

    local_m = Path("m")
    local_m.mkdir(exist_ok=True)
    _stage_upstream_mcore_m_folder(upstream_root)

    _write_adapted_mcore_population(parameters, upstream_population)

    parameters["mcore_skip_mtools_setup"] = True
    parameters["mcore_chain_from"] = str(upstream_root)
    _ensure_mcore_species_name(parameters)

    species_dir, species_name = _mcore_species_dir(parameters)
    prior_versions = (
        len(_list_mcore_version_dirs(species_dir, species_name))
        if species_dir is not None
        else 0
    )

    logger.info(
        "Continuing M-core refinement from upstream block %s (population %s, %s prior iterations)",
        upstream_root.name,
        upstream_population.name,
        prior_versions,
    )
    return True


def _materialize_mcore_working_tree(path):
    """Detach mutable working directories and files before native writes."""
    path = Path(path)
    _materialize_mcore_warp_path(path)
    if path.is_dir():
        for child in path.iterdir():
            _materialize_mcore_working_tree(child)


def _isolate_mcore_population_state(parameters):
    """Detach every registered source/species file before native population writes."""
    import xml.etree.ElementTree as ET

    block = Path.cwd()

    def local_file(path):
        # Check the lexical path before following inherited links to the parent.
        path = Path(os.path.abspath(path))
        if not path.is_relative_to(block):
            raise ValueError(f"M-core mutable state must be inside the child block: {path}")
        for parent in reversed(path.parents):
            if parent != block and parent.is_relative_to(block):
                _materialize_mcore_warp_path(parent)
        _materialize_mcore_warp_path(path)
        return path

    population = local_file(_population_path(parameters))
    root = ET.parse(population).getroot()
    for node in root.findall("Sources/Source"):
        source = local_file(population.parent / node.attrib["Path"])
        for item in ET.parse(source).findall("Files/File"):
            item_path = local_file(source.parent / item.attrib["Name"])
            local_file(item_path.with_suffix(".xml"))
    for node in root.findall("Species/Species"):
        species = local_file(population.parent / node.attrib["Path"])
        # Live maps, particle trajectories, masks and denoiser files share this directory.
        for path in species.parent.iterdir():
            if path.is_file():
                local_file(path)
    _materialize_mcore_working_tree(Path("m/refinement_temp"))


def validate_mcore_upstream(parameters, require_relion=True):
    """Ensure upstream inputs required by M are present."""
    if require_relion:
        for filename in MCORE_RELION_STAGED[:3]:
            path = _relion_refine3d_path(parameters, filename)
            if not _is_materialized_file(path):
                raise FileNotFoundError(
                    f"Missing local Relion Refine3D input for M-refinement: {path}"
                )
    else:
        population = _population_path(parameters)
        if not _population_has_species(population):
            raise FileNotFoundError(
                f"M population has no species after upstream chaining: {population}"
            )
        if not _population_has_sources(population):
            raise FileNotFoundError(
                f"M population has no data source after upstream chaining: {population}"
            )
        source_rel = _read_population_source_path(population)
        if source_rel:
            local_source = Path("m") / source_rel
            if not local_source.is_file():
                raise FileNotFoundError(
                    f"Missing local M data source after upstream chaining: {local_source}"
                )

    settings = parameters.get("mcore_warp_settings", WARP_EXPORT_SETTINGS)
    if not os.path.exists(settings):
        raise FileNotFoundError(
            f"Missing Warp processing settings for M data source: {settings}"
        )

    if _native_warp_assets_need_regeneration():
        raise FileNotFoundError(
            "Warp frame movies or averages are missing under warp/warp_frameseries/. "
            "Re-run the M-core Launch job to regenerate native Warp assets."
        )


def prepare_mcore_refine(parameters):
    """Stage upstream state and assets without publishing reconstructions."""
    _enable_cuda_cache_disable()
    inherit_upstream_mcore_params(parameters)
    upstream_root = _find_upstream_mcore_root(parameters)
    chained = link_upstream_mcore_state(parameters, upstream_root)
    pending = MCORE_IMPORT_PENDING.is_file()
    if not chained or pending:
        link_upstream_relion_refine3d(parameters)
    if chained and upstream_root is not None:
        link_upstream_warp_assets_from_mcore(parameters, upstream_root)
    else:
        link_upstream_warp_assets(parameters)
    if chained and upstream_root is not None:
        upstream_population = _find_upstream_mcore_population(upstream_root)
        if upstream_population:
            _materialize_chained_mcore_source(parameters, upstream_population)
    if chained:
        _isolate_mcore_population_state(parameters)
    if not pending:
        _sync_population_guids(_population_path(parameters))
    _validate_population_guids(_population_path(parameters))
    validate_mcore_upstream(parameters, require_relion=not chained)
    _ensure_mcore_species_name(parameters)
    # Inherited versions are no longer staged. Clear leftover frealign maps only
    # on a fresh block; re-runs keep prior reconstructions so they accumulate.
    _strip_inherited_mcore_versions()
    _clear_mcore_frealign_artifacts(parameters)
    return parameters


def _resolve_mcore_population_name(parameters):
    """Return the M population basename (no ``.population`` suffix).

    Fresh blocks use ``data_set``. Chained M→M blocks keep the immediate
    parent's population name so EstimateWeights / MCore address the same
    population identity as the upstream block (and so
    ``m/refinement_temp/<source>/`` stays aligned with that population).
    """
    upstream_root = _find_upstream_mcore_root(parameters)
    if upstream_root is not None:
        upstream_population = _find_upstream_mcore_population(upstream_root)
        if upstream_population is not None:
            return upstream_population.stem
        parent_params = project_params.load_parameters(str(upstream_root))
        if parent_params and parent_params != 0:
            parent_data_set = parent_params.get("data_set")
            if parent_data_set:
                return parent_data_set
    return parameters.get("data_set")


def _population_path(parameters):
    return f"m/{_resolve_mcore_population_name(parameters)}.population"


def _select_mcore_mask(parameters):
    """Return the requested input mask, or None to keep the inherited mask."""
    if as_bool(parameters.get("mcore_refine_auto_mask", False)):
        return create_mask(parameters)
    supplied = parameters.get("mcore_refine_mask_path")
    if supplied:
        return Path(project_params.resolve_path(supplied))
    return None


def _mcore_mask_reference(parameters):
    """Use the current M reference for continuation, otherwise the Relion map."""
    configured = parameters.get("mcore_refine_mask_reference")
    if configured:
        return str(project_params.resolve_path(configured))

    species_dir, species_name = _mcore_species_dir(parameters)
    if species_dir is not None:
        # Use the unsharpened filtered map, not sharpening-dependent amplitudes.
        return str(Path(species_dir) / f"{species_name}_filt.mrc")

    local = _relion_refine3d_path(parameters, "run_class001.mrc")
    if Path(local).is_file():
        return local

    ancestors = project_params.glob_in_nearest_data_ancestor(
        parameters.get("data_parent"), "relion/Refine3D/*/run_class001.mrc"
    )
    if ancestors:
        return str(ancestors[-1])
    return local


def _mcore_mask_grid(path):
    """Read the centered grid written by nextPYP, RELION or M."""
    header = mrc.readHeaderFromFile(str(path))
    shape = tuple(header[f"n{axis}"] for axis in "zyx")
    pixels = [header[f"{axis}len"] / header[f"m{axis}"] for axis in "xyz"]
    if not np.all(np.isfinite(pixels)) or min(pixels) <= 0 or not np.allclose(pixels, pixels[0]):
        raise ValueError(f"M-core masks require positive isotropic sampling: {path}")
    return shape, pixels[0]


def _require_mcore_mask_frame(path):
    """Only canonical centered grids can be installed without moving voxels."""
    header = mrc.readHeaderFromFile(str(path))
    axes = tuple(header[key] for key in ("mapc", "mapr", "maps"))
    offsets = [header[key] for key in (
        "nxstart", "nystart", "nzstart", "xorigin", "yorigin", "zorigin")]
    if axes != (1, 2, 3) or any(value != 0 for value in offsets):
        raise ValueError(f"M-core masks require canonical axes, zero starts and zero origin: {path}")
    return header


def _write_mcore_mask(source, destination):
    """Write a binary mask and replace the local destination without following links."""
    destination = Path(destination)
    if not destination.parent.resolve().is_relative_to(Path.cwd().resolve()):
        raise ValueError("M-core replacement masks must be written inside the current block")

    header = _require_mcore_mask_frame(source)
    mask = mrc.read(str(source))
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError(f"M-core requires a binary mask containing only 0 and 1: {source}")
    mask = mask.astype(np.float32)
    if not np.any(mask):
        raise ValueError(f"M-core mask is empty: {source}")

    # mrc.write resets sampling counts to array dimensions; retain voxel spacing.
    _mcore_mask_grid(source)
    pixel_header = {
        f"{axis}len": header[f"{axis}len"] / header[f"m{axis}"] * header[f"n{axis}"]
        for axis in "xyz"
    }
    with tempfile.TemporaryDirectory(prefix="mcore-mask-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "mask.mrc"
        mrc.write(mask, str(staged), header=pixel_header)
        staged.replace(destination)


def create_mask(parameters):
    """Generate a new mask from the current reference."""
    os.makedirs("m", exist_ok=True)
    if not Path("m").resolve().is_relative_to(Path.cwd().resolve()):
        raise ValueError("M-core mask workspace must be local to the current block")
    reference = _mcore_mask_reference(parameters)
    if not Path(reference).is_file():
        raise FileNotFoundError(f"M-core auto-mask reference not found: {reference}")

    mask_path = Path("m/mask.mrc")
    mask_path.unlink(missing_ok=True)
    threshold = parameters.get('mcore_refine_mask_threshold', 0.0)
    if threshold in (None, ""):
        threshold = 0.0
    command = (
        "relion_mask_create"
        f" --i {shlex.quote(str(reference))}"
        f" --o {shlex.quote(str(mask_path))}"
        f" --ini_threshold {threshold}"
    )
    logger.info("Creating M-core auto mask: %s", command)
    _run_warptools_command(command)
    return mask_path


def _write_mcore_species_xml(tree, path):
    """Replace the local species file atomically after an editable setting changes."""
    temporary = Path(path).with_suffix(".species.tmp")
    tree.write(temporary, encoding="utf-8", xml_declaration=True)
    temporary.replace(path)


def _enable_species_manual_mask(species_file):
    """Enable the manual mask stored beside the species."""
    import xml.etree.ElementTree as ET

    tree = ET.parse(species_file)
    setting = tree.find("Param[@Name='MaskUseManual']")
    if setting is None:
        setting = ET.SubElement(tree.getroot(), "Param", Name="MaskUseManual")
    setting.set("Value", "True")
    _write_mcore_species_xml(tree, species_file)


def _apply_mcore_mask_to_species(parameters, mask_path=None):
    """Install a requested mask only when it matches the current M grid."""
    if mask_path is None:
        return
    species_dir, species_name = _mcore_species_dir(parameters)
    if species_dir is None or not species_name:
        raise ValueError("Cannot install a mask without an existing M-core species")

    species_dir = Path(species_dir)
    destination = species_dir / f"{species_name}_mask.mrc"

    source_shape, source_pixel = _mcore_mask_grid(mask_path)
    _require_mcore_mask_frame(destination)
    target_shape, target_pixel = _mcore_mask_grid(destination)
    reference = species_dir / f"{species_name}_filt.mrc"
    if not reference.is_file():
        reference = species_dir / f"{species_name}_filtsharp.mrc"
    _require_mcore_mask_frame(reference)
    reference_shape, reference_pixel = _mcore_mask_grid(reference)
    if (source_shape != target_shape or reference_shape != target_shape
            or not np.allclose((source_pixel, reference_pixel), target_pixel)):
        raise ValueError(
            "M-core replacement mask must match the current M grid. Generate it from the current full M reference."
        )

    _write_mcore_mask(mask_path, destination)
    species_file = species_dir / f"{species_name}.species"
    _materialize_mcore_warp_path(species_file)
    _enable_species_manual_mask(species_file)
    logger.info("Installed M-core species mask %s", destination)


def _symmetry_text(value):
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.lower() in ("none", "null"):
        return ""
    return text


def _mcore_species_symmetry(parameters):
    """Point-group symmetry passed to MTools create_species.

    M-core forwards the particle tab, so a missing particle_sym is filled with
    the schema default C1. The half-maps come from Relion, whose symmetry is
    relion_gui_ref_sym (for example O). That value must win over the default.
    """
    for key in ("relion_gui_ref_sym", "relion_gui_io_sym"):
        text = _symmetry_text(parameters.get(key))
        if text:
            return text

    particle = _symmetry_text(parameters.get("particle_sym"))
    if particle and particle.upper() != "C1":
        return particle

    initial = _symmetry_text(parameters.get("relion_initial_optimize_sym"))
    if initial and initial.upper() != "C1":
        return initial

    return particle or "C1"


def _centered_angst_to_tomo_pixels(centered, size, pixel_size):
    """Inverse of _relion5_centered_coords_angst.

    Relion 5 stores rlnCenteredCoordinate*Angst as
    (pixel - size/2) * tiltSeriesPixelSize. MTools still wants the pixel.
    """
    return float(centered) / float(pixel_size) + float(size) / 2.0


def _read_mtools_particle_table(parameters, particles_path):
    """Read the intended particle rows and their matching tomogram grids once."""
    columns, rows = _read_star_loop_rows(particles_path, "particles")
    tomograms = _find_mcore_tomograms_star(parameters)
    sizes = _global_tomo_sizes(tomograms) if tomograms is not None else {}
    return columns, rows, tomograms, sizes


def _mtools_particles_star(parameters, particles_path):
    """Build the MTools sidecar without editing the original RELION table."""
    table = _read_mtools_particle_table(parameters, particles_path)
    return _write_mtools_particle_sidecar(particles_path, *table)


def _write_mtools_particle_sidecar(particles_path, columns, rows, tomograms, sizes):
    """STAR MTools create_species can read.

    Relion 5 particles use rlnCenteredCoordinate*Angst. This MTools build
    requires rlnCoordinateX/Y/Z in unbinned tomogram pixels and refuses the
    table otherwise. The sidecar absorbs S @ origin and flattens S @ A;
    it uses the same native/reference basis as the converted M XML.
    The Relion file is left untouched (it is often hardlinked
    to the refinement job); the pixel columns are written to a sidecar.
    """
    particles_path = Path(particles_path)
    if not columns or not rows:
        raise RuntimeError(f"{particles_path} has no intended particles to import")

    needed = (
        "rlnCenteredCoordinateXAngst",
        "rlnCenteredCoordinateYAngst",
        "rlnCenteredCoordinateZAngst",
        "rlnTomoName",
    )
    missing = [name for name in needed if name not in columns]
    if missing:
        raise RuntimeError(
            f"{particles_path} has no rlnCoordinateX/rlnCoordinateY and is also "
            f"missing {', '.join(missing)}, so MTools pixel coordinates cannot be recovered"
        )

    if tomograms is None:
        raise RuntimeError(
            f"{particles_path} stores Relion 5 centered coordinates. MTools needs "
            "rlnCoordinateX/Y/Z in tomogram pixels, and no relion/*tomograms.star "
            "was found to supply the tomogram size"
        )
    name_at = columns.index("rlnTomoName")
    out_columns = list(columns)
    for name in ("rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ"):
        if name not in out_columns:
            out_columns.append(name)
    out_rows = []
    for tokens in rows:
        series = _series_from_tomo_name(tokens[name_at])
        if series not in sizes:
            raise ValueError(f"{tomograms} has no coordinate grid for {series}")
        size_x, size_y, size_z, pixel_size, _hand = sizes[series]
        if not np.isfinite(pixel_size) or pixel_size <= 0:
            raise ValueError(f"Invalid coordinate sampling for {series}")
        centered, basis = relion_particle_pose(columns, tokens)
        coordinates = np.array([size_x, size_y, size_z]) / 2 + centered / pixel_size
        values = dict(zip(columns, tokens))
        values.update({"rlnCoordinate" + axis: f"{value:.9f}"
                       for axis, value in zip("XYZ", coordinates)})
        values.update({"rlnAngle" + axis: f"{value:.9f}"
                       for axis, value in zip(("Rot", "Tilt", "Psi"), relion_angles_from_matrix(basis))})
        values.update({"rlnOrigin" + axis + "Angst": "0" for axis in "XYZ"})
        values.update({"rlnTomoSubtomogram" + axis: "0" for axis in ("Rot", "Tilt", "Psi")})
        values.update({"rlnCenteredCoordinate" + axis + "Angst": f"{value:.9f}"
                       for axis, value in zip("XYZ", centered)})
        if values.get("rlnRandomSubset") not in ("1", "2"):
            raise ValueError("First M import requires established RELION half labels 1/2")
        out_rows.append([values[col] for col in out_columns])

    dest = Path("m") / "particles_mtools.star"
    if particles_path.resolve() == dest.resolve():
        raise ValueError("M import requires the original RELION table, not its generated sidecar")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    shutil.copy2(particles_path, dest)
    _rewrite_particles_block(dest, out_columns, out_rows)
    logger.info(
        "Wrote MTools pixel coordinates for %d particles to %s",
        len(out_rows),
        dest,
    )
    return str(dest)


def _mtools_coordinate_pixel(sizes, names):
    """Require one actual STAR coordinate sampling for the MTools CLI."""
    pixels = {sizes[name][3] for name in names}
    if len(pixels) != 1 or not np.isfinite(next(iter(pixels))) or next(iter(pixels)) <= 0:
        raise ValueError("MTools import requires one positive coordinate pixel size per collection")
    return pixels.pop()


def _mtools_coords_angpix(parameters, particles_path):
    """Coordinate sampling from referenced tomograms, never particle images.

    MTools accepts one --angpix_coords value per import. A consistent
    collection must therefore have one physical coordinate sampling.
    """
    columns, rows, tomograms, sizes = _read_mtools_particle_table(parameters, particles_path)
    if tomograms is None:
        raise ValueError("First M import requires its matching tomogram STAR")
    names = {_series_from_tomo_name(row[columns.index("rlnTomoName")]) for row in rows}
    return _mtools_coordinate_pixel(sizes, names)


def _mtools_particle_inputs(parameters, particles_path):
    """Validate the intended RELION grid against its fresh M source settings."""
    settings = Path(parameters.get("mcore_warp_settings", WARP_EXPORT_SETTINGS))
    if not settings.is_file():
        settings = Path(WARP_EXPORT_SETTINGS)
    dimensions, pixel = warp_coordinate_grid(settings)
    columns, rows, tomograms, sizes = _read_mtools_particle_table(parameters, particles_path)
    if tomograms is None:
        raise ValueError("First M import requires the intended tomogram STAR")
    if not columns or not rows:
        raise ValueError("First M import has no intended particles")
    names = {_series_from_tomo_name(row[columns.index("rlnTomoName")]) for row in rows}
    for name in names:
        if name not in sizes:
            raise ValueError(f"Missing intended tomogram {name} in {tomograms}")
        size_x, size_y, size_z, coordinate_pixel, _hand = sizes[name]
        if not coordinate_grids_match(dimensions, pixel, [size_x, size_y, size_z], coordinate_pixel):
            raise ValueError(f"RELION coordinate grid disagrees with the fresh M source: {name}")
    coordinate_pixel = _mtools_coordinate_pixel(sizes, names)
    star_path = _write_mtools_particle_sidecar(particles_path, columns, rows, tomograms, sizes)
    return star_path, coordinate_pixel


def create_species(parameters):
    
    """
    MTools 2.0.0+844343b6327c7775ae56e82e409e82da715c646d
    Copyright (C) 2025 MTools
    -p, --population          Required. Path to the .population file to which to add the new data source.
    -n, --name                Required. Name of the new species.
    -d, --diameter            Required. Molecule diameter in Angstrom.
    -s, --sym                 (Default: C1) Point symmetry, e.g. C1, D7, O.
    --helical_units           (Default: 1) Number of helical asymmetric units (only relevant for helical symmetry).
    --helical_twist           Helical twist in degrees, positive = right-handed (only relevant for helical symmetry).
    --helical_rise            Helical rise in Angstrom (only relevant for helical symmetry).
    --helical_height          Height of the helical segment along the Z axis in Angstrom (only relevant for helical symmetry).
    -t, --temporal_samples    (Default: 1) Number of temporal samples in each particle pose's trajectory.
    --half1                   Required. Path to first half-map file.
    --half2                   Required. Path to second half-map file.
    -m, --mask                Required. Path to a tight binary mask file. M will automatically expand and smooth it based on current resolution
    --angpix                  Override pixel size value found in half-maps.
    --angpix_resample         Resample half-maps and masks to this pixel size.
    --lowpass                 Optional low-pass filter (in Angstrom), applied to both half-maps.
    --particles_relion        Path to _data.star-like particle metadata from RELION.
    --particles_m             Path to particle metadata from M.
    --angpix_coords           Override pixel size for RELION particle coordinates.
    --angpix_shifts           Override pixel size for RELION particle shifts.
    --ignore_unmatched        Don't fail if there are particles that don't match any data sources.
    --dont_use_denoiser       Use low-pass filtering for regularization instead of a denoiser.
    -o, --output              Optionally, override default path where the .species file and all data will be saved.
    --dont_version            If set, the source will not be versioned.
    --help                    Display this help screen.
    --version                 Display version information.
    """

    half1 = parameters.get('mcore_relion_half1') or _relion_refine3d_path(parameters, 'run_half1_class001_unfil.mrc')
    half2 = parameters.get('mcore_relion_half2') or _relion_refine3d_path(parameters, 'run_half2_class001_unfil.mrc')
    particles = parameters.get('mcore_relion_particles') or _relion_refine3d_path(parameters, 'run_data.star')
    angpix_shifts = None
    if mcore_frame_series(parameters):
        from pyp.postprocess import warptools_fs

        particles, angpix_coords, angpix_shifts = warptools_fs.mtools_particle_inputs(parameters, particles)
    else:
        particles, angpix_coords = _mtools_particle_inputs(parameters, particles)
    sidecar = Path(particles).name == "particles_mtools.star"
    species_name = _ensure_mcore_species_name(parameters)
    diameter = _mtools_cli_number(
        parameters.get('mcore_species_diameter') or 2 * parameters.get('particle_rad', 65)
    )
    sym = _mcore_species_symmetry(parameters)
    parameters["particle_sym"] = sym
    angpix_resample = _mcore_angpix_resample(parameters)
    lowpass = _mtools_cli_number(parameters.get('mcore_species_lowpass', 12))

    command = (
        f"{get_warptools_path(libs_first=True)}MTools create_species"
        f" --population {_population_path(parameters)}"
        f" --name {shlex.quote(species_name)}"
        f" --diameter {diameter}"
        f" --sym {sym}"
        f" --temporal_samples {_mtools_cli_number(parameters.get('mcore_species_temporal_samples', 1))}"
        f" --half1 {half1}"
        f" --half2 {half2}"
        f" --particles_relion {particles}"
        f" --angpix_resample {angpix_resample}"
        f" --lowpass {lowpass}"
    )
    if angpix_coords:
        command += f" --angpix_coords {_mtools_cli_number(angpix_coords)}"
        if angpix_shifts:
            command += f" --angpix_shifts {_mtools_cli_number(angpix_shifts)}"
    elif sidecar:
        logger.warning(
            "Tilt-series pixel size unknown; MTools will scale the converted coordinates by rlnImagePixelSize"
        )
    if Path('m/mask.mrc').is_file():
        command += " --mask m/mask.mrc"
    if parameters.get('mcore_species_disable_denoiser', False):
        command += " --dont_use_denoiser"
    _run_mcore_with_publishing(parameters, command)
    if not _population_has_species(_population_path(parameters)):
        raise RuntimeError(
            "MTools create_species did not register any species in the population. "
            "Check Relion inputs, particle names, and that the job has GPU access for map resampling."
        )

def _mcore_species_dir(parameters):
    """Return the registered species folder and native filename stem."""
    population = Path(_population_path(parameters))
    relative = _read_population_reference(population, "Species/Species")
    if relative is None:
        return None, None
    species = population.parent / relative
    return species.parent.resolve(), species.stem


def _mcore_version_mtime(version_dir, species_name):
    for suffix in ("_half1.mrc", "_filtsharp.mrc", "_filt.mrc"):
        path = version_dir / f"{species_name}{suffix}"
        if path.is_file():
            return path.stat().st_mtime
    return version_dir.stat().st_mtime


def _list_mcore_version_dirs(species_dir, species_name):
    """Return M-core version directories oldest-first (maps under versions/).

    When MCore has written version snapshots, only those directories are
    returned. The species root holds the live working maps (same content as
    the latest snapshot) and must not be published as an extra iteration.
    """
    versions_dir = species_dir / "versions"
    version_dirs = []
    if versions_dir.is_dir():
        version_dirs = [path for path in versions_dir.iterdir() if path.is_dir()]
        version_dirs.sort(key=lambda path: _mcore_version_mtime(path, species_name))

    if version_dirs:
        return version_dirs

    root_half1 = species_dir / f"{species_name}_half1.mrc"
    if root_half1.is_file():
        return [species_dir]
    return []


def _mcore_map_radius(parameters, map_path):
    """Radius in voxels on the actual reconstruction grid."""
    _, angpix = _mcore_mask_grid(map_path)
    diameter = float(parameters.get("mcore_species_diameter") or 0)
    if diameter <= 0:
        diameter = 2 * float(parameters.get("particle_rad") or 65)
    return (diameter / 2) / angpix


def _mcore_reconstruction_name(parameters, class_num, iteration):
    return f"{parameters.get('data_set')}_r{class_num:02d}_{iteration:02d}"


def _mcore_display_iteration(version_index):
    """Map M-core version index to nextpyp iteration (first refinement is 2, like _r01_02)."""
    return version_index + MCORE_FIRST_ITERATION - 1


def _mcore_max_published_iteration(parameters, class_num=1):
    """Highest reconstruction iteration already present under frealign/maps."""
    maps_dir = Path("frealign") / "maps"
    data_set = parameters.get("data_set")
    if not data_set or not maps_dir.is_dir():
        return MCORE_FIRST_ITERATION - 1
    pattern = re.compile(
        rf"^{re.escape(str(data_set))}_r{class_num:02d}_(\d{{2}})(?:[._]|$)"
    )
    max_iter = MCORE_FIRST_ITERATION - 1
    for path in maps_dir.iterdir():
        match = pattern.match(path.name)
        if match:
            max_iter = max(max_iter, int(match.group(1)))
    return max_iter


def _mcore_iteration_offset(parameters, version_baseline=None, class_num=1):
    """Number of prior iterations to skip when numbering new reconstructions.

    Combines existing local M-core version snapshots (from before this MCore
    invocation) with any already-published ``frealign/maps`` names so re-runs
    continue numbering instead of overwriting ``_r01_02``.
    """
    prior_versions = len(version_baseline) if version_baseline else 0
    prior_from_maps = max(
        0, _mcore_max_published_iteration(parameters, class_num) - (MCORE_FIRST_ITERATION - 1)
    )
    return max(prior_versions, prior_from_maps)


def _mcore_version_is_symlinked_from_upstream(version_dir, species_name):
    """Return True when this version's maps were staged from an upstream block."""
    version_dir = Path(version_dir)
    # Whole-folder link (preferred) or legacy per-file links inside a local dir.
    if version_dir.is_symlink():
        return True
    for suffix in ("_half1.mrc", "_filtsharp.mrc", "_filt.mrc"):
        path = version_dir / f"{species_name}{suffix}"
        if path.is_symlink():
            return True
    return False


def _list_local_mcore_version_dirs(species_dir, species_name):
    """Return only version dirs owned by this block (not upstream symlinks)."""
    return [
        path
        for path in _list_mcore_version_dirs(species_dir, species_name)
        if not _mcore_version_is_symlinked_from_upstream(path, species_name)
    ]


def _mcore_existing_local_version_keys(species_dir, species_name):
    """Snapshot local version directories that existed before MCore started."""
    if species_dir is None:
        return set()
    species_resolved = Path(species_dir).resolve()
    return {
        str(Path(path).absolute())
        for path in _list_local_mcore_version_dirs(species_dir, species_name)
        if Path(path).resolve() != species_resolved
    }


def _mcore_version_maps_ready(version_dir, species_name):
    """Return True when a version snapshot has the maps needed for publishing."""
    version_dir = Path(version_dir)
    half1 = version_dir / f"{species_name}_half1.mrc"
    sharp = version_dir / f"{species_name}_filtsharp.mrc"
    if not sharp.is_file():
        sharp = version_dir / f"{species_name}_filt.mrc"
    return (
        half1.is_file()
        and half1.stat().st_size > 0
        and (version_dir / f"{species_name}_half2.mrc").is_file()
        and (version_dir / f"{species_name}_half2.mrc").stat().st_size > 0
        and sharp.is_file()
        and sharp.stat().st_size > 0
    )


def _mcore_root_map_state(species_dir, species_name):
    """Return signatures used to detect maps rewritten in the species root."""
    species_dir = Path(species_dir) if species_dir is not None else None
    if species_dir is None or not species_dir.is_dir():
        return {}
    state = {}
    for suffix in ("_half1.mrc", "_half2.mrc", "_filtsharp.mrc", "_filt.mrc",
                   ".species", "_fsc.star"):
        path = species_dir / f"{species_name}{suffix}"
        if path.is_file():
            stat = path.stat()
            state[suffix] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return state


def _mcore_root_maps_changed(species_dir, species_name, baseline):
    """Require reconstructed maps and their resolution record to be rewritten."""
    if baseline is None:
        return False
    current = _mcore_root_map_state(species_dir, species_name)
    sharp_suffix = (
        "_filtsharp.mrc" if "_filtsharp.mrc" in current else "_filt.mrc"
    )
    required = ("_half1.mrc", "_half2.mrc", sharp_suffix, ".species", "_fsc.star")
    return all(suffix in current and current[suffix] != baseline.get(suffix)
               for suffix in required)


def _mcore_files_nonempty(paths):
    return all(path.is_file() and path.stat().st_size > 0 for path in paths)


def _mcore_files_stable(paths, settle_s=0.4):
    """Return True when every path's size and timestamp stay unchanged."""
    paths = [Path(path) for path in paths]
    if not _mcore_files_nonempty(paths):
        return False
    stats = [(path.stat().st_size, path.stat().st_mtime_ns) for path in paths]
    time.sleep(settle_s)
    if not _mcore_files_nonempty(paths):
        return False
    return [(path.stat().st_size, path.stat().st_mtime_ns) for path in paths] == stats


def _mcore_version_render_ready(version_dir, species_name):
    """Return True when reconstruction maps and plot inputs are ready."""
    version_dir = Path(version_dir)
    sharp = version_dir / f"{species_name}_filtsharp.mrc"
    if not sharp.is_file():
        sharp = version_dir / f"{species_name}_filt.mrc"
    required = [
        version_dir / f"{species_name}_half1.mrc",
        version_dir / f"{species_name}_half2.mrc",
        sharp,
        version_dir / f"{species_name}.species",
        version_dir / f"{species_name}_particles.star",
        version_dir / f"{species_name}_fsc.star",
    ]
    if not _mcore_files_stable(required):
        return False
    reference_grid = None
    for path in required[:3]:
        try:
            header = mrc.readHeaderFromFile(str(path))
            voxels = np.prod([int(header[key]) for key in ("nx", "ny", "nz")])
            size = 1024 + int(header["nsymbt"]) + voxels * np.dtype(header["dtype"]).itemsize
            if voxels <= 0 or header["nsymbt"] < 0 or path.stat().st_size < size:
                return False
            shape, pixel = _mcore_mask_grid(path)
            grid = (shape, pixel, tuple(header[k] for k in (
                "mapc", "mapr", "maps", "nxstart", "nystart", "nzstart",
                "xorigin", "yorigin", "zorigin"
            )))
            if grid[2][:3] != (1, 2, 3):
                return False
            if reference_grid is None:
                reference_grid = grid
            elif (grid[0] != reference_grid[0] or
                  not np.isclose(grid[1], reference_grid[1]) or
                  not np.allclose(grid[2], reference_grid[2])):
                return False
        except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError):
            return False
    return True


def _mcore_viewer_grid_matches(first, second):
    """Compare centered isotropic grids used by the viewer crop."""
    shape1, pixel1 = _mcore_mask_grid(first)
    shape2, pixel2 = _mcore_mask_grid(second)
    keys = ("mapc", "mapr", "maps", "nxstart", "nystart", "nzstart",
            "xorigin", "yorigin", "zorigin")
    first_header = mrc.readHeaderFromFile(str(first))
    second_header = mrc.readHeaderFromFile(str(second))
    return (shape1 == shape2 and np.isclose(pixel1, pixel2)
            and tuple(first_header[k] for k in keys[:3]) == (1, 2, 3)
            and np.allclose([first_header[k] for k in keys],
                            [second_header[k] for k in keys]))


def _mcore_publishable_version_dirs(
    parameters, version_baseline=None, root_map_baseline=None
):
    """Return this-run local version dirs eligible for observer-triggered publish."""
    species_dir, species_name = _mcore_species_dir(parameters)
    if species_dir is None or not species_dir.is_dir():
        return [], None, None

    local_version_dirs = _list_local_mcore_version_dirs(species_dir, species_name)
    if version_baseline is not None:
        local_version_dirs = [
            path
            for path in local_version_dirs
            if str(Path(path).absolute()) not in version_baseline
        ]

    species_resolved = species_dir.resolve()
    version_dirs = [
        path
        for path in local_version_dirs
        if Path(path).resolve() != species_resolved
    ]
    if not version_dirs and _mcore_root_maps_changed(
        species_dir, species_name, root_map_baseline
    ):
        version_dirs = [species_dir]
    return version_dirs, species_dir, species_name


def _try_publish_newest_mcore_version(
    parameters,
    published_versions,
    version_baseline=None,
    root_map_baseline=None,
    iteration_offset=None,
):
    """Publish the newest unpublished local version if its artifacts are ready."""
    version_dirs, species_dir, species_name = _mcore_publishable_version_dirs(
        parameters, version_baseline, root_map_baseline
    )
    if not version_dirs:
        return False

    if iteration_offset is None:
        iteration_offset = _mcore_iteration_offset(parameters, version_baseline)
    for local_index, version_dir in enumerate(version_dirs, start=1):
        version_key = str(Path(version_dir).resolve())
        if version_key in published_versions:
            continue
        if not _mcore_version_render_ready(version_dir, species_name):
            continue
        iteration = _mcore_display_iteration(iteration_offset + local_index)
        if _publish_mcore_version(parameters, version_dir, species_name, iteration):
            published_versions.add(version_key)
            return True
    return False


def _parse_mcore_fsc_star(star_path):
    """Convert a Warp/M FSC STAR file into frealign-style [resolution, fsc] rows."""
    tables = pyp_metadata.parse_star_tables(str(star_path))
    for table in tables.values():
        if {"wrpResolution", "wrpFSCCorrected"}.issubset(table.columns):
            values = table[["wrpResolution", "wrpFSCCorrected"]].to_numpy(dtype=float)
            valid = np.isfinite(values).all(axis=1) & (values[:, 0] > 0)
            return values[valid]
    return np.empty((0, 2), dtype=float)


def _read_mcore_global_resolution(species_path):
    if not species_path.is_file():
        return 0.0
    match = re.search(
        r'<Param Name="GlobalResolution" Value="([^"]*)"',
        species_path.read_text(encoding="utf-8"),
    )
    if not match:
        return 0.0
    try:
        return float(match.group(1))
    except ValueError:
        return 0.0


def _mcore_particle_count(star_path):
    if not star_path.is_file():
        return 0
    tables = pyp_metadata.parse_star_tables(str(star_path))
    table = pyp_metadata._mcore_warp_particle_table(tables)
    return len(table) if table is not None else 0


def _validate_mcore_scientific_outputs(version_dir, species_name):
    """Require complete native maps and readable scientific metadata.

    Website assets are deliberately excluded: a montage or viewer failure does
    not invalidate M's reconstruction. Return the metadata used for publication.
    """
    import xml.etree.ElementTree as ET

    version_dir = Path(version_dir)
    if not _mcore_version_render_ready(version_dir, species_name):
        raise ValueError(f"Missing, incomplete or inconsistent M-core outputs in {version_dir}")
    full = version_dir / f"{species_name}_filtsharp.mrc"
    if not full.is_file():
        full = version_dir / f"{species_name}_filt.mrc"
    for path in (version_dir / f"{species_name}_half1.mrc",
                 version_dir / f"{species_name}_half2.mrc", full):
        header = mrc.readHeaderFromFile(str(path))
        plane_size = int(header["nx"]) * int(header["ny"])
        has_signal = False
        # Read one plane at a time to bound memory on large native volumes.
        with path.open("rb") as handle:
            handle.seek(1024 + int(header["nsymbt"]))
            for _ in range(int(header["nz"])):
                plane = np.fromfile(handle, dtype=header["dtype"], count=plane_size)
                if plane.size != plane_size or not np.isfinite(plane).all():
                    raise ValueError(f"Incomplete or nonfinite M-core map: {path}")
                has_signal = has_signal or bool(np.any(plane != 0))
        if not has_signal:
            raise ValueError(f"Empty M-core map: {path}")
    species_path = version_dir / f"{species_name}.species"
    # Reject a partially written XML record even if its scalar was written first.
    ET.parse(species_path)
    resolution = _read_mcore_global_resolution(species_path)
    fsc = _parse_mcore_fsc_star(version_dir / f"{species_name}_fsc.star")
    particle_path = version_dir / f"{species_name}_particles.star"
    particles = pyp_metadata._mcore_warp_particle_table(
        pyp_metadata.parse_star_tables(str(particle_path))
    )
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError(f"Invalid M-core GlobalResolution in {species_path}")
    if not len(fsc):
        raise ValueError(f"No finite corrected M-core FSC samples in {version_dir}")
    if particles is None or particles.empty:
        raise ValueError(f"No M-core particles in {particle_path}")
    pose_columns = []
    for axes in (("_wrpCoordinateX", "_wrpCoordinateY", "_wrpCoordinateZ"),
                 ("_wrpAngleRot", "_wrpAngleTilt", "_wrpAnglePsi")):
        pattern = "(?:" + "|".join(axes) + r")([1-9]\d*)"
        samples = set()
        for column in particles.columns:
            match = re.fullmatch(pattern, column)
            if match:
                samples.add(int(match.group(1)))
        samples = sorted(samples)
        if not samples or samples != list(range(1, len(samples) + 1)):
            raise ValueError(f"Incomplete M-core trajectory columns in {particle_path}")
        pose_columns.extend(axis + str(sample) for sample in samples for axis in axes)
    required = pose_columns + ["_wrpRandomSubset", "_wrpSourceName", "_wrpSourceHash"]
    if not set(required).issubset(particles.columns):
        raise ValueError(f"Missing native M-core particle columns in {particle_path}")
    if not np.isfinite(particles[pose_columns].to_numpy(dtype=float)).all():
        raise ValueError(f"Nonfinite M-core particle poses in {particle_path}")
    if not np.isin(particles["_wrpRandomSubset"].to_numpy(dtype=float), (1, 2)).all():
        raise ValueError(f"Invalid M-core particle half labels in {particle_path}")
    for column in ("_wrpSourceName", "_wrpSourceHash"):
        if particles[column].isna().any() or particles[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing M-core particle source values in {particle_path}")
    return resolution, fsc, len(particles)


def _mcore_scope_optics_fallback(parameters):
    try:
        return [
            float(parameters.get("scope_pixel") or 1.0),
            float(parameters.get("scope_voltage") or 300.0),
            float(parameters.get("scope_cs") or 2.7),
            float(parameters.get("scope_ac") or 0.07),
        ]
    except (TypeError, ValueError):
        return None


def _find_mcore_ctf_star(parameters):
    """Locate a Relion-format STAR file with per-particle CTF for M-core plots."""
    relion_particles = parameters.get("mcore_relion_particles")
    if relion_particles and Path(relion_particles).is_file():
        return str(relion_particles)

    for pattern in (
        "relion/Refine3D/job001/run_data.star",
        "relion/Refine3D/job001/run_it*_data.star",
        "relion/stacks/*_particles.star",
        "../relion/Refine3D/job001/run_data.star",
        "../relion/stacks/*_particles.star",
    ):
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[-1]

    found = project_params.find_in_data_ancestors(
        parameters.get("data_parent"), "relion/Refine3D/job001/run_data.star"
    )
    if found:
        return found

    ancestor_matches = project_params.glob_in_nearest_data_ancestor(
        parameters.get("data_parent"), "relion/stacks/*_particles.star"
    )
    if ancestor_matches:
        return ancestor_matches[-1]

    return None


def _find_mcore_tomograms_star(parameters):
    """Locate a Relion tomograms STAR file with per-tilt CTF for M-core plots."""
    for pattern in (
        "relion/matching_tomograms.star",
        "relion/*_tomograms.star",
        "../relion/matching_tomograms.star",
        "../relion/*_tomograms.star",
    ):
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[-1]

    found = project_params.find_in_data_ancestors(
        parameters.get("data_parent"), "relion/matching_tomograms.star"
    )
    if found:
        return found

    ancestor_matches = project_params.glob_in_nearest_data_ancestor(
        parameters.get("data_parent"), "relion/*_tomograms.star"
    )
    if ancestor_matches:
        return ancestor_matches[-1]

    return None


def _write_mcore_bild(parameters, particles_src, name, maps_dir=None):
    """Build ChimeraX .bild orientation file from M-core particles STAR."""
    from pyp.inout.metadata import cistem_star_file, pyp_metadata

    maps_dir = Path(maps_dir) if maps_dir is not None else Path("frealign") / "maps"
    maps_dir.mkdir(parents=True, exist_ok=True)
    bild_path = maps_dir / f"{name}.bild"
    if bild_path.is_file():
        return bild_path

    if not Path(particles_src).is_file():
        return None

    ctf_star = _find_mcore_ctf_star(parameters)
    tomograms_star = _find_mcore_tomograms_star(parameters)
    try:
        pardata = pyp_metadata.mcorestar2pardata(
            str(particles_src),
            ctf_starfile=ctf_star,
            tomograms_starfile=tomograms_star,
            optics_fallback=_mcore_scope_optics_fallback(parameters),
        )
    except Exception as exc:
        logger.warning(
            "M-core BILD generation failed for %s; continuing without it: %s",
            particles_src,
            exc,
        )
        return None

    if pardata is None or pardata.size == 0:
        return None

    par_path = maps_dir / f"{name}.cistem"
    try:
        par_obj = cistem_star_file.Parameters()
        par_obj.set_data(pardata)
        par_obj.to_binary(str(par_path))
        plot.par2bild(str(par_path), str(bild_path), parameters)
    except Exception as exc:
        logger.warning(
            "M-core BILD generation failed for %s; continuing without it: %s",
            particles_src,
            exc,
        )
        return None
    finally:
        if par_path.is_file():
            par_path.unlink()

    if not bild_path.is_file():
        logger.warning("M-core BILD generation did not produce %s", bild_path)
        return None
    return bild_path


def _load_mcore_reconstruction_plots(parameters, particles_src, name, resolution=0.0):
    """Build orientation/statistics plot payloads from M-core particles STAR."""
    if not particles_src.is_file():
        return None, None

    ctf_star = _find_mcore_ctf_star(parameters)
    tomograms_star = _find_mcore_tomograms_star(parameters)
    try:
        plots, metadata = plot.load_reconstruction_plots_from_star(
            str(particles_src),
            name,
            ctf_starfile=ctf_star,
            tomograms_starfile=tomograms_star,
            is_tomo=True,
            mcore=True,
            optics_fallback=_mcore_scope_optics_fallback(parameters),
        )
        if plots is not None and metadata is not None:
            # Plot loading fills sigma from the particle-parameter column, which
            # mcorestar2pardata hardcodes to 1. For M-core the UI reports
            # GlobalResolution (Å) via metadata.sigma — always prefer that.
            if resolution:
                metadata["sigma"] = resolution
            return plots, metadata
    except Exception as exc:
        logger.warning(
            "M-core reconstruction plots failed for %s; continuing without them: %s",
            particles_src,
            exc,
        )

    return None, None


def _link_mcore_version(parameters, version_dir, species_name, iteration, class_num=1):
    """Symlink upstream M-core maps into frealign/maps without publishing them."""
    maps_dir = Path("frealign") / "maps"
    maps_dir.mkdir(parents=True, exist_ok=True)

    name = _mcore_reconstruction_name(parameters, class_num, iteration)
    half1_src = version_dir / f"{species_name}_half1.mrc"
    half2_src = version_dir / f"{species_name}_half2.mrc"
    sharp_src = version_dir / f"{species_name}_filtsharp.mrc"
    if not sharp_src.is_file():
        sharp_src = version_dir / f"{species_name}_filt.mrc"

    if not half1_src.is_file() or not sharp_src.is_file():
        logger.warning(
            "Skipping linked M-core version %s: missing maps in %s", iteration, version_dir
        )
        return

    for src, suffix in (
        (half1_src, "_half1"),
        (half2_src, "_half2"),
        (sharp_src, "_filtsharp"),
    ):
        if src.is_file():
            _symlink_mcore_map_to_frealign(src, maps_dir / f"{name}{suffix}.mrc")

    _symlink_mcore_map_to_frealign(sharp_src, maps_dir / f"{name}.mrc")
    logger.info(
        "Linked upstream M-core reconstruction iteration %s as %s (not published)",
        iteration,
        name,
    )


def _publish_mcore_version(
    parameters, version_dir, species_name, iteration, class_num=1
):
    """Stage one M-core version in frealign/maps and publish it to the website.

    Assumes the caller has checked the snapshot files (see
    :func:`_mcore_version_render_ready`). Re-links the maps (idempotent) and then
    renders the webp montage, crop, bild and plots before pushing to the website.
    Returns True when the reconstruction was published.
    """
    version_dir = Path(version_dir)
    if _mcore_version_is_symlinked_from_upstream(version_dir, species_name):
        logger.info(
            "Skipping upstream-chained M-core version %s (%s, not publishing)",
            iteration,
            version_dir.name,
        )
        return False

    maps_dir = Path("frealign") / "maps"
    maps_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path("frealign") / "log"
    log_dir.mkdir(parents=True, exist_ok=True)

    name = _mcore_reconstruction_name(parameters, class_num, iteration)
    half1_src = version_dir / f"{species_name}_half1.mrc"
    half2_src = version_dir / f"{species_name}_half2.mrc"
    sharp_src = version_dir / f"{species_name}_filtsharp.mrc"
    if not sharp_src.is_file():
        sharp_src = version_dir / f"{species_name}_filt.mrc"
    fsc_src = version_dir / f"{species_name}_fsc.star"
    particles_src = version_dir / f"{species_name}_particles.star"

    try:
        resolution, fsc, particles = _validate_mcore_scientific_outputs(
            version_dir, species_name
        )
    except Exception as exc:
        logger.warning("Invalid M-core snapshot %s: %s", version_dir, exc)
        return False

    for src, suffix in (
        (half1_src, "_half1"),
        (half2_src, "_half2"),
        (sharp_src, "_filtsharp"),
    ):
        if src.is_file():
            _symlink_mcore_map_to_frealign(src, maps_dir / f"{name}{suffix}.mrc")

    full_dst = maps_dir / f"{name}.mrc"
    _symlink_mcore_map_to_frealign(sharp_src, full_dst)
    _symlink_mcore_map_to_frealign(fsc_src, maps_dir / f"{name}_fsc.star")

    webp_path = maps_dir / f"{name}_map.webp"
    try:
        radius = _mcore_map_radius(parameters, sharp_src)
        output_png = maps_dir / f"{name}_map.png"
        lim = frealign.build_map_montage(str(sharp_src), radius, str(output_png))
        img2webp(str(output_png), str(webp_path), "-resize 1024x")
        if output_png.is_file():
            output_png.unlink()
    except Exception as exc:
        logger.warning("M-core map montage failed for %s (%s): %s", name, version_dir, exc)
        return False

    try:
        crop_path = maps_dir / f"{name}_crop.mrc"
        rec = mrc.read(str(sharp_src))
        crop = slice(lim, -lim if lim else None)
        cropped = rec[crop, crop, crop]
        source = mrc.readHeaderFromFile(str(sharp_src))

        if any(source[f"m{axis}"] <= 0 for axis in "xyz"):
            raise ValueError(f"Invalid MRC sampling in {sharp_src}")

        pixels = [source[f"{axis}len"] / source[f"m{axis}"] for axis in "xyz"]
        if any(not np.isfinite(pixel) or pixel <= 0 for pixel in pixels):
            raise ValueError(f"Invalid MRC pixel size in {sharp_src}")

        header = {
            f"{axis}len": pixel * size
            for axis, pixel, size in zip("xyz", pixels, cropped.shape[::-1])
        }
        mrc.write(cropped, str(crop_path), header=header)

        mask_crop_path = maps_dir / f"{name}_mask_crop.mrc"
        mask_crop_path.unlink(missing_ok=True)
        mask_src = version_dir / f"{species_name}_mask.mrc"
        if not mask_src.is_file():
            species_dir, _ = _mcore_species_dir(parameters)
            mask_src = species_dir / f"{species_name}_mask.mrc"
        if not _mcore_viewer_grid_matches(sharp_src, mask_src):
            raise ValueError("M-core viewer mask must match the reconstruction grid")
        mask = mrc.read(str(mask_src))
        mrc.write(mask[crop, crop, crop], str(mask_crop_path), header=header)

    except Exception as exc:
        logger.warning("M-core viewer volumes unavailable for %s (%s): %s", name, version_dir, exc)
    if not webp_path.is_file() or webp_path.stat().st_size == 0:
        logger.warning(
            "M-core map montage did not produce %s; publication will be retried",
            webp_path,
        )
        return False

    try:
        _write_mcore_bild(parameters, particles_src, name, maps_dir=maps_dir)
    except Exception as exc:
        logger.warning("M-core BILD unavailable for %s (%s): %s", name, version_dir, exc)

    plots, metadata = _load_mcore_reconstruction_plots(
        parameters, particles_src, name, resolution=resolution
    )
    if plots is None or metadata is None:
        return False
    # Always report species GlobalResolution (Å) on the block; plot sigma is a
    # dummy particle parameter (~1), not map resolution.
    if resolution:
        metadata["sigma"] = resolution

    log_path = log_dir / f"{name}_mreconst.log"
    log_path.write_text(
        "\n".join(
            [
                f"M-core version {version_dir.name} (iteration {iteration})",
                f"GlobalResolution (native species value, Å): {resolution}",
                "FSC: wrpFSCCorrected; native STAR retains unmasked, "
                "randomized, corrected and masked curves",
                f"Particles: {particles}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    save_reconstruction_to_website(name, fsc, plots, metadata)
    logger.info("Published M-core reconstruction iteration %s as %s", iteration, name)
    return True


def publish_mcore_reconstructions(parameters, published_versions=None):
    """Legacy API; reconstructions are published by each M command."""
    logger.info("M-core publication is managed by the running M command")


def _run_mcore_with_publishing(parameters, command, published_versions=None):
    """Require final native outputs and publish snapshots on a best-effort basis."""
    if published_versions is None:
        published_versions = set()
    species_dir, species_name = _mcore_species_dir(parameters)
    root_map_baseline = _mcore_root_map_state(species_dir, species_name)
    version_baseline = _mcore_existing_local_version_keys(species_dir, species_name)
    iteration_offset = _mcore_iteration_offset(parameters, version_baseline)
    if iteration_offset:
        logger.info(
            "Continuing M-core reconstruction numbering after %s prior iteration(s)",
            iteration_offset,
        )

    def publish(final=False):
        try:
            while _try_publish_newest_mcore_version(
                parameters, published_versions, version_baseline,
                root_map_baseline if final else None, iteration_offset
            ):
                pass
        except Exception as exc:
            logger.warning("M-core reconstruction publication failed: %s", exc)

    stop = threading.Event()

    def watch():
        while not stop.wait(60):
            publish()

    worker = threading.Thread(target=watch, name="mcore-publisher", daemon=True)
    worker.start()
    try:
        _run_warptools_command(command)
    finally:
        stop.set()
        worker.join()

    # Both native callers save the root after Commit, including unchanged
    # versions. Re-resolve it because create_species registers during the call.
    # Older snapshots cannot substitute for fresh, valid final root products.
    try:
        species_dir, species_name = _mcore_species_dir(parameters)
        if species_dir is None:
            raise ValueError("No registered M-core species")
        if not _mcore_root_maps_changed(species_dir, species_name, root_map_baseline):
            raise ValueError("M-core did not rewrite all required final maps and resolution records")
        _validate_mcore_scientific_outputs(species_dir, species_name)
    except Exception as exc:
        raise RuntimeError(f"M-core final scientific outputs are invalid: {exc}") from exc

    try:
        for attempt in range(3):
            publish(final=True)
            dirs, _, _ = _mcore_publishable_version_dirs(
                parameters, version_baseline, root_map_baseline
            )
            if not dirs or all(str(path.resolve()) in published_versions for path in dirs):
                break
            if attempt < 2:
                time.sleep(5)
        else:
            logger.warning("M-core scientific outputs are valid, but website publication is incomplete")
    except Exception as exc:
        logger.warning("M-core final website publication failed: %s", exc)
    return published_versions


def mcore_iterate(parameters):

    """
    MCore 2.0.0+844343b6327c7775ae56e82e409e82da715c646d
    Copyright (C) 2025 MCore
    --port                        (Default: 14300) Port to use for REST API calls, set to -1 to disable
    --devicelist                  Space-separated list of GPU IDs to use for processing. Default: all GPUs in the system
    --perdevice                   (Default: 1) Number of worker processes per GPU; set to >1 to improve utilization if your GPUs have enough memory
    --external_provisioner        Don't spawn local worker processes. An external system provisions workers that claim tasks from the queue directory
    --population                  Required. Path to the .population file containing descriptions of data sources and species
    --iter                        (Default: 3) Number of refinement sub-iterations
    --first_iteration_fraction    (Default: 1) Use this fraction of available resolution for alignment in first sub-iteration, increase linearly to 1.0 towards last sub-iterations
    --min_particles               (Default: 1) Only use series with at least N particles in the field of view
    --cpu_memory                  Use CPU memory to store particle images during refinement (GPU by default)
    --weight_threshold            (Default: 0.05) Refine each tilt/frame up to the resolution at which the exposure weighting function (B-factor) reaches this value
    --refine_imagewarp            Refine image warp with a grid of XxY dimensions. Examples: leave blank = don't refine, '1x1', '6x4'
    --refine_particles            Refine particle poses
    --refine_mag                  Refine anisotropic magnification
    --refine_doming               Refine doming (frame series only)
    --refine_stageangles          Refine stage angles (tilt series only)
    --refine_volumewarp           Refine volume warp with a grid of XxYxZxT dimensions (tilt series only). Examples: leave blank = don't refine, '1x1x1x20', '4x6x1x41'
    --refine_tiltmovies           Refine tilt movie alignments (tilt series only)
    --ctf_batch                   (Default: 32) Batch size for CTF refinements. Lower = less memory, higher = faster
    --ctf_minresolution           (Default: 8) Use only species with at least this resolution (in Angstrom) for CTF refinement
    --ctf_defocus                 Refine defocus using a local search
    --ctf_defocusexhaustive       Refine defocus using a more exhaustive grid search in the first sub-iteration; only works in combination with ctf_defocus
    --ctf_phase                   Refine phase shift (phase plate data only)
    --ctf_cs                      Refine spherical aberration, which is also a proxy for pixel size
    --ctf_zernike3                Refine Zernike polynomials of 3rd order (beam tilt, trefoil - fast)
    --ctf_zernike5                Refine Zernike polynomials of 5th order (fast)
    --ctf_zernike2                Refine Zernike polynomials of 2nd order (slow)
    --ctf_zernike4                Refine Zernike polynomials of 4th order (slow)
    --help                        Display this help screen.
    --version                     Display version information.
    """
    
    binary_options = ""
    imagewarp = parameters.get('mcore_refine_imagewarp', '')
    if imagewarp:
        binary_options += f" --refine_imagewarp {imagewarp}"
    if parameters.get('mcore_refine_particles'):
        binary_options += " --refine_particles"
    if parameters.get('mcore_refine_mag'):
        binary_options += " --refine_mag"
    frame_series = mcore_frame_series(parameters)
    if frame_series:
        # Doming is the only frame-series-specific geometry; tilt options do not apply.
        if parameters.get('mcore_refine_doming'):
            binary_options += " --refine_doming"
    else:
        if parameters.get('mcore_refine_stageangles'):
            binary_options += " --refine_stageangles"
        volumewarp = parameters.get('mcore_refine_volumewarp', '')
        if volumewarp:
            binary_options += f" --refine_volumewarp {volumewarp}"
        if parameters.get('mcore_refine_tiltmovies'):
            binary_options += " --refine_tiltmovies"

    if parameters.get('mcore_ctf_defocus'):
        binary_options += " --ctf_defocus"
        if parameters.get('mcore_ctf_defocus_exhaustive'):
            binary_options += " --ctf_defocusexhaustive"
    if parameters.get('mcore_ctf_phase'):
        binary_options += " --ctf_phase"
    if parameters.get('mcore_ctf_cs'):
        binary_options += " --ctf_cs"
    if parameters.get('mcore_ctf_zernike3'):
        binary_options += " --ctf_zernike3"
    if parameters.get('mcore_ctf_zernike5'):
        binary_options += " --ctf_zernike5"
    if parameters.get('mcore_ctf_zernike2'):
        binary_options += " --ctf_zernike2"
    if parameters.get('mcore_ctf_zernike4'):
        binary_options += " --ctf_zernike4"
    if parameters.get('mcore_refine_cpu_memory'):
        binary_options += " --cpu_memory"

    population = _population_path(parameters)
    resource_options = _mcore_resource_options(parameters)
    command = (
        f"{get_warptools_path(libs_first=True)}MCore --population {population}{resource_options}"
        f" --iter {parameters.get('mcore_refine_iter', 3)}"
        f" --first_iteration_fraction {parameters.get('mcore_refine_first_iteration_fraction', 1)}"
        f" --min_particles {parameters.get('mcore_refine_min_particles', 1)}"
        f" --weight_threshold {parameters.get('mcore_refine_weight_threshold', 0.05)}"
        f" --ctf_batch {parameters.get('mcore_ctf_batch', 32)}"
        f" --ctf_minresolution {parameters.get('mcore_ctf_minresolution', 8)}{binary_options}"
    )
    inventory = None
    # Ordinary weight receipts describe tomography correlations only.
    if int(parameters.get("mcore_refine_iter", 3)) > 0 and not frame_series:
        inventory = mcore_weights.producer_inventory(
            population, parameters.get("mcore_refine_min_particles", 1))
    result = _run_mcore_with_publishing(parameters, command)
    if inventory is not None:
        mcore_weights.save_producer(population, inventory)
    return result

def check_setup(parameters):

    command = (
        f"{get_warptools_path(libs_first=True)}MCore --population {_population_path(parameters)}"
        f" --devicelist {_warp_devicelist_arg(parameters)}"
        f" --perdevice {_mcore_perdevice_value(parameters)}"
        f"{_mcore_external_provisioner_arg(parameters)}"
        f" --iter 0"
    )
    return _run_mcore_with_publishing(parameters, command)

def _ensure_mcore_refinement_workspace(parameters):
    """Stage recorded ordinary correlations into the already isolated workspace."""
    population = _population_path(parameters)
    inventory = mcore_weights.read_producer(population)
    mcore_weights.require_producer_match(population, inventory)
    source = Path(inventory["producer"]) / "m/refinement_temp"
    destination = Path("m/refinement_temp")
    products = mcore_weights.product_files(source, inventory)
    if source.resolve() != destination.resolve():
        for relative in products:
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / relative, target)
    mcore_weights.require_products(destination, inventory, inventory["products"])
    logger.info("Using ordinary correlations from %s (min_particles=%s)",
                inventory["producer"], inventory["min_particles"])
    return True


def first_refinement(parameters):
    
    command = f"{get_warptools_path(libs_first=True)}MCore --population m/10491.population --refine_imagewarp 6x4 --refine_particles --ctf_defocus --ctf_defocusexhaustive --perdevice 4"
    local_run.stream_shell_command(command)

# Benefits from a Higher Resolution Reference
def second_refinement(parameters):
    
    command = f"{get_warptools_path(libs_first=True)}MCore --population m/10491.population --refine_imagewarp 6x4 --refine_particles --ctf_defocus"
    local_run.stream_shell_command(command)

#  Stage Angle Refinement
def third_refinement(parameters):
    
    command = f"{get_warptools_path(libs_first=True)}MCore --population m/10491.population --refine_imagewarp 6x4 --refine_particles --refine_stageangles"
    local_run.stream_shell_command(command)

# Magnification/Cs/Zernike3
def fourth_refinement(parameters):
    
    command = f"{get_warptools_path(libs_first=True)}MCore --population m/10491.population --refine_imagewarp 6x4 --refine_particles --refine_mag --ctf_cs --ctf_defocus --ctf_zernike3"
    local_run.stream_shell_command(command)

# Weights (Per-Tilt Series)
def estimate_weights(parameters):
    """Fit ordinary correlations, or reset every source/item without fitting inputs."""
    reset = as_bool(parameters.get("mcore_estimate_weights_reset"))
    if reset:
        options = " --reset"
    else:
        if as_bool(parameters.get("mcore_estimate_weights_resolve_sources")):
            # TODO: pinned native source-fit branches discard results without saving.
            raise NotImplementedError("Per-source weight fitting is unavailable: the pinned M engine does not save the fit")
        if any(as_bool(parameters.get("mcore_estimate_weights_" + mode))
               for mode in ("resolve_location", "do_tiltframes")):
            raise NotImplementedError("Spatial and tilt-movie-frame inputs are deferred; use ordinary per-tomogram/per-tilt fitting")
        dimensions = [mode for mode in ("resolve_frames", "resolve_items")
                      if as_bool(parameters.get("mcore_estimate_weights_" + mode))]
        if not dimensions:
            raise ValueError("Choose per-tomogram and/or per-tilt M weight fitting")
        if as_bool(parameters.get("mcore_estimate_weights_fit_anisotropy")):
            dimensions.append("fit_anisotropy")
        options = "".join(f" --{mode}" for mode in dimensions)
        options += f" --min_resolution {parameters.get('mcore_estimate_weights_min_resolution', 20)}"

    _isolate_mcore_warp_state(parameters)
    _isolate_mcore_population_state(parameters)
    if not reset:
        _ensure_mcore_refinement_workspace(parameters)
    population = _population_path(parameters)
    source_name = _read_source_name_from_population(population)
    command = (f"{get_warptools_path(libs_first=True)}EstimateWeights"
               f" --population {shlex.quote(str(population))}"
               f" --source {shlex.quote(source_name)}{options}")
    _run_warptools_command(command)

# Weights (Per-Tilt, Averaged over all Tilt Series)
def sixth_refinement(parameters):
    
    command = f"{get_warptools_path(libs_first=True)}EstimateWeights --population m/10491.population --source 10491 --resolve_frames"
    local_run.stream_shell_command(command)

    command = f"{get_warptools_path(libs_first=True)}MCore --population m/10491.population --perdevice 4 --refine_particles"
    local_run.stream_shell_command(command)

# temporal pose resolution
def resample_trajectories(parameters):
    
    """
    MTools 2.0.0+844343b6327c7775ae56e82e409e82da715c646d
    Copyright (C) 2025 MTools
    -p, --population    Required. Path to the .population file.
    -s, --species       Required. Path to the .species file, or its GUID.
    --samples           Required. The new number of samples, usually between 1 (small particles) and 3 (very large particles).
    --help              Display this help screen.
    --version           Display version information.
    """
    
    species_dir, species_name = _mcore_species_dir(parameters)
    species_path = Path(species_dir) / f"{species_name}.species"
    command = (
        f"{get_warptools_path(libs_first=True)}MTools resample_trajectories"
        f" --population {_population_path(parameters)}"
        f" --species {shlex.quote(str(species_path))}"
        f" --samples {parameters.get('mcore_refine_resample_trajectories_samples', 2)}"
    )
    _run_warptools_command(command)

# tilt-series pre-processing
def pre_processing(parameters):
    
    settings_file = WARP_FRAMESERIES_SETTINGS
    if not os.path.exists(settings_file):
        create_settings(parameters)
    
    # movie frame alignment
    fs_motion_and_ctf(parameters)
    
    # import frame averages
    ts_import(parameters)
    
    # tilt-series alignment
    ts_etomo_patches(parameters)
    
    # tilt-series CTF estimation
    ts_ctf(parameters)
    
    # tomogram reconstruction
    ts_reconstruct(parameters)

# particle picking using template matching
def particle_picking(parameters):
        
    ts_template_match(parameters)
    
    threshold_picks(parameters)
    
    ts_export_particles(parameters)
    
# 3D refinement
def _mcore_geometry_export_parameters(parameters):
    """Finds the original extraction settings and check its native inputs."""
    from pyp.extract.tomo_extract import is_stack_extract_block

    for parent in project_params.iter_data_ancestor_roots(parameters.get("data_parent")):
        candidate = project_params.load_parameters(parent)
        if candidate and is_stack_extract_block(candidate):
            if candidate.get("extract_ctf_handedness") is not None:
                candidate["csp_ctf_handedness"] = as_bool(candidate["extract_ctf_handedness"])
            _warp_export_parfile(candidate)
            return candidate

    raise FileNotFoundError("Cannot regenerate XML without the original extraction parameters")


def _reset_mcore_relion_xml(parameters, series):
    """Restores original XML files while retaining image files and version histories."""
    # Detaches inherited directories before removing any local XML names.
    _materialize_mcore_warp_path(series.parent)
    _materialize_mcore_warp_path(series)

    originals = []
    for parent in project_params.iter_data_ancestor_roots(parameters.get("data_parent")):
        upstream = _warp_asset_root(parent) / "warp_tiltseries"
        if upstream.resolve() == series.resolve():
            continue
        originals = list(upstream.glob("*.xml"))
        if originals:
            break

    # Resolves required inputs before deleting anything in the regeneration path.
    if not originals:
        export_parameters = _mcore_geometry_export_parameters(parameters)

    for path in series.glob("*.xml"):
        path.unlink()

    if originals:
        for path in originals:
            shutil.copy2(path, series / path.name)
    else:
        _isolate_mcore_warp_state(parameters)
        _prepare_native_warp_tiltseries_for_export(export_parameters)
        _maybe_set_warp_defocus_hand_for_export(export_parameters)

    paths = list(series.glob("*.xml"))
    if not paths:
        raise FileNotFoundError("XML regeneration produced no tilt-series metadata")
    return paths


def _convert_mcore_relion_xml(path):
    """Convert fresh W to P = H W H once, preserving CTF at native-basis r.

    Negating tilt/level angles implements H W H. Toggling inversion keeps
    the same signed physical defocus. Later M blocks retain their active XML.
    """
    import xml.etree.ElementTree as ET

    tree = ET.parse(path)
    element = tree.getroot()

    # Future round trips must preserve learned corrections in the correct frame.
    grid_names = (
        "GridAngleX", "GridAngleY", "GridAngleZ",
        "GridVolumeWarpX", "GridVolumeWarpY", "GridVolumeWarpZ",
    )
    for name in grid_names:
        nodes = element.findall(f"{name}/Node")
        if any(float(node.get("Value")) != 0 for node in nodes):
            raise ValueError(f"Fresh RELION imports require zero correction grids: {path}")

    angles = element.find("Angles")
    angles.text = "\n".join(f"{-float(value):.9g}" for value in angles.text.split())
    for name in ("LevelAngleX", "LevelAngleY"):
        value = float(element.get(name, 0))
        element.set(name, f"{-value:.9g}")

    # Preserves physical focus depth after reversing geometric Z.
    inverted = element.get("AreAnglesInverted", "False") == "True"
    element.set("AreAnglesInverted", str(not inverted))

    temporary = path.with_suffix(".xml.tmp")
    tree.write(temporary, encoding="utf-8", xml_declaration=True)
    temporary.replace(path)


def _prepare_mcore_relion_geometry(parameters):
    """Restarts unfinished preparation and preserves completed geometry."""
    ready = Path("m/relion_geometry.ready")
    if ready.exists():
        _isolate_mcore_warp_state(parameters)
        return

    series = _warp_asset_root(Path.cwd()) / "warp_tiltseries"
    xml_paths = _reset_mcore_relion_xml(parameters, series)
    for path in xml_paths:
        _convert_mcore_relion_xml(path)

    _isolate_mcore_warp_state(parameters)
    ready.touch()


def _finish_mcore_relion_import(parameters):
    """Sets curvature direction once, including interrupted initial setup."""
    import xml.etree.ElementTree as ET

    ready = Path("m/relion_curvature.ready")
    if not Path("m/relion_geometry.ready").is_file():
        raise ValueError("Missing first M import geometry; create a fresh M block")

    species_dir, name = _mcore_species_dir(parameters)
    # MTools has already committed the initial version. Keeps both copies equal.
    # Reversing projected Z exchanges the two curvature branches.
    version_dirs = [path for path in (species_dir / "versions").glob("*") if path.is_dir()]
    if not version_dirs:
        raise ValueError("Missing initial M species version; use a fresh M block")
    paths = [species_dir / f"{name}.species"]
    paths.extend(path / f"{name}.species" for path in version_dirs)

    # Validate every copy before editing any; a retry can finish interrupted writes.
    changes = []
    for path in paths:
        if not path.is_file() or path.resolve() != path.absolute():
            raise ValueError(f"Missing locally owned first M species metadata: {path}; use a fresh M block")
        tree = ET.parse(path)
        ewald = tree.find("Param[@Name='EwaldReverse']")
        if ewald is None:
            raise ValueError(f"Incomplete local first M species metadata: {path}; use a fresh M block")
        if ewald.get("Value") != "False":
            ewald.set("Value", "False")
            changes.append((path, tree))
    for path, tree in changes:
        _write_mcore_species_xml(tree, path)

    ready.touch()


def _validate_mcore_population(population):
    """Check the registered native source, species and scientific working outputs."""
    import xml.etree.ElementTree as ET

    population = Path(population)
    tree = ET.parse(population)
    sources = tree.findall("Sources/Source")
    species = tree.findall("Species/Species")
    if not sources or len(species) != 1:
        raise ValueError(f"M setup needs sources and one complete species: {population}")
    inventory = set()
    for node in sources:
        source = population.parent / node.attrib["Path"]
        source_tree = ET.parse(source)
        guid = source_tree.find("Param[@Name='GUID']")
        if guid is None or guid.get("Value") != node.get("GUID"):
            raise ValueError(f"M source GUID disagrees with population: {source}")
        items = source_tree.findall("Files/File")
        if not items:
            raise ValueError(f"M source has no item inventory: {source}")
        for item in items:
            path = source.parent / item.attrib["Name"]
            # M registers data names here; the working artifact is their XML.
            metadata = path.with_suffix(".xml")
            if not metadata.is_file():
                raise FileNotFoundError(f"Missing registered M source metadata: {metadata}")
            ET.parse(metadata)
            inventory.add((_series_from_tomo_name(path.name), item.attrib["Hash"]))
    path = population.parent / species[0].attrib["Path"]
    guid = ET.parse(path).find("Param[@Name='GUID']")
    if guid is None or guid.get("Value") != species[0].get("GUID"):
        raise ValueError(f"M species GUID disagrees with population: {path}")
    scientific = _validate_mcore_scientific_outputs(path.parent, path.stem)
    columns, rows = _read_star_loop_rows(path.parent / f"{path.stem}_particles.star", "")
    for row in rows:
        values = dict(zip(columns, row))
        item = (_series_from_tomo_name(values["wrpSourceName"]), values["wrpSourceHash"])
        if item not in inventory:
            raise ValueError(f"M particle source/hash is absent from its registered inventory: {item}")
    return scientific


def _mcore_relion_import_inputs(parameters, staged):
    """Record the immutable initial population/half pairing before native setup."""
    particles = parameters.get("mcore_relion_particles") or _relion_refine3d_path(parameters, "run_data.star")
    columns, rows = _read_star_loop_rows(particles, "particles")
    counts = {}
    for row in rows:
        values = dict(zip(columns, row))
        key = _series_from_tomo_name(values["rlnTomoName"]) + "/" + values["rlnRandomSubset"]
        counts[key] = counts.get(key, 0) + 1
    return {"inputs": staged, "counts": counts}


def _complete_pending_mcore_import(parameters, inputs):
    """Finish only locally recorded first setup, before any refinement iteration."""
    recorded = json.loads(MCORE_IMPORT_PENDING.read_text())
    if recorded != inputs:
        raise ValueError("First M import inputs changed after interrupted setup; use a fresh M block")
    try:
        _validate_mcore_population(_population_path(parameters))
        species_dir, species_name = _mcore_species_dir(parameters)
        columns, rows = _read_star_loop_rows(species_dir / f"{species_name}_particles.star", "")
        counts = {}
        for row in rows:
            values = dict(zip(columns, row))
            key = _series_from_tomo_name(values["wrpSourceName"]) + "/" + values["wrpRandomSubset"]
            counts[key] = counts.get(key, 0) + 1
        if counts != recorded["counts"]:
            raise ValueError("Native initial M population or half counts disagree with the RELION import")
        _finish_mcore_relion_import(parameters)
        if not Path("m/relion_curvature.ready").is_file():
            raise ValueError("Missing local first-import geometry completion")
    except Exception as exc:
        raise RuntimeError(f"Incomplete first M setup; retry this M block or create a fresh first M from its Refine3D: {exc}") from exc


def _update_mcore_species_settings(parameters):
    """Applies editable settings to the inherited working state before refinement."""
    import xml.etree.ElementTree as ET

    species_dir, species_name = _mcore_species_dir(parameters)
    path = Path(species_dir) / f"{species_name}.species"
    tree = ET.parse(path)
    root = tree.getroot()

    disabled = parameters.get("mcore_species_disable_denoiser")
    if disabled is not None:
        setting = root.find("Param[@Name='ApplyDenoising']")
        value = str(not as_bool(disabled))
        if setting.get("Value") != value:
            setting.set("Value", value)
            _write_mcore_species_xml(tree, path)
            logger.info("M-core ApplyDenoising = %s", value)

    # The creation sample count must not undo an active trajectory resampling.
    if as_bool(parameters.get("mcore_refine_resample_trajectories")):
        samples = parameters.get("mcore_refine_resample_trajectories_samples", 2)
        samples = int(samples)
        if samples < 1:
            raise ValueError("M-core temporal samples must be at least 1")
        names = ("TemporalResolutionMovement", "TemporalResolutionRotation")
        if any(int(root.find(f"Param[@Name='{name}']").get("Value")) != samples for name in names):
            resample_trajectories({**parameters, "mcore_refine_resample_trajectories_samples": samples})


def _mcore_refinement_requested(parameters):
    """True when the form asks MCore to refine something, not only to reconstruct."""
    if int(parameters.get("mcore_refine_iter", 3)) <= 0:
        return False
    flags = ["mcore_refine_particles", "mcore_refine_mag", "mcore_refine_resample_trajectories",
             "mcore_ctf_defocus", "mcore_ctf_phase", "mcore_ctf_cs",
             "mcore_ctf_zernike2", "mcore_ctf_zernike3", "mcore_ctf_zernike4", "mcore_ctf_zernike5"]
    grids = ["mcore_refine_imagewarp"]
    if mcore_frame_series(parameters):
        flags.append("mcore_refine_doming")
    else:
        flags += ["mcore_refine_stageangles", "mcore_refine_tiltmovies"]
        grids.append("mcore_refine_volumewarp")
    return (any(as_bool(parameters.get(name)) for name in flags)
            or any(str(parameters.get(name) or "").strip() for name in grids))


def _refuse_first_block_weights(parameters):
    """EstimateWeights needs correlations recorded by an earlier nonzero M refinement."""
    if as_bool(parameters.get("mcore_estimate_weights_enable")):
        raise ValueError(
            "Estimate weights needs a previous M refinement. Turn it off in this first M-core block "
            "and enable it in an M-core block chained after this one"
        )


def _log_setup_only():
    logger.info("First M-core block: ran the setup check only, no refinement option is selected. "
                "Select refinement options, or chain another M-core block, to refine")


def refinement(parameters):

    _enable_cuda_cache_disable()
    population = _population_path(parameters)
    # Chained and re-run blocks already have a species, so they skip MTools
    # create_species. Auto mask still has to run: that is the only place
    # relion_mask_create is invoked.
    reuse_species = (
        as_bool(parameters.get("mcore_skip_mtools_setup"))
        or _population_has_species(population)
    )
    if reuse_species and not _population_has_species(population):
        raise ValueError("M setup was marked reusable without a registered species; retry first setup")
    pending = MCORE_IMPORT_PENDING.is_file()
    if (reuse_species and Path("m/relion_geometry.ready").exists()
            and not Path("m/relion_curvature.ready").exists()
            and not pending):
        raise ValueError("Unrecorded incomplete first M setup; use a fresh M block")
    inputs = None
    if not reuse_species or pending:
        _refuse_first_block_weights(parameters)
        staged = _validate_mcore_staged_relion(parameters)
        inputs = _mcore_relion_import_inputs(parameters, staged)
        if pending and json.loads(MCORE_IMPORT_PENDING.read_text()) != inputs:
            raise ValueError("First M import inputs changed after interrupted setup; use a fresh M block")

    has_source = _population_has_sources(population)
    if (
        not reuse_species
        and has_source
        and not Path("m/relion_geometry.ready").exists()
    ):
        raise ValueError("Incomplete setup from older import code; use a fresh M block")

    os.makedirs('m', exist_ok=True)
    _strip_inherited_mcore_versions()
    _clear_mcore_frealign_artifacts(parameters)
    if not reuse_species and not has_source:
        _prepare_mcore_relion_geometry(parameters)
    else:
        _isolate_mcore_warp_state(parameters)
        if reuse_species:
            _isolate_mcore_population_state(parameters)

    if not reuse_species:
        if not os.path.exists(population):
            create_population(parameters)
        if not has_source:
            create_source(parameters)

    replacement_mask = _select_mcore_mask(parameters)
    if not reuse_species:
        if replacement_mask is None:
            raise ValueError("First M-core setup requires Auto mask or a supplied Shape mask (*.mrc)")
        half = parameters.get("mcore_relion_half1") or _relion_refine3d_path(parameters, MCORE_RELION_STAGED[0])
        _require_mcore_mask_frame(half)
        _, map_pixel = _mcore_mask_grid(half)
        _, mask_pixel = _mcore_mask_grid(replacement_mask)
        if not np.isclose(mask_pixel, map_pixel):
            raise ValueError("First M mask must match the half-map voxel size")
        _write_mcore_mask(replacement_mask, Path("m/mask.mrc"))
        temporary = MCORE_IMPORT_PENDING.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(inputs, sort_keys=True), encoding="utf-8")
        temporary.replace(MCORE_IMPORT_PENDING)
        create_species(parameters)

    if inputs is not None:
        _complete_pending_mcore_import(parameters, inputs)
        # A registered species is not a completed first setup until M's
        # native setup check succeeds. Retry that check after interruption.
        check_setup(parameters)
        MCORE_IMPORT_PENDING.unlink()
        if not _mcore_refinement_requested(parameters):
            _log_setup_only()
            return
        logger.info("First M-core block: refining with the selected options after the setup check")
        _update_mcore_species_settings(parameters)
        # create_species installed the mask on the species grid; the selected
        # mask is on the half-map grid and would fail the M grid check.
    else:
        logger.info("Using existing M population/species (skipping MTools setup)")
        _update_mcore_species_settings(parameters)
        _apply_mcore_mask_to_species(parameters, replacement_mask)
    _sync_population_guids(population)
    if (as_bool(parameters.get("mcore_estimate_weights_reset"))
            or as_bool(parameters.get("mcore_estimate_weights_enable"))):
        estimate_weights(parameters)
    logger.info("Refining...")
    mcore_iterate(parameters)

def refine(parameters):
    prepare_mcore_refine(parameters)
    refinement(parameters)
