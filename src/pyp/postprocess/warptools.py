import glob
import json
import logging
import os
import re
import shutil
import numpy as np
from pathlib import Path

from pyp.inout.image import mrc, img2webp
from pyp.inout.image.core import get_image_dimensions
from pyp.inout.metadata.pyp_metadata import LocalMetadata
from pyp.refine.frealign import frealign
from pyp.system.db_comm import save_reconstruction_to_website
from pyp.system.logging import logger
from pyp.system import local_run, mpi
from pyp.system import project_params
from pyp.system.utils import get_imod_path
from pyp.utils import symlink_force, symlink_relative

def _mtools_cli_number(value):
    """Format numeric MTools CLI values (integers without a trailing '.0')."""
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return str(number)


def get_warptools_path():
    """Expose Warp/M binaries without shadowing Apptainer/NVIDIA CUDA libraries."""
    warptools_path = '/opt/pixi/warp/.pixi/envs/default'
    return (
        f"export PATH={warptools_path}/bin:$PATH; "
        f"export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:{warptools_path}/lib; "
    )


def _run_warptools_command(command):
    output_lines = []

    def _collect_line(line):
        output_lines.append(line)
        return True

    proc = local_run.stream_shell_command(command, observer=_collect_line)
    output = "\n".join(output_lines)
    crash_markers = (
        "cuFFT error",
        "terminate called",
        "Aborted (core dumped)",
        "ERROR(S):",
        "Unhandled exception",
    )
    if proc.returncode != 0 or any(marker in output for marker in crash_markers):
        tail = output[-4000:] if output else "(no output)"
        raise RuntimeError(
            f"Warp/M command failed (exit {proc.returncode}). Output tail:\n{tail}"
        )
    return proc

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
        if not parameters.get(f"reconstruct_denoise_flatten_spectrum"):
            options += f" --dont_flatten_spectrum"
        else:
            options += f" --angpix {parameters.get('scope_pixel')*parameters.get('extract_bin')}"
            options += f" --overflatten_factor {parameters.get(f'reconstruct_denoise_overflatten_factor')}"

    if parameters.get(f"{prefix}_lowpass"):
        options += f" --lowpass {parameters.get(f'{prefix}_lowpass')}"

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

    command = f"{get_warptools_path()}Noise2Map --half1 {half1} --half2 {half1.replace('half1','half2')} {options}"
    local_run.stream_shell_command(command)

    result = f"./denoised/{Path(half1).stem}.mrc"
    
    # convert to 32 bits for compatibility
    command = f"{get_imod_path()}/bin/newstack -quiet -mode 2 {result} {result}~ && mv {result}~ {result}"
    local_run.run_shell_command(command)
    
    return result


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

    extra_options = ""
    if parameters.get("gain_fliph"):
        extra_options += " --gain_flip_x"

    if parameters.get("gain_flipv"):
        extra_options += " --gain_flip_y"        

    if not parameters.get("gain_rotation") % 2:
        extra_options += " --gain_transpose"
        
    # create frame series settings file
    primary_gain = project_params.primary_gain_reference(parameters.get("gain_reference")) or ""
    command = f"{get_warptools_path()}WarpTools create_settings --folder_data {str(Path(project_params.resolve_data_path(parameters.get('data_path'))).parents[0])} --folder_processing warp_frameseries --output warp_frameseries.settings --extension {str(Path(project_params.resolve_data_path(parameters.get('data_path'))).suffix)} --angpix {parameters.get('scope_pixel')} --gain_path {primary_gain} {extra_options} --exposure {parameters.get('scope_dose_rate')}"
    local_run.stream_shell_command(command)
    
    # create tilt series settings file
    dims = (
        tomo_dimensions
        or parameters.get("mcore_warp_tomo_dimensions")
        or "4400x6000x1000"
    )
    command = f"{get_warptools_path()}WarpTools create_settings --output warp_tiltseries.settings --folder_processing warp_tiltseries --folder_data tomostar --extension '*.tomostar' --angpix {parameters.get('scope_pixel')} --gain_path {primary_gain} {extra_options} --exposure {parameters.get('scope_dose_rate')} --tomo_dimensions {dims}"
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
    command = f"{get_warptools_path()}WarpTools fs_motion_and_ctf --settings warp_frameseries.settings --m_grid 1x1x3 --c_grid 2x2x1 --c_range_max 7 --c_defocus_max 8 --c_use_sum --out_averages --out_average_halves"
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

    command = f"{get_warptools_path()}WarpTools ts_import --mdocs mdoc --frameseries warp_frameseries --tilt_exposure {parameters.get('scope_dose_rate')} --min_intensity 0.3 --dont_invert --output tomostar"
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
    
    binned_pixel_size = parameters.get('scope_pixel_size') * parameters.get('tomo_rec_binning')
    
    # produce single patch size (in A)
    patch_size_in_A = ( parameters.get('tomo_ali_patches_size_x') + parameters.get('tomo_ali_patches_size_y') ) / 2.0 / parameters.get('scope_pixel_size')
    
    command = f"{get_warptools_path()}WarpTools ts_etomo_patches --settings warp_tiltseries.settings --angpix {binned_pixel_size} --patch_size {patch_size_in_A} --initial_axis {parameters.get('scope_tilt_axis')}"
    local_run.stream_shell_command(command)
    
def ts_defocus_hand(parameters):
    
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
    command = f"{get_warptools_path()}WarpTools ts_defocus_hand --settings warp_tiltseries.settings --check"
    local_run.stream_shell_command(command)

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
    command = f"{get_warptools_path()}WarpTools ts_ctf --settings warp_tiltseries.settings --range_high {parameters.get('ctf_max_res')} --defocus_max {parameters.get('ctf_max_def')/10000}"
    local_run.stream_shell_command(command)
    
def ts_reconstruct(parameters):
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
    
    command = f"{get_warptools_path()}WarpTools ts_reconstruct --settings warp_tiltseries.settings --angpix 10"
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
    
    command = f"{get_warptools_path()}WarpTools ts_import_alignments --settings warp_tiltseries.settings --alignments warp_tiltseries/tiltstack/TS_1 --alignment_angpix {parameters.get('tomo_ali_binning')}"
    local_run.stream_shell_command(command)


# Particle picking

def ts_template_match(parameters):
    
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
    
    command = f"{get_warptools_path()}WarpTools ts_template_match --settings warp_tiltseries.settings --tomo_angpix 10 --subdivisions 3 --template_emdb 15854 --template_diameter 130 --symmetry O --whiten --check_hand 2"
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
    
    command = f"{get_warptools_path()}WarpTools threshold_picks --settings warp_tiltseries.settings --in_suffix 15854 --out_suffix clean --minimum 3"
    local_run.stream_shell_command(command)

def ts_export_particles(parameters):
    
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
    
    command = f"{get_warptools_path()}WarpTools ts_export_particles --settings warp_tiltseries.settings --input_directory warp_tiltseries/matching --input_pattern '*15854_clean.star' --normalized_coords --output_star relion/matching.star --output_angpix 4 --box 64 --diameter 130 --relative_output_paths --2d"
    local_run.stream_shell_command(command)
    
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
        
    command = f"{get_warptools_path()}MTools create_population --directory m --name {parameters.get('data_set')}"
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
    
    command = f"{get_warptools_path()}MTools create_source --name {parameters.get('data_set')} --population m/{parameters.get('data_set')}.population --processing_settings {parameters.get('mcore_warp_settings', 'warp/warp_tiltseries.settings')}"
    _run_warptools_command(command)

def _mcore_relion_job(parameters):
    return parameters.get("mcore_relion_job", "job001")


MCORE_RELION_STAGED = (
    "run_half1_class001_unfil.mrc",
    "run_half2_class001_unfil.mrc",
    "run_data.star",
    "run_class001.mrc",
)


def _is_materialized_file(path):
    """True when path is a readable regular file, not a symlink."""
    path = Path(path)
    if path.is_symlink():
        return False
    return path.is_file()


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
            if key not in parameters or parameters.get(key) in (None, 0, "", "none"):
                if value not in (None, 0, "", "none"):
                    parameters[key] = value

        if not parameters.get("particle_rad"):
            for fallback in ("tomo_spk_rad", "tomo_pick_rad", "tomo_vir_rad"):
                if parent_params.get(fallback):
                    parameters["particle_rad"] = parent_params[fallback]
                    break

        if not parameters.get("mcore_species_diameter") and parameters.get("particle_rad"):
            parameters["mcore_species_diameter"] = 2 * parameters["particle_rad"]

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
    """Stage Relion Refine3D outputs locally for M (symlinks to sibling blocks break in containers)."""
    job = _mcore_relion_job(parameters)
    dest_dir = Path("relion") / "Refine3D" / job
    if all(_is_materialized_file(dest_dir / name) for name in MCORE_RELION_STAGED):
        return

    dest_dir.mkdir(parents=True, exist_ok=True)
    upstream_files = project_params.glob_in_data_ancestors(
        parameters.get("data_parent"), f"relion/Refine3D/{job}/*"
    )
    if not upstream_files:
        upstream_files = project_params.glob_in_data_ancestors(
            parameters.get("data_parent"), "relion/Refine3D/*/run_data.star"
        )
    if not upstream_files:
        raise FileNotFoundError(
            "Cannot find Relion Refine3D outputs in upstream blocks "
            f"(expected relion/Refine3D/{job}/ with half-maps and run_data.star)"
        )

    upstream_job_dir = Path(upstream_files[-1]).parent
    for name in MCORE_RELION_STAGED:
        dst = dest_dir / name
        if _is_materialized_file(dst):
            continue
        src = upstream_job_dir / name
        if not src.is_file():
            raise FileNotFoundError(
                f"Missing Relion Refine3D file in upstream {upstream_job_dir}: {name}"
            )
        _materialize_local_file(src, dst)


WARP_SETTINGS_NAMES = ("warp_tiltseries.settings",)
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
    """Read tilt-series names from upstream .films or .micrographs lists."""
    data_set = parameters.get("data_set", "")
    patterns = (
        f"{data_set}.films",
        f"{data_set}.micrographs",
        "*.films",
        "*.micrographs",
    )
    for pattern in patterns:
        matches = project_params.glob_in_data_ancestors(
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


def _native_tomo_dimensions(parameters, imagelist):
    """Estimate unbinned tomogram dimensions for Warp settings."""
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


def _frame_names_for_tilts(metadata, micrograph, num_tilts):
    """Prefer native frame_list.txt names; otherwise synthesize per-tilt filenames."""
    if "frames" in metadata.data:
        frames = metadata.data["frames"]
        if isinstance(frames, list) and len(frames) >= num_tilts:
            names = []
            for frame in frames[:num_tilts]:
                base = Path(str(frame).strip()).name
                if not base.lower().endswith((".tif", ".tiff", ".mrc")):
                    base = f"{base}.tif"
                names.append(base)
            return names
    return [f"{micrograph}_tilt_{index:03d}.tif" for index in range(num_tilts)]


def _native_frames_dir(parameters):
    """Return the directory containing raw tilt-movie TIFFs when known."""
    data_path = parameters.get("data_path") or ""
    if "*" in data_path:
        return Path(data_path.split("*", 1)[0].rstrip("/"))
    if data_path:
        path = Path(data_path)
        return path.parent if path.suffix else path
    return None


def _resolve_native_frame_path(parameters, frame_name):
    """Locate a raw tilt-movie TIFF referenced by native nextpyp metadata."""
    frame_name = Path(str(frame_name).strip()).name
    frames_dir = _native_frames_dir(parameters)
    if frames_dir:
        candidate = frames_dir / frame_name
        if candidate.is_file():
            return candidate.resolve()

    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent") or ""):
        if not root:
            continue
        for subdir in ("frames", "raw/frames", "warp_frameseries"):
            candidate = Path(root) / subdir / frame_name
            if candidate.is_file():
                return candidate.resolve()
    return None


def _is_warp_frame_movie(path):
    """True when a file is readable Big/Little TIFF data expected by Warp."""
    path = Path(path)
    if path.is_symlink():
        path = path.resolve()
    if not path.is_file():
        return False
    with open(path, "rb") as handle:
        magic = handle.read(4)
    return magic[:2] in (b"II", b"MM")


def _materialize_frame_movies(frame_names, output_dir, parameters):
    """Stage real tilt-movie TIFFs for Warp/M (not MRC slices masquerading as TIFF)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rel_paths = []
    missing = []

    for name in frame_names:
        dst = output_dir / Path(name).name
        rel = f"../warp_frameseries/{dst.name}"
        rel_paths.append(rel)
        if dst.exists() or dst.is_symlink():
            if _is_warp_frame_movie(dst):
                continue
            dst.unlink()

        src = _resolve_native_frame_path(parameters, name)
        if src is None:
            missing.append(name)
            continue
        _materialize_local_file(src, dst)

    if missing:
        raise FileNotFoundError(
            "Missing native tilt-movie TIFFs required by Warp/M: "
            f"{missing[:5]}"
            + (f" ... and {len(missing) - 5} more" if len(missing) > 5 else "")
        )
    return rel_paths


def _frame_average_mrc_name(frame_name):
    """Return the Warp fs_motion_and_ctf average filename for a frame movie."""
    return Path(frame_name).with_suffix(".mrc").name


def _materialize_frame_averages(stack_path, frame_names, output_dir):
    """Write aligned tilt images as Warp frame averages expected by MCore."""
    output_dir = Path(output_dir) / "average"
    output_dir.mkdir(parents=True, exist_ok=True)
    stack_path = Path(stack_path)
    commands = []

    for z, name in enumerate(frame_names):
        out_file = output_dir / _frame_average_mrc_name(name)
        if out_file.is_file():
            continue
        commands.append(
            f"{get_imod_path()}/bin/newstack -quiet -input '{stack_path}' "
            f"-output '{out_file}' -mode 2 -secs {z}"
        )

    if commands:
        mpi.submit_jobs_to_workers(commands)


def _native_warp_averages_invalid():
    """Return True when Warp/M frame averages are missing under warp_frameseries/average/."""
    tomostar_dir = Path("tomostar")
    if not tomostar_dir.is_dir():
        return True

    checked = 0
    for tomostar in sorted(tomostar_dir.glob("*.tomostar")):
        for line in tomostar.read_text(encoding="utf-8").splitlines():
            if not line.strip().startswith("../warp_frameseries/"):
                continue
            frame_name = Path(line.split()[0]).name
            average = Path("warp_frameseries/average") / _frame_average_mrc_name(frame_name)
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
    """Detect synthesized MRC slices saved with .tif extensions."""
    tomostar_dir = Path("tomostar")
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


def _write_minimal_tiltseries_xml(xml_path, tomostar_name, angles, data_directory):
    """Write a minimal Warp tilt-series XML stub for MTools data-source registration."""
    angle_lines = "\n".join(f"{float(angle):.2f}" for angle in angles)
    content = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        f'<TiltSeries DataDirectory="{data_directory}" AreAnglesInverted="False" '
        'LevelAngleX="0" LevelAngleY="0" Bfactor="0" Weight="1" '
        'MagnificationCorrection="1, 0, 0, 1" UnselectFilter="False" UnselectManual="">\n'
        f"\t<Angles>{angle_lines}\n</Angles>\n"
        f"\t<TomogramPath>{tomostar_name}</TomogramPath>\n"
        "</TiltSeries>\n"
    )
    Path(xml_path).write_text(content, encoding="utf-8")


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


def generate_native_warp_assets(parameters):
    """Build Warp tilt-series settings and companion folders from native nextpyp metadata.

    Hybrid workflows (native preprocess + Relion + M-core) do not run tomo_warp_preprocess,
    so warp_tiltseries.settings must be synthesized from pickles, aligned stacks, and scope
    parameters found in upstream native blocks.
    """
    settings_src = Path("warp_tiltseries.settings")
    mcore_settings = _canonical_mcore_warp_settings()
    if settings_src.exists() and Path("tomostar").is_dir() and not _native_warp_assets_need_regeneration():
        if not mcore_settings.exists():
            mcore_settings.parent.mkdir(parents=True, exist_ok=True)
            symlink_force(str(settings_src.resolve()), str(mcore_settings))
        _mirror_warp_companion_dirs(mcore_settings, asset_root=Path(".").resolve())
        return mcore_settings

    if settings_src.exists() and Path("tomostar").is_dir():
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

    from pyp.inout.metadata.core import _symlink_upstream_tilt_series_assets

    os.makedirs("tomostar", exist_ok=True)
    os.makedirs("warp_frameseries", exist_ok=True)
    os.makedirs("warp_tiltseries", exist_ok=True)
    os.makedirs("warp", exist_ok=True)

    processed_items = []
    axis_angle = float(parameters.get("scope_tilt_axis", -93.5))
    dose_rate = abs(float(parameters.get("scope_dose_rate", 2.64) or 2.64))

    for micrograph in imagelist:
        _symlink_upstream_tilt_series_assets(parameters, micrograph)

        pkl_path = Path(f"pkl/{micrograph}.pkl")
        if not pkl_path.exists():
            logger.warning("Skipping %s: missing pickle metadata", micrograph)
            continue

        metadata = LocalMetadata(str(pkl_path), is_spr=False)
        if "tlt" not in metadata.data or "frames" not in metadata.data:
            metadata.loadFiles(write=False)

        stack_path = Path(f"mrc/{micrograph}.mrc")
        if not stack_path.exists():
            logger.warning("Skipping %s: missing aligned tilt stack", micrograph)
            continue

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

        frame_names = _frame_names_for_tilts(metadata, micrograph, num_slices)
        tilt_paths = _materialize_frame_movies(
            frame_names, Path("warp_frameseries"), parameters
        )
        _materialize_frame_averages(stack_path, frame_names, Path("warp_frameseries"))

        tomostar_name = f"{micrograph}.tomostar"
        tilt_entries = []
        for index, (angle, rel_path) in enumerate(zip(tilts, tilt_paths)):
            tilt_entries.append(
                {
                    "movie": rel_path,
                    "angle": float(angle),
                    "axis": axis_angle,
                    "dose": float(index * dose_rate),
                    "intensity": 0.0,
                    "masked": 0.0,
                }
            )

        _write_native_tomostar(Path("tomostar") / tomostar_name, tilt_entries)

        xml_path = Path("warp_tiltseries") / f"{micrograph}.xml"
        if not xml_path.exists():
            _write_minimal_tiltseries_xml(
                xml_path,
                tomostar_name,
                tilts,
                str(Path("tomostar").resolve()),
            )

        processed_items.append(
            {
                "Path": tomostar_name,
                "ProcessingStatus": 1,
                "Tilts": [entry["movie"] for entry in tilt_entries],
            }
        )

    if not processed_items:
        return None

    processed_json = Path("warp_tiltseries") / "processed_items.json"
    processed_json.write_text(json.dumps(processed_items, indent=2), encoding="utf-8")

    tomo_dims = _native_tomo_dimensions(parameters, imagelist)
    parameters["mcore_warp_tomo_dimensions"] = tomo_dims
    create_settings(parameters, tomo_dimensions=tomo_dims)

    if not settings_src.exists():
        return None

    mcore_settings = _canonical_mcore_warp_settings()
    if not mcore_settings.exists():
        mcore_settings.parent.mkdir(parents=True, exist_ok=True)
        symlink_force(str(settings_src.resolve()), str(mcore_settings))
    _mirror_warp_companion_dirs(mcore_settings, asset_root=Path(".").resolve())

    logger.info(
        "Generated native Warp assets for %d tilt series (%s)",
        len(processed_items),
        mcore_settings,
    )
    return mcore_settings


def _upstream_block_root(settings_path):
    settings_path = Path(settings_path)
    if settings_path.parent.name == "warp":
        return settings_path.parent.parent
    return settings_path.parent


def _mirror_warp_companion_dirs(settings_path, asset_root=None):
    """Mirror Warp data folders next to the settings file when paths diverge.

    WarpTools resolves ``DataFolder`` and ``ProcessingFolder`` relative to the
    directory containing the settings file. Hybrid workflows generate
    ``tomostar/`` and ``warp_tiltseries/`` at the block root, but M expects
    settings at ``warp/warp_tiltseries.settings``.
    """
    settings_path = Path(settings_path)
    companion_root = settings_path.parent
    asset_root = Path(asset_root or _upstream_block_root(settings_path.resolve()))
    if companion_root.resolve() == asset_root.resolve():
        return

    companion_root.mkdir(parents=True, exist_ok=True)
    for subdir in WARP_COMPANION_DIRS:
        src = asset_root / subdir
        if not src.is_dir():
            continue
        dst = companion_root / subdir
        if dst.exists():
            continue
        symlink_relative(str(src.resolve()), str(dst))


def _canonical_mcore_warp_settings():
    return Path("warp/warp_tiltseries.settings")


def _find_upstream_warp_settings(parameters):
    """Find warp tilt-series settings anywhere in ancestor blocks."""
    data_parent = parameters.get("data_parent")

    for pattern in ("warp/warp_tiltseries.settings", "warp_tiltseries.settings"):
        matches = project_params.glob_in_data_ancestors(data_parent, pattern)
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
    """Symlink Warp processing folders from the block that owns the settings file."""
    upstream_root = Path(upstream_root)
    for subdir in WARP_COMPANION_DIRS:
        local = Path(subdir)
        if local.exists():
            continue
        src = upstream_root / subdir
        if src.exists():
            symlink_relative(str(src.resolve()), str(local))


def _bootstrap_warp_assets_from_native(parameters):
    """Reuse Warp folders from an ancestor when settings were not saved explicitly."""
    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent")):
        root_path = Path(root)
        tomostar = root_path / "tomostar"
        warp_ts = root_path / "warp_tiltseries"
        if not (tomostar.is_dir() and warp_ts.is_dir()):
            continue

        _symlink_warp_companion_dirs(root_path)
        settings = root_path / "warp_tiltseries.settings"
        if settings.is_file():
            return settings

        if parameters.get("scope_pixel"):
            logger.info(
                "Creating warp_tiltseries.settings from upstream Warp folders in %s",
                root_path,
            )
            create_settings(parameters)
            created = Path("warp_tiltseries.settings")
            if created.is_file():
                return created

    return None


def _find_warp_settings_in_root(root_path):
    """Return warp_tiltseries.settings under a specific block root."""
    root_path = Path(root_path)
    for rel in ("warp/warp_tiltseries.settings", "warp_tiltseries.settings"):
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
    settings_rel = parameters.get("mcore_warp_settings", "warp/warp_tiltseries.settings")
    local_settings = Path(settings_rel)

    upstream_settings = _find_warp_settings_in_root(upstream_root)
    if upstream_settings is None:
        raise FileNotFoundError(
            "Cannot find Warp tilt-series settings in upstream M-core block "
            f"{upstream_root.name} (expected warp/warp_tiltseries.settings or "
            "warp_tiltseries.settings)."
        )

    if not local_settings.exists():
        local_settings.parent.mkdir(parents=True, exist_ok=True)
        symlink_force(str(upstream_settings.resolve()), str(local_settings))

    parameters["mcore_warp_settings"] = str(local_settings)

    _symlink_warp_companion_dirs(upstream_root)

    upstream_warp = upstream_root / "warp"
    local_warp = Path("warp")
    child_source = f"{parameters.get('data_set')}.source"
    local_warp.mkdir(exist_ok=True)
    if upstream_warp.is_dir():
        for item in sorted(upstream_warp.iterdir()):
            dst = local_warp / item.name
            if item.name == "warp_tiltseries" and item.is_dir():
                _symlink_upstream_dir_individually(
                    item,
                    dst,
                    skip_names=frozenset({child_source}),
                )
            else:
                _symlink_upstream_entry(item, dst)

    _mirror_warp_companion_dirs(local_settings, asset_root=upstream_root)

    logger.info(
        "Symlinked Warp assets from upstream M-core block %s",
        upstream_root.name,
    )
    return str(local_settings)


def link_upstream_warp_assets(parameters):
    """Symlink Warp tilt-series settings (and warp/ tree) from upstream blocks."""
    settings_rel = parameters.get("mcore_warp_settings", "warp/warp_tiltseries.settings")
    local_settings = Path(settings_rel)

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
                "warp_tiltseries.settings with warp_tiltseries/ and tomostar/ folders, "
                "or use a hybrid workflow with native preprocess (pkl/ + mrc/ metadata)."
            )
        if not local_settings.exists():
            local_settings.parent.mkdir(parents=True, exist_ok=True)
            symlink_force(str(Path(found).resolve()), str(local_settings))

    parameters["mcore_warp_settings"] = str(local_settings)

    if _native_warp_assets_need_regeneration():
        logger.info("Refreshing Warp frame movies from native raw TIFFs")
        if generate_native_warp_assets(parameters) is None:
            raise FileNotFoundError(
                "Warp frame movies are invalid and could not be regenerated from native metadata."
            )

    settings_source = local_settings.resolve()
    asset_root = _upstream_block_root(settings_source)
    _symlink_warp_companion_dirs(asset_root)
    _mirror_warp_companion_dirs(local_settings, asset_root=asset_root)

    local_warp = Path("warp")
    if not local_warp.exists():
        ancestor_warp = project_params.find_in_data_ancestors(
            parameters.get("data_parent"), "warp"
        )
        if ancestor_warp and Path(ancestor_warp).is_dir():
            symlink_relative(str(Path(ancestor_warp).resolve()), str(local_warp))

    return str(local_settings)


MCORE_STATE_SKIP_NAMES = frozenset({"refinement_temp"})
MCORE_CHAIN_OFFSET_FILE = Path("m") / "mcore_chain_iteration_offset"
MCORE_FIRST_ITERATION = 2


def _find_upstream_mcore_population(root_path):
    """Return the first populated .population file under m/ in root_path."""
    root_path = Path(root_path)
    upstream_m = root_path / "m"
    if not upstream_m.is_dir():
        return None
    for pop in sorted(upstream_m.glob("*.population")):
        if _population_has_species(pop):
            return pop
    return None


def _find_upstream_mcore_root(parameters):
    """Return the nearest ancestor block with a refined M population (for M→M chaining)."""
    cwd = Path(os.getcwd()).resolve()
    for root in project_params.iter_data_ancestor_roots(parameters.get("data_parent") or ""):
        root_path = Path(root).resolve()
        if root_path == cwd:
            continue
        if _find_upstream_mcore_population(root_path):
            return root_path
    return None


def _materialize_tree(src, dst, *, skip_names=MCORE_STATE_SKIP_NAMES):
    """Recursively copy a directory tree using hardlinks where possible."""
    src = Path(src)
    dst = Path(dst)
    if src.name in skip_names:
        return
    if src.is_file():
        _materialize_local_file(src, dst)
        return
    if not src.is_dir():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        _materialize_tree(item, dst / item.name, skip_names=skip_names)


def _read_population_source_path(population_path):
    """Return the relative Source Path from a population XML file."""
    import re

    with open(population_path, encoding="utf-8") as handle:
        content = handle.read()
    match = re.search(r'<Source GUID="[^"]*" Path="([^"]*)"', content)
    return match.group(1) if match else None


def _adapt_population_for_block(content, data_set, source_path):
    """Rename population and point its data source at the local block."""
    import re

    content = re.sub(
        r'(<Param Name="Name" Value=")[^"]*(" />)',
        rf"\1{data_set}\2",
        content,
        count=1,
    )
    if source_path:
        content = re.sub(
            r'(<Source GUID="[^"]*" Path=")[^"]*(" />)',
            rf"\1{source_path}\2",
            content,
            count=1,
        )
    return content


def _adapt_source_for_block(content, data_set):
    """Rename the data source while preserving GUID and file lists."""
    import re

    return re.sub(
        r'(<Param Name="Name" Value=")[^"]*(" />)',
        rf"\1{data_set}\2",
        content,
        count=1,
    )


def _chained_mcore_source_rel(data_set):
    return f"../warp/warp_tiltseries/{data_set}.source"


def _materialize_chained_mcore_source(parameters, upstream_population):
    """Copy the upstream M data source into this block's warp tree."""
    data_set = parameters.get("data_set")
    local_source = Path("warp") / "warp_tiltseries" / f"{data_set}.source"
    if _is_materialized_file(local_source):
        return str(local_source)

    upstream_source_rel = _read_population_source_path(upstream_population)
    if not upstream_source_rel:
        raise FileNotFoundError(
            f"Upstream M population has no data source: {upstream_population}"
        )
    upstream_source = (Path(upstream_population).parent / upstream_source_rel).resolve()
    if not upstream_source.is_file():
        raise FileNotFoundError(
            f"Missing upstream M data source for chaining: {upstream_source}"
        )

    local_source.parent.mkdir(parents=True, exist_ok=True)
    content = upstream_source.read_text(encoding="utf-8")
    local_source.write_text(_adapt_source_for_block(content, data_set), encoding="utf-8")
    return str(local_source)


def link_upstream_mcore_state(parameters, upstream_root=None):
    """Continue M-core refinement from an upstream block's population and species."""
    population = _population_path(parameters)
    if _population_has_species(population):
        parameters["mcore_skip_mtools_setup"] = True
        return True

    upstream_root = upstream_root or _find_upstream_mcore_root(parameters)
    if upstream_root is None:
        return False

    upstream_population = _find_upstream_mcore_population(upstream_root)
    if upstream_population is None:
        return False

    data_set = parameters.get("data_set")
    local_m = Path("m")
    upstream_m = Path(upstream_root) / "m"
    local_m.mkdir(exist_ok=True)

    for item in upstream_m.iterdir():
        if item.name.endswith(".population") or item.name in MCORE_STATE_SKIP_NAMES:
            continue
        dst = local_m / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            _materialize_tree(item, dst)
        elif item.is_file() and not dst.exists():
            _materialize_local_file(item, dst)

    source_rel = _chained_mcore_source_rel(data_set)
    content = upstream_population.read_text(encoding="utf-8")
    local_population = Path(population)
    local_population.write_text(
        _adapt_population_for_block(content, data_set, source_rel),
        encoding="utf-8",
    )

    parameters["mcore_skip_mtools_setup"] = True
    parameters["mcore_chain_from"] = str(upstream_root)

    species_dir, species_name = _mcore_species_dir(parameters)
    offset = (
        len(_list_mcore_version_dirs(species_dir, species_name))
        if species_dir is not None
        else 0
    )
    parameters["mcore_chain_iteration_offset"] = offset
    _write_mcore_chain_iteration_offset(offset)

    logger.info(
        "Continuing M-core refinement from upstream block %s (population %s, %s prior iterations)",
        upstream_root.name,
        upstream_population.name,
        offset,
    )
    return True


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

    settings = parameters.get("mcore_warp_settings", "warp/warp_tiltseries.settings")
    if not os.path.exists(settings):
        raise FileNotFoundError(
            f"Missing Warp processing settings for M data source: {settings}"
        )

    if _native_warp_assets_need_regeneration():
        raise FileNotFoundError(
            "Warp frame movies or averages are missing under warp_frameseries/. "
            "Re-run the M-core Launch job to regenerate native Warp assets."
        )


def prepare_mcore_refine(parameters):
    """Stage upstream Relion or M-core state and Warp assets before MCore setup."""
    inherit_upstream_mcore_params(parameters)
    upstream_root = _find_upstream_mcore_root(parameters)
    chained = link_upstream_mcore_state(parameters, upstream_root)
    if not chained:
        link_upstream_relion_refine3d(parameters)
    if chained and upstream_root is not None:
        link_upstream_warp_assets_from_mcore(parameters, upstream_root)
    else:
        link_upstream_warp_assets(parameters)
    if chained and upstream_root is not None:
        upstream_population = _find_upstream_mcore_population(upstream_root)
        if upstream_population:
            _materialize_chained_mcore_source(parameters, upstream_population)
    validate_mcore_upstream(parameters, require_relion=not chained)
    publish_mcore_reconstructions(parameters)
    return parameters


def _population_path(parameters):
    return f"m/{parameters.get('data_set')}.population"

def create_mask(parameters):

    os.makedirs('m', exist_ok=True)
    reference = parameters.get('mcore_mask_reference') or _relion_refine3d_path(parameters, 'run_class001.mrc')
    mask_path = parameters.get('mcore_mask_path', 'm/mask_4apx.mrc')
    threshold = parameters.get('mcore_mask_threshold', 0.005)
    command = f"relion_mask_create --i {reference} --o {mask_path} --ini_threshold {threshold}"
    _run_warptools_command(command)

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
    mask_path = parameters.get('mcore_mask_path', 'm/mask_4apx.mrc')
    species_name = parameters.get('mcore_species_name', 'apoferritin')
    diameter = _mtools_cli_number(
        parameters.get('mcore_species_diameter') or 2 * parameters.get('particle_rad', 65)
    )
    sym = parameters.get('particle_sym', 'O')
    angpix_resample = _mtools_cli_number(
        parameters.get('mcore_species_angpix_resample', parameters.get('scope_pixel', 0.7894))
    )
    lowpass = _mtools_cli_number(parameters.get('mcore_species_lowpass', 12))

    command = (
        f"{get_warptools_path()}MTools create_species"
        f" --population {_population_path(parameters)}"
        f" --name {species_name}"
        f" --diameter {diameter}"
        f" --sym {sym}"
        f" --temporal_samples {_mtools_cli_number(parameters.get('mcore_species_temporal_samples', 1))}"
        f" --half1 {half1}"
        f" --half2 {half2}"
        f" --mask {mask_path}"
        f" --particles_relion {particles}"
        f" --angpix_resample {angpix_resample}"
        f" --lowpass {lowpass}"
        f" --ignore_unmatched"
    )
    _run_warptools_command(command)
    if not _population_has_species(_population_path(parameters)):
        raise RuntimeError(
            "MTools create_species did not register any species in the population. "
            "Check Relion inputs, particle names, and that the job has GPU access for map resampling."
        )

def _mcore_species_dir(parameters):
    """Return the local species directory and base species name from the population."""
    population = Path(_population_path(parameters))
    if not population.is_file():
        return None, None

    content = population.read_text(encoding="utf-8")
    species_match = re.search(r'<Species GUID="[^"]*" Path="([^"]*)"', content)
    if not species_match:
        return None, None

    species_rel = Path(species_match.group(1))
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


def _mcore_version_mtime(version_dir, species_name):
    for suffix in ("_half1.mrc", "_filtsharp.mrc", "_filt.mrc"):
        path = version_dir / f"{species_name}{suffix}"
        if path.is_file():
            return path.stat().st_mtime
    return version_dir.stat().st_mtime


def _list_mcore_version_dirs(species_dir, species_name):
    """Return M-core version directories oldest-first (maps under versions/)."""
    versions_dir = species_dir / "versions"
    version_dirs = []
    if versions_dir.is_dir():
        version_dirs = [path for path in versions_dir.iterdir() if path.is_dir()]
        version_dirs.sort(key=lambda path: _mcore_version_mtime(path, species_name))

    root_half1 = species_dir / f"{species_name}_half1.mrc"
    if root_half1.is_file():
        if not version_dirs:
            version_dirs = [species_dir]
        else:
            latest_mtime = _mcore_version_mtime(version_dirs[-1], species_name)
            if root_half1.stat().st_mtime > latest_mtime + 1:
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


def _mcore_reconstruction_name(parameters, class_num, iteration):
    return f"{parameters.get('data_set')}_r{class_num:02d}_{iteration:02d}"


def _mcore_display_iteration(version_index):
    """Map M-core version index to nextpyp iteration (first refinement is 2, like _r01_02)."""
    return version_index + MCORE_FIRST_ITERATION - 1


def _write_mcore_chain_iteration_offset(offset):
    MCORE_CHAIN_OFFSET_FILE.parent.mkdir(exist_ok=True)
    MCORE_CHAIN_OFFSET_FILE.write_text(str(int(offset)), encoding="utf-8")


def _mcore_chain_iteration_offset(parameters):
    offset = parameters.get("mcore_chain_iteration_offset")
    if offset not in (None, "", 0, "0"):
        try:
            return int(offset)
        except (TypeError, ValueError):
            pass
    if MCORE_CHAIN_OFFSET_FILE.is_file():
        try:
            return int(MCORE_CHAIN_OFFSET_FILE.read_text(encoding="utf-8").strip() or 0)
        except ValueError:
            return 0
    return 0


def _parse_mcore_fsc_star(star_path):
    """Convert a Warp/M FSC STAR file into frealign-style [resolution, fsc] rows."""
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
            if len(parts) >= len(headers):
                rows.append(dict(zip(headers, parts)))

    res_key = next((key for key in headers if "Resolution" in key), None)
    fsc_key = next(
        (
            key
            for key in headers
            if "FSCMasked" in key or "FSCCorrected" in key or "FSCUnmasked" in key
        ),
        None,
    )
    if not res_key or not fsc_key:
        return np.array([[0, 0]], dtype=float)

    data = []
    for row in rows:
        try:
            resolution = float(row[res_key])
            fsc_value = float(row[fsc_key])
        except (KeyError, TypeError, ValueError):
            continue
        if not np.isfinite(resolution) or resolution <= 0:
            continue
        data.append([resolution, fsc_value])
    if not data:
        return np.array([[0, 0]], dtype=float)
    return np.array(data, dtype=float)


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


def _empty_mcore_reconstruction_payload(particles=0, resolution=0.0):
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
            _symlink_upstream_entry(src, maps_dir / f"{name}{suffix}.mrc")

    _symlink_upstream_entry(sharp_src, maps_dir / f"{name}.mrc")
    logger.info(
        "Linked upstream M-core reconstruction iteration %s as %s (not published)",
        iteration,
        name,
    )


def _publish_mcore_version(parameters, version_dir, species_name, iteration, class_num=1):
    """Stage one M-core version in frealign/maps and publish it to the website."""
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
    species_src = version_dir / f"{species_name}.species"
    particles_src = version_dir / f"{species_name}_particles.star"

    if not half1_src.is_file() or not sharp_src.is_file():
        logger.warning(
            "Skipping M-core version %s: missing maps in %s", iteration, version_dir
        )
        return

    for src, suffix in (
        (half1_src, "_half1"),
        (half2_src, "_half2"),
        (sharp_src, "_filtsharp"),
    ):
        if src.is_file():
            _materialize_local_file(src, maps_dir / f"{name}{suffix}.mrc")

    full_dst = maps_dir / f"{name}.mrc"
    if full_dst.exists() or full_dst.is_symlink():
        full_dst.unlink()
    _materialize_local_file(sharp_src, full_dst)

    radius = _mcore_map_radius(parameters)
    output_png = maps_dir / f"{name}_map.png"
    lim = frealign.build_map_montage(str(sharp_src), radius, str(output_png))
    img2webp(str(output_png), str(maps_dir / f"{name}_map.webp"), "-resize 1024x")
    if output_png.is_file():
        output_png.unlink()

    crop_path = maps_dir / f"{name}_crop.mrc"
    rec = mrc.read(str(sharp_src))
    mrc.write(rec[lim:-lim, lim:-lim, lim:-lim], str(crop_path))

    species_path = species_src
    if not species_path.is_file():
        species_path = version_dir.parent / f"{species_name}.species"
    resolution = _read_mcore_global_resolution(species_path)
    particles = _mcore_particle_count(particles_src)
    plots, metadata = _empty_mcore_reconstruction_payload(particles, resolution)
    fsc = (
        _parse_mcore_fsc_star(fsc_src)
        if fsc_src.is_file()
        else np.array([[resolution or 0, 0]], dtype=float)
    )

    log_path = log_dir / f"{name}_mreconst.log"
    log_path.write_text(
        "\n".join(
            [
                f"M-core version {version_dir.name} (iteration {iteration})",
                f"Global resolution: {resolution:.2f} A",
                f"Particles: {particles}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    save_reconstruction_to_website(name, fsc, plots, metadata)
    logger.info("Published M-core reconstruction iteration %s as %s", iteration, name)


def publish_mcore_reconstructions(parameters):
    """Publish new M-core versions; symlink (without publishing) upstream chained iterations."""
    species_dir, species_name = _mcore_species_dir(parameters)
    if species_dir is None or not species_dir.is_dir():
        return

    version_dirs = _list_mcore_version_dirs(species_dir, species_name)
    if not version_dirs:
        return

    offset = _mcore_chain_iteration_offset(parameters)
    for version_index, version_dir in enumerate(version_dirs, start=1):
        display_iteration = _mcore_display_iteration(version_index)
        if version_index <= offset:
            _link_mcore_version(
                parameters, version_dir, species_name, display_iteration
            )
        else:
            _publish_mcore_version(
                parameters,
                version_dir,
                species_name,
                display_iteration,
            )


def mcore_iterate(parameters):

    """
    MCore 2.0.0+844343b6327c7775ae56e82e409e82da715c646d
    Copyright (C) 2025 MCore
    --port                        (Default: 14300) Port to use for REST API calls, set to -1 to disable
    --devicelist                  Space-separated list of GPU IDs to use for processing. Default: all GPUs in the system
    --perdevice_preprocess        Number of processes per GPU used for map pre-processing; leave blank = default to --perdevice_refine value
    --perdevice_refine            (Default: 1) Number of processes per GPU used for refinement; set to >1 to improve utilization if your GPUs have enough memory
    --perdevice_postprocess       Number of processes per GPU used for map pre-processing; leave blank = default to --perdevice_refine value
    --workers_preprocess          List of remote workers to be used instead of locally spawned processes for map pre-processing. Formatted as hostname:port, separated by spaces
    --workers_refine              List of remote workers to be used instead of locally spawned processes for refinement. Formatted as hostname:port, separated by spaces
    --workers_postprocess         List of remote workers to be used instead of locally spawned processes for map post-processing. Formatted as hostname:port, separated by spaces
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
    if parameters.get('mcore_refine_doming'):
        binary_options += " --refine_doming"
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
    command = f"{get_warptools_path()}MCore --population {population} --port {parameters.get('mcore_resources_port', 14300)} --devicelist {parameters.get('mcore_resources_devicelist', '')} --perdevice_preprocess {parameters.get('mcore_resources_perdevice_preprocess', '')} --perdevice_refine {parameters.get('mcore_resources_perdevice_refine', 1)} --perdevice_postprocess {parameters.get('mcore_resources_perdevice_postprocess', 1)} --workers_preprocess {parameters.get('mcore_resources_workers_preprocess', '')} --workers_refine {parameters.get('mcore_resources_workers_refine', '')}  --workers_postprocess {parameters.get('mcore_resources_workers_postprocess', '')} --iter {parameters.get('mcore_refine_iter', 3)} --first_iteration_fraction {parameters.get('mcore_refine_first_iteration_fraction', 1)} --min_particles {parameters.get('mcore_refine_min_particles', 1)} --weight_threshold {parameters.get('mcore_refine_weight_threshold', 0.05)} --ctf_batch {parameters.get('mcore_ctf_batch', 32)} --ctf_minresolution {parameters.get('mcore_ctf_minresolution', 8)}{binary_options}"
    _run_warptools_command(command)

def check_setup(parameters):

    command = (
        f"{get_warptools_path()}MCore --population {_population_path(parameters)}"
        f" --devicelist {parameters.get('mcore_resources_devicelist', '0')}"
        f" --perdevice_refine {parameters.get('mcore_resources_perdevice_refine', 1)}"
        f" --iter 0"
    )
    _run_warptools_command(command)

def first_refinement(parameters):
    
    command = f"{get_warptools_path()}MCore --population m/10491.population --refine_imagewarp 6x4 --refine_particles --ctf_defocus --ctf_defocusexhaustive --perdevice_refine 4"
    local_run.stream_shell_command(command)

# Benefits from a Higher Resolution Reference
def second_refinement(parameters):
    
    command = f"{get_warptools_path()}MCore --population m/10491.population --refine_imagewarp 6x4 --refine_particles --ctf_defocus"
    local_run.stream_shell_command(command)

#  Stage Angle Refinement
def third_refinement(parameters):
    
    command = f"{get_warptools_path()}MCore --population m/10491.population --refine_imagewarp 6x4 --refine_particles --refine_stageangles"
    local_run.stream_shell_command(command)

# Magnification/Cs/Zernike3
def fourth_refinement(parameters):
    
    command = f"{get_warptools_path()}MCore --population m/10491.population --refine_imagewarp 6x4 --refine_particles --refine_mag --ctf_cs --ctf_defocus --ctf_zernike3"
    local_run.stream_shell_command(command)

# Weights (Per-Tilt Series)
def fifth_refinement(parameters):
    
    """
    EstimateWeights 2.0.0+844343b6327c7775ae56e82e409e82da715c646d
    Copyright (C) 2025 EstimateWeights
    --population          Required. Path to the .population file.
    --source              Required. Name of the data source.
    --resolve_frames      Estimate weights per frame or tilt. Can be combined with 'resolve_items', resulting in Nitems*Nframes weights.
    --resolve_items       Estimate weights per item, i.e. frame series or tilt series. Can be combined with 'resolve_frames', resulting in Nitems*Nframes weights.
    --resolve_location    Estimate weights that depend on particle position within the image or volume. Cannot be combined with others.
    --resolve_sources     Estimate weights per item, i.e. frame series or tilt series. Can be combined with 'resolve_frames', resulting in Nitems*Nframes weights.
    --fit_anisotropy      Fit anisotropic B-factors. Only makes sense when fitting per-item, per-frame/tilt (except maybe in tilted data where BIM is perpendicular to tilt axis?).
    --do_tiltframes       Estimate weights for tilt movies frames. Only works for tilt series where the original movies are available.
    --grid_width          Width of the parameter grid when fitting spatially resolved weights.
    --grid_height         Height of the parameter grid when fitting spatially resolved weights.
    --min_resolution      (Default: 20) Minimum resolution to consider for estimation.
    --reset               Resets all previously fitted weights for all items; not compatible with any other options.
    --help                Display this help screen.
    --version             Display version information.
    """
    
    binary_options = ""
    if parameters.get('mcore_weights_resolve_frames'):
        binary_options += " --resolve_frames" 
    if parameters.get('mcore_weights_resolve_items'):
        binary_options += " --resolve_items" 
    if parameters.get('mcore_weights_resolve_location'):
        binary_options += " --resolve_location" 
    if parameters.get('mcore_weights_resolve_sources'):
        binary_options += " --resolve_sources" 
    if parameters.get('mcore_weights_fit_anisotropy'):
        binary_options += " --fit_anisotropy" 
    if parameters.get('mcore_weights_do_tiltframes'):
        binary_options += " --do_tiltframes" 
    if parameters.get('mcore_weights_resolve_frames'):
        binary_options += " --resolve_frames" 
    if parameters.get('mcore_weights_reset'):
        binary_options += " --reset"
        
    command = f"{get_warptools_path()}EstimateWeights --population m/10491.population --source 10491 {binary_options} --grid_width {parameters.get('mcore_weights_grid_width')} --grid_height {parameters.get('mcore_weights_grid_height')} --min_resolution {parameters.get('mcore_weights_min_resolution')}"
    local_run.stream_shell_command(command)
    
    command = f"{get_warptools_path()}MCore --population m/10491.population"
    local_run.stream_shell_command(command)

# Weights (Per-Tilt, Averaged over all Tilt Series)
def sixth_refinement(parameters):
    
    command = f"{get_warptools_path()}EstimateWeights --population m/10491.population --source 10491 --resolve_frames"
    local_run.stream_shell_command(command)

    command = f"{get_warptools_path()}MCore --population m/10491.population --perdevice_refine 4 --refine_particles"
    local_run.stream_shell_command(command)

# temporal pose resolution
def sixth_refinement(parameters):
    
    """
    MTools 2.0.0+844343b6327c7775ae56e82e409e82da715c646d
    Copyright (C) 2025 MTools
    -p, --population    Required. Path to the .population file.
    -s, --species       Required. Path to the .species file, or its GUID.
    --samples           Required. The new number of samples, usually between 1 (small particles) and 3 (very large particles).
    --help              Display this help screen.
    --version           Display version information.
    """
    
    command = f"{get_warptools_path()}MTools resample_trajectories --population m/{parameters.get('data_set')}.population --species m/species/apoferritin_797f75c2/apoferritin.species --samples 2"
    local_run.stream_shell_command(command)
    
    command = f"{get_warptools_path()}MCore --population m/{parameters.get('data_set')}.population --refine_imagewarp 6x4 --refine_particles --refine_stageangles --refine_mag --ctf_cs --ctf_defocus --ctf_zernike3"
    local_run.stream_shell_command(command)

# tilt-series pre-processing
def pre_processing(parameters):
    
    settings_file = "warp_frameseries.settings"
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
def refinement(parameters):

    os.makedirs('m', exist_ok=True)
    population = _population_path(parameters)

    if parameters.get('mcore_skip_mtools_setup') or _population_has_species(population):
        logger.info("Using existing M population/species (skipping MTools setup)")
    else:
        if not os.path.exists(population):
            create_population(parameters)
        if not _population_has_sources(population):
            create_source(parameters)
        mask_path = parameters.get('mcore_mask_path', 'm/mask_4apx.mrc')
        if not os.path.exists(mask_path):
            create_mask(parameters)
        create_species(parameters)

    check_setup(parameters)
    mcore_iterate(parameters)
    publish_mcore_reconstructions(parameters)

def refine(parameters):
    prepare_mcore_refine(parameters)
    refinement(parameters)