import glob
import logging
import math
import multiprocessing
import os
import re
import shutil
import datetime
from pathlib import Path
from tqdm import tqdm

import numpy as np

import pyp.inout.image as imageio
from pyp import align, preprocess, merge
from pyp import ctf as ctf_mod
from pyp.inout.image import digital_micrograph as dm4
from pyp.inout.image import mrc
from pyp.inout.image.core import get_gain_reference, get_image_dimensions, get_image_mean, get_image_mode, get_tilt_axis_angle
from pyp.system import local_run, mpi, project_params
from pyp.system.utils import get_imod_path
from pyp.system.wrapper_functions import avgstack, cistem_rescale, cistem_resize
from pyp.system.project_params import resolve_path, resolve_path_list, glob_data_path_mdoc
from pyp.utils import glob_name, movie2regex, timer, cuda_info
from pyp.streampyp.logging import TQDMLogger

from pyp.system.logging import logger
from pyp.utils.stack_tilts import stack_header_tilt_angles, stack_tilts_from_mdoc
from pyp.utils.mdoc_frames import (
    as_bool,
    mdoc_frame_name_variants,
    mdoc_prefixed_basename,
    mdoc_series_name_from_path,
    resolve_mdoc_frame_path,
)

def invert_contrast(name):
    command = "{0}/bin/newstack -quiet {1}.mrc {1}.mrc~ -multadd -1,0 && mv {1}.mrc~ {1}.mrc".format(
        get_imod_path(), name
    )
    local_run.run_shell_command(command)


@timer.Timer("remove_xrays", text="Removing hot pixels took: {}", logger=logger.info)
def remove_xrays_from_file(name):
    logger.info("Removing xrays")
    # Hot-pixel removal using IMOD's ccderaser
    command = "{0}/bin/ccderaser -input {1}.mrc -output {1}.st -find -points {1}_xray.mod -scan 4.50 -xyscan 128".format(
        get_imod_path(), name
    )
    local_run.run_shell_command(command)


def remove_xrays_from_movie_file(name, inplace=False):
    logger.info("Removing xrays")
    model = name + "_xray.mod"
    if not os.path.exists(model):

        # search for hot pixels in frame average
        #         command="""
        # %s/bin/avgstack << EOF
        # %s.mrc
        # %s_hpr.avg
        # /
        # EOF
        # """ % ( get_imod_path(), name, name )
        #         logger.info(command)
        #         [output,error] = subprocess.Popen( command, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE ).communicate()

        input_fname = f"{name}.tif"
        output_fname = f"{name}_hpr.avg"
        start_end_section = "/"
        output, error = avgstack(input_fname, output_fname, start_end_section)

        # Hot-pixel detection using IMOD's ccderaser
        command = "{0}/bin/ccderaser -input {1}_hpr.avg -output {1}_hpr.avg~ -find -points {2} -scan 4.50 -xyscan 128 -edge 64 && mv {1}_hpr.avg~ {1}_hpr.avg".format(
            get_imod_path(), name, model
        )
        local_run.run_shell_command(command)

    # correct stack in-place
    [output, error] = local_run.run_shell_command(
        "{0}/bin/imodinfo -a {1} | grep objects!".format(get_imod_path(), model)
    )

    if len(output) > 0:
        logger.info(output)
        logger.info("No hot pixels found.")
    else:
        command = "{0}/bin/ccderaser -input {1}.tif -output {1}.tif~ -model {2} -allsec / && mv {1}.tif~ {1}.tif".format(
            get_imod_path(), name, model
        )
        local_run.run_shell_command(command)
        # remove backup file
        try:
            os.remove(name + ".mrc~")
        except:
            pass
        if "ERROR" in output:
            raise Exception(output)


def apply_alignment_to_frames(frame_name):
    # TODO: Why are we using linear interpolation and not using gain correction?
    fill_option = f"-fill {get_image_mean(frame_name + '.tif')}"
    com = "{0}/bin/newstack -quiet -input {1}.tif -output {1}.mrc {2} -xform {1}.xf -linear".format(
        get_imod_path(), frame_name, fill_option
    )
    local_run.run_shell_command(com, log_level=logging.TRACE)

    # remove xrays from movie frames
    preprocess.remove_xrays_from_movie_file(frame_name)

    input_fname = f"{frame_name}.mrc"
    output_fname = f"{frame_name}_avg.mrc"
    start_end_section = "/"

    output, error = avgstack(input_fname, output_fname, start_end_section)
    logger.info(output)


def preprocess_and_alignment_of_frames(
    frame_name, parameters, current_path, working_path, binning, gain_reference_file,
):

    # read tif files, gain correct, convert to mrc
    x, y, z = imageio.readMoviefileandsave(
        frame_name + ".tif", parameters, binning, gain_reference_file
    )

    if not any(
        x in parameters["movie_ali"]
        for x in ("tiltxcorr_average", "unblur", "skip", "relion")
    ):
        align.align_stack(
            frame_name, parameters,
        )
    else:
        align.align_stack_super(
            frame_name, parameters, current_path, working_path, parameters["movie_ali"],
        )

def frames_from_pattern(filename,name,pattern):
    """Generate list of frames from movie pattern

    Args:
        filename (str): absolute path to data
        name (str): tilt-series name
        pattern (str): movie-pattern

    Returns:
        _type_: _description_
    """
    _, file_format = os.path.splitext(pattern)
    regex = movie2regex(pattern,name)
    r = re.compile(regex)

    labels = ["TILTSERIES", "SCANORD", "ANGLE"]
    labels = [l for l in labels if pattern.find(l) >= 0]
    labels.sort(key=lambda x: int(pattern.find(x)))
    detected_movies = [f for f in sorted(os.listdir(Path(filename).parents[0])) if r.match(f)]

    return detected_movies

def need_recalculation_for_sessions(name,parameters):
    """Figure out if we need to recalculate virions on sessions side. This side does not use the _force parameters so we need a dedicated method to figure out if recalculations are needed.

    Args:
        name (str): tilt-series name
        parameters (dict): pyp parameters

    Returns:
        boolean: true if re-calculation is needed
    """
    from pyp.inout.metadata import pyp_metadata
    from pyp.streampyp.web import Web
    pklname = os.path.join(name + ".pkl")
    if os.path.exists(pklname) and parameters["micromon_block"] == "" and Web.exists:
        metadata = pyp_metadata.LocalMetadata(pklname, is_spr=False).data
        if ( parameters.get("tomo_vir_method") != "none" and "vir" not in metadata ) or ( parameters.get("tomo_vir_detect_method") != "none" and "box" not in metadata ):
            parameters["detect_force"] = True
    return parameters["detect_force"]

def read_tilt_series(
    filename, parameters, metadata, current_path=Path.cwd(), working_path=Path.cwd(), project_path=""
):

    binning = int(parameters["data_bin"])
    aligned_tilts = []

    data_path = Path(project_params.resolve_data_path(parameters["data_path"])).parent
    project_raw_path = Path(filename).parent

    name = Path(filename).stem.split('*')[0]
    # Keep a caller-forced no-frames read (combined stack already exists). The
    # overlay still supplies this series' pattern and EER settings.
    caller_forced_no_frames = parameters.get("movie_no_frames") is True
    project_params.apply_movie_parameters_for_series(
        name, parameters, project_dir=current_path,
    )
    if caller_forced_no_frames:
        parameters["movie_no_frames"] = True
    mdoc_pattern = "*.mdoc"

    mdocs = []
    mdoc_path_parts = resolve_path_list(parameters.get("data_path_mdoc") or "")
    if mdoc_path_parts:
        mdoc_pattern = Path(resolve_path(mdoc_path_parts[0])).name
        mdocs = [
            p for p in glob_data_path_mdoc(parameters["data_path_mdoc"])
            if Path(p).name.startswith(name+'_')
        ]

    if len(mdocs) == 0:
        # get the mdoc files from the path of raw data if it couldn't find them in mdoc path
        mdocs = list(data_path.glob(mdoc_pattern))
        mdocs = [str(file) for file in mdocs if str(file.name).startswith(name+'_')]

    if len(mdocs) == 0:
        # fallback to using single mdoc file with info about all tilts
        for part in mdoc_path_parts:
            mdocs = [
                p for p in glob_data_path_mdoc(part)
                if Path(p).stem == name
            ]
            if len(mdocs) > 0:
                break

    if len(mdocs) == 0:
        # SerialEM names the mdoc after the stack (<series>.mrc.mdoc); the list of
        # tilt-series is built from that double stem, so accept it here as well
        for part in mdoc_path_parts:
            mdocs = [
                p for p in glob_data_path_mdoc(part)
                if mdoc_series_name_from_path(p) == name
            ]
            if len(mdocs) > 0:
                break

    if os.path.isfile(filename + ".tbz"):
        if int(parameters["slurm_tasks"]) > 0:
            command = "pbzip2 -dc -p{0} {1}.tbz | tar xv".format(
                parameters["slurm_tasks"], filename
            )
        else:
            command = (
                "tar xvf " + filename + ".tbz --use-compress-prog=pbzip2".format(name)
            )
        local_run.run_shell_command(command)
    elif os.path.isfile(filename + ".tgz"):
        command = "tar xvfz " + filename + ".tgz".format(name)
        local_run.run_shell_command(command)
    elif not parameters["movie_no_frames"]:
        arguments = []
        if parameters["movie_source"] == "mdoc":
            tilts = frames_from_mdoc(mdocs, parameters)
            project_dir = Path(project_path) if project_path else Path(current_path)
            # Prefer mdoc double-stem for one-per-series; fall back to tilt-series name
            if len(mdocs) == 1:
                series_name = mdoc_series_name_from_path(mdocs[0])
            else:
                series_name = name
            search_dirs = [
                project_raw_path,
                project_dir / "raw",
                data_path,
            ]
            for tilt_image in tilts:
                tilt_image_filename = tilt_image[0]
                source = resolve_mdoc_frame_path(
                    tilt_image_filename,
                    *search_dirs,
                    series_name=series_name,
                    parameters=parameters,
                )
                if source is not None:
                    # Copy as the mdoc SubFramePath basename. Later need_mrc_retrieval
                    # re-parses the mdoc and opens those names (get_image_dimensions /
                    # frame_list.txt); keeping the on-disk name as source.name left
                    # only 1_ts11_000.tif while IMOD looked for ts11_000.tif.
                    # Exception: when the movie only matched after dropping SerialEM's
                    # [angle] brackets, keep the bracket-free on-disk name (brackets are
                    # glob metacharacters); the later lookup resolves that variant too.
                    tilt_basename = Path(str(tilt_image_filename).replace("\\", "/")).name
                    if source.name in mdoc_frame_name_variants(tilt_basename)[1:]:
                        arguments.append((str(source), source.name))
                    else:
                        arguments.append((str(source), tilt_image_filename))
                else:
                    raise Exception(
                        f"{tilt_image_filename} indicated inside {name}.mdoc is not found in "
                        f"{project_raw_path} or {project_dir / 'raw'} or {data_path}"
                        + (
                            f" (also tried mdoc-prefixed names for series {series_name})"
                            if as_bool(parameters.get("movie_mdoc_prefix"))
                            else ""
                        )
                    )
        else:
            options = [parameters["movie_pattern"]]
            if parameters.get("stream_compress"):
                options.append(parameters["movie_pattern"].replace(Path(parameters["movie_pattern"]).suffix,"."+parameters["stream_compress"]))
            for pattern in options:
                detected_movies = frames_from_pattern(filename=filename,name=name,pattern=pattern)
                if len(detected_movies) > 0:
                    break
            for i in detected_movies:
                arguments.append((os.path.join(Path(filename).parents[0], i),"."))
        if len(arguments) > 0:
            mpi.submit_function_to_workers(shutil.copy2,arguments)
    elif os.path.exists(filename + ".mrc"):
        try:
            shutil.copy2(filename + ".mrc", ".")
        except:
            # ignore if file already exists
            pass
    elif os.path.exists(filename + ".mrcs"):
        try:
            shutil.copy2(filename + ".mrcs", Path(filename).stem+".mrc")
        except:
            # ignore if file already exists
            pass
    elif os.path.exists(filename + ".st"):
        try:
            shutil.copy2(filename + ".st", Path(filename).name + ".mrc")
        except:
            # ignore if file already exists
            pass
    elif os.path.exists(filename + ".tif") or os.path.exists(filename + ".tif.mdoc") or os.path.exists(filename + ".tiff") or os.path.exists(filename + ".tiff.mdoc"):
        for i in glob_name(filename, ".tif") + glob_name(filename, ".tif.mdoc") + glob_name(filename, ".tiff") + glob_name(filename, ".tiff.mdoc"):
            try:
                shutil.copy2(i, ".")
            except:
                # ignore if file already exists
                pass

    source = os.path.split(os.path.realpath(filename))[0]
    gain_pattern_fc3 = "{0}/*CountRef*".format("/".join(source.split("/")))
    if len(glob.glob(gain_pattern_fc3)) > 0:
        com = "cp {0} .".format(gain_pattern_fc3)
        local_run.run_shell_command(com)

    drift_metadata = {}

    from pyp.detect import tomo_subvolume_extract_is_required, tomo_vir_is_required, tomo_virions_need_tiltseries

    # virions are reconstructed from the full aligned tilt-series; nothing else they need reads it
    # (eg, the picking block's "virions" method picks them in the tomogram)
    virions_need_tiltseries = tomo_virions_need_tiltseries(parameters, name)

    need_mrc_retrieval = ( not project_params.tiltseries_align_is_done(metadata)
        or not merge.tomo_is_done(name, os.path.join(project_path, "mrc"))
        # half tomograms still to build are made from the tilt-series stack (or need its size)
        or merge.half_tomograms_missing(name, parameters, project_path)
        or ( parameters["tomo_vir_method"] != "none" and parameters["detect_force"] and virions_need_tiltseries )
        or ( parameters["tomo_vir_force"] and virions_need_tiltseries )
        or parameters["tomo_rec_force"]
        # if we are in sessions, with classification enabled, and no extracted particles exist
        or ( parameters.get("micromon_block") == "" and parameters.get("class2d_enable") and not os.path.exists(os.path.join(project_path,"sva",f"{name}_stack.mrc")) )
        or tomo_subvolume_extract_is_required(parameters)
        or ( tomo_vir_is_required(parameters) and virions_need_tiltseries )
        # WarpTools tomograms for template matching are built from pyp's motion-corrected tilt stack
        or ( parameters.get("micromon_block") == "tomo-picking" and parameters.get("tomo_pick_method") == "warp"
             and parameters.get("tomo_pick_warp_reconstruct") )
        or not ctf_mod.is_done(metadata,parameters, name=name, project_dir=project_path) )

    if not need_mrc_retrieval:
    
        # read in the following parameters: x, y, pixel_size, voltage, mag, tilt_axis, drift_metadata
        
        tilts = np.loadtxt("{0}.tlt".format(name))
        sorted_tilts = sorted(tilts)
        z = len(sorted_tilts)
        drift_metadata["tilts"] = [tilt for tilt in sorted_tilts]

        x, y = metadata['global_ctf'].to_numpy().astype('int')[6:8,0]
        # undo swapping of image dimensions depending on tilt-series geometry
        tilt_axis_angle = get_tilt_axis_angle(name)
        if tilt_axis_angle % 180 > 45 and tilt_axis_angle % 180 < 135 and not parameters.get("tomo_ali_square") and x != y:
            x, y = y, x
            logger.info(f"Undo swapping of image dimensions based on tilt-axis orientation")

        pixel_size = parameters["scope_pixel"]
        voltage = parameters["scope_voltage"]
        mag = parameters["scope_mag"]
        tilt_axis = parameters["scope_tilt_axis"]
        
    elif parameters["movie_no_frames"]:

        if os.path.isfile(name + ".dm4"):

            # raise flag for dm4 format
            open("isdm4", "a").close()

            # command = 'dm2mrc {0}.dm4 {0}.mrc'.format(name)
            # print command
            # commands.getoutput( command )

            # [ shared_image, image ] = readDMfile( '{0}.dm4'.format(name) )
            # mrc.write( image, '{0}.mrc'.format(name) )

            # extract tilt-angles
            with open("{0}.dm4".format(name), "rb") as f:
                dm = dm4.DigitalMicrographReader(f)
                [pixel_size, voltage, mag] = dm.get_info()
                [x, y, z, offset, dt] = dm.get_image_info()
                tilt_angles = dm.get_tilt_angles()

                # determine correct tilt-axis from header information
                tilt_axis = dm.get_tilt_axis_rotation()

            if not os.path.isfile("{0}.rawtlt".format(name)):
                # write to .rawtlt
                with open("{0}.rawtlt".format(name), "w") as f:
                    for item in tilt_angles:
                        f.write("%s\n" % item)

            dims = imageio.readDMfileandsave("{0}.dm4".format(name))

            # read and align intermediate frames
            if os.path.exists(filename + "_frames.tbz"):

                logger.info("Processing movie frames")

                # decompress frames
                if int(parameters["slurm_tasks"]) > 0:
                    command = "pbzip2 -dc -p{0} {1}_frames.tbz | tar xv".format(
                        parameters["slurm_tasks"], filename
                    )
                else:
                    command = (
                        "tar xvf "
                        + filename
                        + "_frames.tbz --use-compress-prog=pbzip2".format(name)
                    )
                local_run.run_shell_command(command)

                shifts = np.zeros([dims[-1]])

                # parallelize frame alignment
                if int(parameters["slurm_tasks"]) == 0:
                    pool = multiprocessing.Pool()
                else:
                    pool = multiprocessing.Pool(parameters["slurm_tasks"])

                # align frames in each tilt
                for tilt in range(dims[-1]):
                    logger.info("Aligning frames for tilt %f" % tilt_angles[tilt])
                    frame_name = name + "_%04d" % tilt
                    d = imageio.readDMfileandsave(frame_name + ".dm4")
                    if not os.path.exists(frame_name + ".xf"):
                        pool.apply_async(align.align_stack, args=(frame_name, parameters))
                        # aligned_tilt = align.align_stack( frame_name, parameters )
                    else:
                        fill_option = f"-fill {get_image_mean(frame_name+'.mrc')}"
                        com = "{0}/bin/newstack -quiet -input {1}.mrc -output {1}.ali {2} -xform {1}.xf -linear".format(
                            get_imod_path(), frame_name, fill_option
                        )
                        local_run.run_shell_command(com)

                        #                     command="""
                        # %s/bin/avgstack << EOF
                        # %s.ali
                        # %s.avg
                        # /
                        # EOF
                        # """  % ( get_imod_path(), frame_name, frame_name )
                        #                     logger.info(command)
                        #                     [ output, error ] = subprocess.Popen( command, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).communicate()
                        input_fname = f"{name}.ali"
                        output_fname = f"{name}.avg"
                        start_end_section = "/"

                        output, error = avgstack(
                            input_fname, output_fname, start_end_section
                        )
                        logger.info(output)

                pool.close()
                pool.join()

                for tilt in range(dims[-1]):
                    frame_name = name + "_%04d" % tilt
                    s = np.loadtxt(frame_name + ".xf", dtype=float)[:, -2:]
                    shifts[tilt] = np.hypot(s[:, 0], s[:, 1]).sum()

                # compose drift-corrected tilt-series
                command = "{0}/bin/newstack -quiet {1}_????.avg {1}.mrc".format(
                    get_imod_path(), name
                )
                local_run.run_shell_command(command)

                # plot shifts as function of tilt angle
                import matplotlib.pyplot as plt

                fig, ax = plt.subplots(figsize=(2.56, 2.56), dpi=100)
                # ax.plot( tilt_angles, shifts, 'r.-')
                ax.bar(tilt_angles, shifts, 0.1, label="Average drift")
                plt.savefig("{}_frames_xf.png".format(name))
                plt.close()

        elif os.path.isfile(name + ".mrc"):

            # .rawtlt and .order should be moved to the local scratch at this point.
            # A .rawtlt beside the stack takes precedence; without one, read the
            # angles (and the order) from the tilt-series mdoc.
            if not Path(f"{name}.rawtlt").exists() or not Path(f"{name}.order").exists():
                stack_mdocs = mdocs or [
                    str(p) for p in dict.fromkeys([
                        Path(filename + ".mrc.mdoc"),
                        Path(filename + ".mdoc"),
                        data_path / f"{name}.mrc.mdoc",
                        data_path / f"{name}.mdoc",
                    ]) if p.is_file()
                ]
                if not Path(f"{name}.rawtlt").exists():
                    if not stack_mdocs:
                        raise Exception(
                            f"{name}.rawtlt file does not exist. Either put a {name}.rawtlt file with the initial tilt angles (one per section) next to the tilt-series stack, or give the location of the tilt-series mdoc files (Location of mdoc files) so the angles are read from them."
                        )
                    _, _, z = get_image_dimensions(name + ".mrc")
                    angles, order, how, matched = stack_tilts_from_mdoc(
                        stack_mdocs, z, stack_header_tilt_angles(name + ".mrc")
                    )
                    np.savetxt(f"{name}.rawtlt", angles, fmt="%.2f")
                    (logger.info if matched else logger.warning)(f"No {name}.rawtlt: tilt angles read from {', '.join(Path(f).name for f in stack_mdocs)} ({how})")
                    if not Path(f"{name}.order").exists():
                        np.savetxt(f"{name}.order", order, fmt="%d")
                elif stack_mdocs:
                    # .rawtlt given but no .order: take the order from the mdoc only
                    # when its angles line up with the .rawtlt sections
                    rawtlt = list(np.loadtxt(f"{name}.rawtlt", ndmin=1))
                    try:
                        _, order, _, matched = stack_tilts_from_mdoc(stack_mdocs, len(rawtlt), rawtlt)
                    except ValueError:
                        matched = False
                    if matched:
                        np.savetxt(f"{name}.order", order, fmt="%d")
                        logger.info(f"No {name}.order: acquisition order read from {', '.join(Path(f).name for f in stack_mdocs)}")
            assert Path(f"{name}.order").exists(), f"{name}.order file does not exist. Please provide .order file containing the acquisition order."

            tilts = np.loadtxt("{0}.rawtlt".format(name))
            order = np.loadtxt("{0}.order".format(name))
            sorted_tilts = sorted(tilts)
            drift_metadata["tilts"] = [tilt for tilt in sorted_tilts]
            sorted_tilts = [("dummpy", tilt) for tilt in sorted_tilts]

            shifts = {}
            for i in range(tilts.size):
                shifts[i] = np.zeros([1, 2])

            x, y, z = get_image_dimensions(name + ".mrc")

            # sanity check if number of tilts derived from .rawtlt is correct
            assert (z == len(sorted_tilts)), f"{z} tilts in {name+'.mrc'} != {len(sorted_tilts)} from .rawtlt"
            assert (z == len(order)), f"{z} tilts in {name+'.mrc'} != {len(order)} from .order"

            pixel_size = parameters["scope_pixel"]
            voltage = parameters["scope_voltage"]
            mag = parameters["scope_mag"]
            tilt_axis = parameters["scope_tilt_axis"]

            if "extract_fmt" in parameters.keys() and "frealign" not in parameters["extract_fmt"]:
                command = "{0}/bin/newstack -quiet {1}.mrc {1}.mrc~ -mode 1 -multadd 1,32768 && mv {1}.mrc~ {1}.mrc".format(
                    get_imod_path(), name
                )
                command = "{0}/bin/newstack -quiet {1}.mrc {1}.mrc~ -scale 0,32767 -mode 1 && mv {1}.mrc~ {1}.mrc".format(
                    get_imod_path(), name
                )
                local_run.run_shell_command(command)
            elif parameters.get("movie_depth") and os.path.exists(name + ".mrc") and get_image_mode(name + ".mrc") != 2 and not ( parameters.get("micromon_block") == "tomo-picking" and parameters.get("tomo_pick_method") != "virions" ) and parameters.get("micromon_block") not in ( "tomo-particles-eval", "tomo-picking-open", "tomo-picking-closed"):
                logger.info("Converting micrograph/tilt-series to 32-bits")
                command = "{0}/bin/newstack -quiet {1}.mrc {1}.mrc~ -mode 2 && mv {1}.mrc~ {1}.mrc".format(
                    get_imod_path(), name
                )
                local_run.run_shell_command(command)

            # read image dimensions
            [micrographinfo, _] = local_run.run_shell_command(
                "{0}/bin/header -size '{1}.mrc'".format(get_imod_path(), name), log_level=logging.NOTSET
            )
            x, y, z = list(map(int, micrographinfo.split()))

            # separate tilted images for later per-tilt ctf estimation. 
            # UPDATE: only do this if we need to estimate the CTF
            if ctf_mod.is_required_3d(parameters) and not ctf_mod.is_done(metadata,parameters, name=name, project_dir=current_path):
                commands = []
                for idx in range(z):
                    command = "{0}/bin/newstack -quiet -secs {1} {2}.mrc {2}_{1:04d}.mrc".format(
                        get_imod_path(), idx, name, 
                    )
                    commands.append(command)

                mpi.submit_jobs_to_workers(commands)

            docfile = filename + ".mrc.mdoc"
            if os.path.isfile(docfile):
                shutil.copy2(docfile, ".")

            # f = open("{0}.mrc".format(name), "rb")
            # headerbytes = f.read(1024)
            # headerdict = mrc.parseHeader(headerbytes)
            # x, y, z = headerdict["nx"], headerdict["ny"], headerdict["nz"]

            # pixel_size, voltage, mag, defocus, tilt_axis = imageio.readMRCheader(name + ".mrc")

        else:
            logger.error("Cannot read %s" % filename)

    elif len(parameters["movie_pattern"]) > 0 or len(mdocs) == 1:
        # use either movie pattern OR mdoc file to find corresponding tilted images 

        pattern = parameters["movie_pattern"]
        metadata_from_mdoc = parameters["movie_source"] == "mdoc"

        order_from_file = []
        tilt_angles_from_file = []

        if len(mdocs) == 0 or not metadata_from_mdoc:
            if "SCANORD" not in pattern:
                try:
                    order_from_file = [ _.strip() for _ in open(f"{name}.order", "r").readlines() ]
                except:
                    logger.warning(f"Cannot detect scanning order from filename and .order")
            if "ANGLE" not in pattern:
                try:
                    tilt_angles_from_file = [ _.strip() for _ in open(f"{name}.rawtlt", "r").readlines() ]
                except:
                    logger.warning(f"Cannot detect tilt angles from filename and .rawtlt")

            options = [parameters["movie_pattern"]]
            if parameters.get("stream_compress"):
                options.append(parameters["movie_pattern"].replace(Path(parameters["movie_pattern"]).suffix,"."+parameters["stream_compress"]))           
            for pattern in options:
                root_pattern, file_format = os.path.splitext(pattern)
                regex = movie2regex(pattern, name)
                r = re.compile(regex)
                r_mdoc = re.compile(regex.replace(file_format, ".mdoc"))

                # raise flag for tif format
                if parameters["movie_pattern"].endswith(".tif"):
                    open("istif", "a").close()

                # put all the tif files in a list and initialize their angles, scanord as zero
                labels = ["TILTSERIES", "SCANORD", "ANGLE"]
                labels = [l for l in labels if pattern.find(l) >= 0]
                labels.sort(key=lambda x: int(pattern.find(x)))
                detected_movies = [r.match(f) for f in sorted(os.listdir(".")) if r.match(f)]
                if len(detected_movies) > 0:
                    break

            if "SCANORD" not in pattern:
                assert (len(detected_movies) == len(order_from_file)), f"{len(detected_movies)} tilts matching {parameters['movie_pattern']} != {len(order_from_file)} from .order"
            if "ANGLE" not in pattern:
                assert (len(detected_movies) == len(tilt_angles_from_file)), f"{len(detected_movies)} tilts matching {parameters['movie_pattern']} != {len(tilt_angles_from_file)} from .rawtlt"

            tilts = [[f, 0, 0] for f in [r.group(0) for r in detected_movies]]
            if not len(tilts) > 0:
                hint = (
                    f"\nNo mdoc file matching tilt-series {name} was found in {parameters.get('data_path_mdoc')}"
                    if metadata_from_mdoc and len(mdocs) == 0
                    else ""
                )
                raise Exception(
                    f"Cannot find tilted movies using movie_pattern {parameters['movie_pattern']}{hint}\nAvailable files: {sorted(os.listdir('.'))}"
                )

            index = 0

            dims = get_image_dimensions(tilts[0][0])

            for r, t in zip(detected_movies, tilts):

                # 1. try to extract tilt angles and scanning order from the filename
                # 2. if they do not exist, get from the user-provided files (.order, .rawtlt) 
                # 3. if user does not provide .rawtlt, extract tilt angles from header
                try:
                    pos_tiltangle = labels.index("ANGLE") + 1
                    t[1] = float(r.group(pos_tiltangle))
                except ValueError:
                    if len(tilt_angles_from_file) > 0: 
                        t[1] = float(tilt_angles_from_file[index])
                    elif t[0].endswith(".dm4"):
                        dm = dm4.DigitalMicrographReader(t[0])
                        t[1] = float(dm.get_tilt_angles())

                        command = f"{get_imod_path()}/bin/dm2mrc {t[0]} {t[0].replace('.dm4', '.mrc')}"
                        local_run.run_shell_command(command)
                        t[0] = t[0].replace('.dm4', '.mrc')
                        file_format = ".mrc"
                    else:
                        raise Exception(f"Please at least provide a .rawtlt file for initial tilt angles")
                try:
                    pos_scanord = labels.index("SCANORD") + 1
                    t[2] = int(r.group(pos_scanord))
                except ValueError:
                    if len(order_from_file) > 0:
                        t[2] = int(float(order_from_file[index]))
                    else:
                        raise Exception(f"Please at least provide a .order file for scanning order")

                index += 1
        else:
            assert len(mdocs) > 0, f"Do not detect any mdoc files, please put mdoc files with movie frames"
            # use mdoc file to get corresponding tilted images
            tilts = frames_from_mdoc(mdocs, parameters,first=False)
            if len(mdocs) == 1:
                series_name = mdoc_series_name_from_path(mdocs[0])
            else:
                series_name = name
            for tilt_image in tilts:
                resolved = resolve_mdoc_frame_path(
                    tilt_image[0],
                    Path("."),
                    series_name=series_name,
                    parameters=parameters,
                )
                if resolved is not None:
                    tilt_image[0] = resolved.name
            file_format = Path(tilts[0][0]).suffix

            dims = get_image_dimensions(tilts[0][0])

        pixel_size = parameters["scope_pixel"]
        voltage = parameters["scope_voltage"]
        mag = parameters["scope_mag"]
        tilt_axis = parameters["scope_tilt_axis"]

        # sort the list based on tilt angle
        sorted_tilts = sorted(tilts, key=lambda x: x[1])

        # write a file that contains frame filenames (sorted by tilt angle)
        with open("frame_list.txt", "w") as f:
            f.write("\n".join([f[0] for f in sorted_tilts]))

        # check if 0 is in the scanorder list
        if 0 not in [item[2] for item in sorted_tilts]:
            for item in sorted_tilts:
                item[2] -= 1

        if not os.path.isfile("{0}.rawtlt".format(name)):
            # write to .rawtlt
            with open("{0}.rawtlt".format(name), "w") as f:
                for item in sorted_tilts:
                    f.write(f"{item[1]}" + "\n")

        if not os.path.isfile("{0}.order".format(name)):
            # write to .order
            with open("{0}.order".format(name), "w") as f:
                for item in sorted_tilts:
                    f.write(f"{item[2]}" + "\n")

        # always assume frames
        if not os.path.isfile(name + ".mrc"):

            # parallelize frame alignment
            arguments = []

            # generate gain reference
            project_dir = str(current_path)
            source_file = project_params.resolve_tilt_series_source_path(
                name, project_dir, [tilt[0] for tilt in sorted_tilts],
            )
            gain_reference, gain_reference_file = get_gain_reference(
                parameters, dims[0], dims[1],
                micrograph=name, project_dir=project_dir, source_file=source_file,
            )

            # use local copy of gain reference and reset transformations since they were already applied
            if gain_reference_file:
                parameters["gain_reference"] = Path(os.getcwd()) / gain_reference_file
                parameters["gain_rotation"] = 0
                parameters["gain_flipv"] = False
                parameters["gain_fliph"] = False

            # compose drift-corrected tilt-series
            aligned_tilts = [sorted_tilt[0].replace(file_format, ".avg") for sorted_tilt in sorted_tilts]
            aligned_tilts_str = " ".join(aligned_tilts)

            # calculate aligned frame averages if alignments are already available
            # and were computed for this EER grouping. A saved alignment from a
            # different "EER frames to average" has one row per old frame and
            # cannot be applied to the newly grouped movie.
            expected_frames = frames_after_eer_grouping(sorted_tilts[0][0], dims[2], parameters)
            alignments_match = all(
                frame_alignment_rows(Path(tilt[0]).stem + ".xf") == expected_frames
                for tilt in sorted_tilts
            )
            if not alignments_match and any(
                os.path.exists(Path(tilt[0]).stem + ".xf") for tilt in sorted_tilts
            ):
                discard_stale_frame_alignments(name, sorted_tilts, parameters, metadata, expected_frames)
            if alignments_match and not os.path.exists(f"{filename}.avg"):
                t = timer.Timer(text="Gain correction + applying frame alignment took: {}", logger=logger.info)
                t.start()
                raw_tilts = [sorted_tilt[0] for sorted_tilt in sorted_tilts]
                regenerate_average_quick(
                    filename, parameters, dims, raw_tilts,
                    make_square=False, project_dir=str(current_path),
                )
                if os.path.exists(f"{filename}.mrc"):
                    os.rename(f"{filename}.mrc", f"{filename}.avg")
                t.stop()
            else:
                # align frames in each tilt
                isfirst = True
                t = timer.Timer(text="Gain correction + frame alignment took: {}", logger=logger.info)
                t.start()
                logger.info(f"Processing movie frames using: {parameters['movie_ali']}")
                if cuda_info.is_gpu_available() and 'motioncor' in parameters["movie_ali"] and parameters.get("movie_motioncor_batch", True):
                    # all the tilts in a single MotionCor3 run
                    align.align_tilt_movies_motioncor3(
                        parameters, [tilt[0].replace(file_format, "") for tilt in sorted_tilts], file_format
                    )
                elif cuda_info.is_gpu_available() and 'motioncor' in parameters["movie_ali"]:
                    with tqdm(desc="Progress", total=len(sorted_tilts), file=TQDMLogger()) as pbar:
                        for tilt in sorted_tilts:
                            frame_name = tilt[0].replace(file_format, "")
                            align.align_movie_frames( parameters, frame_name, file_format, isfirst)
                            pbar.update(1)
                else:
                    # submit jobs to workers
                    for tilt in sorted_tilts:
                        frame_name = tilt[0].replace(file_format, "")

                        arguments.append(
                            (
                                parameters,
                                frame_name,
                                file_format,
                                isfirst
                            )
                        )
                        isfirst = False

                    mpi.submit_function_to_workers(
                        align.align_movie_frames, arguments
                    )
                t.stop()

                t = timer.Timer(text="Combine into one tilt-series took: {}", logger=logger.info)
                t.start()
                command = "{0}/bin/newstack -quiet {2} {1}.mrc".format(
                    get_imod_path(), name, aligned_tilts_str
                )

                # suppress long log
                local_run.run_shell_command(command, log_level=logging.TRACE)
                t.stop()

            # for per-tilt ctf estimation
            [os.rename(average, "%s_%04d.mrc"%(name, idx)) for idx, average in enumerate(aligned_tilts)]
            aligned_tilts = ["%s_%04d.mrc"%(name, idx) for idx, average in enumerate(aligned_tilts)]

        shifts = {}
        shiftsmag = np.zeros([len(sorted_tilts)])

        for idx, tilt in enumerate(sorted_tilts):
            frame_name = tilt[0].replace(file_format, "")
            s = np.loadtxt(glob_name(frame_name, "*.xf")[0], dtype=float, ndmin=2)[:, -2:]
            shifts[idx] = np.array( s[:, :2] )
            shiftsmag[idx] = np.hypot(s[:, 0], s[:, 1]).sum()

        # read image dimensions
        [micrographinfo, error] = local_run.run_shell_command(
            "{0}/bin/header -size '{1}.mrc'".format(get_imod_path(), name), log_level=logging.NOTSET
        )
        x, y, z = list(map(int, micrographinfo.split()))
        drift_metadata["tilts"] = [tilt[1] for tilt in sorted_tilts]

    else:
        logger.error("Cannot read %s" % filename)

    if metadata and metadata.get("drift"):
        drift_metadata["drift"] = {}
        if metadata.get("drift"):
            for i in metadata["drift"]:
                drift_metadata["drift"][i] = metadata["drift"][i].to_numpy()[:,-2:]
        elif metadata.get("web") and metadata.get("web").get("drift"):
            for i in metadata.get("web")["drift"]:
                drift_metadata["drift"][i] = metadata.get("web")["drift"][i]
    elif 'shifts' in locals():
        drift_metadata["drift"] = shifts
    else:
        drift_metadata["drift"] = {}

    if "eer" in parameters["data_path"] and parameters["movie_eer_reduce"] > 1:
        upsample = parameters["movie_eer_reduce"]
        logger.info("Aligned image pixel size upsampling to " + str(pixel_size / upsample))
        pixel_size /= upsample

    logger.info(
        "Original tilt-series dimensions = [ %s, %s, %s ]" % (x,y,z)
    )

    if parameters["tomo_ali_format"]:
        squarex = math.ceil(x / 512.0) * 512
        squarey = math.ceil(y / 512.0) * 512
    else:
        squarex = x
        squarey = y

    square = max(squarex, squarey)

    parameters["detect_force"] = need_recalculation_for_sessions(name=name,parameters=parameters)

    # only need squared tilt-series when: 
    # 1. tiltseries alignment is not done yet
    # 2. squared aligned tiltseries needs to be generated (for producing downsampled tomogram or subvolume/virion extraction)
    if need_mrc_retrieval and os.path.exists(f"{name}.mrc"):

        imageio.tiltseries_to_squares(name, parameters, aligned_tilts, z, square, binning=1)

    if parameters["tomo_ali_square"]:
        x, y = square, square

        logger.info(
            "Transformed tilt-series dimensions = [ %s, %s, %s ]" % (x,y,z)
        )

    pixel_size *= binning

    # invert contrast if needed
    if parameters["data_invert"]:
        preprocess.invert_contrast(name)

    return [x, y, pixel_size, voltage, mag, tilt_axis, drift_metadata]


def resample_and_resize(input, output, scale, size):
    """Change pixel size and crop 3D volume.

    Parameters
    ----------
    input_filename : str
        Input mrc file
    output_filename : str
        Output mrc file
    scale : float
        Scaling factor
    size : int
        Size to crop volume
    """
    input_size = int(mrc.readHeaderFromFile(input)["nz"])
    scale = input_size * scale

    tmp_filename = input + "~"

    # first resample
    print(cistem_rescale(input, tmp_filename, scale)[0])

    if size != scale:
        # resize the putput
        print(cistem_resize(tmp_filename, output, size)[0])

        try:
            os.remove(tmp_filename)
        except:
            pass
    else:
        shutil.move(tmp_filename, output)


def resize_initial_model(mparameters, initial_model, frealign_initial_model):

    actual_pixel = (
        float(mparameters["scope_pixel"])
        * float(mparameters["data_bin"])
        * float(mparameters["extract_bin"])
    )
    model_box_size = int(mrc.readHeaderFromFile(initial_model)["nx"])
    model_pixel_size = float(mrc.readHeaderFromFile(initial_model)["xlen"]) / float(
        model_box_size
    )

    scaling = model_pixel_size / actual_pixel

    if (
        scaling < 0.99
        or scaling > 1.01
        or int(mparameters["extract_box"]) != model_box_size
    ):
        # lowpass filter volume to new Nyquist frequency before downsampling
        if scaling < 1:
            new_nyquist_frequency = 2.0*model_pixel_size/scaling
            logger.info(f"Lowpass filtering {initial_model} to {new_nyquist_frequency:.2f} A before resampling")
            command = f"{get_imod_path()}/bin/mtffilter -3dfilter -units 4 -lowpass {new_nyquist_frequency},100 '{initial_model}' {frealign_initial_model}~"
            local_run.run_shell_command(command)
            source = f"{frealign_initial_model}~"
        else:
            source = initial_model

        logger.info(f"Rescaling reference {frealign_initial_model} {1/scaling:.2f}x to {actual_pixel:.2f} A/pix")
        # IMPORTANT: matchvol does not change the pixel size in the header, so we need to use
        # alterheader to set it to the correct value.
        command = "{0}/bin/matchvol -size {1},{1},{1} -3dxform {3},0,0,0,0,{3},0,0,0,0,{3},0 '{4}' '{2}' && printf 'DEL\\n{5},{5},{5}\\nDONE\\n' | {0}/bin/alterheader '{2}' && rm -f '{2}~'".format(
            get_imod_path(), int(mparameters["extract_box"]), frealign_initial_model, scaling, source, actual_pixel,
        )
        local_run.run_shell_command(command)

    elif not initial_model == frealign_initial_model:
        shutil.copy2(initial_model, frealign_initial_model)



# (specified, mdoc) tilt-axis pairs already warned about in this process
_reported_tilt_axis_mismatches = set()


def frames_from_mdoc(mdoc_files: list, parameters: dict, first=True):
    """ Obtain filename, tilt angles, scanning order from mdoc files
       It is possible that one mdoc file per tilt-series or one mdoc file per tilted image

    Args:
        mdoc_files (list): List of mdoc files
        parameters (dict): PYP parameters

    Returns:
        list, list:
            list of detected frames where each entry is (filenames, tilt angle, order)
            dimension of images
    """
    tilt_angle = None
    frames_set = []
    # DateTime may appear before SubFramePath (HeLa mitochondria mdocs). Hold it
    # until the next frame, and drop it at each [ZValue] so a header timestamp
    # is not applied to the first tilt.
    pending_datetime = None

    DATETIMES = ["%y-%b-%d  %H:%M:%S", "%Y-%b-%d  %H:%M:%S", "%d-%b-%y  %H:%M:%S", "%d-%b-%Y  %H:%M:%S"]

    for file in mdoc_files:

        with open(file, 'r') as f:

            for line in f.readlines():
                # if line.startswith("ImageSize"):
                #     dims = list(map(int, line.split("=")[-1].strip().split()))

                if line.startswith("[ZValue"):
                    pending_datetime = None

                elif line.startswith("SubFramePath"):
                    # use the name of mdoc file as the filename of movie instead of the one in mdoc file, if there're multiple mdoc files
                    if "\\" in line:
                        frame = line.strip().split('\\')[-1] if len(mdoc_files) == 1 else str(Path(file).stem).replace(".mdoc", "")
                    else:
                        frame = line.strip().split('/')[-1] if len(mdoc_files) == 1 else str(Path(file).stem).replace(".mdoc", "")

                    # assert Path(frame).exists(), f"{frame} does not exist. Please check the filename in mdoc files is correct"
                    frames_set.append([frame, tilt_angle, pending_datetime])
                    pending_datetime = None

                elif line.startswith("TiltAngle"):
                    tilt_angle = float(line.split("=")[-1].strip())

                elif line.startswith("DateTime"):
                    time = line.split("=")[-1].strip()
                    data_output = None

                    for date_pattern in DATETIMES:
                        try:
                            data_output = datetime.datetime.strptime(time, date_pattern)
                            break
                        except ValueError:
                            continue

                    assert data_output is not None, f"{time} cannot be matched by the pattern. "
                    # SubFramePath then DateTime: fill the open frame. DateTime then
                    # SubFramePath: hold the timestamp for the next frame.
                    if frames_set and frames_set[-1][-1] is None:
                        frames_set[-1][-1] = data_output
                    else:
                        pending_datetime = data_output

                elif line.startswith("RotationAngle"):
                    axis_angle = float(line.split("=")[-1].strip())
                    if first and math.fabs(axis_angle-parameters["scope_tilt_axis"]) > 0.01:
                        # the session daemon re-reads every mdoc each pass: report each mismatch once
                        mismatch = (parameters["scope_tilt_axis"], axis_angle)
                        if mismatch not in _reported_tilt_axis_mismatches:
                            _reported_tilt_axis_mismatches.add(mismatch)
                            # SerialEM's RotationAngle uses a different reference than scope_tilt_axis, with an
                            # offset that varies (often, not always, 90 degrees), so don't suggest copying it
                            logger.warning(f"Specified tilt-axis angle {parameters['scope_tilt_axis']} differs from the RotationAngle in the mdoc file ({axis_angle}). SerialEM measures it from a different reference, so the two need not match; check that the Tilt-axis angle in the Microscope parameters is correct for this data.")
                        first = False
                    if False:
                        parameters["scope_tilt_axis"] = axis_angle

    # sort the frames by scanning orders
    frames_set = sorted(frames_set, key=lambda x: x[-1])
    order = 0
    for frame in frames_set:
        frame[-1] = order
        order += 1
    return frames_set

def eer_group_size(total_frames, requested):
    """EER fractions summed into each frame: the requested size, or the nearest factor of the movie."""
    total_frames = int(total_frames)
    requested = int(requested or 1)
    if requested < 1:
        requested = 1
    if total_frames < 1 or total_frames % requested == 0:
        return requested
    factors = [i for i in range(1, total_frames + 1) if total_frames % i == 0]
    return min(factors, key=lambda x: abs(x - requested))


def frames_after_eer_grouping(filename, total_frames, parameters):
    """Frames a movie has once EER fractions are grouped. Other movies are unchanged."""
    total_frames = int(total_frames)
    if not str(filename).lower().endswith(".eer"):
        return total_frames
    group = eer_group_size(total_frames, parameters.get("movie_eer_frames", 1))
    return total_frames // group if group else total_frames


def frame_alignment_rows(xf_path):
    """Rows in a frame-alignment file, or None when it cannot be read."""
    try:
        return int(np.loadtxt(xf_path, ndmin=2).shape[0])
    except (OSError, ValueError):
        return None


def adjust_eer_frames(total_frames, parameters):
    """Adjust the number of fractions to be divisible by the number of frames to be averaged"""
    requested = parameters["movie_eer_frames"]
    group = eer_group_size(total_frames, requested)
    if int(group) != int(requested):
        logger.warning(f"Total number of fractions in the EER movie ({total_frames}) is not divisible by the number of frames ({requested}). Using {group} frames instead.")
    return int(group)


def discard_stale_frame_alignments(name, tilts, parameters, metadata, expected_frames):
    """Drop frame alignments computed for a different EER grouping and redo the steps that used them."""
    logger.warning(
        f"Frame alignments for {name} do not match the {expected_frames} frames produced by the current EER grouping. Re-aligning."
    )
    for tilt in tilts:
        stale = Path(tilt[0]).stem + ".xf"
        if os.path.exists(stale):
            os.remove(stale)
    parameters["ctf_force"] = True
    parameters["tomo_ali_force"] = True
    parameters["tomo_rec_force"] = True
    parameters["tomo_denoise_force"] = True
    parameters["tomo_mem_force"] = True
    if isinstance(metadata, dict):
        for key in ("drift", "ali", "tlt", "ctf", "global_ctf", "ctf_tilt", "ctf_avrot", "ts_ctf_avgrot"):
            metadata.pop(key, None)

def regenerate_average_quick(
    filename, parameters, dims, frame_list, make_square=True, project_dir=None,
):
    """Generate single tilt-series file from raw frames using existing frame alignments.

       Steps executed:
       1. read raw frames
       2. apply gain reference (if applicable)
       3. apply existing frame alignments
       4. calculate frame averages (using dose weighting, if applicable)
       5. collate all tilts into a single .mrc file

    Args:
        filename (_type_): _description_
        parameters (_type_): _description_
        dims (_type_): _description_
        frame_list (_type_): _description_
    """
    binning = int(parameters["data_bin"])
    aligned_tilts = []

    name = os.path.basename(filename)
    # Merged projects keep one global movie_eer_frames (the first parent). The
    # sidecar on the import block has this series' own pattern and EER grouping.
    project_params.apply_movie_parameters_for_series(
        Path(filename).stem, parameters, project_dir=project_dir,
    )

    # generate frame averages, if needed
    if not os.path.exists( os.path.join( Path(frame_list[0]).stem + '.avg') ):

        # convert eer files to mrc using movie_eer_reduce and movie_eer_frames parameters (flipping in x is required to match unblur/motioncorr convention)
        parameters["movie_eer_frames"] = adjust_eer_frames(dims[2], parameters)
        arguments = []
        for f in frame_list:
            if f.lower().endswith(".eer"):
                # average eer frames
                command = f"{get_imod_path()}/bin/clip flipx -es {parameters['movie_eer_reduce']-1} -ez {parameters['movie_eer_frames']} {f} {Path(f).with_suffix('.mrc').name}"
                if os.path.exists(Path(f).name):
                    command += f"; rm -f {f}"
                arguments.append(command)
        if len(arguments) > 0:
            mpi.submit_jobs_to_workers(arguments)
        if frame_list[0].lower().endswith(".eer"):
            frame_list = [ Path(i).with_suffix('.mrc').name for i in frame_list ]

        # generate gain reference
        series_stem = Path(filename).stem
        source_file = project_params.resolve_tilt_series_source_path(
            series_stem, project_dir, frame_list,
        )
        _, gain_reference_file = get_gain_reference(
            parameters, dims[0], dims[1],
            micrograph=series_stem, project_dir=project_dir, source_file=source_file,
        )

        if gain_reference_file is not None:
            commands = []

            for movie in frame_list:
                com = '{0}/bin/clip multiply -m 2 {1} "{2}" {3}~; mv {3}~ {3}'.format(
                    get_imod_path(), movie, gain_reference_file, Path(movie).with_suffix(".mrc").name
                )
                commands.append(com)

            if len(commands) > 0:
                mpi.submit_jobs_to_workers(commands)

            frame_list = [ Path(i).with_suffix('.mrc').name for i in frame_list ]

        # regenerate average in each tilt
        t = timer.Timer(text="Gain correction + applying frame alignments took: {}", logger=logger.info)
        t.start()
        logger.info(f"Processing movie frames using existing alignments")
        arguments = []
        for movie in frame_list:
            m_name = Path(movie).stem
            arguments.append((movie, m_name, parameters, "imod"))
    
        if len(arguments) > 0:
            mpi.submit_function_to_workers(align.apply_alignments_and_average, arguments)

        t.stop()

    if parameters.get("data_mode") == "tomo":
        # compose drift-corrected tilt-series
        aligned_tilts = [Path(frame).stem+".avg" for frame in frame_list]
        aligned_tilts_str = " ".join(aligned_tilts)

        command = "{0}/bin/newstack -quiet {2} {1}.mrc".format(
            get_imod_path(), name, aligned_tilts_str
        )

        # suppress long log
        local_run.run_shell_command(command, log_level=logging.TRACE)

        if make_square:
            # read image dimensions
            x, y, z = get_image_dimensions(f"{name}.mrc")
            
            if parameters["tomo_ali_format"]:
                squarex = math.ceil(x / 512.0) * 512
                squarey = math.ceil(y / 512.0) * 512
            else:
                squarex = x
                squarey = y

            square = max(squarex, squarey)

            # squared tilt-series
            imageio.tiltseries_to_squares(name, parameters, aligned_tilts, z, square, binning=1)
 
    # invert contrast if needed
    if parameters["data_invert"]:
        preprocess.invert_contrast(name)


def erase_gold_beads(name, parameters, tilt_options, binning, zfact, x, y, filter_2d=False):
    """
    Erase gold beads and reconstruct tomograms

    filter_2d=True also applies the 2D filtering first, for callers whose .ali was not filtered yet.
    """

    gold_mod = f"{name}_gold.mod"

    if not os.path.exists(gold_mod) and parameters["tomo_rec_force"]:
        # create binned aligned stack, if needed
        if not os.path.exists(f'{name}_bin.ali'):
            imod_binning_option = f"-shrink {binning}" if binning > 1 else ""
            size_x = round(x / binning)
            size_x -= size_x % 2
            size_y = round(y / binning)
            size_y -= size_y % 2
            command = "{0}/bin/newstack -quiet -input {1}.ali -output {1}_bin.ali -mode 2 -origin -linear {2} -size {3},{4}".format(
                get_imod_path(), name, imod_binning_option, size_x, size_y
            )
            local_run.run_shell_command(command)

    if parameters["tomo_rec_erase_fiducials"]:

        # re-calculate reconstruction using gold-erased tilt-series
        merge.reconstruct_tomo(parameters, name, x, y, binning, zfact, tilt_options, force=True, erase_fiducials=True, filter_2d=filter_2d)