import glob
import logging
import math
import random
import os
import shutil
import pickle
import mrcfile
import shlex
import trimesh
from pathlib import Path

import numpy as np
import pandas as pd
from skimage import measure
from scipy.spatial import KDTree

from pyp import detect
from pyp.detect import joint
from pyp.analysis.geometry import calcSpikeNormXYZ, get_vir_binning_boxsize
from pyp.analysis import plot
from pyp.analysis.image import normalize_volume
from pyp.inout.image import mrc, img2webp
from pyp.inout.image.core import get_image_dimensions
from pyp.inout.metadata import pyp_metadata
from pyp.inout.utils import pyp_edit_box_files as imod
from pyp.utils import timer, symlink_force, spike_index_from_name, SPIKE_PROJ_MRC_GLOB, glob_spike_files
from pyp.streampyp.web import Web
from pyp.system import local_run, mpi, project_params
from pyp.system.logging import get_verbose_level
from pyp.system.utils import (
    get_tomo_path,
    get_imod_path,
    get_pytom_path,
    container_driver_libs_hidden,
    get_gpu_ids,
)

from pyp.system.logging import logger

def get_virion_segmentation_thresholds(seg_thresh):

    return np.array(
        [" 0.1 0.01 0.005 0.0025 0.001 0.0005 0.00025 0.0001 -0.000144325".split()]
    ).squeeze()[int(seg_thresh)]

def resize_template(mparameters, external_template, autopick_template):
    """Resize template for constrained template-search

    Args:
        mparameters (dict): pyp parameters
        external_template (str): External template file (mrc format)
        autopick_template (str): Resized template file (mrc format)
    """
    if mparameters.get("tomo_pick_method") != "pytom" and mparameters.get("micromon_block") != "tomo-picking-open":
        virion_binning, _ = get_vir_binning_boxsize(mparameters["tomo_vir_rad"], mparameters["scope_pixel"])
    else:
        virion_binning = mparameters["tomo_rec_binning"]
    
    actual_pixel = (
        float(mparameters["scope_pixel"])
        * float(mparameters["data_bin"])
        * float(virion_binning)
    )
    model_box_size = int(mrc.readHeaderFromFile(external_template)["nx"])
    model_pixel_size = float(mrc.readHeaderFromFile(external_template)["xlen"]) / float(
        model_box_size
    )
    model_box_length = model_box_size * model_pixel_size
    
    output_box_size = int(math.ceil(model_box_length / actual_pixel /2.)*2)
    
    scaling = model_pixel_size / actual_pixel

    if (
        scaling < 0.99
        or scaling > 1.01
    ):
        logger.debug(f"Rescaling template {external_template} {1/scaling:.2f}x to {model_pixel_size/scaling:.2f} A/pix")
        command = "{0}/bin/matchvol -size {1},{1},{1} -3dxform {3},0,0,0,0,{3},0,0,0,0,{3},0 '{4}' {2}".format(
            get_imod_path(), output_box_size, autopick_template, scaling, external_template,
        )
        local_run.run_shell_command(command)
    elif not external_template == autopick_template:
        shutil.copy2(external_template, autopick_template)

    if mparameters.get("tomo_pick_method") == "pytom" and mparameters['tomo_pick_pytom_template_invert']:
        logger.info(f"Inverting template density")
        A = mrc.read(autopick_template)
        mrc.write(A*-1,autopick_template)

    return output_box_size


def load_surface_spikes(virion_file):
    """Spike rows (32 columns) of a _cut.txt file, or none when the surface had no positions."""
    if os.path.isfile(virion_file):
        return np.loadtxt(
            virion_file, comments="number", usecols=(list(range(32))), ndmin=2
        )
    return np.empty((0, 32))

def detect_particles_from_surface( parameters, virion_name, autopick_template, threshold, virion_size, spk_pick_binning, tilt_angles, spike_size, virion_binning = 1, band_width = 0 ):

        fresh_template_match = False

        if "tomo_ext_bin" in parameters and parameters["tomo_ext_bin"] > 1:
            factor = 4.2 / parameters["scope_pixel"] / virion_binning
        else:
            factor = 1.0


        if (
            not os.path.exists(virion_name + "_cut.txt")
        ):
            if "template" in parameters["tomo_vir_detect_method"]:
                if parameters["micromon_block"] == "tomo-picking-open":
                    additional_binning = parameters["tomo_rec_binning"]
                else:
                    additional_binning = 1
                # pick and extract particles
                lower_slice = int(
                    virion_size / 2 / virion_binning - band_width / virion_binning / additional_binning
                )
                upper_slice = int(
                    virion_size / 2 / virion_binning + band_width / virion_binning / additional_binning
                )

                # if using standard template, rescale template volume to match data pixel size
                parameters["tomo_vir_detect_ref"] = project_params.resolve_path(parameters["tomo_vir_detect_ref"]) if "tomo_vir_detect_ref" in parameters else ""
                if (
                    "hiv1bal-ang90_global_average_symmetrized.mrc.filtered.mrc"
                    in parameters["tomo_vir_detect_ref"]
                ):
                    # size = int( 36.0 * factor )
                    size = int(64.0 * factor)
                    if size % 2 > 0:
                        size += 1

                    from pyp.preprocess import resample_and_resize
                    resample_and_resize(
                        input=parameters["tomo_vir_detect_ref"],
                        output=autopick_template,
                        scale=factor,
                        size=size,
                    )

                # elif parameters["tomo_vir_detect_method"] == "mesh":
                #     size_x = size_y = size_z = 8
                external_template = project_params.resolve_path(parameters["tomo_vir_detect_ref"])
                if os.path.exists(external_template):
                    resize_template(
                        parameters, external_template, autopick_template
                    )                    
                    size_x = size_z = 0
                    size_y = autopick_template
                else: 
                    raise Exception("Please provide a valid reference for template-search")

                # Automatic spike picking by template matching on viral surface.
                #
                # Usage: external/TOMO/Correlation3DNew
                #  1. virus tomogram volume (excluding .rec extension)
                #  2. virus membrane volume, possibly binned (mrc file)
                #  3. level to extract surface from virus membrane volume
                #  4. surface binning factor wrt to virus volume (1,2,3,etc)
                #  5. lower tilt range,
                #     e.g. to ignore bottom and top of virus: 0(X), 1(Y) or 2(Z)
                #  6. upper tilt range,
                #     e.g. to ignore bottom and top of virus: 0(X), 1(Y) or 2(Z)
                #  7. dimension in which to restrict the template search,
                #     e.g. to ignore bottom and top of virus: 0(X), 1(Y) or 2(Z)
                #  8. lowest slice to search (in dimension specified above)
                #  9. highest slice to search (in dimension specified above)
                # 10. template size in X dimension
                # 11. template size in Y dimension
                # 12. template size in Z dimension
                # 13. minimum spacing between adjacent correlation peaks
                # 14. correlation threshold (peaks with lower correlation
                #     values than threshold are discarded) autoem2=0.15
                # 15. file with extracted spikes (txt file)
                # 16. correlation surface for visualization (xml file)
                # 17. spike locations for visualization (xml file)
                command = "{0}/Correlation3DNew {1} {1}_binned_nad_seg.mrc {2} {3} {4} {5} 2 {6} {7} 0 {10} 0 {8} {9} {1}_cut.txt {1}_ccc.xml {1}_spikes.xml".format(
                    get_tomo_path(),
                    virion_name,  # 1. virus tomogram volume (mrc file) Note: only the BASENAME
                    threshold,
                    # 3. level to extract surface from virus [ 0.1 0.01 0.005 0.0025 0.001 0.0005 0.00025 0.0001 -0.000144325 ]
                    spk_pick_binning,  # 4. surface binning factor (*_binned_nad.mrc) wrt to virus volume (*.mrc)
                    min(tilt_angles),
                    max(tilt_angles),
                    lower_slice,
                    upper_slice,
                    str(parameters["tomo_vir_detect_dist"]),
                    str(parameters["tomo_vir_detect_thre"]),
                    autopick_template,
                )
                command = f"{get_tomo_path()}/Correlation3DNew {virion_name} {virion_name}_binned_nad_seg.mrc {threshold} {spk_pick_binning} {min(tilt_angles)} {max(tilt_angles)} 2 {lower_slice} {upper_slice} {size_x} {size_y} {size_z} {parameters['tomo_vir_detect_dist']} {parameters['tomo_vir_detect_thre']} {virion_name}_cut.txt {virion_name}_ccc.xml {virion_name}_spikes.xml"
                if virion_name.endswith("_vir0000"):
                    local_run.stream_shell_command(command)
                else:
                    local_run.run_shell_command(command)
                fresh_template_match = True

            # Using uniform coordinates from virion surface
            elif "tomo_vir_detect_method" in parameters and parameters["tomo_vir_detect_method"] == "mesh":
                fresh_template_match = True
                distance = parameters["tomo_vir_detect_dist"]
                # scale_factor = virion_binning * spk_pick_binning
                if parameters["micromon_block"] == "tomo-picking-open":
                    z_dim = 0
                    bandwidth = band_width / parameters["tomo_rec_binning"] / spk_pick_binning
                else:
                    z_dim = 2
                    bandwidth = band_width / virion_binning / spk_pick_binning
                mesh_coordinate_generator(virion_name, threshold, distance, bandwidth, z_dim=z_dim)

            # flipx cmm coordinates
            if os.path.exists("isdm4"):
                f = open("{0}_auto_new.cmm".format(virion_name), "w")
                with open("{0}_auto.cmm".format(virion_name)) as cmm:
                    for line in cmm:
                        if "marker id" in line:
                            y = float(
                                line.split()[3].replace("y=", "").replace('"', "")
                            )
                            f.write(line.replace(line.split()[3], 'y="%f"' % (120 - y)))
                        else:
                            f.write(line)
                f.close()
                shutil.copy2(
                    "{0}_auto_new.cmm".format(virion_name),
                    "{0}_auto.cmm".format(virion_name),
                )

        else:
            logger.info("Using existing autopick results")

        # HF Liu - if haven't yet extracted spikes before AND wanted to correct the heights (close or away from membranes)
        if fresh_template_match:

            # extract positions from cmm file (markers should sit at the base of the spike at the membrane level)
            if os.path.exists("{0}_auto.cmm".format(virion_name)):
                f = open("{0}.pos".format(virion_name), "w")

                with open("{0}_auto.cmm".format(virion_name)) as cmm:

                    for line in cmm:
                        if "marker id" in line:
                            x = float(
                                line.split()[2].replace("x=", "").replace('"', "")
                            )
                            y = float(
                                line.split()[3].replace("y=", "").replace('"', "")
                            )
                            z = float(
                                line.split()[4].replace("z=", "").replace('"', "")
                            )
                            f.write("%3.4f\t%3.4f\t%3.4f\n" % (x, y, z))
                f.close()

                # spike height default = 228A
                spike_height = (
                    float(parameters["tomo_vir_detect_offset"])
                    / parameters["scope_pixel"]
                    / virion_binning
                )

                # negative distance from membrane (where marker sits) to center of spike (compatible with Correlation3DNew)
                # offset = - ( spike_height + 4 ) / 2
                offset = -spike_height

                if offset != 0 or "mesh" in parameters["tomo_vir_detect_method"]:
                    com = "{0}/LoopCreateVolumeList {1} {2} {3} {4}.rec {4}.pos {5} {4}_binned_nad_seg.mrc {6} {4}_cut.txt".format(
                        get_tomo_path(),
                        spk_pick_binning,
                        min(tilt_angles),
                        max(tilt_angles),
                        virion_name,
                        offset,
                        threshold,
                    )
                    local_run.run_shell_command(com)

        # revert flipy to ensure compatibility
        if os.path.exists("isdm4"):
            command = "{0}/bin/clip flipx {1}_binned_nad_seg.mrc {1}_binned_nad_seg.mrc~ && mv {1}_binned_nad_seg.mrc~ {1}_binned_nad_seg.mrc".format(
                get_imod_path(), virion_name
            )
            local_run.run_shell_command(command)

        # no surface position fell inside the equatorial band, so LoopCreateVolumeList wrote no _cut.txt
        if not os.path.exists(virion_name + "_cut.txt"):
            message = f"No particles found on the surface of {virion_name}"
            # only the mesh method treats a band of 0 as "no band filter"
            if band_width > 0 and "mesh" in str(parameters.get("tomo_vir_detect_method", "")):
                message += (
                    f" (equatorial band {band_width * parameters.get('scope_pixel', 1):.0f} A); "
                    "skipping it. A band of 0 turns the band filter off"
                )
            else:
                message += "; skipping it"
            logger.warning(message)
            return

        EXTRACT_USING_PYTHON = True
        spike_binning = parameters["tomo_ext_bin"] if 'tomo_ext_bin' in parameters else 1

        # USAGE: external/TOMO/CutVolumes3DFromPositions
        # CutVolumes3DFromPositions volumes cutsize prefix noeulers start
        # volumes - txt file obtained from LoopCreateVolumeList.
        # cutsize - crop size of output volumes.
        # prefix - string to preceed all volumes filename.
        # noeulers - USE 1 (cropping done without using euler angles). 0 if cropping done using euler angles.
        # start - index within the volumes list to start processing. Set to -1 to produce the output txt file alone (without generating cropped volumes).
        command = "unset LD_LIBRARY_PATH; {0}/CutVolumes3DFromPositions {1}_cut.txt {2} {1} 1 0".format(
            get_tomo_path(), virion_name, spike_size
        )
        # print commands.getoutput(command)

        # Cut unbinned volumes making sure the output size is padded if outside of virion
        #
        # CutVolumes3DFromPositions cannot be used due to the 32-bit 2GB file size restriction.
        # Instead, we extract the volumes directly in python:
        if EXTRACT_USING_PYTHON:

            newfile = virion_name + ".txt"
            coordinate_file = virion_name + "_cut.txt"
            tmp_coordinate_file = virion_name + "_cut.txt.tmp"
            """
            if os.path.exists('isdm4'):
                command = '{0}/bin/clip flipx {1}_unbinned.rec {1}_unbinned.rec'.format(get_imod_path(),virion_name)
                print command
                print commands.getoutput(command)
            """
            # resample
            if spike_binning != 1:
                command = "{0}/bin/binvol -binning {1} {2}.rec {2}.rec~ && mv {2}.rec~ {2}.rec".format(
                    get_imod_path(), spike_binning, virion_name
                )
                local_run.run_shell_command(command)

            A = mrc.read(virion_name + ".rec")
            # normalize densities (as it is done in CutVolumes3DFromPositions); a stand-in virion
            # volume (write_virion_stand_in) is all zeros and only its shape is used here
            std = A.std()
            A = (A - A.mean()) / std if std > 0 else A - A.mean()
            # mimic rotx operation for dm4 files
            if os.path.exists("isdm4"):
                A = A[:, ::-1, :]
            if ("tomo_ext_fmt" in parameters
                and "eman" in parameters["tomo_ext_fmt"].lower()
                and not parameters["data_invert"]
            ):
                logger.info(
                    "Invert the virion volume for EMAN format sub-volume extraction when not using data_invert"
                )
                A = -A

            index = 0

            spikesize = parameters["tomo_ext_size"] if "tomo_ext_size" in parameters  else 0

            if spike_binning != 1:
                spikesize //= int(spike_binning)
                spikesize += spikesize % 2
                logger.info(
                    "Bin spike with binning factor {0} after virion bin {1}".format(
                        spike_binning, virion_binning
                    )
                )

            with open(newfile, "w") as newf:

                with open(tmp_coordinate_file, "w") as tmpf:

                    tmpf.write(
                        "number\tlwedge\tuwedge\tposX\tposY\tposZ\tgeomVirusX\tgeomVirusY\tgeomVirusZ\tnormalX\tnormalY\tnormalZ\tmatrix[0]\tmatrix[1]\tmatrix[2]\tmatrix[3]\tmatrix[4]\tmatrix[5]\tmatrix[6]\tmatrix[7]\tmatrix[8]\tmatrix[9]\tmatrix[10]\tmatrix[11]\tmatrix[12]\tmatrix[13]\tmatrix[14]\tmatrix[15]\tmagnification[0]\tmagnification[1]\tmagnification[2]\tcutOffset\tfilename\n"
                    )

                    with open(coordinate_file) as f:
                        for line in f.readlines():

                            data = line.split("\t")

                            if not "number" in data[0]:

                                name = virion_name + "_spk%04d.mrc" % index
                                # check if spikes were already extracted using retrieved _cut.txt
                                # if not, only process the lines which are height corrected

                                if (
                                        fresh_template_match and float(parameters["tomo_vir_detect_offset"])
                                ) > 0 and data[6] != "0":
                                    continue

                                pos = (np.array(data[3:6], dtype=float)).astype("int")
                                if spike_binning != 1:
                                    pos //= int(spike_binning)

                                subA = np.ones([spikesize, spikesize, spikesize]) * A.mean()

                                # x, y, z coordinates in .txt = pos[0], pos[1], pos[2]
                                # when converted to model (eg. spk):
                                # x = pos[0]
                                # y = boxsize - pos[2]
                                # z = pos[1]
                                poszl = pos[2] - spikesize // 2
                                poszh = pos[2] + spikesize // 2
                                posyl = (A.shape[1] - pos[1]) - spikesize // 2
                                posyh = (A.shape[1] - pos[1]) + spikesize // 2
                                posxl = pos[0] - spikesize // 2
                                posxh = pos[0] + spikesize // 2

                                # highx = highy = highz = binning * spikesize
                                lowx = lowy = lowz = 0
                                highx = highy = highz = spikesize
                                if posxl < 0:
                                    lowx = -posxl
                                    posxl = 0
                                if posxh >= A.shape[2]:
                                    highx = subA.shape[2] - (posxh - A.shape[2])
                                    posxh = A.shape[2]
                                if posyl < 0:
                                    lowy = -posyl
                                    posyl = 0
                                if posyh >= A.shape[1]:
                                    highy = subA.shape[1] - (posyh - A.shape[1])
                                    posyh = A.shape[1]
                                if poszl < 0:
                                    lowz = -poszl
                                    poszl = 0
                                if poszh >= A.shape[0]:
                                    highz = subA.shape[0] - (poszh - A.shape[0])
                                    poszh = A.shape[0]

                                if spikesize > 0 and parameters["tomo_ext_fmt"] != "none":
                                    try:
                                        subA[lowz:highz, lowy:highy, lowx:highx] = A[
                                            poszl:poszh, posyl:posyh, posxl:posxh
                                        ]
                                        mrc.write(subA, name)
                                    except:
                                        logger.exception(
                                            "This spike volume cannot be extracted correctly due to being completely out of bound."
                                        )
                                        continue

                                    # normalize volumes
                                    normalize_volume(name)

                                # update the metadata of sub-tomogram in _cut.txt (coordinates saved in sva/) and .txt (gathered into 3DAVG/*_original_volumes.txt)
                                data[32] = name
                                data[0] = str(index + 1)
                                # write the dimension of virus
                                data[6:9] = [str(A.shape[2]), str(A.shape[1]), str(A.shape[0])]

                                # rescale back for true virus size
                                if spike_binning != 1:
                                    data[6:9] = [
                                        str(A.shape[2] * spike_binning),
                                        str(A.shape[1] * spike_binning),
                                        str(A.shape[0] * spike_binning),
                                    ]

                                tmpf.write("\t".join(data) + "\n")

                                # replace the dimension of virus with the dimension of sub-tomogram
                                data[6:9] = [str(spike_size / spike_binning)] * 3
                                # replace the position of spike in virus with the center of sub-tomogram
                                data[3:6] = [str(spike_size / spike_binning // 2)] * 3

                                newf.write("\t".join(data) + "\n")

                                index += 1

            # only keep the virions line in _cut.txt if they're correctly extracted
            os.remove(coordinate_file)
            shutil.copy(tmp_coordinate_file, coordinate_file)

def process_virion_multiprocessing(
    name,
    virion_name,
    virion,
    seg_thresh,
    x,
    y,
    binning,
    z_thickness,
    virion_binning,
    virion_size,
    band_width,
    tilt_angles,
    spike_size,
    tilt_options,
    parameters,
    reuse_volume=False,
):
    # workflow will be first reconstructing virion volume, then searching virus membrane, finally template-matching particles on the membrane
    if reuse_volume:
        # the membrane is already segmented and nothing below reads the densities (see
        # detect.tomo_virion_volumes_reusable): a volume of zeros with the saved header stands in
        write_virion_stand_in(virion_name)
    else:
        # build virion volume first
        build_virion_unbinned(
            virion,
            binning,
            virion_binning,
            virion_size,
            x,
            y,
            z_thickness,
            tilt_options,
            name,
            virion_name,
        )
        save_virion_header(virion_name)

    # The binning here controls the size of binned_nad.mrc, binned_nad_seg.mrc, which will be used for template matching
    virion_binned_size = 200
    spk_pick_binning = math.ceil(1.0 * virion_size / (virion_binning * virion_binned_size))

    if not reuse_volume:
        command = "{0}/bin/binvol -bin {1} {2}.rec {2}_binned.mrc".format(
            get_imod_path(), spk_pick_binning, virion_name,
        )
        local_run.run_shell_command(command)

    if not os.path.exists(f"{virion_name}_binned_nad_seg.mrc"):

        # increase the contrast of virus volume
        command = "{0}/bin/nad_eed_3d -n 10 {1}_binned.mrc {1}_binned_nad.mrc".format(
            get_imod_path(), virion_name,
        )
        local_run.run_shell_command(command, log_level=logging.TRACE)

        # produce virus membrane (surface only)
        correction = binning / float(spk_pick_binning) / virion_binning * parameters["tomo_vir_binn"]

        # get value of radius from virion detection operation
        radius = float(virion[-1]) * correction

        # read in tolerance value (making sure it is expressed in percentage)
        tolerance = min(100,abs(parameters["tomo_vir_seg_tol"])) / 100.

        # calculate admissible radius range
        min_radius = radius * ( 1 - tolerance )
        max_radius = radius + ( 1 + tolerance )

        # Run segmentation
        # USAGE: virus_segment_membrane input.mrc iradius oradius weight iterations variances output.mrc
        with container_driver_libs_hidden():

            weight = parameters["tomo_vir_seg_smoothness"]
            iterations = parameters["tomo_vir_seg_iterations"]
            variances = 10
            command = f"{get_tomo_path()}/virus_segment_membrane {virion_name}_binned_nad.mrc {min_radius:.2f} {max_radius:.2f} {weight} {iterations} {variances} {virion_name}_binned_nad_seg.mrc"
            local_run.run_shell_command(command)

            if os.path.exists("%s_binned_nad.mrc" % (virion_name)):
                # produce visualization for selecting thresholds of iso-surfaces
                command = "{0}/virus_segment_membrane_select_threshold {1}_binned_nad".format(
                    get_tomo_path(), virion_name
                )
                local_run.run_shell_command(command)
                command = "convert -resize 1080x360 {0}_binned_nad.png {0}_binned_nad.png".format(
                    virion_name
                )
                local_run.run_shell_command(command)

                img2webp(f"{virion_name}_binned_nad.png", f"{virion_name}_binned_nad.webp")

    # flipy if raw data is dm4
    if os.path.exists("isdm4"):
        if not reuse_volume:
            # flipping the stand-in's zeros changes nothing
            command = "{0}/bin/clip flipx {1}.rec {1}.rec~ && mv {1}.rec~ {1}.rec".format(
                get_imod_path(), virion_name
            )
            local_run.run_shell_command(command)
        command = "{0}/bin/clip flipx {1}_binned_nad_seg.mrc {1}_binned_nad_seg.mrc~ && mv {1}_binned_nad_seg.mrc~ {1}_binned_nad_seg.mrc".format(
            get_imod_path(), virion_name
        )
        local_run.run_shell_command(command)

    threshold = get_virion_segmentation_thresholds(int(seg_thresh))

    autopick_template = virion_name + "_autopick_template.mrc"

    # run autopick
    if parameters["tomo_vir_detect_method"] != "none" and parameters.get("micromon_block") != "tomo-segmentation-closed":

        detect_particles_from_surface(
            parameters=parameters,
            virion_name=virion_name,
            autopick_template=autopick_template,
            threshold=threshold,
            virion_size=virion_size,
            spk_pick_binning=spk_pick_binning,
            tilt_angles=tilt_angles,
            spike_size=spike_size,
            virion_binning=virion_binning,
            band_width=band_width
        )

    # cleanup
    if (
        os.path.exists(virion_name + "_unbinned.rec")
        and not parameters.get("tomo_vir_seg_debug")
        and not virion_name.endswith("_vir0000")
    ):
        os.remove(virion_name + "_unbinned.rec")

    # the stand-in holds no data: do not save it as the virion volume (sva/)
    if reuse_volume and os.path.exists(virion_name + ".rec"):
        os.remove(virion_name + ".rec")


def _mrc_header_size(header):
    """Size in bytes of the MRC header plus its extended header, from the first 1024 bytes."""
    return 1024 + int(np.frombuffer(header[92:96], dtype="<i4")[0])


def save_virion_header(virion_name):
    """Save the header of the reconstructed virion volume, so later runs can stand in for the volume."""
    with open(f"{virion_name}.rec", "rb") as f:
        header = f.read(1024)
        header += f.read(_mrc_header_size(header) - 1024)
    with open(f"{virion_name}{detect.VIRION_HEADER_SUFFIX}", "wb") as f:
        f.write(header)


def write_virion_stand_in(virion_name):
    """Write a virion volume of zeros with the header saved by save_virion_header.

    The zeros are written by extending the file (truncate), which is quick and, on local scratch,
    takes no disk space.
    """
    with open(f"{virion_name}{detect.VIRION_HEADER_SUFFIX}", "rb") as f:
        header = f.read()
    nx, ny, nz, mode = (int(v) for v in np.frombuffer(header[:16], dtype="<i4"))
    bytes_per_voxel = {0: 1, 1: 2, 2: 4, 3: 4, 4: 8, 6: 2, 12: 2}[mode]
    with open(f"{virion_name}.rec", "wb") as f:
        f.write(header)
        f.truncate(_mrc_header_size(header) + nx * ny * nz * bytes_per_voxel)


def detect_virions(parameters, virion_size, binning, name):

    # find virions
    if not os.path.isfile("{0}.vir".format(name)) and ( parameters["tomo_vir_method"] == "auto" or parameters["tomo_spk_method"] == "virions" or parameters["tomo_pick_method"] == "virions" ):

        extension = "rec"
        if parameters['tomo_vir_binn'] > 1:
            # additional binning to speed up processing
            extension = "bin"
            command = f"{get_imod_path()}/bin/binvol -bin {parameters['tomo_vir_binn']} {name}.rec {name}.bin"
            [ output, error ] = local_run.run_shell_command(command)

        # use uniform pixel size in mrc header because avl relies in this value for specifying virion dimensions to search for
        effective_pixel_size = parameters['tomo_rec_binning']*parameters['scope_pixel']*parameters['tomo_vir_binn']
        command = "{0}/bin/alterheader -o 0,0,0 -del {1},{1},{1} {2}.{3}".format(get_imod_path(), "%.2f" % (effective_pixel_size), name, extension)
        [ output, error ] = local_run.run_shell_command(command)

        """
        USAGE:

        VirusLocation  [--cuvatureThreholding] [--planarity]
                        [--cannyLowerThreshold <difference of pixels>]
                        [--cannyUpperThreshold <difference of pixels>] [-o
                        <filename>] [--diffusionNumberOfIterations <natural
                        number>] [--houghNumberOfVirus <natural number>]
                        [--houghMaximumRadius <single value in native physical
                        units>] [--houghMinimumRadius <single value in native
                        physical units>] [--rejectionCriteria2 <natural number>]
                        [--rejectionCriteria1 <single value in native physical
                        units>] [-V] ...  [--] [--version] [-h] <source_image>


        Where:

        --cuvatureThreholding
            use curvature thresholding to further reduce the feature pixel
            selected for the hough transfor ( default true )

        --planarity
            use a planarity instead of canny edge for feature detection into the
            hough transform ( default false )

        --cannyLowerThreshold <difference of pixels>
            smallest gradient magnitude of edge to trace (default = .75)

        --cannyUpperThreshold <difference of pixels>
            minimum gradient magnitude to seed edge trace (default = 1.0)

        -o <filename>,  --outputIMOD <filename>
            output IMOD model file to write virus as scattered open points in
            contour

        --diffusionNumberOfIterations <natural number>
            number if iterations of gradient diffusion to run (default = 10)

        --houghNumberOfVirus <natural number>
            number of virus to locate (default = 30)

        --houghMaximumRadius <single value in native physical units>
            maximum radius of virus in physical space  (default = 200)

        --houghMinimumRadius <single value in native physical units>
            minimum radius of virus in physical space (default = 90)

        --rejectionCriteria2 <natural number>
            Automatically dertermines threshold for the number of hough votes
            based on clustering,  the argument is the number of virus to perform
            cluster analysis on.

        --rejectionCriteria1 <single value in native physical units>
            Rejects viruses if the entire sphere plus padding is not with in the
            image boundary, the argument is padding applied to radius. The padding
            is in physical space

        -V,  --verbosity  (accepted multiple times)
            increases the information outputed

        --,  --ignore_rest
            Ignores the rest of the labeled arguments following this flag.

        --version
            Displays version information and exits.

        -h,  --help
            Displays usage information and exits.

        <source_image>
            (required)  source image file name to be read


        Automatic virus locator for electron tomography.

        There are four phases to this program: denosing, feature detection,
        sphere detection, and virus selection.

        For denoising, anisotropic diffusion is used followed by curvature flow.
        The number of iterations can be controlled.

        There are two methods for feature detection. The first utilized the
        Canny edge detector, which takes an upper and lower threshold of the
        gradient magnitude. Alternatively, a planarity detector can be used.
        This filter calculate the Hessian matrix and it's eigenvalues, then a
        planarity value is computed based on this geometry. In additional to
        either of these, the feature point can be further reduced by bounding
        the curvature of the iso-contours at the point.

        Next a spherical Hough transform utilizes the feature points to vote on
        the center of spheres with in a minimum and maximum radius.

        Lastly, the viruses are selected. The maximum number of virus canidates
        are choosen by a command line parameter. Then there are two optional
        rejection criteria which can be applied. The first rejects if the virus'
        radius plus paramaterize radius is not contained with in the image. The
        second, utilized a clustering algorithm to split a paramaterized number
        of virus into two groups.
        """

        # bound the size of virions by the given tolerance
        tolerance = min(100,abs(parameters["tomo_vir_det_tol"])) / 100.
        max_radius = parameters["tomo_vir_rad"] * ( 1 + tolerance )
        min_radius = parameters["tomo_vir_rad"] * ( 1 - tolerance )

        command = f"{get_tomo_path()}/itkCLT-next VirusLocation --cannyLowerThreshold {parameters['tomo_vir_canny_low']} --cannyUpperThreshold {parameters['tomo_vir_canny_high']} --diffusionNumberOfIterations {parameters['tomo_vir_iterations']} --houghNumberOfVirus {parameters['tomo_vir_number']} --houghMinimumRadius {min_radius} --houghMaximumRadius {max_radius} --rejectionCriteria1 10 --rejectionCriteria2 100 {name}.{extension} -o {name}.vir"
        local_run.stream_shell_command(command)

        # cleanup
        if parameters['tomo_vir_binn'] > 1:
            os.remove(name + ".bin")
            
        rec_x, rec_z, rec_y = get_image_dimensions(f"{name}.rec")

        command = f"{get_imod_path()}/bin/imodtrans -Y -n {rec_x},{rec_y},{rec_z} -sx {parameters['tomo_vir_binn']} -sy {parameters['tomo_vir_binn']} -sz {parameters['tomo_vir_binn']} {name}.vir {name}.vir~ && mv {name}.vir~ {name}.vir"
        [output, error] = local_run.run_shell_command(command, log_level=logging.TRACE)

def process_virions(
    name, x, y, binning, tilt_angles, tilt_options, exclude_virions, parameters,
):
    """Performs virion detection/extraction in tomogram then spike detection/extraction in virion.

    Input files
    -----------
    name.vir : file, optional
        Virion coordinates in tomo volume

    Output files
    ------------
    name.vir
        Virion coordinates in tomo volume
    virion_name.txt
        Spike coordinates in extracted virion volume
    virion_name.rec
        Extracted virion volume
    """

    spike_size = parameters["tomo_ext_size"] if "tomo_ext_size" in parameters  else 0

    virion_binning, virion_size = get_vir_binning_boxsize(parameters["tomo_vir_rad"], parameters["scope_pixel"])
    _, rec_z, _ = get_image_dimensions(f"{name}.rec")

    if virion_size <= 0:
        logger.warning("Virion size not set, skipping virion processing")
        return

    # detect virions
    if not os.path.exists(f"{name}.vir"):
        detect_virions(parameters, virion_size, binning, name)

    if os.path.isfile("{0}.vir".format(name)):
        # load virion coordinates (and apply binning)
        virions = imod.coordinates_from_mod_file("%s.vir" % name)

        logger.info(f"Found {len(virions)} virions")

        # the same decision skipped building the full aligned tilt-series (read_tilt_series, tomo_swarm)
        reuse_volumes = detect.tomo_virion_volumes_reusable(parameters, name)
        if reuse_volumes:
            logger.info("Using existing virion segmentations instead of reconstructing the virions")

        # process virions in parallel
        arguments = []

        for virion in range(virions.shape[0]):
            """
            seg_thresh = 1

            if exclude_virions.shape[0] > 0:
                current_virion = exclude_virions[ exclude_virions[:,2] == virion ]
                if current_virion.shape[0] > 0:
                    # seg_thresh = current_virion.squeeze()[0]
                    seg_thresh = current_virion[0,0]
            else:
                print 'WARNING: Segmentation threshold not specified for virion {0}. Using second column in png as default.'.format( virion )
            """
            # HF vir: ignore virions which the thresholds are not selected
            ########################################################################################################
            virion_name = name + "_vir%04d" % virion

            if exclude_virions.size == 0:
                # using thresholds from website?
                seg_thresh = 0
                virion_thresholds = "virion_thresholds.next"
                if os.path.exists(virion_thresholds) and os.stat("virion_thresholds.next").st_size > 0 and parameters.get("micromon_block") != "tomo-segmentation-closed":
                    metadata = np.loadtxt( virion_thresholds, ndmin=2, dtype="str" )
                    virions_in_tilt_series = metadata[ metadata[:,0] == name ]
                    threshold = virions_in_tilt_series[ virions_in_tilt_series[:,1] == str(virion) ]
                    if threshold.size > 0:
                        seg_thresh = int(threshold.squeeze()[-1]) - 1
                    else:
                        # ignore virion
                        seg_thresh = 8
            else:
                # logger.info("Already screen over the segmentation thresholds in png")
                # logger.info(f"selected threshold coordinate for virion # {virion}:")
                current_virion = exclude_virions[exclude_virions[:, 2] == virion]
                seg_thresh = 8
                if current_virion.shape[0] > 0:
                    # if multiple thresholds are selected for this virion, we choose the last selection
                    seg_thresh = current_virion[-1, 0]

            if seg_thresh < 8:

                band_width = parameters["tomo_vir_detect_band"] / parameters["scope_pixel"]

                arguments.append(
                    (
                        name,
                        virion_name,
                        virions[virion],
                        seg_thresh,
                        x,
                        y,
                        binning,
                        rec_z,
                        virion_binning,
                        virion_size,
                        band_width,
                        tilt_angles,
                        spike_size,
                        tilt_options,
                        parameters,
                        reuse_volumes,
                    )
                )

                if virion_name.endswith("_vir0000"):
                    if parameters["tomo_vir_detect_method"] != "none" and parameters["micromon_block"] != "tomo-segmentation-closed":
                        if not os.path.exists(virion_name + "_cut.txt"):
                            if "template" in parameters["tomo_vir_detect_method"]:
                                logger.info("Detecting spikes using template search")
                            elif  "tomo_vir_detect_method" in parameters and parameters["tomo_vir_detect_method"] == "mesh":
                                logger.info("Detecting spikes using mesh vertices")
                            else:
                                logger.warning("No spike detection method provided")

                logger.info(
                    "Using {0} as segmentation threshold (column {1}) for virion {2}".format(
                    get_virion_segmentation_thresholds(seg_thresh),
                    seg_thresh + 1,
                    virion_name.split("_vir")[-1] )
                )

            else:
                logger.warning(f"Ignoring virion {virion} with no segmentation threshold (column {seg_thresh})")

            #######################################################################################################

        if len(arguments) > 0:

            if reuse_volumes:
                # the virions are not reconstructed, so the full aligned tilt-series was not built
                pass
            elif virion_binning > 1:
                # down-sample aligned tilt-series first before reconstructing virions
                command = "%s/bin/newstack -quiet -ftreduce %d %s.ali %s_bin_vir.ali" % (get_imod_path(), virion_binning, name, name)
                [output, error] = local_run.run_shell_command(command)
            else:
                shutil.copy2( f'{name}.ali', f'{name}_bin_vir.ali' )

            mpi.submit_function_to_workers(process_virion_multiprocessing, arguments)

            # save all coordinates as .spk file
            if parameters["tomo_vir_detect_method"] != "none":
                global_spike_coordiantes = get_global_spike_coordiantes( name, parameters, x, y )
                if len(global_spike_coordiantes) > 0:
                    np.savetxt(f"{name}_all_spikes.txt", np.asarray(global_spike_coordiantes,dtype='f'))
                    command = (
                        f"{get_imod_path()}/bin/point2model -scat -sphere 10 -color 0,0,255 -input {name}_all_spikes.txt -output {name}.spk"
                    )
                    local_run.run_shell_command(command)
                    os.remove(f"{name}_all_spikes.txt")

    else:
        logger.warning(f"No virions found")

def get_global_spike_coordiantes( name, parameters, micrographsize_x, micrographsize_y ):

    virion_bin, virion_boxsize = get_vir_binning_boxsize(parameters["tomo_vir_rad"], parameters["scope_pixel"])

    # set virion box size
    if virion_boxsize > 0:
        virion_boxsize /= virion_bin
    else:
        virion_bin = 1
        virion_boxsize = 0

    # tomogram binning factor with respect to raw micrographs
    binning = parameters["tomo_rec_binning"]

    recZ = parameters["tomo_rec_thickness"] + parameters['tomo_rec_thickness'] % 2
    logger.info(f"Tomogram Z dimension is {recZ} (unbinned voxels)")
    # get size of full unbinned reconstruction from .rec file
    # recZ = rec_z * binning

    if os.path.exists("%s.vir" % name):
        virion_coordinates = imod.coordinates_from_mod_file("%s.vir" % name)
    else:
        virion_coordinates = np.empty( shape=(0, 0) )

    global_spike_coordinates = []

    # traverse all virions in tilt series
    for vir in range(virion_coordinates.shape[0]):

        vir_x, vir_y, vir_z = [
            binning * virion_coordinates[vir, 0],
            binning * virion_coordinates[vir, 1],
            recZ - binning * virion_coordinates[vir, 2],
        ]

        # check if we have picked spikes for this virion
        virion_file = "%s_vir%04d_cut.txt" % (name, vir)
        if os.path.isfile(virion_file):
            spikes_in_virion = np.loadtxt(
                virion_file, comments="number", usecols=(list(range(32))), ndmin=2
            )
            if spikes_in_virion.shape[0] == 0:
                logger.warning(
                    "File {0} contains no spikes. Skipping".format(virion_file)
                )
                continue
        else:
            logger.warning(f"File {virion_file} not found. Skipping.")
            continue

        # for all spikes in current virion
        for spike in range(spikes_in_virion.shape[0]):

            # extract local spike coordinates [0-479]
            spike_x, spike_y, spike_z = spikes_in_virion[spike, 3:6]

            # virion boxsize is supposed to be included in coordinates.txt
            virion_boxsize = spikes_in_virion[spike, 6]

            spike_x, spike_y, spike_z = spike_x, (virion_boxsize - spike_y), spike_z

            # compute global spike coordinates from virus box size
            spike_X = vir_x + (spike_x - virion_boxsize // 2) * virion_bin
            spike_Y = vir_y + (spike_y - virion_boxsize // 2) * virion_bin
            spike_Z = vir_z + (spike_z - virion_boxsize // 2) * virion_bin
        
            global_spike_coordinates.append( [spike_X / binning, spike_Y / binning, spike_Z / binning] )
    
    return global_spike_coordinates

def build_virion(virion, binning, virion_size, x, y, tilt_options, name, virion_name):
    # The first slice is the centroid minus half of the boxsize
    fslice = float(virion[1]) * binning - (virion_size / 2)

    # The last slice is fslice + boxsize - 1
    lslice = fslice + (virion_size - 1)

    # Check that slices do not extend beyond the edge of the tomogram on y
    # i.e. that there are no smaller than 0 or larger than ysize
    ypad_up = ypad_dn = 0

    # Restrict upper Y and calculate padding (Y is actually Z in the reconstructed virion)
    if lslice > x - 1:
        ypad_up = lslice - (x - 1)
        lslice = x - 1

    # Restrict lower Y and calculate padding
    if fslice < 0:
        ypad_dn = fslice
        fslice = 0

    shiftx = y / 2 - float(virion[0]) * binning
    rec_z = 256
    shiftz = (
        rec_z / 2 - float(virion[2])
    ) * binning  # shifty = y / binning - float(virion[1]) * binning

    # get tomogram dimensions directly from aligned tilt-series
    x, y, _ = get_image_dimensions(f"{name}_virbin.ali")

    # reconstruct virion
    command = "{0}/bin/tilt -input {1}_virbin.ali -output {2}.rec -TILTFILE {1}.tlt -SHIFT {3},{4} -SLICE {5},{6} -THICKNESS {7} -WIDTH {7} -IMAGEBINNED 1 -FULLIMAGE {8},{9} {10}".format(
        get_imod_path(),
        name,
        virion_name,
        shiftx,
        shiftz,
        int(fslice),
        int(lslice),
        virion_size,
        x,
        y,
        tilt_options,
    )
    local_run.run_shell_command(command, log_level=logging.TRACE)

    # pad volume to have uniform dimensions
    if math.fabs(ypad_dn) > 0 or math.fabs(ypad_up) > 0:
        command = "{0}/bin/newstack -quiet -secs {1}-{2} -input {3}.rec -output {3}.rec~ -blank && mv {3}.rec~ {3}.rec".format(
            get_imod_path(), int(ypad_dn), int(virion_size - 1 + ypad_dn), virion_name,
        )
        local_run.run_shell_command(command)

    # rotate volume to align with Z-axis
    command = "{0}/bin/clip rotx {1}.rec {1}.rec~ && mv {1}.rec~ {1}.rec".format(get_imod_path(), virion_name)
    local_run.run_shell_command(command)


def build_virion_unbinned(
    virion, binning, virion_binning, virion_size, x, y, z_thickness, tilt_options, name, virion_name
):
    # get tomogram dimensions directly from aligned tilt-series
    x, y, _ = get_image_dimensions(f"{name}_bin_vir.ali")
    x *= virion_binning
    y *= virion_binning
 
    # The first slice is the centroid minus half of the boxsize
    fslice = float(virion[1]) * binning - (virion_size / 2) - 1

    # The last slice is fslice + boxsize - 1
    lslice = fslice + (virion_size - 1)

    # Check that slices do not extend beyond the edge of the tomogram on y
    # i.e. that there are no smaller than 0 or larger than ysize
    ypad_up = ypad_dn = 0

    # Restrict upper Y and calculate padding (Y is actually Z in the reconstructed virion)
    if lslice > y - 1:
        ypad_up = lslice - (y - 1)
        lslice = y - 1

    # Restrict lower Y and calculate padding
    if fslice < 0:
        ypad_dn = fslice
        fslice = 0

    shiftx = x / 2 - float(virion[0]) * binning # images rotated
    rec_z = z_thickness

    shiftz = (rec_z / 2 - float(virion[2])) * binning  

    # reconstruct virion
    command = "{0}/bin/tilt -input {1}_bin_vir.ali -output {2}_unbinned.rec -TILTFILE {1}.tlt -SHIFT {3},{4} -SLICE {5},{6} -THICKNESS {7} -WIDTH {7} -FULLIMAGE {8},{9} {10} -IMAGEBINNED {11}".format(
        get_imod_path(),
        name,
        virion_name,
        shiftx,
        shiftz,
        int(fslice),
        int(lslice),
        virion_size,
        x,
        y,
        tilt_options,
        virion_binning
    )
    local_run.run_shell_command(command, log_level=logging.TRACE)

    # pad volume to have uniform dimensions
    if math.fabs(ypad_dn) > 0 or math.fabs(ypad_up) > 0:
        command = "{0}/bin/newstack -quiet -secs {1}-{2} -input {3}_unbinned.rec -output {3}_unbinned.rec~ -blank && mv {3}_unbinned.rec~ {3}_unbinned.rec".format(
            get_imod_path(), int(ypad_dn)/virion_binning, int(virion_size - 1 + ypad_dn)/virion_binning, virion_name,
        )
        local_run.run_shell_command(command)

    # rotate volume to align with Z-axis
    command = "{0}/bin/clip rotx {1}_unbinned.rec {1}_unbinned.rec~ && mv {1}_unbinned.rec~ {1}_unbinned.rec".format(
        get_imod_path(), virion_name
    )
    local_run.run_shell_command(command)

    # bin virion volume
    # command = "{0}/bin/binvol --binning {1} {2}_unbinned.rec {2}_unbinned.rec".format(
    #     get_imod_path(), virion_binning, virion_name
    # )
    # local_run.run_shell_command(command)

    os.rename("%s_unbinned.rec" % (virion_name), "%s.rec" % (virion_name))


def extract_regions(parameters, name, x, y, binning, zfact, tilt_options):
    """Extracts specified regions from tomo volume.

    From [1]_:
        ROIs: this generates reconstructions for each selected ROI (optionally phase-flipped if you are doing CTF correction). 
        The option -extract_bin controls the binning factor applied to the reconstructed regions. 
        The default is not to bin the data (-extract_bin 1)

    Input files
    -----------
    name_regions.mod
        Specifies coordinates in tomo volume

    Output files
    ------------
    name_region_number.rec
        Extracted volume

    References
    ----------
    .. [1] Bartesaghi Lab Wiki
    """
    coordinates = imod.extract_irregular_regions("%s_regions.mod" % name)

    region = 0
    for coord in coordinates:
        logger.info(coord)
        fslice = (coord[2] - coord[5] / 2) * binning
        lslice = (fslice + coord[5] * binning) - 1
        shiftx = (512 / 2 - coord[0]) * binning
        shifty = (256 / 2 - coord[1]) * binning
        thickness = coord[4] * binning
        width = coord[3] * binning

        # get tomogram dimensions directly from aligned tilt-series
        x, y, _ = get_image_dimensions(f"{name}.ali")

        command = "{0}/bin/tilt -input {1}.ali -output {1}_region_{2}.rec -TILTFILE {1}.tlt -SHIFT {3},{4} -SLICE {5},{6} -THICKNESS {7} -WIDTH {8} -FULLIMAGE {9},{10} {11} {12}".format(
            get_imod_path(),
            name,
            region,
            shiftx,
            shifty,
            int(fslice),
            int(lslice),
            thickness,
            width,
            x,
            y,
            tilt_options,
            zfact,
        )
        local_run.run_shell_command(command)

        # apply binning factor
        if "extract_bin" in parameters and parameters["extract_bin"] > 1:
            command = "{0}/bin/binvol -input {1}_region_{2}.rec -output {1}_region_{2}.rec~ -binning {3} && mv {1}_region_{2}.rec~ {1}_region_{2}.rec".format(
                get_imod_path(), name, region, parameters["extract_bin"]
            )
            local_run.run_shell_command(command)

        # rotate volume to align with Z-axis
        command = "{0}/bin/clip rotx {1}_region_{2}.rec {1}_region_{2}.rec~ && mv {1}_region_{2}.rec~ {1}_region_{2}.rec".format(
            get_imod_path(), name, region
        )
        local_run.run_shell_command(command)

        # flipy if dm4 format
        if os.path.exists("isdm4"):
            command = "{0}/bin/clip flipx {1}_region_{2}.rec {1}_region_{2}.rec~ && mv {1}_region_{2}.rec~ {1}_region_{2}.rec".format(
                get_imod_path(), name, region
            )
            local_run.run_shell_command(command)

        region += 1


def spk_extract_and_process(
    name,
    spike_name,
    shiftx,
    shiftz,
    fslice,
    lslice,
    spike_size,
    x,
    y,
    tilt_options,
    zfact,
    ypad_dn,
    ypad_up,
    pad_factor,
    parameters,
    calculate_projections=False,
):

    # get tomogram dimensions directly from aligned tilt-series
    x, y, _ = get_image_dimensions(f"{name}.ali")

    # reconstruct virion
    command = "{0}/bin/tilt -input {1}.ali -output {2}.rec -TILTFILE {1}.tlt -SHIFT {3},{4} -SLICE {5},{6} -THICKNESS {7} -WIDTH {7} -IMAGEBINNED 1 -FULLIMAGE {8},{9} {10} {11}".format(
        get_imod_path(),
        name,
        spike_name,
        shiftx,
        shiftz,
        int(fslice),
        int(lslice),
        spike_size,
        x,
        y,
        tilt_options,
        zfact,
    )
    local_run.run_shell_command(command)

    # pad volume to have uniform dimensions
    if math.fabs(ypad_dn) > 0 or math.fabs(ypad_up) > 0:
        command = "{0}/bin/newstack -quiet -secs {1}-{2} -input {3}.rec -output {3}.rec~ -blank && mv {3}.rec~ {3}.rec".format(
            get_imod_path(), int(ypad_dn), int(spike_size - 1 + ypad_dn), spike_name,
        )
        local_run.run_shell_command(command)

    # rotate volume to align with Z-axis
    command = "{0}/bin/clip rotx {1}.rec {1}.rec~ && mv {1}.rec~ {1}.rec".format(get_imod_path(), spike_name)
    local_run.run_shell_command(command)

    # padding volume
    if pad_factor > 1:
        command = "{0}/bin/clip resize -ox {2} -oy {2} -oz {2} {1}.rec {1}.rec~ && mv {1}.rec~ {1}.rec".format(
            get_imod_path(), spike_name, spike_size / pad_factor
        )
        local_run.run_shell_command(command)

    # TODO: remove eman2 dependency
    # HF Liu: normalize the spikes
    """
    command = "{0}; e2proc3d.py --clip {3} --process=normalize.edgemean --apix {2} {1}.rec {1}.rec".format(
        eman_load_command(),
        spike_name,
        parameters["scope_pixel"],
        parameters["extract_box"],
    )
    local_run.run_shell_command(command)
    """

    # apply spike binning factor
    if "tomo_ext_binn" in parameters and  parameters["tomo_ext_binn"] > 1:
        command = "{0}/bin/binvol -input {1}.rec -output {1}.rec~ -binning {2} && mv {1}.rec~ {1}.rec".format(
            get_imod_path(), spike_name, str(parameters["tomo_ext_binn"])
        )
        local_run.run_shell_command(command)

    # flipy if dm4 format
    if os.path.exists("isdm4"):
        command = "{0}/bin/clip flipx {1}.rec {1}.rec".format(
            get_imod_path(), spike_name
        )
        local_run.run_shell_command(command)

    # make projection for cleaning particles by 2D classification
    if calculate_projections:
        spike_file_name = f"{spike_name}.rec"
        spike_projection_file_name = f"{spike_name}_proj.mrc"
        # calculate projection
        command = "{0}/bin/xyzproj -input '{1}' -axis Y -angles 0,0,0 -output '{2}'; rm '{1}'".format(get_imod_path(), spike_file_name, spike_projection_file_name)
        local_run.run_shell_command(command)
        # check for empty projections and normalize
        projection = mrc.read(spike_projection_file_name)
        min = np.min(projection)
        max = np.max(projection)
        if max > min:
            mrc.write((projection - min)/(max-min),spike_projection_file_name)
        else:
            os.remove(spike_projection_file_name)

# each picking method records the particle radius under its own parameter name, so a block that
# inherits coordinates from an upstream picking block has to look wherever that block wrote it
PARTICLE_RADIUS_PARAMETERS = (
    "tomo_spk_rad",
    "tomo_pick_rad",
    "detect_nn3d_rad",
    "detect_fulltilt_rad",
    "detect_easymode_rad",
    "tomo_srf_detect_rad",
)


def inherited_particle_radius(parameters):
    """Particle radius, in A, from whichever picking parameter the source block used."""
    for key in PARTICLE_RADIUS_PARAMETERS:
        radius = parameters.get(key) or 0
        if radius > 0:
            return radius
    return 0


def _parse_exclude_list_0based(exclude_views_or_tilt_options):
    """Parse IMOD EXCLUDELIST2 (1-based) into sorted unique 0-based tilt indexes."""
    if not exclude_views_or_tilt_options or "EXCLUDELIST2" not in exclude_views_or_tilt_options:
        return []
    after = exclude_views_or_tilt_options.split("EXCLUDELIST2")[-1].strip()
    if not after:
        return []
    token = after.split()[0]
    if not token:
        return []
    return sorted({int(x) - 1 for x in token.split(",") if x.strip()})


def _excluded_tilt_indexes_0based(name=None, tilt_options=""):
    """Return 0-based excluded tilt indexes from tilt_options and/or exclude_views.mod."""
    indexes = _parse_exclude_list_0based(tilt_options)
    if indexes:
        return indexes
    if name and os.path.isfile(f"{name}_exclude_views.mod"):
        return sorted({int(i) for i in imod.indexes_from_mod_file(f"{name}_exclude_views.mod")})
    return []


def _filter_tilts_for_fulltilt(tiltseries, tilt_angles, exclude_indexes, series_label="tiltseries"):
    """Drop excluded tilts from both the stack and angle list for Fulltilt input only."""
    tilt_angles = np.asarray(tilt_angles, dtype=float).ravel()
    n = tiltseries.shape[0]
    if n != len(tilt_angles):
        raise ValueError(
            f"Number of tilt angles must match number of channels in {series_label}, "
            f"got {len(tilt_angles)} and {n}"
        )
    if not exclude_indexes:
        return tiltseries, tilt_angles

    exclude_set = set(int(i) for i in exclude_indexes)
    invalid = sorted(i for i in exclude_set if i < 0 or i >= n)
    if invalid:
        raise ValueError(
            f"Excluded tilt index(es) out of range for {series_label} "
            f"(n={n}): {invalid}"
        )

    keep = [i for i in range(n) if i not in exclude_set]
    logger.info(
        f"Excluding {len(exclude_set)} tilt(s) from Fulltilt input for {series_label}: "
        f"{sorted(i + 1 for i in exclude_set)} (1-based)"
    )
    return tiltseries[keep], tilt_angles[keep]


def _load_tilt_angles_and_excludes_for_series(series_name, project_path):
    """Load tilt angles and 0-based exclude indexes for a tilt-series.

    Prefers files in the working directory, then project pickle metadata.
    """
    tlt_path = f"{series_name}.tlt"
    if os.path.exists(tlt_path):
        angles = np.loadtxt(tlt_path, dtype=float, ndmin=1)
        excludes = _excluded_tilt_indexes_0based(name=series_name)
        return angles, excludes

    pkl_path = os.path.join(project_path, "pkl", f"{series_name}.pkl")
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(
            f"Cannot find tilt angles for {series_name}: "
            f"no .tlt in working directory and no {pkl_path}"
        )

    meta = pyp_metadata.LocalMetadata(pkl_path, is_spr=False)
    if "tlt" not in meta.data:
        raise FileNotFoundError(f"No tilt angles in metadata for {series_name}")

    angles = np.asarray(meta.data["tlt"].to_numpy(), dtype=float).ravel()
    excludes = []
    if "exclude" in meta.data and meta.data["exclude"] is not None and len(meta.data["exclude"]) > 0:
        arr = meta.data["exclude"].to_numpy()
        # Fresh exclude models store the index in exclude_view (last column). After some
        # YZ-swap round-trips it can land in column 1; accept the first plausible set.
        for col in (-1, 1):
            if abs(col) > arr.shape[1]:
                continue
            candidates = arr[:, col].astype(int)
            if len(candidates) and np.all((candidates >= 0) & (candidates < len(angles))):
                excludes = sorted(set(candidates.tolist()))
                break

    return angles, excludes


def _fulltilt_prompts_from_next(next_file, rec_file, binning):
    """Convert particles sent by the website into Fulltilt prompts.

    The website writes unbinned (x, y, z[, r]) coordinates, z being depth. Fulltilt expects
    [x, y, z] in binned tomogram voxels with z flipped (the inverse of the conversion
    applied to its output). Returns None if there are no coordinates.
    """
    if not os.path.exists(next_file) or os.stat(next_file).st_size == 0:
        return None
    coordinates = np.loadtxt(next_file, ndmin=2, dtype=float)
    if coordinates.size == 0:
        return None
    _, depth, _ = get_image_dimensions(rec_file)
    prompts = coordinates[:, :3] / float(binning)
    prompts[:, 2] = depth - prompts[:, 2]
    return prompts


def _write_fulltilt_prompts_from_particles(name, current_path, project_path, binning):
    """Write *_prompts.npy from the particles sent by the website (manual, or auto if
    the upstream block has no manual particles). Prefers this tilt-series' own particles;
    otherwise uses the first tilt-series that has particles (cross-instance)."""
    prompts = _fulltilt_prompts_from_next(f"{name}.next", f"{name}.rec", binning)
    if prompts is not None:
        np.save(f"{name}_prompts.npy", prompts)
        logger.info(f"Using {prompts.shape[0]} upstream particle(s) from {name} as Fulltilt prompts")
        return

    next_files = sorted(glob.glob(os.path.join(current_path, "next", "*.next")))
    for next_file in next_files:
        series = Path(next_file).stem
        if series == "virion_thresholds" or series.endswith("_exclude_views"):
            continue
        rec_file = os.path.join(project_path, "mrc", f"{series}.rec")
        if not os.path.exists(rec_file):
            continue
        prompts = _fulltilt_prompts_from_next(next_file, rec_file, binning)
        if prompts is not None:
            np.save(f"{series}_prompts.npy", prompts)
            logger.info(f"Using {prompts.shape[0]} upstream particle(s) from {series} as Fulltilt prompts for {name}")
            return


def requested_virion_detection(parameters):
    """True when the user chose a virion detection method with a virion radius (sessions, preprocessing)."""
    return parameters.get("tomo_vir_method", "none") != "none" and (parameters.get("tomo_vir_rad") or 0) > 0


def detect_and_extract_particles( name, parameters, current_path, project_path, binning, x, y, zfact, tilt_angles, tilt_options, exclude_virions ):

    surface_mode = parameters.get("tomo_srf_detect_method") != "none" and parameters.get("micromon_block") == "tomo-picking-open"
    
    # are we detecting virions?
    virion_mode = ( 
                   parameters.get("tomo_vir_method") != "none" and parameters.get("tomo_vir_rad") > 0
                   or parameters["micromon_block"] == "tomo-segmentation-closed"
                   or parameters["micromon_block"] == "tomo-picking-closed"
                   )

    spike_mode = ( parameters.get("tomo_spk_rad") > 0 and not virion_mode 
                  and
                  ( 
                   parameters.get("tomo_spk_method") != "none"
                   or parameters.get("tomo_pick_method") != "none" 
                   or parameters.get("tomo_srf_detect_method") != "none"
                   )
                   or virion_mode and parameters.get("tomo_vir_detect_method") != "none"
                   or parameters.get("micromon_block") == "tomo-particles-eval"
                   or parameters.get("micromon_block") == "tomo-fulltilt-eval"
                   or parameters.get("micromon_block") == "tomo-easymode-eval"
    )

    # initialize coordinate variables
    coordinates = virion_coordinates = spike_coordinates = np.array([],dtype=float)

    # use this radius when no estimation is available
    unbinned_virion_radius = parameters["tomo_vir_rad"] / parameters["scope_pixel"] / parameters['data_bin'] * parameters["tomo_vir_binn"]
    binned_virion_radius = int(unbinned_virion_radius / binning)
    unbinned_spike_radius = parameters["tomo_spk_rad"] / parameters["scope_pixel"] / parameters['data_bin']
    binned_spike_radius = int(unbinned_spike_radius / binning)

    if parameters.get("micromon_block") in ("tomo-import","tomo-merge-particles","") and os.path.exists(f"{name}.spk"):
        coordinates = imod.coordinates_from_mod_file(f"{name}.spk").astype('float')
        if coordinates.size > 0:
            coordinates *= binning
            # downstream code expects exactly (x, y, z, radius). A .spk saved with -values reads back
            # as 5 columns carrying the per-particle radius in column 4; column 3 is only the model's
            # display point size, so it must not be mistaken for the radius.
            if coordinates.shape[1] == 5:
                coordinates = coordinates.copy()[:,[0,1,2,4]]
            else:
                # no radius in the model file, so fall back to the source block's picking parameter
                import_radius = unbinned_spike_radius
                if import_radius <= 0:
                    import_radius = inherited_particle_radius(parameters) / parameters["scope_pixel"] / parameters['data_bin']
                if import_radius <= 0:
                    logger.warning("Could not determine the radius of the imported particles")
                coordinates = np.hstack( ( coordinates.copy()[:,[0,1,2]], import_radius * np.ones((coordinates.shape[0],1)) ) )
            if not surface_mode and not spike_mode and not virion_mode:
                spike_mode = True
        else:
            logger.warning("No particles were detected")

    # easymode (pretrained segmentation + picking)
    elif parameters.get("micromon_block") == "tomo-easymode-eval":

        logger.info("Doing easymode picking")
        from pyp.detect import easymode

        coordinates = easymode.run_easymode_pick(name, parameters, project_path, binning)
        if coordinates.size > 0:
            # add radius (unbinned)
            coordinates = np.hstack( ( coordinates, unbinned_spike_radius * np.ones((coordinates.shape[0],1)) ) )
        else:
            coordinates = np.array([], dtype=float)

    # TODO: 1. pyp-eval
    elif ( 
        parameters.get("micromon_block") == "tomo-preprocessing"
        and ( 
             virion_mode and parameters.get("tomo_vir_method") == "pyp-eval"
             or not virion_mode and parameters.get("tomo_spk_method") == "pyp-eval"
        )
        or parameters.get("micromon_block") == "tomo-particles-eval"
    ):

        logger.info("Doing NN-based picking")

        if "detect_nn3d_ref" in parameters and parameters.get("detect_nn3d_ref") == "auto":
            training_folder = sorted(glob.glob( os.path.join( project_params.primary_data_parent(parameters.get("data_parent")), "train/*/" )))[-1]
            model = sorted(glob.glob( os.path.join(training_folder, "*.pth" )))[-1]
            parameters["detect_nn3d_ref"] = model

        if not os.path.exists( project_params.resolve_path(parameters["detect_nn3d_ref"]) ):
            raise Exception(f"Trained model not found: {project_params.resolve_path(parameters['detect_nn3d_ref'])}")
        else:
            coordinates = joint.tomoeval(parameters,name).astype('float')
            os.makedirs(os.path.join(project_path, "mod"), exist_ok=True)
            if coordinates.size > 0:
                np.savetxt(os.path.join(project_path, "mod", f"{name}_spk_coords.txt"), coordinates[:, [0,2,1]], fmt="%.4f")
                coordinates = coordinates[:,[0,2,1]]
                # calculate unbinned coordinates
                coordinates *= binning
                # add radius (unbinned)
                if virion_mode:
                    radius = unbinned_virion_radius
                else:
                    radius = unbinned_spike_radius
                coordinates = np.hstack( ( coordinates.copy(), radius * np.ones((coordinates.shape[0],1)) ) )

    # 2. virions (new-only)
    elif parameters.get("tomo_pick_method") == "virions" and parameters.get("micromon_block") == "tomo-picking":

        logger.info("Doing automatic virion picking")

        # figure out virion parameters
        _, virion_size = get_vir_binning_boxsize(parameters["tomo_vir_rad"], parameters["scope_pixel"])
        
        # use new parameters for figuring out virion size
        parameters["tomo_vir_rad"] = parameters["tomo_spk_vir_rad"]

        # virion detection
        detect_virions(parameters, virion_size, parameters["tomo_rec_binning"], name)
        
        # read output and convert to unbinned coordinates
        coordinates = imod.coordinates_from_mod_file(f"{name}.vir").astype('float')
        if coordinates.size > 0:
            coordinates *= binning
            coordinates[:,-1] *= parameters['tomo_vir_binn']
        else:
            logger.warning("No virions were detected")

    # 3. size-based
    # not when virion detection is requested: its picks would be saved as the virions (.vir) and the .spk
    # it writes would stop process_virions from running (sessions); spikes then come from the virions
    elif (
        parameters.get("tomo_spk_method") == "auto" and not requested_virion_detection(parameters)
        or parameters.get("tomo_pick_method") == "auto"
    ):

        logger.info("Doing size-based picking")

        from pyp.detect.tomo import picker
        area = picker.pick( 
                    name,
                    radius = parameters["tomo_spk_rad"],
                    pixelsize = parameters["scope_pixel"],
                    auto_binning = binning,
                    contract_times = parameters["tomo_spk_contract_times_3d"],
                    gaussian = parameters["tomo_spk_gaussian_3d"],
                    sigma = parameters["tomo_spk_sigma_3d"],
                    stdtimes_cont = parameters["tomo_spk_stdtimes_cont_3d"],
                    min_size = parameters["tomo_spk_min_size_3d"],
                    dilation = parameters["tomo_spk_dilation_3d"],
                    radius_times = parameters["tomo_spk_radiustimes_3d"],
                    inhibit = parameters["tomo_spk_inhibit_3d"],
                    detection_width = parameters["tomo_spk_detection_width_3d"],
                    stdtimes_filt = parameters["tomo_spk_stdtimes_filt_3d"],
                    remove_edge = parameters["tomo_spk_remove_edge_3d"],
                    show = False,
                    use_kdtree = parameters["tomo_spk_dilation_3d_kdtree"]
                    )

        # read and convert output to unbinned coordinates
        coordinates = imod.coordinates_from_mod_file(f"{name}.spk").astype('float')
        if coordinates.size > 0:
            coordinates *= binning
            coordinates = np.hstack( ( coordinates.copy(), unbinned_spike_radius * np.ones((coordinates.shape[0],1)) ) )
        else:
            logger.warning("No particles were detected")

        # prepare scores for display
        
        # calculate contamination contours using gradient magnitude
        from scipy import ndimage
        gradient = ndimage.gaussian_gradient_magnitude(area.astype('float'), sigma=.25)
        if gradient.max() - gradient.min() > np.finfo(float).eps:
            # contamination detection runs on a contracted volume, so bring the labels
            # back to the size of the tomogram used for display
            display_shape = tuple(reversed(get_image_dimensions("bp.mrc")))
            if gradient.shape != display_shape:
                gradient = ndimage.zoom(
                    gradient,
                    [ target / current for target, current in zip(display_shape, gradient.shape) ],
                    order=1,
                )
            mrc.write((( gradient - gradient.min() ) / ( gradient.max() - gradient.min() ))[::-1,:,:], "area.mrc")
            plot.tomo_slicer_gif( "bp.mrc", name + '.webp', flipyz=True, clipping=True, labels='area.mrc', threshold=0.5 )
        else:
            plot.tomo_slicer_gif( "bp.mrc", name + '.webp', flipyz=True, clipping=True )
        os.rename(name + '_rec.webp', name + '_score.webp')

    elif parameters.get("tomo_pick_method") == "pytom":

        assert os.path.exists(project_params.resolve_path(parameters.get('tomo_pick_pytom_template'))), "Please provide a valid template"
        
        external_template = parameters['tomo_pick_pytom_template']
        assert os.path.exists(external_template), f"Cannot find {external_template}"
        template = "pytom_template.mrc"

        invert = ""
        if parameters.get("tomo_pick_pytom_template_invert"):
            invert = "--invert "

        mirror = ""
        if parameters.get("tomo_pick_pytom_template_mirror"):
            invert = "--mirror "

        binned_pixel_size = (
            float(parameters["scope_pixel"])
            * float(parameters["data_bin"])
            * float(parameters["tomo_rec_binning"])
        )
        model_box_size = int(mrc.readHeaderFromFile(external_template)["nx"])
        model_pixel_size = float(mrc.readHeaderFromFile(external_template)["xlen"]) / float(
            model_box_size
        )
        model_box_length = model_box_size * model_pixel_size

        radius_in_binned_pixels = int(parameters["tomo_pick_rad"] / binned_pixel_size)

        if parameters.get("tomo_pick_pytom_template_size") > 0:
            template_size = parameters.get("tomo_pick_pytom_template_size")
        else:
            template_size = int(math.ceil(model_box_length / binned_pixel_size /2.)*2)    
            
        assert model_pixel_size < binned_pixel_size, f"Input map should have has smaller voxel size than the output template ({model_pixel_size} > {binned_pixel_size})"

        """
        usage: pytom_create_template.py [-h] -i INPUT_MAP [-o OUTPUT_FILE] [--input-voxel-size-angstrom INPUT_VOXEL_SIZE_ANGSTROM] --output-voxel-size-angstrom OUTPUT_VOXEL_SIZE_ANGSTROM [--center] [--low-pass LOW_PASS]
                                        [-b BOX_SIZE] [--invert] [-m] [--log LOG]

        Generate template from MRC density. -- Marten Chaillet (@McHaillet)

        options:
        -h, --help            show this help message and exit
        -i INPUT_MAP, --input-map INPUT_MAP
                                Map to generate template from; MRC file.
        -o OUTPUT_FILE, --output-file OUTPUT_FILE
                                Provide path to write output, needs to end in .mrc . If not provided file is written to current directory in the following format: template_{input_map.stem}_{voxel_size}A.mrc
        --input-voxel-size-angstrom INPUT_VOXEL_SIZE_ANGSTROM
                                Voxel size of input map, in Angstrom. If not provided will be read from MRC input (so make sure it is annotated correctly!).
        --output-voxel-size-angstrom OUTPUT_VOXEL_SIZE_ANGSTROM
                                Output voxel size of the template, in Angstrom. Needs to be equal to the voxel size of the tomograms for template matching. Input map will be downsampled to this spacing.
        --center              Set this flag to automatically center the density in the volume by measuring the center of mass.
        --low-pass LOW_PASS   Apply a low pass filter to this resolution, in Angstrom. By default a low pass filter is applied to a resolution of (2 * output_spacing_angstrom) before downsampling the input volume.
        -b BOX_SIZE, --box-size BOX_SIZE
                                Specify a desired size for the output box of the template. Only works if it is larger than the downsampled box size of the input.
        --invert              Multiply template by -1. WARNING: not needed if ctf with defocus is already applied!
        -m, --mirror          Mirror the final template before writing to disk.
        --log LOG             Can be set to `info` or `debug`
        """

        # build template mask
        template_mask = "template_mask.mrc"
        command = f"{get_pytom_path()} pytom_create_template.py --box-size {template_size} --input-map {external_template} --output-file {template} --input-voxel-size-angstrom {model_pixel_size} --output-voxel-size-angstrom {binned_pixel_size} --center {invert} {mirror}"
        local_run.stream_shell_command(command=command)

        assert os.path.exists(template), f"Template {template} was not created successfully."

        """
        usage: pytom_create_mask.py [-h] -b BOX_SIZE [-o OUTPUT_FILE]
                                    [--voxel-size VOXEL_SIZE] -r RADIUS
                                    [--radius-minor1 RADIUS_MINOR1]
                                    [--radius-minor2 RADIUS_MINOR2] [-s SIGMA]

        Create a mask for template matching. -- Marten Chaillet (@McHaillet)

        options:
        -h, --help            show this help message and exit
        -b BOX_SIZE, --box-size BOX_SIZE
                                Shape of square box for the mask.
        -o OUTPUT_FILE, --output-file OUTPUT_FILE
                                Provide path to write output, needs to end in .mrc .If
                                not provided file is written to current directory in
                                the following format:
                                ./mask_b[box_size]px_r[radius]px.mrc
        --voxel-size VOXEL_SIZE
                                Provide a voxel size to annotate the MRC (currently
                                not used for any mask calculation).
        -r RADIUS, --radius RADIUS
                                Radius of the spherical mask in number of pixels. In
                                case minor1 and minor2 are provided, this will be the
                                radius of the ellipsoidal mask along the x-axis.
        --radius-minor1 RADIUS_MINOR1
                                Radius of the ellipsoidal mask along the y-axis in
                                number of pixels.
        --radius-minor2 RADIUS_MINOR2
                                Radius of the ellipsoidal mask along the z-axis in
                                number of pixels.
        -s SIGMA, --sigma SIGMA
                                Sigma of gaussian drop-off around the mask edges in
                                number of pixels. Values in the range from 0.5-1.0 are
                                usually sufficient for tomograms with 20A-10A voxel
                                sizes.
        """
        
        # build template mask
        template_mask = "template_mask.mrc"
        
        if parameters["tomo_pick_pytom_mask_method"] == "auto":
            logger.info("Using pytom_create_mask.py to create template mask")
            command = f"{get_pytom_path()} pytom_create_mask.py --box-size {template_size} --output-file {template_mask} --radius {radius_in_binned_pixels} --voxel-size {binned_pixel_size} --sigma {parameters['tomo_pick_pytom_mask_sigma']}"
            local_run.stream_shell_command(command=command)
        elif parameters["tomo_pick_pytom_mask_method"] == "file":
            logger.info(f"Using provided template mask file: {parameters['tomo_pick_pytom_mask_file']}")
            mask_file = project_params.resolve_path(parameters["tomo_pick_pytom_mask_file"])
            command = f"{get_imod_path()}/bin/matchvol -size {template_size},{template_size},{template_size} -3dxform 1,0,0,0,0,1,0,0,0,0,1,0 '{mask_file}' {template_mask}; rm -f {template_mask}~"
            local_run.run_shell_command(command=command)

        # initialize and transfer files from project directory if needed
        os.makedirs("pytom", exist_ok=True)

        debug_folder = os.path.join( current_path, "pytom" )
        os.makedirs( debug_folder, exist_ok=True )

        # attempt to retrieve existing results
        from pathlib import Path
        if parameters.get("tomo_pick_pytom_use_existing_scores"):
            for path in Path(debug_folder).rglob(f'{name}*.*'):
                logger.debug(f"Retrieving existing {path}")
                shutil.copy2( path, Path(os.getcwd())/"pytom" )
        
        if not os.path.exists( os.path.join("pytom", name + "_scores.mrc")):

            """
            usage: pytom_match_template.py [-h] -t TEMPLATE -v TOMOGRAM [-d DESTINATION]
                                        -m MASK
                                        [--non-spherical-mask NON_SPHERICAL_MASK]
                                        [--particle-diameter PARTICLE_DIAMETER]
                                        [--angular-search ANGULAR_SEARCH]
                                        [--z-axis-rotational-symmetry Z_AXIS_ROTATIONAL_SYMMETRY]
                                        [-s VOLUME_SPLIT VOLUME_SPLIT VOLUME_SPLIT]
                                        [--search-x SEARCH_X SEARCH_X]
                                        [--search-y SEARCH_Y SEARCH_Y]
                                        [--search-z SEARCH_Z SEARCH_Z]
                                        [--tomogram-mask TOMOGRAM_MASK]
                                        [-a TILT_ANGLES [TILT_ANGLES ...]]
                                        [--per-tilt-weighting PER_TILT_WEIGHTING]
                                        [--voxel-size-angstrom VOXEL_SIZE_ANGSTROM]
                                        [--low-pass LOW_PASS] [--high-pass HIGH_PASS]
                                        [--dose-accumulation DOSE_ACCUMULATION]
                                        [--defocus DEFOCUS]
                                        [--amplitude-contrast AMPLITUDE_CONTRAST]
                                        [--spherical-aberration SPHERICAL_ABERRATION]
                                        [--voltage VOLTAGE] [--phase-shift PHASE_SHIFT]
                                        [--tomogram-ctf-model {phase-flip}]
                                        [--defocus-handedness {-1,0,1}]
                                        [--spectral-whitening SPECTRAL_WHITENING]
                                        [-r RANDOM_PHASE_CORRECTION]
                                        [--half-precision HALF_PRECISION]
                                        [--rng-seed RNG_SEED]
                                        [--relion5-tomograms-star RELION5_TOMOGRAMS_STAR]
                                        -g GPU_IDS [GPU_IDS ...] [--log LOG]

            Run template matching. -- Marten Chaillet (@McHaillet)

            options:
            -h, --help            show this help message and exit

            Template, search volume, and output:
            -t TEMPLATE, --template TEMPLATE
                                    Template; MRC file. Object should match the contrast
                                    of the tomogram: if the tomogram has black ribosomes,
                                    the reference should be black.
                                    (pytom_create_template.py has an option to invert
                                    contrast)
            -v TOMOGRAM, --tomogram TOMOGRAM
                                    Tomographic volume; MRC file.
            -d DESTINATION, --destination DESTINATION
                                    Folder to store the files produced by template
                                    matching.

            Mask:
            -m MASK, --mask MASK  Mask with same box size as template; MRC file.
            --non-spherical-mask NON_SPHERICAL_MASK
                                    Flag to set when the mask is not spherical. It adds
                                    the required computations for non-spherical masks and
                                    roughly doubles computation time.

            Angular search:
            --particle-diameter PARTICLE_DIAMETER
                                    Provide a particle diameter (in Angstrom) to
                                    automatically determine the angular sampling using the
                                    Crowther criterion. For the max resolution, (2 * pixel
                                    size) is used unless a low-pass filter is specified,
                                    in which case the low-pass resolution is used. For
                                    non-globular macromolecules choose the diameter along
                                    the longest axis.
            --angular-search ANGULAR_SEARCH
                                    This option overrides the angular search calculation
                                    from the particle diameter. If given a float it will
                                    generate an angle list with healpix for Z1 and X1 and
                                    linear search for Z2. The provided angle will be used
                                    as the maximum for the linear search and for the mean
                                    angle difference from healpix.Alternatively, a .txt
                                    file can be provided with three Euler angles (in
                                    radians) per line that define the angular search.
                                    Angle format is ZXZ anti-clockwise (see: https://www.c
                                    cpem.ac.uk/user_help/rotation_conventions.php).
            --z-axis-rotational-symmetry Z_AXIS_ROTATIONAL_SYMMETRY
                                    Integer value indicating the rotational symmetry of
                                    the template around the z-axis. The length of the
                                    rotation search will be shortened through division by
                                    this value. Only works for template symmetry around
                                    the z-axis.

            Volume control:
            -s VOLUME_SPLIT VOLUME_SPLIT VOLUME_SPLIT, --volume-split VOLUME_SPLIT VOLUME_SPLIT VOLUME_SPLIT
                                    Split the volume into smaller parts for the search,
                                    can be relevant if the volume does not fit into GPU
                                    memory. Format is x y z, e.g. --volume-split 1 2 1
            --search-x SEARCH_X SEARCH_X
                                    Start and end indices of the search along the x-axis,
                                    e.g. --search-x 10 490
            --search-y SEARCH_Y SEARCH_Y
                                    Start and end indices of the search along the y-axis,
                                    e.g. --search-x 10 490
            --search-z SEARCH_Z SEARCH_Z
                                    Start and end indices of the search along the z-axis,
                                    e.g. --search-x 30 230
            --tomogram-mask TOMOGRAM_MASK
                                    Here you can provide a mask for matching with
                                    dimensions (in pixels) equal to the tomogram. If a
                                    subvolume only has values <= 0 for this mask it will
                                    be skipped.

            Filter control:
            -a TILT_ANGLES [TILT_ANGLES ...], --tilt-angles TILT_ANGLES [TILT_ANGLES ...]
                                    Tilt angles of the tilt-series, either the minimum and
                                    maximum values of the tilts (e.g. --tilt-angles -59.1
                                    60.1) or a .rawtlt/.tlt file with all the angles (e.g.
                                    --tilt-angles tomo101.rawtlt). In case all the tilt
                                    angles are provided a more elaborate Fourier space
                                    constraint can be used
            --per-tilt-weighting PER_TILT_WEIGHTING
                                    Flag to activate per-tilt-weighting, only makes sense
                                    if a file with all tilt angles have been provided. In
                                    case not set, while a tilt angle file is provided, the
                                    minimum and maximum tilt angle are used to create a
                                    binary wedge. The base functionality creates a fanned
                                    wedge where each tilt is weighted by cos(tilt_angle).
                                    If dose accumulation and CTF parameters are provided
                                    these will all be incorporated in the tilt-weighting.
            --voxel-size-angstrom VOXEL_SIZE_ANGSTROM
                                    Voxel spacing of tomogram/template in angstrom, if not
                                    provided will try to read from the MRC files. Argument
                                    is important for band-pass filtering!
            --low-pass LOW_PASS   Apply a low-pass filter to the tomogram and template.
                                    Generally desired if the template was already filtered
                                    to a certain resolution. Value is the resolution in A.
            --high-pass HIGH_PASS
                                    Apply a high-pass filter to the tomogram and template
                                    to reduce correlation with large low frequency
                                    variations. Value is a resolution in A, e.g. 500 could
                                    be appropriate as the CTF is often incorrectly
                                    modelled up to 50nm.
            --dose-accumulation DOSE_ACCUMULATION
                                    Here you can provide a file that contains the
                                    accumulated dose at each tilt angle, assuming the same
                                    ordering of tilts as the tilt angle file. Format
                                    should be a .txt file with on each line a dose value
                                    in e-/A2.
            --defocus DEFOCUS     Here you can provide an IMOD defocus (.defocus) file
                                    (version 2 or 3) , a text (.txt) file with a single
                                    defocus value per line (in μm), or a single defocus
                                    value (in μm). The value(s), together with the other
                                    ctf parameters (amplitude contrast, voltage, spherical
                                    abberation), will be used to create a 3D CTF weighting
                                    function. IMPORTANT: if you provide this, the input
                                    template should not be modulated with a CTF
                                    beforehand. If it is a reconstruction it should
                                    ideally be Wiener filtered.
            --amplitude-contrast AMPLITUDE_CONTRAST
                                    Amplitude contrast fraction for CTF.
            --spherical-aberration SPHERICAL_ABERRATION
                                    Spherical aberration for CTF in mm.
            --voltage VOLTAGE     Voltage for CTF in keV.
            --phase-shift PHASE_SHIFT
                                    Phase shift (in degrees) for the CTF to model phase
                                    plates.
            --tomogram-ctf-model {phase-flip}
                                    Optionally, you can specify if and how the CTF was
                                    corrected during reconstruction of the input tomogram.
                                    This allows match-pick to match the weighting of the
                                    template to the tomogram. Not using this option is
                                    appropriate if the CTF was left uncorrected in the
                                    tomogram. Option 'phase-flip' : appropriate for IMOD's
                                    strip-based phase flipping or reconstructions
                                    generated with novaCTF/3dctf.
            --defocus-handedness {-1,0,1}
                                    Specify the defocus handedness for defocus gradient
                                    correction of the CTF in each subvolumes. The more
                                    subvolumes in x and z, the finer the defocus gradient
                                    will be corrected, at the cost of increased computing
                                    time. It will only have effect for very clean and
                                    high-resolution data, such as isolated macromolecules.
                                    IMPORTANT: only works in combination with --volume-
                                    split ! A value of 0 means no defocus gradient
                                    correction (default), 1 means correction assuming
                                    correct handedness (as specified in Pyle and Zianetti
                                    (2021)), -1 means the handedness will be inverted. If
                                    uncertain better to leave off as an inverted
                                    correction might hamper results.
            --spectral-whitening SPECTRAL_WHITENING
                                    Calculate a whitening filtering from the power
                                    spectrum of the tomogram; apply it to the tomogram
                                    patch and template. Effectively puts more weight on
                                    high resolution features and sharpens the correlation
                                    peaks.

            Additional options:
            -r RANDOM_PHASE_CORRECTION, --random-phase-correction RANDOM_PHASE_CORRECTION
                                    Run template matching simultaneously with a phase
                                    randomized version of the template, and subtract this
                                    'noise' map from the final score map. For this method
                                    please see STOPGAP as a reference:
                                    https://doi.org/10.1107/S205979832400295X .
            --half-precision HALF_PRECISION
                                    Return and save all output in float16 instead of the
                                    default float32
            --rng-seed RNG_SEED   Specify a seed for the random number generator used
                                    for phase randomization for consistent results!
            --relion5-tomograms-star RELION5_TOMOGRAMS_STAR
                                    Here, you can provide a path to a RELION5
                                    tomograms.star file (for example from a tomogram
                                    reconstruction job). pytom-match-pick will fetch all
                                    the tilt-series metadata from this file and overwrite
                                    all other metadata options.

            Device control:
            -g GPU_IDS [GPU_IDS ...], --gpu-ids GPU_IDS [GPU_IDS ...]
                                    GPU indices to run the program on.

            Logging/debugging:
            --log LOG             Can be set to `info` or `debug`
            """

            if get_verbose_level(parameters) < logging.INFO:
                options = " --log debug"
            else:
                options = " --log info"
                
            if parameters["tomo_pick_pytom_spectral_whitening"]:
                options += " --spectral-whitening"
                
            if parameters["tomo_pick_pytom_random_phase_correction"]:
                options += " --random-phase-correction"
                
            if len(parameters["tomo_pick_pytom_volume_split"]):
                options += f" --volume-split {parameters['tomo_pick_pytom_volume_split']} --defocus-handedness {parameters['tomo_pick_pytom_defocus_handedness']}"
                
            if parameters["tomo_pick_pytom_rng_seed"] != 0:
                options += f" --rng-seed {parameters['tomo_pick_pytom_rng_seed']}"
            
            if len(parameters["tomo_pick_pytom_search_x"]):
                options += f" --search-x {parameters['tomo_pick_pytom_search_x']}"

            if len(parameters["tomo_pick_pytom_search_y"]):
                options += f" --search-x {parameters['tomo_pick_pytom_search_y']}"

            if len(parameters["tomo_pick_pytom_search_z"]):
                options += f" --search-x {parameters['tomo_pick_pytom_search_z']}"
                            
            if parameters["tomo_pick_pytom_half_precision"]:
                options += " --half-precision"

            if parameters.get("tomo_pick_pytom_tomogram_ctf_model") != "none":
                options += f" --tomogram-ctf-model {parameters.get('tomo_pick_pytom_tomogram_ctf_model')} "

            with open(name+"_mean_defocus.txt") as inf:
                defocus_in_nm = float(inf.read()) / 10000.
            
            voxel_size = parameters["scope_pixel"] * parameters["data_bin"] * parameters["tomo_rec_binning"]

            assert get_image_dimensions(template) == get_image_dimensions(template_mask), f"Template and template mask should have the same dimensions, but got {get_image_dimensions(template)} and {get_image_dimensions(template_mask)}"

            command = f"{get_pytom_path()} pytom_match_template.py -t {template} --mask {template_mask} -v {name}.rec -d pytom/ --particle-diameter {2*parameters.get('tomo_pick_rad')} --voxel-size-angstrom {voxel_size} -a {name}.rawtlt --low-pass {parameters['tomo_pick_pytom_low_pass']} --high-pass {parameters['tomo_pick_pytom_high_pass']} --defocus {defocus_in_nm} --amplitude {parameters['scope_wgh']} --spherical {parameters['scope_cs']} --voltage {parameters['scope_voltage']} -g {get_gpu_ids(parameters,base_zero=True,separator=' ')} {options}"
            local_run.stream_shell_command(command=command)

            """
            usage: pytom_estimate_roc.py [-h] -j JOB_FILE -n NUMBER_OF_PARTICLES [--particle-diameter PARTICLE_DIAMETER] [--bins BINS] [--gaussian-peak GAUSSIAN_PEAK] [--force-peak] [--crop-plot] [--show-plot] [--log LOG] [--ignore_tomogram_mask]

            Estimate ROC curve from TMJob file. -- Marten Chaillet (@McHaillet)

            options:
            -h, --help            show this help message and exit
            -j, --job-file JOB_FILE
                                    JSON file that contain all data on the template matching job, written out by pytom_match_template.py in the destination path.
            -n, --number-of-particles NUMBER_OF_PARTICLES
                                    The number of particles to extract and estimate the ROC on, recommended is to multiply the expected number of particles by 3.
            --particle-diameter PARTICLE_DIAMETER
                                    Particle diameter of the template in Angstrom. It is used during extraction to remove areas around peaks to prevent double extraction. If not previously specified, this option is required. If specified in pytom_match_template, this is optional and can be used
                                    to overwrite it, which might be relevant for strongly elongated particles--where the angular sampling should be determined using its long axis but the extraction mask should use its short axis.
            --bins BINS           Number of bins for the histogram to fit Gaussians on.
            --gaussian-peak GAUSSIAN_PEAK
                                    Expected index of the histogram peak of the Gaussian fitted to the particle population.
            --force-peak          Force the particle peak to the provided peak index.
            --crop-plot           Flag to crop the plot relative to the height of the particle population.
            --show-plot           Flag to use a pop-up window for the plot instead of writing it to the location of the job file.
            --log LOG             Can be set to `info` or `debug`
            --ignore_tomogram_mask
                                    Flag to ignore the TM job tomogram mask. Useful if the scores mrc looks reasonable, but this finds 0 particles
            """
            command = f"{get_pytom_path()} pytom_estimate_roc.py --job-file pytom/{name}_job.json --number-of-particles {3*parameters['tomo_pick_pytom_number_of_particles']} --bins 16 --crop-plot"
            local_run.stream_shell_command(command=command)

            # save scores by default
            for file in [ "_scores.mrc", "_job.json", "_roc.svg", "_angles.mrc"]:
                shutil.copy2( os.path.join( os.getcwd(), "pytom", name + file ), debug_folder )
                logger.debug(f"Saving {name + file} to {debug_folder}")

        """
        usage: pytom_extract_candidates.py [-h] -j JOB_FILE [--tomogram-mask TOMOGRAM_MASK] [--ignore_tomogram_mask] -n NUMBER_OF_PARTICLES [--number-of-false-positives NUMBER_OF_FALSE_POSITIVES] [--particle-diameter PARTICLE_DIAMETER] [-c CUT_OFF] [--tophat-filter]
                                        [--tophat-connectivity TOPHAT_CONNECTIVITY] [--relion5-compat] [--log LOG] [--tophat-bins TOPHAT_BINS] [--plot-bins PLOT_BINS]

        Run candidate extraction. -- Marten Chaillet (@McHaillet)

        options:
        -h, --help            show this help message and exit
        -j, --job-file JOB_FILE
                                JSON file that contain all data on the template matching job, written out by pytom_match_template.py in the destination path.
        --tomogram-mask TOMOGRAM_MASK
                                Here you can provide a mask for the extraction with dimensions (in pixels) equal to the tomogram. All values in the mask that are smaller or equal to 0 will be removed, all values larger than 0 are considered regions of interest. It can be used to extract
                                annotations only within a specific cellular region. If the job was run with a tomogram mask, this file will be used instead of the job mask
        --ignore_tomogram_mask
                                Flag to ignore the input and TM job tomogram mask. Useful if the scores mrc looks reasonable, but this finds 0 particles to extract
        -n, --number-of-particles NUMBER_OF_PARTICLES
                                Maximum number of particles to extract from tomogram.
        --number-of-false-positives NUMBER_OF_FALSE_POSITIVES
                                Number of false positives to determine the false alarm rate. Here one can increase the recall of the particle of interest at the expense of more false positives. The default value of 1 is recommended for particles that can be distinguished well from the
                                background (high specificity). The value can also be set between 0 and 1 to make the cut-off more restrictive.
        --particle-diameter PARTICLE_DIAMETER
                                Particle diameter of the template in Angstrom. It is used during extraction to remove areas around peaks to prevent double extraction. If not previously specified, this option is required. If specified in pytom_match_template, this is optional and can be used
                                to overwrite it, which might be relevant for strongly elongated particles--where the angular sampling should be determined using its long axis but the extraction mask should use its short axis.
        -c, --cut-off CUT_OFF
                                Override automated extraction cutoff estimation and instead extract the number-of-particles down to this LCCmax value. Setting to 0 will keep extracting until number-of-particles, or until there are no positive values left in the score map. Values larger than
                                1 make no sense as the correlation cannot be higher than 1.
        --tophat-filter       Attempt to filter only sharp correlation peaks with a tophat transform
        --tophat-connectivity TOPHAT_CONNECTIVITY
                                Set kernel connectivity for ndimage binary structure used for the tophat transform. Integer value in range 1-3. 1 is the most restrictive, 3 the least restrictive. Generally recommended to leave at 1.
        --relion5-compat      Write out centered coordinates in Angstrom for RELION5.
        --log LOG             Can be set to `info` or `debug`
        --tophat-bins TOPHAT_BINS
                                Number of bins to use in the histogram of occurences in the tophat transform code (for both the estimation and the plotting).
        --plot-bins PLOT_BINS
                                Number of bins to use for the occurences vs LCC_max plot.      
        """
        
        options = ""        
        if not parameters['tomo_pick_pytom_estimate_cutoff']:
            options += f" --cut-off {parameters['tomo_pick_pytom_cutoff']}"
        
        if parameters['tomo_pick_pytom_tophat']:
            options += f" --tophat-filter --tophat-connectivity {parameters['tomo_pick_pytom_tophat_connectivity']}"

        command = f"{get_pytom_path()} pytom_extract_candidates.py --job-file pytom/{name}_job.json --number-of-particles {parameters['tomo_pick_pytom_number_of_particles']} --number-of-false-positives {parameters['tomo_pick_pytom_number_of_false_positives']} {options}"
        local_run.stream_shell_command(command=command)
        
        for file in [ "_extraction_graph.svg", "_particles.star" ]:
            if os.path.exists(os.path.join( os.getcwd(), "pytom", name + file)):
                logger.debug(f"Saving {name+file} to {debug_folder}")
                shutil.copy2( os.path.join( os.getcwd(), "pytom", name + file), debug_folder )

        # parse output from star file
        results_file = os.path.join( "pytom", f"{name}_particles.star" )
        assert os.path.exists(results_file), f"Pytom's output file {results_file} is missing"
        results = pyp_metadata.parse_star(results_file)
        if len(results):
            coordinates = results[['rlnCoordinateX','rlnCoordinateY','rlnCoordinateZ']].to_numpy(dtype='float')
            radius_in_pixels = parameters['tomo_pick_rad'] / parameters['scope_pixel']
            coordinates = np.hstack( ( coordinates.copy()[:,[0,2,1]] * binning, radius_in_pixels * np.ones((coordinates.shape[0],1)) ) )

            normals = results[['rlnAngleRot','rlnAngleTilt','rlnAnglePsi']].to_numpy(dtype='float')
            np.savetxt( f"{name}_normals.txt", normals)

        # prepare scores for display
        current_dir = os.getcwd()
        os.chdir("pytom")
        scores_file = name + "_scores.mrc"
        if parameters["tomo_pick_pytom_half_precision"]:
            command = f"{get_imod_path()}/bin/newstack -quiet -mode 2 {scores_file} {scores_file}~; mv {scores_file}~ {scores_file}"
            local_run.run_shell_command(command)
        scores_webp_file = scores_file.replace(".mrc","_bw_rec.webp")
        plot.tomo_slicer_gif( scores_file, scores_webp_file, flipyz=True, clipping=False )
        plot.false_color(scores_webp_file, os.path.join( current_dir, name + '_score.webp'))
        os.chdir(current_dir)

    elif parameters.get("tomo_pick_method") == "warp":

        from pyp.detect.warp_tm import run_warp_template_match

        box, scores, angles = run_warp_template_match(name, parameters, current_path)
        if len(box):
            # box is (x, y, thickness) in binned voxels; spike coordinates are unbinned
            radius_in_pixels = parameters['tomo_pick_rad'] / parameters['scope_pixel']
            coordinates = np.hstack( ( box * binning, radius_in_pixels * np.ones((box.shape[0],1)) ) )
            if angles is not None:
                # same .rec file frame and RELION convention as pytom normals
                np.savetxt( f"{name}_normals.txt", angles)
        elif os.path.exists(f"{name}_normals.txt"):
            os.remove(f"{name}_normals.txt")

    # 4. import
    elif ( parameters.get("tomo_spk_method") == "import" or parameters.get("tomo_pick_method") == "import" ) and os.path.exists(f"{name}.spk"):

        logger.info("Importing particle coordinates from .spk file")

        # read and convert output to unbinned coordinates
        coordinates = imod.coordinates_from_mod_file(f"{name}.spk").astype('float')
        if coordinates.size > 0:
            coordinates *= binning
            if coordinates.shape[1] == 5:
                if parameters["tomo_spk_files_flip"]:
                    coordinates = coordinates.copy()[:,[0,2,1,4]]
                else:
                    coordinates = coordinates.copy()[:,[0,1,2,4]]    
            else:
                if parameters["tomo_spk_files_flip"]:
                    coordinates = np.hstack( ( coordinates.copy()[:,[0,2,1]], unbinned_spike_radius * np.ones((coordinates.shape[0],1)) ) )
                else:
                    coordinates = np.hstack( ( coordinates.copy()[:,[0,1,2]], unbinned_spike_radius * np.ones((coordinates.shape[0],1)) ) )
        else:
            logger.warning("No particles were imported")

        try:
            os.remove(f"{name}.spk")
        except:
            pass

    # fulltilt
    elif parameters["micromon_block"] == "tomo-fulltilt-eval":

        pyp_dir = os.environ["PYP_DIR"]

        # retireve weights
        symlink_force(f"{pyp_dir}/external/fulltilt/weights", "weights")

        # retrieve configuration file
        os.makedirs("configs", exist_ok=True)
        shutil.copy2(f"{pyp_dir}/external/fulltilt/configs/cfg_cryo.py", "configs")
        """
        modelname = 'fulltilt'
        backbone = 'swin_T_224_1k'
        position_embedding = 'sine'
        pe_temperatureH = 20
        pe_temperatureW = 20
        return_interm_indices = [1, 2, 3]
        enc_layers = 6
        dec_layers = 6
        dim_feedforward = 2048
        hidden_dim = 256
        dropout = 0.0
        nheads = 8
        num_queries = 900
        num_feature_levels = 4
        enc_n_points = 4
        dec_n_points = 4
        transformer_activation = 'relu'
        num_select = 900
        max_prompt_len = 256
        """

        # save tilt-series as npy, dropping excluded tilts so angles and channels match
        tiltseries = mrc.read(f"{name}_bin.ali")
        exclude_indexes = _excluded_tilt_indexes_0based(name=name, tilt_options=tilt_options)
        tiltseries, fulltilt_angles = _filter_tilts_for_fulltilt(
            tiltseries, tilt_angles, exclude_indexes, series_label=name
        )
        np.save(f"{name}_tiltseries.npy", tiltseries)
        # companion angle file for Fulltilt only; do not overwrite project {name}.tlt
        np.savetxt(f"{name}_fulltilt.tlt", fulltilt_angles, fmt="%.2f")

        # copy prompts to working directory
        train_prompts = glob.glob(os.path.join(project_path, "train", "*_prompts.npy"))
        for prompt_file in train_prompts:
            shutil.copy2(prompt_file, os.getcwd())

        # otherwise build prompts from the upstream particles sent by the website
        if not train_prompts:
            _write_fulltilt_prompts_from_particles(name, current_path, project_path, binning)

        if not os.path.exists(f"{name}_prompts.npy"):
            prompts_tiltseries = sorted(glob.glob('*_prompts.npy'))  # IMPORTANT: deterministic
            if not prompts_tiltseries:
                raise FileNotFoundError(
                    f"No Fulltilt prompt files (*_prompts.npy) found for {name}."
                )
            prompts_tiltseries_name = prompts_tiltseries[0].split('_prompts.npy')[0]
            prompt_tiltseries = mrc.read(
                os.path.join(project_path, "mrc", f"{prompts_tiltseries_name}_bin.ali")
            )
            prompt_dimensions = get_image_dimensions(
                os.path.join(project_path, "mrc", f"{prompts_tiltseries_name}.rec")
            )
            # Preserve MRC header order (nx, ny, nz); ny is tomogram depth.
            np.save("prompts_dimensions.npy", prompt_dimensions)
            prompt_angles, prompt_excludes = _load_tilt_angles_and_excludes_for_series(
                prompts_tiltseries_name, project_path
            )
            prompt_tiltseries, prompt_angles = _filter_tilts_for_fulltilt(
                prompt_tiltseries,
                prompt_angles,
                prompt_excludes,
                series_label=prompts_tiltseries_name,
            )
            np.save("prompts_tiltseries.npy", prompt_tiltseries)
            np.savetxt("prompts_fulltilt.tlt", prompt_angles, fmt="%.2f")
            os.rename(prompts_tiltseries_name + '_prompts.npy', 'prompts.npy')
        else:
            shutil.copy2(f"{name}_prompts.npy", 'prompts.npy')

        fulltilt_path = f"{pyp_dir}/external/fulltilt/.pixi/envs/default"

        # Particle diameter in binned tomogram pixels.
        diameter = int(
            2 * parameters["tomo_pick_rad"]
            / parameters["scope_pixel"]
            / parameters["tomo_rec_binning"]
            / parameters["data_bin"]
        )

        # IMPORTANT: Preserve unbinned image x/y for the downstream extraction boundary checks.
        fulltilt_nx, fulltilt_ny, fulltilt_nz = get_image_dimensions(f"{name}.rec")

        # use user-provided weights, if available
        checkpoint_path = "weights/fulltilt.pth"
        if parameters.get("detect_fulltilt_ref"):
            checkpoint_path = project_params.resolve_path(parameters["detect_fulltilt_ref"])
            if not os.path.exists(checkpoint_path):
                raise FileNotFoundError(f"Trained model not found: {checkpoint_path}")

        # use user-provided model configuration, if available
        config_file = "configs/cfg_cryo.py"
        if parameters.get("detect_fulltilt_config"):
            config_file = project_params.resolve_path(parameters["detect_fulltilt_config"])
            if not os.path.exists(config_file):
                raise FileNotFoundError(f"Model configuration not found: {config_file}")

        fulltilt_args = [
            "python",
            f"{pyp_dir}/src/pyp/detect/tomo/atfulltilt.py",
            "--name", name,
            "--dimensions", f"{fulltilt_nx},{fulltilt_ny},{fulltilt_nz}",
            "--diameter", str(diameter),
            "--num_queries", str(parameters["detect_fulltilt_num_queries"]),
            "--nms_threshold", str(parameters["detect_fulltilt_nms_threshold"]),
            "--confidence_score_threshold",
            str(parameters["detect_fulltilt_confidence_score_threshold"]),
            "--checkpoint_path", checkpoint_path,
            "--config_file", config_file,
        ]
        if not parameters.get("detect_fulltilt_use_gpu"):
            fulltilt_args.extend(["--device", "cpu"])
        environment_setup = (
            f"export PATH={fulltilt_path}/bin:$PATH; "
            f"export PYTHONPATH={pyp_dir}/external/fulltilt:$PYTHONPATH; "
        )
        command = environment_setup + shlex.join(fulltilt_args)
        local_run.stream_shell_command(command)

        # read output coordinates
        output_coordinates_file = f"{name}_coordinates.npy"
        if not os.path.exists(output_coordinates_file):
            raise RuntimeError(
                f"Fulltilt did not produce the expected coordinate file: {output_coordinates_file}"
            )
        coordinates = np.load(output_coordinates_file)  # [N, 3]
        radii = np.full((coordinates.shape[0], 1), diameter / 2.0)  # [N, 1]
        coordinates = np.hstack((coordinates, radii))  # [N, 4]
        coordinates *= binning

    # 4. manual
    elif ( 
          ( parameters.get("tomo_spk_method") == "manual" and not virion_mode ) 
          or parameters.get("tomo_vir_method") == "manual" 
          or parameters.get("tomo_pick_method") == "manual" ):
        
        logger.info("Using manual picking")

        if os.path.exists( name + ".next" ):
            # read unbinned coordinates from website
            coordinates = np.loadtxt(f"{name}.next",ndmin=2,dtype='float')
            
            # clean up
            remote_next_file = os.path.join( current_path, 'next', name + '.next' )
            if os.path.exists(remote_next_file):
                os.remove(remote_next_file)
            if os.path.exists(name + ".next"):
                os.remove( name + ".next")

            # remove any previous virion coordinates since we are doing manual detection
            if os.path.exists(name + ".vir"):
                os.remove( name + ".vir")

    if virion_mode:
        
        # convert virion (unbinned) coordinates to pyp's .vir format, if needed
        if coordinates.size > 0 and not os.path.exists(f"{name}.vir"):
            pyp_coordinates = coordinates[:,[0,2,1,3]] / float(binning)
            pyp_coordinates[:,-1] /= float(parameters["tomo_vir_binn"])
            imod.coordinates_to_model_file( pyp_coordinates, f"{name}.vir", radius=binned_virion_radius )
        
        if (
            "tomo_vir_force" in parameters and parameters["tomo_vir_force"] or "tomo_srf_force" in parameters and parameters["tomo_srf_force"] or "detect_force" in parameters and parameters["detect_force"] 
            or parameters["micromon_block"] == "tomo-picking-closed"
            or parameters["micromon_block"] == "tomo-segmentation-closed"
            or parameters["micromon_block"] == "tomo-preprocessing"
            or parameters["micromon_block"] == "" and not os.path.exists(f"{name}.spk") # sessioms have no block name defined
        ):
            # Performs virion detection and/or spike detection
            process_virions(
                name, x, y, binning, tilt_angles, tilt_options, exclude_virions, parameters,
            )

        # read virion coordinates and convert to unbinned, if needed
        if coordinates.size == 0 and os.path.exists(f"{name}.vir"):
            coordinates = imod.coordinates_from_mod_file(f"{name}.vir").astype('float')
            coordinates *= binning
            coordinates[:,-1] *= parameters["tomo_vir_binn"]

        if coordinates.size > 0:
            if coordinates.shape[1] == 5:
                virion_coordinates = coordinates[:,[0,1,2,4]]
            else:
                virion_coordinates = coordinates

        # read spike coordinates and convert to unbinned, if needed
        if (
            parameters.get("tomo_srf_detect_method") != "none"
            or parameters.get("tomo_vir_detect_method") != "none"
        ):
            if os.path.exists(f"{name}.spk"):
                coordinates = imod.coordinates_from_mod_file("%s.spk" % name).astype('float')
                if coordinates.size > 0:
                    _, rec_z, _ = get_image_dimensions(f"{name}.rec")
                    coordinates[:,2] = rec_z - coordinates[:,2]
                    coordinates *= binning
                    coordinates = np.hstack( ( coordinates.copy(), unbinned_spike_radius * np.ones((coordinates.shape[0],1)) ) )
            else:
                coordinates = np.array([],dtype='float')

    elif surface_mode:

        # a surface with no position in the band writes no new .spk: drop the previous run's picks first
        if os.path.exists(f"{name}.spk"):
            os.remove(f"{name}.spk")

        autopick_template = "autopick_template.mrc"
        spike_size = parameters["tomo_ext_size"] if "tomo_ext_size" in parameters else 0

        # flip tomogram in yz
        command = f"{get_imod_path()}/bin/clip flipyz {name}.rec {name}_vir0000.rec"
        local_run.run_shell_command(command)

        # flipyz and convert to mode 2
        command = f"{get_imod_path()}/bin/clip flipyz {name}_seg.rec {name}_vir0000_binned_nad_seg.mrc~"
        local_run.run_shell_command(command)

        command = f"{get_imod_path()}/bin/newstack -quiet -mode 2 {name}_vir0000_binned_nad_seg.mrc~ {name}_vir0000_binned_nad_seg.mrc; rm -f {name}_vir0000_binned_nad_seg.mrc~"
        local_run.run_shell_command(command)
        
        _, _, virion_size = get_image_dimensions(name + "_vir0000.rec")
        band_width = parameters["tomo_vir_detect_band"] / parameters["scope_pixel"]
        
        detect_particles_from_surface(
            parameters=parameters,
            virion_name=name + "_vir0000",
            autopick_template=autopick_template,
            threshold=0.5,
            virion_size=virion_size,
            spk_pick_binning=1,
            tilt_angles=tilt_angles,
            spike_size=spike_size,
            virion_binning=1,
            band_width=band_width
        )

        # save all coordinates as .spk file
        if parameters["tomo_vir_detect_method"] != "none":

            # check if we have picked spikes for this virion
            virion_file = "%s_vir0000_cut.txt" % (name)
            spikes_in_virion = load_surface_spikes(virion_file)

            if parameters.get("tomo_vir_detect_method") == "mesh":
                spikes_in_virion[:, [0, 2]] = spikes_in_virion.copy()[:, [2, 0]]

            global_spike_coordinates = []
            
            # for all spikes in current virion
            for spike in range(spikes_in_virion.shape[0]):
            
                # extract local spike coordinates [0-479]
                spike_x, spike_y, spike_z = spikes_in_virion[spike, 3:6]

                # virion boxsize is supposed to be included in coordinates.txt
                virion_boxsize = spikes_in_virion[spike, 7]

                spike_X, spike_Y, spike_Z = spike_x, (virion_boxsize - spike_y), spike_z

                global_spike_coordinates.append( [spike_X, spike_Y, spike_Z] )

            if len(global_spike_coordinates) > 0:
                np.savetxt(f"{name}_all_spikes.txt", np.asarray(global_spike_coordinates,dtype='f'))
                command = (
                    f"{get_imod_path()}/bin/point2model -scat -sphere 10 -color 0,0,255 -input {name}_all_spikes.txt -output {name}.spk"
                )
                local_run.run_shell_command(command)
                os.remove(f"{name}_all_spikes.txt")

        if os.path.exists(f"{name}.spk"):
            coordinates = imod.coordinates_from_mod_file("%s.spk" % name).astype('float')

            if coordinates.size > 0:
                _, rec_z, _ = get_image_dimensions(f"{name}.rec")

                # coordinates *= binning
                # coordinates[:,0:2] = 512 - coordinates[:,0:2]
                coordinates *= ( parameters.get("tomo_rec_binning") )
                coordinates = np.hstack( ( coordinates.copy(), parameters.get("tomo_vir_detect_rad") * np.ones((coordinates.shape[0],1)) ) )
            # coordinates = coordinates.copy()[:,[1,0,2,3]]
        else:
            coordinates = np.array([],dtype='float')

        # cleanup unnecesary files
        [ os.remove(i) for i in [ name + "_vir0000.rec" ] if os.path.exists(i) ]
            
    if ( spike_mode or surface_mode ) and coordinates.size > 0:
        if coordinates.shape[1] == 5:
            spike_coordinates = coordinates[:,[0,1,2,4]]
        else:
            spike_coordinates = coordinates
        pyp_coordinates = spike_coordinates[:,[0,2,1,3]] / binning
        imod.coordinates_to_model_file( pyp_coordinates, f"{name}.spk", radius=binned_spike_radius)

    # generate *_volumes.txt file and extract particles, if needed
    # Fulltilt picking still needs the per-tilt-series _vir0000.txt metadata even when
    # sub-volume extraction is off; otherwise merge writes an empty _original_volumes.txt
    write_volumes_metadata = parameters.get("micromon_block") in ("tomo-fulltilt-eval", "tomo-easymode-eval")
    if (
        os.path.isfile("%s.spk" % name)
        or os.path.isfile("%s.txt" % name)
        or os.path.isfile("%s.openmod" % name)
    ) and (parameters.get("tomo_ext_size", 0) > 0 or write_volumes_metadata) and parameters.get("micromon_block") != "tomo-picking-closed" and parameters.get("micromon_block") != "tomo-picking-open" and not ( parameters.get("micromon_block") == "" and parameters.get("class2d_enable") and os.path.exists(os.path.join(project_path,"sva",f"{name}_stack.mrc")) ):
        t = timer.Timer(text="Sub-volume extraction took: {}", logger=logger.info)
        t.start()
        extract_spk_direct(
            parameters, name, x, y, binning, zfact, tilt_angles, tilt_options, calculate_normals = True
        )
        t.stop()

        # save stack to sva/ in project directory
        proj_files = glob.glob("*_stack.mrc")
        for proj_file in proj_files:
            shutil.copy2( proj_file, os.path.join(current_path, "sva", proj_file))

    return virion_coordinates, spike_coordinates, virion_mode, spike_mode, surface_mode


def get_normals(name, segmentation_dir, coords, use_vector_normal = True, vector_normal_threshold = 5):

    segmentation_path = os.path.join(segmentation_dir, name + "_seg.rec")

    with mrcfile.open(segmentation_path, permissive=True) as mrc:
        segmentation = mrc.data.transpose(2, 0, 1)

        if segmentation.min() == segmentation.max():
            raise ValueError(f"Segmentation for {name} is degenerate.")

    marching_cubes_vertices, marching_cubes_mesh_faces, _, _ = measure.marching_cubes(segmentation, 0.5)
    mesh = trimesh.Trimesh(vertices=marching_cubes_vertices, faces=marching_cubes_mesh_faces)
    trimesh.smoothing.filter_taubin(mesh, iterations=25)
    mesh_vertices = mesh.vertices
    mesh_normals = -mesh.vertex_normals

    if len(coords) == 0:
        raise ValueError(f"No box coordinates found.")

    kd_tree = KDTree(mesh_vertices)
    __, closest_index = kd_tree.query(coords, workers=-1)

    closest_voxels = mesh_vertices[closest_index]
    normals = mesh_normals[closest_index]
    vector_normals = coords - closest_voxels

    if use_vector_normal:
        norms = np.linalg.norm(vector_normals, axis=1)
        mask = norms >= vector_normal_threshold
        normals[mask] = vector_normals[mask]

    all_norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= all_norms

    flip = np.sum(vector_normals * normals, axis=1) < 0
    normals[flip] *= -1

    normX = np.degrees(np.arcsin(-normals[:, 2])) - 90.0
    normY = np.zeros_like(normX, dtype=np.float32)
    normZ = np.degrees(np.arctan2(-normals[:, 0], normals[:, 1]))

    return np.column_stack((normX, normY, normZ))


def extract_spk_direct(
    parameters, name, x, y, binning, zfact, tilt_angles, tilt_options,
    calculate_normals = False, *, orientation_policy=None
):
    """Performs spike detection/extraction directly from tomo volume.

    Input files
    -----------
    name.{spk,txt} : file, optional
        Spike coordinates in tomo volume

    Output files
    ------------
    name_vir0000.txt
        Spike coordinates in tomo volume
    spike_name.rec
        Extracted spk volume
    """
    pad_factor = parameters["tomo_ext_padd"] if "tomo_ext_padd" in parameters else 1
    ext_binn = parameters["tomo_ext_binn"] if parameters.get("tomo_ext_binn") else 1

    spike_size = pad_factor * ( parameters["tomo_ext_size"] if "tomo_ext_size" in parameters  else 0 ) * ext_binn
    # metadata-only path (e.g. Fulltilt without extraction): reversed-slice checks skip every
    # particle when spike_size is 0, so fall back to a box from the particle radius
    if spike_size <= 0:
        radius_A = inherited_particle_radius(parameters)
        pixel_size = parameters.get("scope_pixel", 1) * parameters.get("data_bin", 1)
        spike_size = max(int(2 * radius_A / pixel_size) if radius_A > 0 and pixel_size else 0, 1)

    # load spike coordinates
    if os.path.isfile("%s.spk" % name):
        spikes = imod.coordinates_from_mod_file("%s.spk" % name)
        if parameters.get("micromon_block") not in [
            "tomo-picking",
            "tomo-particles-eval",
            "tomo-fulltilt-eval",
            "tomo-easymode-eval",
            "tomo-subvol-extract",
            "tomo_subvol_extract",
            "",
        ]:
            spikes = spikes[:, [0, 2, 1]]
    # if there's txt file from Wendy and Ye (particles picked in cryolo)
    elif os.path.isfile("%s.txt" % name):
        spikes = np.loadtxt(
            "%s.txt" % name, comments="particle_x", usecols=(list(range(10))), ndmin=2,
        )
    # from manual picking of filament
    elif os.path.isfile("%s.openmod" % name):
        # spacing is 1/4 of box size, ~1/2 real particle size
        spikes = imod.regular_points_from_line(
            "%s.openmod" % name, spike_size / binning / 4
        )
    else:
        logger.info("No sub-volumes to process")
        return

    # load INVERSE affine transformations and tilt angle file
    inversexf = "%s_inverse.xf" % name

    command = """
%s/bin/xfinverse << EOF
%s.xf
%s
1
EOF
    """ % (
        get_imod_path(),
        name,
        inversexf,
    )
    local_run.run_shell_command(command, log_level=logging.TRACE)

    inversexf_file = np.loadtxt(inversexf, ndmin=2)
    tilts = np.loadtxt("%s.tlt" % name)
    micrograph_x, micrograph_y = x, y
    rec_X, z_thickness, rec_Y = get_image_dimensions(name +".rec")

    # identity matrix to store volume transformations
    m = np.identity(3)
    subvol_policy = None
    surviving_indices = []

    with open("%s_vir0000.txt" % name, "w") as f:

        # invert volume contrast for eman particles
        if not parameters["data_invert"] and parameters["tomo_ext_fmt"].lower() == "eman":
            command = "{0}/bin/newstack -quiet {1}.ali {1}.ali~ -multadd -1,0 && mv {1}.ali~ {1}.ali".format(
                get_imod_path(), name
            )
            local_run.run_shell_command(command)

        arguments = []
        keep_volumes = parameters.get("micromon_block") in (
            "tomo-subvol-extract",
            "tomo_subvol_extract",
        )
        # Streaming class2d may flatten volumes to 2D projections and delete the .rec.
        # Sub-volume Extraction must keep the 3D IMOD reconstructions.
        calculate_projections = (
            not keep_volumes
            and Web.exists
            and parameters.get("data_mode") == "tomo"
            and len(parameters.get("micromon_block") or "") == 0
            and parameters.get("class2d_enable")
        )

        normals_file = f"{name}_normals.txt"
        if os.path.exists(normals_file):
            normals = np.loadtxt(normals_file,ndmin=2)

        from pyp.extract.tomo_extract import (
            initial_orientation_for_block,
            is_subvol_extract_block,
            resolve_initial_orientation,
            uses_random_out_of_plane,
            virion_coordinates_use_radial,
        )

        if orientation_policy is None:
            orientation_policy = initial_orientation_for_block(parameters)
            if orientation_policy is None and is_subvol_extract_block(parameters):
                orientation_policy = resolve_initial_orientation(parameters)
        if orientation_policy is not None:
            logger.info(
                "Initial particle orientations from %s: %s",
                orientation_policy.block,
                orientation_policy.mode,
            )
        draw_random_normals = uses_random_out_of_plane(parameters, orientation_policy)

        for spk in range(spikes.shape[0]):

            spike = spikes[spk]
            if os.path.isfile("%s.txt" % name):
                # convert txt coordinate (MSCS data) to IMOD model convention
                # the binning factor of binned tomogram (512,512,256) with respect to tomogram
                # where particles were picked
                BINNING_FOR_PICKING = 2
                # The z height of tomograms where you pick particles
                Z_FOR_PICKING = z_thickness

                logger.info(("Information read from txt = %s" % spikes[spk][0:6]))
                spike_x, spike_y, spike_z, virion_x, virion_y, virion_z = list(
                    [x / BINNING_FOR_PICKING for x in spikes[spk][0:6]]
                )

                # Particles were picked in tomogram in size of 1024 and height of 256
                # convert their coordinates in tomogram in size of 512 and height of 256
                spike_y = (
                    spike_y
                    - (Z_FOR_PICKING // (2 * (BINNING_FOR_PICKING)))
                    + (z_thickness // 2)
                )
                virion_y = (
                    virion_y
                    - (Z_FOR_PICKING // (2 * (BINNING_FOR_PICKING)))
                    + (z_thickness // 2)
                )

                # This is the TRUE coordinate observed when opening model and tomogram in IMOD
                spike_y, spike_z, virion_y, virion_z = (
                    spike_z,
                    z_thickness - spike_y,
                    virion_z,
                    z_thickness - virion_y,
                )

                logger.info(
                    "Spike position = [ %f, %f, %f ] " % (spike_x, spike_y, spike_z)
                )
                logger.info(
                    "Virion position = [ %f, %f, %f ] " % (virion_x, virion_y, virion_z)
                )

                # To abide by the IMOD model convention for subsequent extraction
                ### z = ( Height of tomogram - z )
                spike[0:3] = [spike_x, spike_y, z_thickness - spike_z]

            spike_name = "%s_spk%04d" % (name, spk)

            # logger.info("( %s ) = %s", spike_name, spike[0:3])

            # Only extract particles that are in full coverage of tilts
            # to bypass particles in the corner that lose one or more tilted projecitons

            [spike_X, spike_Y, spike_Z] = [spike[0], spike[1], z_thickness - spike[2]]
            [spike_X, spike_Y, spike_Z] = list(
                [x * binning for x in [spike_X, spike_Y, spike_Z]]
            )
            [center_X, center_Y, center_Z] = list(
                [x * binning // 2 for x in [rec_X, rec_Y, z_thickness]]
            )

            KEEP_ONLY_VOL_FULL = False
            lose_tilt = False

            for idx, tilt in enumerate(tilts):
                angle = math.radians(tilt)
                tilt_x = (spike_X - center_X) * math.cos(angle) + (
                    spike_Z - center_Z
                ) * math.sin(angle)
                tilt_y = spike_Y - center_Y
                T = inversexf_file[idx, :6]
                tilt_X = T[0] * tilt_x + T[1] * tilt_y + T[4] + center_X
                tilt_Y = T[2] * tilt_x + T[3] * tilt_y + T[5] + center_Y

                half_spk_size = spike_size / 2

                if (
                    tilt_X - half_spk_size < 0
                    or tilt_X + half_spk_size > micrograph_x
                    or tilt_Y - half_spk_size < 0
                    or tilt_Y + half_spk_size > micrograph_y
                ):
                    lose_tilt = True
                    break

            if lose_tilt and KEEP_ONLY_VOL_FULL:
                continue

            # figure out IMOD's tilt bound for reconstructing virion

            # The first slice is the centroid minus half of the boxsize
            fslice = float(spike[1]) * binning - (spike_size / 2)

            # The last slice is fslice + boxsize - 1
            lslice = fslice + (spike_size - 1)

            # Check that slices do not extend beyond the edge of the tomogram on y
            # i.e. that there are no smaller than 0 or larger than ysize
            ypad_up = ypad_dn = 0

            # Restrict upper Y and calculate padding (Y is actually Z in the reconstructed virion)
            if lslice > y - 1:
                ypad_up = lslice - (y - 1)
                lslice = y - 1

            # Restrict lower Y and calculate padding
            if fslice < 0:
                ypad_dn = fslice
                fslice = 0

            # skip if reversed slice
            if fslice > lslice:
                continue

            # shiftx = y / 2 - float(spike[0]) * binning
            shiftx = x / 2 - float(spike[0]) * binning

            shiftz = (
                z_thickness / 2 - float(spike[2])
            ) * binning  # shifty = y / binning - float(virion[1]) * binning

            arguments.append(
                (
                    name,
                    spike_name,
                    shiftx,
                    shiftz,
                    fslice,
                    lslice,
                    spike_size,
                    x,
                    y,
                    tilt_options,
                    zfact,
                    ypad_dn,
                    ypad_up,
                    pad_factor,
                    parameters,
                    calculate_projections,
                )
            )

            # three Euler angles transforming spike norms vertically
            normX = normY = normZ = 0

            # Virion coordinates carry the center, so the radial orientation is the
            # default. Parallel to z and random replace it.
            if os.path.isfile("%s.txt" % name) and virion_coordinates_use_radial(orientation_policy):
                # norm comes directly from txt
                # [ normX, normY, normZ ] = list(map(float, spikes[spk][7:10]))
                logger.info(
                    "Information read from txt before norm calc = %s %s %s %s %s %s" % (
                        spike_x,
                        spike_y,
                        spike_z,
                        virion_x,
                        virion_y,
                        virion_z,
                    )
                )
                normX, normY, normZ = calcSpikeNormXYZ(
                    spike_x, spike_y, spike_z, virion_x, virion_y, virion_z
                )
                logger.info("NormX, NormY, NormZ = [ %f, %f, %f ]" % (normX, normY, normZ))

                CHECK_NORM = True
                if CHECK_NORM:
                    vector = np.array(
                        [spike_x - virion_x, spike_y - virion_y, spike_z - virion_z, 0]
                    )
                    norm = np.linalg.norm(vector)
                    vector = np.array(
                        [vector[0] / norm, vector[1] / norm, vector[2] / norm, 0]
                    )
                    from pyp.analysis.geometry import transformations as vtk
                    normZ_m = vtk.rotation_matrix(np.radians(-normZ), [0, 0, 1])
                    normX_m = vtk.rotation_matrix(np.radians(-normX), [1, 0, 0])
                    result = np.dot(normX_m, np.dot(normZ_m, vector))
                    # result should be ( 0,0,1 )
                    logger.info("Vector after normZ & normX rotation is " + result)

            elif 'normals' in locals() and not (
                orientation_policy is not None
                and orientation_policy.block == "tomo-picking-closed"
                and orientation_policy.mode in ("none", "random")
            ):
                
                # pytom convention
                # -----------------
                # The first rotation is called rlnAngleRot and is around the Z-axis.
                # The second rotation is called rlnAngleTilt and is around the new Y-axis.
                # The third rotation is called rlnAnglePsi and is around the new Z axis

                # read normals from template search
                rot = normals[spk,0]
                tilt = normals[spk,1]
                psi = normals[spk,2]

                # convert to pyp coordinates (note that Y aand Z axis are swapped wrt to pytom)                
                from pyp.analysis.geometry import transformations as vtk
                mrot = vtk.rotation_matrix(np.radians(-rot), [0, 1, 0])
                mtilt = vtk.rotation_matrix(np.radians(-tilt), [0, 0, 1])
                mpsi = vtk.rotation_matrix(np.radians(-psi), [0, 1, 0])
                
                # rotate 90 degrees around X axis to align normal with Z axis
                rotate = vtk.rotation_matrix(np.radians(90.0), [1, 0, 0])
                m = np.dot(np.dot(mpsi, np.dot(mtilt, mrot)),rotate)
                normZ = normY = normX = 0
                
            elif draw_random_normals:
                # random normx normz, normy will be changed during merge
                normX = 360 * (random.random() - 0.5)
                normZ = 360 * (random.random() - 0.5)

            # Write txt for 3DAVG
            surviving_indices.append(spk)
            # number  lwedge  uwedge  posX    posY    posZ    geomX   geomY   geomZ   normalX normalY normalZ matrix[0]       matrix[1]       matrix[2]        matrix[3]       matrix[4]       matrix[5]       matrix[6]       matrix[7]       matrix[8]       matrix[9]       matrix[10]       matrix[11]      matrix[12]      matrix[13]      matrix[14]      matrix[15]      magnification[0]       magnification[1]      magnification[2]        cutOffset       filename
            f.write(
                """%d\t%.2f\t%.2f\t%d\t%d\t%d\t%d\t%d\t%d\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%d\t%d\t%d\t%d\t%s\n"""
                % (
                    spk + 1,
                    tilt_angles.min(),
                    tilt_angles.max(),
                    spike_size / (2 * ext_binn),
                    spike_size / (2 * ext_binn),
                    spike_size / (2 * ext_binn),
                    spike_size / ext_binn,
                    spike_size / ext_binn,
                    spike_size / ext_binn,
                    normX,
                    normY,
                    normZ,
                    m[0, 0],
                    m[0, 1],
                    m[0, 2],
                    0,
                    m[1, 0],
                    m[1, 1],
                    m[1, 2],
                    0,
                    m[2, 0],
                    m[2, 1],
                    m[2, 2],
                    0,
                    0,
                    0,
                    0,
                    1,
                    1,
                    1,
                    1,
                    0,
                    spike_name + ".rec",
                )
            )

        if detect.tomo_subvolume_extract_is_required(parameters):
            if len(arguments) > 0:
                logger.info(
                    "Reconstructing %s 3D sub-tomograms (%s_spk????.rec) for %s",
                    len(arguments),
                    name,
                    name,
                )
                mpi.submit_function_to_workers(spk_extract_and_process, arguments)
                recs = glob_spike_files(name)
                if not recs:
                    logger.warning(
                        "Sub-volume extraction wrote no 3D volumes for %s", name
                    )
                if not keep_volumes:
                    # Streaming / gallery helper: merge leftover 2D projections only.
                    from pathlib import Path
                    extraction_size = parameters.get('tomo_ext_size')
                    proj_stack = [
                        str(f)
                        for f in Path(os.getcwd()).rglob("*" + SPIKE_PROJ_MRC_GLOB)
                        if spike_index_from_name(f) is not None
                        and get_image_dimensions(str(f))[0:2] == [extraction_size, extraction_size]
                    ]
                    proj_stack.sort(key=spike_index_from_name)
                    if len(proj_stack) > 0:
                        mrc.merge_fast(proj_stack, "%s_stack.mrc" % (name), remove=True)
            else:
                logger.warning("No spikes to extract")

    # An all-skipped TOMO population needs no segmentation lookup.
    if parameters.get("data_mode") == "tomo" and not surviving_indices:
        return

    # extract normals from segmentation, if needed
    surface_normals = True
    if orientation_policy is not None:
        surface_normals = orientation_policy.mode == "surface"
        if surface_normals:
            segmentation_dir = project_params.resolve_segmentation_folder(
                {**parameters, "policy_segmentation_path": orientation_policy.segmentation_path},
                "policy_segmentation_path",
            )
            use_vector_normal = orientation_policy.use_vector_normals
    elif parameters.get("micromon_block") == "tomo-particles-eval" and parameters.get('detect_nn3d_normals') == "surface":
        segmentation_dir = project_params.resolve_segmentation_folder(parameters, 'detect_nn3d_segmentation_path')
        use_vector_normal = parameters.get("detect_nn3d_use_vector_normals")
    elif parameters.get("micromon_block") == "tomo-milo" and parameters.get('detect_milo_normals') == "surface":
        segmentation_dir = project_params.resolve_segmentation_folder(parameters, 'detect_milo_segmentation_path')
        use_vector_normal = parameters.get("detect_milo_use_vector_normals")
    elif parameters.get("micromon_block") == "tomo-fulltilt-eval" and parameters.get('detect_fulltilt_normals') == "surface":
        segmentation_dir = project_params.resolve_segmentation_folder(parameters, 'detect_fulltilt_segmentation_path')
        use_vector_normal = parameters.get("detect_fulltilt_use_vector_normals")
    elif parameters.get("micromon_block") == "tomo-easymode-eval" and parameters.get('detect_easymode_normals') == "surface":
        segmentation_dir = project_params.resolve_segmentation_folder(parameters, 'detect_easymode_segmentation_path')
        use_vector_normal = parameters.get("detect_easymode_use_vector_normals")
    elif parameters.get("micromon_block") not in ("tomo-particles-eval", "tomo-fulltilt-eval", "tomo-easymode-eval") and parameters.get('tomo_pick_normals') == "surface":
        segmentation_dir = project_params.resolve_segmentation_folder(parameters, 'tomo_pick_segmentation_path')
        use_vector_normal = parameters.get("tomo_pick_use_vector_normals")
    else:
        surface_normals = False
    
    if calculate_normals and surface_normals:
        segmentation_file = os.path.join(segmentation_dir,name+"_seg.rec")
        assert os.path.exists(segmentation_dir), f"Path to segmentation must be specified"
        assert os.path.exists(segmentation_file), f"File not found: {segmentation_file}"

        # read alignments, assign normals, and save alignments
        alignments_file = "%s_vir0000.txt" % name

        cols = ["number", "lwedge", "uwedge", "posX", "posY", "posZ",
            "geomX", "geomY", "geomZ",
            "normalX", "normalY", "normalZ",
            *[f"matrix[{i}]" for i in range(16)],
            *[f"magnification[{i}]" for i in range(3)],
            "cutOffset", "filename"]
        df = pd.read_csv(alignments_file, sep='\t', names=cols)

        # calculate normals from segmentations        
        normal_coords = (spikes[surviving_indices, :3]
                         if parameters.get("data_mode") == "tomo" else spikes[:, :3])
        normals = get_normals(name, segmentation_dir = segmentation_dir, coords = normal_coords, use_vector_normal = use_vector_normal, vector_normal_threshold = 5)
        if parameters.get("data_mode") == "tomo" and (
            np.asarray(normals).shape != (len(df), 3) or not np.isfinite(normals).all()
        ):
            raise ValueError(f"Invalid surface orientations for {name}")
        df[["normalX", "normalY", "normalZ"]] = normals.round(decimals=2)

        # save new alignments
        df.to_csv(alignments_file, sep = '\t', index = False)


def mesh_coordinate_generator(virion_name, threshold, distance, bandwidth, z_dim = 2):

    # using smoothened surface virion_binned_nad_seg.mrc as template for grid coordinates
    if os.path.isfile("{0}_binned_nad_seg.mrc".format(virion_name)):

        virion_volume = "{0}_binned_nad_seg.mrc".format(virion_name)

        if mrc.readHeaderFromFile(virion_volume)['mode'] != 2:
            command = "{0}/bin/newstack -quiet {1} {1}~ -mode 2 && mv {1}~ {1}".format(
                get_imod_path(), virion_volume
            )
            local_run.run_shell_command(command)

        volume = mrc.read(virion_volume)
        contour = float(threshold)

        verts, faces, _, _ = measure.marching_cubes(
            volume,
            level=contour,
            spacing=(1, 1, 1),
            step_size=1,
            allow_degenerate=False,
            method="lewiner",
            mask=None,
        )

        verts = np.asarray(verts, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int32)

        normals = compute_normals(verts, faces)

        clean_vts, clean_norms = clean_verts(verts, normals, distance)

        z = volume.shape[z_dim]

        if bandwidth > 0 and bandwidth/2 < z / 2:
            inner_band = z/2 - bandwidth/2
            outer_band = z/2 + bandwidth/2
            keep_mask = np.logical_and(clean_vts[:, 0] >= inner_band, clean_vts[:, 0] <= outer_band)
            clean_vts = clean_vts[keep_mask]
            clean_norms = clean_norms[keep_mask]

        # need to swap x, z the same as the vertices coordinates
        clean_norms_swapxz = clean_norms.copy()
        clean_norms_swapxz[:, [0, 2]] = clean_norms[:, [2, 0]]

        write_mesh_cmm(clean_vts, virion_name)

    else:
        logger.info("Cannot find {0}_binned_nad_seg.mrc".format(virion_name))

def compute_normals(vertices, faces):
    # Compute the normals for each triangle face
    face_normals = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                            vertices[faces[:, 2]] - vertices[faces[:, 0]])

    # Normalize face normals
    face_normals /= np.linalg.norm(face_normals, axis=1, keepdims=True)

    # Compute vertex normals by averaging the face normals of the adjacent faces
    vertex_normals = np.zeros(vertices.shape)
    for i, face in enumerate(faces):
        vertex_normals[face] += face_normals[i]
    vertex_normals /= np.linalg.norm(vertex_normals, axis=1, keepdims=True)

    return vertex_normals


def clean_verts(verts, normals, distance):

    from scipy.spatial import KDTree

    kdtree = KDTree(verts)
    visited = set()
    clean_verts = []
    clean_norm = []

    for i, vert in enumerate(verts):
        if i not in visited:
            neighbors = kdtree.query_ball_point(vert, distance)
            clean_vert = np.mean(verts[neighbors], axis=0)
            clean_verts.append(clean_vert)
            # use the first normal of the neighbor
            clean_norm.append(normals[neighbors[0]])
            visited.update(neighbors)

    return np.array(clean_verts), np.array(clean_norm)

def write_mesh_cmm(verts, name):

    with open("{}_auto.cmm".format(name), "w") as cmm:
        cmm.write('<marker_sets>\n<marker_set name="grid_picking">\n')
        id = 1
        for xyz in verts:
            x = float(xyz[2])
            y = float(xyz[1])
            z = float(xyz[0])
            cmm.write(
                """<marker id="{0}" x="{1}" y="{2}" z="{3}" r="1" g="0.8" b="0.2" radius="1"/>\n""".format(  
                str(id), str(x), str(y), str(z),
                )
            )
            id += 1
        cmm.write("</marker_set>\n</marker_sets>")
