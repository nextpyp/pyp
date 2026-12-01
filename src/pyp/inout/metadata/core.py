import collections
import csv
import glob
import logging
import math
from operator import index
import os
import re
import shutil
import time
import json
import random
from math import cos, sin
from pathlib import Path
from xml.dom.minidom import parse

import numpy as np

from pyp.analysis.geometry import (
    getShiftsForRecenter,
    spa_euler_angles,
)
from pyp.inout.image import mrc
from pyp.inout.metadata import frealign_parfile, pyp_metadata, cistem_star_file
from pyp.inout.metadata.cistem_star_file import *
from pyp.inout.utils import pyp_edit_box_files as imod
from pyp.system import local_run, project_params, mpi
from pyp.system.utils import get_imod_path
from pyp.utils import movie2regex
from pyp.utils import glob_name, glob_spike_files, timer, symlink_relative
from pyp.analysis.geometry import get_vir_binning_boxsize, spk2Relion, cistem2_alignment2Relion

from pyp.system.logging import logger

def isfrealignx(parfile):
    with open(parfile) as f:
        # input = [line for line in f.read().split("\n") if not line.startswith("C")]
        input = frealign_parfile.Parameters.from_file(parfile).data

        if len(input[0]) == 46 or len(input[0]) == 17:
            is_frealignx = True
        else:
            is_frealignx = False
    return is_frealignx


# generate RELION parameter file
def generateRelionParFileNew(
    inputlist, name, data_bin, cs, wgh, parameters, astigmatism="False"
):

    stacklist = [
        "relion/Particles/Micrographs/" + line + "_particles.mrcs" for line in inputlist
    ]
    defocuslist = ["ctf/" + line.strip() + ".ctf" for line in inputlist]
    boxlist = ["box/" + line.strip() + ".boxx" for line in inputlist]

    # if not 'frames' in parameters['extract_fmt']:
    if True:
        header = """data_\nloop_\n_rlnMicrographName #1\n_rlnImageName #2\n_rlnDefocusU #3\n_rlnDefocusV #4\n_rlnDefocusAngle #5\n_rlnVoltage #6\n_rlnSphericalAberration #7\n_rlnAmplitudeContrast #8\n_rlnMagnification #9\n_rlnDetectorPixelSize #10\n_rlnCtfFigureOfMerit #11\n_rlnGroupName #12\n_rlnGroupNumber #13\n"""
        f = open("relion/{0}.star".format(name), "w")
        f.write(header)
        fp = open("relion/{0}_particles.star".format(name), "w")
        fp.write(header)
        count = 1
        film = 0

        defocuses = []
        total_number_of_particles = 0
        for defocus, boxxs in zip(defocuslist, boxlist):
            ctf = np.loadtxt(defocus)
            defocuses.append((float(ctf[2]) + float(ctf[3])) / 2.0)
            boxx = np.loadtxt(boxxs, ndmin=2)
            total_number_of_particles += boxx[
                np.logical_and(
                    boxx[:, 4] == 1, boxx[:, 5] >= int(parameters["extract_cls"])
                )
            ].shape[0]
        defocus = np.array(defocuses, dtype="f")
        defocus_min_value = defocus.min()
        # use ~50 particles per defocus group
        defocus_groups = int(total_number_of_particles / 1000.0)
        defocus_group_range = (defocus.max() - defocus_min_value) / defocus_groups

        for sname, stack, defocus, boxxs in zip(
            inputlist, stacklist, defocuslist, boxlist
        ):

            pcount = 1
            if os.path.exists(stack) or os.path.exists(boxxs):
                ctf = np.loadtxt(defocus)
                # print ctf.shape[0]
                if ctf.shape[0] < 12:
                    logger.error(
                        "Not enough parameters in %s. Re-run ctf estimation.", defocus
                    )
                    return
                if os.path.exists(stack):
                    number_of_particles = mrc.readHeaderFromFile(stack)["nz"]
                else:
                    boxx = np.loadtxt(boxxs)
                    # number_of_particles = boxx[ boxx[:,-2] + boxx[:,-1] == 2 ].shape[0]
                    number_of_particles = boxx[
                        np.logical_and(
                            boxx[:, 4] == 1,
                            boxx[:, 5] >= int(parameters["extract_cls"]),
                        )
                    ].shape[0]
                    # print number_of_particles

                if number_of_particles == 0:
                    logger.info("No particles found for {}".format(sname))
                    inputlist.remove(sname)
                else:
                    # print sname, number_of_particles
                    for p in range(number_of_particles):
                        if "F" in astigmatism:
                            df1 = df2 = ctf[0]  # TOMOCTFFIND
                            angast = 45.0
                        else:
                            df1 = ctf[2]  # CTFFIND3
                            df2 = ctf[3]  # CTFFIND3
                            angast = ctf[4]  # CTFFIND3
                        ccc = ctf[5]  # CTFFIND3
                        pixel = ctf[9] * float(data_bin)
                        voltage = ctf[10]
                        magnification = ctf[11] / float(data_bin)
                        dstep = float(pixel) * magnification / 10000.0
                        defocus_group = (
                            int(
                                ((float(df1) + float(df2)) / 2.0 - defocus_min_value)
                                / defocus_group_range
                            )
                            + 1
                        )
                        defocus_group_name = "group_%03d" % defocus_group
                        f.write(
                            "%s %.6i@%s/relion/%s_stack.mrcs %13.6f %13.6f %13.6f %13.6f %13.6f %13.6f %13.6f %13.6f %13.6f %s %d\n"
                            % (
                                sname,
                                count,
                                os.getcwd(),
                                name,
                                df1,
                                df2,
                                angast,
                                float(voltage),
                                float(cs),
                                float(wgh),
                                magnification,
                                dstep,
                                ccc,
                                defocus_group_name,
                                defocus_group,
                            )
                        )
                        fp.write(
                            "%s %.6i@Particles/Micrographs/%s_particles.mrcs %13.6f %13.6f %13.6f %13.6f %13.6f %13.6f %13.6f %13.6f %13.6f %s %d\n"
                            % (
                                sname,
                                pcount,
                                sname,
                                df1,
                                df2,
                                angast,
                                float(voltage),
                                float(cs),
                                float(wgh),
                                magnification,
                                dstep,
                                ccc,
                                defocus_group_name,
                                defocus_group,
                            )
                        )
                        count += 1
                        pcount += 1
                    film += 1
            else:
                logger.info("No particles found for {}".format(sname))
                inputlist.remove(sname)
        f.close()
        fp.close()

    # merge movie files
    if "relion_frames" in parameters["extract_fmt"].lower():
        f = open("relion/{0}_frames.star".format(name), "w")
        star_file_list = [
            "relion/" + line.strip() + "_frames.star" for line in inputlist
        ]
        # write header
        f.write(
            """\ndata_\n\nloop_\n_rlnOriginalParticleName #1\n_rlnCoordinateX #2\n_rlnCoordinateY #3\n_rlnImageName #4\n_rlnDefocusU #5\n_rlnDefocusV #6\n_rlnDefocusAngle #7\n_rlnVoltage #8\n_rlnSphericalAberration #9\n_rlnAmplitudeContrast #10\n_rlnMagnification #11\n_rlnDetectorPixelSize #12\n_rlnCtfFigureOfMerit #13\n_rlnAnglePsi #14\n_rlnAutopickFigureOfMerit #15\n_rlnClassNumber #16\n_rlnMicrographName #17\n"""
        )

        """
        _rlnMicrographName #1
        _rlnCoordinateX #2
        _rlnCoordinateY #3
        _rlnImageName #4
        _rlnDefocusU #5
        _rlnDefocusV #6
        _rlnDefocusAngle #7
        _rlnVoltage #8
        _rlnSphericalAberration #9
        _rlnAmplitudeContrast #10
        _rlnMagnification #11
        _rlnDetectorPixelSize #12
        _rlnCtfFigureOfMerit #13
        _rlnAnglePsi #14
        _rlnAutopickFigureOfMerit #15
        _rlnClassNumber #16
        _rlnOriginalParticleName #17
        _rlnGroupName #18
        _rlnGroupNumber #19
        """

        count = 0

        # merge all star files
        for stacks, particles, boxes, series in zip(
            star_file_list, stacklist, boxlist, inputlist
        ):
            # restart counter because we are keeping one frame stack per micrograph
            count = 0
            logger.info("Processing %s" % stacks)
            with open(stacks, "r") as infile:
                for line in infile:
                    # update film number
                    # f.write( '%.6i@%s/relion/%s_stack.mrcs\t' % ( count + int(line.split()[0]), os.getcwd(), name ) + '\t'.join(line.split()[1:]) + '\n' )
                    f.write(
                        "%.6i@Particles/Micrographs/%s_particles.mrcs\t"
                        % (count + int(line.split()[0]), series)
                        + "\t".join(line.split()[1:])
                        + "\n"
                    )
                    # f.write( '%.6i@%s/%s\t' % ( count + int(line.split()[0]), os.getcwd(), particles ) + '\t'.join(line.split()[1:]) + '\n' )
                    # f.write( '%.6i@%s/%s\t' % ( count + int(line.split()[0]), os.getcwd(), particles ) + '\t'.join(line.split()[1:]) + '\n' )
                    # count += 1
            # number_of_particles = mrc.readHeaderFromFile(particles)['nz']
            boxxs = np.loadtxt(boxes, ndmin=2)
            number_of_particles = boxxs[
                np.logical_and(
                    boxxs[:, 4] == 1, boxxs[:, 5] >= int(parameters["extract_cls"])
                )
            ].shape[0]
            # count += number_of_particles
        f.close()

        # remove individual star files
        [os.remove(s) for s in star_file_list if os.path.exists(s)]


def generateRelionTomogramPositions(name, parameters):

    cutboxsize = int(parameters["extract_box"])

    # set virion box size
    virion_boxsize = 3 * int(parameters["tomo_vir_rad"] / parameters["scope_pixel"])

    # Binning factor used for particle picking (coordinates in .vir file)
    bintomo_bin = 4.0

    # Binning factor of reconstructed particles (This is usually 1, but for smaller pixel sizes one may use binned data for 3DAVG to work properly)
    final_bin = 1.0

    binning = bintomo_bin * final_bin

    pixel = (
        float(parameters["scope_pixel"])
        * float(parameters["data_bin"])
        * float(parameters["extract_bin"])
    )

    sub_tomogram_positions = []

    for f in "mod/{0}.vir mrc/{0}.rec ctf/{0}.ctf".format(name).split():
        if not os.path.isfile(f):
            logger.warning("File %s not found." % f)
            return sub_tomogram_positions

    # get size of full unbinned reconstruction from .rec file
    rec_header = mrc.readHeaderFromFile("mrc/%s.rec" % name)
    recX, recY, recZ = [
        binning * x
        for x in [int(rec_header["nx"]), int(rec_header["nz"]), int(rec_header["ny"])]
    ]

    virion_coordinates = imod.coordinates_from_mod_file("mod/%s.vir" % name)

    # traverse all virions in tilt series
    for vir in range(virion_coordinates.shape[0]):

        vir_x, vir_y, vir_z = [
            binning * virion_coordinates[vir, 0],
            binning * virion_coordinates[vir, 1],
            recZ - binning * virion_coordinates[vir, 2],
        ]

        # check if we have picked spikes for this virion
        virion_file = "sva/%s_vir%04d_cut.txt" % (name, vir)
        if not os.path.isfile(virion_file):
            logger.warning("File %s not found. Skipping" % virion_file)
            continue
        else:
            spikes_in_virion = np.loadtxt(
                virion_file, comments="number", usecols=(list(range(32))), ndmin=2
            )
            if spikes_in_virion.shape[0] == 0:
                logger.warning("File %s not found. Skipping" % virion_file)
                continue

        # for all spikes in current virion
        for spike in range(spikes_in_virion.shape[0]):

            # extract local spike coordinates [0-479]
            spike_x, spike_y, spike_z = spikes_in_virion[spike, 3:6]

            # change y-coordinate to imod convention
            spike_y = virion_boxsize - 1 - spike_y

            # THIS IS TO MATCH OLDER EXPERIMENTS
            spike_y += 1

            logger.info(
                "Processing spike %d at x,y,z coordinates [ %.1f, %.1f, %.1f ]" % (
                    spike,
                    spike_x,
                    spike_y,
                    spike_z,
                )
            )

            # compute global spike coordinates from virus box size
            spike_X = vir_x + (spike_x - virion_boxsize // 2) * final_bin + 1 * 0.5
            spike_Y = vir_y - (spike_y - virion_boxsize // 2) * final_bin + 0 * 0.5
            # spike_Y = vir_y + (spike_y-virion_boxsize//2) * final_bin + 0 *.5
            spike_Z = vir_z + (spike_z - virion_boxsize // 2) * final_bin + 1 * 0.5

            if False:
                logger.info(
                    "[spike_X, spike_Y, spike_Z ] = [%s, %s, %s]" % (
                        spike_X,
                        spike_Y,
                        spike_Z,
                    )
                )

            sub_tomogram_positions.append([spike_X, spike_Y, spike_Z])

    return sub_tomogram_positions


# compute average frame weights across dataset
def generateGlobalFrameWeights(dataset):

    # weightslist = [ 'ali/' + line.strip() + '_weights.txt' for line in inputlist ]

    weightslist = glob.glob("ali/*_weights.txt")

    average_weights = glob_name("ali/" + dataset, "_???_weights.txt")

    # ignore previous weight averages
    for average in average_weights:
        try:
            weightslist.remove(average)
        except:
            pass

    all_weights = dict()
    all_counters = dict()

    for weights in weightslist:

        current_weights = np.loadtxt(weights, ndmin=2).mean(axis=0)
        frames = current_weights.size
        if str(frames) not in list(all_weights.keys()):
            all_weights[str(frames)] = np.zeros(frames)
            all_counters[str(frames)] = 0
        all_weights[str(frames)] += current_weights
        all_counters[str(frames)] += 1

    for i in all_weights.keys():
        all_weights[i] /= all_counters[i]
        all_weights[i] /= all_weights[i].sum()

        logger.info("Saving weights to ali/%s_%03d_weights.txt" % (dataset, int(i)))

        np.savetxt("ali/%s_%03d_weights.txt" % (dataset, int(i)), all_weights[i])


def readMDOCfile(docfile):

    if os.path.isfile(docfile):
        d = {}
        with open(docfile) as f:
            for line in f:
                if len(line.split("=")) == 2:
                    (key, val) = line.split("=")
                    if not "DateTime" in key and "PixelSpacing" not in list(d.keys()):
                        d[key] = val

        pixel_size = float(d["PixelSpacing "])
        voltage = 300.0
        mag = float(d["Magnification "])
        defocus = float(d["Defocus "]) * 1e10

        return [pixel_size, voltage, mag, defocus]
    else:
        logger.info("File {0}/{1} does not exist.".format(os.getcwd(), docfile))
        return [0, 0, 0, 0]


def readMRCheader(file):

    if os.path.isfile(file):
        docfile = file.replace(".mrc", ".mrc.mdoc")

        if os.path.isfile(docfile):
            pixel_size, voltage, mag, defocus = readMDOCfile(docfile)
            tilt_axis = 0
        else:
            h = mrc.readHeaderFromFile(file)
            sizex = int(h["mx"])
            if sizex > 6096:
                binning = 1
            else:
                binning = 2
            pixel_size = sizex / float(h["nx"])
            pixel_size *= binning
            # pixel_size = float([line.split()[1] for line in header if 'apix_x' in line][0])
            voltage = 300.0
            mag = 10000.0
            defocus = 20000.0
            tilt_axis = 0

        return [pixel_size, voltage, mag, defocus, tilt_axis]
    else:
        logger.info("File {0} does not exist.".format(file))


def readXMLfile(xmlfile):

    if os.path.isfile(xmlfile):
        knownpaths = collections.OrderedDict(
            [
                ("Pixel Size", "pixelSize x numericValue"),
                (
                    "AccelerationVoltage",
                    "MicroscopeImage microscopeData gun AccelerationVoltage",
                ),
                (
                    "Set Magnification",
                    "MicroscopeImage microscopeData optics TemMagnification NominalMagnification",
                ),
                (
                    "Applied Defocus",
                    "MicroscopeImage CustomData a:KeyValueOfstringanyType a:Value",
                ),
            ]
        )

        values = []
        for entry in knownpaths:
            dom = parse(xmlfile)
            for key in knownpaths[entry].split():
                if key == "a:KeyValueOfstringanyType":
                    dom = dom.getElementsByTagName(key)[-2]
                else:
                    dom = dom.getElementsByTagName(key)[-1]
            values.append(dom.childNodes[0].nodeValue)

        pixel_size = float(values[0]) * 1e10
        voltage = float(values[1]) * 1e-3
        mag = float(values[2])
        try:
            defocus = float(values[3]) * 1e10
        except:
            defocus = 25000
            pass
        return [pixel_size, voltage, mag, defocus]
    else:
        logger.info("File {0}/{1} does not exist.".format(os.getcwd(), xmlfile))


def compileDatabase(inputlist, filename):
    # row = {'Micrograph': 'None', 'Date and time': 'N/A', 'QC': 'good'}
    row = collections.OrderedDict(
        [("Micrograph", "None"), ("Date and time", "N/A"), ("Ignore", 0.0)]
    )
    row.update(
        [
            ("Magnification", 0.0),
            ("Voltage", 0.0),
            ("Exposure time", 0.0),
            ("Pixel size", 0.0),
            ("Applied defocus", 0.0),
        ]
    )
    row.update(
        [
            ("DF", 0.0),
            ("CC", 0.0),
            ("CCCC", 0.0),
            ("Counts", 0.0),
            ("DF1", 0.0),
            ("DF2", 0.0),
            ("Angast", 0.0),
            ("CCC", 0.0),
            ("X", 0),
            ("Y", 0),
            ("Z", 0),
        ]
    )
    row.update([("DF1-DF2", 0.0), ("CC_High_Res", 0.0), ("Area from .1 to .2", 0.0)])
    row.update([("Particles", 0), ("Avg_Drift", 0), ("Max_Drift", 0)])

    f = open(filename, "w")
    csvwriter = csv.DictWriter(f, delimiter="\t", fieldnames=list(row.keys()))
    csvwriter.writerow(dict((fn, fn) for fn in list(row.keys())))
    for i in inputlist:
        row["Micrograph"] = i
        currentfile = glob_name("raw/" + i, "*")[0]
        row["Date and time"] = time.ctime(os.path.getctime(currentfile))
        row["Applied defocus"] = 0.0
        ctffile = "ctf/" + i + ".ctf"
        if os.path.isfile(ctffile):
            ctf = np.loadtxt(ctffile)
            row["X"], row["Y"], row["Z"] = ctf[6], ctf[7], ctf[8]
            row["DF"], row["CC"], row["DF1"], row["DF2"], row["Angast"], row["CCC"] = (
                ctf[0],
                ctf[1],
                ctf[2],
                ctf[3],
                ctf[4],
                ctf[5],
            )
            row["DF1-DF2"], row["CC_High_Res"] = abs(ctf[2] - ctf[3]), 0.0
            row["Pixel size"], row["Voltage"], row["Magnification"] = (
                ctf[9],
                ctf[10],
                ctf[11],
            )
            if ctf.size > 12:
                row["CCCC"] = ctf[12]
            else:
                row["CCCC"] = 0
            if ctf.size > 13:
                row["Counts"] = ctf[13]
            else:
                row["Counts"] = 0
        else:
            row["X"] = row["Y"] = row["Z"] = 0
            row["DF"] = row["CC"] = row["DF1"] = row["DF2"] = row["Angast"] = row[
                "CCC"
            ] = row["CCCC"] = row["Counts"] = 0
            row["DF1-DF2"] = row["CC_High_Res"] = 0
            row["Pixel size"] = row["Voltage"] = row["Magnification"] = 0
        ctfprofile = "ctf/%s_CTFprof.txt" % i
        if os.path.isfile(ctfprofile):
            profile = np.genfromtxt(
                ctfprofile, dtype="f", delimiter=[6, 14, 14, 14, 14, 14]
            )
            area_in_range = profile[
                np.logical_and(profile[:, 1] >= 0.1, profile[:, 1] <= 0.2)
            ][:, 2]
            if area_in_range.size > 0:
                row["Area from .1 to .2"] = area_in_range.mean()
            else:
                row["Area from .1 to .2"] = 0
            area_in_range = profile[
                np.logical_and(profile[:, 1] >= 0.2, profile[:, 1] <= 0.3)
            ][:, 2]
            if area_in_range.size > 0:
                row["CC_High_Res"] = area_in_range.mean()
            else:
                row["CC_High_Res"] = 0
        else:
            row["Area from .1 to .2"] = row["CC_High_Res"] = 0
        boxfile = "box/" + i + ".box"
        if os.path.isfile(boxfile):
            boxes = np.loadtxt(boxfile, ndmin=2)
            row["Particles"] = boxes.shape[0]
        else:
            row["Particles"] = 0
        xffile = "ali/" + i + ".xf"
        if os.path.isfile(xffile):
            drift = np.loadtxt(xffile)
            if drift.ndim > 1:
                row["Avg_Drift"] = np.average(np.hypot(drift[:, 4], drift[:, 5]))
                row["Max_Drift"] = np.fabs(drift[:, -2:]).max()
            else:
                row["Avg_Drift"] = row["Max_Drift"] = 0
        else:
            row["Avg_Drift"] = row["Max_Drift"] = 0
        csvwriter.writerow(row)
    f.close()


def use_existing_alignments(parameters, new_name):
    new_par_file = "frealign/%s_01.par" % new_name
    shutil.move(new_par_file, new_par_file + "o")

    if not "t" in parameters["ctf_use_lcl"].lower():
        symlink_relative(parameters["class_par"], new_par_file)
    else:
        # assemble new par file with most current set of defocuses
        com = "cat '{0}' | grep C > {1}".format(parameters["class_par"], new_par_file)
        local_run.run_shell_command(com)
        com = "cat '{0}' | grep -v C | cut -c1-65 > orientations".format(
            parameters["class_par"]
        )
        local_run.run_shell_command(com)
        com = "cat '{0}' | grep -v C | cut -c92-136 > prs".format(parameters["class_par"])
        local_run.run_shell_command(com)
        com = "cat '{0}' | grep -v C | cut -c66-91 > defocuses".format(new_par_file + "o")
        local_run.run_shell_command(com)
        com = 'paste -d "" orientations defocuses prs >> {0}'.format(new_par_file)
        local_run.run_shell_command(com)
        com = "rm orientations defocuses prs"
        local_run.run_shell_command(com)


def get_new_input_list(parameters, inputlist):
    if project_params.imports_without_particles(parameters):
        # data imports leave the source particles behind, so nothing is excluded for lacking them
        return inputlist

    newinput_dict = {}
    if "spr" in parameters["data_mode"]:
        is_spr = True
    else:
        is_spr = False

    detect_rad = parameters.get("detect_rad")
    detect_method = parameters.get("detect_method") or ""
    spr_pick = (
                is_spr
                and detect_rad is not None and detect_rad > 0
                and not ("none" in detect_method or "pyp-train" in detect_method)
                )
    tomo_vir_rad = parameters.get("tomo_vir_rad")
    tomo_vir_detect_method = parameters.get("tomo_vir_detect_method") or ""
    tomo_vir_method = parameters.get("tomo_vir_method") or ""
    tomo_vir_pick = (
                    tomo_vir_rad is not None and tomo_vir_rad > 0
                    and not ("none" in tomo_vir_detect_method or "none" in tomo_vir_method or "pyp-train" in tomo_vir_method)
                    )
    tomo_spk_rad = parameters.get("tomo_spk_rad")
    tomo_vir_detect_rad = parameters.get("tomo_vir_detect_rad")
    tomo_pick_method = parameters.get("tomo_pick_method") or ""
    tomo_spk_method = parameters.get("tomo_spk_method") or ""
    tomo_spk_pick = (
                    tomo_spk_rad is not None and tomo_spk_rad > 0 or tomo_vir_detect_rad is not None and tomo_vir_detect_rad > 0
                        and not ("none" in tomo_pick_method or "pyp-train" in tomo_spk_method)
                    )
    # surface (open) picking: a tilt-series whose surface had no position in the band has no particles
    surface_pick = (
                    parameters.get("micromon_block") == "tomo-picking-open"
                    and (parameters.get("tomo_srf_detect_method") or "none") != "none"
                    )

    if spr_pick or tomo_vir_pick or tomo_spk_pick or surface_pick:

        for sname in inputlist:

            metadata = pyp_metadata.LocalMetadata(f"./pkl/{sname}.pkl", is_spr=is_spr)
            if "box" in metadata.data.keys():
                boxx = metadata.data["box"].to_numpy()
                boxx_exists = boxx.size > 0
            else:
                boxx_exists = False

            box_size = 0

            if boxx_exists:
                if is_spr:
                    box = boxx[
                        np.logical_and(
                            boxx[:, 4] == 1, boxx[:, 5] >= int(parameters["extract_cls"])
                        )
                    ]
                    box_size = box.shape[0]
                else:
                    box_size = boxx.shape[0]

            if boxx_exists:
                newinput_dict.update({sname:box_size})
        newinputlist = sorted(newinput_dict, key=newinput_dict.get, reverse=True)
        difference = len(inputlist) - len(newinputlist)
        if difference > 0:
            logger.warning(f"Excluding {difference:,} micrograph(s)/tilt-series without particles")
        if len(newinputlist) > 0:
            logger.warning("Updating micrograph/tilt-series order according to number of particles")
    else:
        newinputlist = inputlist

    return newinputlist


def get_non_empty_lines_from_par(par_file):
    lines = [
        _f
        for _f in (line.rstrip() for line in open(par_file) if not line.startswith("C"))
        if _f
    ]
    return lines


def get_particles_from_par(par_file):
    lines = get_non_empty_lines_from_par(par_file)
    return int(lines[-1].split()[0])


def get_particles_from_dataset(dataset):
    par_file = "{}_01.par".format(dataset)
    return get_particles_from_par(par_file)


def create_curr_iter_par(iteration, name, previous, current, is_frealignx):
    with open("scratch/%s_%02d.par" % (name, iteration - 1), "w") as f:
        if is_frealignx:
            last_column = 144
        else:
            last_column = 136
        for i in open(previous + ".par"):
            if i.startswith("C"):
                # pass
                f.write(i)
            else:
                if len(i) < last_column:
                    f.write(i[:last_column])
                else:
                    f.write(i[:last_column] + "\n")
    shutil.copy(
        "scratch/%s_%02d.par" % (name, iteration - 1), "scratch/" + current + ".par"
    )


def csp_spr_swarm(filename, parameters, only_inside=False, csp_swarm=False):
    """Extract per-frame box and parx for SPR.

    Parameters
    ----------
    filename : str, Path
        Movie filename
    parameters : dict
        Main configurations taken from .pyp_config
    only_inside : bool, optional
        Whether to only extract particles inside image boundary, by default False
    csp_swarm : bool, optional
        Whether to use local trajectories saved from in ali/, by default False

    Returns
    ----------
    allboxes
        Box array for all frames in all particles
    allparxs
        Parx strings for all frames in all particles
    """

    # read extended box file
    if os.path.exists("box/{}.boxx".format(filename)):
        boxx = np.loadtxt("box/{}.boxx".format(filename), ndmin=2)
        box = boxx[
            np.logical_and(
                boxx[:, 4] == 1, boxx[:, 5] >= int(parameters["extract_cls"])
            )
        ]
        # box = boxx[ boxx[:,5] >= int(parameters['extract_cls'] ) ]
    else:
        box = np.loadtxt("box/{}.box".format(filename), ndmin=2)

    ctf = np.loadtxt("ctf/{}.ctf".format(filename))
    dims = np.array([ctf[6], ctf[7]])
    xf = np.loadtxt("ali/{}.xf".format(filename), ndmin=2)

    allboxes = []
    allparxs = []

    if not box.size > 0:
        return allboxes, allparxs

    refinement = project_params.resolve_path(parameters["refine_parfile"])

    if Path(refinement).exists() and not "relion_frames" in parameters["extract_fmt"]:
        # find zero-indexed film number for this micrograph
        series = project_params.get_film_order(parameters, filename) - 1

        ref = np.array(
            [
                line.split()
                for line in open(refinement)
                if not line.startswith("C") and line.split()[7] == "{}".format(series)
            ],
            dtype=float,
        )

        if ref.shape[-1] > 13:
            scores = True
        else:
            scores = False

        if box.shape[0] != ref.shape[0]:
            raise Exception(
                "Number of particle images and parameters do not match: {0} != {1}".format(
                    box.shape[0], ref.shape[0]
                )
            )

    boxsize = int(parameters["extract_box"]) * int(parameters["extract_bin"])

    pixel = (
        float(parameters["scope_pixel"])
        * float(parameters["data_bin"])
        * float(parameters["extract_bin"])
    )

    wgh = parameters["scope_wgh"]
    cs = parameters["scope_cs"]
    voltage = parameters["scope_voltage"]
    binning = float(parameters["data_bin"]) * float(parameters["extract_bin"])
    magnification = ctf[11] / binning
    dstep = float(pixel) * magnification / 10000.0
    ccc = ctf[5]

    if "ctf_use_ast" in parameters.keys() and not parameters["ctf_use_ast"]:
        df1 = df2 = ctf[0]  # TOMOCTFFIND
        angast = 45.0
    else:
        df1 = ctf[2]  # CTFFIND3
        df2 = ctf[3]  # CTFFIND3
        angast = ctf[4]  # CTFFIND3

    # global .parx parameters
    dose = tilt = ppsi = ptheta = pphi = 0
    norm0 = norm1 = norm2 = 0
    a03 = a07 = a11 = a12 = a13 = a14 = 0
    a15 = 1

    # for frame in range(xf.shape[0]):
    last = parameters["movie_last"]
    z = xf.shape[0]
    if last >= 0 and last <= z:
        z = last
    local_frame = 0
    global_counter = 0

    for frame in range(parameters["movie_first"], z):
        # atan2( a21 - a12, a22 + a11 )
        axis = math.degrees(
            math.atan2(xf[frame][2] - xf[frame][1], xf[frame][3] + xf[frame][0])
        )

        # current's frame transformation
        transformation = np.linalg.inv(
            np.vstack([xf[frame].take([0, 1, 4]), xf[frame].take([2, 3, 5]), [0, 0, 1]])
        )
        local_particle = 0

        for particle in range(box.shape[0]):
            # particle's coordinates with respect to center of micrograph
            coordinates = np.append(
                box[particle, 0:2] + box[particle, 3] / 2 - dims / 2.0, 1
            )

            # correct for local drift if available
            if csp_swarm:
                # use local drifts saved in ali instead
                local_drifts = (
                    Path("ali/local_drifts") / f"{filename}_P{particle:04d}_frames.xf"
                )
            else:
                local_drifts = (
                    Path(os.environ["PYP_SCRATCH"])
                    / filename
                    / f"{filename}_P{particle:04d}_frames.xf"
                )

            if os.path.exists(local_drifts):

                if particle == 0 and frame == int(parameters["movie_first"]):
                    logger.info("Using local alignments %s" % local_drifts)

                xf_local = np.loadtxt(local_drifts, ndmin=2)

                # current's frame transformation
                # XD: if local, rounds the global translations first, check if frame refinement does the same
                transformation = np.linalg.inv(
                    np.vstack(
                        [
                            np.round(xf[frame]).take([0, 1, 4])
                            + [0, 0, xf_local[frame][4]],
                            np.round(xf[frame]).take([2, 3, 5])
                            + [0, 0, xf_local[frame][5]],
                            [0, 0, 1],
                        ]
                    )
                )
            else:
                # current's frame transformation
                transformation = np.linalg.inv(
                    np.vstack(
                        [
                            xf[frame].take([0, 1, 4]),
                            xf[frame].take([2, 3, 5]),
                            [0, 0, 1],
                        ]
                    )
                )

            # transformed coordinates in current frame (boxer format)
            pos = transformation.dot(coordinates)[0:2] + dims / 2.0 - boxsize / 2.0
            # logger.info("transformation", transformation)
            # logger.info("coordinates", coordinates)

            box_pos = pos.round()
            # because can only extract particles in integer coordinates, account for the box error when inputting parx
            box_error = pos - box_pos

            # check if new box is contained in micrograph
            if (
                box_pos[0] < 0
                or box_pos[1] < 0
                or box_pos[0] >= dims[0] - boxsize
                or box_pos[1] >= dims[1] - boxsize
            ):
                # print dims, boxsize
                """
                logger.info(
                    "Particle {3} = [ {0}, {1} ] falls outside frame {2} dimensions".format(
                        box_pos[0], box_pos[1], local_frame, particle
                    )
                )
                """
                if only_inside:
                    logger.info("Skipping particle frame")
                    continue
            if (
                "relion_frames" in parameters["extract_fmt"].lower()
                or "local" in parameters["extract_fmt"].lower()
            ):
                # relion-1.3
                # f.write("""data_\nloop_\n_rlnMicrographName #1\n_rlnCoordinateX #2\n_rlnCoordinateY #3\n_rlnImageName #4\n_rlnDefocusU #5\n_rlnDefocusV #6\n_rlnDefocusAngle #7\n_rlnVoltage #8\n_rlnSphericalAberration #9\\n_rlnAmplitudeContrast #10\n_rlnMagnification #11\n_rlnDetectorPixelSize #12\n_rlnCtfFigureOfMerit #13\n_rlnParticleName #14\n""")
                frame_name = "%.6i@%s/relion/%s_frames.mrc" % (
                    local_frame + 1,
                    os.getcwd(),
                    filename,
                )
                micrograph_name = (
                    "%.6i@%s/relion/Particles/Micrographs/%s_frames_particles.mrcs"
                    % (global_counter + 1, os.getcwd(), filename)
                )
                micrograph_name = (
                    "%.6i@Particles/Micrographs/%s_frames_particles.mrcs"
                    % (global_counter + 1, filename)
                )
                box_x = box[particle, 0] + int(parameters["extract_box"]) / 2
                box_y = box[particle, 1] + int(parameters["extract_box"]) / 2
                allboxes.append([box_pos[0], box_pos[1], local_frame])

                # retrieve Psi angle from RELION refinement
                angle_psi = 0

                # set dummy value for this field
                autopick_figure_of_merit = 1.0

                # get class number from RELION refinement
                class_number = 0
                allparxs.append(
                    "%d %13.6f %13.6f %s %13.6f %13.6f %13.6f %13.6f %13.6f %13.6f %13.6f %13.6f %13.6f %13.6f %13.6f %d %s\n"
                    % (
                        local_particle + 1,
                        box_x / binning,
                        box_y / binning,
                        micrograph_name,
                        df1,
                        df2,
                        angast,
                        float(voltage),
                        float(cs),
                        float(wgh),
                        magnification,
                        dstep,
                        ccc,
                        angle_psi,
                        autopick_figure_of_merit,
                        class_number,
                        ("%06i@" % (local_frame + 1))
                        + "Micrographs/"
                        + filename
                        + "_frames.mrcs",
                    )
                )
                """
                _rlnMicrographName #1
                _rlnCoordinateX #2
                _rlnCoordinateY #3
                _rlnImageName #4
                _rlnDefocusU #5
                _rlnDefocusV #6
                _rlnDefocusAngle #7
                _rlnVoltage #8
                _rlnSphericalAberration #9
                _rlnAmplitudeContrast #10
                _rlnMagnification #11
                _rlnDetectorPixelSize #12
                _rlnCtfFigureOfMerit #13
                _rlnAnglePsi #14
                _rlnAutopickFigureOfMerit #15
                _rlnClassNumber #16
                _rlnOriginalParticleName #17
                """

            # Write out using FREALIGN .par format
            elif (
                not scores
                and ref[particle][11] < float(parameters["csp_thresh"])
                or scores
                and ref[particle][14] > float(parameters["csp_thresh"])
            ):
                psi, the, phi = np.radians(ref[particle][1:4])

                a00 = cos(phi) * cos(the) * cos(psi) - sin(phi) * sin(psi)
                a01 = -sin(phi) * cos(the) * cos(psi) + cos(phi) * sin(psi)
                a02 = -sin(the) * cos(psi)

                a04 = cos(phi) * cos(the) * sin(psi) + sin(phi) * cos(psi)
                a05 = -sin(phi) * cos(the) * sin(psi) + cos(phi) * cos(psi)
                a06 = -sin(the) * sin(psi)

                a08 = sin(the) * cos(phi)
                a09 = -sin(the) * sin(phi)
                a10 = cos(the)

                if not scores:
                    (
                        count,
                        psi,
                        the,
                        phi,
                        sx,
                        sy,
                        mag,
                        film,
                        df1,
                        df2,
                        angast,
                        presa,
                        dpres,
                    ) = ref[particle][:]
                    occ = 100
                    sigma = 0.5
                    logp = score = change = 0
                else:
                    (
                        count,
                        psi,
                        the,
                        phi,
                        sx,
                        sy,
                        mag,
                        film,
                        df1,
                        df2,
                        angast,
                        occ,
                        logp,
                        sigma,
                        score,
                        change,
                    ) = ref[particle][:16]

                # correct for .box quantization error
                if csp_swarm:
                    xshift, yshift = sx + box_error[0], sy + box_error[1]
                else:
                    xshift, yshift = sx, sy

                scan_order, confidence, ptl_CCX = (
                    local_frame,
                    -local_frame,
                    local_frame + 1,
                )

                # frealign_v8
                #           PSI   THETA     PHI     SHX     SHY     MAG  FILM      DF1      DF2  ANGAST  PRESA   DPRES

                # allparxs.append( '%8.2f%8.2f%8.2f%8.2f%8.2f%8.0f%6d%9.1f%9.1f%8.2f%7.2f%8.2f%9d%9.2f%9.2f%9d%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f%9.2f' % (psi, the, phi, xshift, yshift, mag, film, df1, df2, angast, presa, dpres, local_particle, tilt, dose, scan_order, confidence, ptl_CCX, axis, norm0, norm1, norm2, a00, a01, a02, a03, a04, a05, a06, a07, a08, a09, a10, a11, a12, a13, a14, a15, ppsi, ptheta, pphi ) )

                if True:
                    allboxes.append([box_pos[0], box_pos[1], local_frame])
                else:
                    # apply shifts before particle extraction
                    newx = np.round(sx / pixel)
                    newy = np.round(sy / pixel)
                    sx = sx / pixel - newx
                    sy = sy / pixel - newy
                    allboxes.append([box_pos[0] + newx, box_pos[1] + newy, local_frame])

                # frealign_v9
                #           PSI   THETA     PHI       SHX       SHY     MAG  FILM      DF1      DF2  ANGAST     OCC     -LogP      SIGMA   SCORE  CHANGE
                allparxs.append(
                    frealign_parfile.EXTENDED_NEW_PAR_STRING_TEMPLATE_WO_NO
                    % (
                        psi,
                        the,
                        phi,
                        xshift,
                        yshift,
                        mag,
                        film,
                        df1,
                        df2,
                        angast,
                        occ,
                        logp,
                        sigma,
                        score,
                        change,
                        local_particle,
                        tilt,
                        dose,
                        scan_order,
                        confidence,
                        ptl_CCX,
                        axis,
                        norm0,
                        norm1,
                        norm2,
                        a00,
                        a01,
                        a02,
                        a03,
                        a04,
                        a05,
                        a06,
                        a07,
                        a08,
                        a09,
                        a10,
                        a11,
                        a12,
                        a13,
                        a14,
                        a15,
                        ppsi,
                        ptheta,
                        pphi,
                    )
                )
            local_particle += 1
            global_counter += 1
        local_frame += 1

    return allboxes, allparxs


def tomo_load_frame_xf(parameters, name, xf_path="."):
    """ Load all frame transformation files (.xf) for a tilt-series  

    Parameters
    ----------
    parameters : dict
        PYP parameter
    name : str
        Name of the tilt-series

    Returns
    -------
    list[np.array]
        List contains number of 2d array (transformation each tilt)
    list[str]
        List contains filenames of frame transformation files
    """
    root_pattern, file_format = os.path.splitext(str(parameters["movie_pattern"]))

    # get the position of tilt angle in the filenames
    try:
        pos_tiltangle = root_pattern.replace("TILTSERIES", "").split("_").index("ANGLE")
    except:
        pos_tiltangle = -1

    regex = movie2regex(
        str(parameters["movie_pattern"]).replace(file_format, ".xf"), name
    )
    r = re.compile(regex)

    # search all individual movie frames and sort them based on the tilt angle (negative -> positive)
    xf_files = [f for f in list(filter(r.match, os.listdir(xf_path)))]

    if not len(xf_files) > 0:
        raise Exception("Cannot find any tilt movies transformation files (.xf)")

    # sort based on tilt angles
    xf_files = sorted(
        xf_files,
        key=lambda x: float(
            x.replace(name, "").replace(".xf", "").split("_")[pos_tiltangle]
        ),
    )

    xf_frames = [np.loadtxt(os.path.join(xf_path, f), ndmin=2) for f in xf_files]

    return xf_frames, xf_files


def get_max_resolution(
    filename, path="."
):
    """Extract per-frame box and parx for SPR.

    Parameters
    ----------
    filename : str, Path
        Movie filename
    parameters : dict
        Main configurations taken from .pyp_config
    only_inside : bool, optional
        Whether to only extract particles inside image boundary, by default False
    use_frames : bool, optional
        Whether to use frames for coordinate extraction, by default False
    use_existing_frame_alignments : bool, optional
        Whether to use local trajectories saved from in ali/, by default False

    Returns
    ----------
    Estimated resolution
        Resolution in A
    """

    pkl = os.path.join(path, filename + ".pkl")
    assert (os.path.exists(pkl)), f"{pkl} does not exist, please re-run sprswarm"
    metadata_object = pyp_metadata.LocalMetadata(pkl)
    metadata = metadata_object.data

    for key in ["ctf"]:
        assert (key in metadata), f"{key} is not included in {pkl}, please re-run sprswarm"

    return metadata["ctf"].to_numpy()[12]


def spa_extract_coordinates(
    filename, parameters, only_inside, use_frames, use_existing_frame_alignments, path="."
):
    """Extract per-frame box and parx for SPR.

    Parameters
    ----------
    filename : str, Path
        Movie filename
    parameters : dict
        Main configurations taken from .pyp_config
    only_inside : bool, optional
        Whether to only extract particles inside image boundary, by default False
    use_frames : bool, optional
        Whether to use frames for coordinate extraction, by default False
    use_existing_frame_alignments : bool, optional
        Whether to use local trajectories saved from in ali/, by default False

    Returns
    ----------
    allboxes
        Box array for all frames in all particles
    allparxs
        Parx strings for all frames in all particles
    """

    pkl = os.path.join(path, filename + ".pkl")
    assert (os.path.exists(pkl)), f"{pkl} does not exist, please re-run sprswarm"
    metadata_object = pyp_metadata.LocalMetadata(pkl)
    metadata = metadata_object.data

    for key in ["image", "box", "ctf", "drift"]:
        assert (key in metadata), f"{key} is not included in {pkl}, please re-run sprswarm"

    boxx = metadata["box"].to_numpy()
    box = boxx[
        np.logical_and(boxx[:, 4] == 1, boxx[:, 5] >= parameters["extract_cls"])
    ]

    ctf = metadata["ctf"].to_numpy() # np.loadtxt(os.path.join(path,"{}.ctf".format(filename)))
    dims = np.array([ctf[6][0], ctf[7][0]])
    xf = metadata["drift"].to_numpy() # np.loadtxt(os.path.join(path,"{}.xf".format(filename)), ndmin=2)

    allboxes = []
    allparxs = []
    allparxs.append([])
    particle_parameters = dict()
    tilt_parameters = dict()
    cistem_parameters = []

    if not box.size > 0:
        logger.warning("No particles found on this micrograph, returning empty parfile")
        return allboxes, allparxs

    scores = False

    if "refine_parfile" in parameters.keys():
        refinement = project_params.resolve_path(parameters["refine_parfile"])
    else:
        refinement = "none"

    if (
         Path(refinement).exists() and refinement.endswith('.par')
    ):
        # parx file format read
        input_csp_dir = os.path.join(str(Path(refinement).parent), "../../csp" )
        reference_name = os.path.basename(refinement).split("_r01_")[0]
        micrographs = os.path.join(input_csp_dir, f"../{reference_name}.films")
        with open(micrographs) as f:
            micrograph_list = [line.strip() for line in f]
        if filename in micrograph_list:
            micrograph_index = micrograph_list.index(filename)
        else:
            raise Exception("There is no alignment information for this image from the input reference")

        index_file = os.path.join( input_csp_dir, "micrograph_particle.index" )
        if os.path.exists(index_file):
            with open(index_file) as f:
                index_dict = json.load(f)
            
            start, end = index_dict[str(micrograph_index)]
            step = end - start
            start += 3
            extracted_rows = np.loadtxt(refinement, dtype=float, comments="C", skiprows=start, max_rows=step, ndmin=2)
        else:
            pardata = np.loadtxt(refinement, dtype=float, comments="C", ndmin=2)
            extracted_rows = pardata[pardata[:, 7] == micrograph_index]

        allboxes = np.loadtxt(
                    os.path.join(input_csp_dir, filename  + ".allboxes"), ndmin=2
                ).astype(int)

        cistem_obj = Parameters()
        cistem_obj.from_parfile( parameters, extracted_rows, allboxes, filename, reference_name, input_csp_dir, save_binary=False)
        cistem_parameters = cistem_obj.get_data()
        particle_parameters = cistem_obj.get_extended_data().get_particles()
        tilt_parameters = cistem_obj.get_extended_data().get_tilts()

    else:
        ref = None
   
        boxsize = int(parameters["extract_box"]) * int(parameters["extract_bin"])

        pixel = (
            float(parameters["scope_pixel"])
            * float(parameters["data_bin"])
            * float(parameters["extract_bin"])
        )

        wgh = parameters["scope_wgh"]
        cs = parameters["scope_cs"]
        voltage = parameters["scope_voltage"]
        binning = float(parameters["data_bin"]) * float(parameters["extract_bin"])
        magnification = ctf[11][0]
        dstep = float(pixel) * magnification / 10000.0
        ccc = ctf[5][0]

        if "ctf_use_ast" in parameters.keys() and not parameters["ctf_use_ast"]:
            df1 = df2 = ctf[0][0]  # TOMOCTFFIND
            angast = 45.0
        else:
            df1 = ctf[2][0]  # CTFFIND3
            df2 = ctf[3][0]  # CTFFIND3
            angast = ctf[4][0]  # CTFFIND3

        # global .parx parameters
        dose = tilt = ppsi = ptheta = pphi = 0
        norm0 = norm1 = norm2 = 0
        a00 = a05 = a10 = a15 = 1
        a01 = a02 = a04 = a06 = a08 = a09 = 0
        a03 = a07 = a11 = a12 = a13 = a14 = 0

        sx = sy = 0
        mag = magnification
        film = 0
        presa = dpres = 0
        occ = 100
        sigma = 0.5
        logp = change = 0
        score = 0.5
        phase_shift = 0.0
        image_activity = 0
        beam_tilt_x = beam_tilt_y = 0.0
        image_shift_x = image_shift_y = 0.0
        image_index = 0
        region_index = 0
        frame_index = 0
        frame_shift_x = 0
        frame_shift_y = 0

        # tilt dict info
        tilt_angle = 0
        tilt_axis = 0

        # for frame in range(xf.shape[0]):
        last = parameters["movie_last"]
        z = xf.shape[0]
        if last >= 0 and last <= z:
            z = last
        local_frame = 0
        global_counter = 0
        # for micrograph input
        if parameters["movie_first"] == z:
            z += 1
        for frame in range(parameters["movie_first"], z):

            # atan2( a21 - a12, a22 + a11 )
            axis = math.degrees(
                math.atan2(xf[frame][2] - xf[frame][1], xf[frame][3] + xf[frame][0])
            )

            # current's frame transformation
            transformation = np.linalg.inv(
                np.vstack([xf[frame].take([0, 1, 4]), xf[frame].take([2, 3, 5]), [0, 0, 1]])
            )
            local_particle = 0

            for particle in range(box.shape[0]):

                # particle's coordinates with respect to center of micrograph
                coordinates = np.append(
                    box[particle, 0:2] + box[particle, 3] / 2 - dims / 2.0, 1
                )

                # correct for local drift if available
                if use_existing_frame_alignments:
                    # use local drifts saved in ali instead
                    local_drifts = "ali/local_drifts/{0}_P{1}_frames.xf".format(
                        filename, "%04d" % particle
                    )
                else:
                    local_drifts = "{0}/{1}/{1}_P{2}_frames.xf".format(
                        os.environ["PYP_SCRATCH"], filename, "%04d" % particle
                    )

                if os.path.exists(local_drifts):

                    if particle == 0 and frame == int(parameters["movie_first"]):
                        logger.info("Using local alignments %s" % local_drifts)

                    xf_local = np.loadtxt(local_drifts, ndmin=2)

                    # current's frame transformation
                    # XD: if local, rounds the global translations first, check if frame refinement does the same
                    transformation = np.linalg.inv(
                        np.vstack(
                            [
                                np.round(xf[frame]).take([0, 1, 4])
                                + [0, 0, xf_local[frame][4]],
                                np.round(xf[frame]).take([2, 3, 5])
                                + [0, 0, xf_local[frame][5]],
                                [0, 0, 1],
                            ]
                        )
                    )
                else:
                    # current's frame transformation
                    transformation = np.linalg.inv(
                        np.vstack(
                            [
                                xf[frame].take([0, 1, 4]),
                                xf[frame].take([2, 3, 5]),
                                [0, 0, 1],
                            ]
                        )
                    )

                if use_frames:
                    # transformed coordinates in current frame (boxer format)
                    pos = transformation.dot(coordinates)[0:2]
                else:
                    pos = coordinates[0:2]

                pos = pos + dims / 2.0  # - boxsize / 2.0
                box_pos = pos.round()

                # because can only extract particles in integer coordinates, account for the box error when inputting parx
                box_error = pos - box_pos

                # check if new box is contained in micrograph
                if (
                    box_pos[0] - (boxsize / 2.0) < 0
                    or box_pos[1] - (boxsize / 2.0) < 0
                    or box_pos[0] >= dims[0] - (boxsize / 2.0)
                    or box_pos[1] >= dims[1] - (boxsize / 2.0)
                ):
                    # print dims, boxsize
                    """
                    logger.info(
                        "Particle {3} = [ {0}, {1} ] falls outside frame {2} dimensions".format(
                            box_pos[0], box_pos[1], local_frame, particle
                        )
                    )
                    """
                    if only_inside:
                        logger.info("Skipping particle frame")
                        continue
                if (
                    ref is None
                    or not scores
                    and ref[particle][11] < parameters["csp_thresh"]
                    or scores
                    and ref[particle][14] >= parameters["csp_thresh"]
                ):

                    if ref is None:
                        psi, the, phi = 0, 0, 0
                    else:
                        # HF - preserve identity matrix for later frame alignment 
                        pass
                        """
                        psi, the, phi = np.radians(ref[particle][1:4])

                        a00 = cos(phi) * cos(the) * cos(psi) - sin(phi) * sin(psi)
                        a01 = -sin(phi) * cos(the) * cos(psi) + cos(phi) * sin(psi)
                        a02 = -sin(the) * cos(psi)

                        a04 = cos(phi) * cos(the) * sin(psi) + sin(phi) * cos(psi)
                        a05 = -sin(phi) * cos(the) * sin(psi) + cos(phi) * cos(psi)
                        a06 = -sin(the) * sin(psi)

                        a08 = sin(the) * cos(phi)
                        a09 = -sin(the) * sin(phi)
                        a10 = cos(the)
                        """

                    # correct for .box quantization error
                    if use_existing_frame_alignments:
                        xshift, yshift = sx + box_error[0], sy + box_error[1]
                    else:
                        xshift, yshift = sx, sy

                    scan_order, confidence, ptl_CCX = (
                        local_frame,
                        -local_frame,
                        local_frame + 1,
                    )

                    allboxes.append([box_pos[0], box_pos[1], local_frame])

                    cistem_parameters.append(
                        [global_counter + 1,
                            psi,
                            the,
                            phi,
                            xshift,
                            yshift,
                            df1,
                            df2,
                            angast,
                            phase_shift, 
                            image_activity, 
                            occ, 
                            logp, 
                            sigma, 
                            score, 
                            pixel, 
                            voltage, 
                            cs, 
                            wgh, 
                            beam_tilt_x, 
                            beam_tilt_y, 
                            image_shift_x, 
                            image_shift_y, 
                            box_pos[0],  # x coord
                            box_pos[1],  # y coord
                            0, # image_index
                            local_particle, # particle_index
                            local_frame, # tilt_index
                            0, # region_index 
                            0, # frame_index 
                            0, # frame_shift_x 
                            0, # frame_shift_y
                        ]
                    )

                    if local_frame not in tilt_parameters:
                        tilt_parameters[local_frame] = {}
                        tilt_parameters[local_frame][region_index] = Tilt(tilt_index=local_frame, 
                                                                        region_index=region_index, 
                                                                        shift_x=0.0, 
                                                                        shift_y=0.0, 
                                                                        angle=tilt_angle, 
                                                                        axis=-tilt_axis)

                    
                    image_index += 1

                    if local_particle not in particle_parameters:            
                        particle_parameters[local_particle] = Particle(particle_index=local_particle, 
                                                                    shift_x= xshift, 
                                                                    shift_y= yshift, 
                                                                    shift_z= 0, 
                                                                    psi=psi, 
                                                                    theta=the, 
                                                                    phi=phi, 
                                                                    x_position_3d= box_pos[0], 
                                                                    y_position_3d= box_pos[1], 
                                                                    z_position_3d= 1, 
                                                                    score=0.0, 
                                                                    occ=100.0)       

                        
                local_particle += 1
                global_counter += 1

            # if not using frames, we are done
            if not use_frames:
                break

            local_frame += 1

    cistem_parameters = np.array(cistem_parameters, ndmin=2)
    
    parameters_obj = Parameters()
    extended_parameters = ExtendedParameters()
    extended_parameters.set_data(particles=particle_parameters,
                                 tilts=tilt_parameters)
    parameters_obj.set_data(data=cistem_parameters, extended_parameters=extended_parameters)

    allparxs = [parameters_obj]

    return allparxs


def spa_extract_coordinates_legacy(
    filename, parameters, only_inside, use_frames, use_existing_frame_alignments, path="."
):
    """Extract per-frame box and parx for SPR.

    Parameters
    ----------
    filename : str, Path
        Movie filename
    parameters : dict
        Main configurations taken from .pyp_config
    only_inside : bool, optional
        Whether to only extract particles inside image boundary, by default False
    use_frames : bool, optional
        Whether to use frames for coordinate extraction, by default False
    use_existing_frame_alignments : bool, optional
        Whether to use local trajectories saved from in ali/, by default False

    Returns
    ----------
    allboxes
        Box array for all frames in all particles
    allparxs
        Parx strings for all frames in all particles
    """

    pkl = os.path.join(path, filename + ".pkl")
    assert (os.path.exists(pkl)), f"{pkl} does not exist, please re-run sprswarm"
    metadata_object = pyp_metadata.LocalMetadata(pkl)
    metadata = metadata_object.data

    for key in ["image", "box", "ctf", "drift"]:
        assert (key in metadata), f"{key} is not included in {pkl}, please re-run sprswarm"

    # read extended box file
    # if os.path.exists( os.path.join(path, "{}.boxx".format(filename))):
    #     boxx = np.loadtxt( os.path.join(path,"{}.boxx".format(filename)), ndmin=2)
    #     box = boxx[
    #         np.logical_and(boxx[:, 4] == 1, boxx[:, 5] >= parameters["extract_cls"])
    #     ]
    #     # box = boxx[ boxx[:,5] >= int(parameters['extract_cls'] ) ]
    # else:
    #     box = np.loadtxt(os.path.join(path,"{}.box".format(filename)), ndmin=2)

    boxx = metadata["box"].to_numpy()
    box = boxx[
        np.logical_and(boxx[:, 4] == 1, boxx[:, 5] >= parameters["extract_cls"])
    ]

    ctf = metadata["ctf"].to_numpy() # np.loadtxt(os.path.join(path,"{}.ctf".format(filename)))
    dims = np.array([ctf[6][0], ctf[7][0]])
    xf = metadata["drift"].to_numpy() # np.loadtxt(os.path.join(path,"{}.xf".format(filename)), ndmin=2)

    allboxes = []
    allparxs = []
    allparxs.append([])

    if not box.size > 0:
        logger.warning("You have empty particle coordinates, return empty parfile")
        return allboxes, allparxs

    scores = False

    if "refine_parfile" in parameters.keys():
        refinement = project_params.resolve_path(parameters["refine_parfile"])
    else:
        refinement = "none"

    if (
        "refine_parfile" in parameters.keys()
        and Path(refinement).exists()
        and not "relion_frames" in parameters["extract_fmt"]
    ):
        # find zero-indexed film number for this micrograph
        series = project_params.get_film_order(parameters, filename) - 1

        ref = np.array(
            [
                line.split()
                for line in open(refinement)
                if not line.startswith("C") and line.split()[7] == "{}".format(series)
            ],
            dtype=float,
        )

        if ref.shape[-1] > 13:
            scores = True

        if box.shape[0] != ref.shape[0]:
            raise Exception(
                "Number of particles and parameters do not match: {0} != {1}".format(
                    box.shape[0], ref.shape[0]
                )
            )
    else:
        ref = None
   
    boxsize = int(parameters["extract_box"]) * int(parameters["extract_bin"])

    pixel = (
        float(parameters["scope_pixel"])
        * float(parameters["data_bin"])
        * float(parameters["extract_bin"])
    )

    wgh = parameters["scope_wgh"]
    cs = parameters["scope_cs"]
    voltage = parameters["scope_voltage"]
    binning = float(parameters["data_bin"]) * float(parameters["extract_bin"])
    magnification = ctf[11]
    dstep = float(pixel) * magnification / 10000.0
    ccc = ctf[5]

    if "ctf_use_ast" in parameters.keys() and not parameters["ctf_use_ast"]:
        df1 = df2 = ctf[0]  # TOMOCTFFIND
        angast = 45.0
    else:
        df1 = ctf[2]  # CTFFIND3
        df2 = ctf[3]  # CTFFIND3
        angast = ctf[4]  # CTFFIND3

    # global .parx parameters
    dose = tilt = ppsi = ptheta = pphi = 0
    norm0 = norm1 = norm2 = 0
    a00 = a05 = a10 = a15 = 1
    a01 = a02 = a04 = a06 = a08 = a09 = 0
    a03 = a07 = a11 = a12 = a13 = a14 = 0

    sx = sy = 0
    mag = magnification
    film = 0
    presa = dpres = 0
    occ = 100
    sigma = 0.5
    logp = change = 0
    score = 0.5
    # for frame in range(xf.shape[0]):
    last = parameters["movie_last"]
    z = xf.shape[0]
    if last >= 0 and last <= z:
        z = last
    local_frame = 0
    global_counter = 0
    # for micrograph input
    if parameters["movie_first"] == z:
        z += 1
    for frame in range(parameters["movie_first"], z):

        # atan2( a21 - a12, a22 + a11 )
        axis = math.degrees(
            math.atan2(xf[frame][2] - xf[frame][1], xf[frame][3] + xf[frame][0])
        )

        # current's frame transformation
        transformation = np.linalg.inv(
            np.vstack([xf[frame].take([0, 1, 4]), xf[frame].take([2, 3, 5]), [0, 0, 1]])
        )
        local_particle = 0

        for particle in range(box.shape[0]):

            # particle's coordinates with respect to center of micrograph
            coordinates = np.append(
                box[particle, 0:2] + box[particle, 3] / 2 - dims / 2.0, 1
            )

            # correct for local drift if available
            if use_existing_frame_alignments:
                # use local drifts saved in ali instead
                local_drifts = "ali/local_drifts/{0}_P{1}_frames.xf".format(
                    filename, "%04d" % particle
                )
            else:
                local_drifts = "{0}/{1}/{1}_P{2}_frames.xf".format(
                    os.environ["PYP_SCRATCH"], filename, "%04d" % particle
                )

            if os.path.exists(local_drifts):

                if particle == 0 and frame == int(parameters["movie_first"]):
                    logger.info("Using local alignments %s" % local_drifts)

                xf_local = np.loadtxt(local_drifts, ndmin=2)

                # current's frame transformation
                # XD: if local, rounds the global translations first, check if frame refinement does the same
                transformation = np.linalg.inv(
                    np.vstack(
                        [
                            np.round(xf[frame]).take([0, 1, 4])
                            + [0, 0, xf_local[frame][4]],
                            np.round(xf[frame]).take([2, 3, 5])
                            + [0, 0, xf_local[frame][5]],
                            [0, 0, 1],
                        ]
                    )
                )
            else:
                # current's frame transformation
                transformation = np.linalg.inv(
                    np.vstack(
                        [
                            xf[frame].take([0, 1, 4]),
                            xf[frame].take([2, 3, 5]),
                            [0, 0, 1],
                        ]
                    )
                )

            if use_frames:
                # transformed coordinates in current frame (boxer format)
                pos = transformation.dot(coordinates)[0:2]
            else:
                pos = coordinates[0:2]

            pos = pos + dims / 2.0  # - boxsize / 2.0
            box_pos = pos.round()

            # because can only extract particles in integer coordinates, account for the box error when inputting parx
            box_error = pos - box_pos

            # check if new box is contained in micrograph
            if (
                box_pos[0] - (boxsize / 2.0) < 0
                or box_pos[1] - (boxsize / 2.0) < 0
                or box_pos[0] >= dims[0] - (boxsize / 2.0)
                or box_pos[1] >= dims[1] - (boxsize / 2.0)
            ):
                # print dims, boxsize
                """
                logger.info(
                    "Particle {3} = [ {0}, {1} ] falls outside frame {2} dimensions".format(
                        box_pos[0], box_pos[1], local_frame, particle
                    )
                )
                """
                if only_inside:
                    logger.info("Skipping particle frame")
                    continue
            if (
                ref is None
                or not scores
                and ref[particle][11] < parameters["csp_thresh"]
                or scores
                and ref[particle][14] >= parameters["csp_thresh"]
            ):

                if ref is None:
                    psi, the, phi = 0, 0, 0
                else:
                    # HF - preserve identity matrix for later frame alignment 
                    pass
                    """
                    psi, the, phi = np.radians(ref[particle][1:4])

                    a00 = cos(phi) * cos(the) * cos(psi) - sin(phi) * sin(psi)
                    a01 = -sin(phi) * cos(the) * cos(psi) + cos(phi) * sin(psi)
                    a02 = -sin(the) * cos(psi)

                    a04 = cos(phi) * cos(the) * sin(psi) + sin(phi) * cos(psi)
                    a05 = -sin(phi) * cos(the) * sin(psi) + cos(phi) * cos(psi)
                    a06 = -sin(the) * sin(psi)

                    a08 = sin(the) * cos(phi)
                    a09 = -sin(the) * sin(phi)
                    a10 = cos(the)
                    """

                if ref is not None:
                    if not scores:
                        (
                            count,
                            psi,
                            the,
                            phi,
                            sx,
                            sy,
                            mag,
                            film,
                            df1,
                            df2,
                            angast,
                            presa,
                            dpres,
                        ) = ref[particle][:13]
                    else:
                        (
                            count,
                            psi,
                            the,
                            phi,
                            sx,
                            sy,
                            mag,
                            film,
                            df1,
                            df2,
                            angast,
                            occ,
                            logp,
                            sigma,
                            score,
                            change,
                        ) = ref[particle][:16]

                # correct for .box quantization error
                if use_existing_frame_alignments:
                    xshift, yshift = sx + box_error[0], sy + box_error[1]
                else:
                    xshift, yshift = sx, sy

                scan_order, confidence, ptl_CCX = (
                    local_frame,
                    -local_frame,
                    local_frame + 1,
                )

                allboxes.append([box_pos[0], box_pos[1], local_frame])

                if False and "cc" in project_params.param(
                    parameters["refine_metric"], iteration=2
                ):

                    """
                    C FREALIGN NEW parameter file
                    C     1       2       3       4         5         6       7     8        9       10      11      12        13         14      15      16
                    C    NO     PSI   THETA     PHI       SHX       SHY     MAG  FILM      DF1      DF2  ANGAST     OCC      LOGP      SIGMA   SCORE  CHANGE
                    """
                    allparxs[0].append(
                        frealign_parfile.EXTENDED_CCLIN_PAR_STRING_TEMPLATE_WO_NO
                        % (
                            psi,
                            the,
                            phi,
                            xshift,
                            yshift,
                            mag,
                            film,
                            df1,
                            df2,
                            angast,
                            occ,
                            logp,
                            sigma,
                            score,
                            change,
                            local_particle,
                            tilt,
                            dose,
                            scan_order,
                            confidence,
                            ptl_CCX,
                            axis,
                            norm0,
                            norm1,
                            norm2,
                            a00,
                            a01,
                            a02,
                            a03,
                            a04,
                            a05,
                            a06,
                            a07,
                            a08,
                            a09,
                            a10,
                            a11,
                            a12,
                            a13,
                            a14,
                            a15,
                            ppsi,
                            ptheta,
                            pphi,
                        )
                    )

                else:
                    """C     1       2       3       4         5         6       7     8        9       10      11      12        13         14      15      16       17        18        19        20        21        22        23        24        25        26        27        28        29        30        31        32        33        34        35        36        37        38        39        40        41        42        43        44        45"""
                    """C    NO     PSI   THETA     PHI       SHX       SHY     MAG  FILM      DF1      DF2  ANGAST     OCC      LOGP      SIGMA   SCORE  CHANGE   PTLIND    TILTAN    DOSEXX    SCANOR    CNFDNC    PTLCCX      AXIS     NORM0     NORM1     NORM2  MATRIX00  MATRIX01  MATRIX02  MATRIX03  MATRIX04  MATRIX05  MATRIX06  MATRIX07  MATRIX08  MATRIX09  MATRIX10  MATRIX11  MATRIX12  MATRIX13  MATRIX14  MATRIX15      PPSI    PTHETA      PPHI"""

                    # frealign_v9
                    #           PSI   THETA     PHI       SHX       SHY     MAG  FILM      DF1      DF2  ANGAST     OCC     -LogP      SIGMA   SCORE  CHANGE
                    allparxs[0].append(
                        frealign_parfile.EXTENDED_NEW_PAR_STRING_TEMPLATE_WO_NO
                        % (
                            psi,
                            the,
                            phi,
                            xshift,
                            yshift,
                            mag,
                            film,
                            df1,
                            df2,
                            angast,
                            occ,
                            logp,
                            sigma,
                            score,
                            change,
                            local_particle,
                            tilt,
                            dose,
                            scan_order,
                            confidence,
                            ptl_CCX,
                            axis,
                            norm0,
                            norm1,
                            norm2,
                            a00,
                            a01,
                            a02,
                            a03,
                            a04,
                            a05,
                            a06,
                            a07,
                            a08,
                            a09,
                            a10,
                            a11,
                            a12,
                            a13,
                            a14,
                            a15,
                            ppsi,
                            ptheta,
                            pphi,
                        )
                    )
            local_particle += 1
            global_counter += 1

        # if not using frames, we are done
        if not use_frames:
            break

        local_frame += 1

    return allboxes, allparxs

def tomo_extract_coordinates_2d(
    num_spikes
):
    """Extract per-frame box and parx for SPR.

    Parameters
    ----------
    filename : str, Path
        Movie filename
    parameters : dict
        Main configurations taken from .pyp_config
    only_inside : bool, optional
        Whether to only extract particles inside image boundary, by default False
    use_frames : bool, optional
        Whether to use frames for coordinate extraction, by default False
    use_existing_frame_alignments : bool, optional
        Whether to use local trajectories saved from in ali/, by default False

    Returns
    ----------
    allboxes
        Box array for all frames in all particles
    allparxs
        Parx strings for all frames in all particles
    """

    allboxes = []
    allparxs = []
    allparxs.append([])

    magnification = 10000.0
      
    df1 = df2 = angast = 0

    # global .parx parameters
    dose = tilt = ppsi = ptheta = pphi = 0
    norm0 = norm1 = norm2 = 0
    a00 = a05 = a10 = a15 = 1
    a01 = a02 = a04 = a06 = a08 = a09 = 0
    a03 = a07 = a11 = a12 = a13 = a14 = 0

    film = 0
    occ = 100
    sigma = 0.5
    logp = change = 0
    score = 0.5

    local_frame = 0

    psi, the, phi = 0, 0, 0

    # correct for .box quantization error
    xshift, yshift = 0, 0

    scan_order, confidence, ptl_CCX = (
        local_frame,
        -local_frame,
        local_frame + 1,
    )

    axis = 0

    local_particle = 0

    for spk in range(num_spikes):    
        
        """C     1       2       3       4         5         6       7     8        9       10      11      12        13         14      15      16       17        18        19        20        21        22        23        24        25        26        27        28        29        30        31        32        33        34        35        36        37        38        39        40        41        42        43        44        45"""
        """C    NO     PSI   THETA     PHI       SHX       SHY     MAG  FILM      DF1      DF2  ANGAST     OCC      LOGP      SIGMA   SCORE  CHANGE   PTLIND    TILTAN    DOSEXX    SCANOR    CNFDNC    PTLCCX      AXIS     NORM0     NORM1     NORM2  MATRIX00  MATRIX01  MATRIX02  MATRIX03  MATRIX04  MATRIX05  MATRIX06  MATRIX07  MATRIX08  MATRIX09  MATRIX10  MATRIX11  MATRIX12  MATRIX13  MATRIX14  MATRIX15      PPSI    PTHETA      PPHI"""

        allparxs[0].append(
            frealign_parfile.EXTENDED_NEW_PAR_STRING_TEMPLATE_WO_NO
            % (
                psi,
                the,
                phi,
                xshift,
                yshift,
                magnification,
                film,
                df1,
                df2,
                angast,
                occ,
                logp,
                sigma,
                score,
                change,
                local_particle,
                tilt,
                dose,
                scan_order,
                confidence,
                ptl_CCX,
                axis,
                norm0,
                norm1,
                norm2,
                a00,
                a01,
                a02,
                a03,
                a04,
                a05,
                a06,
                a07,
                a08,
                a09,
                a10,
                a11,
                a12,
                a13,
                a14,
                a15,
                ppsi,
                ptheta,
                pphi,
            )
        )
        allboxes.append([0, 0, 0])
        local_particle += 1

    return allboxes, allparxs

@timer.Timer(
    "csp_extract_coordinates", text="Reading and converting coordinates took: {}", logger=logger.info
)
def csp_extract_coordinates(
    filename,
    parameters,
    working_path,
    current_path,
    skip,
    only_inside=False,
    use_frames=False,
    use_existing_frame_alignments=False,
):

    allparxs = []
    dataset = parameters["data_set"]
    is_spr = "spr" in parameters["data_mode"]
    iteration = parameters["refine_iter"]
    classes = 1 if iteration == 2 else int(project_params.param(parameters["class_num"], iteration))

    # if this folder exist, we have valid external parameter files
    parameter_file_folder = Path().cwd() / "frealign" / "maps" / f"{dataset}_r01_{iteration-1:02d}" 
            
    if not skip and (iteration > 2 or parameter_file_folder.exists()):

        logger.info("Skipping coordinate re-calculation (using existing metadata)")

        # we can use the parameter file already in the frealign/maps (decompressed by csp_split())
        for current_class in range(classes):
            name = f"{dataset}_r{current_class+1:02d}"
            
            # check if folder exists
            parameter_file_folder = Path().cwd() / "frealign" / "maps" / f"{name}_{iteration-1:02d}"        
            assert parameter_file_folder.exists(), f"{parameter_file_folder} does not exist, please re-launch refinement/classification."
            
            # check if the corresponding cistem parameter files exist
            parameter_file = parameter_file_folder / f"{filename}_r{current_class+1:02d}.cistem"
            extended_parameter_file = parameter_file_folder / f"{filename}_r{current_class+1:02d}_extended.cistem"

            # simply add it to the list
            if parameter_file.exists():
                assert (extended_parameter_file.exists()), f"{extended_parameter_file} does not exist, please check."
                alignment_parameters = Parameters.from_file(str(parameter_file))

                # convert the array into the one with frames (FIND >= 0)
                if use_frames and not alignment_parameters.has_frames():
                    
                    logger.info("Expanding data with frames")

                    # retrieve tiltseries alignment parameters from pkl file
                    pkl_file = f"pkl/{filename}.pkl"
                    assert Path(pkl_file).exists(), f"{pkl_file} does not exist."
                    metadata = pyp_metadata.LocalMetadata(pkl_file).data
                    if is_spr:
                        image_alignments = [metadata["drift"].to_numpy()]
                    else:
                        image_alignments = [metadata["drift"][image_idx].to_numpy() for image_idx in sorted(metadata["drift"].keys())]

                    # expand the data array with frames
                    alignment_parameters.convert_data_to_frames(image_alignment=image_alignments,
                                                                parameters=parameters,
                                                                is_spr=is_spr)

                allparxs.append(alignment_parameters)
            elif current_class == 0:
                logger.warning(f"No valid particle projections in this micrograph/tilt-series")

    else:

        logger.info("Executing coordinate extraction")

        if "tomo" in parameters["data_mode"].lower():

            # generate new parx file from previous parx (not containing frame)
            # NOTE: we move this part above (converting data into frames))
            from pyp.extract.tomo_extract import ensure_first_iter_csp_volumes

            ensure_first_iter_csp_volumes(parameters, name=filename)
            allparxs = tomo_extract_coordinates(
                filename, parameters, use_frames, extract_projections=False
            )
        else:

            logger.info("Creating parfile from scratch")
            allparxs = spa_extract_coordinates(
                filename,
                parameters,
                only_inside,
                use_frames,
                use_existing_frame_alignments,
                working_path
            )
    
    return allparxs


def sva_alignment_keys(series, virion, spike, particle_index):
    """Filenames that identify one spike in a 3DAVG volumes or alignments list.

    Picking names the volume ``{series}_vir####_spk####.mrc`` (spike index
    within the virion). Sub-volume extraction names it ``{series}_spk####.rec``
    with a series-wide index. ``particle_index`` is that series-wide index.
    """
    return (
        "%s_vir%04d_spk%04d.mrc" % (series, virion, spike),
        "%s_spk%04d.rec" % (series, particle_index),
    )


def _load_sva_alignment_rows(refinement, *, required=False):
    """Normalize promoted origins before the existing reconstruction scales."""
    from pyp.refine.tomo_avg.sva_origins import export_sva_rows

    rows = export_sva_rows(refinement, required=required)
    if rows is not None:
        return {os.path.basename(row[32]): row for row in rows}

    # Preserve the established loader for unpromoted/legacy tables.
    alignment = {}
    with open(refinement) as handle:
        for line in handle.readlines():
            values = line.split()
            if values:
                alignment[os.path.basename(values[-1])] = values
            else:
                logger.warning(f"Skipping empty line in {refinement}")
    return alignment


def tomo_extract_coordinates(
    filename, parameters, use_frames=True, extract_projections=False, show_progress=True
):
    """Extract per-frame box and parx for TOMO.

    Parameters
    ----------
    filename : str, Path
        Movie filename
    parameters : dict
        Main configurations taken from .pyp_config
    extract_projections : bool, optional
        TODO, by default False
    show_progress : bool, optional
        Draw the per-particle progress bar. Pass False when running inside
        mpi.submit_function_to_workers, which already draws one bar for all calls.

    Returns
    ----------
    allboxes
        Box array for all frames in all particles
    allparxs
        Parx strings for all frames in all particles
    """
    name = os.path.basename(filename)
    # distance_from_equator = float(parameters["tomo_vir_detect_band"])
    voltage = parameters["scope_voltage"]
    cs = parameters["scope_cs"]
    wgh = parameters["scope_wgh"]
    min_tilt = float(parameters["reconstruct_mintilt"])
    max_tilt = float(parameters["reconstruct_maxtilt"])
    
    if "refine_parfile_tomo" in parameters and ".txt" in project_params.resolve_path(parameters["refine_parfile_tomo"]):
        refinement = project_params.resolve_path(parameters["refine_parfile_tomo"])
    elif "refine_parfile" in parameters and ( project_params.resolve_path(parameters["refine_parfile"]).endswith(".parx")  or project_params.resolve_path(parameters["refine_parfile"]).endswith(".bz2") ):
        refinement = project_params.resolve_path(parameters["refine_parfile"])
    else:
        raise Exception("Refinement input file is missing")
    
    # get metadata from pickle
    pkl = Path("pkl") / f"{name}.pkl"
    assert (os.path.exists(pkl)), f"{pkl} does not exist, please re-run pre-processing"
    metadata_object = pyp_metadata.LocalMetadata(pkl)
    metadata = metadata_object.data

    # check if we have all required data
    for key in ["image", "tomo", "order", "ali", "tlt", "ctf"]:
        assert (key in metadata), f"{key} is not included in {pkl}, please re-run pre-processing"

    # Decompress
    # refinement = frealign_parfile.Parameters.decompress_parameter_file(
    # refinement, parameters["slurm_tasks"]
    # )

    cutboxsize = int(parameters["extract_box"]) * int(parameters["extract_bin"])

    # virions are binned by 2 by default, if spk file is provided this will be reset to 1
    subvol_bin = float(parameters["tomo_ext_binn"]) if "tomo_ext_binn" in parameters else 1

    if parameters.get("tomo_vir_rad", 0) > 0:
        virion_bin, virion_boxsize = get_vir_binning_boxsize(parameters["tomo_vir_rad"], parameters["scope_pixel"])
    else:
        virion_bin = 1
        virion_boxsize = 0

    # set virion box size
    if virion_boxsize > 0:
        virion_boxsize /= virion_bin
    else:
        virion_bin = 1
        virion_boxsize = 0

    # tomogram binning factor with respect to raw micrographs
    micrographsize_x, micrographsize_y = metadata["image"].at[0, "x"], metadata["image"].at[0, "y"] 
    binning = parameters["tomo_rec_binning"]

    pixel = (
        float(parameters["scope_pixel"])
        * float(parameters["data_bin"])
        * float(parameters["extract_bin"])
    )

    actual_pixel = float(parameters["scope_pixel"]) * float(parameters["data_bin"])

    # find zero-indexed film number for this micrograph
    film = project_params.get_film_order(parameters, filename) - 1

    allboxes_3d = []
    allboxes = []
    allparxs = []
    allparxs.append([])
    allimodboxes = []

    cistem_parameters = []
    particle_parameters = dict()
    tilt_parameters = dict()

    phase_shift = 0.0
    image_activity = 0
    beam_tilt_x = beam_tilt_y = 0.0
    image_shift_x = image_shift_y = 0.0
    image_index = 0
    region_index = 0
    frame_index = 0
    frame_shift_x = 0
    frame_shift_y = 0

    # get size of full unbinned reconstruction from .rec file
    rec_X, rec_Y, rec_Z = metadata["tomo"].at[0, "x"], metadata["tomo"].at[0, "y"], metadata["tomo"].at[0, "z"]
    recX, recY, recZ = [binning * _ for _ in [rec_X, rec_Y, rec_Z]]

    # Image center per IMOD's convention
    center_X, center_Y, center_Z = [x / 2 for x in [recX, recY, recZ]]

    # get some geometry values
    min_micrograph_x = (recX - micrographsize_x) / 2.0
    min_micrograph_y = (recY - micrographsize_y) / 2.0
    max_micrograph_x = recX - min_micrograph_x - cutboxsize
    max_micrograph_y = recY - min_micrograph_y - cutboxsize

    # find zero-tilt image
    tilts = metadata["tlt"].to_numpy()
    zero_tilt_line = np.argmin(abs(tilts))
    logger.info(f"Using image {zero_tilt_line} {tilts[zero_tilt_line]} as zero tilt image")

    scan_order_list = [_[0] for _ in metadata["order"].to_numpy()]
    assert (len(scan_order_list) == len(tilts)), f"Scanning order does not match to tilt angle. {len(scan_order_list)} != {len(tilts)}"

    # Identify manually ignored views
    excluded_views = []
    if "exclude" in metadata:
        [ excluded_views.append(int(f) + 1) for f in metadata["exclude"].to_numpy()[:,-1] ]

    if len(excluded_views) > 0:
        logger.info(f"Views to exclude {excluded_views}")


    image_counter = 1
    global_spike_counter = 0

    # Virion detection (e.g. mesh) can keep its spikes as plain series-wide picks in
    # "box" without any per-virion cut tables. Treat those as isolated particles,
    # otherwise every virion is skipped and the series has no particles at all.
    use_virions = "vir" in metadata and not (
        "box" in metadata
        and len(metadata["box"]) > 0
        and not glob.glob(f"sva/{glob.escape(name)}_vir????_cut.txt")
    )

    if use_virions:
        virion_coordinates = metadata["vir"].to_numpy()
    elif os.path.exists("mod/%s.txt" % name):
        virion_coordinates = np.loadtxt(
            "mod/%s.txt" % name,
            comments="particle_x",
            usecols=(list(range(10))),
            ndmin=2,
        )
    elif "box" in metadata:
        virion_coordinates = metadata["box"].to_numpy()
    else:
        from pyp.extract.tomo_extract import _load_series_coordinates, is_stack_extract_block

        flat_picks = _load_series_coordinates(name, parameters, metadata) if is_stack_extract_block(parameters) else None
        virion_coordinates = flat_picks if flat_picks is not None else np.empty((0, 3))

    # create xf from metadata
    metadata_object.writeTextFile(metadata["ali"].to_numpy(), os.path.join(os.environ["PYP_SCRATCH"], "%s.xf"))
    inversexf = Path(os.environ["PYP_SCRATCH"]) / f"{name}_inverse.xf"

    command = """
%s/bin/xfinverse << EOF
%s.xf
%s
1
EOF
""" % (
        get_imod_path(),
        os.path.join(os.environ["PYP_SCRATCH"], name),
        inversexf,
    )
    [output, error] = local_run.run_shell_command(command, log_level=logging.TRACE)

    os.remove(os.path.join(os.environ["PYP_SCRATCH"], f"{name}.xf"))
    inverse_xf_file = np.loadtxt(inversexf, ndmin=2)

    # preload frame motion correction files
    if use_frames:
        xf_frames, xf_files = tomo_load_frame_xf(parameters, name, xf_path=os.path.join(os.environ["PYP_SCRATCH"],name))

    # pre-load magnification matrix
    [output, error] = local_run.run_shell_command(
        "%s/bin/xf2rotmagstr %s" % (get_imod_path(), inversexf), log_level=logging.TRACE
    )
    xf_rot_mag = output.split("\n")

    if refinement.endswith("txt"):
        # preload 3D refinement file
        alignmentSVA = _load_sva_alignment_rows(
            refinement, required=parameters.get("sva_permanent_recenter", False)
        )

        fiducials = np.empty([0])
        if parameters.get("extract_gold"):
            if os.path.exists(f"mod/{name}_gold.mod"):
                command = "{0}/bin/model2point mod/{1}_gold.mod {2}_gold.txt".format(
                    get_imod_path(), name, Path(os.environ["PYP_SCRATCH"]) / name
                )
                local_run.run_shell_command(command)
                fiducials = np.loadtxt(
                    Path(os.environ["PYP_SCRATCH"]) / f"{name}_gold.txt", ndmin=2
                )
            elif "gold" in metadata:
                fiducials = metadata["gold"].to_numpy()

        # pre-load tilt-series alignment
        tilt_series_alignment = metadata["ali"].to_numpy()

        # read defocus estimation per individual tilt
        defocus_per_tilt = metadata["ctf"].to_numpy()

        # HF Liu: calculate the height of specimen in tomogram using mean z height of all particles
        if virion_coordinates.size > 0:
            z_specimen = (
                recZ
                - binning
                * (max(virion_coordinates[:, 2]) + min(virion_coordinates[:, 2]))
                / 2.0
            )
        else:
            z_specimen = 0
        height_specimen = (z_specimen - (recZ / 2)) * actual_pixel

        logger.info(f"The height of specimen in the tomogram is {height_specimen:.2f} A")

        # traverse all virions in tilt series
        logger.info(f"Parsing metadata for {virion_coordinates.shape[0]:,} particle(s)/virion(s)")
        with tqdm(desc="Progress", total=virion_coordinates.shape[0], file=TQDMLogger(), disable=not show_progress) as pbar:
            for vir in range(virion_coordinates.shape[0]):

                if os.path.exists("mod/%s.txt" % name):
                    BINNING_FOR_PICKING = 2
                    Z_FOR_PICKING = rec_Z
                    channel_x, channel_y, channel_z, liposome_x, liposome_y, liposome_z = list(
                        [x / BINNING_FOR_PICKING for x in virion_coordinates[vir][0:6]]
                    )

                    channel_y = (
                        channel_y - (Z_FOR_PICKING // (2 * (BINNING_FOR_PICKING))) + (rec_Z // 2)
                    )
                    virion_coordinates[vir, :3] = [channel_x, channel_z, channel_y]

                vir_x, vir_y, vir_z = [
                    binning * virion_coordinates[vir, 0],
                    binning * virion_coordinates[vir, 1],
                    recZ - binning * virion_coordinates[vir, 2],
                ]

                # check if we have picked spikes for this virion
                virion_file = "sva/%s_vir%04d_cut.txt" % (name, vir)
                if os.path.isfile(virion_file):
                    spikes_in_virion = np.loadtxt(
                        virion_file, comments="number", usecols=(list(range(32))), ndmin=2
                    )
                    if spikes_in_virion.shape[0] == 0:
                        logger.warning(
                            "File {0} contains no spikes. Skipping".format(virion_file)
                        )
                        continue
                elif not use_virions:
                    # use origin if we are using isolated particles
                    spikes_in_virion = np.zeros([1, 7])
                    virion_bin = 1
                else:
                    logger.warning(f"File {virion_file} not found. Skipping")
                    continue


                # for all spikes in current virion
                for spike in range(spikes_in_virion.shape[0]):
                    
                    particle_index = global_spike_counter

                    # extract local spike coordinates [0-479]
                    spike_x, spike_y, spike_z = spikes_in_virion[spike, 3:6]

                    # virion boxsize is supposed to be included in coordinates.txt
                    virion_boxsize = spikes_in_virion[spike, 6]

                    spike_x, spike_y, spike_z = spike_x, (virion_boxsize - spike_y), spike_z

                    # compute distance of current spike to virion equator
                    dist = abs(spike_z - virion_boxsize / 2)

                    # compute global spike coordinates from virus box size
                    spike_X = vir_x + (spike_x - virion_boxsize // 2) * virion_bin
                    spike_Y = vir_y + (spike_y - virion_boxsize // 2) * virion_bin
                    spike_Z = vir_z + (spike_z - virion_boxsize // 2) * virion_bin

                    # check if this spike was used in refinement
                    spike_string = ""

                    # Two names for the same spike. Picking writes
                    # {series}_vir####_spk####.mrc with the index inside the
                    # virion. Sub-volume extraction writes {series}_spk####.rec
                    # with a series-wide index (global_spike_counter). The
                    # virion number is not that index when a virion has many
                    # spikes; using it applies one particle's alignment to
                    # every spike on the virion.
                    spike_vol, particle_vol = sva_alignment_keys(
                        name, vir, spike, global_spike_counter
                    )

                    if spike_vol in alignmentSVA:
                        spike_string = alignmentSVA[spike_vol]
                    elif particle_vol in alignmentSVA:
                        spike_string = alignmentSVA[particle_vol]
                    else:
                        logger.trace(
                            "Skipping spike %s_vir%04d_spk%04d without alignments" % (name, vir, spike)
                        )
                        allboxes_3d.append([spike_X, spike_Y, spike_Z])
                        global_spike_counter += 1
                        continue

                    # extract euler angles from 3DAVG refinment
                    norm0, norm1, norm2 = list(map(float, spike_string[9:12]))
                    (
                        m00,
                        m01,
                        m02,
                        m03,
                        m04,
                        m05,
                        m06,
                        m07,
                        m08,
                        m09,
                        m10,
                        m11,
                        m12,
                        m13,
                        m14,
                        m15,
                    ) = list(map(float, spike_string[12:28]))

                    if math.isnan(norm0) or math.isnan(norm1) or math.isnan(norm2):
                        logger.warning(
                            f"Invalid normals found for particle {spike}: {norm0}, {norm1}, {norm2}. Resetting to 0, 0, 1."
                        )
                        norm0, norm1, norm2 = 0, 0, 1

                    # retreive offset from 3DAVG refinement
                    cutOffset = float(spike_string[31]) * subvol_bin

                    # reset offset since this column is used to store correlation scores
                    cutOffset = 0

                    # transform shifts to unbinned coordinates
                    m03 *= subvol_bin
                    m07 *= subvol_bin
                    m11 *= subvol_bin
    
                    # get the transformed 3D location after SVA
                    [dx, dy, dz] = getShiftsForRecenter(
                        [norm0, norm1, norm2],
                        [
                            m00,
                            m01,
                            m02,
                            m03,
                            m04,
                            m05,
                            m06,
                            m07,
                            m08,
                            m09,
                            m10,
                            m11,
                            m12,
                            m13,
                            m14,
                            m15,
                        ],
                        cutOffset,
                    )
                    transformed_3d_loc = [
                        spike_X + (dx * float(parameters["extract_bin"])),
                        spike_Y + (dy * float(parameters["extract_bin"])),
                        spike_Z + (dz * float(parameters["extract_bin"])),
                    ]

                    allboxes_3d.append(transformed_3d_loc)

                    tilt_image_counter = 1

                    # traverse all images in tilt series
                    for tilt in tilts:
                        
                        image_index = tilt_image_counter - 1
                        tilt_index = int(scan_order_list[tilt_image_counter - 1])
                        tilt_angle = tilt[0]

                        # check if tilt angle is valid and within acceptable range
                        if tilt < min_tilt or tilt > max_tilt:
                            logger.trace(
                                "Ignoring image at tilt angle {0} outside range [ {1}, {2} ].".format(
                                    tilt, min_tilt, max_tilt
                                )
                            )
                            tilt_image_counter += 1
                            continue

                        if tilt_image_counter in excluded_views:
                            logger.trace(
                                "Ignoring image at tilt angle {0} excluded during alignment.".format(
                                    tilt
                                )
                            )
                            tilt_image_counter += 1
                            continue

                        # convert to radians
                        angle = math.radians(tilt)

                        # 2D spike coordinates in current aligned projection image (with respect to image center)
                        tilt_x = (spike_X - center_X) * math.cos(angle) + (
                            spike_Z - center_Z
                        ) * math.sin(angle)
                        tilt_y = spike_Y - center_Y

                        # check if too close to gold fiducials
                        if fiducials.size > 0:
                            fiducials_in_tilt = fiducials[
                                fiducials[:, 2] == tilt_image_counter - 1
                            ]
                            near_gold = False
                            for i in range(fiducials_in_tilt.shape[0]):
                                # skip if gold fiducial falls withing box used for particle picking
                                if (
                                    math.hypot(
                                        fiducials_in_tilt[i, 0] * binning - (tilt_x + center_X),
                                        fiducials_in_tilt[i, 1] * binning - spike_Y,
                                    )
                                    < cutboxsize / 2.0
                                ):
                                    near_gold = True
                                    break

                            if near_gold:
                                logger.trace(
                                    "Skipping projection at %s degrees because it is too close to a gold fiducial" % tilt[0]
                                )
                                tilt_image_counter += 1
                                continue

                        T = inverse_xf_file[tilt_image_counter - 1, :6]

                        # get parameters from IMOD's affine transformation
                        for line in xf_rot_mag:
                            if (
                                "rot=" in line
                                and line.split()[0] == str(tilt_image_counter) + ":"
                            ):
                                axis, MAGNIFICATION = (
                                    float(line.split()[2][:-1]),
                                    float(line.split()[4][:-1]),
                                )
                        # transform 2D spike coordinates in projection
                        tilt_X = T[0] * tilt_x + T[1] * tilt_y + T[4] + center_X
                        tilt_Y = T[2] * tilt_x + T[3] * tilt_y + T[5] + center_Y

                        # The true 2D coordiantes on raw micrographs
                        tilt_X_true = tilt_X - min_micrograph_x
                        tilt_Y_true = tilt_Y - min_micrograph_y

                        # HF: re-center using translational shifts from sub-tomogram averaging
                        fp, particle_orientation = spa_euler_angles(
                            tilt,
                            -axis,
                            [norm0, norm1, norm2],
                            [
                                m00,
                                m01,
                                m02,
                                m03,
                                m04,
                                m05,
                                m06,
                                m07,
                                m08,
                                m09,
                                m10,
                                m11,
                                m12,
                                m13,
                                m14,
                                m15,
                            ],
                            cutOffset,
                        )

                        # add x y shifts from STA
                        tilt_X_true += fp[3]
                        tilt_Y_true += fp[4]

                        # make them integers and store the errors in the columns of parfile
                        tilt_X = int(math.floor(tilt_X_true))
                        tilt_Y = int(math.floor(tilt_Y_true))

                        tilt_X_err = tilt_X - tilt_X_true
                        tilt_Y_err = tilt_Y - tilt_Y_true
                        
                        fp[3] = tilt_X_err
                        fp[4] = tilt_Y_err

                        # tilt_X/Y are raw-image coordinates, whose lower limits are zero.
                        if (
                            tilt_X - (cutboxsize / 2.0) < 0
                            or tilt_X - (cutboxsize / 2.0) + min_micrograph_x
                            >= max_micrograph_x
                            or tilt_Y - (cutboxsize / 2.0) < 0
                            or tilt_Y - (cutboxsize / 2.0) + min_micrograph_y
                            >= max_micrograph_y
                        ):
                            logger.trace(
                                "Skipping position (%d,%d) because it falls outside the range [%d-%d, %d-%d]"
                                % (
                                    tilt_X - (cutboxsize / 2) + min_micrograph_x,
                                    tilt_Y - (cutboxsize / 2) + min_micrograph_y,
                                    min_micrograph_x,
                                    max_micrograph_x,
                                    min_micrograph_y,
                                    max_micrograph_y,
                                )
                            )
                            tilt_image_counter += 1
                            continue

                        """
                        # check if too close to previously selected projections
                        if len(allboxes) > 0:
                            # convert current position to np array
                            vector = np.array(allboxes, dtype="f")
                            # find all projections from this micrograph
                            vector = vector[vector[:, 2] == (tilt_image_counter - 1)][:, :2]
                            # calculate distance to all positions
                            if len(vector) > 0:
                                dmin = scipy.spatial.distance.cdist(
                                    np.array(
                                        [
                                            tilt_X - min_micrograph_x + x_correction,
                                            tilt_Y - min_micrograph_y + y_correction,
                                        ],
                                        ndmin=2,
                                    ),
                                    vector,
                                ).min()
                                if dmin < float(parameters["particle_rad"]) / float(
                                    parameters["scope_pixel"]
                                ):
                                    logger.warning(
                                        "Skipping projection %s too close to already selected position (distance of %f pixels)"
                                        % (tilt, dmin)
                                    )
                                    tilt_image_counter += 1
                                    continue
                        """

                        allimodboxes.append(
                            "%2.0f\t%2.0f\t%2.0f\n"
                            % (
                                tilt_X,  # - min_micrograph_x + cutboxsize / 2
                                tilt_Y,  # - min_micrograph_y # + cutboxsize / 2
                                tilt_image_counter - 1,
                            )
                        )

                        # use defocus for this tilt

                        df1 = defocus_per_tilt[tilt_image_counter - 1, 1]
                        df2 = defocus_per_tilt[tilt_image_counter - 1, 2]
                        angast = defocus_per_tilt[tilt_image_counter - 1, 3]

                        if parameters["csp_ctf_handedness"]:
                            ctf_tilt_angle = angle * -1
                        else:
                            # i.e. EMPIAR-10164
                            ctf_tilt_angle = angle

                        # x-distance of tilt-axis to center of image
                        # variable axis is from invert transform back to raw micrographs and is right handedness; positive angle - counterclockwise rotation
                        tilt_axis_radians = math.radians(-axis)
                        x_shift = tilt_series_alignment[tilt_image_counter - 1, -2]
                        y_shift = tilt_series_alignment[tilt_image_counter - 1, -1]

                        distance_to_axis = (
                            math.cos(tilt_axis_radians) * x_shift
                            - math.sin(tilt_axis_radians) * y_shift
                        )
                        tilt_based_height = (
                            distance_to_axis * math.tan(ctf_tilt_angle) * actual_pixel
                        )

                        defocus_offset = (
                            -tilt_based_height
                            + height_specimen * math.cos(ctf_tilt_angle)
                            - actual_pixel * (spike_Z - center_Z) * math.cos(ctf_tilt_angle)
                            + actual_pixel * (spike_X - center_X) * math.sin(ctf_tilt_angle)
                        )
                        # defocus_offset = DefocusOffsetFromCenter( transformed_3d_loc, [center_X, center_Y, center_Z], tilt, T, 300.0 ) * actual_pixel
                        df1 += defocus_offset
                        df2 += defocus_offset

                        # print( "%d = "%(tilt_image_counter), defocus_offset )
                        if not float(parameters["scope_cs"]) > 0:
                            df1 = 0
                            df2 = 0

                        # format parameter sequence and add to current .par file
                        ppsi = ptheta = pphi = 0

                        occ = 100
                        sigma = 1
                        score = random.uniform(0, 1) * 10
                        logp = 0

                        ppsi = particle_orientation[0]
                        ptheta = particle_orientation[1]
                        pphi = particle_orientation[2]

                        allboxes.append(
                            [
                                tilt_X,
                                tilt_Y,
                                tilt_image_counter - 1,
                            ]
                        )
                        cistem_parameters.append([image_counter,
                                                fp[0],
                                                fp[1],
                                                fp[2],
                                                fp[3] * pixel,
                                                fp[4] * pixel,
                                                df1,
                                                df2,
                                                angast,
                                                phase_shift, 
                                                image_activity, 
                                                occ, 
                                                logp, 
                                                sigma, 
                                                score, 
                                                actual_pixel, 
                                                voltage, 
                                                cs, 
                                                wgh, 
                                                beam_tilt_x, 
                                                beam_tilt_y, 
                                                image_shift_x, 
                                                image_shift_y, 
                                                tilt_X,
                                                tilt_Y,
                                                image_index, 
                                                particle_index,
                                                tilt_index,
                                                region_index, 
                                                frame_index, 
                                                frame_shift_x, 
                                                frame_shift_y,
                                                ])
                        
                        if tilt_index not in tilt_parameters:
                            tilt_parameters[tilt_index] = {}
                            tilt_parameters[tilt_index][region_index] = Tilt(tilt_index=tilt_index, 
                                                                            region_index=region_index, 
                                                                            shift_x=0.0, 
                                                                            shift_y=0.0, 
                                                                            angle=tilt_angle, 
                                                                            axis=-axis)

                        tilt_image_counter += 1
                        image_counter += 1

                        if particle_index not in particle_parameters:            
                            particle_parameters[particle_index] = Particle(particle_index=particle_index, 
                                                                        shift_x=particle_orientation[3], 
                                                                        shift_y=particle_orientation[4], 
                                                                        shift_z=particle_orientation[5], 
                                                                        psi=ppsi, 
                                                                        theta=ptheta, 
                                                                        phi=pphi, 
                                                                        x_position_3d=transformed_3d_loc[0], 
                                                                        y_position_3d=transformed_3d_loc[1], 
                                                                        z_position_3d=transformed_3d_loc[2], 
                                                                        score=0.0, 
                                                                        occ=100.0)
                    global_spike_counter += 1
                pbar.update(1)
                
    elif refinement.endswith(".parx"):
        # parx file format read
        logger.info(f"Reading alignment parameters from {os.path.basename(refinement)}")
        input_csp_dir = os.path.join(str(Path(refinement).parent), "../../csp" )
        reference_name = os.path.basename(refinement).split("_r01_")[0]
        micrographs = os.path.join(input_csp_dir, f"../{reference_name}.films")
        with open(micrographs) as f:
            micrograph_list = [line.strip() for line in f]
        if filename in micrograph_list:
            micrograph_index = micrograph_list.index(filename)
        else:
            raise Exception("There is no alignment information for this image in the input reference")

        index_file = os.path.join( input_csp_dir, "micrograph_particle.index" )
        if os.path.exists(index_file):
            with open(index_file) as f:
                index_dict = json.load(f)
            
            start, end = index_dict[str(micrograph_index)]
            step = end - start
            start += 3
            extracted_rows = np.loadtxt(refinement, dtype=float, comments="C", skiprows=start, max_rows=step, ndmin=2)
        else:
            pardata = np.loadtxt(refinement, dtype=float, comments="C", ndmin=2)
            extracted_rows = pardata[pardata[:, 7] == micrograph_index]

        allboxes = np.loadtxt(
            os.path.join(input_csp_dir, filename  + ".allboxes"), ndmin=2
        ).astype(int)

        cistem_obj = Parameters()
        cistem_obj.from_parfile( parameters, extracted_rows, allboxes, filename, reference_name, input_csp_dir, save_binary=False)
        cistem_parameters = cistem_obj.get_data()
        particle_parameters = cistem_obj.get_extended_data().get_particles()
        tilt_parameters = cistem_obj.get_extended_data().get_tilts()
    elif refinement.endswith(".bz2"):
        cistem_obj = Parameters()
        parameter_file_folder = Path().cwd() / "frealign" / "maps" / f"{parameters['data_set']}_r01_{parameters['refine_iter']-1:02d}"
        binary_file = parameter_file_folder/f"{filename}_r01.cistem"
        extended_file = parameter_file_folder/f"{filename}_r01_extended.cistem"
        cistem_obj.from_binary( input_binary=str(binary_file), extended_binary=str(extended_file))
        cistem_parameters = cistem_obj.get_data()
        particle_parameters = cistem_obj.get_extended_data().get_particles()
        tilt_parameters = cistem_obj.get_extended_data().get_tilts()
        
    if len(cistem_parameters) == 0:
        logger.warning("No valid particle projections in this micrograph/tilt-series")
        return np.array([])
    else:
        cistem_parameters = np.array(cistem_parameters, ndmin=2)

    parameters_obj = Parameters()
    extended_parameters = ExtendedParameters()
    extended_parameters.set_data(particles=particle_parameters,
                                 tilts=tilt_parameters)
    parameters_obj.set_data(data=cistem_parameters, extended_parameters=extended_parameters)
    parameters_obj.update_particle_score()

    allparxs = [parameters_obj]

    return allparxs

@timer.Timer(
    "get image particle index", text="Get image particles index took: {}", logger=logger.info
)
def get_image_particle_index(parameters, parfile, path="."):
    """
    Calculate index for each micrograph to quickly access to the particles that belong to it in the parfiles
    """
    micrographs = "{}.films".format(parameters["data_set"])
    micrograph_list = np.loadtxt(micrographs, dtype=str, ndmin=2)
    film_col = 7
    index = {}
    start = 0
    par_data = frealign_parfile.Parameters.from_file(parfile, toColumn=film_col).data[:, :8]
    for id in range(len(micrograph_list)):
        end = par_data[par_data[:, film_col] == id].shape[0]
        index.update({int(id): (start, start + end)})
        start += end 

    index_file = path + "/micrograph_particle.index"

    with open(index_file, 'w') as fp:
        json.dump(index, fp, indent=4,separators=(',', ': '))


def compute_global_weights(par_data, weights_file: str = "global_weight.txt"):

    par_obj = cistem_star_file.Parameters()

    FILM_COL = par_obj.get_index_of_column(cistem_star_file.IMAGE_IS_ACTIVE)
    SCANORD_COL = par_obj.get_index_of_column(cistem_star_file.TIND)
    OCC_COL = par_obj.get_index_of_column(cistem_star_file.OCCUPANCY)
    SCORE_COL = par_obj.get_index_of_column(cistem_star_file.SCORE) 

    import pandas as pd
    
    # only consider projections that have occ > 0
    par_data = par_data[par_data[:, OCC_COL] > 0.0]
    df = pd.DataFrame(data=par_data[:, [SCORE_COL, SCANORD_COL]], 
                      columns=["SCORE", "SCANORD"])
    
    sum_scores = df.groupby("SCANORD").sum()
    counts = df.groupby("SCANORD").size().reset_index(name='count')

    weights = []

    for scanord, row in sum_scores.iterrows():
        sum_score = row["SCORE"]

        while scanord >= len(weights):
            weights.append(-1.0)

        weights[int(scanord)] = sum_score
    
    for index, row in counts.iterrows():
        scanord = row["SCANORD"]
        count = row["count"]

        weights[int(scanord)] /= count

    with open(weights_file, "w") as f:
        f.write("\n".join(list(map(str, weights))))


def compute_global_weights_from_par(parfile: str, weights_file: str = "global_weight.txt"):

    FILM_COL = 8 - 1
    SCANORD_COL = 20 - 1
    OCC_COL = 12 - 1
    SCORE_COL = 15 - 1 

    import pandas as pd
    par_data = frealign_parfile.Parameters.from_file(parfile).data
    
    # only consider projections that have occ > 0
    par_data = par_data[par_data[:, OCC_COL] > 0.0]
    df = pd.DataFrame(data=par_data[:, [SCORE_COL, SCANORD_COL]], 
                      columns=["SCORE", "SCANORD"])
    
    sum_scores = df.groupby("SCANORD").sum()
    counts = df.groupby("SCANORD").size().reset_index(name='count')

    weights = []

    for scanord, row in sum_scores.iterrows():
        sum_score = row["SCORE"]

        while scanord >= len(weights):
            weights.append(-1.0)

        weights[int(scanord)] = sum_score
    
    for index, row in counts.iterrows():
        scanord = row["SCANORD"]
        count = row["count"]

        weights[int(scanord)] /= count

    with open(weights_file, "w") as f:
        f.write("\n".join(list(map(str, weights))))
                   

def get_particles_tilt_index(par_data, ptl_col):
    """
    Calculate index for each particles to quickly access to the particle tilt series that belong to it in the parfile
    idea from alimanfoo/find_runs.py
    """

    ptlid = par_data[:, ptl_col].ravel()
    n = ptlid.shape[0]
    loc_run_start = np.empty(n, dtype=bool)
    loc_run_start[0] = True
    np.not_equal(ptlid[:-1], ptlid[1:], out=loc_run_start[1:])

    sections = np.nonzero(loc_run_start)
    index = np.append(sections, n)
    index = np.hstack((np.reshape(index[:-1], (-1, 1)), np.reshape(index[1:], (-1, 1))))

    return index


def array2formatstring(a, format):
    return format % tuple(a)


def generate_ministar(image_list, z_thickness, tomo_binning, cls=1, output_path="." ):
    # generate a mini star file for Artix display only
    header = """
# version 30001 by xpytools

data_particles

loop_
_rlnTomoName #1
_rlnCoordinateX #2
_rlnCoordinateY #3
_rlnCoordinateZ #4
_rlnAngleRot #5
_rlnAngleTilt #6
_rlnAnglePsi #7
_rlnOriginXAngst #8
_rlnOriginYAngst #9
_rlnOriginZAngst #10 
_rlnLogLikeliContribution #11
_rlnClassNumber #12"""

    # par_obj = cistem_star_file.Parameters()
    # film_col = par_obj.get_index_of_column(cistem_star_file.IMAGE_IS_ACTIVE)

    for binary_file in image_list:
        this_image_data = cistem_star_file.Parameters.from_file(binary_file)

        name = os.path.basename(binary_file).replace("_r%02d.cistem" % cls,"")

        # box_str = np.loadtxt(os.path.join("csp", name + "_boxes3d.txt" ), dtype="str", comments="  PTLIDX" )
        metafile = os.path.join(name, name + ".pkl")
        pkl_data = pyp_metadata.LocalMetadata(metafile, is_spr=False).data
        coordinats_all = pkl_data["box"].to_numpy()

        # par_data = this_image_data.get_data()
        particle_dict = this_image_data.get_extended_data().get_particles()

        # get unique lines by shift down rows by 1 
        # meta = par_data[:, occ_col:]
        # nan_row = np.full((1, meta.shape[1]), np.nan)
        # shifted_meta = np.vstack((nan_row, meta[:-1, :]))

        # unique_lines = meta[meta[:, ptl_index - occ_col ] != shifted_meta[:, ptl_index - occ_col]]
        output = []
        
        full_thickness = z_thickness
        tomo_x = pkl_data["tomo"].values[0][0]
        tomo_y = pkl_data["tomo"].values[0][1]
        tomo_z = pkl_data["tomo"].values[0][2]
        full_tomo_x = tomo_x * tomo_binning
        full_tomo_y = tomo_y * tomo_binning


        for pid in particle_dict.keys():
            particle_obj = particle_dict[pid]
            
            # coords = coordinats_all[int(pid), :]
            # x, y, z = coords
            x = particle_obj.x_position_3d / tomo_binning
            y = particle_obj.y_position_3d / tomo_binning
            z = particle_obj.z_position_3d / tomo_binning

            relion_x, relion_y, relion_z = spk2Relion(x, y, z, tomo_binning, full_tomo_x, full_tomo_y, thickness=full_thickness, tomo_x_bin=tomo_x, tomo_y_bin=tomo_y, tomo_z_bin=tomo_z)

            ppsi = particle_obj.psi
            ptheta = particle_obj.theta
            pphi = particle_obj.phi
            pshiftx = particle_obj.shift_x
            pshifty = particle_obj.shift_y
            pshiftz = particle_obj.shift_z
            rot, tilt, psi, dx, dy, dz = cistem2_alignment2Relion(ppsi, ptheta, pphi, pshiftx, pshifty, pshiftz)
            score = particle_obj.score
            occ = particle_obj.occ

            relion_z = z_thickness - relion_z
            # relion_x = full_tomo_x - relion_x
            # relion_y = full_tomo_y - relion_y
            output.append([name, relion_x, relion_y, relion_z, rot, tilt, psi, dx, dy, dz, score, occ])

        alignment_array = np.array(output)
        # output_array = np.hstack((clean_box, alignment_array))

        if not os.path.exists(output_path):
            os.makedirs(output_path, exist_ok=True)

        np.savetxt(os.path.join(output_path, name + "_K%d.star" % cls), alignment_array, fmt="%s", header=header, delimiter="\t", comments="")


def global_par2cistem(refinement, parameters):

    # parx file format read
    logger.info(f"Reading alignment parameters from {os.path.basename(refinement)}")

    output_dir = refinement.replace(".par", "")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    input_csp_dir = os.path.join(str(Path(refinement).parent) , "../../csp/")
    reference_name = parameters["data_set"]
    micrographs = os.path.join(input_csp_dir, f"../{reference_name}.films")
    with open(micrographs) as f:
        micrograph_list = [line.strip() for line in f]
    
    mpi_funcs, mpi_args = [ ], [ ]

    for micrograph_index, filename in enumerate(micrograph_list):
        
        index_file = os.path.join( input_csp_dir, "micrograph_particle.index" )
        if os.path.exists(index_file):
            with open(index_file) as f:
                index_dict = json.load(f)
            
            start, end = index_dict[str(micrograph_index)]
            step = end - start
            start += 3
            extracted_rows = np.loadtxt(refinement, dtype=float, comments="C", skiprows=start, max_rows=step, ndmin=2)
        else:
            pardata = np.loadtxt(refinement, dtype=float, comments="C", ndmin=2)
            extracted_rows = pardata[pardata[:, 7] == micrograph_index]

        allboxes = np.loadtxt(
                    os.path.join(input_csp_dir, filename  + ".allboxes"), ndmin=2
                ).astype(int)

        cistem_obj = cistem_star_file.Parameters()
        mpi_args.append([(parameters, extracted_rows, allboxes, filename, refinement, input_csp_dir, output_dir)])
        
        mpi_funcs.append(cistem_obj.from_parfile)
        # cistem_obj.from_parfile(parameters, extracted_rows, allboxes, filename, refinement, input_csp_dir, output_dir)
     
    mpi.submit_function_to_workers(mpi_funcs, mpi_args, log_level=logging.NOTSET)


def _symlink_upstream_asset(parameters, relative_path):
    local = Path(relative_path)
    if local.exists():
        return local
    found = project_params.find_in_data_ancestors(
        parameters.get("data_parent"), *relative_path.split("/")
    )
    if found is None:
        return None
    local.parent.mkdir(parents=True, exist_ok=True)
    symlink_relative(str(Path(found).resolve()), str(local))
    return local


def _find_picking_volumes_file(parameters):
    data_set = parameters["data_set"]
    volumes_file = project_params.find_in_data_ancestors(
        parameters.get("data_parent"), "frealign", f"{data_set}_original_volumes.txt"
    )
    if volumes_file is not None:
        return str(volumes_file)
    matches = project_params.glob_in_nearest_data_ancestor(
        parameters.get("data_parent"), "frealign/*_original_volumes.txt"
    )
    if matches:
        return matches[-1]
    local = os.path.join("frealign", f"{data_set}_original_volumes.txt")
    if os.path.exists(local):
        return local
    return None


def _upstream_particle_export_root(parameters):
    for root in project_params.iter_data_ancestor_roots(
        parameters.get("data_parent") or ""
    ):
        if glob.glob(os.path.join(root, "frealign", "*_original_volumes.txt")):
            return root
        if os.path.isdir(os.path.join(root, "frealign", "maps")):
            return root
        if os.path.isdir(os.path.join(root, "mod")) and os.path.isdir(
            os.path.join(root, "pkl")
        ):
            return root
    return project_params.primary_data_parent(parameters.get("data_parent") or "")


def _merge_project_params(export_parameters, project_path):
    parent_params = project_params.load_parameters(project_path)
    if not parent_params or parent_params == 0:
        return export_parameters
    merged = export_parameters.copy()
    for key, value in parent_params.items():
        if key not in merged or merged.get(key) in (None, 0, "", "none"):
            if value not in (None, "", "none"):
                merged[key] = value
    return merged


def _symlink_upstream_tilt_series_assets(parameters, micrograph):
    for rel_path in (
        f"pkl/{micrograph}.pkl",
        f"mrc/{micrograph}.rec",
        f"mrc/{micrograph}.mrc",
        f"raw/{micrograph}.mrc",
        f"mrc/{micrograph}_bin.ali",
        f"mrc/{micrograph}.ali",
        f"mod/{micrograph}.spk",
        f"mod/{micrograph}.txt",
        f"mod/{micrograph}.openmod",
        f"mod/{micrograph}.vir",
    ):
        _symlink_upstream_asset(parameters, rel_path)

    picking_root = _upstream_particle_export_root(parameters)
    if picking_root and os.path.isdir(os.path.join(picking_root, "sva")):
        os.makedirs("sva", exist_ok=True)
        for src in glob_name(os.path.join(picking_root, "sva", micrograph), "_vir*.txt"):
            dst = os.path.join("sva", os.path.basename(src))
            if not os.path.exists(dst):
                symlink_relative(str(Path(src).resolve()), dst)


def _find_upstream_ali(project_path, micrograph):
    for candidate in (
        os.path.join(project_path, "mrc", f"{micrograph}.ali"),
        os.path.join(project_path, "mrc", f"{micrograph}_bin.ali"),
    ):
        if os.path.exists(candidate):
            return candidate
    return None


def _stage_spike_model(metadata, micrograph, ext_params, binning, picking_root=None):
    """Use the .spk the old picking extract used: local file, then mod/, then pickle box.

    Picking often persists coordinates only in the pickle. meta2PYP already writes
    {micrograph}.spk via writeModelFile. Rewriting that from box with an extra
    /tomo_rec_binning puts particles at the wrong SHIFT.
    """
    for suffix in (".spk", ".txt", ".openmod"):
        if os.path.exists(f"{micrograph}{suffix}"):
            return True
    if picking_root:
        for suffix in (".spk", ".txt", ".openmod"):
            src = os.path.join(picking_root, "mod", f"{micrograph}{suffix}")
            if os.path.exists(src):
                symlink_relative(str(Path(src).resolve()), f"{micrograph}{suffix}")
                return True
    return _write_spk_from_box(metadata, micrograph, ext_params, binning)


def _write_spk_from_box(metadata, micrograph, ext_params, binning):
    """Write {micrograph}.spk from pickle box (already binned IMOD/.spk coordinates)."""
    if "box" not in metadata.data:
        return False

    box = metadata.data["box"].to_numpy()
    if box.size == 0:
        return False

    spike_radius = (
        ext_params.get("tomo_pick_rad")
        or ext_params.get("tomo_spk_rad")
        or ext_params.get("particle_rad")
        or 50
    )
    binned_spike_radius = spike_radius / (
        float(ext_params["scope_pixel"])
        * float(ext_params.get("data_bin", 1))
        * float(binning)
    )
    # IMOD -sphere rejects fractional radii (e.g. 3.17 from Å / pixel / bin).
    binned_spike_radius = max(1, int(round(binned_spike_radius)))
    # box xyz is already in the binned tomogram / .spk frame (e.g. 5–335 on a 340
    # pixel reconstruction). Dividing by tomo_rec_binning again was the dedicated
    # extract-block bug: SHIFT then used ~center-of-tilt instead of the pick.
    coords = box[:, :3]
    if box.shape[1] > 3:
        radius_col = box[:, 3:4]
    else:
        radius_col = np.full((box.shape[0], 1), binned_spike_radius)
    pyp_coordinates = np.hstack([coords, radius_col])[:, [0, 2, 1, 3]]
    imod.coordinates_to_model_file(
        pyp_coordinates, f"{micrograph}.spk", radius=binned_spike_radius
    )
    return os.path.exists(f"{micrograph}.spk")


def _merge_rec_subtomograms_to_stack(micrograph, extraction_size):
    from pyp.inout.image.core import get_image_dimensions

    local_stack = f"{micrograph}_stack.mrc"
    rec_files = glob_spike_files(micrograph)
    if not rec_files:
        return None

    proj_stack = []
    for rec_file in rec_files:
        if get_image_dimensions(rec_file)[0:2] != [extraction_size, extraction_size]:
            continue
        proj_file = rec_file.replace(".rec", "_proj.mrc")
        command = (
            f"{get_imod_path()}/bin/xyzproj -input '{rec_file}' -axis Y "
            f"-angles 0,0,0 -output '{proj_file}'; rm -f '{rec_file}'"
        )
        local_run.run_shell_command(command, log_level=logging.TRACE)
        if os.path.exists(proj_file):
            proj_stack.append(proj_file)

    if not proj_stack:
        return None

    mrc.merge_fast(proj_stack, local_stack, remove=True)
    return local_stack if os.path.exists(local_stack) else None


def _extract_particle_stack(project_path, micrograph, export_parameters, stack_mrcs):
    from pyp import merge
    from pyp.detect import tomo as detect_tomo

    pkl_file = os.path.join(project_path, "pkl", f"{micrograph}.pkl")
    if not os.path.exists(pkl_file):
        logger.warning(f"Missing upstream {pkl_file}")
        return None

    ali_file = _find_upstream_ali(project_path, micrograph)
    if ali_file is None:
        logger.warning(f"Missing aligned tilt-series for {micrograph}")
        return None

    ext_params = _merge_project_params(export_parameters, project_path)
    if ext_params.get("tomo_ext_fmt", "none") == "none":
        ext_params["tomo_ext_fmt"] = "3DAVG"
    if ext_params.get("tomo_ext_size", 0) <= 0:
        ext_params["tomo_ext_size"] = ext_params.get("extract_box") or 128
    if ext_params.get("tomo_ext_binn", 0) <= 0:
        ext_params["tomo_ext_binn"] = 1
    ext_params["data_mode"] = "tomo"

    metadata = pyp_metadata.LocalMetadata(pkl_file, is_spr=False)
    binning = int(ext_params.get("tomo_rec_binning", 1) or 1)
    x = y = None
    if "global_ctf" in metadata.data:
        ctf = metadata.data["global_ctf"].to_numpy().astype(int)
        if ctf.ndim == 2 and ctf.shape[0] > 7:
            x, y = int(ctf[6, 0]), int(ctf[7, 0])
        elif ctf.ndim == 1 and ctf.size > 7:
            x, y = int(ctf[6]), int(ctf[7])
    if not x or not y:
        tomo_x, tomo_y = metadata.data["tomo"].to_numpy().astype(int)[0, 0:2]
        x, y = int(tomo_x) * binning, int(tomo_y) * binning
    excluded_views = []
    if "exclude" in metadata.data:
        excluded_views = [int(f) + 1 for f in metadata.data["exclude"].to_numpy()[:, -1]]
    tilt_options = merge.get_tilt_options(ext_params, excluded_views)
    extraction_size = int(ext_params.get("tomo_ext_size", 128))

    scratch = os.path.join(
        os.environ.get("PYP_SCRATCH", "/tmp"), f"relion_export_{micrograph}"
    )
    os.makedirs(scratch, exist_ok=True)
    current_dir = os.getcwd()
    try:
        os.chdir(scratch)
        if not os.environ.get("PYP_SCRATCH"):
            os.environ["PYP_SCRATCH"] = scratch

        metadata.meta2PYP(path=scratch, data_path=os.path.join(project_path, "raw/"))

        rec = os.path.join(project_path, "mrc", f"{micrograph}.rec")
        if os.path.exists(rec):
            symlink_relative(str(Path(rec).resolve()), f"{micrograph}.rec")
        else:
            logger.warning(f"Missing upstream tomogram {rec}")
            return None

        symlink_relative(str(Path(ali_file).resolve()), f"{micrograph}.ali")

        has_coords = _stage_spike_model(
            metadata, micrograph, ext_params, binning, picking_root=project_path
        )
        if not has_coords:
            logger.warning(
                f"No particle coordinates available for {micrograph} in picking export"
            )
            return None

        extract_params = ext_params.copy()
        extract_params["micromon_block"] = "tomo-picking"
        detect_tomo.extract_spk_direct(
            parameters=extract_params,
            name=micrograph,
            x=x,
            y=y,
            binning=binning,
            zfact="",
            tilt_angles=metadata.data["tlt"].to_numpy(),
            tilt_options=tilt_options,
            calculate_normals=True,
        )

        local_stack = f"{micrograph}_stack.mrc"
        if not os.path.exists(local_stack):
            local_stack = _merge_rec_subtomograms_to_stack(micrograph, extraction_size)

        if local_stack and os.path.exists(local_stack):
            shutil.copy2(local_stack, stack_mrcs)
            return stack_mrcs

        logger.warning(f"Sub-tomogram extraction produced no stack for {micrograph}")
        return None
    finally:
        os.chdir(current_dir)


def _crop_particle_from_frame(frame, x, y, boxsize):
    """Extract a square box centered at (x, y), matching extract_particles_non_mpi."""
    min_row = int(math.floor(x - boxsize / 2.0))
    max_row = min_row + boxsize
    min_col = int(math.floor(y - boxsize / 2.0))
    max_col = min_col + boxsize

    pad_row = pad_col = 0
    pad_row_end = pad_col_end = boxsize
    nx, ny = frame.shape[0], frame.shape[1]

    if min_row < 0:
        pad_row = -min_row
        min_row = 0
    elif max_row > nx:
        pad_row_end = boxsize - (max_row - nx)
        max_row = nx

    if min_col < 0:
        pad_col = -min_col
        min_col = 0
    elif max_col > ny:
        pad_col_end = boxsize - (max_col - ny)
        max_col = ny

    inside = frame[min_row:max_row, min_col:max_col]
    if inside.size == 0:
        return None

    raw = np.zeros((boxsize, boxsize), dtype=np.float32)
    raw[pad_row:pad_row_end, pad_col:pad_col_end] = inside
    return raw


def _resolve_raw_tilt_series(micrograph):
    """Raw (unaligned, unbinned) tilt-series: ORIGINAL_X/Y_POSITION refer to it."""
    for candidate in (
        f"mrc/{micrograph}.mrc",
        f"raw/{micrograph}.mrc",
    ):
        if os.path.exists(candidate):
            return candidate
    return None


def _bin_frame(frame, binning):
    if binning <= 1:
        return frame
    ny, nx = (frame.shape[0] // binning) * binning, (frame.shape[1] // binning) * binning
    return (
        frame[:ny, :nx]
        .reshape(ny // binning, binning, nx // binning, binning)
        .mean(axis=(1, 3))
        .astype(np.float32)
    )


def _build_relion_tomo_stack_from_parfile(
    micrograph, par_binary, extended_binary, export_parameters
):
    """Build relion/stacks/{micrograph}_stack.mrcs (one section per parfile projection).

    Parfile coordinates are on the raw tilt-series, so crop there after binning by
    extract_bin (as CSP does), not from _bin.ali. Frames are [y, x]. A section is
    written for every row, in POSITION_IN_STACK order, so meta2Star's per-particle
    section ranges stay aligned.
    """
    if not os.path.exists(par_binary):
        return None

    raw_path = _resolve_raw_tilt_series(micrograph)
    if raw_path is None:
        raise FileNotFoundError(
            f"Relion export needs the tilt-series average mrc/{micrograph}.mrc; enable "
            "Save frame averages in preprocessing or use Particle Stack Extraction"
        )

    params = cistem_star_file.Parameters(
        input_file=par_binary, extended_input_file=extended_binary
    )
    data = params.get_data()
    if data is None or len(data) == 0:
        return None

    boxsize = int(
        export_parameters.get("extract_box")
        or export_parameters.get("tomo_ext_size")
        or 128
    )
    from pyp.analysis.image import normalize_image

    binning = max(1, int(round(float(export_parameters.get("extract_bin") or 1))))
    radius = float(export_parameters.get("particle_rad") or 0)
    pixel = float(export_parameters.get("scope_pixel") or 1) * float(
        export_parameters.get("data_bin") or 1
    )
    pos_col = params.get_index_of_column(POSITION_IN_STACK)
    imind_col = params.get_index_of_column(IMIND)
    x_col = params.get_index_of_column(ORIGINAL_X_POSITION)
    y_col = params.get_index_of_column(ORIGINAL_Y_POSITION)

    stacks_dir = os.path.join("relion", "stacks")
    os.makedirs(stacks_dir, exist_ok=True)
    stack_mrcs = os.path.abspath(os.path.join(stacks_dir, f"{micrograph}_stack.mrcs"))
    if os.path.exists(stack_mrcs):
        os.remove(stack_mrcs)

    frames = {}
    empty = np.zeros((boxsize, boxsize), dtype=np.float32)
    count = inside = 0
    for row in data[np.argsort(data[:, pos_col])]:
        frame_idx = int(row[imind_col])
        if frame_idx not in frames:
            frames[frame_idx] = _bin_frame(mrc.readframe(raw_path, frame_idx), binning)
        particle = _crop_particle_from_frame(
            frames[frame_idx],
            float(row[y_col]) / binning,
            float(row[x_col]) / binning,
            boxsize,
        )
        if particle is None:
            particle = empty
        else:
            # Same per-particle normalization as CSP / extract_particles_non_mpi.
            if radius > 0:
                particle = normalize_image(particle, radius, pixel, binning).astype(np.float32)
            inside += 1
        if count == 0:
            mrc.write(particle, stack_mrcs)
        else:
            mrc.append(particle, stack_mrcs)
        count += 1

    if inside == 0:
        if os.path.exists(stack_mrcs):
            os.remove(stack_mrcs)
        return None

    logger.info(
        f"Built Relion stack for {micrograph} with {count:,} tilt projection(s)"
    )
    return stack_mrcs


def _ensure_particle_stack(parameters, micrograph, export_parameters):
    stacks_dir = os.path.join("relion", "stacks")
    os.makedirs(stacks_dir, exist_ok=True)
    stack_mrcs = os.path.abspath(os.path.join(stacks_dir, f"{micrograph}_stack.mrcs"))
    if os.path.exists(stack_mrcs):
        return stack_mrcs

    for rel_path in (
        f"sva/{micrograph}_stack.mrc",
        f"frealign/{micrograph}_stack.mrc",
    ):
        found = project_params.find_in_data_ancestors(
            parameters.get("data_parent"), *rel_path.split("/")
        )
        if found and Path(found).exists():
            shutil.copy2(found, stack_mrcs)
            return stack_mrcs

    picking_root = _upstream_particle_export_root(parameters)
    if picking_root and os.path.exists(picking_root):
        return _extract_particle_stack(
            picking_root, micrograph, export_parameters, stack_mrcs
        )

    logger.warning(f"Cannot locate upstream particle assets for {micrograph}")
    return None


def _is_refined_parfile(path):
    if path is None:
        return False
    name = str(path)
    return not name.endswith("_volumes.txt")


def _latest_refined_parfile_in(root):
    latest, _ = project_params.get_latest_refinement_reference(root, parfile_compress=True)
    if _is_refined_parfile(latest):
        return latest
    latest, _ = project_params.get_latest_refinement_reference(root, parfile_compress=False)
    if _is_refined_parfile(latest):
        return latest
    return None


def find_upstream_refinement_parfile(parameters, parents_only=False):
    """Latest refined parfile (.bz2, folder, or .par) from this job or a parent.

    parents_only starts at data_parent, so a file this block wrote (or staged)
    in its own frealign/maps/ cannot hide a newer run of the parent.
    """
    from pyp.extract.tomo_extract import is_particle_picker, is_stack_extract_block

    start = None
    if parents_only:
        start = project_params.primary_data_parent(parameters.get("data_parent") or "")
        if not start:
            return None
    for root in project_params.iter_data_ancestor_roots(
        parameters.get("data_parent") or "", start=start
    ):
        if is_stack_extract_block(parameters):
            parent = project_params.load_parameters(root) or {}
            block = (parent.get("micromon_block") or "").replace("_", "-")
            if block in ("tomo-merge-particles", "tomo-picking-open"):
                return None
        found = _latest_refined_parfile_in(root)
        if found is not None:
            return str(found)
        if is_stack_extract_block(parameters):
            parent = project_params.load_parameters(root) or {}
            if is_particle_picker(parent.get("micromon_block")):
                return None
    return None


def _imagelist_from_films(parameters):
    data_set = parameters.get("data_set") or ""
    for candidate in (f"{data_set}.films", f"{data_set}.micrographs"):
        path = Path(candidate)
        if path.is_file():
            names = [line.strip() for line in path.read_text().splitlines() if line.strip()]
            if names:
                return names
    for relative in (f"{data_set}.films", f"{data_set}.micrographs"):
        found = project_params.find_in_data_ancestors(parameters.get("data_parent"), relative)
        if found and Path(found).exists():
            names = [line.strip() for line in Path(found).read_text().splitlines() if line.strip()]
            if names:
                return names
    return []


def _stage_refinement_parfile(par_input, parameters, dest_dir=None):
    """Copy/decompress a refined parfile into this job without mutating a parent block."""
    par_input = Path(par_input)
    dest_dir = Path(dest_dir) if dest_dir else Path("frealign") / "maps"
    dest_dir.mkdir(parents=True, exist_ok=True)
    threads = int(parameters.get("slurm_merge_tasks") or parameters.get("slurm_tasks") or 1)
    if par_input.is_dir():
        dest = dest_dir / par_input.name
        if dest.resolve() != par_input.resolve():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(par_input, dest)
        return str(dest)
    dest = dest_dir / par_input.name
    if dest.resolve() != par_input.resolve():
        shutil.copy2(par_input, dest)
    dest = dest.resolve()
    if dest.suffix == ".bz2":
        unpacked = dest.with_suffix("")
        frealign_parfile.Parameters.decompress_parameter_file_and_move(
            dest, unpacked, threads=threads
        )
        return str(unpacked)
    return str(dest)


@timer.Timer(
    "export_refinement_relion",
    text="Export refinement metadata to Relion STAR took: {}",
    logger=logger.info,
)
def export_refinement_relion_star(parameters, imagelist=None):
    """Write Relion STAR from the latest refined parfile (former reconstruct.export_enable).

    Used by Particle Extraction / Particle Stack Extraction so the extract block
    holds stacks plus alignment metadata for the Relion pipeline. Also used by
    CLI ``csp -export_enable`` on refinement jobs.
    """
    if "local" in str(parameters.get("extract_fmt") or "").lower():
        return None
    par_input = find_upstream_refinement_parfile(parameters)
    if not par_input:
        return None
    imagelist = list(imagelist) if imagelist else _imagelist_from_films(parameters)
    if not imagelist:
        logger.warning("No micrograph/tilt-series list for Relion STAR export")
        return None

    for name in imagelist:
        _symlink_upstream_tilt_series_assets(parameters, name)

    parfile = _stage_refinement_parfile(par_input, parameters)
    mode = str(parameters.get("data_mode") or "").lower() or "tomo"
    globalmeta = pyp_metadata.GlobalMetadata(
        parameters["data_set"],
        parameters,
        imagelist=imagelist,
        mode=mode,
        getpickle=True,
        parfile=parfile,
        path="./pkl",
    )
    select = parameters.get("extract_cls", 1)
    globalmeta.meta2Star(
        parameters["data_set"] + ".star",
        imagelist,
        select=select,
        stack="stack.mrc",
        parfile=parfile,
        output_path=".",
    )
    dest = Path("relion") / "matching_optimisation_set.star"
    spa_dest = Path("relion") / f"{parameters['data_set']}.star"
    if dest.is_file():
        return dest
    if spa_dest.is_file():
        return spa_dest
    return Path("relion")


@timer.Timer(
    "export_picking_relion",
    text="Export picking to Relion STAR took: {}",
    logger=logger.info,
)
def export_picking_relion_star(parameters, imagelist, rebuild_stacks=True):
    """Build initial cistem parfiles from picking volumes and export Relion tomography STAR.

    rebuild_stacks=False reuses relion/stacks/{name}_stack.mrcs from Particle Stack
    Extraction instead of recropping projections.
    """
    data_set = parameters["data_set"]

    # A native refinement or Calculate reconstruction parent already holds per-series
    # cistem binaries in its refined parfile. Picking volumes tables are header-only
    # since extraction left picking, so they would skip every particle.
    # Search from data_parent and unpack in scratch: a copy left in this block's
    # frealign/maps/ would hide a rerun of the parent and look like this block's result.
    refined = find_upstream_refinement_parfile(parameters, parents_only=True)
    staging = Path(os.environ.get("PYP_SCRATCH", "/tmp")) / f"relion_export_{data_set}_parfile"
    refined_dir = None
    if refined:
        shutil.rmtree(staging, ignore_errors=True)
        refined_dir = Path(_stage_refinement_parfile(refined, parameters, dest_dir=staging))

    volumes_file = _find_picking_volumes_file(parameters)
    if not volumes_file and refined_dir is None:
        raise FileNotFoundError(
            f"No frealign/*_original_volumes.txt found for Relion tomography export"
        )

    export_parameters = parameters.copy()
    picking_root = _upstream_particle_export_root(parameters)
    if picking_root:
        export_parameters = _merge_project_params(export_parameters, picking_root)
    if volumes_file:
        export_parameters["refine_parfile_tomo"] = volumes_file

    parfile_dir = os.path.join("frealign", "maps", f"{data_set}_r01_01")
    os.makedirs(parfile_dir, exist_ok=True)

    os.makedirs("relion", exist_ok=True)
    os.makedirs(os.path.join("relion", "stacks"), exist_ok=True)
    os.makedirs("pkl", exist_ok=True)

    scratch = os.path.join(
        os.environ.get("PYP_SCRATCH", "/tmp"), f"relion_export_{data_set}"
    )
    os.makedirs(scratch, exist_ok=True)
    os.environ["PYP_SCRATCH"] = scratch

    if not export_parameters.get("extract_box"):
        if export_parameters.get("particle_rad") and export_parameters.get("scope_pixel"):
            export_parameters["extract_box"] = int(
                round(
                    2
                    * float(export_parameters["particle_rad"])
                    / float(export_parameters["scope_pixel"])
                )
            )

    exported_micrographs = []
    for micrograph in sorted(imagelist):
        _symlink_upstream_tilt_series_assets(parameters, micrograph)

        par_binary = os.path.join(parfile_dir, f"{micrograph}_r01.cistem")
        extended_binary = os.path.join(parfile_dir, f"{micrograph}_r01_extended.cistem")
        refined_binary = refined_dir / f"{micrograph}_r01.cistem" if refined_dir else None
        refined_extended = refined_dir / f"{micrograph}_r01_extended.cistem" if refined_dir else None
        if refined_binary is not None and refined_binary.is_file() and refined_extended.is_file():
            shutil.copy2(refined_binary, par_binary)
            shutil.copy2(refined_extended, extended_binary)
        elif volumes_file:
            allparxs = tomo_extract_coordinates(
                micrograph, export_parameters, use_frames=False
            )
            if isinstance(allparxs, np.ndarray) and allparxs.size == 0:
                continue
            if not allparxs:
                continue
            allparxs[0].to_binary(par_binary, extended_output=extended_binary)
        else:
            logger.warning(f"No alignments for {micrograph} in {refined}; skipping in Relion export")
            continue

        if rebuild_stacks:
            # No fallback to _ensure_particle_stack: its stacks do not follow
            # this parfile's POSITION_IN_STACK order.
            stack_mrcs = _build_relion_tomo_stack_from_parfile(
                micrograph, par_binary, extended_binary, export_parameters
            )
        else:
            stack_path = Path("relion") / "stacks" / f"{micrograph}_stack.mrcs"
            stack_mrcs = str(stack_path) if stack_path.is_file() else None
        if not stack_mrcs:
            logger.warning(
                f"No particle stack for {micrograph}; skipping in Relion export"
            )
            continue

        exported_micrographs.append(micrograph)

    if refined_dir is not None:
        shutil.rmtree(staging, ignore_errors=True)

    if len(exported_micrographs) == 0:
        raise Exception("No particles exported to Relion STAR format")

    globalmeta = pyp_metadata.GlobalMetadata(
        data_set,
        parameters,
        imagelist=exported_micrographs,
        mode="tomo",
        getpickle=True,
        parfile=parfile_dir,
        path="./pkl",
    )
    globalmeta.meta2Star(
        f"{data_set}.star",
        exported_micrographs,
        select=1,
        stack="stack.mrc",
        parfile=parfile_dir,
        output_path=".",
    )

