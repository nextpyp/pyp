import os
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
from pyp.system.utils import get_imod_path
from pyp.refine.frealign import frealign
from pyp.inout.image import mrc, img2webp
from pyp.inout.metadata import pyp_metadata
from pyp.inout.metadata.pyp_metadata import Relion
from pyp.inout.metadata.cistem_star_file import *
from pyp.utils import symlink_relative
from pyp.system import project_params, set_up
from pyp.system.db_comm import save_reconstruction_to_website
from pyp.detect.isonet_tools import build_command_options
from pyp.refine.frealign import frealign

def get_relion_path():
    return '/usr/local/bin'


def filament_selection(parameters):
    """
    usage: relion_filament_selection [-h] -i INPUT -o OUTPUT [-t THRESHOLD] [-c CLASSMIN] [--pipeline_control PIPELINE_CONTROL]

    options:
        -h, --help            show this help message and exit
        -i INPUT, --input INPUT
                                Input optimiser.star from 2D classification
        -o OUTPUT, --output OUTPUT
                                Output directory
        -t THRESHOLD, --threshold THRESHOLD
                                Dendrogram threshold
        -c CLASSMIN, --classmin CLASSMIN
                                Minimum number of particles per class; write out star files if positive
        --pipeline_control PIPELINE_CONTROL
                                Needed to work together with relion GUI

        relion_filament_selection -i ../Tutorial5.0/Select/job009/rank_optimiser.star -o Select/job001/ -t 0.85 -c -1000  --pipeline_control Select/job001/
    """
    
    prefix = "relion_classify_general_helical_selection"
    
    values = [
        "threshold",
        "classmin"
    ]
    
    booleans = []
    
    strings = []

    opts = build_command_options(parameters, prefix, values, booleans, strings, style="_")

    optimiser_star = sorted(glob.glob(f"Class2D/run_it*_optimiser.star"))[-1]
    output_dir = f"Select/"

    command = f"{get_relion_path()}/relion_filament_selection{opts} --i {optimiser_star} --o {output_dir}"
    local_run.stream_shell_command(command)
    return 0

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
    ]
    
    strings = []

    opts = build_command_options(parameters, prefix, values, booleans, strings, style="_")

    opts += f" {options} --j {parameters['slurm_tasks']}"

    command = f"{get_relion_path()}/relion_find_amyloid{opts}"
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

    pixel = parameters["scope_pixel"]
    voltage = parameters["scope_voltage"]
    cs = parameters["scope_cs"]
    wgh = parameters["scope_wgh"]
    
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
    if not os.path.exists(f"{name}.mrc"):
        os.symlink(f"{name}.avg", f"{name}.mrc")
    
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

def merge(micrographs):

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
opticsGroup1            1     0.840000   300.000000     2.700000     0.100000     0.840000 
 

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

def extract(parameters):
    """Run relion_preprocess_mpi to extract particles."""

    """
    relion_preprocess_mpi 
    --i AutoPick/job018/micrographs_autopick.star 
    --coord_list AutoPick/job024/autopick.star 
    --part_star Extract/job029/particles.star 
    --part_dir Extract/job029/ 
    --extract 
    --extract_size 128 
    --float16  
    --norm 
    --bg_radius 48 
    --white_dust -1 
    --black_dust -1 
    --invert_contrast   
    --pipeline_control Extract/job029/
    """

    # bg_diameter         -1 
    # black_dust         -1 
    # coords_suffix Schemes/amyproc/autopick_trace/autopick.star 
    # do_extract_helix        Yes 
    # do_float16        Yes 
    # do_fom_threshold         No 
    #  do_invert        Yes 
    #    do_norm        Yes 
    #   do_queue         No 
    # do_recenter         No 
    # do_reextract         No 
    # do_rescale        Yes 
    # do_reset_offsets         No 
    # extract_size        768 
    # helical_bimodal_angular_priors        Yes 
    # helical_nr_asu          3 
    # helical_rise       4.75 
    # helical_tube_outer_diameter        200 
    # min_dedicated         24 
    # minimum_pick_fom          0 
    # recenter_x          0 
    # recenter_y          0 
    # recenter_z          0 
    #    rescale        128 
    #  star_mics $$input_mics 
    # white_dust         -1 
    
    # TODO: MUST USE HELICAL OPTIONS

    os.makedirs("Extract", exist_ok=True)

    """
    ===== Helix extraction =====
                             --helix (false) : Extract helical segments
              --helical_outer_diameter (-1.) : Outer diameter of helical tubes in Angstroms (for masks of helical segments)
                     --from_startend (false) : Extract helical segments from tube start-end coordinates
                        --from_lines (false) : Extract helical segments from picked lines
                        --helical_nr_asu (1) : Number of helical asymmetrical units
                         --helical_rise (0.) : Helical rise (in Angstroms)
    --helical_bimodal_angular_priors (false) : Add bimodal angular priors for helical segments
         --helical_cut_into_segments (false) : Cut helical tubes into segments
    """

    helical_options = ""
    if parameters.get("extract_relion_helical"):
        helical_options = " --helix"
        if parameters.get("extract_relion_helical_tube_outer_diameter"):
            helical_options += f" --helical_outer_diameter {parameters['extract_relion_helical_tube_outer_diameter']}"
        if parameters.get("extract_relion_helical_bimodal_angular_priors"):
            helical_options += " --helical_bimodal_angular_priors"        
        if parameters.get("extract_relion_helical_nr_asu"):
            helical_options += f" --helical_nr_asu {parameters['extract_relion_helical_nr_asu']}"
        if parameters.get("extract_relion_helical_rise"):
            helical_options += f" --helical_rise {parameters['extract_relion_helical_rise']}"

    mpi = f"export I_MPI_HYDRA_BOOTSTRAP=ssh && export HYDRA_BOOTSTRAP=ssh && /opt/mpich-3.2.1/bin/mpirun -genv I_MPI_PIN disable -np {parameters['slurm_tasks']} "
    mpi = f"mpirun --oversubscribe -np {parameters['slurm_merge_tasks']} "
    command = f"{mpi} {get_relion_path()}/relion_preprocess_mpi --i AutoPick/micrographs_autopick.star --coord_list AutoPick/autopick.star --part_star Extract/particles.star --part_dir Extract --extract --extract_size {parameters.get('extract_box')} --float16 --norm --bg_radius 48 --white_dust -1 --black_dust -1 --invert_contrast {helical_options}"
    local_run.stream_shell_command(command)

# class2d
#########

def classify(parameters):
    """Run relion_find_amyloid using relion_find_amyloid_* options from the project configuration."""

    os.chdir("relion")
    
    # merge metadata and extract particles from entire dataset, if needed
    particles_file = "Extract/particles.star"
    if not os.path.exists(particles_file):
    
        # extract particles
        extract(parameters)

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

    opts = ""
    if parameters.get("relion_classify_general_ctf"):
        opts += " --ctf"
        if parameters.get("relion_classify_general_intact_first_peak"):
            opts += " --intact_first_peak"

    if parameters.get("relion_classify_general_skip_align"):
        opts += " --skip_align"
    else:
        for value in [ 'psi_step', 'offset_range', 'offset_step', 'allow_coarser_sampling']:
            if parameters.get(f"refine_relion_general_{value}", None) is not None:
                opts += f" --{value.replace('_','-')} {parameters[f'refine_relion_general_{value}']}"        

    if parameters.get("relion_classify_general_helix"):
        opts += f" --helix --no_init_blobs"
        opts += f" --sigma_psi {parameters['relion_classify_general_search_range']/3.0}"
        opts += f" --helical_outer_diameter {parameters['relion_classify_general_helical_outer_diameter']}"
        if parameters.get("relion_classify_general_bimodal_psi"):
            opts += " --bimodal_psi"
        
        if parameters.get("relion_classify_general_ignore_helical_symmetry"):
            opts += " --ignore_helical_symmetry"
        else:
            opts += f" --helical_rise_initial {parameters['relion_classify_general_helical_rise_initial']}"

    opts += f" --K {parameters['relion_classify_optimize_K']}"
    opts += f" --tau2_fudge {parameters['relion_classify_optimize_tau2_fudge']}"

    if parameters.get('relion_classify_optimize_optimizer') == 'em':
        opts += f" --iter {parameters.get('relion_classify_optimize_em_iterations')}"
    else:
        opts += f" --grad --class_inactivity_threshold 0.1 --grad_write_iter 10 --iter {parameters.get('relion_classify_optimize_vdam_iterations')}"

    opts += f" --particle_diameter {parameters['relion_classify_optimize_particle_diameter']}"
    if parameters.get('relion_classify_optimize_zero_mask'):
        opts += f" --zero_mask"
    if parameters.get('relion_classify_optimize_center_classes'):
        opts += f" --center_classes"
    if parameters.get('relion_classify_optimize_strict_lowres_exp') != -1:
        opts += f" --strict_lowres_exp {parameters['relion_classify_optimize_strict_lowres_exp']}"

    opts += f" --j {parameters['slurm_tasks']}"

    """
    relion_refine --o Class2D/run --grad --class_inactivity_threshold 0.1 --grad_write_iter 10 --iter 200 --i Extract/particles.star --dont_combine_weights_via_disc --pool 3 --pad 2  --ctf  --tau2_fudge 2 --particle_diameter 100 --K 25 --flatten_solvent  --zero_mask  --center_classes  --oversampling 1 --psi_step 12 --offset_range 5 --offset_step 2 --norm --scale  --j 4  --pipeline_control Class2D/
    """
    
    opts += " --dont_combine_weights_via_disc --pool 3"
    opts += f" --pad 2 --flatten_solvent --oversampling 1 --norm --scale"
    
    # mpi = f"export I_MPI_HYDRA_BOOTSTRAP=ssh && export HYDRA_BOOTSTRAP=ssh && /opt/mpich-3.2.1/bin/mpirun -genv I_MPI_PIN disable -np {parameters['slurm_tasks']} "
    if parameters.get('relion_classify_optimize_optimizer') == 'em':
        executable = f"mpirun --oversubscribe -np {parameters['slurm_merge_tasks']} {get_relion_path()}/relion_refine_mpi"
    else:
        executable = f"{get_relion_path()}/relion_refine"

    os.makedirs("Class2D", exist_ok=True)
    
    command = f"{executable} --o Class2D/run --grad --class_inactivity_threshold 0.1 --grad_write_iter 10 --iter 200 --i Extract/particles.star  --pad 2  --ctf  --tau2_fudge 2 --particle_diameter 100 --K 25 --flatten_solvent  --zero_mask  --center_classes  --oversampling 1 --psi_step 12 --offset_range 5 --offset_step 2 --norm --scale  --j 11  --pipeline_control Class2D/"
    command = f"{executable} {opts} --o Class2D/run --i Extract/particles.star --pipeline_control Class2D/"

    class_counter = 0
    def obs(line):
        nonlocal class_counter
        classes = glob.glob("Class2D/run_it*_classes.mrcs")
        for element in classes:            
            pngfile = element.replace(".mrcs", ".png")
            """
            N = plot.contact_sheet(
                mrc.read(element), cols=cols, rescale=True
            )
            writepng(data=N, pngfile=str(pngfile))
            webpfile = str(pngfile).replace(".png", ".webp")
            img2webp(pngfile, webpfile)
            """
            new_name = f"relion_class2D_{class_counter}"
            new_name = Path(pngfile).stem
            frealign.plot_refine2d_reconstructions(element, new_name, pngfile, parameters)
            class_counter += 1
            for f in [ element, pngfile]:
                if os.path.exists(f):
                    os.remove(f)

    local_run.stream_shell_command(command, observer=obs)

def relion_refine(parameters):
    
    radius = (
        float(parameters["particle_rad"])
        / float(parameters["extract_bin"])
        / float(parameters["data_bin"])
        / float(parameters["scope_pixel"])
    )

    # build refine command
    options = ""

    #====== General options =====

    # === Scalars ===
    if parameters['relion_refine_general_iter'] > 0:
        options += f" --iter {parameters['relion_refine_general_iter']}"
    if parameters['relion_refine_general_tau2_fudge'] > 0:
        options += f" --tau2_fudge {parameters['relion_refine_general_tau2_fudge']}"
    options += f" --K {parameters['relion_refine_general_k']}"
    if parameters['relion_refine_general_lowpass'] > 0:
        options += f" --lowpass {parameters['relion_refine_general_lowpass']}"
    if parameters['relion_refine_general_low_resol_join_halves'] > 0:
        options += f" --low_resol_join_halves {parameters['relion_refine_general_low_resol_join_halves']}"

    # === Strings ===
    if parameters['relion_refine_general_tau2_fudge_scheme']:
        options += f" --tau2_fudge_scheme {parameters['relion_refine_general_tau2_fudge_scheme']}"

    # === Booleans ===
    if parameters.get('relion_refine_general_zero_mask',False):
        options += " --zero_mask"
    if parameters.get('relion_refine_general_flatten_solvent',False):
        options += " --flatten_solvent"
    if parameters.get('relion_refine_general_split_random_halves',False):
        options += " --split_random_halves"
    if parameters.get('relion_refine_general_center_classes',False):
        options += " --center_classes"

    # Path parameters
    if parameters.get('relion_refine_general_solvent_mask',False):
        options += f" --solvent_mask {project_params.resolve_path(parameters['relion_refine_general_solvent_mask'])}"
    if parameters.get('relion_refine_general_solvent_mask2',False):
        options += f" --solvent_mask2 {project_params.resolve_path(parameters['relion_refine_general_solvent_mask2'])}"
    if parameters.get('relion_refine_general_lowpass_mask',False):
        options += f" --lowpass_mask {project_params.resolve_path(parameters['relion_refine_general_lowpass_mask'])}"
    if parameters.get('relion_refine_general_tau',False):
        options += f" --tau {project_params.resolve_path(parameters['relion_refine_general_tau'])}"
    if parameters.get('relion_refine_general_local_symmetry',False):
        options += f" --local_symmetry {project_params.resolve_path(parameters['relion_refine_general_local_symmetry'])}"

    #====== Initialisation =====

    # === Scalars ===
    options += f" --offset {parameters['relion_refine_init_offset']}"
    if parameters['relion_refine_init_ini_high'] > 0:
        options += f" --ini_high {parameters['relion_refine_init_ini_high']}"
    
    # === Booleans ===
    if parameters.get('relion_refine_init_denovo_3dref',False):
        options += " --denovo_3dref"
    if parameters.get('relion_refine_init_firstiter_cc',False):
        options += " --firstiter_cc"

    #====== Orientations =====
    
    # === Scalars ===
    options += f" --oversampling {parameters['relion_refine_orientations_oversampling']}"
    options += f" --healpix_order {parameters['relion_refine_orientations_healpix_order']}"
    if parameters['relion_refine_orientations_psi_step'] > 0:
        options += f" --psi_step {parameters['relion_refine_orientations_psi_step']}"
    if parameters['relion_refine_orientations_limit_tilt'] > 0:
        options += f" --limit_tilt {parameters['relion_refine_orientations_limit_tilt']}"
    options += f" --offset_range {parameters['relion_refine_orientations_offset_range']}"
    options += f" --offset_step {parameters['relion_refine_orientations_offset_step']}"
    if parameters['relion_refine_orientations_offset_range_x'] > 0:
        options += f" --offset_range_x {parameters['relion_refine_orientations_offset_range_x']}"
    options += f" --auto_local_healpix_order {parameters['relion_refine_orientations_auto_local_healpix_order']}"
    if parameters['relion_refine_orientations_offset_range_y'] > 0:
        options += f" --offset_range_y {parameters['relion_refine_orientations_offset_range_y']}"
    if parameters['relion_refine_orientations_offset_range_z'] > 0:
        options += f" --offset_range_z {parameters['relion_refine_orientations_offset_range_z']}"
    if parameters['relion_refine_orientations_helical_offset_step'] > 0:
        options += f" --helical_offset_step {parameters['relion_refine_orientations_helical_offset_step']}"
    options += f" --perturb {parameters['relion_refine_orientations_perturb']}"
    if parameters['relion_refine_orientations_sigma_ang'] > 0:
        options += f" --sigma_ang {parameters['relion_refine_orientations_sigma_ang']}"
    if parameters['relion_refine_orientations_sigma_rot'] > 0:
        options += f" --sigma_rot {parameters['relion_refine_orientations_sigma_rot']}"
    if parameters['relion_refine_orientations_sigma_tilt'] > 0:
        options += f" --sigma_tilt {parameters['relion_refine_orientations_sigma_tilt']}"
    if parameters['relion_refine_orientations_sigma_psi'] > 0:
        options += f" --sigma_psi {parameters['relion_refine_orientations_sigma_psi']}"

    # === Strings ===
    if parameters['relion_refine_orientations_relax_sym']:
        options += f" --relax_sym {parameters['relion_refine_orientations_relax_sym']}"

    # === Booleans ===
    if parameters.get('relion_refine_orientations_auto_refine',False):
        options += " --auto_refine"
    if parameters.get('relion_refine_orientations_auto_sampling',False):
        options += " --auto_sampling"
    if parameters.get('relion_refine_orientations_skip_align',False):
        options += " --skip_align"
    if parameters.get('relion_refine_orientations_skip_rotate',False):
        options += " --skip_rotate"
    if parameters.get('relion_refine_orientations_bimodal_psi',False):
        options += " --bimodal_psi"

    #====== Corrections =====

    # === Booleans ===
    if parameters.get('relion_refine_corrections_ctf',False):
        options += " --ctf"
    if parameters.get('relion_refine_corrections_pad_ctf',False):
        options += " --pad_ctf"
    if parameters.get('relion_refine_corrections_ctf_intact_first_peak',False):
        options += " --ctf_intact_first_peak"
    if parameters.get('relion_refine_corrections_ctf_uncorrected_ref',False):
        options += " --ctf_uncorrected_ref"
    if parameters.get('relion_refine_corrections_ctf_phase_flipped',False):
        options += " --ctf_phase_flipped"
    if parameters.get('relion_refine_corrections_only_flip_phases',False):
        options += " --only_flip_phases"
    if parameters.get('relion_refine_corrections_norm',False):
        options += " --norm"
    if parameters.get('relion_refine_corrections_scale',False):
        options += " --scale"
    if parameters.get('relion_refine_corrections_no_norm',False):
        options += " --no_norm"
    if parameters.get('relion_refine_corrections_no_scale',False):
        options += " --no_scale"

    #====== Stochastic Gradient Descent =====

    # === Booleans ===
    if parameters['relion_refine_stochastic_grad_desc_grad']:
        options += " --grad"
    if parameters['relion_refine_stochastic_grad_desc_no_init_blobs']:
        options += " --no_init_blobs"
    if parameters['relion_refine_stochastic_grad_desc_som']:
        options += " --som"

    # === Scalars ===
    if parameters['relion_refine_stochastic_grad_desc_grad_em_iters'] > 0:
        options += f" --grad_em_iters {parameters['relion_refine_stochastic_grad_desc_grad_em_iters']}"
    if parameters['relion_refine_stochastic_grad_desc_grad_ini_subset'] > 0:
        options += f" --grad_ini_subset {parameters['relion_refine_stochastic_grad_desc_grad_ini_subset']}"
    if parameters['relion_refine_stochastic_grad_desc_grad_fin_subset'] > 0:
        options += f" --grad_fin_subset {parameters['relion_refine_stochastic_grad_desc_grad_fin_subset']}"
    options += f" --grad_write_iter {parameters['relion_refine_stochastic_grad_desc_grad_write_iter']}"
    if parameters['relion_refine_stochastic_grad_desc_maxsig'] > 0:
        options += f" --maxsig {parameters['relion_refine_stochastic_grad_desc_maxsig']}"
    options += f" --som_ini_nodes {parameters['relion_refine_stochastic_grad_desc_som_ini_nodes']}"
    options += f" --grad_ini_frac {parameters['relion_refine_stochastic_grad_desc_grad_ini_frac']}"
    options += f" --grad_fin_frac {parameters['relion_refine_stochastic_grad_desc_grad_fin_frac']}"
    options += f" --grad_min_resol {parameters['relion_refine_stochastic_grad_desc_grad_min_resol']}"
    if parameters['relion_refine_stochastic_grad_desc_grad_ini_resol'] > 0:
        options += f" --grad_ini_resol {parameters['relion_refine_stochastic_grad_desc_grad_ini_resol']}"
    if parameters['relion_refine_stochastic_grad_desc_grad_fin_resol'] > 0:
        options += f" --grad_fin_resol {parameters['relion_refine_stochastic_grad_desc_grad_fin_resol']}"
    options += f" --mu {parameters['relion_refine_stochastic_grad_desc_mu']}"
    if parameters['relion_refine_stochastic_grad_desc_grad_stepsize'] > 0:
        options += f" --grad_stepsize {parameters['relion_refine_stochastic_grad_desc_grad_stepsize']}"
    options += f" --som_connectivity {parameters['relion_refine_stochastic_grad_desc_som_connectivity']}"
    options += f" --som_inactivity_threshold {parameters['relion_refine_stochastic_grad_desc_som_inactivity_threshold']}"
    options += f" --som_neighbour_pull {parameters['relion_refine_stochastic_grad_desc_som_neighbour_pull']}"
    options += f" --class_inactivity_threshold {parameters['relion_refine_stochastic_grad_desc_class_inactivity_threshold']}"

    # === Strings ===
    if parameters.get('relion_refine_stochastic_grad_desc_grad_stepsize_scheme',False):
        options += f" --grad_stepsize_scheme {parameters['relion_refine_stochastic_grad_desc_grad_stepsize_scheme']}"

    #====== Subtomogram averaging =====
    
    # === Booleans ===
    if parameters.get('relion_refine_subtomogram_averaging_normalised_subtomo',False):
        options += " --normalised_subtomo"
    if parameters.get('relion_refine_subtomogram_averaging_skip_subtomo_multi',False):
        options += " --skip_subtomo_multi"
    if parameters.get('relion_refine_subtomogram_averaging_ctf3d_not_squared',False):
        options += " --ctf3d_not_squared"

    # === Scalars ===
    options += f" --subtomo_multi_thr {parameters['relion_refine_subtomogram_averaging_subtomo_multi_thr']}"

    #====== Computation =====
    
    # === Scalars ===
    options += f" --pool {parameters['relion_refine_computation_pool']}"
    if parameters['relion_refine_computation_j'] > 0:
        options += f" --j {parameters['relion_refine_computation_j']}"
    options += f" --keep_free_scratch {parameters['relion_refine_computation_keep_free_scratch']}"

    # === Booleans ===
    if parameters.get('relion_refine_computation_dont_combine_weights_via_disc',False):
        options += " --dont_combine_weights_via_disc"
    if parameters.get('relion_refine_computation_onthefly_shifts',False):
        options += " --onthefly_shifts"
    if parameters.get('relion_refine_computation_no_parallel_disc_io',False):
        options += " --no_parallel_disc_io"
    if parameters.get('relion_refine_computation_preread_images',False):
        options += " --preread_images"
    if parameters.get('relion_refine_computation_reuse_scratch',False):
        options += " --reuse_scratch"
    if parameters.get('relion_refine_computation_keep_scratch',False):
        options += " --keep_scratch"
    if parameters.get('relion_refine_computation_fast_subsets',False):
        options += " --fast_subsets"
    if parameters.get('relion_refine_computation_gpu',False):
        options += " --gpu"
        if parameters['relion_refine_computation_free_gpu_memory'] > 0:
            options += f" --free_gpu_memory {parameters['relion_refine_computation_free_gpu_memory']}"

    # === String options ===
    if parameters['relion_refine_computation_scratch_dir']:
        options += f" --scratch_dir {parameters['relion_refine_computation_scratch_dir']}"

    #====== Expert options =====

    # === Integers ===
    options += f" --pad {parameters['relion_refine_expert_pad']}"
    options += f" --r_min_nn {parameters['relion_refine_expert_r_min_nn']}"
    if parameters['relion_refine_expert_random_seed'] > 0:
        options += f" --random_seed {parameters['relion_refine_expert_random_seed']}"
    if parameters['relion_refine_expert_coarse_size'] > 0:
        options += f" --coarse_size {parameters['relion_refine_expert_coarse_size']}"
    options += f" --maskedge {parameters['relion_refine_expert_maskedge']}"
    options += f" --incr_size {parameters['relion_refine_expert_incr_size']}"
    options += f" --failsafe_threshold {parameters['relion_refine_expert_failsafe_threshold']}"
    options += f" --auto_iter_max {parameters['relion_refine_expert_auto_iter_max']}"
    if parameters['relion_refine_expert_nr_parts_sigma2noise'] > 0:
        options += f" --nr_parts_sigma2noise {parameters['relion_refine_expert_nr_parts_sigma2noise']}"

    # === Floats ===
    if parameters['relion_refine_expert_ref_angpix'] > 0:
        options += f" --ref_angpix {parameters['relion_refine_expert_ref_angpix']}"
    options += f" --adaptive_fraction {parameters['relion_refine_expert_adaptive_fraction']}"
    if parameters['relion_refine_expert_strict_highres_exp'] > 0:
        options += f" --strict_highres_exp {parameters['relion_refine_expert_strict_highres_exp']}"
    if parameters['relion_refine_expert_strict_lowres_exp'] > 0:
        options += f" --strict_lowres_exp {parameters['relion_refine_expert_strict_lowres_exp']}"

    # === Booleans ===
    if parameters.get('relion_refine_expert_nn', False):
        options += " --nn"
    if parameters.get('relion_refine_expert_fix_sigma_noise', False):
        options += " --fix_sigma_noise"
    if parameters.get('relion_refine_expert_fix_sigma_offset', False):
        options += " --fix_sigma_offset"
    if parameters.get('relion_refine_expert_print_metadata_labels', False):
        options += " --print_metadata_labels"
    if parameters.get('relion_refine_expert_print_symmetry_ops', False):
        options += " --print_symmetry_ops"
    if parameters.get("relion_refine_expert_dont_check_norm", False):
        options += " --dont_check_norm"
    if parameters.get("relion_refine_expert_always_cc", False):
        options += " --always_cc"
    if parameters.get("relion_refine_expert_solvent_correct_fsc", False):
        options += " --solvent_correct_fsc"
    if parameters.get("relion_refine_expert_skip_maximize", False):
        options += " --skip_maximize"
    if parameters.get("relion_refine_expert_blush", False):
        options += " --blush"
        if parameters.get("relion_refine_expert_blush_skip_spectral_trailing", False):
            options += " --blush_skip_spectral_trailing"
    if parameters.get("relion_refine_expert_external_reconstruct", False):
        options += " --external_reconstruct"
    if parameters.get("relion_refine_expert_auto_ignore_angles", False):
        options += " --auto_ignore_angles"
    if parameters.get("relion_refine_expert_auto_resol_angles", False):
        options += " --auto_resol_angles"
    if parameters.get("relion_refine_expert_allow_coarser_sampling", False):
        options += " --allow_coarser_sampling"
    if parameters.get("relion_refine_expert_trust_ref_size", False):
        options += " --trust_ref_size"
    if parameters.get("relion_refine_expert_dont_skip_gridding", False):
        options += " --dont_skip_gridding"

    mpi_processes = math.floor(parameters['slurm_tasks'] / parameters['relion_refine_computation_j'])
    
    command = f"mpirun --oversubscribe -n {parameters['slurm_tasks']} {get_relion_path()}/relion_refine_mpi --o Refine3D/job001/run --auto_refine --split_random_halves --ios matching_optimisation_set.star --trust_ref_size --ini_high 40 --dont_combine_weights_via_disc --pool 10 --pad 2  --ctf --particle_diameter 130 --flatten_solvent --zero_mask --oversampling 1 --healpix_order 2 --auto_local_healpix_order 4 --offset_range 5 --offset_step 2 --sym {parameters['particle_sym']} --low_resol_join_halves 40 --norm --scale  --j 2 --gpu "" --pipeline_control Refine3D/job001"
    logger.warning(f"LEGACY command: {command}")
    
    command = f"mpirun --oversubscribe -n {mpi_processes} {get_relion_path()}/relion_refine_mpi --o Refine3D/job001/run --ios matching_optimisation_set.star --ref {parameters["refine_model"]} --particle_diameter {2*parameters['particle_rad']} --sym {parameters['particle_sym']} {options} --pipeline_control Refine3D/job001"
    logger.warning(f"ACTUAL command: {command}")

    # define observer to intersect relion standard output
    iteration = 0
    def obs(line):
        global iteration
        if "Auto-refine: Iteration=" in line:
            iteration = int(line.split("Iteration=")[-1])
        elif "Auto-refine: Resolution=" in line and iteration > 1:            
            resolution = line.split("Resolution=")[-1].split()[0]

            class_num = 1
            half_map_file_name = f"Refine3D/job001/run_it{iteration-1:03d}_half1_class{class_num:03d}.mrc"
            
            name = os.path.split(os.getcwd())[-1] + f"_r{class_num:02d}_{iteration+1:02d}"
            current_map = Path.cwd().parent.stem + f"_r{class_num:02d}_{iteration+1:02d}.mrc"
            
            # produce map snapshots
            output_png = os.path.join( "..", "frealign", "maps", Path(current_map).stem + "_map.png" )
            lim = frealign.build_map_montage( half_map_file_name, radius, output_png )

            img2webp(output_png,output_png.replace(".png",".webp"),"-resize 1024x")
            os.remove(output_png)

            # produce cropped version of map
            rec = mrc.read(half_map_file_name)
            cropped_volume = rec[ lim:-lim, lim:-lim, lim:-lim ]
            cropped_volume_filename = f"../frealign/maps/{Path(current_map).stem}_crop.mrc"
            mrc.write(cropped_volume, cropped_volume_filename)

            # link to map file
            target_map = f"../frealign/maps/{Path(current_map).stem}.mrc"
            if os.path.exists(target_map):
                os.remove(target_map)
            symlink_relative(half_map_file_name, target_map)

            # link to bld file
            source_bld = half_map_file_name.replace(".mrc","_angdist.bild")
            target_bld = f"../frealign/maps/{Path(current_map).stem}.bild"
            if os.path.exists(target_bld):
                os.remove(target_bld)
            symlink_relative(source_bld, target_bld)

            parameters = project_params.load_parameters("..")
            with open(f"../{parameters['data_set']}.films") as f:
                imagelist = f.read().splitlines()
                
            refine_star_file = f"Refine3D/job001/run_it{iteration-1:03d}_data.star"
            tomo_star_file = f"{parameters['data_set']}_tomograms.star"
            particles_star_file = f"stacks/{parameters['data_set']}_particles.star"
            
            plot.generate_plots_relion_tomo(refine_star_file, particles_star_file, Path(current_map).stem)

            # combine 2D plots from used particles and global statistics for histograms
            # read saved pickle files
            dataset_name = Path(current_map).stem
            with open(f"{dataset_name}_temp.pkl", 'rb') as f1:
                plot_outputs = pickle.load(f1)
                plot_outputs_used = plot_outputs
            with open(f"{dataset_name}_meta_temp.pkl", 'rb') as f2:
                metadata = pickle.load(f2)
                metadata_used = metadata

            consolidated_plot_outputs = plot_outputs.copy()
            consolidated_plot_outputs["def_rot_histogram"] = plot_outputs_used["def_rot_histogram"]
            consolidated_plot_outputs["def_rot_scores"] = plot_outputs_used["def_rot_scores"]

            consolidated_metadata = metadata.copy()
            consolidated_metadata["particles_used"] = metadata_used["particles_used"]
            consolidated_metadata["phase_residual"] = metadata_used["phase_residual"]

            temp_par_obj = Parameters()
            occ_col = temp_par_obj.get_index_of_column(OCCUPANCY)
            score_col = temp_par_obj.get_index_of_column(SCORE)
            
            consolidated_metadata["phase_residual"] = 0
            
            current_dir = os.getcwd()
            os.chdir(os.environ["PYP_SCRATCH"])
            command = f"/usr/local/bin/relion_postprocess --i {current_dir}/Refine3D/job001/run_it{iteration-1:03d}_half1_class001.mrc --angpix {parameters['scope_pixel']*parameters['data_bin']*parameters['extract_bin']}"
            local_run.run_shell_command(command,log_level=logging.NOTSET)
            
            # calculate FSC curves
            fsc_star_file = "postprocess.star"
            fsc_star_metadata = pyp_metadata.parse_star_tables(fsc_star_file)
            current_fsc = fsc_star_metadata["data_fsc"].to_numpy()[:,-2:]
            for file in glob.glob("postprocess*"):
                try:
                    os.remove(file)
                except:
                    pass
            os.chdir(current_dir)

            fsc_file = os.path.join("../frealign/maps", parameters['data_set'] + "_r01_fsc.txt" )
            if os.path.isfile(fsc_file):
                oldFSCs = np.loadtxt(fsc_file, ndmin=2, dtype=float)
                if current_fsc.shape[0] == oldFSCs.shape[0]:
                    if oldFSCs.shape[1] < iteration + 1:
                        FSCs = np.zeros([oldFSCs.shape[0], iteration + 1])
                        FSCs[:, : oldFSCs.shape[1]] = oldFSCs
                    else:
                        FSCs = oldFSCs
                else:
                    logger.warning(
                        "Size of FSC curve has changed from {0} to {1}. Not plotting past results.".format(
                            current_fsc.shape[0], oldFSCs.shape[0]
                        )
                    )
                    FSCs = np.zeros([current_fsc.shape[0], iteration + 1])
                    # set new x-axis
                    FSCs[:, 0] = current_fsc[:, 0]
                    # try to recover old FSC values
                    FSCs[:,1:iteration] = oldFSCs[:current_fsc.shape[0],1:iteration]
                FSCs[:, iteration] = current_fsc[:, 1]
            else:
                FSCs = current_fsc
            np.savetxt(fsc_file, FSCs, fmt="%10.5f")

            # send to website
            save_reconstruction_to_website( name=Path(current_map).stem, fsc=FSCs, plots=consolidated_plot_outputs, metadata=consolidated_metadata )
    local_run.stream_shell_command(command, observer=obs)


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
    

    command = f"{get_relion_path()}/relion_filament_selection -i Class2D/run_it200_optimiser.star -o Select/ -t 0.85 -c -1000  --pipeline_control Select/"

    local_run.stream_shell_command("")
    
# refine helical
################

def relion_refine_helical(parameters):
    
    local_run.stream_shell_command("")