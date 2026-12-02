import datetime
import logging
import os
import shutil
import glob
import math
import re
import time
from contextlib import contextmanager
import numpy as np
import pandas as pd
from pathlib import Path

from pyp.inout.image.core import get_image_dimensions
from pyp.inout.metadata import pyp_metadata
from pyp.system import local_run, project_params
from pyp.system import local_run, mpi
from pyp.system.utils import get_imod_path
from pyp.system.db_comm import save_tiltseries_to_website
from pyp.system.utils import get_gpu_ids
from pyp.system.logging import logger

from pyp.utils.core import glob_name, glob_spike_files, symlink_relative
from skimage.color import rgb2hsv, hsv2rgb

milopyp_path = '/opt/pixi/milopyp/.pixi/envs/default'
NN_INIT_COMMANDS = f"export LD_LIBRARY_PATH={milopyp_path}/lib:{milopyp_path}/lib/python3.11/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH"

NN_INIT_COMMANDS_2D = f"{NN_INIT_COMMANDS}; export PYTHONPATH={milopyp_path}/lib/python3.11/site-packages:$PYP_DIR/external/spr_pick:$PYTHONPATH; export TERM=xterm; export PATH={milopyp_path}/bin:$PATH; "
NN_INIT_COMMANDS_3D = f"{NN_INIT_COMMANDS}; export PYTHONPATH={milopyp_path}/lib/python3.11/site-packages:$PYP_DIR/external/cet_pick:$PYTHONPATH; export PATH={milopyp_path}/bin:$PATH; "

@contextmanager
def series_work_directory(name):
    """Work in a directory private to this tilt-series, then restore cwd.

    ``meta2PYP`` writes ``frame_list.txt`` into the current directory and
    ``loadFiles`` reads it back. Parallel workers start in one scratch
    directory, so that file has to live under ``name``.
    """
    previous = os.getcwd()
    series_dir = Path(previous) / name
    series_dir.mkdir(exist_ok=True)
    os.chdir(series_dir)
    try:
        yield series_dir
    finally:
        os.chdir(previous)


def bin_image( input, output, binning):
    if binning > 1:
        command = f"{get_imod_path()}/bin/newstack -quiet '{input}' '{output}' -shrink {binning}; rm -f '{output}~'"
        local_run.run_shell_command(command)
    else:
        shutil.copy2(input,output)

# The website writes the chosen particle list as train/particles_{images,coordinates}.txt.
# pyp overwrites train/current_list.txt with the micrographs list at launch, so do
# not read the list name from there.
TRAIN_LIST_NAME = "particles"


def training_micrographs(train_folder="train"):
    """Names of the micrographs in the particle list chosen for training."""
    images = os.path.join(train_folder, TRAIN_LIST_NAME + "_images.txt")
    if not os.path.exists(images):
        return []
    with open(images) as f:
        rows = [line.split() for line in f if line.strip()]
    return [row[0] for row in rows if row[0] != "image_name"]


def check_training_inputs(parameters):
    """Refuse to launch Particle picking (train) without particles or frame averages."""
    names = training_micrographs()
    if not names:
        raise Exception(
            "Select a list of particles for training: 'Select list of particles' is '(None)' "
            "or the chosen list has no particles"
        )

    # the trainers read mrc/<name>.mrc in this block; link averages kept by an upstream block
    project_params.heal_mrc_averages_from_ancestors(parameters.get("data_parent"), names=names)
    missing = [name for name in names if not os.path.exists(os.path.join("mrc", name + ".mrc"))]
    if missing:
        raise Exception(
            f"Training needs the frame averages of the micrographs in the particle list, but "
            f"{len(missing)} of {len(names)} are missing (for example mrc/{missing[0]}.mrc). "
            f"Re-run the parent Pre-processing block with 'Save frame averages' turned on, "
            f"then run this block again"
        )


def check_eval_inputs(parameters):
    """Refuse to launch Particle picking (eval) without a trained model or a radius."""
    method = parameters.get("detect_method") or ""
    ref = parameters.get("detect_topaz2d_ref" if method.startswith("topaz") else "detect_nn2d_ref")
    if not ref or not os.path.isfile(project_params.resolve_path(ref)):
        raise Exception(
            "Particle picking (eval) needs a trained model: set 'Trained model (*.training)' "
            "to a model made by a Particle picking (train) block"
            + (f" (not found: {ref})" if ref else "")
        )
    # topaz training leaves model_training.txt beside its .training files
    topaz_model = Path(project_params.resolve_path(ref)).with_name("model_training.txt").is_file()
    if topaz_model != method.startswith("topaz"):
        raise Exception(
            f"The model {Path(ref).name} was trained with "
            + ("topaz" if topaz_model else "spr_pick")
            + ": set 'Method' to the same trainer"
        )
    if not parameters.get("detect_rad") or parameters["detect_rad"] <= 0:
        raise Exception("Particle picking (eval) needs a 'Particle radius (A)' greater than 0")


def resolve_tomo_eval_model(parameters):
    """The 3D picking model file to evaluate with, as an absolute path.

    "Trained model" left empty or set to auto means the newest model of the parent
    Particle picking (train) block: training writes one folder per run, train/<date>_<time>/,
    and an older layout kept the models in train/ itself. A run stopped before it saved a
    model leaves its folder empty, so older runs are tried too.
    """
    ref = parameters.get("detect_nn3d_ref")
    if ref and str(ref) not in ("auto", "None"):
        model = project_params.resolve_path(ref)
        if not os.path.isfile(model):
            raise Exception(f"Trained model not found: {model}. Choose a *.pth file in 'Trained model (*.pth)'")
        return model

    parent = project_params.primary_data_parent(parameters.get("data_parent"))
    train = Path(parent) / "train" if parent else None
    if train is not None and train.is_dir():
        runs = sorted((folder for folder in train.iterdir() if folder.is_dir()), reverse=True)
        for folder in runs + [train]:
            models = sorted(folder.glob("*.pth"))
            if models:
                # model_last.pth sorts last among model_<epoch>.pth and model_best_*.pth
                return str(models[-1])
    raise Exception(
        "No trained model found"
        + (f" in {train}" if train is not None else "")
        + ": the Particle picking (train) block has not finished a training run, or it was "
        "stopped before saving a model. Run the training to the end, or choose a *.pth file "
        "in 'Trained model (*.pth)'"
    )


def check_tomo_eval_inputs(parameters):
    """Refuse to launch 3D Particle picking (eval) without a model, once for the whole block."""
    # only checked here: "auto" stays in the saved parameters so a later training run is picked up
    logger.info(f"Evaluating with model {resolve_tomo_eval_model(parameters)}")


def check_binned_images(arguments):
    """Raise naming the first micrograph whose binned copy was not written."""
    for source, binned, _ in arguments:
        if not os.path.exists(binned):
            raise Exception(f"Could not bin {source} for training: check that it is a readable MRC image")


def sprtrain(args):

    train_folder = os.path.join( os.getcwd(), "train" )
    train_name = TRAIN_LIST_NAME
    train_images = os.path.join( train_folder, train_name + "_images.txt" )
    train_coords = os.path.join( train_folder, train_name + "_coordinates.txt" )
    validation_images = train_images
    validation_coords = train_coords

    # Directory in which the output directory is generated
    runs_dir = "train"

    # generate binned versions of images
    files = np.loadtxt( os.path.join( "train", train_name + "_images.txt"), comments="image_name", dtype="str", ndmin=2)[:,0]
    binning = args["detect_nn2d_bin"]

    number_of_labels = np.loadtxt( train_coords, dtype='str', comments="image_name", ndmin=2).shape[0]
    logger.info(f"Binning coordinates ({number_of_labels} labels)")
    # substitute coordinate file with binned positions
    bin_next_coordinates(train_coords,binning)

    # setup local scratch area
    scratch_train = os.path.join( os.environ["PYP_SCRATCH"], "train" )
    os.makedirs(os.path.join(scratch_train,"log"),exist_ok=True)

    logger.info(f"Binning {len(files)} micrographs")
    # bin images and save to local scratch
    arguments = []
    for f in files:
        filename = f.split()[0] + ".mrc"
        arguments.append(
                (
                    os.path.join( os.getcwd(), "mrc", filename ),
                    os.path.join( scratch_train, filename ),
                    binning
                )
            )
    mpi.submit_function_to_workers(bin_image, arguments)
    check_binned_images(arguments)

    time_stamp = datetime.datetime.fromtimestamp(time.time()).strftime("%Y%m%d_%H%M%S")
    output_folder = os.path.join( train_folder, time_stamp )
    os.makedirs(output_folder, exist_ok=True)

    # go to scratch directory
    os.chdir(scratch_train)

    logger.info(f"Training NN model")
    command = f"{NN_INIT_COMMANDS_2D} python -u {os.environ['PYP_DIR']}/external/spr_pick/spr_pick/__main__.py train start --algorithm {args['detect_nn2d_algorithm']} --noise_value {args['detect_nn2d_noise_value']} --noise_style {args['detect_nn2d_noise_style']} --tau {args['detect_nn2d_tau']} --runs_dir '{runs_dir}' --train_dataset '{train_images}' --train_label '{train_coords}' --iterations {args['detect_nn2d_iterations']} --alpha {args['detect_nn2d_alpha']} --train_batch_size {args['detect_nn2d_batch_size']} --nms {args['detect_dist']} --num {args['detect_nn2d_num']} --bb {args['detect_nn2d_bb']} --patch_size {args['detect_nn2d_patch_size']} --validation_dataset '{validation_images}' --validation_label '{validation_coords}' 2>&1 | tee {os.path.join(os.getcwd(), 'log', time_stamp + '_spr_pick_train.log')}"
    local_run.stream_shell_command(command)

    # check for failure if not output was produced
    if len(list(Path(os.getcwd()).rglob('*.training'))) == 0:
        logfile = os.path.join(os.getcwd(), 'log', time_stamp + '_spr_pick_train.log')
        if os.path.exists(logfile):
            with open(logfile) as f:
                logger.error(f.read())
        raise Exception("spr_pick training wrote no model, see its output above")

    # move trained models to project folder
    logger.info(f"Copying results to {output_folder}")
    for path in Path(os.getcwd()).rglob('*.training'):
        shutil.copy2( path, output_folder )

    if args.get("detect_nn2d_debug"):
        debug_folder = os.path.join( output_folder, "debug" )
        os.makedirs( debug_folder )
        logger.info(f"Saving intermediate results to {debug_folder}")
        for path in Path(os.getcwd()).rglob('*.png'):
            shutil.copy2( path, debug_folder )

def spreval(args,name):

    # bin data by 8
    bin_image( name + ".avg", name + "_bin.mrc", 8 )

    imgs_file = "images.txt"
    with open( imgs_file, 'w' ) as f:
        f.write("image_name\tpath\n")
        f.write( name + "_bin\t" + os.path.join( os.getcwd(), name + "_bin.mrc") )

    if 'detect_nn2d_ref' in args.keys() and os.path.exists( project_params.resolve_path(args['detect_nn2d_ref']) ):
        logger.info(f"Evaluating using model: {Path(project_params.resolve_path(args['detect_nn2d_ref'])).name}")
        command = f"{NN_INIT_COMMANDS_2D} python {os.environ['PYP_DIR']}/external/spr_pick/spr_pick/__main__.py eval --model '{project_params.resolve_path(args['detect_nn2d_ref'])}' --dataset '{os.path.join( os.getcwd(), imgs_file)}' --runs_dir '{os.getcwd()}' --num 1"
        local_run.stream_shell_command(command)
        results_folder = glob.glob("./*/")[0]

        # use this to save intermediate files generated by NN particle picking
        if args.get("detect_nn2d_debug"):
            with open("project_folder.txt") as f:
                project_folder = f.read()
            for f in glob.glob( results_folder + "eval_imgs/*" ):
                logger.debug("Now saving " + Path(f).name + " to train/ folder")
                shutil.copy2( f, os.path.join( project_folder, "train") )

        # convert coordinates to boxx
        coordinates_file = glob.glob(results_folder+"eval_imgs/*.txt")[0]

        if not os.path.exists(coordinates_file):
            raise Exception("Failed to run inference module")

        with open(coordinates_file) as f:
            lines = len(f.readlines()) - 1

        if lines > 0:
            try:
                coordinates = np.loadtxt( coordinates_file, dtype=str, comments="image_name", ndmin=2)

                # display total number of positions
                logger.info(str(len(coordinates)) + " candidate positions")

                # threshold positions using mean of score distribution
                boxes = coordinates.copy()[:,1:].astype('f')
                # mean = boxes[:,-1].mean()
                # boxes[:,-1] = ( boxes[:,-1] - mean )
                coordinates = boxes[ boxes[:,-1] > args["detect_nn2d_thresh"] ]
                logger.info(str(len(coordinates)) + " positions with confidence greater than " + str(args["detect_nn2d_thresh"]))

                if len(coordinates) > 0:
                    return coordinates[:,:2].astype('i') * 8
                else:
                    logger.warning("No particles found")
                    return np.array([])
            except:
                logger.warning("No particles found.")
                return np.array([])
        else:
            logger.warning("No particles found")
            return np.array([])

    else:
        raise Exception(
            "A trained model is needed for neural network particle picking: "
            f"'{args.get('detect_nn2d_ref')}' was not found"
        )

def bin_next_coordinates(coordinates,binning):

    # read coordinate file written by nextPYP
    coordinate_file = np.loadtxt( coordinates, dtype='str', ndmin=2)
    next_coordinates = coordinate_file[1:,1:].astype("float")

    # apply binning in both dimensions
    next_coordinates /= binning
    coordinate_file[1:,1:] = next_coordinates.astype('str')

    # overwrite original file with pyp coordinates
    np.savetxt(coordinates, coordinate_file, fmt='%s', delimiter='\t')

def get_compilation_flags(mode,args):
    """
    Generate compilation flags based on the specified mode and arguments.

    Args:
        mode (str): The mode for which the compilation flags are being generated (nn3d or milo).
        args (dict): A dictionary of arguments containing keys that determine
                        whether compilation is enabled and the compilation mode.

                        Expected keys:
                        - 'detect_<mode>_compile': A flag indicating if compilation is enabled.
                        - 'detect_<mode>_compile_mode': A string representing the compilation mode.
                        Possible values:
                        - "0": Default compilation mode.
                        - "1": Reduce-overhead compilation mode.
                        - "2": Max-autotune compilation mode.

    Returns:
        str: A string containing the compilation flags. If compilation is not enabled
                for the given mode, an empty string is returned.
    """
    compilation = ""
    if args.get('detect_' + mode + '_compile'):
        compilation = f"--compile --compile_mode "
        if args['detect_' + mode + '_compile_mode'] == "0":
            compilation += "default "
        elif args['detect_' + mode + '_compile_mode'] == "1":
            compilation += "reduce-overhead "
        elif args['detect_' + mode + '_compile_mode'] == "2":
            compilation += "max-autotune "
    return compilation

def get_nn3d_feature_flags(args):
    flags = []
    if args.get("detect_nn3d_cr_hm_bridge"):
        flags.append("--cr_hm_bridge")
    if args.get("detect_nn3d_hm_fullres"):
        flags.append("--hm_fullres")
    return " ".join(flags) + (" " if flags else "")

def zero_based_milo_labels(labels):
    """Convert 1-based MiLoPYP eval cluster ids to 0-based parquet labels.

    The eval block numbers clusters from 1. simsiam filters ``--labels`` against
    the parquet ``label`` column, whose ids start at 0.
    """
    if labels is None:
        return ""
    converted = []
    for token in str(labels).replace(" ", "").split(","):
        if not token:
            continue
        try:
            value = int(token)
        except ValueError:
            continue
        if value >= 1:
            converted.append(str(value - 1))
    return ",".join(converted)

def milo_dog_sizes(value):
    """Return the MiLoPYP ``--dog`` kernel sizes as a comma-separated list.

    MiLoPYP subtracts neighbouring Gaussians, so it needs at least two sizes.
    Users often type "2.5" meaning "2,5": a single number with decimal points
    between whole numbers is read that way, since one size alone cannot work.
    Spaces, semicolons and a dash between numbers ("2-3", which as a range has
    the same two ends) are accepted as separators, and the sizes are sorted so
    "5,3" means the same as "3,5".
    """
    text = str(value if value is not None else "").strip().strip("[]()")
    text = re.sub(r"(?<=[\d.])\s*[-–—]\s*(?=[\d.])", ",", text)
    tokens = [t for t in re.split(r"[,;\s]+", text) if t]
    if len(tokens) == 1 and re.fullmatch(r"\d+(\.\d+)+", tokens[0]):
        logger.warning(f"Reading DoG sizes \"{value}\" as \"{tokens[0].replace('.', ',')}\": the sizes are separated by commas")
        tokens = tokens[0].split(".")
    try:
        sizes = sorted({float(t) for t in tokens})
    except ValueError:
        raise Exception(f"DoG sizes must be numbers separated by commas, for example 3,5 (got \"{value}\")")
    if len(sizes) < 2:
        raise Exception(f"DoG sizes need at least two different values separated by commas, for example 3,5 (got \"{value}\")")
    if sizes[0] <= 0:
        raise Exception(f"DoG sizes must be greater than zero (got \"{value}\")")
    return ",".join(f"{s:g}" for s in sizes)

def milo_classes_to_labels(classes, num_clusters):
    """Convert 1-based MiLoPYP eval cluster ids to sorted, unique 0-based labels below ``num_clusters``."""
    labels = {int(f) - 1 for f in re.findall(r'\d+', str(classes or "")) if int(f) >= 1}
    return ",".join(str(f) for f in sorted(labels) if f < int(num_clusters))

def tomotrain(args):
    """Train NN for 3D particle picking.

    Parameters
    ----------
    args : args
        pyp parameters
    """
    project_folder = os.getcwd()
    train_folder = os.path.join( os.getcwd(), "train" )
    feature_flags = get_nn3d_feature_flags(args)
    sampling_flags = "--equal_tomogram_sampling " if args.get("detect_nn3d_equal_tomogram_sampling") else ""
    if args.get("detect_nn3d_random_secondary_prob"):
        sampling_flags += f"--random_secondary_prob {args['detect_nn3d_random_secondary_prob']} "

    train_coords = os.path.join(train_folder, 'training_coordinates.txt')
    train_images = os.path.join(train_folder, 'training_images.txt')

    scratch_folder = os.path.join( os.environ["PYP_SCRATCH"], "milopyp")
    os.makedirs( scratch_folder, exist_ok=True)
    if args.get("detect_nn3d_milo_import") != "none":

        if_double = "--if_double" if args.get("detect_milo_compress") else ""
        # select classes manually
        if args.get("detect_nn3d_milo_import") == "classes":
            # Class IDs are 1-based MiLoPYP (eval) cluster ids; the parquet labels are 0-based
            class_list_sanitized = milo_classes_to_labels(args.get("detect_nn3d_milo_classes"), args.get("detect_milo_num_clusters"))
            if not class_list_sanitized:
                raise Exception("Please select at least one MiLoPYP cluster")
            else:

                # extract specific classes
                command = f"{NN_INIT_COMMANDS_3D} python -u {os.environ['PYP_DIR']}/external/cet_pick/cet_pick/select_sublabels.py --input {project_params.primary_data_parent(args.get('data_parent'))}/train/interactive_info_parquet.gzip --out_path {scratch_folder} {if_double} --use_classes {class_list_sanitized}"
                [ output, error ] = local_run.run_shell_command(command)
                
                # extract coordinates
                command = f"{NN_INIT_COMMANDS_3D} python -u {os.environ['PYP_DIR']}/external/cet_pick/cet_pick/utils/generate_train_file.py --dir {scratch_folder} --out {os.path.join(scratch_folder,'test')}"
                [ output, error ] = local_run.run_shell_command(command)

                shutil.copy2( os.path.join( scratch_folder, "test_train_coords.txt"), train_coords)
                
                train_data = np.loadtxt(train_coords, dtype=str, ndmin=2, comments="image_name")
                image_names = np.unique(train_data[:,0])
                if image_names.size > 0:
                    with open(train_images, 'w') as f:
                        f.write("image_name\trec_path\n")
                        for name in image_names:
                            if args.get("detect_nn3d_use_denoised") and os.path.exists(os.path.join(os.getcwd(), "mrc", name + "_den.rec")):
                                suffix = "_den"
                            else:
                                suffix = ""

                            rec_path = os.path.join( os.getcwd(), "mrc", name+suffix+".rec" )
                            f.write(name + "\t" + rec_path + "\n")

                number_of_coordinates = np.loadtxt(train_coords, comments='image_name', ndmin=2, dtype='str').shape[0]
                if number_of_coordinates == 0:
                    raise Exception(f"MiLoPYP clusters {class_list_sanitized} contain no particles")
                logger.info(f"Selecting MiLoPYP clusters {class_list_sanitized} containing {number_of_coordinates:,} particles")
        
        # load classes from Phoenix
        elif args.get("detect_nn3d_milo_import") == "phoenix":
            if not os.path.exists( project_params.resolve_path(args["detect_nn3d_milo_parquet"])):
                raise Exception("Please specify the location of a .parquet file")
            else:
                if "coordinates" in project_params.resolve_path(args['detect_nn3d_milo_parquet']):
                    if_double = ""
                command = f"{NN_INIT_COMMANDS_3D} python -u {os.environ['PYP_DIR']}/external/cet_pick/cet_pick/interactive_to_training_coords.py --input {project_params.resolve_path(args['detect_nn3d_milo_parquet'])} {if_double} --output {train_coords}"
                [ output, error ] = local_run.run_shell_command(command)
                if os.path.exists(train_coords):

                    train_data = np.loadtxt(train_coords, dtype=str, ndmin=2, comments="image_name")
                    image_names = np.unique(train_data[:,0])
                    if image_names.size > 0:
                        with open(train_images, 'w') as f:
                            f.write("image_name\trec_path\n")
                            for name in image_names:
                                if args.get("detect_nn3d_use_denoised") and os.path.exists(os.path.join(os.getcwd(), "mrc", name + "_den.rec")):
                                    suffix = "_den"
                                else:
                                    suffix = ""
                                rec_path = os.path.join( os.getcwd(), "mrc", name+suffix+".rec" )
                                f.write(name + "\t" + rec_path + "\n")
                    else:
                        raise Exception("Converted coordinates file is empty, please check the input parquet file")
                else:
                    raise Exception("Failed to convert the parquet to coordinates")
    else:
    
        train_name = "particles"
        train_images = os.path.join( train_folder, train_name + "_images.txt" )
        train_coords = os.path.join( train_folder, train_name + "_coordinates.txt" )
        
        if os.path.exists(train_coords):
            coordinates = np.loadtxt(train_coords, dtype='str',ndmin=2)
            if coordinates.shape[0] > 1:
                # bin coordinates since website is now saving unbinned coordinates
                coordinates[1:,1:] = (coordinates[1:,1:].astype('int') / args['tomo_rec_binning']).astype('int').astype('str')
                np.savetxt( train_coords, coordinates, delimiter="\t", fmt="%s" )
            else:
                os.remove(train_coords)
        
        else:
            micrographs = f"{args['data_set']}.micrographs"
            if not os.path.exists(micrographs):
                raise Exception('No micrographs file in ' + os.getcwd())
            else:
                input_list = [line.strip() for line in open(micrographs)]

                with open(train_images, 'w') as f:
                    f.write("image_name\trec_path\n")

                    with open(train_coords, 'w') as coords:
                        coords.write("image_name\tx_coord\tz_coord\ty_coord\n")

                        for file in input_list:
                            # retrieve metadata from pkl file
                            pkl_file = str(project_params.find_in_data_parents(args.get("data_parent"), "pkl", file + ".pkl"))

                            # unpack pkl file
                            metadata = pyp_metadata.LocalMetadata(pkl_file, is_spr=False)
                            if "box" in metadata.data.keys():
                                key = "box"
                            else:
                                key = "vir"
                            assert key in metadata.data.keys(), f"Metadata key '{key}' not found in {pkl_file}"
                            if len(metadata.data.get(key)) > 0:
                                f.write( file + "\t" + os.path.join( os.getcwd(), 'mrc', file + ".rec") + "\n" )
                                particle_data = metadata.data.get(key).to_numpy()
                                for particle in range(particle_data.shape[0]):
                                    coords.write( file + "\t" + str(int(particle_data[particle,0])) + "\t" + str(int(particle_data[particle,2])) + "\t" + str(int(particle_data[particle,1])) + "\n" )

    train_data = np.loadtxt(train_coords, dtype=str, ndmin=2, comments="image_name")
    image_names = np.unique(train_data[:,0])

    validation_images = train_images
    validation_coords = train_coords

    files = np.loadtxt( train_images, comments='image_name', dtype="str", ndmin=2)[:,1]
    # substitute coordinate files with binned values
    number_of_labels = np.loadtxt( train_coords, dtype='str', comments="image_name", ndmin=2).shape[0]
    logger.info(f"Using {number_of_labels:,} positions for training")

    # setup local scratch area
    scratch_train = os.path.join( os.environ["PYP_SCRATCH"], "train" )
    os.makedirs(os.path.join(scratch_train,"log"), exist_ok=True)

    time_stamp = datetime.datetime.fromtimestamp(time.time()).strftime("%Y%m%d_%H%M%S")
    output_folder = os.path.join( train_folder, time_stamp )
    os.makedirs( output_folder )

    # make sure all output stays under the train folder
    os.chdir(scratch_train)

    logger.info(f"Training NN model")

    debug = "--debug 4"

    if args.get("detect_nn3d_compress"):
        compress = "--compress"
    else:
        compress = ""

    if args.get('detect_nn3d_use_gpu_train'):
        # TODO: Support multiple GPUs
        gpu = f"--gpus {get_gpu_ids(parameters=args)}"
    else:
        gpu = "--gpus -1"

    masking = ""
    if args.get('detect_nn3d_use_masking'):

        # accepts the segmentation block, its mrc/ folder, or auto (set upstream)
        args['detect_nn3d_segmentation_dir'] = project_params.resolve_segmentation_folder(args, 'detect_nn3d_segmentation_dir')
        logger.info(f"Using segmentations from {args['detect_nn3d_segmentation_dir']}")

        masking = f"--use_masking --segmentation_dir {args['detect_nn3d_segmentation_dir']} --mask_radius {args['detect_nn3d_mask_radius']} "

        if args['detect_nn3d_mask_segmentation']:
            masking += "--mask_segmentation "
        if args['detect_nn3d_impute_tomograms']:
            masking += "--impute_tomograms "
        if args['detect_nn3d_mask_loss']:
            masking += "--mask_loss "

    compilation = get_compilation_flags('nn3d',args)

    # The completion marker is emitted only after CET-Pick has finished writing
    # every debug PNG for that actual epoch.
    debug_epochs_done = set()
    number_of_slices = int(args['tomo_rec_thickness'] / args['tomo_rec_binning'] / args['detect_nn3d_down_ratio'] )
    if not args['detect_nn3d_compress']:
        number_of_slices *= 2

    if args['detect_nn3d_val_interval'] > args['detect_nn3d_num_epochs']:
        logger.warning(f"Evaluation interval ({args['detect_nn3d_val_interval']}) is larger than number of epochs ({args['detect_nn3d_num_epochs']})!")

    def generate_montage_from_pngs(epoch_number,series,ext,args,train_folder):
        """Generate web montage from list of png files. Remove pngs afterwards.
        """
        # sorting the pngs and create a loop by appending a reverse list
        rawPngList = [
            str(png)
            for png in Path(os.getcwd()).rglob(f'{epoch_number}_*.png')
            if series + ext in str(png) and str(png).endswith(".png")
        ]

        numericList = [ int( Path(png).stem.split(ext)[-1] ) for png in rawPngList ]
        ordered_indexes = np.argsort( numericList )
        pngList = [ rawPngList[i] for i in ordered_indexes ]

        if not args['detect_nn3d_compress']:
            pngList = pngList[::2]

        output = os.path.join( train_folder, f"{series}_{ext}.webp" )

        # generate a GIF using these pngs
        dimensions = 384
        tiles = int(math.ceil(math.sqrt(len(pngList))))
        command = "/usr/bin/montage -resize {0}x{0} -flip -geometry +0+0 -tile {1}x {2} {3}".format(
            dimensions, tiles, " ".join(pngList), os.path.join( os.getcwd(), output )
        )
        local_run.stream_shell_command(command)

        # clean up pngs
        [os.remove(png) for png in pngList]

        # convert metadata to files
        pkl_file = f"{os.path.join(project_folder,'pkl',series)}.pkl"

        metadata_object = pyp_metadata.LocalMetadata(pkl_file, is_spr=False)
        import pandas as pd
        tilt_metadata = pd.read_pickle(pkl_file)

        # meta2PYP writes <series>.ctf (and .xf, etc.) into the per-series folder, and
        # save_tiltseries_to_website reads them from the current directory, so send the
        # tilt-series from inside that folder; otherwise the CTF (and tomogram dimensions)
        # never reach the website
        with series_work_directory(series):
            metadata_object.meta2PYP(path=os.getcwd(),data_path=os.path.join(project_folder,"raw/"))
            os.remove(f'{series}_avgrot.txt')
            save_tiltseries_to_website(series, tilt_metadata['web'])

    def obs(line):
        complete_marker = "PYP_VAL_DEBUG_COMPLETE:"
        for completion in line.split(complete_marker)[1:]:
            try:
                epoch_text = completion.split("[", 1)[1].split("]", 1)[0]
                epoch_number = int(epoch_text)
            except (IndexError, ValueError):
                logger.warning(f"Could not parse val_debug completion line: {line.rstrip()}")
                continue

            if epoch_number in debug_epochs_done:
                continue

            debug_epochs_done.add(epoch_number)

            ext = "pred_hm"

            montage_arguments = []
            for series in image_names.tolist():
                png_count = len(list(Path(os.getcwd()).rglob(f'{epoch_number}_{series}{ext}*.png')))
                if png_count == 0:
                    logger.warning(f"No val_debug PNGs found for {series} at epoch {epoch_number}; skipping its montage")
                    continue
                if png_count != number_of_slices:
                    logger.warning(f"Found {png_count} val_debug PNGs for {series} at epoch {epoch_number}; expected {number_of_slices}. Creating a montage from the available images.")

                montage_arguments.append((epoch_number, series, ext, args, train_folder))

            if montage_arguments:
                try:
                    mpi.submit_function_to_workers(generate_montage_from_pngs, montage_arguments)
                except Exception as error:
                    logger.warning(f"Debug montage generation failed at epoch {epoch_number}: {error}")

    command = NN_INIT_COMMANDS_3D + local_run.bash_pipefail(
        f"python -u {os.environ['PYP_DIR']}/external/cet_pick/cet_pick/main.py semi --down_ratio {args['detect_nn3d_down_ratio']} {compress} {gpu} --num_epochs {args['detect_nn3d_num_epochs']} --bbox {args['detect_nn3d_bbox']} --translation_ratio {args['detect_nn3d_translation_ratio']} --contrastive --exp_id test_reprod --dataset semi --arch unet_4 {debug} --val_intervals {args['detect_nn3d_val_interval']} --val_debug_intervals {args['detect_nn3d_val_debug_interval']} --save_all --cr_weight {args['detect_nn3d_cr_weight']} --temp {args['detect_nn3d_temp']} --tau {args['detect_nn3d_tau']} --K {args['detect_nn3d_max_objects']} --lr {args['detect_nn3d_lr']} --patch_size {args['detect_nn3d_patch_size']} --patch_height {args['detect_nn3d_patch_height']} --loss_size_downscale {args['detect_nn3d_loss_size_downscale']} --loss_height_downscale {args['detect_nn3d_loss_height_downscale']} {sampling_flags}{feature_flags}{masking}{compilation}--train_img_txt '{train_images}' --train_coord_txt '{train_coords}' --val_img_txt '{validation_images}' --val_coord_txt '{validation_coords}' --test_img_txt '{validation_images}' --test_coord_txt '{validation_coords}' 2>&1 | tee {os.path.join(os.getcwd(), 'log', time_stamp + '_cet_pick_train.log')}"
    )
    # #region agent log
    try:
        import json as _json
        with open("/nfs/bartesaghilab/micromon/research-bartesaghilab-03/next/.cursor/debug-46ed66.log", "a") as _df:
            _df.write(_json.dumps({"sessionId": "46ed66", "hypothesisId": "A", "location": "joint.py:tomotrain", "message": "train command shell", "data": {"uses_bash": "/bin/bash -c" in command, "raw_pipefail": " set -o pipefail;" in command[: len(NN_INIT_COMMANDS_3D) + 24]}, "timestamp": int(time.time() * 1000), "runId": "post-fix"}) + "\n")
    except Exception:
        pass
    # #endregion
    proc = local_run.stream_shell_command(command, observer=obs)
    # #region agent log
    try:
        import json as _json
        with open("/nfs/bartesaghilab/micromon/research-bartesaghilab-03/next/.cursor/debug-46ed66.log", "a") as _df:
            _df.write(_json.dumps({"sessionId": "46ed66", "hypothesisId": "A", "location": "joint.py:tomotrain", "message": "train command finished", "data": {"returncode": getattr(proc, "returncode", None)}, "timestamp": int(time.time() * 1000), "runId": "post-fix"}) + "\n")
    except Exception:
        pass
    # #endregion
    local_run.require_shell_success(proc, command)

    # display log if available
    try:
        log_file = list(Path(os.getcwd()).rglob('log.txt'))[0]

        with open(log_file) as f:
            for line in f.readlines():
                logger.info(line.rstrip('\r\n'))

        with open(log_file) as f:
            output = f.read()

            loss = [ line.split("loss")[1].split()[0] for line in output.split("\n") if len(line)]
            hmloss = [ line.split("hm_loss")[1].split()[0] for line in output.split("\n") if len(line)]
            crloss = [ line.split("cr_loss")[1].split()[0] for line in output.split("\n") if len(line)]
            consisloss = [ line.split("consis_loss")[1].split()[0] for line in output.split("\n") if len(line)]

            val_hmloss = [line.split("hm_loss")[2].split()[0] for line in output.split("\n") if line.count("hm_loss") >= 2]
            val_focalloss = [line.split("focal_loss")[2].split()[0] for line in output.split("\n") if line.count("focal_loss") >= 2]

            import matplotlib.pyplot as plt
            import seaborn as sns
            sns.set_style("dark")

            fig, ax = plt.subplots(nrows=6, ncols=1, figsize=[8, 10], sharex=True)

            epochs = [int(line.split("epoch:")[1].split()[0]) for line in output.split("\n") if len(line)]
            val_epochs = [int(line.split("epoch:")[1].split()[0]) for line in output.split("\n") if line.count("hm_loss") >= 2]
            ax[0].set_title("Training loss")
            ax[0].plot(epochs,np.array(loss).astype('f'),".-",color="blue",label="Total loss")
            ax[0].set_ylabel("Total")
            ax[0].legend()
            ax[1].plot(epochs,np.array(hmloss).astype('f'),".-",color="green",label="Heatmap loss")
            ax[1].set_ylabel("Heatmap")
            ax[1].legend()
            ax[2].plot(epochs,np.array(crloss).astype('f'),".-",color="red",label="Contrastive loss")
            ax[2].set_ylabel("Contrastive")
            ax[2].legend()
            ax[3].plot(epochs,np.array(consisloss).astype('f'),".-",color="orange",label="Consistency loss")
            ax[3].set_ylabel("Consistency")
            ax[3].legend()
            ax[4].plot(val_epochs,np.array(val_hmloss).astype('f'),".-",color="green",label="Validation heatmap loss")
            ax[4].set_ylabel("Val Heatmap")
            ax[4].legend()
            ax[5].plot(val_epochs, np.array(val_focalloss).astype('f'), ".-", color="purple", label="Validation focal loss")
            ax[5].set_ylabel("Val Focal")
            ax[5].legend()

            plt.xlabel("Epoch")
            plt.savefig( os.path.join( train_folder, "training_loss.svgz"), bbox_inches="tight")
            plt.close()
    except:
        logger.warning("No log found for training command")
        pass

    # check for failure if no output model was produced
    if len(list(Path(os.getcwd()).rglob('*.pth'))) == 0:
        logfile = os.path.join(os.getcwd(), 'log', time_stamp + '_cet_pick_train.log')
        if os.path.exists(logfile):
            with open(logfile) as f:
                logger.error(f.read())
        raise Exception("Failed to run training module. Try increasing the memory per task")

    # move trained models to project folder
    logger.info(f"Copying results to {output_folder}")
    for path in Path(os.getcwd()).rglob('*.pth'):
        shutil.copy2( path, output_folder )

def tomoeval(args,name):
    # bin data by 8
    # bin_image( name + ".avg", name + "_bin.mrc", 8 )

    with open("project_folder.txt") as f:
        project_folder = f.read()
    feature_flags = get_nn3d_feature_flags(args)

    imgs_file = "images.txt"
    with open( imgs_file, 'w' ) as f:
        f.write("image_name\trec_path\n")
        if args.get("detect_nn3d_use_denoised") and os.path.exists(os.path.join(project_folder, "mrc", name + "_den.rec")):
            suffix = "_den"
        else:
            suffix = ""
        print(suffix, os.path.join( project_folder, 'mrc', name + suffix + ".rec"))
        f.write( name + "\t" + os.path.join( project_folder, 'mrc', name + suffix + ".rec") + "\n" )

    test_file = "testing.txt"
    with open( test_file, 'w' ) as f:
        f.write("image_name\tx_coord\ty_coord\tz_coord\n")

    if args['detect_nn3d_with_score']:
        with_score = "--with_score"
    else:
        with_score = ""

    if args['detect_nn3d_fiber_mode']:
        fiber = f"--fiber --distance_cutoff {args['detect_nn3d_distance_cutoff']} --r2_cutoff {args['detect_nn3d_r2_cutoff']} --curvature_cutoff {args['detect_nn3d_curvature_cutoff']} --distance_scale {args['detect_nn3d_curvature_sampling']}"
    else:
        fiber = ""

    args["detect_nn3d_ref"] = resolve_tomo_eval_model(args)

    if os.path.exists(args['detect_nn3d_ref']):

        logger.info(f"Evaluating using model: {Path(project_params.resolve_path(args['detect_nn3d_ref'])).name}")

        if args.get("detect_nn3d_compress"):
            compress = "--compress"
        else:
            compress = ""

        if args.get('detect_nn3d_use_gpu_eval'):
            # TODO: Support multiple GPUs
            gpu = f"--gpus {get_gpu_ids(parameters=args)}"
        else:
            gpu = "--gpus -1"

        masking = ""
        if args.get('detect_nn3d_use_masking'):

            # accepts the segmentation block, its mrc/ folder, or auto (set upstream)
            args['detect_nn3d_segmentation_dir'] = project_params.resolve_segmentation_folder(args, 'detect_nn3d_segmentation_dir')
            logger.info(f"Using segmentations from {args['detect_nn3d_segmentation_dir']}")

            masking = f"--use_masking --segmentation_dir {args['detect_nn3d_segmentation_dir']} --mask_radius {args['detect_nn3d_mask_radius']} "

            if args['detect_nn3d_mask_segmentation']:
                masking += "--mask_segmentation "
            if args['detect_nn3d_impute_tomograms']:
                masking += "--impute_tomograms "
            if args['detect_nn3d_mask_loss']:
                masking += "--mask_loss "

        compilation = get_compilation_flags('nn3d',args)

        command = f"{NN_INIT_COMMANDS_3D} python -u {os.environ['PYP_DIR']}/external/cet_pick/cet_pick/test.py semi --arch unet_4 --dataset semi {with_score} --exp_id test_reprod --load_model '{project_params.resolve_path(args['detect_nn3d_ref'])}' {compress} {gpu} {fiber} --down_ratio 2 --contrastive --translation_ratio {args['detect_nn3d_translation_ratio']} --K {args['detect_nn3d_max_objects']} --out_thresh {args['detect_nn3d_thresh']}  --patch_size {args['detect_nn3d_patch_size']} --patch_height {args['detect_nn3d_patch_height']} --loss_size_downscale {args['detect_nn3d_loss_size_downscale']} --loss_height_downscale {args['detect_nn3d_loss_height_downscale']} --pred_diameter {args['detect_nn3d_pred_diameter']} {feature_flags}{masking}{compilation}--test_img_txt '{os.path.join( os.getcwd(), imgs_file)}' --test_coord_txt '{os.path.join( os.getcwd(), test_file)}' 2>&1 | tee '{os.path.join(project_folder, 'train', name + '_testing.log')}'"
        local_run.stream_shell_command(command)
        results_folder = os.getcwd()

        # display log
        try:
            with open( list(Path(os.getcwd()).rglob('log.txt'))[0], ) as f:
                for line in f.readlines():
                    logger.info(line.rstrip('\r\n'))
        except:
            logger.warning("No log found for inference command")
            pass

        # parse output and convert coordinates to boxx format
        output_folder = os.path.join(
            results_folder, "exp/semi/test_reprod/output"
        )
        coordinates_file = os.path.join(output_folder, name + ".txt")
        heatmap_file = os.path.join(output_folder, name + "_hm.mrc")

        # check for failure if output was not produced
        if not os.path.exists(coordinates_file):
            raise Exception("Failed to run inference module")
        if not os.path.exists(heatmap_file):
            raise Exception(f"Heatmap was not produced: {heatmap_file}")

        heatmap_folder = os.path.join(project_folder, "train", "heatmaps")
        os.makedirs(heatmap_folder, exist_ok=True)
        saved_heatmap = shutil.copy2(heatmap_file, heatmap_folder)
        logger.info(f"Saved heatmap: {saved_heatmap}")

        # check for failure if not output was produced
        if not os.path.exists(coordinates_file):
            raise Exception("Failed to run inference module")

        with open(coordinates_file) as f:
            lines = len(f.readlines())

        if lines > 0:
            try:
                coordinates = np.loadtxt( coordinates_file, dtype=str, comments="image_name", ndmin=2)

                if len(coordinates) > 0:
                    return coordinates[:, :3].astype('f')
                else:
                    logger.warning("No particles found")
                    return np.array([])

            except:
                logger.warning("No particles found")
                return np.array([])
        else:
            logger.warning("No particles found")
            return np.array([])

    else:
        logger.error("A model is needed for 3D NN-based particle picking")


_MILO_AUTO_MISSING = {
    "detect_milo_read_patches": (
        "Cannot resolve {key}=auto: the parent block did not save its patches ({path} is missing). "
        "Read patches is set to Auto, so this block reuses the patches its parent MiLoPYP block extracted. "
        "Enable Save patches on the parent block and run it again, or clear Read patches so this block "
        "extracts the patches from the tomograms itself."
    ),
    "detect_milo_patch_coordinates": (
        "Cannot resolve {key}=auto: the MiLoPYP (eval) block before this one has no clustering results "
        "({path} is missing). Patch coordinate location is set to Auto, so this block uses the patches that "
        "MiLoPYP (eval) clustered. Run that MiLoPYP (eval) block first, or set Patch coordinate location to "
        "an interactive_info_parquet.gzip file."
    ),
}


def _saved_milo_patch_size(path):
    """Box size (voxels) of the 3D patches in a MiLoPYP *_patch_info_*.npz, or None if unknown.

    Reads only the array header when the patches are stored as one array, so a large file is not loaded.
    """
    import zipfile

    try:
        with zipfile.ZipFile(path) as archive:
            with archive.open("sub_vols_3d.npy") as member:
                version = np.lib.format.read_magic(member)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(member)
                else:
                    shape, _, dtype = np.lib.format.read_array_header_2_0(member)
        if dtype != np.dtype(object) and len(shape) >= 2:
            return int(shape[-1])
        patches = np.load(path, allow_pickle=True)["sub_vols_3d"]
        return int(np.asarray(patches[0]).shape[-1]) if len(patches) else None
    except Exception as exc:
        logger.warning(f"Could not read the patch size from {path}: {exc}")
        return None


def _check_milo_read_patches(args, block):
    """Fail with a message the user can act on when saved patches are smaller than the bounding box.

    CET-Pick can crop saved patches to a smaller box but not enlarge them, and its own error only
    reaches the log as "Failed to run ... module".
    """
    path = project_params.resolve_path(args.get("detect_milo_read_patches"))
    if not path or path == "auto" or not os.path.isfile(path):
        return
    bbox = args.get("detect_milo_bbox")
    if bbox is None:
        return
    bbox = int(bbox)
    saved = _saved_milo_patch_size(path)
    if saved is not None and saved < bbox:
        raise ValueError(
            f"{block}: the saved patches in {path} are {saved} voxels wide, smaller than this block's "
            f"Bounding box (binned voxels) of {bbox}. Saved patches can be cropped to a smaller box but not "
            f"enlarged. Set Bounding box to {saved} or less (the value used when the patches were saved), "
            f"or clear Read patches so this block extracts {bbox}-voxel patches from the tomograms."
        )


def _resolve_milo_auto_inputs(args, *, include_model=False):
    """Resolve workflow Auto paths when parent outputs are available at run time."""
    filenames = {"detect_milo_read_patches": "3d_patch_info_train.npz"}
    if args.get("detect_milo_use_iterative"):
        filenames["detect_milo_patch_coordinates"] = "interactive_info_parquet.gzip"
    auto_files = {
        key: filename for key, filename in filenames.items()
        if project_params.resolve_path(args.get(key)) == "auto"
    }
    auto_model = include_model and project_params.resolve_path(args.get("detect_milo_model")) == "auto"
    if not auto_files and not auto_model:
        return

    parent = project_params.primary_data_parent(args.get("data_parent"))
    if not parent:
        raise ValueError("MiLoPYP Auto inputs require a parent block (data_parent)")
    train_folder = Path(parent).resolve() / "train"
    for key, filename in auto_files.items():
        path = train_folder / filename
        if not path.is_file() and key == "detect_milo_patch_coordinates":
            # MiLoPYP (eval) after an iterative MiLoPYP (train) inherits patch_coordinates=auto,
            # but train blocks do not write the cluster file: use the one the train block read,
            # from its own parent (the previous MiLoPYP eval).
            parent_params = project_params.load_pyp_parameters(parent)
            grandparent = project_params.primary_data_parent(parent_params.get("data_parent")) if parent_params else None
            if grandparent:
                fallback = Path(grandparent).resolve() / "train" / filename
                if fallback.is_file():
                    path = fallback
        if not path.is_file():
            raise FileNotFoundError(_MILO_AUTO_MISSING[key].format(key=key, path=path))
        args[key] = str(path)

    if auto_model:
        # Prefer checkpoints directly in train/. Older runs use dated subfolders.
        folders = [train_folder]
        if train_folder.is_dir():
            folders.extend(sorted((p for p in train_folder.iterdir() if p.is_dir()), reverse=True))
        for folder in folders:
            checkpoints = []
            for path in folder.glob("model_*.pth"):
                match = re.fullmatch(r"model_([0-9]+)\.pth", path.name)
                if match and path.is_file():
                    checkpoints.append((int(match.group(1)), path))
            if checkpoints:
                args["detect_milo_model"] = str(max(checkpoints)[1])
                break
        else:
            raise FileNotFoundError(
                f"Cannot resolve detect_milo_model=auto: no model_<number>.pth checkpoints in {train_folder}"
            )


def milotrain(args):
    """Train NN for 3D cellular mining.

    Parameters
    ----------
    args : args
        pyp parameters
    """
    if args.get('detect_milo_bidirectional_extract'):
        raise ValueError("Bidirectional extraction is not supported by CET-Pick")

    _resolve_milo_auto_inputs(args)
    _check_milo_read_patches(args, "MiLoPYP (train)")

    train_folder = os.path.join( os.getcwd(), "train" )
    train_image_list = os.path.join( train_folder, "current_list.txt" )
    """
    try:
        with open( train)_image_list ) as f:
            train_name = f.read()
    except:
        logger.info("No current list exists")
        train_name = "milo"
    """

    input_list = np.unique( np.loadtxt(train_image_list, dtype='str', ndmin=2))
    train_images = os.path.join( train_folder, "train_images.txt" )

    with open( train_images, 'w' ) as train_images_file:
        train_images_file.write("image_name\trec_path\ttilt_path\tangle_path\n")

        # create list of images and rawtlt files in train/ directory
        #input_list = np.unique(np.loadtxt(train_images, dtype='str', ndmin=2))
        
        for file in input_list:
            # retrieve metadata from pkl file
            pkl_file = os.path.join("pkl", file + ".pkl")

            # unpack pkl file
            metadata = pyp_metadata.LocalMetadata(pkl_file, is_spr=False)

            # save into rawtlt file
            tlt_file = pkl_file.replace("pkl/","train/").replace(".pkl",".rawtlt")
            np.savetxt(tlt_file, metadata.data["tlt"].values, fmt="%.2f")
            
            # check tilt bin.ali file
            if not os.path.exists(os.path.join("mrc", file + "_bin.ali")):
                try:
                    binning = args["tomo_rec_binning"]
                    imod_binning_option = f"-shrink {binning}" if binning > 1 else ""
                    x, y, _ = get_image_dimensions(f'mrc/{file}.mrc')
                    size_x = round(x / binning)
                    size_x -= size_x % 2
                    size_y = round(y / binning)
                    size_y -= size_y % 2
                    comm = "{0}/bin/newstack -quiet -input 'mrc/{1}.mrc' -output 'mrc/{1}_bin.ali' -mode 2 -origin -linear {2} -size {3},{4}".format( get_imod_path(), file, imod_binning_option, size_x, size_y )
                    [output, _] = local_run.run_shell_command(comm)
                except:
                    raise Exception("Can't find aligned tilt series images")

            # use denoised or raw tomograms
            if args.get("detect_milo_use_denoised") and os.path.exists(os.path.join(os.getcwd(),"mrc", file + "_den.rec")):
                suffix = "_den"
            else:
                suffix = ""
            train_images_file.write( file + "\t" + os.path.join( os.getcwd(), 'mrc', file + suffix + ".rec") + "\t" + os.path.join( os.getcwd(), 'mrc', file + "_bin.ali") + "\t" + os.path.join( os.getcwd(), 'train', file + ".rawtlt") + "\n" )

    # setup local scratch area
    scratch_train = os.path.join( os.environ["PYP_SCRATCH"], "train" )
    os.makedirs(scratch_train)

    time_stamp = datetime.datetime.fromtimestamp(time.time()).strftime("%Y%m%d_%H%M%S")
    output_folder = os.path.join( train_folder, time_stamp )
    os.makedirs( output_folder )

    # make sure all output stays under the train folder
    os.chdir(scratch_train)

    if args.get("detect_milo_compress"):
        compress = "--compress"
    else:
        compress = ""

    if args.get('detect_milo_use_gpu'):
        # TODO: Support multiple GPUs
        gpu = f"--gpus {get_gpu_ids(parameters=args)}"
    else:
        gpu = "--gpus -1"

    compilation = get_compilation_flags('milo',args)

    if args.get('detect_milo_surface'):
        logger.info(f"Training MiLoPYP's exploration module with surface constraint")

        # accepts the segmentation block, its mrc/ folder, or auto (set upstream)
        args['detect_milo_segmentation_dir'] = project_params.resolve_segmentation_folder(args, 'detect_milo_segmentation_dir')
        logger.info(f"Using segmentations from {args['detect_milo_segmentation_dir']}")

        offset = f"--offset {args['detect_milo_offset']} " if args['detect_milo_use_dog'] != 1 else ""
        min_distance = f"--dog_min_distance {args['detect_milo_dog_min_distance']} " if args['detect_milo_use_dog'] != 0 else ""
        max_distance = f"--dog_max_distance {args['detect_milo_dog_max_distance']} " if args['detect_milo_use_dog'] != 0 else ""
        use_vector_normal = "--use_vector_normal " if args['detect_milo_use_vector_normal'] else ""
        remove_segmentation = "--remove_segmentation " if args['detect_milo_remove_segmentation'] else ""

        iterative = ""
        if args['detect_milo_use_iterative']:
            labels = ""
            if args.get('detect_milo_labels'):
                labels = zero_based_milo_labels(args['detect_milo_labels'])
            iterative = f"--patch_coordinates {args['detect_milo_patch_coordinates']} --labels \"{labels}\" "

            if args['detect_milo_exclude_labels']:
                iterative += "--exclude_labels "

        save_patches = "--save_patches " if args['detect_milo_save_patches'] else ""
        read_patches = f"--read_patches {args['detect_milo_read_patches']} " if 'detect_milo_read_patches' in args else ""

        if 'detect_milo_mode' in args and '2d' in args['detect_milo_mode']:
            command = (f"{NN_INIT_COMMANDS_3D} "
                       f"python -u {os.environ['PYP_DIR']}/external/cet_pick/cet_pick/simsiam_main.py simsiam2d3d "
                       f"--num_epochs {args['detect_milo_num_epochs']} "
                       f"--exp_id test_sample "
                       f"--bbox {args['detect_milo_bbox']} "
                       f"--dataset milopyp_surface2d3d "
                       f"--arch simsiam2d3d_{args['detect_milo_backbone']}  "
                       f"--lr {args['detect_milo_lr']} "
                       f"--train_img_txt {train_images} "
                       f"--batch_size {args['detect_milo_batch_size']} "
                       f"--val_intervals {args['detect_milo_val_interval']} "
                       f"--save_all "
                       f"--gauss {args['detect_milo_gauss']} "
                       f"--dog {milo_dog_sizes(args['detect_milo_dog'])} "
                       f"--dog_std_multiplier {args['detect_milo_dog_std_multiplier']} "
                       f"--dog_diameter {args['detect_milo_dog_diameter']} "
                       f"--dog_boundary {args['detect_milo_dog_boundary']} "
                       f"{compress} "
                       f"{gpu} "
                       f"--segmentation_dir {args['detect_milo_segmentation_dir']} "
                       f"--use_dog {args['detect_milo_use_dog']} "
                       f"{offset}"
                       f"{min_distance}"
                       f"{max_distance}"
                       f"{use_vector_normal}"
                       f"{remove_segmentation}"
                       f"--boundary_factor {args['detect_milo_boundary_factor']} "
                       f"--interp_order {args['detect_milo_interp_order']} "
                       f"{iterative}"
                       f"{save_patches}"
                       f"{read_patches}"
                       f"{compilation}"
                       f"2>&1 | tee {os.path.join( train_folder, time_stamp + '_train.log')}")

            output_path = Path(os.getcwd() + "/exp/simsiam2d3d/test_sample")
        else:
            command = (f"{NN_INIT_COMMANDS_3D} "
                       f"python -u {os.environ['PYP_DIR']}/external/cet_pick/cet_pick/simsiam_main.py simsiam3d "
                       f"--num_epochs {args['detect_milo_num_epochs']} "
                       f"--exp_id test_sample "
                       f"--bbox {args['detect_milo_bbox']} "
                       f"--dataset milopyp_surface3d "
                       f"--arch simsiam2d_{args['detect_milo_backbone']}  "
                       f"--lr {args['detect_milo_lr']} "
                       f"--train_img_txt {train_images} "
                       f"--batch_size {args['detect_milo_batch_size']} "
                       f"--val_intervals {args['detect_milo_val_interval']} "
                       f"--save_all "
                       f"--gauss {args['detect_milo_gauss']} "
                       f"--dog {milo_dog_sizes(args['detect_milo_dog'])} "
                       f"--dog_std_multiplier {args['detect_milo_dog_std_multiplier']} "
                       f"--dog_diameter {args['detect_milo_dog_diameter']} "
                       f"--dog_boundary {args['detect_milo_dog_boundary']} "
                       f"{compress} "
                       f"{gpu} "
                       f"--segmentation_dir {args['detect_milo_segmentation_dir']} "
                       f"--use_dog {args['detect_milo_use_dog']} "
                       f"{offset}"
                       f"{min_distance}"
                       f"{max_distance}"
                       f"{use_vector_normal}"
                       f"{remove_segmentation}"
                       f"--boundary_factor {args['detect_milo_boundary_factor']} "
                       f"--interp_order {args['detect_milo_interp_order']} "
                       f"{iterative}"
                       f"{save_patches}"
                       f"{read_patches}"
                       f"{compilation}"
                       f"2>&1 | tee {os.path.join(train_folder, time_stamp + '_train.log')}")

            output_path = Path(os.getcwd() + "/exp/simsiam3d/test_sample")

    else:
        logger.info(f"Training MiLoPYP's exploration module")

        iterative = ""
        if args['detect_milo_use_iterative']:
            labels = ""
            if args.get('detect_milo_labels'):
                labels = zero_based_milo_labels(args['detect_milo_labels'])
            iterative = f"--patch_coordinates {args['detect_milo_patch_coordinates']} --labels \"{labels}\" "

            if args['detect_milo_exclude_labels']:
                iterative += "--exclude_labels "

        save_patches = "--save_patches " if args['detect_milo_save_patches'] else ""
        read_patches = f"--read_patches {args['detect_milo_read_patches']} " if 'detect_milo_read_patches' in args else ""

        if 'detect_milo_mode' in args and '2d' in args['detect_milo_mode']:
            command = (f"{NN_INIT_COMMANDS_3D} "
                       f"python -u {os.environ['PYP_DIR']}/external/cet_pick/cet_pick/simsiam_main.py simsiam2d3d "
                       f"--num_epochs {args['detect_milo_num_epochs']} "
                       f"--exp_id test_sample "
                       f"--bbox {args['detect_milo_bbox']} "
                       f"--dataset milopyp2d3d "
                       f"--arch simsiam2d3d_{args['detect_milo_backbone']}  "
                       f"--lr {args['detect_milo_lr']} "
                       f"--train_img_txt {train_images} "
                       f"--batch_size {args['detect_milo_batch_size']} "
                       f"--val_intervals {args['detect_milo_val_interval']} "
                       f"--save_all "
                       f"--gauss {args['detect_milo_gauss']} "
                       f"--dog {milo_dog_sizes(args['detect_milo_dog'])} "
                       f"--dog_std_multiplier {args['detect_milo_dog_std_multiplier']} "
                       f"--dog_diameter {args['detect_milo_dog_diameter']} "
                       f"--dog_boundary {args['detect_milo_dog_boundary']} "
                       f"{compress} "
                       f"{gpu} "
                       f"--boundary_factor {args['detect_milo_boundary_factor']} "
                       f"--interp_order {args['detect_milo_interp_order']} "
                       f"{iterative}"
                       f"{save_patches}"
                       f"{read_patches}"
                       f"{compilation}"
                       f"2>&1 | tee {os.path.join( train_folder, time_stamp + '_train.log')}")

            output_path = Path(os.getcwd() + "/exp/simsiam2d3d/test_sample")
        else:
            command = (f"{NN_INIT_COMMANDS_3D} "
                       f"python -u {os.environ['PYP_DIR']}/external/cet_pick/cet_pick/simsiam_main.py simsiam3d "
                       f"--num_epochs {args['detect_milo_num_epochs']} "
                       f"--exp_id test_sample "
                       f"--bbox {args['detect_milo_bbox']} "
                       f"--dataset milopyp3d "
                       f"--arch simsiam2d_{args['detect_milo_backbone']}  "
                       f"--lr {args['detect_milo_lr']} "
                       f"--train_img_txt {train_images} "
                       f"--batch_size {args['detect_milo_batch_size']} "
                       f"--val_intervals {args['detect_milo_val_interval']} "
                       f"--save_all "
                       f"--gauss {args['detect_milo_gauss']} "
                       f"--dog {milo_dog_sizes(args['detect_milo_dog'])} "
                       f"--dog_std_multiplier {args['detect_milo_dog_std_multiplier']} "
                       f"--dog_diameter {args['detect_milo_dog_diameter']} "
                       f"--dog_boundary {args['detect_milo_dog_boundary']} "
                       f"{compress} "
                       f"{gpu} "
                       f"--boundary_factor {args['detect_milo_boundary_factor']} "
                       f"--interp_order {args['detect_milo_interp_order']} "
                       f"{iterative}"
                       f"{save_patches}"
                       f"{read_patches}"
                       f"{compilation}"
                       f"2>&1 | tee {os.path.join(train_folder, time_stamp + '_train.log')}")

            output_path = Path(os.getcwd() + "/exp/simsiam3d/test_sample")

    local_run.stream_shell_command(command)
    # output, error = local_run.run_shell_command(command)
    # print(error)

    # check for failure if not output was produced
    if len(list(output_path.rglob('*.pth'))) == 0:
        logfile = os.path.join(train_folder, time_stamp + '_train.log')
        if os.path.exists(logfile):
            with open(logfile) as f:
                logger.error(f.read())
        raise Exception("Failed to run training module")

    # move trained models to project folder
    logger.info(f"Copying results to {output_folder}")
    for path in output_path.rglob('*.pth'):
        shutil.copy2( path, output_folder )
    for path in output_path.rglob('log.txt'):
        shutil.copy2( path, os.getcwd() )

    # copy saved patches to train folder
    for path in output_path.rglob('*.npz'):
        shutil.copy2( path, train_folder)

    # parse output
    with open("log.txt") as f:
        output = f.read()
    closs = [ line.split("cosine_loss")[1].split()[0] for line in output.split("\n") if len(line)]
    std = [ line.split("output_std")[1].split()[0] for line in output.split("\n") if len(line)]
    
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_style("dark")

    fig, ax = plt.subplots(nrows=2, ncols=1, figsize=[8, 6], sharex=True)

    epochs = np.arange(1,len(closs)+1)
    ax[0].set_title("Training loss")
    ax[0].plot(epochs,np.array(closs).astype('f'),".-",color="blue",label="Cosine loss")
    ax[0].set_ylabel("Cosine")
    ax[0].legend()
    ax[1].plot(epochs,np.array(std).astype('f'),".-",color="red",label="Variation in learned embedding")
    ax[1].set_ylabel("STD")
    ax[1].legend()
    plt.xlabel("Epoch")
    plt.savefig( os.path.join( train_folder, "milo_training.svgz"), bbox_inches="tight")
    plt.close()

def _render_3d_visualization(rec_file, train_folder, args, name, med_slice_index):

    import matplotlib.image

    output_montage = os.path.join(train_folder,name + '_3d_visualization_montage.webp')

    rec = np.load(rec_file)
    hm = np.load(rec_file.replace('_rec3d.npy','_hm3d_simsiam.npy'))

    dimensions = rec.shape

    weight = args.get('detect_milo_blend_ratio')

    for slice in range(int(rec.shape[0]//med_slice_index)):
        rec_slice = rec[slice * med_slice_index, :, :] / 255.0
        hm_slice = hm[slice, :, :, :]  / 255.0

        mask = (np.sum(hm_slice, axis=2) > 0)

        rec_hsv = rgb2hsv(rec_slice)
        hm_hsv = rgb2hsv(hm_slice)

        rec_hsv[mask, 0] = hm_hsv[mask, 0]
        rec_hsv[mask, 1] = hm_hsv[mask, 1]

        colored = hsv2rgb(rec_hsv)
        current_slice = (1 - weight) * rec_slice + weight * colored

        matplotlib.image.imsave(f'{name}_rec_slice_{slice:04d}.webp', current_slice[::-1,:])

     # sorting the webps and create a loop by appending a reverse list
    image_list = sorted(glob_name(name, "_rec_slice_????.webp"))
    
    shutil.copy2(image_list[len(image_list)//2], os.path.join(train_folder,name + '_3d_visualization.webp'))
 
    # generate a GIF using these pngs
    square_size = int(math.ceil(math.sqrt(len(image_list))))
    if max(dimensions[1:]) * square_size > 16383:
        rec_output = output_montage.replace(".webp",".png")
    else:
        rec_output = output_montage
    command = "/usr/bin/montage -resize {0}x{1} -geometry +0+0 -tile {2}x {3} {4}".format(
        dimensions[2], dimensions[1], square_size, " ".join(image_list), rec_output
    )
    local_run.run_shell_command(command)

    # clean up pngs and flipped tomogram
    [shutil.copy2(image,train_folder) for image in image_list]
    [os.remove(image) for image in image_list]

    return rec_output

def _generate_3d_plots(rec_file, train_folder, args, project_dir, coordinates, name=None ):

    import pandas as pd

    # rec_file is None when generation of tomogram visualizations is skipped:
    # coordinates are still sent to the website (and subvolumes extracted if required)
    skip_tomograms = rec_file is None

    if name is None:
        name = Path(rec_file).stem.replace('_rec3d','')

    med_slice_index = 2 if args.get("detect_milo_compress") else 1

    if not skip_tomograms:
        rec_output = _render_3d_visualization(rec_file, train_folder, args, name, med_slice_index)

    # TODO: send tilt-series to website (may not need to send the CTF data, try with and without)
    from pyp.inout.utils import pyp_edit_box_files as imod
    from pyp.detect import tomo as detect_tomo
    from pyp import merge
    os.makedirs( os.path.join(project_dir, "sva"), exist_ok=True)
    if skip_tomograms or os.path.exists(rec_output):
        # convert metadata to files
        pkl_file = f"{os.path.join(project_dir,'pkl',name)}.pkl"

        metadata_object = pyp_metadata.LocalMetadata(pkl_file, is_spr=False)
        metadata_object.data['global_ctf'].values[8] = metadata_object.data['global_ctf'].values[8] * 2 // med_slice_index
        metadata_object.meta2PYP(path=os.getcwd(),data_path=os.path.join(project_dir,"raw/"))
        os.remove(f'{name}_avgrot.txt')

        # process coordinates
        coordinates = coordinates[:,[0,2,1]]
        
        # calculate unbinned coordinates
        coordinates *= int(args.get("tomo_rec_binning"))
        
        # add radius (unbinned)
        unbinned_radius = args.get("tomo_spk_rad") / args.get("scope_pixel") / args.get("data_bin")
        binned_spike_radius = int(unbinned_radius / args.get("tomo_rec_binning"))
        coordinates = np.hstack( ( coordinates.copy(), unbinned_radius * np.ones((coordinates.shape[0],1)) ) )

        # pack all metadata and save into one pickle file
        pyp_coordinates = coordinates[:,[0,2,1,3]] / args.get("tomo_rec_binning")
        imod.coordinates_to_model_file( pyp_coordinates, f"{name}.spk", radius=binned_spike_radius)
        metadata_object.loadFiles()

        tltfile = name + ".tlt"
        tilt_angles = np.loadtxt(tltfile) if os.path.exists(tltfile) else metadata_object.data["tlt"].to_numpy()

        # determine excluded views from user input
        exclude_views = merge.do_exclude_views(name)

        tilt_options = merge.get_tilt_options(args,exclude_views)
        zfact = ""
        x, y = metadata_object.data['global_ctf'].to_numpy().astype('int')[6:8,0]
        binning = args.get("tomo_rec_binning")
        symlink_relative(os.path.join(project_dir, "mrc", name + ".rec"), name + ".rec")

        current_path = Path(os.getcwd())

        # if we need to extract particles
        from pyp.detect import tomo_subvolume_extract_is_required
        if tomo_subvolume_extract_is_required(args):
    
            with open("frame_list.txt", "r") as f:
                frame_list = f.read().split("\n")

            # transfer the raw data
            arguments = []
            for f in frame_list:
                arguments.append((str(project_dir) + "/raw/" + f, f))
            mpi.submit_function_to_workers(shutil.copy2, arguments)

            # calculate corrected frame averages
            dims = get_image_dimensions(frame_list[0])

            # generate single-file tilt-series from frame list
            from pyp import preprocess
            preprocess.regenerate_average_quick(
                name,
                args,
                dims,
                frame_list,
                make_square=False,
                project_dir=str(current_path),
            )

            if args["tomo_ali_format"]:
                squarex = math.ceil(x / 512.0) * 512
                squarey = math.ceil(y / 512.0) * 512
            else:
                squarex = x
                squarey = y

            square = max(squarex, squarey)
            aligned_tilts = [Path(frame).stem+".avg" for frame in frame_list]
            import pyp.inout.image as imageio
            imageio.tiltseries_to_squares(name, args, aligned_tilts, dims[2], square, binning=1)

            # regenerate aligned tilt-series
            from pyp.inout.image.core import generate_aligned_tiltseries
            generate_aligned_tiltseries(name, args, dims[0], dims[1])

            detect_tomo.extract_spk_direct(
                args, name, x, y, binning, zfact, tilt_angles, tilt_options, calculate_normals = True
            )

            # save results to sva/ folder in project directory
            shutil.copy2( name + "_vir0000.txt", os.path.join(project_dir, "sva",name+"_vir0000.txt"))
            [shutil.copy2(f, os.path.join(project_dir, "sva", f)) for f in glob_spike_files(name)]


        tilt_metadata = pd.read_pickle(pkl_file)
        tilt_metadata["web"]["spike_coordinates"] = coordinates
        save_tiltseries_to_website(name, tilt_metadata['web'])

        [ os.remove(f) for f in glob_name(name, '.*') ]

def generate_3d_plots(rec_file, train_folder, args, project_dir, coordinates, name=None):
    import tempfile
    from contextlib import chdir
    from pyp.detect import tomo_subvolume_extract_is_required

    if tomo_subvolume_extract_is_required(args):
        return _generate_3d_plots(rec_file, train_folder, args, project_dir, coordinates, name)

    if rec_file is not None:
        rec_file = os.path.abspath(rec_file)
    train_folder, project_dir = map(os.path.abspath, (train_folder, project_dir))

    with tempfile.TemporaryDirectory(prefix="milo_plot_", dir=os.getcwd()) as work:
        if os.path.isfile(".pyp_config.toml"):
            shutil.copy2(".pyp_config.toml", work)
        Path(work, "project_folder.txt").write_text(project_dir + "\n")
        with chdir(work):
            return _generate_3d_plots(rec_file, train_folder, args, project_dir, coordinates, name)

def miloeval(args):

    if args.get('detect_milo_bidirectional_extract'):
        raise ValueError("Bidirectional extraction is not supported by CET-Pick")

    _resolve_milo_auto_inputs(args, include_model=True)
    _check_milo_read_patches(args, "MiLoPYP (eval)")

    project_dir = os.getcwd()
    train_folder = os.path.join( os.getcwd(), "train" ) 
    rec_folder = os.path.join( os.getcwd(), "mrc" ) 
    imgs_file = os.path.join( project_params.primary_data_parent(args.get("data_parent")), "train", "train_images.txt" )

    # if training file doesn't exist, create one from the list of micrographs
    if not os.path.exists(imgs_file):
        micrographs = f"{args['data_set']}.micrographs"
        if not os.path.exists(micrographs):
            raise Exception('No micrographs file in ' + os.getcwd())
        else:
            imgs_file = os.path.join( os.getcwd(), "train",  "train_images.txt" )
            input_list = [line.strip() for line in open(micrographs)]

            with open(imgs_file, 'w') as f:
                f.write("image_name\trec_path\ttilt_path\tangle_path\n")
                for file in input_list:                    
                    # retrieve metadata from pkl file
                    pkl_file = os.path.join("pkl", file + ".pkl")

                    # unpack pkl file
                    metadata = pyp_metadata.LocalMetadata(pkl_file, is_spr=False)

                    # save into rawtlt file
                    tlt_file = pkl_file.replace("pkl/","train/").replace(".pkl",".rawtlt")
                    np.savetxt(tlt_file, metadata.data["tlt"].values, fmt="%.2f")
                    
                    # check tilt bin.ali file
                    if not os.path.exists(os.path.join("mrc", file + "_bin.ali")):
                        try:
                            binning = args["tomo_rec_binning"]
                            imod_binning_option = f"-shrink {binning}" if binning > 1 else ""
                            x, y, _ = get_image_dimensions(f'mrc/{file}.mrc')
                            size_x = round(x / binning)
                            size_x -= size_x % 2
                            size_y = round(y / binning)
                            size_y -= size_y % 2
                            comm = "{0}/bin/newstack -quiet -input mrc/{1}.mrc -output mrc/{1}_bin.ali -mode 2 -origin -linear {2} -size {3},{4}".format( get_imod_path(), file, imod_binning_option, size_x, size_y )
                            local_run.run_shell_command(comm)
                        except:
                            raise Exception("Can't find aligned tilt series images")

                    # use denoised or raw tomograms
                    if args.get("detect_milo_use_denoised") and os.path.exists(os.path.join(os.getcwd(),"mrc", file + "_den.rec")):
                        suffix = "_den"
                    else:
                        suffix = ""

                    f.write( file + "\t" + os.path.join( os.getcwd(), 'mrc', file + suffix + ".rec") + "\t" + os.path.join( os.getcwd(), 'mrc', file + "_bin.ali") + "\t" + os.path.join( os.getcwd(), 'train', file + ".rawtlt") + "\n" )                    

    if 'detect_milo_model' in args.keys() and os.path.exists( project_params.resolve_path(args['detect_milo_model']) ):
        # setup local scratch area
        scratch_train = os.path.join( os.environ["PYP_SCRATCH"], "eval" )
        os.makedirs(scratch_train)

        # make sure all output stays under the train folder
        os.chdir(scratch_train)

        # copy parameters file to scratch area
        shutil.copy2(os.path.join(project_dir, ".pyp_config.toml"), os.path.join(scratch_train, ".pyp_config.toml"))

        if args.get("detect_milo_compress"):
            compress = "--compress"
        else:
            compress = ""

        input_model = project_params.resolve_path(args['detect_milo_model'])

        if args.get('detect_milo_use_gpu'):
            # TODO: Support multiple GPUs
            gpu = f"--gpus {get_gpu_ids(parameters=args)}"
        else:
            gpu = "--gpus -1"

        compilation = get_compilation_flags('milo',args)

        if args.get('detect_milo_surface'):
            logger.info(f"Evaluating MiLoPYP's exploration module with surface constraint using {Path(project_params.resolve_path(args['detect_milo_model'])).name}")

            # accepts the segmentation block, its mrc/ folder, or auto (set upstream)
            args['detect_milo_segmentation_dir'] = project_params.resolve_segmentation_folder(args, 'detect_milo_segmentation_dir')
            logger.info(f"Using segmentations from {args['detect_milo_segmentation_dir']}")

            offset = f"--offset {args['detect_milo_offset']} " if args['detect_milo_use_dog'] != 1 else ""
            min_distance = f"--dog_min_distance {args['detect_milo_dog_min_distance']} " if args['detect_milo_use_dog'] != 0 else ""
            max_distance = f"--dog_max_distance {args['detect_milo_dog_max_distance']} " if args['detect_milo_use_dog'] != 0 else ""
            use_vector_normal = "--use_vector_normal " if args['detect_milo_use_vector_normal'] else ""
            remove_segmentation = "--remove_segmentation " if args['detect_milo_remove_segmentation'] else ""

            iterative = ""
            if args['detect_milo_use_iterative']:
                labels = ""
                if args.get('detect_milo_labels'):
                    labels = zero_based_milo_labels(args['detect_milo_labels'])
                iterative = f"--patch_coordinates {args['detect_milo_patch_coordinates']} --labels \"{labels}\" "

                if args['detect_milo_exclude_labels']:
                    iterative += "--exclude_labels "

            save_patches = "--save_patches " if args['detect_milo_save_patches'] else ""
            read_patches = f"--read_patches {args['detect_milo_read_patches']} " if 'detect_milo_read_patches' in args else ""

            if 'detect_milo_mode' in args and '2d' in args['detect_milo_mode']:
                command = (f"{NN_INIT_COMMANDS_3D} "
                           f"python -u {os.environ['PYP_DIR']}/external/cet_pick/cet_pick/simsiam_test_hm_2d3d.py simsiam2d3d "
                           f"--num_epochs {args['detect_milo_num_epochs']} "
                           f"--exp_id test_sample "
                           f"--bbox {args['detect_milo_bbox']} "
                           f"--dataset milopyp_surface2d3d "
                           f"--arch simsiam2d3d_{args['detect_milo_backbone']}  "
                           f"--test_img_txt {imgs_file} "
                           f"--load_model {input_model} "
                           f"--gauss {args['detect_milo_gauss']} "
                           f"--dog {milo_dog_sizes(args['detect_milo_dog'])} "
                           f"--dog_std_multiplier {args['detect_milo_dog_std_multiplier']} "
                           f"--dog_diameter {args['detect_milo_dog_diameter']} "
                           f"--dog_boundary {args['detect_milo_dog_boundary']} "
                           f"{compress} "
                           f"{gpu} "
                           f"--segmentation_dir {args['detect_milo_segmentation_dir']} "
                           f"--use_dog {args['detect_milo_use_dog']} "
                           f"{offset}"
                           f"{min_distance}"
                           f"{max_distance}"
                           f"{use_vector_normal}"
                           f"{remove_segmentation}"
                           f"--boundary_factor {args['detect_milo_boundary_factor']} "
                           f"--interp_order {args['detect_milo_interp_order']} "
                           f"{iterative}"
                           f"{save_patches}"
                           f"{read_patches}"
                           f"{compilation}"
                           f"2>&1 | tee {scratch_train + '_testing.log'}")

                output_file = Path(os.getcwd() + "/exp/simsiam2d3d/test_sample/all_output_info.npz")
            else:
                command = (f"{NN_INIT_COMMANDS_3D} "
                           f"python -u {os.environ['PYP_DIR']}/external/cet_pick/cet_pick/simsiam_test_hm_3d.py simsiam3d "
                           f"--num_epochs {args['detect_milo_num_epochs']} "
                           f"--exp_id test_sample "
                           f"--bbox {args['detect_milo_bbox']} "
                           f"--dataset milopyp_surface3d "
                           f"--arch simsiam2d_{args['detect_milo_backbone']}  "
                           f"--test_img_txt {imgs_file} "
                           f"--load_model {input_model} "
                           f"--gauss {args['detect_milo_gauss']} "
                           f"--dog {milo_dog_sizes(args['detect_milo_dog'])} "
                           f"--dog_std_multiplier {args['detect_milo_dog_std_multiplier']} "
                           f"--dog_diameter {args['detect_milo_dog_diameter']} "
                           f"--dog_boundary {args['detect_milo_dog_boundary']} "
                           f"{compress} "
                           f"{gpu} "
                           f"--segmentation_dir {args['detect_milo_segmentation_dir']} "
                           f"--use_dog {args['detect_milo_use_dog']} "
                           f"{offset}"
                           f"{min_distance}"
                           f"{max_distance}"
                           f"{use_vector_normal}"
                           f"{remove_segmentation}"
                           f"--boundary_factor {args['detect_milo_boundary_factor']} "
                           f"--interp_order {args['detect_milo_interp_order']} "
                           f"{iterative}"
                           f"{save_patches}"
                           f"{read_patches}"
                           f"{compilation}"
                           f"2>&1 | tee {scratch_train + '_testing.log'}")

                output_file = Path(os.getcwd() + "/exp/simsiam3d/test_sample/all_output_info.npz")

        else:
            logger.info(f"Evaluating MiLoPYP's exploration module using {Path(project_params.resolve_path(args['detect_milo_model'])).name}")

            iterative = ""
            if args['detect_milo_use_iterative']:
                labels = ""
                if args.get('detect_milo_labels'):
                    labels = zero_based_milo_labels(args['detect_milo_labels'])
                iterative = f"--patch_coordinates {args['detect_milo_patch_coordinates']} --labels \"{labels}\" "

                if args['detect_milo_exclude_labels']:
                    iterative += "--exclude_labels "

            save_patches = "--save_patches " if args['detect_milo_save_patches'] else ""
            read_patches = f"--read_patches {args['detect_milo_read_patches']} " if 'detect_milo_read_patches' in args else ""

            if 'detect_milo_mode' in args and '2d' in args['detect_milo_mode']:
                command = (f"{NN_INIT_COMMANDS_3D} "
                           f"python -u {os.environ['PYP_DIR']}/external/cet_pick/cet_pick/simsiam_test_hm_2d3d.py simsiam2d3d "
                           f"--num_epochs {args['detect_milo_num_epochs']} "
                           f"--exp_id test_sample "
                           f"--bbox {args['detect_milo_bbox']} "
                           f"--dataset milopyp2d3d "
                           f"--arch simsiam2d3d_{args['detect_milo_backbone']}  "
                           f"--test_img_txt {imgs_file} "
                           f"--load_model {input_model} "
                           f"--gauss {args['detect_milo_gauss']} "
                           f"--dog {milo_dog_sizes(args['detect_milo_dog'])} "
                           f"--dog_std_multiplier {args['detect_milo_dog_std_multiplier']} "
                           f"--dog_diameter {args['detect_milo_dog_diameter']} "
                           f"--dog_boundary {args['detect_milo_dog_boundary']} "
                           f"{compress} "
                           f"{gpu} "
                           f"--boundary_factor {args['detect_milo_boundary_factor']} "
                           f"--interp_order {args['detect_milo_interp_order']} "
                           f"{iterative}"
                           f"{save_patches}"
                           f"{read_patches}"
                           f"{compilation}"
                           f"2>&1 | tee {scratch_train + '_testing.log'}")

                output_file = Path(os.getcwd() + "/exp/simsiam2d3d/test_sample/all_output_info.npz")
            else:
                command = (f"{NN_INIT_COMMANDS_3D} "
                           f"python -u {os.environ['PYP_DIR']}/external/cet_pick/cet_pick/simsiam_test_hm_3d.py simsiam3d "
                           f"--num_epochs {args['detect_milo_num_epochs']} "
                           f"--exp_id test_sample "
                           f"--bbox {args['detect_milo_bbox']} "
                           f"--dataset milopyp3d "
                           f"--arch simsiam2d_{args['detect_milo_backbone']}  "
                           f"--test_img_txt {imgs_file} "
                           f"--load_model {input_model} "
                           f"--gauss {args['detect_milo_gauss']} "
                           f"--dog {milo_dog_sizes(args['detect_milo_dog'])} "
                           f"--dog_std_multiplier {args['detect_milo_dog_std_multiplier']} "
                           f"--dog_diameter {args['detect_milo_dog_diameter']} "
                           f"--dog_boundary {args['detect_milo_dog_boundary']} "
                           f"{compress} "
                           f"{gpu} "
                           f"--boundary_factor {args['detect_milo_boundary_factor']} "
                           f"--interp_order {args['detect_milo_interp_order']} "
                           f"{iterative}"
                           f"{save_patches}"
                           f"{read_patches}"
                           f"{compilation}"
                           f"2>&1 | tee {scratch_train + '_testing.log'}")

                output_file = Path(os.getcwd() + "/exp/simsiam3d/test_sample/all_output_info.npz")

        local_run.stream_shell_command(command)
        
        # check for failure if no output was produced
        if not os.path.isfile(output_file):
            raise Exception("Failed to run inference module")
        
        time_stamp = datetime.datetime.fromtimestamp(time.time()).strftime("%Y%m%d_%H%M%S")
        output_folder = os.path.join( os.getcwd(), "display", time_stamp )
        os.makedirs( output_folder )
        
        # generate 2D visualization plots
        use_2d = "--use_2d " if args['detect_milo_use_2d'] else ""
        calculate_metrics = "--calculate_metrics " if args['detect_milo_calculate_metrics'] else ""
        command = f"{NN_INIT_COMMANDS_3D} python -u {os.environ['PYP_DIR']}/external/cet_pick/cet_pick/plot_2d.py --input {output_file} --n_cluster {args['detect_milo_num_clusters']} --num_neighbor 40 --mode umap --path {output_folder} --min_dist_vis 1.3e-3 --imgs_per_label {args['detect_milo_imgs_per_label']} --z_thresh {args['detect_milo_z_thresh']} {use_2d}{calculate_metrics}2>&1 | tee {scratch_train +  '_plot2d.log'}"

        local_run.stream_shell_command(command)

        # copy results to project folder
        for file in [ 'interactive_info_parquet.gzip', "2d_visualization_labels.webp", "2d_visualization_out.webp", "2d_visualization_labels_matrix.webp" ]:
            source = os.path.join(output_folder, file)
            target = os.path.join( train_folder, file )
            if os.path.exists(target) or os.path.islink(target):
                os.remove(target)
            if os.path.exists(source):
                shutil.copy2(source,target)

        parquet_source = os.path.join(output_folder, "interactive_info_parquet.gzip")
        df = pd.read_parquet(parquet_source)

        n_cluster = int(args['detect_milo_num_clusters'])
        label_hist = df['label'].astype(int).value_counts().to_dict()
        count_line = ','.join(str(int(label_hist.get(i, 0))) for i in range(n_cluster))
        with open(os.path.join(train_folder, 'cluster_counts.txt'), 'w') as f:
            f.write(count_line + '\n')

        name_to_coordinates = {}
        scale_z = 2 if compress != "" else 1

        for name, group in df.groupby("name"):
            coords = np.array(group["coord"].tolist(), dtype=np.int32)
            name_to_coordinates[name] = np.column_stack([coords[:, 0], coords[:, 2] * scale_z, coords[:, 1]])
            
        # pack images and metadata into single file
        command = f"cd {output_folder}; tar cvfz {train_folder}/milopyp_interactive.tbz interactive_info_parquet.gzip imgs/"
        local_run.run_shell_command(command, log_level=logging.TRACE)

        mpi_args = []
        if args.get('detect_milo_skip_tomograms'):
            logger.info("Skipping generation of 3D tomogram visualizations")
            for name, coordinates in name_to_coordinates.items():
                mpi_args.append((None, train_folder, args, project_dir, coordinates, name))
        else:
            # generate 3D tomogram visualization plots
            color_file = os.path.join(output_folder,'all_colors.npy')
            command = f"{NN_INIT_COMMANDS_3D} python -u {os.environ['PYP_DIR']}/external/cet_pick/cet_pick/visualize_3dhm.py --input {output_file} --color {color_file} --dir_simsiam {Path(output_file).parent} --rec_dir {rec_folder} --visualization_sphere \"{args['detect_milo_visualization_sphere']}\" --image_txt {imgs_file} 2>&1 | tee {scratch_train + '_plot3d.log'}"
            local_run.stream_shell_command(command)

            rec_files = glob.glob(str(Path(output_file).parent / '*_rec3d.npy'))

            for rec_file in rec_files:
                name = Path(rec_file).stem.replace('_rec3d','')
                mpi_args.append((rec_file, train_folder, args, project_dir, name_to_coordinates[name]))

        from pyp.detect import tomo_subvolume_extract_is_required
        if tomo_subvolume_extract_is_required(args):
            # we can't parallelize here because the generate_3d_plots is in turn multithreaded 
            for args in mpi_args:
                generate_3d_plots(*args)
        else:
            mpi.submit_function_to_workers(generate_3d_plots, mpi_args)

        return name_to_coordinates

    else:
        raise Exception("Model to run MiLoPYP inference is missing")
