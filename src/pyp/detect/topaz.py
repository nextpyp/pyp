import datetime
import logging
import os
import shutil
import time
import numpy as np
from pathlib import Path

from pyp.system import local_run, project_params, utils, mpi
from pyp.detect import joint
from pyp.utils import cuda_info, symlink_force
from pyp.system.utils import get_gpu_ids
from pyp.system.logging import logger

def sprtrain(args):

    train_folder = os.path.join( os.getcwd(), "train" )
    # current_list.txt holds the micrographs list by now, not the particle list name
    train_name = joint.TRAIN_LIST_NAME
    train_coords = os.path.join( train_folder, train_name + "_coordinates.txt" )

    # generate binned versions of images
    files = np.loadtxt( os.path.join( "train", train_name + "_images.txt"), comments="image_name", dtype="str", ndmin=2)[:,0]
    binning = args["detect_topaz2d_bin"]

    number_of_labels = np.loadtxt( train_coords, dtype='str', comments="image_name", ndmin=2).shape[0]

    # setup local scratch area
    scratch_train = os.path.join( os.environ["PYP_SCRATCH"], "train" )
    os.makedirs(scratch_train)

    if binning > 1:

        logger.info(f"Binning coordinates ({number_of_labels} labels)")
        train_coords_bin = train_coords.replace(".txt", f"_bin{binning:02d}.txt")
        # substitute coordinate file with binned positions
        bin_next_coordinates(train_coords,train_coords_bin,binning)
        train_coords = train_coords_bin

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
    mpi.submit_function_to_workers(joint.bin_image, arguments, log_level=logging.NOTSET)
    joint.check_binned_images(arguments)

    time_stamp = datetime.datetime.fromtimestamp(time.time()).strftime("%Y%m%d_%H%M%S")
    output_folder = os.path.join( train_folder, time_stamp )
    os.makedirs( output_folder )

    # go to scratch directory
    os.chdir(scratch_train)

    """
    usage: train [-h] [--describe] [-d DEVICE] [--num-workers NUM_WORKERS]
                [-j NUM_THREADS] [--train-images TRAIN_IMAGES]
                [--train-targets TRAIN_TARGETS] [--test-images TEST_IMAGES]
                [--test-targets TEST_TARGETS]
                [--format {auto,coord,csv,star,box}] [--image-ext IMAGE_EXT]
                [-k K_FOLD] [--fold FOLD]
                [--cross-validation-seed CROSS_VALIDATION_SEED]
                [-n NUM_PARTICLES] [--pi PI] [-r RADIUS]
                [--method {PN,GE-KL,GE-binomial,PU}] [--slack SLACK]
                [--autoencoder AUTOENCODER] [--l2 L2]
                [--learning-rate LEARNING_RATE] [--natural]
                [--minibatch-size MINIBATCH_SIZE]
                [--minibatch-balance MINIBATCH_BALANCE] [--epoch-size EPOCH_SIZE]
                [--num-epochs NUM_EPOCHS] [--pretrained] [--no-pretrained]
                [-m MODEL] [--units UNITS] [--dropout DROPOUT] [--bn {on,off}]
                [--pooling POOLING] [--unit-scaling UNIT_SCALING] [--ngf NGF]
                [--save-prefix SAVE_PREFIX] [-o OUTPUT]
                [--test-batch-size TEST_BATCH_SIZE]
    """

    # topaz train boolean parameters
    pretrained = "--pretrained" if args["detect_topaz2d_pretrained"] else "--no-pretrained"
    batchnorm = "on" if args['detect_topaz2d_bn'] else "off"

    logger.info(f"Training topaz model")
    command = f"{utils.get_topaz_path()}/topaz train \
-n {args['detect_topaz2d_num_particles']} \
--num-workers={args['slurm_tasks']} \
--train-images '{scratch_train}' \
--train-targets '{train_coords}' \
{pretrained} \
--method {args['detect_topaz2d_train_method']} \
--num-epochs {args['detect_topaz2d_epochs']} \
--radius {args['detect_topaz2d_train_rad']} \
--slack {args['detect_topaz2d_train_slack']} \
--autoencoder {args['detect_topaz2d_train_autoencoder']} \
--l2 {args['detect_topaz2d_train_reg']} \
--learning-rate {args['detect_topaz2d_train_learn_rate']} \
--minibatch-size {args['detect_topaz2d_train_batchsize']} \
--minibatch-balance {args['detect_topaz2d_train_batchbalance']} \
--epoch-size {args['detect_topaz2d_train_epochsize']} \
--save-prefix=topaz_train \
-o model_training.txt 2>&1 | tee '{os.path.join(train_folder, time_stamp + '_topaz_train.log')}'"
# --model {args['detect_topaz2d_model']} \
# --units {args['detect_topaz2d_units']} \
# --dropout {args['detect_topaz2d_dropout']} \
# --bn {batchnorm} \
# --pooling {args['detect_topaz2d_pooling']} \
# --unit-scaling {args['detect_topaz2d_unit_scale']} \
# --ngf {args['detect_topaz2d_network_unit_scale']} \
    local_run.stream_shell_command(command)

    # check for failure if not output was produced
    if len(list(Path(os.getcwd()).rglob('*.sav'))) == 0:
        raise Exception("Failed to run training module")

    # move trained models to project folder
    logger.info(f"Copying results to {output_folder}")
    for path in Path(os.getcwd()).rglob('*.sav'):
        new_name = path.name.replace(".sav", ".training")
        shutil.copy2(path, Path(output_folder) / f"{new_name}")
    shutil.copy2("model_training.txt", output_folder)


def spreval(args,name):

    binning = args["detect_topaz2d_bin"]
    joint.bin_image(name + ".avg", name + "_bin.mrc", binning)

    coordinates_file = f"{name}_predicted_particles_all_upsampled.txt"

    if 'detect_topaz2d_ref' in args.keys() and os.path.isfile(project_params.resolve_path(args['detect_topaz2d_ref'])):
        logger.info(f"Evaluating using model: {Path(project_params.resolve_path(args['detect_topaz2d_ref'])).name}")
        model_arg = f"-m '{project_params.resolve_path(args['detect_topaz2d_ref'])}'"
    else:
        logger.info(f"Evaluating using pre-trained model")
        model_arg = f"--model {args['detect_topaz2d_pretrained_model']}"

    with open("project_folder.txt") as f:
        project_folder = f.read()

    if cuda_info.is_gpu_available():
        devices = 0
    else:
        devices = -1

    time_stamp = datetime.datetime.fromtimestamp(time.time()).strftime("%Y%m%d_%H%M%S")

    """
    usage: extract [-h] [-m MODEL] [-r RADIUS] [-t THRESHOLD] [-s DOWN_SCALE]
                [-x UP_SCALE] [--num-workers NUM_WORKERS] [-j NUM_THREADS]
                [--batch-size BATCH_SIZE]
                [--assignment-radius ASSIGNMENT_RADIUS]
                [--min-radius MIN_RADIUS] [--max-radius MAX_RADIUS]
                [--step-radius STEP_RADIUS] [--targets TARGETS]
                [--only-validate] [-d DEVICE] [-o OUTPUT] [--per-micrograph]
                [--suffix SUFFIX] [--format {coord,csv,star,json,box}]
                [paths ...]
    """

    command = f"{utils.get_topaz_path()}/topaz extract \
-r {args['detect_topaz2d_extract_rad']} \
{model_arg} \
--device {devices} \
--threshold {args['detect_topaz2d_extract_thres']} \
--assignment-radius {args['detect_topaz2d_extract_assign_rad']} \
--min-radius {args['detect_topaz2d_extract_min_rad']} \
--max-radius {args['detect_topaz2d_extract_max_rad']} \
--step-radius {args['detect_topaz2d_extract_step_rad']} \
-x {binning} \
-o '{coordinates_file}' \
'{Path().cwd() / f'{name}_bin.mrc'}' \
2>&1 | tee '{os.path.join(project_folder, 'log', time_stamp + '_topaz_extract.log')}'"

    local_run.stream_shell_command(command)

    # use this to save intermediate files generated by NN particle picking
    if args["detect_topaz2d_debug"]:
        logger.info("Now saving " + coordinates_file)
        logger.info("To " + os.path.join(project_folder, "train"))
        shutil.copy2( coordinates_file, os.path.join(project_folder, "train") )

    if not os.path.exists(coordinates_file):
        raise Exception("Failed to run inference module")

    with open(coordinates_file) as f:
        lines = len(f.readlines()) - 1

    if lines > 0:
        try:
            coordinates = np.loadtxt( coordinates_file, dtype=str, comments="image_name", ndmin=2)

            # display total number of positions
            logger.info(str(len(coordinates)) + " candidate positions")

            # threshold positions
            boxes = coordinates.copy()[:,1:].astype('f')
            coordinates = boxes[ boxes[:,-1] > args["detect_thre"] ]
            logger.info(str(len(coordinates)) + " positions with confidence greater than " + str(args["detect_thre"]))

            if len(coordinates) > 0:
                return coordinates[:,:2].astype('i')
            else:
                logger.warning("No particles found")
                return np.array([])
        except:
            logger.warning("No particles found.")
            return np.array([])
    else:
        logger.warning("No particles found")
        return np.array([])

def bin_next_coordinates(coordinates,coordinates_bin, binning):
    command = f"{utils.get_topaz_path()}/topaz convert -s {binning} -o '{coordinates_bin}' '{coordinates}'"
    local_run.stream_shell_command(command)

def topaz_tomo_denoise(name,parameters,raw_rec_location,working_path):
    """
    usage: denoise3d [-h] [-o OUTPUT] [--suffix SUFFIX] [-m MODEL]
                [-a EVEN_TRAIN_PATH] [-b ODD_TRAIN_PATH] [--N-train N_TRAIN]
                [--N-test N_TEST] [-c CROP]
                [--base-kernel-width BASE_KERNEL_WIDTH]
                [--optim {adam,adagrad,sgd}] [--lr LR] [--criteria {L1,L2}]
                [--momentum MOMENTUM] [--batch-size BATCH_SIZE]
                [--num-epochs NUM_EPOCHS] [-w WEIGHT_DECAY]
                [--save-interval SAVE_INTERVAL] [--save-prefix SAVE_PREFIX]
                [--num-workers NUM_WORKERS] [-j NUM_THREADS] [-g GAUSSIAN]
                [-s PATCH_SIZE] [-p PATCH_PADDING] [-d DEVICE]
                [volumes ...]
    """

    # compute device/s to use (default: -2, multi gpu), set to >= 0 for single gpu, set to -1 for cpu
    
    if cuda_info.is_gpu_available():
        gpus_requested = get_gpu_ids(parameters).split(",")
        if len(gpus_requested) > 1:
            devices = -2
        else:
            devices = 0
    else:
        devices = -1

    time_stamp = datetime.datetime.fromtimestamp(time.time()).strftime("%Y%m%d_%H%M%S")

    logger.info("Denoising tomogram using: Topaz")
    command = f"{utils.get_topaz_path()} topaz denoise3d \
{raw_rec_location / name}.rec \
--model {parameters['tomo_denoise_topaz_model']} \
--device {devices} \
--gaussian {parameters['tomo_denoise_topaz_gaussian']} \
--patch-size {parameters['tomo_denoise_topaz_patch_size']} \
--patch-padding {parameters['tomo_denoise_topaz_patch_padding']} \
--output {working_path} \
2>&1 | tee {time_stamp}_topaz_denoise3d.log"

    local_run.stream_shell_command(command)
    
    output = os.path.join( working_path, name + ".rec")
    assert os.path.exists(output), "Topaz denoise produced no output!"
    return output

def topaz_spr_denoise(name,parameters,raw_rec_location,working_path=None,training=False):
    """
    usage: denoise [-h] [-d DEVICE] [-o OUTPUT] [--suffix SUFFIX]
                [--format FORMAT_] [--normalize] [--stack]
                [--save-prefix SAVE_PREFIX] [-m MODEL [MODEL ...]]
                [-a DIR_A [DIR_A ...]] [-b DIR_B [DIR_B ...]] [--hdf HDF]
                [--preload] [--holdout HOLDOUT] [--lowpass LOWPASS]
                [--gaussian GAUSSIAN] [--inv-gaussian INV_GAUSSIAN]
                [--deconvolve] [--deconv-patch DECONV_PATCH]
                [--pixel-cutoff PIXEL_CUTOFF] [-s PATCH_SIZE]
                [-p PATCH_PADDING] [--method {noise2noise,masked}]
                [--arch {unet,unet-small,unet2,unet3,fcnet,fcnet2,affine}]
                [--optim {adam,adagrad,sgd}] [--lr LR] [--criteria {L0,L1,L2}]
                [-c CROP] [--batch-size BATCH_SIZE] [--num-epochs NUM_EPOCHS]
                [--num-workers NUM_WORKERS] [-j NUM_THREADS]
                [micrographs ...]

    `    -d, --device
        which device to use, set to -1 to force CPU (default: 0)

        -o, --output
        directory to save denoised micrographs

        --suffix
        add this suffix to each output file name. if no output directory is specified, denoised micrographs are written to the same location as the input with a default suffix of “.denoised” (default: none)

        --format
        output format for the images (default: mrc)

        --normalize
        normalize the micrographs

        --stack
        denoise a MRC stack rather than list of micorgraphs

        --save-prefix
        path prefix to save denoising model

        -m, --model
        use pretrained denoising model(s). can accept arguments for multiple models the outputs of which will be averaged. pretrained model options are: unet, unet-small, fcnn, affine. to use older unet version specify unet-v0.2.1 (default: unet)

        -a, --dir-a
        directory of training images part A

        -b, --dir-b
        directory of training images part B

        --hdf
        path to HDF5 file containing training image stack as an alternative to dirA/dirB

        --preload
        preload micrographs into RAM

        Default: False

        --holdout
        fraction of training micrograph pairs to holdout for validation (default: 0.1)

        Default: 0.1

        --lowpass
        lowpass filter micrographs by this amount (in pixels) before applying the denoising filter. uses a hard lowpass filter (i.e. sinc) (default: no lowpass filtering)

        Default: 1

        --gaussian
        Gaussian filter micrographs with this standard deviation (in pixels) before applying the denoising filter (default: 0)

        Default: 0

        --inv-gaussian
        Inverse Gaussian filter micrographs with this standard deviation (in pixels) before applying the denoising filter (default: 0)

        Default: 0

        --deconvolve
        apply optimal Gaussian deconvolution filter to each micrograph before denoising

        Default: False

        --deconv-patch
        apply spatial covariance correction to micrograph to this many patches (default: 1)

        Default: 1

        --pixel-cutoff
        set pixels >= this number of standard deviations away from the mean to the mean. only used when set > 0 (default: 0)

        Default: 0

        -s, --patch-size
        denoises micrographs in patches of this size. not used if < 1 (default: 1024)

        -p, --patch-padding
        padding around each patch to remove edge artifacts (default: 500)

        --method
        Possible choices: noise2noise, masked

        denoising training method (default: noise2noise)

        --arch
        Possible choices: unet, unet-small, unet2, unet3, fcnet, fcnet2, affine

        denoising model architecture (default: unet)

        --optim
        Possible choices: adam, adagrad, sgd

        optimizer (default: adagrad)

        --lr
        learning rate for the optimizer (default: 0.001)

        --criteria
        Possible choices: L0, L1, L2

        training criteria (default: L2)

        -c, --crop
        training crop size (default: 800)

        --batch-size
        training batch size (default: 4)

        --num-epochs
        number of training epochs (default: 100)

        --num-workers
        number of threads to use for loading data during training (default: 16)

        -j, --num-threads
        number of threads for pytorch, 0 uses pytorch defaults, <0 uses all cores (default: 0)
    """

    # compute device/s to use (default: -2, multi gpu), set to >= 0 for single gpu, set to -1 for cpu
    
    if cuda_info.is_gpu_available():
        gpus_requested = get_gpu_ids(parameters).split(",")
        if len(gpus_requested) > 1:
            devices = -2
        else:
            devices = 0
    else:
        devices = -1

    time_stamp = datetime.datetime.fromtimestamp(time.time()).strftime("%Y%m%d_%H%M%S")

    if training:

        os.makedirs(working_path, exist_ok=True)
        os.makedirs(os.path.join(working_path, "train_A"), exist_ok=True)
        os.makedirs(os.path.join(working_path, "train_B"), exist_ok=True)

        import glob
        half_micrographs = glob.glob(os.path.join(raw_rec_location, "mrc", f"*_half*.mrc"))
        assert len(half_micrographs) > 0, "Half micrographs are required for training Topaz denoising model!"

        for i in half_micrographs:
            symlink_force(i, os.path.join(working_path, "train_A", Path(i).name))
            half2 = i.replace("_half1","_half2")
            symlink_force(half2, os.path.join(working_path, "train_B", Path(i).name))

        os.chdir(working_path)

        logger.info("Training denoising model using: Topaz")
        command = f"{utils.get_topaz_path()} topaz denoise \
-a train_A \
-b train_B \
--save-prefix denoise_model \
--num-epochs {parameters['denoise2d_topaz_num_epochs']} \
--method {parameters['denoise2d_topaz_method']} \
--arch {parameters['denoise2d_topaz_arch']} \
--optim {parameters['denoise2d_topaz_optim']} \
--lr {parameters['denoise2d_topaz_lr']} \
--criteria {parameters['denoise2d_topaz_criteria']} \
--crop {parameters['denoise2d_topaz_crop']} \
--batch-size {parameters['denoise2d_topaz_batch_size']} \
--num-workers {parameters['slurm_tasks']} \
--holdout {parameters['denoise2d_topaz_holdout']} \
--save-interval {parameters['denoise2d_topaz_save_interval']} \
--device {devices} \
--num-threads {parameters['slurm_tasks']} \
--output {working_path} \
2>&1 | tee {time_stamp}_topaz_denoise_train.log"

    else:

        # create a copy of the micrograph to denoise
        shutil.copy2(os.path.join(raw_rec_location,name + ".avg"), os.path.join(raw_rec_location, name + "_den.mrc"))

        if parameters.get("denoise2d_topaz_use_pretrained_model"):
            model = parameters['denoise2d_topaz_model']
        else:
            model = parameters['denoise2d_topaz_trained_model']

        logger.info("Denoising micrograph using: Topaz")
        command = f"{utils.get_topaz_path()} topaz denoise \
{os.path.join(raw_rec_location, name + "_den.mrc")} \
--model {model} \
--device {devices} \
--gaussian {parameters['denoise2d_topaz_gaussian']} \
--patch-size {parameters['denoise2d_topaz_patch_size']} \
--patch-padding {parameters['denoise2d_topaz_patch_padding']} \
--num-threads {parameters['slurm_tasks']} \
--output {working_path} \
2>&1 | tee {time_stamp}_topaz_denoise_eval.log"

    output = []
    def obs(line):
        output.append(line)

    local_run.stream_shell_command(command, observer=obs)

    if training:
        assert len(list(Path(working_path).glob('*.sav'))) > 0, "Topaz denoise produced no output!"
        for f in Path(working_path).glob('*.sav'):
            shutil.copy2(f, os.path.join(raw_rec_location, "train"))

        # parse training output and plot the loss function
        # the command reports progress using the header row:
        # Epoch   Train Loss      Val Loss        Best Val Loss
        # followed by data rows of the form:
        # # [0/10]  1.22719 1.11552 1.11552
        epoch, train_loss, val_loss, best_val_loss = [], [], [], []
        header_found = False
        for line in output:
            if "Train Loss" in line and "Val Loss" in line:
                header_found = True
                continue
            if not header_found:
                continue
            fields = line.split()
            # drop the leading comment marker if present
            if fields and fields[0] == "#":
                fields = fields[1:]
            if len(fields) != 4:
                continue
            try:
                # epoch is reported as [current/total]
                current_epoch = int(fields[0].strip("[]").split("/")[0])
                values = [float(f) for f in fields[1:]]
            except ValueError:
                continue
            epoch.append(current_epoch)
            train_loss.append(values[0])
            val_loss.append(values[1])
            best_val_loss.append(values[2])

        if len(epoch) > 0:
            import matplotlib.pyplot as plt
            import seaborn as sns
            sns.set_style("dark")

            fig, ax = plt.subplots(nrows=1, ncols=1, figsize=[8, 6])

            ax.set_title("Topaz denoise training loss")
            ax.plot(epoch, train_loss, ".-", color="blue", label="Train Loss")
            ax.plot(epoch, val_loss, ".-", color="red", label="Val Loss")
            ax.plot(epoch, best_val_loss, ".-", color="green", label="Best Val Loss")
            ax.set_ylabel("Loss")
            ax.set_xlabel("Epoch")
            ax.legend()
            plt.savefig(os.path.join(raw_rec_location, "train", "training_loss.svgz"), bbox_inches="tight")
            plt.close()
    else:
        output = os.path.join( working_path, name + "_den.mrc")
        assert os.path.exists(output), "Topaz denoise produced no output!"
        return output