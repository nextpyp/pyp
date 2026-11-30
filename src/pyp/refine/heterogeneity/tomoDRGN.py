# tomodrgn
import logging
import os
import shutil
import glob
import random
import string
from pathlib import Path
from pyp.system import local_run, project_params, mpi
from pyp.system.logging import get_verbose_level
from pyp.refine.frealign import frealign
from pyp.inout.image import img2webp
from pyp.system.db_comm import save_drgnmap_to_website
from pyp.system.utils import get_imod_path

from pyp.system.logging import logger

def get_tomodrgn_path():
    tomodrgn_path = '/opt/pyp/external/tomodrgn'
    tomodrgn_env = f'{tomodrgn_path}/.pixi/envs/default'
    command_base = f"export LD_LIBRARY_PATH={tomodrgn_env}/lib:$LD_LIBRARY_PATH; export PYTHONPATH={tomodrgn_env}/lib/python3.10/site-packages:{tomodrgn_path}:$PYTHONPATH; export PATH={tomodrgn_env}/bin:$PATH; tomodrgn"
    return command_base


# tomoDRGN copy of a Particle Stack Extraction optimisation set, in input_data/
OPTIMISATION_SET = "tomodrgn_optimisation_set.star"


def is_optimisation_set(star):
    """True when `star` is a RELION 5 / WarpTools optimisation set."""
    from pyp.refine.relion import relion5

    return (
        relion5._star_scalar(star, ("_rlnTomoParticlesFile",)) is not None
        and relion5._star_scalar(star, ("_rlnTomoTomogramsFile",)) is not None
    )


def _add_optics_column(src, dest, column, value):
    """Copy a particles STAR, adding `column` with `value` to data_optics if it is missing."""
    out = []
    block = None
    cols = []
    collecting = False
    adding = False
    for line in Path(src).read_text().splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("data_"):
            block = stripped
            cols = []
            collecting = False
            adding = False
        elif block == "data_optics" and stripped == "loop_":
            collecting = True
        elif block == "data_optics" and collecting and stripped.startswith("_"):
            cols.append(stripped.split()[0])
        elif block == "data_optics":
            if collecting:
                # first line after the column names
                collecting = False
                adding = column not in cols
                if adding:
                    out.append(f"{column} #{len(cols) + 1}\n")
            if adding and stripped and not stripped.startswith("#"):
                line = stripped + f"\t{value}\n"
        out.append(line)
    Path(dest).write_text("".join(out))


def _star_table(path, block):
    """Rows (dicts) of the loop in `block` of a STAR file."""
    from pyp.refine.relion import relion5

    rows = list(relion5._iter_star_loop_rows(path, block))
    return rows


def _add_pixel_coordinates(src, dest, tomograms_star):
    """Copy a particles STAR, adding _rlnCoordinateX/Y/Z when only centered Angstroms exist.

    tomoDRGN reads particle positions as _rlnCoordinate* in pixels of the particle images
    (_rlnImagePixelSize), measured from the tomogram corner (_rlnTomoSize* times
    _rlnTomoTiltSeriesPixelSize); RELION 5 and pyp write _rlnCenteredCoordinate*Angst.
    """
    centered = [f"_rlnCenteredCoordinate{axis}Angst" for axis in "XYZ"]
    pixels = [f"_rlnCoordinate{axis}" for axis in "XYZ"]

    image_pixel = {
        row["_rlnOpticsGroup"]: float(row["_rlnImagePixelSize"])
        for row in _star_table(src, "data_optics")
        if "_rlnImagePixelSize" in row
    }
    half_size = {}
    for row in _star_table(tomograms_star, "data_global"):
        angpix = float(row["_rlnTomoTiltSeriesPixelSize"])
        half_size[row["_rlnTomoName"]] = [
            float(row[f"_rlnTomoSize{axis}"]) * angpix / 2.0 for axis in "XYZ"
        ]

    out = []
    block = None
    cols = []
    collecting = False
    adding = False
    for line in Path(src).read_text().splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("data_"):
            block = stripped
            cols = []
            collecting = False
            adding = False
        elif block == "data_particles" and stripped == "loop_":
            collecting = True
        elif block == "data_particles" and collecting and stripped.startswith("_"):
            cols.append(stripped.split()[0])
        elif block == "data_particles":
            if collecting:
                # first line after the column names
                collecting = False
                adding = not any(col in cols for col in pixels) and all(col in cols for col in centered)
                if adding:
                    out.extend(f"{col} #{len(cols) + 1 + i}\n" for i, col in enumerate(pixels))
            if adding and stripped and not stripped.startswith("#"):
                values = dict(zip(cols, stripped.split()))
                tomo = values["_rlnTomoName"]
                assert tomo in half_size, f"Tomogram {tomo} is not in {tomograms_star}"
                angpix = image_pixel[values["_rlnOpticsGroup"]]
                coords = [
                    (float(values[col]) + half) / angpix
                    for col, half in zip(centered, half_size[tomo])
                ]
                line = stripped + "".join(f"\t{coord:.6f}" for coord in coords) + "\n"
        out.append(line)
    Path(dest).write_text("".join(out))


def _optimisation_set_files(opt_set):
    """The particles and tomograms STAR files an optimisation set names."""
    from pyp.refine.relion import relion5

    opt_set = Path(opt_set).resolve()
    files = [
        relion5._resolve_optimisation_set_member(opt_set.parent, relion5._star_scalar(opt_set, (label,)))
        for label in ("_rlnTomoParticlesFile", "_rlnTomoTomogramsFile")
    ]
    for star in files:
        assert star is not None and Path(star).is_file(), f"{opt_set} names a STAR file that does not exist"
    return [Path(star) for star in files]


def relion5_particles_files(star):
    """The particles and tomograms STAR files of a RELION 5 input, or None for a per-tilt STAR.

    The input is an optimisation set, or the particles STAR of one: Particle Stack
    Extraction writes both into relion/, and users may pick either. A particles
    STAR takes its tomograms STAR from the optimisation set beside it.
    """
    from pyp.refine.relion import relion5

    star = Path(star).resolve()
    if is_optimisation_set(star):
        return _optimisation_set_files(star)
    if relion5._star_scalar(star, ("_rlnTomoSubTomosAre2DStacks",)) is None:
        return None
    for opt_set in sorted(star.parent.glob("*optimisation_set.star")):
        if is_optimisation_set(opt_set):
            return [star, _optimisation_set_files(opt_set)[1]]
    tomograms = sorted(star.parent.glob("*_tomograms.star"))
    assert tomograms, f"Cannot find the tomograms STAR file of {star}. Re-run Particle Stack Extraction."
    return [star, tomograms[-1]]


def _visible_frames_mask(value):
    """[0,1,1,...] from _rlnTomoVisibleFrames as a list of bools (empty if absent)."""
    fields = (value or "").strip().strip("[]").split(",")
    return [field.strip() not in ("", "0") for field in fields if field.strip() != ""]


def _mrc_needs_float32(path):
    """True for an MRC file whose data is not float32 (mode 2), e.g. Warp's float16 (mode 12)."""
    with open(path, "rb") as handle:
        header = handle.read(1024)
    if len(header) < 1024:
        return False
    import struct

    modes = {struct.unpack(order, header[12:16])[0] for order in ("<i", ">i")}
    known = modes & {0, 1, 2, 3, 4, 6, 12}
    return bool(known) and 2 not in known


def _stage_full_tilt_stack(source, dest, mask):
    """Copy a particle stack as float32, padded with zero sections at the hidden tilts.

    tomoDRGN's model is float32 and reads every stack of a set with one type, so other
    modes (Warp's float16) are converted. A float32 stack that already has one section
    per tilt, or a particle without a visibility mask, is copied unchanged.
    """
    full = not mask or all(mask)
    if full and not _mrc_needs_float32(source):
        shutil.copyfile(source, dest)
        return

    import mrcfile
    import numpy as np

    with mrcfile.mmap(str(source), mode="r", permissive=True) as src:
        data = src.data if src.data.ndim == 3 else src.data[np.newaxis, ...]
        voxel_size = src.voxel_size.copy()
        if full or data.shape[0] == len(mask):
            padded = np.asarray(data, dtype=np.float32)
        else:
            visible = int(sum(mask))
            assert data.shape[0] == visible, (
                f"{source} has {data.shape[0]} sections but {visible} visible tilts "
                f"of {len(mask)}. Re-run Particle Stack Extraction."
            )
            padded = np.zeros((len(mask),) + tuple(data.shape[1:]), dtype=np.float32)
            padded[np.flatnonzero(mask)] = data
    with mrcfile.new(str(dest), overwrite=True) as out:
        out.set_data(padded)
        out.set_image_stack()
        out.voxel_size = voxel_size


def stage_optimisation_set(particles_star, tomograms_star, input_dir):
    """Write a tomoDRGN copy of a Particle Stack Extraction optimisation set.

    tomoDRGN reads one 2D stack file per particle, named without `N@`. Native
    extraction names each particle `start@stacks/{series}_stack.mrcs` and also
    splits those ranges into `particle_stacks/`; Warp export already writes one
    file per particle. The particle files are copied to local scratch and the
    STAR ImageNames point at those copies.
    """
    from pyp.refine.relion import relion5

    relion_dir = Path(particles_star).parent
    input_dir = Path(input_dir)
    particles_dir = input_dir / "particles"
    particles_dir.mkdir(parents=True, exist_ok=True)

    image_map = {}
    sources = {}
    masks = {}
    for row in relion5._iter_star_loop_rows(particles_star, "data_particles"):
        image = row.get("_rlnImageName") or ""
        if not image or image in image_map:
            continue
        match = relion5._SECTION_RANGE_IMAGE.match(image)
        name = relion5._section_range_stack_name(match.group(2), match.group(1)) if match else image
        candidates = [Path(name)] if Path(name).is_absolute() else [relion_dir / name, relion_dir.parent / name]
        source = next((path for path in candidates if path.is_file()), None)
        assert source is not None, f"Cannot find particle stack {name} for {image}. Re-run Particle Stack Extraction."
        staged = sources.setdefault(source.name, source)
        assert staged == source, f"Two particle stacks are named {source.name}"
        image_map[image] = f"particles/{source.name}"
        masks[source.name] = _visible_frames_mask(row.get("_rlnTomoVisibleFrames"))
    assert image_map, f"No particles in {particles_star}"

    # pyp's particle stacks hold only the visible tilts (RELION 5), but tomoDRGN reads
    # section i for tilt i: stage each stack with one section per tilt
    logger.info(f"Staging {len(sources):,} particle stack(s) to local scratch")
    for name, source in sorted(sources.items()):
        _stage_full_tilt_stack(source, particles_dir / name, masks[name])

    # native extraction writes no _rlnCtfDataAreCtfPremultiplied; its images are not premultiplied
    renamed = input_dir / "particles.renamed.star"
    relion5._rewrite_star_image_names(particles_star, renamed, image_map)
    with_optics = input_dir / "particles.optics.star"
    _add_optics_column(renamed, with_optics, "_rlnCtfDataAreCtfPremultiplied", 0)
    renamed.unlink()
    _add_pixel_coordinates(with_optics, input_dir / "particles.star", tomograms_star)
    with_optics.unlink()
    shutil.copy2(tomograms_star, input_dir / "tomograms.star")

    staged_set = input_dir / OPTIMISATION_SET
    staged_set.write_text(
        "\ndata_\n\n"
        "_rlnTomoParticlesFile   particles.star\n"
        "_rlnTomoTomogramsFile   tomograms.star\n"
    )
    return staged_set


def stage_input(parameters, input_star, input_dir, name, link_stacks=False):
    """Put tomoDRGN's particles in input_dir: an optimisation set (from one or from its particles STAR), or the older per-tilt STAR and stacks."""
    input_dir = Path(input_dir)
    input_dir.mkdir(parents=True, exist_ok=True)
    relion5_files = relion5_particles_files(input_star)
    if relion5_files is not None:
        return stage_optimisation_set(*relion5_files, input_dir)

    shutil.copy2(input_star, input_dir / f"{name}_particles.star")
    input_path = os.path.join(
        project_params.primary_data_parent(parameters["data_parent"]), "relion", "stacks",
    )
    particles_stacks = glob.glob(os.path.join(input_path, "*_stack.mrcs"))
    tasks = []
    for stack in particles_stacks:
        command = f"cp {stack} {input_dir}/"
        if link_stacks:
            command += f"; ln -s {input_dir}/{Path(stack).name} {os.getcwd()}"
        tasks.append(command)
    logger.info(f"Copying {len(particles_stacks):,} particle stack(s) to local scratch:")
    mpi.submit_jobs_to_workers(tasks)
    return input_dir / f"{name}_particles.star"


def particles_input(input_dir, name):
    """The STAR file tomoDRGN reads from input_dir, and its --source-software."""
    staged_set = Path(input_dir) / OPTIMISATION_SET
    if staged_set.is_file():
        return str(staged_set), "relion"
    return os.path.join(input_dir, name + "_particles.star"), "nextpyp"


def uninvert_option(parameters, key, input_dir):
    """--uninvert-data, or nothing.

    The option means the stacks have dark protein and tomoDRGN must invert them.
    Optimisation-set stacks already have white protein (RELION's convention), so
    the flag flips for them.
    """
    invert = bool(parameters[key])
    if (Path(input_dir) / OPTIMISATION_SET).is_file():
        invert = not invert
    return "" if invert else " --uninvert-data"


def tomodrgn_preprocess(alignment_star, particle_stack_list, output, boxsize, downsample_size):
    """prepare tomodrgn metadata and downsample particles for traning"""

    assert os.path.exists(alignment_star), "The input star dose not exist"

    # tomodrgn pose pkl
    command = f"{get_tomodrgn_path()} parse_pose_star {alignment_star} -o {output}_poses.pkl -D {boxsize}"
    local_run.run_shell_command(command)

    # ctf metadata pkl
    command = f"{get_tomodrgn_path()} parse_ctf_star {alignment_star} -o {output}_ctf.pkl"
    local_run.run_shell_command(command)

    if boxsize > downsample_size:
        logger.info(f"Downsampling particles size to {downsample_size}")
        # downsample particles 
        tasks = []
        for stack in particle_stack_list:
            
            command = f"{get_tomodrgn_path()} downsample {stack} -D {downsample_size} -o {stack.replace('.mrcs', '')}_{downsample_size}.mrcs"
            tasks.append(command)
        
        mpi.submit_jobs_to_workers(tasks)

        # edit the input alignment star to replace the new mrcs
        command = f"sed 's/.mrcs/_{downsample_size}.mrcs/g' {alignment_star} > {alignment_star.replace('.star', '_downsample.star')}"
        local_run.run_shell_command(command)

        downsampled = True
    else:
        downsampled = False
        logger.warning("Downsampled size is actually larger than the original box size, skip.")

    return downsampled

def tomodrgn_train(parameters, input_dir, name, output):
    """Train a VAE for heterogeneous reconstruction with known pose"""

    particles, source_software = particles_input(input_dir, name)
    
    # pose_input = name + "_pose.pkl"

    # ctf_input = name + "_ctf.pkl"

    options = f"--checkpoint {parameters['tomodrgn_vae_train_checkpoint']} --log-interval {parameters['tomodrgn_vae_train_log_interval']} --num-workers 0"
    
        # --max-threads {parameters['slurm_tasks']}

    if parameters.get("tomodrgn_vae_train_weight") and os.path.exists(parameters["tomodrgn_vae_train_weight"]):
        options += f" --load {parameters['tomodrgn_vae_train_weight']}"

    if parameters.get("tomodrgn_vae_train_seed"):
        options += f" --seed {parameters['tomodrgn_vae_train_seed']}"
    
    if parameters.get("tomodrgn_vae_train_data_ind") and os.path.exists(parameters["tomodrgn_vae_train_data_ind"]):
        options += f" --ind {parameters['tomodrgn_vae_train_data_ind']}"

    options += uninvert_option(parameters, "tomodrgn_vae_train_data_invert", input_dir)

    if not parameters["tomodrgn_vae_train_data_windowing"]:
        options += " --no-window"
    else:
        options += f" --window-r {parameters['tomodrgn_vae_train_data_window_r']} --window-r-outer {parameters['tomodrgn_vae_train_data_window_r_outer']}"
    
    if parameters.get("tomodrgn_vae_train_data_dir"):
        data_dir = project_params.resolve_path(parameters["tomodrgn_vae_train_data_dir"])
        assert os.path.isdir(data_dir), "The data input directory dose not exist"
        options += f" --datadir {data_dir}"

    if parameters["tomodrgn_vae_train_data_lazy"]:
        options += " --lazy"

    if get_verbose_level(parameters) < logging.INFO:
        options += " -v"

    if False:
        options += " --preprocessed"
    
    training_parameters = f"-n {parameters['tomodrgn_vae_train_epochs']} -b {parameters['tomodrgn_vae_train_batch']} --wd {parameters['tomodrgn_vae_train_wd']} --lr {parameters['tomodrgn_vae_train_lr']} --enc-layers-A {parameters['tomodrgn_vae_train_enc_lya']} --enc-dim-A {parameters['tomodrgn_vae_train_enc_dima']} --out-dim-A {parameters['tomodrgn_vae_train_out_dima']} --enc-layers-B {parameters['tomodrgn_vae_train_enc_lyb']} --enc-dim-B {parameters['tomodrgn_vae_train_enc_dimb']} --dec-layers {parameters['tomodrgn_vae_train_dec_hl']} --dec-dim {parameters['tomodrgn_vae_train_dec_dim']} --pe-type {parameters['tomodrgn_vae_train_pe_type']} --pooling-function {parameters['tomodrgn_vae_train_pool']} --activation {parameters['tomodrgn_vae_train_activation']} --num-seeds {parameters['tomodrgn_vae_train_num_seeds']} --num-heads {parameters['tomodrgn_vae_train_num_heads']} --l-extent {parameters['tomodrgn_vae_train_l_ext']}"

    if parameters["tomodrgn_vae_train_layer_norm"]:
        training_parameters += " --layer-norm"

    if parameters.get('tomodrgn_vae_train_enc_mask'):
        training_parameters += f" --enc-mask {parameters['tomodrgn_vae_train_enc_mask']}"
    
    if False and "gaussian" in parameters['tomodrgn_vae_train_pe_type']:
        training_parameters += f" --feat_sigma {parameters['tomodrgn_vae_train_feat_sigma']}"

    if parameters.get('tomodrgn_vae_train_pe_dim'):
        training_parameters += f" --pe-dim {parameters['tomodrgn_vae_train_pe_dim']}"

    if parameters.get('tomodrgn_vae_train_beta'):
        training_parameters += f" --beta {parameters['tomodrgn_vae_train_beta']}"
    if parameters.get('tomodrgn_vae_train_beta_control'):
        training_parameters += f" --beta-control {parameters['tomodrgn_vae_train_beta_control']}"    

    if not "none" in parameters['tomodrgn_vae_train_data_norm']:
        training_parameters += f" --norm {parameters['tomodrgn_vae_train_data_norm']}"
    if not parameters['tomodrgn_vae_train_amp']:
        training_parameters += " --no-amp"
    
    tomo = ""
    if parameters["tomodrgn_vae_train_tilt_weight"]:
        tomo += " --recon-tilt-weight"
    elif parameters["tomodrgn_vae_train_dose_weight"]:
        tomo += " --recon-dose-weight"
    else:
        pass 
    tomo += f" --sort-ptcl-imgs {parameters['tomodrgn_vae_train_sort_ptcl_imgs']}"

    if parameters["tomodrgn_vae_train_dose_mask"]:
        tomo += " --l-dose-mask"

    if parameters["tomodrgn_vae_train_dose"] > 0:
        tomo += f" --dose-override {parameters['tomodrgn_vae_train_dose']}"

    if parameters["tomodrgn_vae_train_use_ptl"] > 0:
        tomo += f" --use-first-nptcls {parameters['tomodrgn_vae_train_use_ptl']}"
    
    if parameters["tomodrgn_vae_train_sequential_order"]:
        tomo += " --sequential-tilt-sampling"
    
    if parameters["tomodrgn_vae_train_use_firstn"] > 0:
        tomo += f" --use-first-ntilts {parameters['tomodrgn_vae_train_use_firstn']}"

    # TODO: multigpu option
    
    workers = ""
    if parameters["tomodrgn_vae_train_num_workers"] > 0:
        workers += f" --num-workers {parameters['tomodrgn_vae_train_num_workers']}"
    else:
        workers += f" --num-workers {parameters['slurm_tasks']}"

    if parameters["tomodrgn_vae_train_prefetch_factor"] > 0:
        workers += f" --prefetch-factor {parameters['tomodrgn_vae_train_prefetch_factor']}"

    if parameters["tomodrgn_vae_train_pst_wkrs"]:
        workers += " --persistent-workers"
    
    if parameters["tomodrgn_vae_train_pin_mem"]:
        workers += " --pin-memory"

    # --ctf {ctf_input} --pose {pose_input}

    command = f"{get_tomodrgn_path()} train_vae {particles} --datadir {input_dir} --source-software {source_software} --zdim {parameters['tomodrgn_vae_train_zdim']} -o {output} {options} {training_parameters} {tomo} {workers} --plot-format svgz"

    stream_output = []
    def obs(line):
        stream_output.append(line)
        if '# =====> Epoch:' in line:
            epoch = int(line.split('# =====> Epoch:')[-1].split('Average gen loss')[0])
            # TODO: do something useful here one day

    local_run.stream_shell_command(command, observer=obs)

def tomodrgn_analyze(parameters,input_dir, output):
    """tomodrgn analyze""" 
    """usage: tomodrgn analyze [-h] [--device DEVICE] [-o OUTDIR] [--skip-vol] [--skip-umap] [--Apix APIX] [--flip] [--invert] -d DOWNSAMPLE] [--pc PC] [--ksample KSAMPLE] [--vol-start-index VOL_START_INDEX workdir epoch

    Visualize latent space and generate volumes

    positional arguments:
    workdir               Directory with tomodrgn results
    epoch                 Epoch number N to analyze (0-based indexing, corresponding to z.N.pkl, weights.N.pkl)

    options:
        --device DEVICE       Optionally specify CUDA device
        -o OUTDIR, --outdir OUTDIR
                    Output directory for analysis results (default: [workdir]/analyze.[epoch])
        --skip-vol            Skip generation of volumes
        --skip-umap           Skip running UMAP

        Extra arguments for volume generation:
        --Apix APIX           Pixel size to add to .mrc header (default: 1 A/pix)
        --flip                Flip handedness of output volumes
        --invert              Invert contrast of output volumes
        -d DOWNSAMPLE, --downsample DOWNSAMPLE
                    Downsample volumes to this box size (pixels)
        --pc PC               Number of principal component traversals to generate (default: 2)
        --ksample KSAMPLE     Number of kmeans samples to generate (default: 20)
        --vol-start-index VOL_START_INDEX
                    Default value of start index for volume generation (default: 0)
    """


    options = ''

    if parameters['tomodrgn_analyze_skipv']:
        options += " --skip-vol"
    if parameters['tomodrgn_analyze_skipumap']:
        options += f" --skip-umap"
    
    options += f" --ksample {parameters['tomodrgn_analyze_ksample']}"
    
    if parameters['tomodrgn_analyze_flip']:
        options += " --flip"
    if parameters['tomodrgn_analyze_invert']:
        options += " --invert"
    if parameters['tomodrgn_analyze_lowpass']:
        options += f" --lowpass {parameters['tomodrgn_analyze_lowpass']}"
    
    options += f" --pc {parameters['tomodrgn_analyze_pc']}"
    if parameters["tomodrgn_analyze_pc_ondata"]:
        options += " --pc-ondata"

    if parameters.get('tomodrgn_analyze_downsample'):
        options += f" --downsample {parameters['tomodrgn_analyze_downsample']}"
    
    original_pixelsize = parameters['scope_pixel'] * parameters["data_bin"] * parameters["extract_bin"]

    if parameters.get('tomodrgn_analyze_downsample'):
        output_pixel = original_pixelsize * (parameters["extract_box"] / parameters["tomodrgn_analyze_downsample"])
    else:
        output_pixel = original_pixelsize

    if parameters['tomodrgn_analyze_epoch'] == 0 or parameters['tomodrgn_analyze_epoch'] >= parameters['tomodrgn_vae_train_epochs']:
        parameters['tomodrgn_analyze_epoch'] = parameters['tomodrgn_vae_train_epochs'] - 1

    command = f"{get_tomodrgn_path()} analyze {input_dir} --epoch {parameters['tomodrgn_analyze_epoch']} -o {output} --pc {parameters['tomodrgn_analyze_pc']} {options} --plot-format svgz"

    local_run.stream_shell_command(command)

    # generate webp thumbnails
    arguments = []

    radius = _map_thumbnail_radius(parameters)

    for pc in range(parameters['tomodrgn_analyze_pc']):
      for file in glob.glob(os.path.join(output,f"pc{pc+1}", "*.mrc")):
        arguments.append((file, radius, file.replace(Path(file).suffix,".webp")))
    
    for file in glob.glob( os.path.join(output,f"kmeans{parameters['tomodrgn_analyze_ksample']}","*.mrc")):
        arguments.append((file, radius, file.replace(Path(file).suffix,'.webp')))
    mpi.submit_function_to_workers(generate_map_thumbnail, arguments=arguments)


# TODO - only run training tasks
def run_tomodrgn_train(project_dir, parameters):

    # scratch space
    working_path = Path(os.environ["PYP_SCRATCH"]) / "tomodrgn"

    logger.info(f"Using temporary folder {working_path}")

    working_path.mkdir(parents=True, exist_ok=True)
    os.chdir(working_path)

    name = parameters['data_set']

    input_star = Path(project_params.resolve_path(parameters["tomodrgn_vae_train_input_star"]))
    assert input_star.exists(), "Can not find input star file, run Particle Stack Extraction first."

    # this is the input star and particles stacks folder
    stage_input(parameters, input_star, working_path / "input_data", name)

    train_folder = Path(project_dir) / "train"
    train_folder.mkdir(parents=True, exist_ok=True)

    # train
    if parameters['micromon_block'] == "tomodrgn_rec":

        if parameters['tomodrgn_rec_mode'] == "backproject_voxel":

            backproject_voxel(parameters, "input_data", name, train_folder / f"{name}.mrc")
            
        elif parameters['tomodrgn_rec_mode'] == "train_nn":

            train_nn(parameters, "input_data", name, train_folder)
            
            # convergence
            logger.info("Running tomoDRGN convergence_nn")

            convergence_nn(parameters, train_folder)
            logger.info(f"convergence_nn finished successfully, results saved to {train_folder}")

    elif parameters['micromon_block'] == "tomo-drgn-train":

        tomodrgn_train(parameters, "input_data", name, train_folder)

        if (train_folder / "weights.pkl").exists() and (train_folder / "z.train.pkl").exists():
            logger.info(f"Training finished successfully, results saved to {train_folder}")

            # create link to the weights of the last epoch, if needed
            weights = train_folder / f"weights.{parameters['tomodrgn_vae_train_epochs']-1}.pkl"
            if not weights.exists():
                current_dir = os.getcwd()
                os.chdir(train_folder)
                os.symlink( "weights.pkl", f"weights.{parameters['tomodrgn_vae_train_epochs']-1}.pkl")
                os.symlink( "z.train.pkl", f"z.{parameters['tomodrgn_vae_train_epochs']-1}.train.pkl")
                os.chdir(current_dir)

            shutil.copytree(train_folder, (working_path / "train_output"), symlinks=True, dirs_exist_ok=True)
        else:
            raise Exception("Training did not finish successfully")

        # convergence

        convergence_folder = Path(project_dir) / "train" / "convergence"
        convergence_folder.mkdir(parents=True, exist_ok=True)

        logger.info("Running tomoDRGN convergence_vae")
        convergence_vae(parameters, train_folder, convergence_folder)
        
        # produce graphical outputs
        arguments = []
        
        radius = _map_thumbnail_radius(parameters)

        for folder in glob.glob(str(convergence_folder / "vols.*")):
            for file in glob.glob(str(Path(folder) / "*.mrc")):
                arguments.append((file, radius, os.path.join(folder, Path(file).stem + ".webp")))
        mpi.submit_function_to_workers(generate_map_thumbnail, arguments=arguments)
        
        for folder in glob.glob(str(convergence_folder / "vols.*")):
            epoch = int(folder.split(".")[-1])
            save_drgnmap_to_website(epoch)
        logger.info(f"convergence_vae finished successfully, results saved to {convergence_folder}")

def _map_thumbnail_radius(parameters):
    """Particle radius in map pixels for the thumbnails; 0 (the whole box) when unknown.

    Tomography blocks set the radius under picking, not as particle_rad.
    """
    try:
        radius = float(parameters.get("particle_rad") or 0)
        if radius <= 0:
            return 0
        return (
            radius
            / float(parameters.get("extract_bin") or 1)
            / float(parameters.get("data_bin") or 1)
            / float(parameters["scope_pixel"])
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return 0


def generate_map_thumbnail( map, radius, output, pixel_size=0):
    output_png = os.path.join( os.environ['PYP_SCRATCH'], f"{Path(map).parents[0]}_{Path(map).stem}_map.png" )
    frealign.build_map_montage( map, radius, output_png )
    img2webp(output_png,output,"-resize 1024x")
    os.remove(output_png)
    if pixel_size > 0:
        # set specified pixel size in mrc header
        command = "{0}/bin/alterheader -o 0,0,0 -del {1},{1},{1} {2}".format(get_imod_path(), "%.2f" % pixel_size, map)
        [ output, error ] = local_run.run_shell_command(command)

# TODO - only run evaluation tasks
def run_tomodrgn_eval(project_dir, parameters,analyze_volumes=False):

    # scratch space
    working_path = Path(os.environ["PYP_SCRATCH"]) / "tomodrgn"

    logger.info(f"Using temporary folder {working_path}")

    working_path.mkdir(parents=True, exist_ok=True)
    os.chdir(working_path)

    parent_parameters = project_params.load_pyp_parameters(project_params.primary_data_parent(parameters["data_parent"]))
    name = parameters['data_set']

    input_star = Path(project_params.resolve_path(parameters["tomodrgn_vae_train_input_star"]))
    assert input_star.exists(), f"Can not find input star file {input_star}"

    # the same input_data layout the training job read; its stacks come from the training job's parent
    stage_input(parent_parameters, input_star, working_path / "input_data", name, link_stacks=True)

    (working_path / "train_output").mkdir(parents=True, exist_ok=True)
    
    preprocessed = project_params.glob_in_data_parents(parameters["data_parent"], "train/*_preprocessed.star")[0]
    
    with open(os.path.join(project_params.primary_data_parent(parameters["data_parent"]), "train","run.log")) as f:
        run_log = f.readlines()
    for line in run_log:
        if "Loading dataset from" in line:
            old_working_path = Path(line.split()[-1]).parents[1]
            break
    (old_working_path / "train_output").mkdir(parents=True, exist_ok=True)
    shutil.copy2(preprocessed, old_working_path / "train_output")
    os.symlink(working_path/"input_data", old_working_path/"input_data")

    drgn_path = Path(os.path.join(project_params.primary_data_parent(parameters["data_parent"]), "train"))

    # analyze
    saved_folder = Path(project_dir) / "train"
    if not analyze_volumes:
        tomodrgn_analyze(parameters, drgn_path, saved_folder)

        if not saved_folder.exists():
            raise Exception("tomodrgn analyze failed")
    else:

        if not parameters["tomodrgn_eval_vol_use_local_scratch"]:
            final_output = os.path.join(project_dir, "train", "eval_vols")
        else:
            final_output = os.path.join(working_path, "all_vols")
        
        Path(final_output).mkdir(parents=True, exist_ok=True)
            
        # eval_vol
        logger.info("Running tomoDRGN eval_vol")

        if parameters["tomodrgn_eval_vol_use_local_scratch"]:
            logger.warning(f"Generating volumes in local scratch, no volumes will be saved to project directory")

        tomodrgn_eval_vol(parameters, final_output, parent=os.path.join(project_params.primary_data_parent(parameters["data_parent"]), "train"))
            
        # analyze_volumes
        logger.info("Running tomoDRGN analyze_volumes")
        final_output_analysis = os.path.join(project_dir, "train")
        shutil.rmtree(final_output_analysis,ignore_errors=True)
        Path(final_output_analysis).mkdir(parents=True, exist_ok=True)
        tomodrgn_analyze_volumes(
            parameters=parameters, 
            output_dir=final_output_analysis, 
            vol_dir=final_output, 
            parent=os.path.join(project_params.primary_data_parent(parameters["data_parent"]),"train")
        )
        
        # generate webp thumbnails
        arguments = []

        radius = _map_thumbnail_radius(parameters)

        for pc in range(parameters['tomodrgn_analyze_volumes_num_pcs']):
            for file in glob.glob(os.path.join(final_output_analysis,f"pc{pc+1}", "*.mrc")):
                arguments.append((file, radius, file.replace(Path(file).suffix,".webp")))
        for file in glob.glob( os.path.join(final_output_analysis,f"kmeans{parameters['tomodrgn_analyze_volumes_ksample']}","*.mrc")):
            arguments.append((file, radius, file.replace(Path(file).suffix,'.webp')))
        mpi.submit_function_to_workers(generate_map_thumbnail, arguments=arguments)

def backproject_voxel(parameters, input_dir, name, output):

    """
    usage: backproject_voxel [-h] --output OUTPUT [--plot-format {png,svgz}]
                         [--source-software {auto,warp,cryosrpnt,nextpyp,cistem,warptools,relion}]
                         [--ind-ptcls PKL] [--ind-imgs IND_IMGS]
                         [--sort-ptcl-imgs {unsorted,dose_ascending,random}]
                         [--use-first-ntilts USE_FIRST_NTILTS]
                         [--use-first-nptcls USE_FIRST_NPTCLS]
                         [--uninvert-data] [--datadir DATADIR] [--lazy]
                         [--recon-tilt-weight] [--recon-dose-weight]
                         [--lowpass LOWPASS] [--flip]
                         particles
    """
    particles, source_software = particles_input(input_dir, name)

    options = f"--use-first-nptcls {parameters['tomodrgn_rec_use_first_nptcls']} --sort-ptcl-imgs {parameters['tomodrgn_rec_sort_ptcl_imgs']}"

    if parameters["tomodrgn_rec_lowpass"] > 0:
        options += f" --lowpass {parameters['tomodrgn_rec_lowpass']}"

    if parameters["tomodrgn_rec_data_lazy"]:
        options += " --lazy"
        
    if parameters["tomodrgn_rec_flip"]:
        options += " --flip"

    tomo = ""
    if parameters["tomodrgn_rec_tilt_weight"]:
        tomo += " --recon-tilt-weight"
    elif parameters["tomodrgn_rec_dose_weight"]:
        tomo += " --recon-dose-weight"
    else:
        pass 

    if parameters["tomodrgn_rec_use_firstn"] > 0:
        tomo += f" --use-first-ntilts {parameters['tomodrgn_rec_use_firstn']}"

    command = f"{get_tomodrgn_path()} backproject_voxel {particles} --datadir {input_dir} --source-software {source_software} --output {output} {options} {tomo}"

    local_run.stream_shell_command(command)

def train_nn(parameters, input_dir, name, output):

    """Train a decoder-only network to learn a homogeneous structure"""

    particles, source_software = particles_input(input_dir, name)

    options = f"--checkpoint {parameters['tomodrgn_vae_train_checkpoint']} --log-interval {parameters['tomodrgn_vae_train_log_interval']} --num-workers 0"

    if parameters.get("tomodrgn_vae_train_weight") and os.path.exists(parameters["tomodrgn_vae_train_weight"]):
        options += f" --load {parameters['tomodrgn_vae_train_weight']}"

    if parameters.get("tomodrgn_vae_train_seed"):
        options += f" --seed {parameters['tomodrgn_vae_train_seed']}"
    
    if parameters.get("tomodrgn_vae_train_data_ind") and os.path.exists(parameters["tomodrgn_vae_train_data_ind"]):
        options += f" --ind {parameters['tomodrgn_vae_train_data_ind']}"

    options += uninvert_option(parameters, "tomodrgn_vae_train_data_invert", input_dir)

    if not parameters["tomodrgn_vae_train_data_windowing"]:
        options += " --no-window"
    else:
        options += f" --window-r {parameters['tomodrgn_vae_train_data_window_r']} --window-r-outer {parameters['tomodrgn_vae_train_data_window_r_outer']}"
    
    if parameters.get("tomodrgn_train_vae_data_dir"):
        data_dir = project_params.resolve_path(parameters["tomodrgn_train_vae_data_dir"])
        assert os.path.isdir(data_dir), "The data input directory dose not exist"
        options += f" --datadir {data_dir}"

    if parameters["tomodrgn_train_vae_data_lazy"]:
        options += " --lazy"

        if False and parameters['tomodrgn_vae_train_data_shufflersize'] > 0:
            options += f" --shuffler-size {parameters['tomodrgn_vae_train_data_shufflersize']}"

    if get_verbose_level(parameters) < logging.INFO:
        options += " --verbose"

    if False:
        options += " --preprocessed"

    training_parameters = f"-n {parameters['tomodrgn_vae_train_epochs']} -b {parameters['tomodrgn_vae_train_batch']} --wd {parameters['tomodrgn_vae_train_wd']} --lr {parameters['tomodrgn_vae_train_lr']} --layers {parameters['tomodrgn_vae_train_layers']} --dim {parameters['tomodrgn_vae_train_dim']} --pe-type {parameters['tomodrgn_vae_train_pe_type']} --activation {parameters['tomodrgn_vae_train_activation']} --l-extent {parameters['tomodrgn_vae_train_l_ext']}"

    if parameters["tomodrgn_vae_train_layer_norm"]:
        training_parameters += " --layer-norm"

    if parameters.get('tomodrgn_vae_train_enc_mask'):
        training_parameters += f" --enc-mask {parameters['tomodrgn_vae_train_enc_mask']}"
    
    if "gaussian" in parameters['tomodrgn_vae_train__pe_type']:
        training_parameters += f" --feat-sigma {parameters['tomodrgn_vae_train_feat_sigma']}"

    if parameters.get('tomodrgn_vae_train_pe_dim'):
        training_parameters += f" --pe-dim {parameters['tomodrgn_vae_train_pe_dim']}"

    if parameters.get('tomodrgn_vae_train_beta'):
        training_parameters += f" --beta {parameters['tomodrgn_vae_train_beta']}"
    if parameters.get('tomodrgn_vae_train_beta_control'):
        training_parameters += f" --beta-control {parameters['tomodrgn_vae_train_beta_control']}"    

    if not "none" in parameters['tomodrgn_vae_train_data_norm']:
        training_parameters += f" --norm {parameters['tomodrgn_vae_train_data_norm']}"
    if not parameters['tomodrgn_vae_train_amp']:
        training_parameters += " --no-amp"
    
    tomo = ""
    if parameters["tomodrgn_vae_train_tilt_weight"]:
        tomo += " --recon-tilt-weight"
    elif parameters["tomodrgn_vae_train_dose_weight"]:
        tomo += " --recon-dose-weight"
    else:
        pass 

    if parameters["tomodrgn_vae_train_dose_mask"]:
        tomo += " --l-dose-mask"

    if parameters["tomodrgn_vae_train_dose"] > 0:
        tomo += f" --dose-override {parameters['tomodrgn_vae_train_dose']}"

    if parameters["tomodrgn_vae_train_sequential_order"]:
        tomo += " --sequential-tilt-sampling"
    
    if parameters["tomodrgn_vae_train_use_firstn"] > 0:
        tomo += f" --use-first-ntilts {parameters['tomodrgn_vae_train_use_firstn']}"

    # TODO: multigpu option
    
    workers = ""
    if parameters["tomodrgn_vae_train_num_workers"] > 0:
        workers += f" --num-workers {parameters['tomodrgn_vae_train_num_workers']}"
    else:
        workers += f" --num-workers {parameters['slurm_tasks']}"

    if parameters["tomodrgn_vae_train_prefetch_factor"] > 0:
        workers += f" --prefetch-factor {parameters['tomodrgn_vae_train_prefetch_factor']}"

    if parameters["tomodrgn_vae_train_pst_wkrs"]:
        workers += " --persistent-workers"
    
    if parameters["tomodrgn_vae_train_pin_mem"]:
        workers += " --pin-memory"

    """
    usage: train_nn [-h] --outdir OUTDIR [--load WEIGHTS.PKL]
                    [--checkpoint CHECKPOINT] [--log-interval LOG_INTERVAL]
                    [--verbose] [--seed SEED] [--plot-format {png,svgz}]
                    [--source-software {auto,warp,cryosrpnt,nextpyp,cistem,warptools,relion}]
                    [--ind-ptcls PKL] [--ind-imgs IND_IMGS]
                    [--sort-ptcl-imgs {unsorted,dose_ascending,random}]
                    [--use-first-ntilts USE_FIRST_NTILTS]
                    [--use-first-nptcls USE_FIRST_NPTCLS] [--uninvert-data]
                    [--no-window] [--window-r WINDOW_R]
                    [--window-r-outer WINDOW_R_OUTER] [--datadir DATADIR] [--lazy]
                    [--sequential-tilt-sampling] [--recon-tilt-weight]
                    [--recon-dose-weight] [--l-dose-mask] [-n NUM_EPOCHS]
                    [-b BATCH_SIZE] [--wd WD] [--lr LR] [--norm NORM NORM]
                    [--no-amp] [--multigpu] [--layers LAYERS] [--dim DIM]
                    [--l-extent L_EXTENT]
                    [--pe-type {geom_ft,geom_full,geom_lowf,geom_nohighf,linear_lowf,gaussian,none}]
                    [--pe-dim PE_DIM] [--activation {relu,leaky_relu}]
                    [--feat-sigma FEAT_SIGMA] [--num-workers NUM_WORKERS]
                    [--prefetch-factor PREFETCH_FACTOR] [--persistent-workers]
                    [--pin-memory]
                    particles
    """
    
    command = f"{get_tomodrgn_path()} train_nn {particles} --datadir {input_dir} --source-software {source_software} --outdir {output} {options} {training_parameters} {tomo} {workers}"
    local_run.stream_shell_command(command)


def convergence_nn(parameters, input_dir):
    
    """
    Assess convergence of a VAE model after 30 epochs training using internal / self-consistency heuristics
    """
    
    ref = parameters["tomodrgn_rec_ref"]

    option = ""
    if parameters["tomodrgn_rec_dc"]:
        option += " --include-dc"
    
    if not "none" in parameters["tomodrgn_rec_fscmask"]:
        option += f" --fsc-mask {parameters['tomodrgn_rec_fscmask']}"

    """
    usage: convergence_nn [-h] [--max-epoch MAX_EPOCH] [--include-dc]
                        [--fsc-mask {none,sphere,tight,soft}]
                        [--plot-format {png,svgz}]
                        training_directory reference_volume
    """
    
    command = f"{get_tomodrgn_path()} convergence_nn {input_dir} {ref} --max-epoch {parameters['tomodrgn_rec_max_epoch']} {option} --plot-format svgz"

    local_run.stream_shell_command(command)


def convergence_vae(parameters, input_dir, output):

    """
    Assess convergence of a VAE model after 30 epochs training using internal / self-consistency heuristics
    """
    pixelsize = parameters['scope_pixel'] * parameters["data_bin"] * parameters["extract_bin"]

    options = f" --epoch-interval {parameters['tomodrgn_vae_convergence_epoch_interval']} --subset {parameters['tomodrgn_vae_convergence_subset']} --random-state {parameters['tomodrgn_vae_convergence_randomstate']} --n-bins {parameters['tomodrgn_vae_convergence_nbins']} --pruned-maxima {parameters['tomodrgn_vae_convergence_pruned_maxima']} --radius {parameters['tomodrgn_vae_convergence_radius']} --final-maxima {parameters['tomodrgn_vae_convergence_final_maxima']} --thresh {parameters['tomodrgn_vae_convergence_thresh']} --dilate {parameters['tomodrgn_vae_convergence_dilate']} --dist {parameters['tomodrgn_vae_convergence_dist']}"
    
    options += f" --smooth {parameters['tomodrgn_vae_convergence_smooth']} --smooth-width {parameters['tomodrgn_vae_convergence_smooth_width']}"

    if parameters["tomodrgn_vae_convergence_force_umapcpu"]:
        options += " --force-umap-cpu"
    if parameters['tomodrgn_vae_convergence_randomseed'] > 0:
        options += f" --random-seed {parameters['tomodrgn_vae_convergence_randomseed']}"  

    if parameters["tomodrgn_vae_convergence_skip_umap"]:
        options += " --skip-umap"
    
    if parameters["tomodrgn_vae_convergence_skip_vgen"]:
        options += " --skip-volgen"
    else:
        if parameters['tomodrgn_vae_convergence_flip']:
            options += " --flip"
        if parameters['tomodrgn_vae_convergence_invert']:
            options += " --invert"
        if parameters.get('tomodrgn_vae_convergence_downsample'):
            options += f" --downsample {parameters['tomodrgn_vae_convergence_downsample']}"
        if parameters.get('tomodrgn_vae_convergence_lowpass'):
            options += f" --lowpass {parameters['tomodrgn_vae_convergence_lowpass']}"        

    if not "None" in parameters["tomodrgn_vae_convergence_gt"]:
        options += f" --ground-truth {parameters['tomodrgn_vae_convergence_gt']}"

    command = f"{get_tomodrgn_path()} convergence_vae {input_dir} --epoch {parameters['tomodrgn_vae_convergence_epoch_index']} -o {output} {options} --plot-format svgz"

    local_run.stream_shell_command(command)
    
def tomodrgn_eval_vol(parameters, output_dir, parent):
    
    """
    Generate volumes from corresponding latent embeddings using a pretrained train_vae model (i.e. evaluating decoder module only)
    
    usage: eval_vol [-h] -w WEIGHTS -c CONFIG -o OUTDIR [--prefix PREFIX]
                [--zfile ZFILE] [--flip] [--invert] [--downsample DOWNSAMPLE]
                [--lowpass LOWPASS] [-b BATCH_SIZE] [--no-amp] [--multigpu]
    """
    batch_size = parameters['tomodrgn_eval_vol_batch']

    options = ""
    if parameters.get('tomodrgn_eval_vol_downsample'):
        options += f" --downsample {parameters['tomodrgn_eval_vol_downsample']}"

    if parameters.get('tomodrgn_eval_vol_lowpass') > 0:
        options += f" --lowpass {parameters['tomodrgn_eval_vol_lowpass']}"

    if parameters.get('tomodrgn_eval_vol_flip'):
        options += f" --flip"

    if parameters.get('tomodrgn_eval_vol_invert'):
        options += f" --invert"

    if not parameters.get('tomodrgn_eval_vol_amp'):
        options += f" --no-amp"

    if parameters["tomodrgn_analyze_epoch"] == -1:
        epoch = parameters['tomodrgn_vae_train_epochs'] - 1
    else:
        epoch = parameters['tomodrgn_analyze_epoch'] - 1
    
    command = f"{get_tomodrgn_path()} eval_vol -o {output_dir} --weights {parent}/weights.{epoch}.pkl --config {parent}/config.pkl -b {batch_size} {options} --zfile {parent}/z.{epoch}.train.pkl"

    local_run.stream_shell_command(command)

def tomodrgn_analyze_volumes(parameters, output_dir, vol_dir, parent):
    
    """
    Dimensionality reduction and clustering of a volume ensemble.
    
    usage: analyze_volumes [-h] --voldir VOLDIR --config CONFIG [--outdir OUTDIR]
                        [--num-pcs NUM_PCS] [--ksample KSAMPLE]
                        [--plot-format {png,svgz}] [--mask-path MASK_PATH]
                        [--mask {none,sphere,tight,soft}] [--thresh THRESH]
                        [--dilate DILATE] [--dist DIST]
    """
    options = f"--ksample {parameters['tomodrgn_analyze_volumes_ksample']} --plot-format svgz"
 
    options += f" --num-pcs {parameters['tomodrgn_analyze_volumes_num_pcs']}"
    
    if parameters.get('tomodrgn_analyze_volumes_mask') == "file":
        options += f" --mask-path {parameters.get('tomodrgn_analyze_volumes_mask_path')}"
    else:
        options += f" --mask {parameters['tomodrgn_analyze_volumes_mask']}"
        if parameters.get('tomodrgn_analyze_volumes_mask') == "soft" or parameters.get('tomodrgn_analyze_volumes_mask') == "tight":
            options += f" --thresh {parameters.get('tomodrgn_analyze_volumes_thresh')}"
        if parameters.get('tomodrgn_analyze_volumes_mask') == "soft":
            if parameters.get('tomodrgn_analyze_volumes_dilate') > 0:
                options += f" --dilate {parameters.get('tomodrgn_analyze_volumes_dilate')}"
            if parameters.get('tomodrgn_analyze_volumes_dist') > 0:
                options += f" --dist {parameters.get('tomodrgn_analyze_volumes_dist')}"

    command = f"{get_tomodrgn_path()} analyze_volumes --outdir {output_dir} --config {parent}/config.pkl --voldir {vol_dir} {options}"

    local_run.stream_shell_command(command)
    
def filtering_with_labels(args,input_star,filtered_star_file,parent_project_dir):
    """Select k-means classes of interest

    tomodrgn filter_star \
    starfile.star \
    --labels train_vae_dir / analyze.EPOCH / kmeans N / labels.pkl \
    --labels-sel 0 15 19
    -o starfile_filtered.star

    usage: tomodrgn filter_star [-h] [--starfile-type {imageseries,volumeseries,optimisation_set}] [--action {keep,drop}] [--tomogram TOMOGRAM] [--tomo-id-col TOMO_ID_COL] -o O [--ind IND]
                                [--ind-type {particle,image}] [--labels LABELS] [--labels-sel LABELS_SEL [LABELS_SEL ...]]
                                input

    positional arguments:
    input                 Input .star file

    options:
    -h, --help            show this help message and exit

    Core arguments:
    --starfile-type {imageseries,volumeseries,optimisation_set}
                            Type of star file to filter. Select imageseries if rows correspond to particle images. Select volumeseries if rows correspond to particle volumes. Select optimisation_set
                            if passing in an optimisation set star file.
    --action {keep,drop}  keep or remove particles associated with ind.pkl
    --tomogram TOMOGRAM   optionally select by individual tomogram name (if `all` then writes individual star files per tomogram
    --tomo-id-col TOMO_ID_COL
                            Name of column in input starfile with unique values per tomogram
    -o O                  Output .star file (treated as output base name suffixed by tomogram name if specifying `--tomogram`).The output star file name must contain the string `_optimisation_set`
                            if the input star file is of --starfile-type optimisation_set

    Index-based filtering arguments:
    --ind IND             selected indices array (.pkl)
    --ind-type {particle,image}
                            use indices to filter by particle (multiple images) or by image (individual images). Only relevant for imageseries star files filtered using ``--ind``

    Class-label-based filtering arguments:
    --labels LABELS       path to labels array (.pkl). The labels.pkl must contain a 1-D numpy array of integer class labels with length matching the number of particles referenced in the star file
                            to be filtered.
    --labels-sel LABELS_SEL [LABELS_SEL ...]
                            space-separated list of integer class labels to be selected (to be kept or dropped in accordance with ``--action``)
    """

    parent_parameters = project_params.load_pyp_parameters(project_params.resolve_path(parent_project_dir))
    
    if parent_parameters['micromon_block'] == "tomo-drgn-eval":
        label_directory = os.path.join( parent_project_dir, "train", f"kmeans{args.get('tomodrgn_analyze_ksample')}" )
        assert os.path.exists(label_directory), f"Cannot find output of tomodrgn analyze in {label_directory}"
        labels = os.path.join( label_directory, "labels.pkl" )
    elif parent_parameters['micromon_block'] == "tomo-drgn-eval-vols":
        label_directory = os.path.join( parent_project_dir, "train", f"kmeans{args.get('tomodrgn_analyze_volumes_ksample')}" )
        assert os.path.exists(label_directory), f"Cannot find output of tomodrgn analyze_volumes in {label_directory}"
        labels = os.path.join( label_directory, f"voxel_kmeans{args.get('tomodrgn_analyze_volumes_ksample')}_labels.pkl" )

    filtering_parameters = ""
    if args.get('tomodrgn_filter_star_method') == "classids":
        logger.info("Filtering particles based on class IDs")        
        if args.get('tomodrgn_filter_star_classes') and len(args.get('tomodrgn_filter_star_classes').split(',')) > 0:
            kmeans_labels_to_keep = ' '.join(args.get('tomodrgn_filter_star_classes').split(','))
            filtering_parameters += f" --labels {labels} --labels-sel {kmeans_labels_to_keep}"
        else:
            logger.warning("No classes selected for filtering!")
            return
    elif args.get('tomodrgn_filter_star_method') == "indices":
        if args.get('tomodrgn_filter_star_pklfile') and os.path.exists(args.get('tomodrgn_filter_star_pklfile')):
            logger.info("Filtering particles based on indices file")
            filtering_parameters += f" --ind {args.get('tomodrgn_filter_star_pklfile')}"
        else:
            logger.warning("No indices file selected for filtering!")
            return
    else:
        logger.warning("No filtering method selected!")
        return
    
    if is_optimisation_set(input_star):
        filtering_parameters += " --starfile-type optimisation_set"

    command = f"{get_tomodrgn_path()} filter_star {input_star} -o {filtered_star_file} {filtering_parameters}"

    local_run.stream_shell_command(command)

    if os.path.exists(filtered_star_file):
        logger.info(f"Filtered star file successfully saved to {filtered_star_file}")
