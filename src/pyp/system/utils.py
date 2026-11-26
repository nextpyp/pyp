import os
from contextlib import contextmanager
from pwd import getpwnam
from pyp.system.singularity import get_pyp_configuration

def timeout_command(command, time, full_path=False):
    if full_path:
        timeout_command = "timeout {1}s {0}".format(command, time)
    else:
        timeout_command = "timeout {2}s {0}/{1}".format(
            os.environ["PYP_DIR"], command, time
        )

    return timeout_command


def ctime(path):
    """Returns the number of milliseconds since path was last modified."""
    seconds = os.path.getctime(path)
    return int(seconds * 1000)


def clear_scratch():
    return


def eman_load_command():
    load_eman_cmd = "export PYTHONPATH=/opt/eman2/pkgs"
    return load_eman_cmd


def imod_load_command():
    load_imod_cmd = "export IMOD_DIR={0};".format(get_imod_path())
    return load_imod_cmd

def legacy_imod_load_command():
    load_imod_cmd = "export IMOD_DIR={0};".format(get_legacy_imod_path())
    return load_imod_cmd

def phenix_load_command():
    phenix = "  ; /programs/phenix-1.18.2-3874/phenix-1.18.2-3874/build/bin/"
    return phenix


def get_slurm_path():
    return "/opt/slurm/bin/"

def get_imod_path():
    return "/opt/IMOD"

def get_legacy_imod_path():
    return "/opt/IMOD_4.11.24"

def cuda_path_prefix(command):
    config = get_pyp_configuration()
    if 'cudaLibs' in config["pyp"]:
        command = f"export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:{':'.join(path for path in config['pyp']['cudaLibs'])}; " + command
    else:
        command = f"export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda-12.8/targets/x86_64-linux/lib/stubs:/opt/imod_4.11.24/qtlib; " + command
    return command

def get_pytom_path():
    pytom_path = '/opt/pixi/pytom/.pixi/envs/default'
    command_base = f"export PATH={pytom_path}/bin:$PATH; "
    return command_base

def get_aretomo_path():
    config = get_pyp_configuration()
    if 'areTomo2' in config["pyp"]:
        command = config["pyp"]["areTomo2"]
    else:
        command = "/opt/pyp/external/AreTomo2/AreTomo2"
    command = cuda_path_prefix(command)
    return command

def get_aretomo3_path():
    command = "/opt/pyp/external/AreTomo3/AreTomo3"
    command = cuda_path_prefix(command)
    return command

def get_motioncor3_path():
    config = get_pyp_configuration()
    if 'motionCor3' in config["pyp"]:
        command = config["pyp"]["motionCor3"]
    else:
        command = "/opt/pyp/external/MotionCor3/MotionCor3"
    command = cuda_path_prefix(command)
    return command

def get_gpu_id():
    return 0


def require_cuda_program(program):
    """Refuse a CUDA-only program on a machine that only has an AMD GPU.

    ``/dev/kfd`` is the AMD kernel device. ``/dev/nvidia0`` is the NVIDIA one.
    A host with both can still run the CUDA build.
    """
    if os.path.exists("/dev/kfd") and not os.path.exists("/dev/nvidia0"):
        raise RuntimeError(
            f"{program} is a CUDA build and cannot run on an AMD GPU."
        )

def get_gpu_ids(parameters,base_zero=False,separator=","):
    # return list of GPU devices based on gres variable
    if "SLURM_STEP_GPUS" in os.environ:
        gpu_list = os.environ["SLURM_STEP_GPUS"].split(',')
        if base_zero:
            return separator.join(str(x) for x in range(len(gpu_list)))
        else:
            return separator.join(str(x) for x in gpu_list)
    elif "CUDA_VISIBLE_DEVICES" in os.environ:
        gpu_list = os.environ["CUDA_VISIBLE_DEVICES"].split(',')
        if base_zero:
            return separator.join(str(x) for x in range(len(gpu_list)))
        else:
            return separator.join(str(x) for x in gpu_list)
    else:
        if "slurm_gres" in parameters and "gpu" in parameters["slurm_gres"]:
            for g in parameters["slurm_gres"].split(","):
                if "gpu" in g:
                    for i in g.split(":"):
                        if i.isdigit():
                            gpus = int(i)
                            break
            return separator.join(str(x) for x in range(gpus))
        else:
            return 0

def get_gpu_file():
    return os.path.join(os.environ["PYP_SCRATCH"],"gpu_device.id")

RELION_GPU_BLOCKS = (
    "sp-class2d-refinement",
    "spr_class_refine",
    "sp-relion-refinement",
    "spr_relion_refine",
    "tomo-relion-refinement",
    "tomo_relion_refine",
    "sp-relion-class3d",
    "spr_relion_class3d",
    "tomo-relion-class3d",
    "tomo_relion_class3d",
    "sp-initial-refine-relion",
    "spr_initial_refine_relion",
    "tomo-initial-refine-relion",
    "tomo_initial_refine_relion",
)

RELION_INITIAL_GPU_BLOCKS = (
    "sp-initial-refine-relion",
    "spr_initial_refine_relion",
    "tomo-initial-refine-relion",
    "tomo_initial_refine_relion",
)


def _relion_bool(value):
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def relion_wants_gpu(parameters):
    """True when this block's Relion Compute-tab GPU checkbox is enabled.

    Parent Initial Model can leave ``relion_initial_compute_gpu`` in the launch
    values. That must not request a GPU for Refine3D / Class3D / Class2D.
    """
    block = parameters.get("micromon_block") or ""
    if block in RELION_INITIAL_GPU_BLOCKS:
        return _relion_bool(parameters.get("relion_initial_compute_gpu"))
    if "relion_gui_compute_gpu" in parameters:
        return _relion_bool(parameters.get("relion_gui_compute_gpu"))
    return _relion_bool(parameters.get("relion_refine_computation_gpu"))


def relion_build_uses_gpu(parameters):
    """True when this job must run the CUDA Relion, not the ALTCPU build.

    The two builds are separate installs. Compute-tab GPU selects the CUDA
    build; leaving it off selects the Intel CPU-accelerated build. Amyloid
    picking has its own GPU checkbox and is not a Relion Compute-tab block.
    """
    if relion_wants_gpu(parameters):
        return True
    return _spr_amyloid_wants_gpu(parameters)



def _spr_amyloid_wants_gpu(parameters):
    """True when SPA amyloid picking requested Relion GPU acceleration."""
    method = parameters.get("detect_method") or parameters.get("detect2d_method") or ""
    return (
        "amyloid" in str(method).lower()
        and bool(
            parameters.get("detect_relion_find_amyloid_gpu")
            or parameters.get("detect2d_relion_find_amyloid_gpu")
        )
    )


def needs_gpu(parameters):
    # enable Nvidia GPU?
    
    block = parameters.get("micromon_block")

    block_is_pre_processing = block in ("", "tomo-preprocessing", "tomo-pure-preprocessing", "spr-preprocessing", "spr-pure-preprocessing")

    gpu_for_movies = parameters.get("movie_force") and parameters.get("movie_ali") == 'motioncor' and block_is_pre_processing

    gpu_for_alignment = parameters.get("tomo_ali_force") and "aretomo" in parameters.get("tomo_ali_method") and block_is_pre_processing
    
    gpu_for_reconstruction = parameters.get("tomo_rec_force") and "aretomo" in parameters.get("tomo_rec_method") and block_is_pre_processing
    
    gpu_for_denoising = False
    match block:
        case "sp-denoising-train" | "sp-denoising-eval":
            if parameters.get("denoise2d_topaz_use_gpu"):
                gpu_for_denoising = True
        case "tomo-denoising-train":
            if not (
                parameters.get("tomo_denoise_method_train") == "cryocare" 
                and not parameters.get("tomo_denoise_cryocare_use_gpu")
                ):
                gpu_for_denoising = True
        case "tomo-denoising-eval" | "tomo-preprocessing":
            if not (
                parameters.get("tomo_denoise_method") == "topaz" 
                and not parameters.get("tomo_denoise_topaz_use_gpu")
                or parameters.get("tomo_denoise_method") == "cryocare"
                and (
                    not os.path.exists(project_params.resolve_path(parameters.get("tomo_denoise_cryocare_model")))
                    or not parameters.get("tomo_denoise_cryocare_eval_use_gpu")
                )
            ):
                gpu_for_denoising = True
        case "tomo-fulltilt-eval":
            if parameters.get("detect_fulltilt_use_gpu"):
                gpu_for_denoising = True
        case "tomo-easymode-eval":
            if parameters.get("detect_easymode_use_gpu", True):
                gpu_for_denoising = True
        case "":
            if parameters.get("data_mode") == "tomo" and not (
                parameters.get("tomo_denoise_method") == "topaz"
                and not parameters.get("tomo_denoise_topaz_use_gpu")
                or parameters.get("tomo_denoise_method") == "isonet"
                and not os.path.exists(project_params.resolve_path(parameters.get("tomo_denoise_isonet_model")))
                or parameters.get("tomo_denoise_method") == "isonet2"
                and not os.path.exists(project_params.resolve_path(parameters.get("tomo_denoise_isonet2_predict_model")))
                or parameters.get("tomo_denoise_method") == "cryocare"
                and (
                    not os.path.exists(project_params.resolve_path(parameters.get("tomo_denoise_cryocare_model")))
                    or not parameters.get("tomo_denoise_cryocare_eval_use_gpu")
                )
            ):
                gpu_for_denoising = True

    gpu_for_segmentation = False
    match block:
        case "tomo-segmentation-open" | "":
            if parameters.get("tomo_mem_use_gpu") and not (
                    parameters["tomo_mem_method"] == "membrain"
                    and not os.path.exists(project_params.resolve_path(parameters.get("tomo_mem_model")))
                ):
                gpu_for_segmentation = True
 
    gpu_for_mining = "tomo-milo" in block and parameters.get("detect_milo_use_gpu", True)

    gpu_for_picking = ( block == "tomo-particles-train" and parameters["detect_nn3d_use_gpu_train"]
                       or block == "tomo-particles-eval" and parameters["detect_nn3d_use_gpu_eval"]
                       or parameters["data_mode"] == "spr" and "train" in parameters["detect_method"]
                       or parameters["data_mode"] == "spr" and _spr_amyloid_wants_gpu(parameters)
                       or parameters["data_mode"] == "tomo" and "train" in parameters["tomo_vir_method"] 
                       or parameters["data_mode"] == "tomo" and "train" in parameters["tomo_spk_method"] and parameters["tomo_vir_method"] == "none"
                       or parameters["data_mode"] == "tomo" and "pytom" in parameters["tomo_pick_method"] and parameters["tomo_vir_method"] == "none"
                       or parameters["data_mode"] == "tomo" and parameters["tomo_pick_method"] == "warp" and parameters["tomo_vir_method"] == "none"
                       )
    
    gpu_for_heterogeneity = "drgn" in block

    gpu_for_mcore = block in ("tomo-mcore-refine", "sp-mcore-refine")

    # Train is a dedicated multi-GPU job. Infer alignment is submitted separately
    # as missaligninfer with use_gpu=True; the follow-on tomoswarm always forces
    # reconstruction with the refined alignments, so it needs a GPU for AreTomo.
    gpu_for_missalign = block == "tomo-missalign-train" or (
        block == "tomo-missalign-infer"
        and "aretomo" in str(parameters.get("tomo_rec_method", "")).lower()
    )

    gpu_for_relion = (block or "") in RELION_GPU_BLOCKS and relion_wants_gpu(parameters)

    return (
        gpu_for_movies
        or gpu_for_alignment
        or gpu_for_reconstruction
        or gpu_for_denoising
        or gpu_for_segmentation
        or gpu_for_mining
        or gpu_for_picking
        or gpu_for_heterogeneity
        or gpu_for_mcore
        or gpu_for_missalign
        or gpu_for_relion
    ) 

def get_gpu_queue(parameters):
    """GPU partition for a job: the job's own slurm_queue_gpu, else the first
    entry of slurm.gpuQueues in config.toml, else empty (sbatch's default)."""
    queue = parameters.get("slurm_queue_gpu") if parameters else None
    if queue:
        return queue
    try:
        config = get_pyp_configuration()
        gpu_queues = config.get("slurm", {}).get("gpuQueues", [])
        if isinstance(gpu_queues, str):
            gpu_queues = [gpu_queues]
        if gpu_queues:
            return gpu_queues[0]
    except Exception:
        pass
    return ""

def get_relion_path():
    return "{0}/external/postproc".format(os.environ["PYP_DIR"])


def get_multirun_path():
    return "{0}/external/multirun".format(os.environ["PYP_DIR"])


def get_tomo_path():
    return "{0}/external/TOMO".format(os.environ["PYP_DIR"])


def get_bsoft_path():
    return "{0}/external/bsoft".format(os.environ["PYP_DIR"])

def get_topaz_path():
    topaz_path = '/opt/pixi/topaz/.pixi/envs/default'
    return f"export LD_LIBRARY_PATH={topaz_path}/lib:/.singularity.d/libs; export PYTHONPATH={topaz_path}/lib/python3.12/site-packages; export PATH={topaz_path}/bin:$PATH; "


def get_missalign_path():
    """Expose miss-alignment CLI without shadowing host CUDA libraries."""
    missalign_path = "/opt/pixi/miss-alignment/.pixi/envs/default"
    # Runtime cache must be writable: stage under job scratch, not /opt.
    cache_dir = os.environ.get("MISS_ALIGNMENT_CACHE_DIR")
    if not cache_dir:
        scratch = os.environ.get("PYP_SCRATCH") or "/tmp"
        cache_dir = os.path.join(scratch, "miss-alignment")
    return (
        f"export MISS_ALIGNMENT_CACHE_DIR={cache_dir}; "
        f"export OMP_NUM_THREADS=1; export MKL_NUM_THREADS=1; "
        f"export PATH={missalign_path}/bin:$PATH; "
        # torch's libcudnn.so.9 dlopens its engine sub-libraries by name; put the
        # wheel's cuDNN (9.10, has sm_70 kernels) ahead of the system cudnn9-cuda-12
        # (9.11+ dropped Volta), or V100 convs fail with "unable to find an engine".
        f"export LD_LIBRARY_PATH={missalign_path}/lib/python3.12/site-packages/nvidia/cudnn/lib:{missalign_path}/lib:$LD_LIBRARY_PATH; "
    )

def get_embfactor_path():
    return "{0}/external/embfactor".format(os.environ["PYP_DIR"])


def get_frealign_paths():
    frealign_paths = {
        "cc3m": "{0}/external/frealign_v9.10".format(os.environ["PYP_DIR"]),
        "cclin": "{0}/external/frealign_v9.10_dev".format(os.environ["PYP_DIR"]),
        "new": "{0}/external/frealign_v9.11".format(os.environ["PYP_DIR"]),
        "frealignx": "{0}/external/frealignx".format(os.environ["PYP_DIR"]),
        "cistem2": "{0}/external/cistem2".format(os.environ["PYP_DIR"]),
    }
    return frealign_paths

def get_parameter_files_path():
    return "{0}/src/pyp/refine/3DAVG".format(os.environ["PYP_DIR"])


def get_summovie_path():
    return "{0}/external/summovie_1.0.2".format(os.environ["PYP_DIR"])


def get_unblur_path():
    return "{0}/external/unblur_1.0.2".format(os.environ["PYP_DIR"])


def get_unblur2_path():
    return "{0}/external/cistem2".format(os.environ["PYP_DIR"])

def get_tomoctf_path():
    return "{0}/external/tomoctf_src_June2014".format(os.environ["PYP_DIR"])

def get_csp_path():
    return "{0}/external/CSP".format(os.environ["PYP_DIR"])


def get_bm4d_path():
    return "{0}/external/bm4d".format(os.environ["PYP_DIR"])


def get_bfactor_path():
    return "{0}/external/bfactor_v1.04".format(os.environ["PYP_DIR"])


def get_ctffind4_path():
    return "{0}/external/ctffind4".format(os.environ["PYP_DIR"])


def get_ctffind_tilt_path():
    return "{0}/external/cistem2".format(os.environ["PYP_DIR"])


def get_shell_multirun_path():
    return "{0}/external/shell".format(os.environ["PYP_DIR"])

@contextmanager
def container_driver_libs_hidden():
    """Run the enclosed commands without apptainer's host driver folder on LD_LIBRARY_PATH.

    Some bundled tools (IMOD's mrc2tif, the TOMO virion tools) conflict with libraries
    in /.singularity.d/libs, so they must not see it. The folder also holds the NVIDIA
    driver (libcuda.so), so it is put back on exit: leaving it out made every later GPU
    program in the job run without CUDA (MemBrain fell back to the CPU after denoising
    previews were made).

    Usable as ``with container_driver_libs_hidden():`` or as a function decorator.
    """
    original = os.environ.get("LD_LIBRARY_PATH")
    if original and "/.singularity.d/libs" in original:
        os.environ["LD_LIBRARY_PATH"] = original.replace("/.singularity.d/libs", "")
        try:
            yield
        finally:
            os.environ["LD_LIBRARY_PATH"] = original
    else:
        yield

def is_dcc():
    # kept for compatibility
    return True


# quality of service
def qos(partition):
    if "ccr" in partition and (
        getpwnam(os.environ["USER"]).pw_uid == 32194
        or getpwnam(os.environ["USER"]).pw_uid == 27129
        or getpwnam(os.environ["USER"]).pw_uid == 35302
    ):
        return "--qos ccrprio"
    else:
        return ""

from pyp.system.logging import get_verbose_level
from pyp.streampyp.params import get_params_file_path, parse_params_from_file, ParamsConfig
from pyp.system import project_params
from pathlib import Path
import argparse

def parse_logger_level():

    # read params from a params file instead of the CLI, if needed
    params_file_path = get_params_file_path()
    if params_file_path is not None:
        config = ParamsConfig.from_file()
        parameters = parse_params_from_file(config, params_file_path)
    elif os.path.exists('.pyp_config.toml'):
        parameters = project_params.load_pyp_parameters('.')
    # cwd can be "/" (e.g. apptainer exec --no-home); parents[0] is then IndexError.
    elif Path.cwd().parents and (Path.cwd().parents[0] / '.pyp_config.toml').exists():
        parameters = project_params.load_pyp_parameters('..')
    else:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("-slurm_verbose_level", "--slurm_verbose_level")
        parser.add_argument("-slurm_verbose", "--slurm_verbose", action="store_true")
        args, _ = parser.parse_known_args()
        parameters = vars(args)

    return get_verbose_level(parameters=parameters)