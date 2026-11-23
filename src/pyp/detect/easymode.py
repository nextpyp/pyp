# easymode: pretrained general networks for cryo-ET denoising, segmentation and picking
# https://github.com/mgflast/easymode (GPL-3.0-or-later)
#
# easymode expects volumes stored with the beam (depth) axis as the slowest-varying axis
# (numpy order [depth, y, x]), whereas nextPYP tomograms (*.rec) are stored with depth along
# the MRC Y axis (numpy order [y, depth, x]). All inputs are therefore re-ordered before
# running easymode, and all outputs re-ordered back, using a plain axis swap so that the
# voxel-to-voxel mapping is exact in both directions.

import glob
import json
import os
import shutil
from pathlib import Path

import mrcfile
import numpy as np

from pyp.inout.metadata import pyp_metadata
from pyp.system import local_run, project_params
from pyp.system.logging import logger
from pyp.system.utils import get_gpu_ids
from pyp.utils import cuda_info

EASYMODE_ENV = "/opt/pixi/easymode/.pixi/envs/default"
# Weights live with the other pre-trained models (copied into the image by %files in pyp.def; in
# development deployments external/models in the bind-mounted sources links to the same folder).
# /opt/pyp/cache/easymode is where images built before this change stored them.
EASYMODE_MODEL_DIRS = ("/opt/pyp/external/models/easymode", "/opt/pyp/cache/easymode")


def get_model_directory():
    for folder in EASYMODE_MODEL_DIRS:
        if os.path.isfile(os.path.join(folder, "registry.json")):
            return folder
    raise Exception(
        "easymode model weights not found in " + " or ".join(EASYMODE_MODEL_DIRS)
    )

# easymode segmentation values are scaled to [0, 255] (uint16 for 3D models, uint8 for 2D models)
EASYMODE_MAX_VALUE = 255.0


def get_easymode_path(home):
    """Shell prefix that activates the easymode environment.

    ``home`` is a scratch folder used as $HOME so easymode/Ais write their settings files there
    instead of the user's home directory. Network access is disabled so easymode never tries
    to refresh the model weights baked into the container (which live in a read-only location).
    """
    nvidia_libs = ":".join(
        sorted(glob.glob(f"{EASYMODE_ENV}/lib/python3.*/site-packages/nvidia/*/lib"))
    )
    return (
        f"export HOME={home}; "
        f"export PATH={EASYMODE_ENV}/bin:$PATH; "
        f"export LD_LIBRARY_PATH={EASYMODE_ENV}/lib:{nvidia_libs}:$LD_LIBRARY_PATH; "
        "unset PYTHONPATH; "
        "export TF_CPP_MIN_LOG_LEVEL=2; "
        "export HF_HUB_OFFLINE=1; "
        "export HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 http_proxy=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9 NO_PROXY= no_proxy=; "
    )


def _setup_home(working_path):
    """Create a private $HOME whose easymode settings point to the baked-in model cache."""
    home = Path(working_path) / "easymode_home"
    settings_dir = home / "easymode"
    settings_dir.mkdir(parents=True, exist_ok=True)
    settings = {"MODEL_DIRECTORY": get_model_directory()}
    with open(settings_dir / "settings.txt", "w") as f:
        json.dump(settings, f, indent=2)
    return home


def _gpu_ids(parameters):
    """Comma-separated GPU ids, or "" when no GPU is available. easymode/Ais set
    CUDA_VISIBLE_DEVICES=<id> in each worker process, so pass the ids from the current
    CUDA_VISIBLE_DEVICES (if numeric) to keep the same devices."""
    if not cuda_info.is_gpu_available():
        logger.warning("No GPU detected, easymode will run on the CPU (this will be slow)")
        return ""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    ids = [g.strip() for g in visible.split(",") if g.strip()]
    if ids and all(g.isdigit() for g in ids):
        return ",".join(ids)
    return str(get_gpu_ids(parameters, base_zero=True))


def _gpu_argument(parameters):
    ids = _gpu_ids(parameters)
    return f"--gpu {ids}" if ids else ""


def _is_unset(value):
    return value is None or str(value).strip() in ("", "None", "none")


def _feature_version(feature, version):
    """Version to request for ``feature``. The UI only shows the version selector for features with
    several versions, so a value left over from another feature falls back to the default."""
    if _is_unset(version) or version == "default":
        return "default"
    try:
        with open(os.path.join(get_model_directory(), "registry.json")) as f:
            versions = json.load(f).get(feature, {}).get("models", {})
    except Exception:
        return version
    if version not in versions:
        logger.info(f"easymode {feature} has no version {version}, using its default version")
        return "default"
    return version


def resolve_model(feature, version="default", model=None):
    """Pick the network used to segment ``feature``.

    Returns the path of a user-provided model file (.h5 or .scnm), or None when the model stored
    in the container is used. Raises if neither is available.
    """
    if not _is_unset(model):
        path = project_params.resolve_path(model)
        if not os.path.isfile(path):
            raise Exception(f"easymode model file {path} not found")
        extension = os.path.splitext(path)[1].lower()
        if extension == ".h5":
            sidecar = os.path.splitext(path)[0] + ".json"
            if not os.path.isfile(sidecar):
                raise Exception(
                    f"easymode model {path} needs its metadata file {os.path.basename(sidecar)} in the same folder"
                )
        elif extension != ".scnm":
            raise Exception(f"easymode model {path} must be a .h5 or .scnm file")
        logger.info(f"Using user-provided easymode model {path}")
        return path

    folder = get_model_directory()
    with open(os.path.join(folder, "registry.json")) as f:
        registry = json.load(f)
    entry = registry.get(feature, {})
    variant = entry.get("default") if _is_unset(version) or version == "default" else version
    weights = entry.get("models", {}).get(variant, {}).get("weights")
    if not weights or not os.path.isfile(os.path.join(folder, weights)):
        raise Exception(
            f"No stored easymode model for '{feature}'"
            + (f" (version {variant})" if variant else "")
            + f". Download it on a computer with internet access (easymode download {feature}"
            + ("" if _is_unset(version) or version == "default" else f" --version {version}")
            + ") and select the .h5 or .scnm file as the model"
        )
    return None


def tomogram_pixel_size(parameters):
    return parameters["scope_pixel"] * parameters["data_bin"] * parameters["tomo_rec_binning"]


def _to_easymode_volume(input_rec, output_mrc, pixel_size):
    """Save a nextPYP tomogram ([y, depth, x]) as an easymode volume ([depth, y, x])."""
    with mrcfile.open(input_rec, permissive=True) as m:
        data = np.asarray(m.data, dtype=np.float32)
    data = np.ascontiguousarray(np.swapaxes(data, 0, 1))
    with mrcfile.new(output_mrc, overwrite=True) as m:
        m.set_data(data)
        m.voxel_size = pixel_size


def _from_easymode_volume(input_mrc, dtype=np.float32):
    """Read an easymode volume ([depth, y, x]) and return it in nextPYP order ([y, depth, x])."""
    with mrcfile.open(input_mrc, permissive=True) as m:
        data = np.asarray(m.data)
        if data.dtype == np.int8:
            # int8 output stores [0, 1] as [0, 127]
            data = data.astype(np.float32) * 2.0
    return np.ascontiguousarray(np.swapaxes(data, 0, 1)).astype(dtype)


def _write_rec(data, output, pixel_size):
    with mrcfile.new(output, overwrite=True) as m:
        m.set_data(data)
        m.voxel_size = pixel_size


def _check_tta(value, maximum):
    value = int(value)
    if value < 1 or value > maximum:
        raise ValueError(f"easymode test-time augmentation must be between 1 and {maximum}, got {value}")
    return value


def find_input_tomogram(name, use_denoised, project_path=None, parameters=None):
    """Locate the tomogram to process: current folder first, then project/parent mrc folders."""
    suffixes = ["_den", ""] if use_denoised else [""]
    for suffix in suffixes:
        local = Path(f"{name}{suffix}.rec")
        if local.exists():
            return local.absolute()
        if project_path is not None:
            candidate = Path(project_path) / "mrc" / f"{name}{suffix}.rec"
            if candidate.exists():
                return candidate
        if parameters is not None:
            candidate = project_params.find_in_data_parents(parameters.get("data_parent"), "mrc", f"{name}{suffix}.rec")
            if candidate is not None:
                return Path(candidate)
    raise FileNotFoundError(f"Tomogram {name}.rec not found, please run pre-processing first")


#########################################################################################
# Denoising

def run_easymode_denoise(name, parameters, raw_rec_location, working_path):
    """Denoise ``{raw_rec_location}/{name}.rec`` with a pretrained easymode denoiser.

    Returns the path to the denoised tomogram ({name}_den.rec), in nextPYP orientation.
    """
    working_path = Path(working_path)
    home = _setup_home(working_path)

    input_rec = Path(raw_rec_location) / f"{name}.rec"
    if not input_rec.exists():
        input_rec = find_input_tomogram(name, use_denoised=False, parameters=parameters)

    pixel_size = tomogram_pixel_size(parameters)
    input_dir = working_path / "easymode_in"
    output_dir = working_path / "easymode_den"
    for folder in (input_dir, output_dir):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)

    input_mrc = input_dir / f"{name}.mrc"
    _to_easymode_volume(input_rec, input_mrc, pixel_size)

    method = parameters.get("tomo_denoise_easymode_method", "n2n")
    tta = _check_tta(parameters.get("tomo_denoise_easymode_tta", 1), 16)
    iterations = max(1, int(parameters.get("tomo_denoise_easymode_iter", 1)))

    logger.info(f"Denoising tomogram using: easymode ({method})")
    command = (
        f"{get_easymode_path(home)}easymode denoise "
        f"--data {input_mrc} --output {output_dir} "
        f"--method {method} --tta {tta} --iter {iterations} {_gpu_argument(parameters)}"
    )
    local_run.stream_shell_command(command)

    result = output_dir / f"{name}.mrc"
    if not result.exists():
        raise RuntimeError("easymode denoise produced no output, please check the logs for errors")

    output = str(working_path / f"{name}_den.rec")
    _write_rec(_from_easymode_volume(result), output, pixel_size)

    shutil.rmtree(input_dir, ignore_errors=True)
    shutil.rmtree(output_dir, ignore_errors=True)
    return output


#########################################################################################
# Segmentation

def easymode_segment(name, input_rec, feature, parameters, working_path, tta=2, version="default", xla=False, model=None):
    """Run ``easymode segment`` for one feature, using the stored model or a user-provided
    ``model`` file (.h5 easymode network or .scnm Ais network).

    Returns the segmentation as a float32 array in nextPYP orientation, scaled to [0, 255].
    """
    working_path = Path(working_path)
    version = _feature_version(feature, version)
    model_path = resolve_model(feature, version, model)
    home = _setup_home(working_path)
    pixel_size = tomogram_pixel_size(parameters)

    input_dir = working_path / "easymode_in"
    output_dir = working_path / "easymode_seg"
    for folder in (input_dir, output_dir):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)

    input_mrc = input_dir / f"{name}.mrc"
    _to_easymode_volume(input_rec, input_mrc, pixel_size)

    tta = _check_tta(tta, 16)
    logger.info(f"Segmenting {feature} using: easymode")
    if model_path is not None and model_path.lower().endswith(".scnm"):
        # 2D/2.5D networks are run by Ais (as easymode does internally); output is uint8 in [0, 255]
        gpus = _gpu_ids(parameters)
        command = (
            f"{get_easymode_path(home)}ais segment -m {model_path} -d {input_mrc} -ou {output_dir} "
            f"-tta {tta} -p 1 --overwrite 1"
            + (f" -gpu {gpus}" if gpus else "")
            + (" --xla" if xla else "")
        )
    else:
        options = f"--tta {tta} --format uint16 --overwrite"
        if model_path is not None:
            target = f"--model {model_path}"
        else:
            target = feature
            if not _is_unset(version) and version != "default":
                options += f" --version {version}"
        if xla:
            options += " --xla"
        command = (
            f"{get_easymode_path(home)}easymode segment {target} "
            f"--data {input_mrc} --output {output_dir} {options} {_gpu_argument(parameters)}"
        )
    local_run.stream_shell_command(command)

    # 3D models name outputs after the feature, 2D models (Ais) after the model title
    expected = output_dir / f"{name}__{feature}.mrc"
    if not expected.exists():
        candidates = sorted(glob.glob(str(output_dir / f"{name}__*.mrc")))
        if not candidates:
            raise RuntimeError(f"easymode segment ({feature}) produced no output, please check the logs for errors")
        expected = Path(candidates[0])

    segmentation = _from_easymode_volume(expected)

    shutil.rmtree(input_dir, ignore_errors=True)
    shutil.rmtree(output_dir, ignore_errors=True)
    return segmentation


def filter_connected_components(cmask, parameters, prefix="tomo_mem"):
    """Connected-component and z-slab filtering of a binary mask (same rules as MemBrain/Tardis)."""
    from skimage.measure import label

    connected_map = parameters.get(f"{prefix}_connected_map", "none")
    z_thickness = parameters.get(f"{prefix}_connected_map_z_thickness", -1)

    if connected_map == "none" and z_thickness == -1:
        return cmask

    label_ids = label(cmask, connectivity=2)

    if z_thickness != -1:
        if not (0.0 <= z_thickness <= parameters["tomo_rec_thickness"]):
            raise ValueError(f"z_thickness must be between 0 and {parameters['tomo_rec_thickness']}.")
        z_thickness /= float(parameters["tomo_rec_binning"])
        zlen = label_ids.shape[1]
        z0 = int((zlen - z_thickness) / 2)
        z1 = zlen - z0
        outside = np.ones(label_ids.shape, dtype=bool)
        outside[:, z0:z1, :] = False
        bad_labels = np.unique(label_ids[outside])
        bad_labels = bad_labels[bad_labels != 0]
        if bad_labels.size:
            cmask[np.isin(label_ids, bad_labels)] = 0
            label_ids = label(cmask, connectivity=2)

    sizes = np.bincount(label_ids.ravel())
    indexes_by_size = np.argsort(sizes)[::-1]

    if connected_map == "number":
        clean = np.zeros_like(cmask, dtype="uint8")
        first = 1 + parameters[f"{prefix}_connected_min_number"]
        last = min(len(sizes), first + parameters[f"{prefix}_connected_max_number"])
        logger.info(f"Keeping {parameters[f'{prefix}_connected_max_number']} largest components after {parameters[f'{prefix}_connected_min_number']}")
        for i in range(first, last):
            clean[label_ids == indexes_by_size[i]] = 1
        return clean
    elif connected_map == "size":
        clean = np.zeros_like(cmask, dtype="uint8")
        logger.info(f"Removing areas smaller than {parameters[f'{prefix}_connected_thres']}")
        for i in range(1, len(sizes)):
            if sizes[i] > parameters[f"{prefix}_connected_thres"]:
                clean[label_ids == i] = 1
        return clean
    return cmask


def run_easymode_segmentation(name, parameters, working_path=None, project_path=None):
    """Entry point for the tomogram segmentation block (tomo_mem_method = easymode).

    Writes {name}_seg.rec (binary mask) and, optionally, {name}_scores.rec (probabilities).
    """
    if working_path is None:
        working_path = Path.cwd()

    input_rec = find_input_tomogram(name, parameters.get("tomo_mem_use_denoised"), project_path)
    logger.info(f"Using {input_rec} as input for easymode segmentation")

    segmentation = easymode_segment(
        name,
        input_rec,
        feature=parameters.get("tomo_mem_easymode_feature", "membrane"),
        parameters=parameters,
        working_path=working_path,
        tta=parameters.get("tomo_mem_easymode_tta", 2),
        version=parameters.get("tomo_mem_easymode_version", "default"),
        xla=parameters.get("tomo_mem_easymode_xla", False),
        model=parameters.get("tomo_mem_easymode_model"),
    )
    pixel_size = tomogram_pixel_size(parameters)

    if parameters.get("tomo_mem_store_probabilities"):
        _write_rec((segmentation / EASYMODE_MAX_VALUE).astype(np.float32), f"{name}_scores.rec", pixel_size)

    threshold = float(parameters.get("tomo_mem_easymode_threshold", 0.5)) * EASYMODE_MAX_VALUE
    cmask = (segmentation > threshold).astype("uint8")
    cmask = filter_connected_components(cmask, parameters)

    output = f"{name}_seg.rec"
    _write_rec(cmask.astype("uint8"), output, pixel_size)
    return output


#########################################################################################
# Picking

def _publish_segmentation(name, seg_rec, project_path):
    """Copy a segmentation and its previews to the project folder (mrc/*_seg.rec, webp/*_seg*.webp)."""
    from pyp.analysis import plot

    plot.tomo_slicer_gif(seg_rec, name + "_seg.webp", True)
    os.makedirs(os.path.join(project_path, "mrc"), exist_ok=True)
    shutil.copy2(seg_rec, os.path.join(project_path, "mrc", name + "_seg.rec"))
    os.makedirs(os.path.join(project_path, "webp"), exist_ok=True)
    for pattern in ("_seg_rec.webp", "_seg_sides.webp", "_seg.webp", "_seg_mid.webp"):
        if os.path.exists(name + pattern):
            shutil.copy2(name + pattern, os.path.join(project_path, "webp", name + pattern))


def run_easymode_pick(name, parameters, project_path, binning, working_path=None):
    """Entry point for the easymode particle picking block (tomo-easymode-eval).

    Segments the selected feature and picks particles in the resulting volume using ``easymode pick``.
    Returns coordinates as an array of [x, y, z] in unbinned pixels (nextPYP convention:
    y along the tilt axis, z along the beam).
    """
    if working_path is None:
        working_path = Path.cwd()
    working_path = Path(working_path)

    feature = parameters.get("detect_easymode_feature", "ribosome")
    input_rec = find_input_tomogram(name, parameters.get("detect_easymode_use_denoised"), project_path, parameters)
    logger.info(f"Using {input_rec} as input for easymode picking ({feature})")

    segmentation = easymode_segment(
        name,
        input_rec,
        feature=feature,
        parameters=parameters,
        working_path=working_path,
        tta=parameters.get("detect_easymode_tta", 2),
        version=parameters.get("detect_easymode_version", "default"),
        xla=parameters.get("detect_easymode_xla", False),
        model=parameters.get("detect_easymode_model"),
    )
    pixel_size = tomogram_pixel_size(parameters)

    # keep the segmentation for display and downstream use (e.g. as source of surface normals)
    if parameters.get("detect_easymode_keep_segmentation"):
        seg_rec = f"{name}_seg.rec"
        _write_rec((segmentation > float(parameters.get("detect_easymode_threshold", 128))).astype("uint8"), seg_rec, pixel_size)
        _publish_segmentation(name, seg_rec, project_path)

    # easymode pick reads <tomo>__<feature>.mrc files in [depth, y, x] order
    seg_dir = working_path / "easymode_pick_in"
    out_dir = working_path / "easymode_pick_out"
    for folder in (seg_dir, out_dir):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
    seg_mrc = seg_dir / f"{name}__{feature}.mrc"
    with mrcfile.new(seg_mrc, overwrite=True) as m:
        m.set_data(np.ascontiguousarray(np.swapaxes(np.clip(segmentation, 0, 255), 0, 1)).astype(np.uint8))
        m.voxel_size = pixel_size
    del segmentation

    # Call Ais directly with the command easymode pick builds internally: easymode does not expose
    # Ais' edge margin, and easymode 1.2.6 crashes after picking when --no_tomostar is used.
    # spacing is in A, size in A^3; both use the voxel size from the header.
    options = (
        f"-threshold {parameters.get('detect_easymode_threshold', 128)} "
        f"-spacing {parameters.get('detect_easymode_spacing', 100.0)} "
        f"-size {parameters.get('detect_easymode_size', 10.0)} "
        f"-b {max(1, int(parameters.get('detect_easymode_binning', 2)))} "
        f"-p {max(1, min(os.cpu_count() or 1, 32))} "
        f"-min-particles {parameters.get('detect_easymode_min_particles', 0)} "
        f"-m {max(0, int(parameters.get('detect_easymode_margin', 16)))}"
    )
    if parameters.get("detect_easymode_filament"):
        options += (
            f" -filament -length {parameters.get('detect_easymode_length', 500.0)}"
            f" --twist {parameters.get('detect_easymode_twist', 0.0)}"
        )
    if parameters.get("detect_easymode_centroid"):
        options += " -centroid"

    home = _setup_home(working_path)
    command = (
        f"{get_easymode_path(home)}ais pick -t {feature} "
        f"-d {seg_dir} -ou {out_dir} {options}"
    )
    local_run.stream_shell_command(command)

    star_files = sorted(glob.glob(str(out_dir / f"*__{feature}_coords.star")))
    coordinates = np.empty((0, 3), dtype=float)
    if star_files:
        results = pyp_metadata.parse_star(star_files[0])
        if len(results):
            # easymode/Ais coordinates are voxel indices of the segmentation volume ([depth, y, x] order):
            # rlnCoordinateX -> x, rlnCoordinateY -> y (tilt axis), rlnCoordinateZ -> depth
            coordinates = results[["rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ"]].to_numpy(dtype="float")
            # Ais bins the segmentation by b before picking and reports binned index * b, i.e. the first
            # voxel of each bin rather than its centre; shift by (b - 1) / 2 to recentre the picks
            # (applies to both blob and filament picking)
            ais_binning = max(1, int(parameters.get("detect_easymode_binning", 2)))
            coordinates += (ais_binning - 1) / 2.0
            coordinates *= binning
    else:
        logger.warning(f"easymode pick found no {feature} particles in {name}")

    shutil.rmtree(seg_dir, ignore_errors=True)
    shutil.rmtree(out_dir, ignore_errors=True)
    logger.info(f"easymode found {coordinates.shape[0]} {feature} particles")
    return coordinates
