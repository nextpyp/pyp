"""Miss-alignment train/infer wrappers for native nextPYP tilt-series workflows.

Stages Warp assets from upstream Pre-processing pickles, runs the miss-alignment
CLI, and converts refined Warp XML geometry to rigid IMOD ``.xf`` / ``.tlt``
files that the native CTF / reconstruction path already understands.
"""

import math
import os
import shutil
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np

from pyp.postprocess import warptools
from pyp.system import local_run, project_params
from pyp.system.logging import logger
from pyp.system.utils import get_gpu_ids, get_missalign_path


MISSALIGN_DIR = Path("missalign")
MISSALIGN_CONFIG = MISSALIGN_DIR / "config.yaml"
MISSALIGN_ALIGNMENTS = Path("ali")
WARP_TILTSERIES = warptools.WARP_TILTSERIES_DIR

# easymode pretrained checkpoints (miss-alignment 0.2.0 has no built-in download).
PRETRAINED_MODELS_URL = (
    "https://huggingface.co/mgflast/easymode-v2/resolve/main/"
    "missalignment/easymode_missalignment.zip"
)
PRETRAINED_MODELS_DIRNAME = "easymode_missalignment"
# Read-only seed baked into the image by apptainer/pixi-envs.sh (not a runtime cache).
BAKED_PRETRAINED_ROOT = Path("/opt/pyp/cache/miss-alignment")
N_PRETRAINED_ITERS = 8


def _missalign_cache_dir() -> Path:
    """Writable staging root for pretrained models (under ``$PYP_SCRATCH``)."""
    if os.environ.get("MISS_ALIGNMENT_CACHE_DIR"):
        return Path(os.environ["MISS_ALIGNMENT_CACHE_DIR"])
    scratch = os.environ.get("PYP_SCRATCH")
    if scratch:
        return Path(scratch) / "miss-alignment"
    return Path(tempfile.gettempdir()) / "miss-alignment"


def _pretrained_models_complete(model_dir: Path) -> bool:
    return all(
        (model_dir / f"iter{i}" / "model.ckpt").is_file()
        for i in range(1, N_PRETRAINED_ITERS + 1)
    )


def ensure_pretrained_models(cache_dir: Optional[Path] = None) -> Path:
    """Return path to easymode ``iterN/model.ckpt`` tree under writable scratch.

    Stages into ``$PYP_SCRATCH/miss-alignment`` (or ``MISS_ALIGNMENT_CACHE_DIR``).
    Seeds from the image-baked copy under ``/opt/pyp/cache/miss-alignment`` when
    present; otherwise downloads. ``/opt`` is not used as the runtime location.
    """
    staging_root = Path(cache_dir) if cache_dir is not None else _missalign_cache_dir()
    staged = staging_root / PRETRAINED_MODELS_DIRNAME
    if _pretrained_models_complete(staged):
        return staged.resolve()

    baked = BAKED_PRETRAINED_ROOT / PRETRAINED_MODELS_DIRNAME
    if _pretrained_models_complete(baked):
        staging_root.mkdir(parents=True, exist_ok=True)
        if staged.exists():
            shutil.rmtree(staged)
        logger.info("Staging pretrained miss-alignment models from %s to %s", baked, staged)
        shutil.copytree(baked, staged)
        return staged.resolve()

    # Last resort: project-local missalign/ (shared filesystem, survives the job).
    project_local = MISSALIGN_DIR / PRETRAINED_MODELS_DIRNAME
    if _pretrained_models_complete(project_local):
        return project_local.resolve()

    last_error = None
    for root in (staging_root, MISSALIGN_DIR):
        archive = root / f"{PRETRAINED_MODELS_DIRNAME}.zip"
        model_dir = root / PRETRAINED_MODELS_DIRNAME
        try:
            root.mkdir(parents=True, exist_ok=True)
            logger.info("Downloading pretrained miss-alignment models to %s", root)
            urllib.request.urlretrieve(PRETRAINED_MODELS_URL, archive)
            with zipfile.ZipFile(archive, "r") as zf:
                zf.extractall(root)
            if _pretrained_models_complete(model_dir):
                return model_dir.resolve()
            last_error = RuntimeError(f"archive incomplete after extract at {model_dir}")
        except Exception as exc:
            last_error = exc
        finally:
            if archive.is_file():
                try:
                    archive.unlink()
                except OSError:
                    pass

    raise RuntimeError(
        "Pretrained miss-alignment models could not be staged under "
        f"{staging_root} ({last_error}). Rebuild the container so pixi-envs bakes "
        f"them under {baked}, or turn off Use pretrained models and point Model "
        "run directory at a finished train run."
    )


def resolve_model_run_directory(parameters) -> Path:
    """Resolve ``model_run_directory`` for miss-alignment 0.2.0 infer configs."""
    use_pretrained = parameters.get("tomo_missalign_use_pretrained", True)
    model_run = project_params.resolve_path(parameters.get("tomo_missalign_model_run") or "")
    if use_pretrained:
        return ensure_pretrained_models()
    if not model_run:
        raise ValueError(
            "Model run directory is required when Use pretrained models is off"
        )
    model_path = Path(model_run)
    if not model_path.is_dir():
        raise FileNotFoundError(f"Model run directory not found: {model_path}")
    return model_path.resolve()


def _gpu_id_list(parameters):
    raw = get_gpu_ids(parameters)
    if raw in (None, "", "none"):
        return ["0"]
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    text = str(raw).strip().replace(",", " ")
    return [part for part in text.split() if part] or ["0"]


def _parse_device_list(value, fallback):
    if not value:
        return fallback
    return [part.strip() for part in str(value).replace(" ", "").split(",") if part.strip()]


def _ensure_dirs():
    MISSALIGN_DIR.mkdir(parents=True, exist_ok=True)
    MISSALIGN_ALIGNMENTS.mkdir(parents=True, exist_ok=True)
    WARP_TILTSERIES.mkdir(parents=True, exist_ok=True)


def _require_upstream_tilt_stacks(parameters):
    """Fail early, when Pre-processing did not save its tilt-series.

    MissAlign reads the full-resolution tilt-series (``mrc/<name>.mrc``), which
    Pre-processing writes only when 'Save frame averages' is on. Without this
    check every series is skipped and the run fails with a generic error.
    """
    preprocess_root = warptools._find_native_preprocess_root(parameters)
    if preprocess_root is None:
        return
    imagelist = warptools._read_native_imagelist(parameters)
    missing = [
        name for name in imagelist
        if not (Path(preprocess_root) / "mrc" / f"{name}.mrc").exists()
    ]
    if not missing:
        return
    shown = ", ".join(missing[:5]) + (f" (and {len(missing) - 5} more)" if len(missing) > 5 else "")
    upstream = project_params.load_parameters(str(preprocess_root))
    if isinstance(upstream, dict) and upstream.get("movie_save_averages"):
        fix = (
            "'Save frame averages' is already on there, so check that the "
            "Pre-processing run finished for these tilt-series."
        )
    else:
        fix = (
            "Enable 'Save frame averages' (movie_save_averages) in the upstream "
            "Pre-processing block, re-run it, then re-run this block."
        )
    raise RuntimeError(
        f"MissAlign needs the full-resolution tilt-series from Pre-processing, but "
        f"{len(missing)} of {len(imagelist)} are missing from {preprocess_root}/mrc/: {shown}. "
        + fix
    )


def stage_warp_assets_from_native(parameters):
    """Build ``warp/warp_tiltseries`` from upstream native Pre-processing metadata."""
    _require_upstream_tilt_stacks(parameters)  # NOTE: Check required files.
    _ensure_dirs()
    settings = warptools.generate_native_warp_assets(parameters)
    if settings is None:
        raise RuntimeError(
            "Failed to generate Warp assets from native Pre-processing. "
            "Confirm the upstream block produced pkl/ and mrc/ for each tilt-series."
        )
    # Preprocess .xf can be slightly non-orthogonal; snap rather than require
    # the strict residual used by Warp particle export. Always start from the
    # upstream alignment: this block's own pkl/ holds the previous run's result.
    warptools._stage_native_imod_alignments(
        parameters, require_rigid=False, upstream_only=True
    )
    warptools._import_native_alignments_to_warp(parameters)
    update_warp_xml_geometry(parameters)
    # miss-alignment looks for *.xml in the training/data directory; those live
    # under warp/warp_tiltseries/, not the warp/ root that holds the settings file.
    return WARP_TILTSERIES.resolve()


def update_warp_xml_geometry(parameters):
    """Set tomogram / image shape and pixel size on each Warp XML (miss-alignment prep)."""
    pixel = float(parameters.get("scope_pixel") or 0)
    if pixel <= 0:
        raise ValueError("scope_pixel is required to prepare miss-alignment XML geometry")

    thickness = int(parameters.get("tomo_rec_thickness") or 2048)
    binning = float(parameters.get("tomo_rec_binning") or 1.0)
    tomo_z = max(1, int(round(thickness / binning)))

    xml_paths = sorted(WARP_TILTSERIES.glob("*.xml"))
    if not xml_paths:
        raise FileNotFoundError(f"No Warp XML files found under {WARP_TILTSERIES}")

    for xml_path in xml_paths:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        # Pixel size (Å)
        if "PixelSize" in root.attrib:
            root.set("PixelSize", str(pixel))
        for node in root.findall(".//*[@Name='PixelSize']"):
            node.set("Value", str(pixel))

        # Image dimensions from first movie path if present, else leave existing
        size_x = root.get("SizeX") or root.get("ImageWidth")
        size_y = root.get("SizeY") or root.get("ImageHeight")
        if size_x and size_y:
            try:
                sx, sy = int(float(size_x)), int(float(size_y))
                tomo_x = max(1, int(round(sx / binning)))
                tomo_y = max(1, int(round(sy / binning)))
                root.set("DimensionsX", str(tomo_x))
                root.set("DimensionsY", str(tomo_y))
                root.set("DimensionsZ", str(tomo_z))
                for name, value in (
                    ("DimensionsX", tomo_x),
                    ("DimensionsY", tomo_y),
                    ("DimensionsZ", tomo_z),
                ):
                    for node in root.findall(f".//*[@Name='{name}']"):
                        node.set("Value", str(value))
            except ValueError:
                logger.warning("Could not parse image size in %s", xml_path)

        tree.write(xml_path, encoding="utf-8", xml_declaration=True)

    logger.info("Updated Warp XML geometry for %d tilt-series", len(xml_paths))


def _shared_general_settings(parameters, data_directory: Path):
    return {
        "data_directory": str(data_directory.resolve()),
        "apply_ctf": bool(parameters.get("tomo_missalign_apply_ctf", False)),
        "iteration_settings": [
            {"downsample": 3, "alignment": "anchoring"},
            {"downsample": 2, "alignment": "anchoring"},
            {"downsample": 1, "alignment": "global"},
            {"downsample": 1, "alignment": "global"},
            {"downsample": 1, "alignment": [3, 3]},
            {"downsample": 1, "alignment": [3, 3]},
            {"downsample": 1, "alignment": [3, 3]},
            {"downsample": 1, "alignment": [3, 3]},
        ],
        "seed": 45132,
    }


def _alignment_settings(parameters):
    return {
        "patch_size": int(parameters.get("tomo_missalign_patch_size") or 96),
        "patch_overlap": float(parameters.get("tomo_missalign_patch_overlap") or 0.1),
        "batch_size": int(parameters.get("tomo_missalign_batch_size") or 32),
    }


def _inference_config_dict(parameters, data_directory: Path):
    # miss-alignment 0.2.0 requires model_run_directory in the config (no CLI override /
    # built-in pretrained path). Pretrained easymode weights are resolved separately.
    general = _shared_general_settings(parameters, data_directory)
    general["model_run_directory"] = str(resolve_model_run_directory(parameters))
    return {
        "general": general,
        "tilt_series_alignment": _alignment_settings(parameters),
    }


def _train_config_dict(parameters, data_directory: Path):
    general = _shared_general_settings(parameters, data_directory)
    general["training_directory"] = str(data_directory.resolve())
    cfg = {
        "general": general,
        "tilt_series_alignment": _alignment_settings(parameters),
    }
    cfg["model_training"] = {
        "model_architecture": "default",
        "model_checkpoint": None,
        "loss_margin": 0.5,
        "learning_rate": 1.0e-3,
        "weight_decay": 1.0e-4,
        "max_epochs_per_iteration": 30,
        "warmup_steps": 500,
        "multistep_lr_scheduler": {"milestones": [5, 15], "gamma": 0.5},
    }
    cfg["data_loading"] = {
        "batch_size": int(parameters.get("tomo_missalign_batch_size") or 32),
        "patch_size": int(parameters.get("tomo_missalign_patch_size") or 96),
        "steps_per_epoch": 1000,
    }
    cfg["shift_generation"] = {
        "trajectory_probability": 0.5,
        "trajectory_max_shift": 10.0,
        "jitter_probability": 0.5,
        "jitter_max_std": 2.0,
        "outlier_probability": 0.5,
        "outlier_max_shift": 20.0,
        "fracture_probability": 0.5,
        "fracture_max_shift": 20.0,
    }
    return cfg


def _format_iteration_settings(settings):
    lines = []
    for item in settings:
        alignment = item["alignment"]
        if isinstance(alignment, list):
            alignment_txt = f"[{alignment[0]}, {alignment[1]}]"
        else:
            alignment_txt = alignment
        lines.append(
            f"  - {{ downsample: {item['downsample']}, alignment: {alignment_txt} }}"
        )
    return "\n".join(lines)


def _write_infer_config_yaml(cfg, path: Path):
    general = cfg["general"]
    align = cfg["tilt_series_alignment"]
    text = f"""general:
  data_directory: {general['data_directory']}
  model_run_directory: {general['model_run_directory']}
  apply_ctf: {str(bool(general['apply_ctf']))}
  iteration_settings:
{_format_iteration_settings(general['iteration_settings'])}
  seed: {general['seed']}

tilt_series_alignment:
  patch_size: {align['patch_size']}
  patch_overlap: {align['patch_overlap']}
  batch_size: {align['batch_size']}
"""
    path.write_text(text, encoding="utf-8")


def _write_train_config_yaml(cfg, path: Path):
    general = cfg["general"]
    align = cfg["tilt_series_alignment"]
    mt = cfg["model_training"]
    dl = cfg["data_loading"]
    sg = cfg["shift_generation"]
    text = f"""general:
  training_directory: {general['training_directory']}
  apply_ctf: {str(bool(general['apply_ctf']))}
  iteration_settings:
{_format_iteration_settings(general['iteration_settings'])}
  seed: {general['seed']}

model_training:
  model_architecture: '{mt['model_architecture']}'
  model_checkpoint: null
  loss_margin: {mt['loss_margin']}
  learning_rate: {mt['learning_rate']}
  weight_decay: {mt['weight_decay']}
  max_epochs_per_iteration: {mt['max_epochs_per_iteration']}
  warmup_steps: {mt['warmup_steps']}
  multistep_lr_scheduler:
    milestones: {mt['multistep_lr_scheduler']['milestones']}
    gamma: {mt['multistep_lr_scheduler']['gamma']}

data_loading:
  batch_size: {dl['batch_size']}
  patch_size: {dl['patch_size']}
  steps_per_epoch: {dl['steps_per_epoch']}

shift_generation:
  trajectory_probability: {sg['trajectory_probability']}
  trajectory_max_shift: {sg['trajectory_max_shift']}
  jitter_probability: {sg['jitter_probability']}
  jitter_max_std: {sg['jitter_max_std']}
  outlier_probability: {sg['outlier_probability']}
  outlier_max_shift: {sg['outlier_max_shift']}
  fracture_probability: {sg['fracture_probability']}
  fracture_max_shift: {sg['fracture_max_shift']}

tilt_series_alignment:
  patch_size: {align['patch_size']}
  patch_overlap: {align['patch_overlap']}
  batch_size: {align['batch_size']}
"""
    path.write_text(text, encoding="utf-8")


def write_config(parameters, mode: str, data_directory: Optional[Path] = None):
    _ensure_dirs()
    data_directory = data_directory or WARP_TILTSERIES
    if mode == "train":
        cfg = _train_config_dict(parameters, data_directory)
        _write_train_config_yaml(cfg, MISSALIGN_CONFIG)
    else:
        cfg = _inference_config_dict(parameters, data_directory)
        _write_infer_config_yaml(cfg, MISSALIGN_CONFIG)
    return MISSALIGN_CONFIG


def _prepare_stacks_arg(parameters):
    value = parameters.get("tomo_missalign_prepare_stacks", 10.0)
    return f"--prepare-stacks {float(value)}"


def _start_iteration_arg(parameters):
    start = int(parameters.get("tomo_missalign_start_at_iteration") or 0)
    return f"--start-at-iteration {start}"


def run_missalign_infer(parameters):
    """Stage Warp assets and run ``miss-alignment infer`` for the whole dataset."""
    data_dir = stage_warp_assets_from_native(parameters)
    # 0.2.0 reads data_directory / model_run_directory only from the config file
    # (no --data-directory / --model-run-directory CLI flags).
    config_path = write_config(parameters, mode="infer", data_directory=data_dir)

    cmd = (
        f"{get_missalign_path()}"
        f"miss-alignment infer "
        f"--config-file {config_path.resolve()} "
        f"{_prepare_stacks_arg(parameters)} "
        f"{_start_iteration_arg(parameters)}"
    )

    logger.info("Running miss-alignment infer on %s", data_dir)
    proc = local_run.stream_shell_command(cmd)
    local_run.require_shell_success(proc, cmd)

    exported = export_rigid_alignments_from_warp(parameters)
    logger.info("Exported rigid alignments for %d tilt-series to %s", len(exported), MISSALIGN_ALIGNMENTS)
    return exported


def run_missalign_train(parameters):
    """Stage Warp assets and run ``miss-alignment train`` for the whole dataset."""
    data_dir = stage_warp_assets_from_native(parameters)
    config_path = write_config(parameters, mode="train", data_directory=data_dir)

    gpus = _gpu_id_list(parameters)
    training_devices = ",".join(
        _parse_device_list(parameters.get("tomo_missalign_training_devices"), gpus[:1] or ["0"])
    )
    reconstruction_devices = ",".join(
        _parse_device_list(
            parameters.get("tomo_missalign_reconstruction_devices"),
            gpus * 3 if gpus else ["0", "0", "0"],
        )
    )
    dataloaders = int(parameters.get("tomo_missalign_dataloaders_per_trainer") or 5)

    model_out = MISSALIGN_DIR / "model_run"
    model_out.mkdir(parents=True, exist_ok=True)

    cmd = (
        f"{get_missalign_path()}"
        f"miss-alignment train "
        f"--config-file {config_path.resolve()} "
        f"--training-devices {training_devices} "
        f"--reconstruction-devices {reconstruction_devices} "
        f"--dataloaders-per-trainer {dataloaders} "
        f"{_prepare_stacks_arg(parameters)} "
        f"{_start_iteration_arg(parameters)}"
    )
    logger.info("Running miss-alignment train on %s", data_dir)

    # keep the block's training plots current while the (hours-long) run goes on
    import time

    last_refresh = [time.monotonic()]
    last_sent = [None]

    def refresh_metrics(_line):
        now = time.monotonic()
        if now - last_refresh[0] >= 120:
            last_refresh[0] = now
            last_sent[0] = send_missalign_training_metrics(last_sent=last_sent[0])
        return True

    proc = local_run.stream_shell_command(cmd, observer=refresh_metrics)
    send_missalign_training_metrics(last_sent=last_sent[0])
    local_run.require_shell_success(proc, cmd)

    # Point a stable model_run path at the training directory (iteration checkpoints live there).
    marker = model_out / "training_directory.txt"
    marker.write_text(str(data_dir.resolve()) + "\n", encoding="utf-8")
    logger.info("MissAlign train finished; model run directory: %s", data_dir)
    return data_dir


def _axis_angle_to_xf_row(axis_angle_deg, offset_x_px, offset_y_px):
    """Build one IMOD ``.xf`` row from a Warp axis angle (degrees) and axis offset (pixels).

    Warp's ``AxisOffsetX/Y`` is expressed in the raw (unrotated) image frame,
    whereas IMOD's ``dx, dy`` are applied after the rotation ``A``. The inverse of
    WarpTools ``ts_import_alignments`` is therefore ``d = -A @ offset``.
    """
    theta = math.radians(float(axis_angle_deg))
    c, s = math.cos(theta), math.sin(theta)
    ox, oy = float(offset_x_px), float(offset_y_px)
    dx = -(c * ox + s * oy)
    dy = -(-s * ox + c * oy)
    # IMOD xf: a11 a12 a21 a22 dx dy
    return [c, s, -s, c, dx, dy]


def warp_xml_to_rigid_xf_tlt(xml_path: Path, pixel_size_a: float):
    """Convert Warp XML to rigid IMOD alignments (local warps flattened).

    Uses ``Angles``, ``AxisAngle``, and ``AxisOffsetX/Y`` (Å → pixels). Non-zero
    local volume warps are ignored for nextPYP / IMOD compatibility.
    """
    root = ET.parse(xml_path).getroot()
    angles = np.fromstring(root.findtext("Angles", "") or "", sep=" ")
    if angles.size == 0:
        raise ValueError(f"No tilt angles in {xml_path}")

    count = len(angles)
    axis = np.fromstring(root.findtext("AxisAngle", "") or "", sep=" ")
    offset_x = np.fromstring(root.findtext("AxisOffsetX", "") or "", sep=" ")
    offset_y = np.fromstring(root.findtext("AxisOffsetY", "") or "", sep=" ")

    if axis.size == 0:
        axis = np.zeros(count)
    if offset_x.size == 0:
        offset_x = np.zeros(count)
    if offset_y.size == 0:
        offset_y = np.zeros(count)

    if not (len(axis) == len(offset_x) == len(offset_y) == count):
        n = min(count, len(axis), len(offset_x), len(offset_y))
        logger.warning(
            "Truncating geometry in %s to %d tilts (angles=%d axis=%d ox=%d oy=%d)",
            xml_path.name,
            n,
            count,
            len(axis),
            len(offset_x),
            len(offset_y),
        )
        angles, axis, offset_x, offset_y = angles[:n], axis[:n], offset_x[:n], offset_y[:n]
        count = n

    if pixel_size_a <= 0:
        raise ValueError("pixel_size_a must be positive")

    # Flatten local warps: warn once if present
    for tag in (
        "GridVolumeWarpX",
        "GridVolumeWarpY",
        "GridVolumeWarpZ",
        "GridAngleX",
        "GridAngleY",
        "GridAngleZ",
    ):
        if any(abs(float(node.get("Value", 0))) > 0 for node in root.findall(f"{tag}/Node")):
            logger.warning(
                "Flattening non-zero %s in %s to rigid .xf for native nextPYP",
                tag,
                xml_path.name,
            )
            break

    xf = np.array(
        [
            _axis_angle_to_xf_row(a, ox / pixel_size_a, oy / pixel_size_a)
            for a, ox, oy in zip(axis, offset_x, offset_y)
        ],
        dtype=float,
    )
    return xf, angles.astype(float)


def _iteration_dirs(warp_tiltseries: Path = WARP_TILTSERIES):
    """``iterN`` snapshot folders written by miss-alignment, in numeric order."""
    found = []
    for folder in warp_tiltseries.glob("iter*"):
        suffix = folder.name[len("iter"):]
        if folder.is_dir() and suffix.isdigit():
            found.append((int(suffix), folder))
    return [folder for _, folder in sorted(found)]


def _latest_iteration_xml(series_name: str) -> Optional[Path]:
    """Prefer the last miss-alignment iteration snapshot XML if present."""
    iters = _iteration_dirs()
    for folder in reversed(iters):
        candidate = folder / f"{series_name}.xml"
        if candidate.is_file():
            return candidate
    top = WARP_TILTSERIES / f"{series_name}.xml"
    return top if top.is_file() else None


def fit_specimen_translation(ref_xf, xf, tilt_angles_deg):
    """Fit the rigid 3D specimen translation that separates two IMOD alignments.

    After the ``.xf`` rotation the tilt axis lies along Y, so translating the
    specimen by ``(dX, dY, dZ)`` moves every aligned projection by
    ``(dX cos(t) + dZ sin(t), dY)``. Returns ``(dX, dY, dZ, predicted)`` in pixels,
    where ``predicted`` is the per-tilt ``(n, 2)`` shift that translation explains.
    """
    ref_xf = np.asarray(ref_xf, dtype=float)
    xf = np.asarray(xf, dtype=float)
    theta = np.radians(np.asarray(tilt_angles_deg, dtype=float).reshape(-1))
    delta = xf[:, 4:6] - ref_xf[:, 4:6]
    design = np.c_[np.cos(theta), np.sin(theta)]
    (d_x, d_z), *_ = np.linalg.lstsq(design, delta[:, 0], rcond=None)
    d_y = float(delta[:, 1].mean())
    predicted = np.c_[design @ np.array([d_x, d_z]), np.full(len(theta), d_y)]
    return float(d_x), d_y, float(d_z), predicted


def keep_upstream_origin(series, xf, tlt, pixel, reference_dir=None):
    """Undo miss-alignment's recentering so tomograms keep the upstream origin.

    miss-alignment re-centres the specimen (mostly in Z) while it refines the
    alignment. A rigid 3D translation does not change reconstruction quality, but
    it moves the tomogram relative to the upstream block, so particle coordinates
    picked or refined upstream would no longer line up. Subtract the best-fitting
    translation relative to the staged input alignment; what remains is
    miss-alignment's actual per-tilt correction.
    """
    reference_dir = Path(reference_dir or warptools.WARP_NATIVE_ALIGNMENTS_DIR)
    ref_path = reference_dir / series / f"{series}.xf"
    if not ref_path.is_file():
        logger.warning(
            "Cannot keep upstream origin for %s: staged input alignment %s not found",
            series,
            ref_path,
        )
        return xf
    ref_xf = np.loadtxt(ref_path, ndmin=2)
    if ref_xf.shape != xf.shape:
        logger.warning(
            "Cannot keep upstream origin for %s: %d staged vs %d refined tilts",
            series,
            len(ref_xf),
            len(xf),
        )
        return xf
    d_x, d_y, d_z, predicted = fit_specimen_translation(ref_xf, xf, tlt)
    corrected = xf.copy()
    corrected[:, 4:6] -= predicted
    remaining = np.linalg.norm(corrected[:, 4:6] - ref_xf[:, 4:6], axis=1)
    logger.info(
        "%s: removed MissAlign recentering dX=%.1f dY=%.1f dZ=%.1f px (%.1f, %.1f, %.1f A); "
        "per-tilt correction kept: median %.2f px, max %.2f px",
        series,
        d_x,
        d_y,
        d_z,
        d_x * pixel,
        d_y * pixel,
        d_z * pixel,
        float(np.median(remaining)),
        float(remaining.max()),
    )
    return corrected


def export_rigid_alignments_from_warp(parameters):
    """Write ``ali/{series}.xf`` and ``ali/{series}.tlt`` from Warp XML."""
    _ensure_dirs()
    pixel = float(parameters.get("scope_pixel") or 0)
    if pixel <= 0:
        raise ValueError("scope_pixel is required to export miss-alignment results")

    exported = []
    for xml_path in sorted(WARP_TILTSERIES.glob("*.xml")):
        # Skip non-series XML sidecars
        if xml_path.name.lower() in ("processed_items.json",):
            continue
        series = xml_path.stem
        source = _latest_iteration_xml(series) or xml_path
        try:
            xf, tlt = warp_xml_to_rigid_xf_tlt(source, pixel)
        except Exception as exc:
            logger.warning("Skipping %s: %s", source, exc)
            continue
        # keep the upstream tomogram origin so particle coordinates line up
        xf = keep_upstream_origin(series, xf, tlt, pixel)
        xf_out = MISSALIGN_ALIGNMENTS / f"{series}.xf"
        tlt_out = MISSALIGN_ALIGNMENTS / f"{series}.tlt"
        np.savetxt(xf_out, xf, fmt="%13.7f")
        np.savetxt(tlt_out, tlt, fmt="%13.7f")
        exported.append(series)
    if not exported:
        raise RuntimeError("miss-alignment produced no convertible tilt-series XML files")
    return exported


def load_missalign_alignments_for_series(
    name: str, working_path: Path | str = ".", project_path: Path | str | None = None
):
    """Copy refined ``.xf`` / ``.tlt`` for one series into the working directory.

    ``ali/`` lives in the project directory, while swarm jobs run from scratch,
    so pass ``project_path`` to resolve it independently of the cwd.
    """
    working_path = Path(working_path)
    candidates = []
    if project_path is not None:
        candidates.append(Path(project_path) / MISSALIGN_ALIGNMENTS)
    candidates.append(MISSALIGN_ALIGNMENTS)
    for folder in candidates:
        xf_src = folder / f"{name}.xf"
        tlt_src = folder / f"{name}.tlt"
        if xf_src.is_file() and tlt_src.is_file():
            break
    else:
        raise FileNotFoundError(
            f"MissAlign alignments not found for {name} under "
            + ", ".join(str(c) for c in candidates)
        )
    xf_dst = working_path / f"{name}.xf"
    tlt_dst = working_path / f"{name}.tlt"
    xf_dst.write_bytes(xf_src.read_bytes())
    tlt_dst.write_bytes(tlt_src.read_bytes())
    rawtlt = working_path / f"{name}.rawtlt"
    if not rawtlt.exists():
        rawtlt.write_bytes(tlt_src.read_bytes())
    return xf_dst, tlt_dst


def _iteration_label(setting) -> str:
    alignment = setting.get("alignment")
    if isinstance(alignment, (list, tuple)):
        alignment = "x".join(str(v) for v in alignment)
    return f"{alignment}, bin {setting.get('downsample', 1)}"


def collect_missalign_loss(name: str, project_path: Path | str | None = None):
    """Summarize miss-alignment's per-iteration optimization loss for one tilt series.

    miss-alignment writes ``warp_tiltseries/iterN/{name}_alignment_loss.json`` for every
    iteration (the top-level copy only holds the last one). Each iteration uses a
    different model checkpoint and binning, so absolute losses are not comparable
    across iterations; what is meaningful is how much each iteration lowered its own
    loss. Returns ``None`` when no loss files exist (e.g. older runs).
    """
    import json

    root = Path(project_path) if project_path is not None else Path(".")
    settings = _shared_general_settings({}, Path("."))["iteration_settings"]
    iterations = []
    for folder in _iteration_dirs(root / WARP_TILTSERIES):
        loss_file = folder / f"{name}_alignment_loss.json"
        if not loss_file.is_file():
            continue
        try:
            data = json.loads(loss_file.read_text())
            values = [float(v) for v in data.get("all_loss_values") or []]
            final = float(data.get("final_loss", values[-1] if values else "nan"))
            initial = values[0] if values else final
            steps = int(data.get("n_optimization_steps", len(values)))
        except (ValueError, TypeError, OSError) as exc:
            logger.warning("Skipping unreadable MissAlign loss file %s: %s", loss_file, exc)
            continue
        if not (math.isfinite(initial) and math.isfinite(final)):
            continue
        index = int(folder.name[len("iter"):])
        label = _iteration_label(settings[index - 1]) if 0 < index <= len(settings) else ""
        iterations.append(
            {
                "iteration": index,
                "label": label,
                "initial": initial,
                "final": final,
                "steps": steps,
            }
        )
    if not iterations:
        return None
    return {
        "iterations": iterations,
        # positive = the optimizer lowered the loss; summed over iterations
        "improvement": float(sum(it["initial"] - it["final"] for it in iterations)),
        "final": iterations[-1]["final"],
        "steps": int(sum(it["steps"] for it in iterations)),
    }


# Lightning tag -> key in the website's MissAlignTrainingIteration
_TRAINING_SCALARS = {
    "train_loss": "trainLoss",
    "triplet_loss": "tripletLoss",
    "precision_reg": "precisionReg",
    "train_score_aligned": "scoreAligned",
    "train_score_misaligned": "scoreMisaligned",
    "mean_precision": "meanPrecision",
}


def _pb_varint(buf, i):
    result = shift = 0
    while True:
        byte = buf[i]
        i += 1
        result |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return result, i


def _pb_fields(buf):
    """Yield (field, wire_type, value) for one serialized protobuf message."""
    i = 0
    while i < len(buf):
        key, i = _pb_varint(buf, i)
        field, wire = key >> 3, key & 7
        if wire == 0:
            value, i = _pb_varint(buf, i)
        elif wire == 1:
            value, i = buf[i : i + 8], i + 8
        elif wire == 5:
            value, i = buf[i : i + 4], i + 4
        elif wire == 2:
            size, i = _pb_varint(buf, i)
            value, i = buf[i : i + size], i + size
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield field, wire, value


def read_tfevents_scalars(path):
    """Read scalar summaries from a TensorBoard event file without tensorboard.

    Returns ``{tag: [(step, value), ...]}``. Only the pieces Lightning's
    TensorBoardLogger writes are decoded: ``Event.step`` (2) and
    ``Event.summary`` (5) -> ``Summary.value`` (1) -> ``tag`` (1) with either
    ``simple_value`` (2) or a float ``TensorProto`` (8). A record still being
    written (truncated tail) is ignored, so this is safe on a live file.
    """
    import struct

    data = Path(path).read_bytes()
    scalars = {}
    i = 0
    while i + 12 <= len(data):
        (size,) = struct.unpack_from("<Q", data, i)
        start = i + 12  # u64 length + u32 length crc
        end = start + size
        if end + 4 > len(data):
            break
        record = data[start:end]
        i = end + 4  # u32 data crc
        try:
            step = 0
            values = []
            for field, wire, value in _pb_fields(record):
                if field == 2 and wire == 0:
                    step = value
                elif field == 5 and wire == 2:
                    for vfield, _, summary_value in _pb_fields(value):
                        if vfield != 1:
                            continue
                        tag = number = None
                        for sfield, swire, svalue in _pb_fields(summary_value):
                            if sfield == 1 and swire == 2:
                                tag = svalue.decode("utf-8", "replace")
                            elif sfield == 2 and swire == 5:
                                number = struct.unpack("<f", svalue)[0]
                            elif sfield == 8 and swire == 2:
                                for tfield, twire, tvalue in _pb_fields(svalue):
                                    if tfield == 5 and twire == 5:
                                        number = struct.unpack("<f", tvalue)[0]
                                    elif tfield == 5 and twire == 2 and len(tvalue) >= 4:
                                        number = struct.unpack_from("<f", tvalue)[0]
                        if tag is not None and number is not None:
                            values.append((tag, float(number)))
        except (ValueError, IndexError, struct.error):
            continue
        for tag, number in values:
            scalars.setdefault(tag, []).append((step, number))
    return scalars


def _training_run_index(version_dir: Path) -> Optional[int]:
    """0-based miss-alignment iteration a lightning_logs/version_N folder trained.

    Checkpoints are named ``{iteration}_epoch=...``; before the first one is saved
    (or if they were pruned) fall back to the version number.
    """
    for ckpt in sorted((version_dir / "checkpoints").glob("*_epoch=*.ckpt")):
        prefix = ckpt.name.split("_", 1)[0]
        if prefix.isdigit():
            return int(prefix)
    suffix = version_dir.name[len("version_"):]
    return int(suffix) if suffix.isdigit() else None


def collect_missalign_training_metrics(project_path: Path | str | None = None):
    """Gather per-iteration training curves for the MissAlign (train) block view.

    Network training: Lightning logs one value per epoch (``steps_per_epoch``
    optimizer steps) of the total loss, its triplet and precision-regularization
    terms, the mean score the network gives to aligned vs. deliberately misaligned
    patches, and the mean predicted precision, plus the learning rate.

    Alignment: after training each iteration's network, miss-alignment refines the
    training tilt-series with it and writes ``iterN/{name}_alignment_loss.json``.

    The output uses the field names of the website's ``MissAlignTrainingMetrics``
    and is sent through ``write_missalign_training_metrics``.
    """
    import json

    root = Path(project_path) if project_path is not None else Path(".")
    warp_root = root / WARP_TILTSERIES
    settings = _shared_general_settings({}, Path("."))["iteration_settings"]

    def label_for(iteration):
        return _iteration_label(settings[iteration - 1]) if 0 < iteration <= len(settings) else ""

    iterations = {}

    def entry(iteration):
        return iterations.setdefault(
            iteration,
            {
                "iteration": iteration,
                "label": label_for(iteration),
                "epochs": [],
                "steps": [],
                **{key: [] for key in _TRAINING_SCALARS.values()},
                "learningRate": [],
                "tiltSeries": [],
            },
        )

    logs = warp_root / "models" / "lightning_logs"
    for version_dir in sorted(logs.glob("version_*")) if logs.is_dir() else []:
        run_index = _training_run_index(version_dir)
        if run_index is None:
            continue
        scalars = {}
        for events in sorted(version_dir.glob("events.out.tfevents.*")):
            try:
                for tag, points in read_tfevents_scalars(events).items():
                    scalars.setdefault(tag, []).extend(points)
            except OSError as exc:
                logger.warning("Skipping unreadable MissAlign event file %s: %s", events, exc)
        losses = sorted(scalars.get("train_loss", []))
        if not losses:
            continue
        item = entry(run_index + 1)
        epoch_at = dict(scalars.get("epoch", []))
        rates = sorted(scalars.get("learning_rate", []))
        for tag, key in _TRAINING_SCALARS.items():
            by_step = dict(scalars.get(tag, []))
            item[key] = [by_step.get(step, float("nan")) for step, _ in losses]
        for index, (step, _) in enumerate(losses):
            item["steps"].append(int(step))
            item["epochs"].append(int(round(epoch_at.get(step, index))) + 1)
            earlier = [value for s, value in rates if s <= step]
            item["learningRate"].append(earlier[-1] if earlier else float("nan"))

    for folder in _iteration_dirs(warp_root):
        index = int(folder.name[len("iter"):])
        if index <= 0:
            continue
        for loss_file in sorted(folder.glob("*_alignment_loss.json")):
            try:
                data = json.loads(loss_file.read_text())
                values = [float(v) for v in data.get("all_loss_values") or []]
                final = float(data.get("final_loss", values[-1] if values else "nan"))
                initial = values[0] if values else final
                steps = int(data.get("n_optimization_steps", len(values)))
            except (ValueError, TypeError, OSError):
                continue
            if not (math.isfinite(initial) and math.isfinite(final)):
                continue
            name = data.get("tilt_series") or loss_file.name[: -len("_alignment_loss.json")]
            entry(index)["tiltSeries"].append(
                {"name": str(name), "initialLoss": initial, "finalLoss": final, "steps": steps}
            )

    if not iterations:
        return None

    def clean(value):
        # JSON has no NaN; the website treats null as a gap in the curve
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        return value

    return clean(
        {
            "iterations": [iterations[k] for k in sorted(iterations)],
            "totalIterations": len(settings),
        }
    )


def send_missalign_training_metrics(project_path: Path | str | None = None, last_sent: Optional[str] = None):
    """Send the current training curves to the website if they changed.

    Returns the JSON that is now on the website (``last_sent`` when nothing new
    was sent), to pass back on the next call. Never raises: the metrics are a
    convenience and must not fail training.
    """
    import json

    from pyp.system.db_comm import save_missalign_training_metrics_to_website

    try:
        metrics = collect_missalign_training_metrics(project_path)
        if metrics is None:
            return last_sent
        payload = json.dumps(metrics, sort_keys=True)
        if payload == last_sent:
            return last_sent
        if save_missalign_training_metrics_to_website(metrics):
            return payload
    except Exception as exc:
        logger.warning("Could not send MissAlign training metrics: %s", exc)
    return last_sent


def missalign_export_enabled(parameters) -> bool:
    return bool(parameters.get("tomo_missalign_export") or parameters.get("tomo_ali_export"))
