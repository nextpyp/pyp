"""Split-block SVA helpers: force mode, resolve iteration, stage parent 3DAVG."""

from __future__ import annotations

import fcntl
import os
import re
import shutil
from pathlib import Path

from pyp.refine.tomo_avg.sva_protocol import (
    build_sva_protocol,
    volumes_filename,
    write_sva_protocol,
)
from pyp.system import project_params
from pyp.system.logging import logger
from pyp.utils import symlink_relative

SPLIT_REFINE_BLOCKS = ("tomo-sva-align", "tomo_sva_align")
SPLIT_MRA_BLOCKS = ("tomo-sva-mra", "tomo_sva_mra")
_AVERAGE_NAME = re.compile(r"_level_(\d+)_average_(\d{3})(\.[^.]+)?$")
_REFINED_LEVEL = re.compile(r"_refined_level_(\d+)_average_000\.mrc$")
_SPIKE_SERIES = re.compile(r"^(?P<series>.+?)(?:_vir\d+)?_spk\d+\.[^.]+$")
# Printed by MPI_Classification after the reference maps are written, before volumes are aligned.
_MRA_REFERENCE_READY = re.compile(r"Aligning \d+ volumes to \d+ references:")


NEW_BLOCK_MODES = {
    "tomo-sva-center": "0",
    "tomo_sva_center": "0",
    "tomo-sva-classify": "1",
    "tomo_sva_classify": "1",
    "tomo-sva-refine": "2",
    "tomo-sva-align": "2",
    "tomo_sva_align": "2",
    "tomo-sva-mra": "3",
    "tomo_sva_mra": "3",
}

COMMAND_MODES = {
    "svc": "1",
    "svr": "2",
    "svm": "3",
}

_ITERATION_NAME = re.compile(r"iteration_(\d{3})")
_DATASET_SUFFIXES = (
    "_volumes_pre_centered_clean.txt",
    "_original_volumes.txt",
    "_global_average.mrc",
)
_DATASET_ITERATION = re.compile(r"^(.+)_iteration_\d{3}_")


def infer_dataset_from_avg(avg_dir: Path, fallback: str = "") -> str:
    """Read the 3DAVG file prefix when data_set is missing from parent params."""
    if avg_dir.is_dir():
        for item in avg_dir.iterdir():
            for suffix in _DATASET_SUFFIXES:
                if item.name.endswith(suffix):
                    return item.name[: -len(suffix)]
            match = _DATASET_ITERATION.match(item.name)
            if match:
                return match.group(1)
        numbered = next(iter(sorted(avg_dir.glob("*_volumes_pre_centered_clean_*.txt"))), None)
        if numbered is not None:
            return numbered.name.rsplit("_volumes_pre_centered_clean_", 1)[0]
    return fallback


def sva_filter_map_name(dataset, mode, iteration, class_num=None) -> str:
    """MRC that Test_Metric_Filter should apply the current XML settings to."""
    mode = str(mode)
    try:
        iteration = int(iteration)
    except (TypeError, ValueError):
        iteration = 1
    if mode == "0":
        return f"{dataset}_global_average.mrc"
    if mode == "1":
        if iteration == 1:
            return f"{dataset}_global_average.mrc"
        return f"{dataset}_iteration_{iteration - 1:03d}_refined_selected_average_0.mrc"
    if mode == "2":
        return f"{dataset}_iteration_{iteration:03d}_level_{class_num}_average_000.mrc"
    if mode == "3":
        return f"{dataset}_iteration_{iteration:03d}_refined_level_{class_num}_average_000.mrc"
    return ""


def is_split_refine_block(parameters) -> bool:
    return (parameters or {}).get("micromon_block") in SPLIT_REFINE_BLOCKS


def is_split_mra_block(parameters) -> bool:
    return (parameters or {}).get("micromon_block") in SPLIT_MRA_BLOCKS


def _unique_positive_classes(values) -> list[int]:
    seen = set()
    out = []
    for value in values:
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number < 1 or number in seen:
            continue
        seen.add(number)
        out.append(number)
    return out


def _read_selected_classes_file(path: Path) -> list[int]:
    if not path.is_file():
        return []
    nums = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        token = line.strip()
        if token.isdigit():
            nums.append(int(token))
    return _unique_positive_classes(nums)


def resolve_sva_class_selection(parameters, extra_paths=None) -> list[int]:
    """1-based class numbers, reference first.

    Prefer the explicit ``sva_class_selection`` list (legacy refine form). The
    split classify → refine path stores the website selection in
    ``selected_classes.txt`` on this job or its parent.
    """
    raw = (parameters or {}).get("sva_class_selection")
    if raw:
        selected = _unique_positive_classes(str(raw).split(","))
        if selected:
            return selected
    candidates = [Path("selected_classes.txt")]
    for path in extra_paths or []:
        candidates.append(Path(path))
    parent = project_params.primary_data_parent((parameters or {}).get("data_parent"))
    if parent:
        candidates.append(Path(parent) / "selected_classes.txt")
    for path in candidates:
        selected = _read_selected_classes_file(path)
        if selected:
            return selected
    return []


def _rewrite_averages_flags(path: Path, reference_0: int, keep_0: set[int]):
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines(keepends=True)
    if not lines:
        return
    rewritten = []
    class_counter = 0
    for line in lines:
        raw = line.rstrip("\n")
        ending = "\n" if line.endswith("\n") else ""
        if not raw.strip() or raw.startswith("number"):
            rewritten.append(line)
            continue
        parts = raw.split("\t") if "\t" in raw else raw.split()
        if len(parts) < 2:
            rewritten.append(line)
            continue
        if class_counter == reference_0:
            flag = "-1"
        elif class_counter in keep_0:
            flag = "1"
        else:
            flag = "0"
        parts[-2] = flag
        rewritten.append("\t".join(parts) + ending)
        class_counter += 1
    path.write_text("".join(rewritten), encoding="utf-8")


def _rewrite_averages_subset(
    path: Path, selected_1based: list[int], old_level: int, new_level: int
):
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines(keepends=True)
    header = []
    rows = []
    for line in lines:
        raw = line.rstrip("\n")
        ending = "\n" if line.endswith("\n") else ""
        if not raw.strip() or raw.startswith("number"):
            header.append(line)
            continue
        parts = raw.split("\t") if "\t" in raw else raw.split()
        if len(parts) < 2:
            continue
        rows.append((parts, ending))

    by_old = {index: row for index, row in enumerate(rows)}
    rewritten = list(header)
    for new_idx, old_1based in enumerate(selected_1based):
        old_idx = old_1based - 1
        if old_idx not in by_old:
            raise AssertionError(
                f"{path.name} has no class {old_1based} (only {len(rows)} classes)"
            )
        parts, ending = by_old[old_idx]
        parts = list(parts)
        parts[-2] = "-1" if new_idx == 0 else "1"
        match = _AVERAGE_NAME.search(parts[-1])
        if match:
            suffix = match.group(3) or ""
            prefix = parts[-1][: match.start()]
            parts[-1] = f"{prefix}_level_{new_level}_average_{new_idx:03d}{suffix}"
        rewritten.append("\t".join(parts) + ending)
    path.write_text("".join(rewritten), encoding="utf-8")


def _alias_class_average(src: Path, dst: Path):
    if not src.exists() or src == dst:
        return
    _replace_path(dst)
    if src.is_symlink() or src.is_file():
        symlink_relative(src, dst)


def remumber_sva_class_averages(
    avg_dir: Path,
    dataset: str,
    iteration: int,
    selected_1based: list[int],
    old_level: int,
    kind: str = "level",
):
    """Expose selected class averages as a contiguous 0..K-1, level-K set."""
    new_level = len(selected_1based)
    avg_dir = Path(avg_dir)
    suffixes = (".mrc", ".webp")
    for new_idx, old_1based in enumerate(selected_1based):
        old_idx = old_1based - 1
        for suffix in suffixes:
            src = (
                avg_dir
                / f"{dataset}_iteration_{iteration:03d}_{kind}_{old_level}_average_{old_idx:03d}{suffix}"
            )
            dst = (
                avg_dir
                / f"{dataset}_iteration_{iteration:03d}_{kind}_{new_level}_average_{new_idx:03d}{suffix}"
            )
            _alias_class_average(src, dst)
    avg_name = (
        f"{dataset}_iteration_{iteration:03d}_refined_averages.txt"
        if kind == "refined_level"
        else f"{dataset}_iteration_{iteration:03d}_averages.txt"
    )
    averages = avg_dir / avg_name
    if averages.is_file():
        _ensure_writable_copy(averages)
        _rewrite_averages_subset(averages, selected_1based, old_level, new_level)
    return new_level


def apply_sva_refine_class_selection(parameters, avg_dir, dataset, iteration):
    """Mark / remumber the classes chosen on the parent classify block.

    The split refine block copies ``sva_class_num`` from classification, so the
    Classes tab would otherwise list every class. After this runs, the refine
    job's ``sva_class_num`` is the number of selected classes and the 3DAVG
    averages are remumbered to match.
    """
    parameters = parameters or {}
    avg_dir = Path(avg_dir)
    selected = resolve_sva_class_selection(
        parameters,
        extra_paths=[
            avg_dir / "selected_classes.txt",
            avg_dir.parent / "selected_classes.txt",
        ],
    )
    try:
        original_n = int(parameters.get("sva_class_num") or 0)
    except (TypeError, ValueError):
        original_n = 0
    selected = [number for number in selected if original_n < 1 or number <= original_n]
    if not selected:
        logger.warning(
            f"SVA refine found no class selection from the previous block; "
            f"keeping all {original_n or 'available'} classes"
        )
        return []

    keep_0 = {number - 1 for number in selected[1:]}
    reference_0 = selected[0] - 1
    split_refine = is_split_refine_block(parameters)
    remumber = split_refine and original_n > 0 and len(selected) != original_n

    if remumber:
        new_n = remumber_sva_class_averages(
            avg_dir, dataset, iteration, selected, original_n
        )
        parameters["sva_class_num"] = new_n
        parameters["sva_class_selection"] = ",".join(
            str(index + 1) for index in range(new_n)
        )
        (avg_dir.parent / "selected_classes.txt").write_text(
            "\n".join(str(index + 1) for index in range(new_n)) + "\n",
            encoding="utf-8",
        )
        logger.info(
            f"SVA refine using {new_n} of {original_n} classes from the previous block: {selected}"
        )
    else:
        averages = avg_dir / f"{dataset}_iteration_{iteration:03d}_averages.txt"
        if averages.is_file():
            _rewrite_averages_flags(averages, reference_0, keep_0)
        parameters["sva_class_selection"] = ",".join(str(number) for number in selected)
        logger.info(
            f"SVA refine aligning classes {selected[1:] or selected[:1]} to reference {selected[0]}"
        )
    return selected


def _infer_refined_level(avg_dir: Path, dataset: str, iteration: int) -> int | None:
    avg_dir = Path(avg_dir)
    levels = []
    for item in avg_dir.glob(
        f"{dataset}_iteration_{iteration:03d}_refined_level_*_average_000.mrc"
    ):
        match = _REFINED_LEVEL.search(item.name)
        if match:
            levels.append(int(match.group(1)))
    return max(levels) if levels else None


def _ensure_writable_copy(path: Path) -> bool:
    path = Path(path)
    if not path.exists() and not path.is_symlink():
        return False
    if path.is_symlink():
        real = path.resolve()
        path.unlink()
        if real.is_file():
            shutil.copy2(real, path)
            return True
        return False
    return path.is_file()


def _averages_txt_rows(path: Path) -> int:
    if not path.is_file():
        return 0
    count = 0
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("number"):
            continue
        parts = line.split("\t") if "\t" in line else line.split()
        if len(parts) >= 2:
            count += 1
    return count


def _classification_prefix(mrc_name: str) -> str | None:
    marker = "_level_"
    if marker not in mrc_name:
        return None
    return mrc_name.split(marker, 1)[0]


def _bin_holds(path: Path, reference_index: int) -> bool:
    if not path.is_file():
        return False
    try:
        from pyp.refine.tomo_avg.ettk_helper import averages_bin_count

        return averages_bin_count(path) > reference_index
    except (OSError, ValueError):
        return False


def _bin_count(path: Path) -> int | None:
    if not path.is_file():
        return None
    try:
        from pyp.refine.tomo_avg.ettk_helper import averages_bin_count

        return averages_bin_count(path)
    except (OSError, ValueError):
        return None


def _install_regular_copy(src: Path, dest: Path) -> None:
    """Replace ``dest`` with a regular-file copy of ``src``."""
    src_real = Path(src).resolve()
    dest = Path(dest)
    if not src_real.is_file():
        raise FileNotFoundError(src)
    if dest.is_symlink():
        same = dest.resolve() == src_real
        dest.unlink()
        if same:
            shutil.copy2(src_real, dest)
            return
    elif dest.is_file() and dest.resolve() == src_real:
        return
    elif dest.exists():
        dest.unlink()
    shutil.copy2(src_real, dest)


def prepare_mode2_reference(
    avg_dir, dataset, iteration, class_num, selected, *, keep_map: bool
):
    """Make this job's reference map and averages.bin regular files.

    Staging symlinks the class map into one block and can leave ``averages.bin``
    pointing at a shorter file from another. Centering then writes through the
    map link, and the bin patch asks for a class the file does not contain.
    Copies come from the classification the map actually resolves to.
    """
    avg_dir = Path(avg_dir)
    try:
        iteration = int(iteration)
    except (TypeError, ValueError):
        iteration = 1
    selected = [int(number) for number in (selected or [])]
    reference_index = 0 if not selected else selected[0] - 1
    if reference_index < 0:
        raise ValueError(f"reference class {selected[0]} is not a positive class number")

    local_mrc = avg_dir / (
        f"{dataset}_iteration_{iteration:03d}_level_{class_num}_average_{reference_index:03d}.mrc"
    )
    local_bin = avg_dir / f"{dataset}_iteration_{iteration:03d}_averages.bin"
    local_txt = avg_dir / f"{dataset}_iteration_{iteration:03d}_averages.txt"
    if not local_mrc.exists() and not local_mrc.is_symlink():
        raise FileNotFoundError(
            f"Cannot update class {reference_index + 1}: missing {local_mrc.name}"
        )

    real_mrc = local_mrc.resolve()
    prefix = _classification_prefix(real_mrc.name)
    sibling_bin = real_mrc.parent / f"{prefix}_averages.bin" if prefix else None
    sibling_txt = real_mrc.parent / f"{prefix}_averages.txt" if prefix else None

    if _bin_holds(local_bin, reference_index):
        source_bin = local_bin
    elif sibling_bin is not None and _bin_holds(sibling_bin, reference_index):
        source_bin = sibling_bin
        logger.info(
            "SVA refine class %s is outside %s (%s references); using %s",
            reference_index + 1,
            local_bin.name,
            _bin_count(local_bin),
            sibling_bin,
        )
    else:
        raise ValueError(
            f"Class {reference_index + 1} is outside {local_bin.name} "
            f"({_bin_count(local_bin) if local_bin.is_file() else 'missing'} references). "
            f"{local_mrc.name} resolves to {real_mrc}, whose averages.bin has "
            f"{_bin_count(sibling_bin) if sibling_bin is not None else 'no'} references."
        )

    if keep_map:
        if not _ensure_writable_copy(local_mrc):
            raise FileNotFoundError(f"Cannot copy reference map {local_mrc.name}")
    elif local_mrc.is_symlink():
        local_mrc.unlink()

    _install_regular_copy(source_bin, local_bin)

    needs_txt = source_bin is sibling_bin or _averages_txt_rows(local_txt) <= reference_index
    if needs_txt:
        sibling_rows = _averages_txt_rows(sibling_txt) if sibling_txt is not None else 0
        if sibling_txt is not None and sibling_txt.is_file() and sibling_rows > reference_index:
            logger.info(
                "SVA refine using class list %s (%s classes) for reference class %s",
                sibling_txt,
                sibling_rows,
                reference_index + 1,
            )
            # Copy first. write_text follows a symlink and would edit the upstream list.
            _install_regular_copy(sibling_txt, local_txt)
            _rewrite_averages_flags(
                local_txt,
                reference_index,
                {number - 1 for number in selected[1:]},
            )
        elif _averages_txt_rows(local_txt) <= reference_index:
            raise ValueError(
                f"{local_txt.name} has {_averages_txt_rows(local_txt)} classes, "
                f"but the reference is class {reference_index + 1}"
            )

    return str(local_mrc), str(local_bin)


def detach_output_symlinks(avg_dir, dataset, iteration, mode) -> list[str]:
    """Remove staged symlinks that this mode will overwrite.

    The links stay in the parent block. Mode 2 still reads the class averages
    and ``averages.bin``, so only its ``refined`` outputs are detached.
    """
    avg_dir = Path(avg_dir)
    try:
        iteration = int(iteration)
    except (TypeError, ValueError):
        iteration = 1
    mode = str(mode)
    prefix = f"{dataset}_iteration_{iteration:03d}_"
    if mode == "1":
        pattern = prefix + "*"
    elif mode == "2":
        pattern = prefix + "refined*"
    else:
        return []
    if not avg_dir.is_dir():
        return []
    removed = []
    for item in list(avg_dir.glob(pattern)):
        if item.is_symlink():
            item.unlink()
            removed.append(item.name)
    if removed:
        logger.info(
            "Detached %s staged output symlink(s) before mode %s",
            len(removed),
            mode,
        )
    return removed


def tilt_series_name_from_particle(filename: str) -> str:
    """Tilt-series id from a sub-volume filename.

    Extraction writes ``{series}_spk####.rec`` and, for virions,
    ``{series}_vir####_spk####.ext``. Cutting a fixed 13 or 21 characters
    turns ``TS_03_spk0000.rec`` into ``TS_0``, so mode 3 skips every particle.
    """
    name = Path(str(filename)).name
    match = _SPIKE_SERIES.match(name)
    if match:
        return match.group("series")
    if len(name) >= 21 and name[-21:-17] == "_vir":
        return name[:-21]
    if len(name) > 13:
        return name[:-13]
    return name


def _reorder_refined_averages_bin(path: Path, selected_1based: list[int]):
    """Put selected references in slots 0..K-1 so mode 3 reads the include set."""
    path = Path(path)
    if not path.exists() and not path.is_symlink():
        return
    try:
        from pyp.refine.tomo_avg.ettk_helper import (
            patch_averages_bin_average,
            read_average,
        )
    except Exception as exc:
        logger.warning("Could not load averages.bin helper: %s", exc)
        return
    if not _ensure_writable_copy(path):
        return
    try:
        arrays = [read_average(path, old - 1) for old in selected_1based]
        for new_idx, arr in enumerate(arrays):
            patch_averages_bin_average(path, new_idx, arr, path)
    except Exception as exc:
        logger.warning("Could not reorder refined_averages.bin: %s", exc)


def apply_sva_mra_class_selection(parameters, avg_dir, dataset, iteration):
    """Build the mode-3 reference from the refine-block class selection.

    Selected classes are the maps merged into the reference. Every particle
    stays in the volume list so the alignment is not limited to those classes.
    """
    parameters = parameters or {}
    avg_dir = Path(avg_dir)
    selected = resolve_sva_class_selection(
        parameters,
        extra_paths=[
            avg_dir / "selected_classes.txt",
            avg_dir.parent / "selected_classes.txt",
        ],
    )
    try:
        original_n = int(parameters.get("sva_class_num") or 0)
    except (TypeError, ValueError):
        original_n = 0
    file_level = _infer_refined_level(avg_dir, dataset, iteration) or original_n
    selected = [
        number
        for number in selected
        if file_level < 1 or number <= file_level
    ]
    if not selected:
        logger.warning(
            f"SVA MRA found no class selection from the previous block; "
            f"keeping all {file_level or original_n or 'available'} refined classes"
        )
        return []

    if not is_split_mra_block(parameters):
        parameters["sva_class_selection"] = ",".join(str(number) for number in selected)
        return selected

    new_n = remumber_sva_class_averages(
        avg_dir,
        dataset,
        iteration,
        selected,
        file_level,
        kind="refined_level",
    )
    parameters["sva_class_num"] = new_n
    parameters["sva_class_selection"] = ",".join(
        str(index + 1) for index in range(new_n)
    )
    (avg_dir.parent / "selected_classes.txt").write_text(
        "\n".join(str(index + 1) for index in range(new_n)) + "\n",
        encoding="utf-8",
    )
    _reorder_refined_averages_bin(
        avg_dir / f"{dataset}_iteration_{iteration:03d}_refined_averages.bin",
        selected,
    )
    logger.info(
        f"SVA MRA reference uses {new_n} of {file_level or original_n} classes {selected}; "
        f"all particles are aligned"
    )
    return selected


def is_new_sva_block(parameters) -> bool:
    return mode_for_block(parameters) is not None


def mode_for_block(parameters) -> str | None:
    block = (parameters or {}).get("micromon_block")
    return NEW_BLOCK_MODES.get(block)


def force_sva_mode(parameters, command=None) -> str:
    """Force sva_mode for new split blocks / commands. Leave legacy user-selected."""
    parameters = parameters or {}
    if command in COMMAND_MODES:
        parameters["sva_mode"] = COMMAND_MODES[command]
        return parameters["sva_mode"]
    forced = mode_for_block(parameters)
    if forced is not None:
        parameters["sva_mode"] = forced
    return str(parameters.get("sva_mode") or "0")


def parent_sva_info(parameters):
    parent = project_params.primary_data_parent((parameters or {}).get("data_parent"))
    if not parent or not os.path.isdir(parent):
        return None
    parent_params = project_params.load_parameters(parent) or {}
    mode = NEW_BLOCK_MODES.get(parent_params.get("micromon_block"))
    if mode is None and parent_params.get("sva_mode") is not None:
        mode = str(parent_params.get("sva_mode"))
    raw_iter = parent_params.get("sva_refine_iter")
    try:
        parent_iter = int(raw_iter) if raw_iter is not None else None
    except (TypeError, ValueError):
        parent_iter = None
    root = Path(parent)
    return {
        "root": root,
        "params": parent_params,
        "mode": mode,
        "iter": parent_iter,
        "avg": root / "3DAVG",
        "dataset": parent_params.get("data_set")
        or infer_dataset_from_avg(root / "3DAVG", root.name),
    }


def centering_volumes_path(avg_dir: Path, dataset: str, parameters):
    """Select the exact native table for the requested passes and output membership."""
    iterations = int(parameters.get("sva_centering_iterations", 0))
    fraction = float(parameters.get("sva_pre_selection_fraction_centering", 0.9))
    filter_particles = parameters.get("sva_filter_particles", False)
    if iterations < 0:
        raise ValueError("Centering iterations must be nonnegative")
    if iterations == 0:
        if filter_particles and fraction < 1.0:
            raise ValueError("Filtering centered particles requires a scoring/alignment pass")
        name = f"{dataset}_original_volumes.txt"
    else:
        clean = "clean_" if filter_particles and fraction < 1.0 else ""
        name = f"{dataset}_volumes_pre_centered_{clean}{iterations}.txt"
    return Path(avg_dir) / name


def centering_output_signature(path):
    """Detect a missing or unchanged native output without reading particle tables."""
    try:
        stat = Path(path).stat()
    except FileNotFoundError:
        return None
    return (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def resolve_volumes_source(avg_dir: Path, dataset: str, iteration, mode, parent=None):
    """Locate the volumes txt produced by the parent mode, including numbered fallbacks."""
    avg_dir = Path(avg_dir)
    if (
        int(mode) == 1 and int(iteration) == 1
        and parent and parent["mode"] == "0"
        and parent["params"].get("sva_centering_iterations") is not None
    ):
        if parent["params"].get("sva_permanent_recenter", False):
            source = avg_dir / f"{dataset}_volumes_pre_centered_promoted.txt"
        else:
            source = centering_volumes_path(avg_dir, dataset, parent["params"])
        if not source.is_file():
            raise FileNotFoundError(f"Missing centering output: {source}")
        return source
    name = volumes_filename(dataset, iteration, int(mode))
    direct = avg_dir / name
    if direct.exists():
        return direct
    if int(mode) == 1 and int(iteration) == 1:
        numbered = sorted(avg_dir.glob(f"{dataset}_volumes_pre_centered_clean_*.txt"))
        for candidate in reversed(numbered):
            if candidate.exists():
                return candidate
        original = avg_dir / f"{dataset}_original_volumes.txt"
        if original.exists():
            return original
    return None


def _alias_dataset_prefix(avg_dir: Path, src_dataset: str, dst_dataset: str):
    """Expose parent-prefixed 3DAVG files under this job's data_set name.

    ``*_test_metric_filtered.webp`` is this block's own preview. Aliasing it
    makes ImageMagick follow the symlink and overwrite the upstream file.
    """
    if not src_dataset or not dst_dataset or src_dataset == dst_dataset:
        return
    prefix = f"{src_dataset}_"
    for item in list(avg_dir.iterdir()):
        if not item.name.startswith(prefix):
            continue
        if item.name.endswith("_test_metric_filtered.webp"):
            continue
        alias = avg_dir / f"{dst_dataset}_{item.name[len(prefix):]}"
        if alias.exists() or alias.is_symlink():
            continue
        _symlink_into(item, alias)


def _infer_iteration_from_files(avg_dir: Path, mode: str, dataset: str) -> int | None:
    if not avg_dir.is_dir():
        return None
    if mode == "1":
        if (avg_dir / f"{dataset}_volumes_pre_centered_clean.txt").is_file() or (
            avg_dir / f"{dataset}_global_average.mrc"
        ).is_file():
            alignments = sorted(avg_dir.glob(f"{dataset}_iteration_*_alignments_to_reference_0.txt"))
            if alignments:
                match = _ITERATION_NAME.search(alignments[-1].name)
                if match:
                    return int(match.group(1)) + 1
            return 1
        alignments = sorted(avg_dir.glob(f"{dataset}_iteration_*_alignments_to_reference_0.txt"))
        if alignments:
            match = _ITERATION_NAME.search(alignments[-1].name)
            if match:
                return int(match.group(1)) + 1
        return None
    if mode == "2":
        averages = sorted(avg_dir.glob(f"{dataset}_iteration_*_level_*_average_000.mrc"))
        if averages:
            match = _ITERATION_NAME.search(averages[-1].name)
            if match:
                return int(match.group(1))
        return None
    if mode == "3":
        refined = sorted(avg_dir.glob(f"{dataset}_iteration_*_refined_level_*_average_000.mrc"))
        if refined:
            match = _ITERATION_NAME.search(refined[-1].name)
            if match:
                return int(match.group(1))
        return None
    return None


def resolve_sva_iteration(parameters) -> int:
    """Set parameters['sva_refine_iter'] from the parent chain for new blocks."""
    parameters = parameters or {}
    if not is_new_sva_block(parameters):
        try:
            return int(parameters.get("sva_refine_iter") or 1)
        except (TypeError, ValueError):
            return 1

    mode = str(parameters.get("sva_mode") or force_sva_mode(parameters) or "0")
    if mode == "0":
        parameters["sva_refine_iter"] = 1
        return 1

    parent = parent_sva_info(parameters)
    parent_mode = parent["mode"] if parent else None
    parent_iter = parent["iter"] if parent else None
    dataset = parameters.get("data_set") or ""
    inferred = None
    if parent and parent["avg"].is_dir():
        inferred = _infer_iteration_from_files(
            parent["avg"], mode, parent.get("dataset") or dataset
        )

    if mode == "1":
        if parent_mode == "3" and parent_iter:
            value = parent_iter + 1
        elif parent_mode == "0":
            value = 1
        elif inferred is not None:
            value = inferred
        else:
            value = 1
    else:
        if parent_iter:
            value = parent_iter
        elif inferred is not None:
            value = inferred
        else:
            raise AssertionError(
                f"Cannot resolve SVA iteration for mode {mode}: parent has no sva_refine_iter "
                f"and no matching 3DAVG precursor files"
            )

    parameters["sva_refine_iter"] = value
    return value


def _replace_path(dst: Path):
    if dst.is_symlink() or dst.is_file():
        dst.unlink()
    elif dst.is_dir():
        shutil.rmtree(dst)


def _symlink_into(src: Path, dst: Path):
    if not src.exists():
        return False
    _replace_path(dst)
    symlink_relative(src, dst)
    return True


def _copy_into(src: Path, dst: Path):
    if not src.is_file():
        return False
    _replace_path(dst)
    shutil.copy2(src, dst)
    return True


def stage_sva_list_files(parameters, dest_root="."):
    """Symlink {data_set}.films / .micrographs from an upstream block.

    Mode 3 reads the local films list to launch per-tilt-series MRA jobs. The
    split ``svm`` path does not always run the general parent-link step that
    creates those files for classify/refine.
    """
    parameters = parameters or {}
    dest_root = Path(dest_root)
    dataset = parameters.get("data_set") or dest_root.name
    parent = parameters.get("data_parent")
    staged = []
    dest_resolved = dest_root.resolve()
    for ext in (".films", ".micrographs"):
        dest = dest_root / f"{dataset}{ext}"
        if dest.exists() or dest.is_symlink():
            continue
        src = None
        for root in project_params.iter_data_ancestor_roots(parent, start=str(dest_root)):
            if Path(root).resolve() == dest_resolved:
                continue
            ancestor_params = project_params.load_parameters(root)
            ancestor_set = None
            if ancestor_params and ancestor_params != 0:
                ancestor_set = ancestor_params.get("data_set")
            candidates = []
            if ancestor_set:
                candidates.append(Path(root) / f"{ancestor_set}{ext}")
            candidates.extend(sorted(Path(root).glob(f"*{ext}")))
            for candidate in candidates:
                if candidate.is_file() or candidate.is_symlink():
                    src = candidate
                    break
            if src is not None:
                break
        if src is None:
            continue
        _symlink_into(src, dest)
        staged.append(dest.name)
    if staged:
        logger.info("Staged SVA list files %s from parent blocks", ", ".join(staged))
    return staged


def write_split_sva_protocol(parameters, dest_root="."):
    """Write 3DAVG/protocol/iteration_XXX_mode_Y.xml for this split block."""
    parameters = parameters or {}
    dest_root = Path(dest_root)
    protocol_dir = dest_root / "3DAVG" / "protocol"
    dataset = parameters.get("data_set") or dest_root.name
    mode = str(parameters.get("sva_mode") or "0")
    try:
        iteration = int(parameters.get("sva_refine_iter") or 1)
    except (TypeError, ValueError):
        iteration = 1
    sp = {key[4:]: value for key, value in parameters.items() if key.startswith("sva_")}
    sp["iter"] = iteration
    sp["mode"] = mode
    sp["dataset"] = dataset
    sp["classes"] = parameters.get("sva_class_num")
    sp["symmetry"] = parameters.get("sva_symmetry")
    xml_path = write_sva_protocol(
        build_sva_protocol(parameters, sp), dest_dir=str(protocol_dir)
    )
    logger.info("Wrote SVA protocol %s", xml_path)
    return xml_path


# files of this job's 3DAVG that the class selection rewrites in place, by sva_mode
_SELECTION_REWRITTEN = {
    "2": ("averages.txt",),
    "3": ("refined_averages.txt", "refined_averages.bin"),
}


def stage_sva_parent_3davg(parameters, dest_root="."):
    """Stage parent 3DAVG artifacts into this job. Symlink read-only; copy rewritten files."""
    parameters = parameters or {}
    dest_root = Path(dest_root)
    child_avg = dest_root / "3DAVG"
    child_avg.mkdir(parents=True, exist_ok=True)
    frealign = dest_root / "frealign"
    if not frealign.exists() and not frealign.is_symlink():
        symlink_relative(child_avg, frealign)

    mode = str(parameters.get("sva_mode") or "0")
    if mode == "0":
        return child_avg

    parent = parent_sva_info(parameters)
    if parent is None or not parent["avg"].is_dir():
        raise AssertionError("Cannot find upstream 3DAVG directory (data_parent)")

    parent_avg = parent["avg"]
    parent_dataset = parent.get("dataset") or parent["root"].name
    dataset = parameters.get("data_set") or dest_root.name
    try:
        iteration = int(parameters.get("sva_refine_iter") or 1)
    except (TypeError, ValueError):
        iteration = 1
    class_num = parameters.get("sva_class_num")

    vol_src = resolve_volumes_source(parent_avg, parent_dataset, iteration, mode, parent)
    child_vol = volumes_filename(dataset, iteration, int(mode))
    if vol_src is not None:
        _symlink_into(vol_src, child_avg / child_vol)

    parent_vol_name = vol_src.name if vol_src is not None else volumes_filename(
        parent_dataset, iteration, int(mode)
    )
    parent_averages = f"{parent_dataset}_iteration_{iteration:03d}_averages.txt"
    mode3_copies = {
        f"{parent_dataset}_iteration_{iteration:03d}_refined_averages.txt",
        f"{parent_dataset}_iteration_{iteration:03d}_refined_classes.txt",
        f"{parent_dataset}_iteration_{iteration:03d}_refined_volumes.txt",
    }

    # The class selection (apply_sva_refine_class_selection / apply_sva_mra_class_selection)
    # turns these into copies and rewrites them for the chosen classes. A rerun would find
    # the previous run's subset (classes 2, 4, 5 renumbered as 1-3) and stop with "has no
    # class 4", so each run starts again from the parent's full lists.
    if dataset != parent_dataset:
        for suffix in _SELECTION_REWRITTEN.get(mode, ()):
            _replace_path(child_avg / f"{dataset}_iteration_{iteration:03d}_{suffix}")

    for item in parent_avg.iterdir():
        if item.name in ("protocol", "swarm") or item.name == parent_vol_name:
            continue
        if item.name.endswith(".publishing.lock"):
            continue
        dest = child_avg / item.name
        rewrite_averages = mode == "2" and item.is_file() and item.name == parent_averages
        copy_refined = mode == "3" and item.is_file() and item.name in mode3_copies
        if rewrite_averages or copy_refined:
            _copy_into(item, dest)
        elif item.is_file() or item.is_symlink():
            _symlink_into(item, dest)

    _alias_dataset_prefix(child_avg, parent_dataset, dataset)

    if mode == "2":
        child_averages = f"{dataset}_iteration_{iteration:03d}_averages.txt"
        src = parent_avg / parent_averages
        dest_averages = child_avg / child_averages
        if src.is_file():
            _copy_into(src, dest_averages)
        if class_num is not None:
            pattern = f"{parent_dataset}_iteration_{iteration:03d}_level_{class_num}_average_*"
            for src in parent_avg.glob(pattern):
                _symlink_into(src, child_avg / src.name)
    elif mode == "3" and class_num is not None:
        pattern = f"{parent_dataset}_iteration_{iteration:03d}_refined_level_{class_num}_average_*"
        for src in parent_avg.glob(pattern):
            _symlink_into(src, child_avg / src.name)

    _alias_dataset_prefix(child_avg, parent_dataset, dataset)

    origin_source, origin_target = vol_src, child_avg / child_vol
    origins_required = parent["params"].get("sva_permanent_recenter", False)
    if mode == "3":
        # MRA reads a refined table, not the generic centering alias.
        kind = "volumes" if parameters.get("sva_reset_alignments") else "classes"
        origin_source = parent_avg / f"{parent_dataset}_iteration_{iteration:03d}_refined_{kind}.txt"
        origin_target = child_avg / f"{dataset}_iteration_{iteration:03d}_refined_{kind}.txt"
    if origin_source is not None and origin_source.is_file():
        from pyp.refine.tomo_avg.sva_origins import carry_sva_origins
        carry_sva_origins(
            origin_source, origin_target, required=origins_required,
        )
    elif origins_required:
        raise FileNotFoundError("Missing STA input table required to carry centered origins")

    logger.info(
        "Staged parent 3DAVG from %s into %s (mode %s, iteration %s)",
        parent_avg,
        child_avg,
        mode,
        iteration,
    )
    return child_avg


def mra_reference_is_ready(line):
    """True when MPI_Classification has finished writing the reference and started aligning."""
    return _MRA_REFERENCE_READY.search(line or "") is not None


def mra_reference_mrc_names(dataset, iteration):
    """Unfiltered and filtered reference maps written at the start of mode 3."""
    stem = f"{dataset}_iteration_{int(iteration):03d}_refined_selected_average_0"
    return (f"{stem}.mrc", f"{stem}_filtered.mrc")


def _same_finished_file(src, dest):
    try:
        src_stat = src.stat()
        dest_stat = dest.stat()
    except OSError:
        return False
    return (
        dest.is_file()
        and not dest.is_symlink()
        and dest_stat.st_size == src_stat.st_size
        and dest_stat.st_mtime + 1 >= src_stat.st_mtime
    )


def publish_mra_reference(src_dir, dest_dir, dataset, iteration, make_thumbnail=None):
    """Copy the mode-3 reference into the project.

    Call this when MPI_Classification logs that alignment has started. Those maps
    are already closed, and the alignments do not change them.
    Returns ``published``, ``already`` for complete output, or ``busy`` when
    another process is publishing. The shared filesystem must support flock.
    """
    if make_thumbnail is None:
        make_thumbnail = _mra_reference_thumbnail
    src_dir = Path(src_dir)
    dest_dir = Path(dest_dir)
    names = mra_reference_mrc_names(dataset, iteration)
    srcs = [src_dir / name for name in names]
    missing = [path.name for path in srcs if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "MPI_Classification reported the reference was ready, but missing " + ", ".join(missing)
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    dests = [dest_dir / name for name in names]
    webps = [path.with_suffix(".webp") for path in dests]
    # Keep this inode: unlinking a flock file can allow two different owners.
    lock = dest_dir / f".{names[0]}.publishing.lock"
    legacy_lock = dest_dir / f".{names[0]}.publishing"
    fd = os.open(lock, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o666)
    with os.fdopen(fd, "w") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return "busy"
        legacy_pending = legacy_lock.exists() or legacy_lock.is_symlink()
        if not legacy_pending and all(
            _same_finished_file(src, dest) for src, dest in zip(srcs, dests)
        ) and all(
            path.is_file() and not path.is_symlink() and path.stat().st_size > 0
            for path in webps
        ):
            return "already"

        # Invalidate both previews before changing maps. A kill between output
        # replacements must leave an absent preview, not a complete-looking set.
        for webp in webps:
            _replace_path(webp)
        for src, dest, webp in zip(srcs, dests, webps):
            partial_map = dest.with_name(dest.name + ".partial")
            partial_webp = webp.with_name(webp.stem + ".partial.webp")
            try:
                if not _copy_into(src, partial_map):
                    raise OSError(f"Could not copy {src.name}")
                os.replace(partial_map, dest)
                _replace_path(partial_webp)
                make_thumbnail(str(dest), str(partial_webp))
                if not partial_webp.is_file() or partial_webp.stat().st_size == 0:
                    raise OSError(f"Could not generate {webp.name}")
                os.replace(partial_webp, webp)
            finally:
                _replace_path(partial_map)
                _replace_path(partial_webp)
        # Old in-place writes may have left full-sized partial files. Repair
        # once before retiring only this entry, including an inherited link.
        legacy_lock.unlink(missing_ok=True)
        return "published"


def _mra_reference_thumbnail(mrc_path, webp_path):
    from pyp.refine.heterogeneity.tomoDRGN import generate_map_thumbnail

    generate_map_thumbnail(mrc_path, 0, webp_path)


def parent_original_volumes(parameters):
    """The parent block's frealign/<parent>_original_volumes.txt, or None.

    This is what sva_parfile = "auto" (or empty) means: the sub-volume list of the
    block STA centering was added to.
    """
    parent = project_params.primary_data_parent(parameters.get("data_parent"))
    if not parent:
        return None
    root = Path(parent)
    parent_dataset = (project_params.load_parameters(str(root)) or {}).get("data_set") or root.name
    source = root / "frealign" / f"{parent_dataset}_original_volumes.txt"
    if source.is_file():
        return str(source)
    matches = sorted((root / "frealign").glob("*_original_volumes.txt"))
    return str(matches[0]) if len(matches) == 1 else None


def link_mode0_parfile(parameters, dest_root="."):
    """Symlink sva_parfile into 3DAVG/{dataset}_original_volumes.txt (mode 0 only).

    sva_parfile = "auto" (or empty) takes the parent block's sub-volume list.
    """
    dataset = parameters.get("data_set")
    volumes_file = project_params.resolve_path(parameters.get("sva_parfile"))
    if not volumes_file or volumes_file in ("auto", "None"):
        volumes_file = parent_original_volumes(parameters)
        assert volumes_file, (
            "Cannot find the parent block's frealign/*_original_volumes.txt for "
            "Alignments from sub-volume averaging = auto. Run sub-volume extraction "
            "in the parent block first, or choose the *_original_volumes.txt file."
        )
        logger.info("Using parent sub-volume list %s", volumes_file)
    dest = Path(dest_root) / "3DAVG" / f"{dataset}_original_volumes.txt"
    dest.parent.mkdir(parents=True, exist_ok=True)
    assert os.path.exists(volumes_file), f"Volumes file {volumes_file} does not exist"
    _replace_path(dest)
    symlink_relative(volumes_file, dest)
    with open(volumes_file) as handle:
        for line in handle.readlines():
            if not line.startswith("number"):
                sub_volume_file = line.split("\t")[-1].rstrip()
                assert Path(sub_volume_file).is_file(), (
                    f"Sub-volume file {sub_volume_file} does not exist, "
                    "please run sub-volume extraction in parent block first"
                )
                break
    return dest
