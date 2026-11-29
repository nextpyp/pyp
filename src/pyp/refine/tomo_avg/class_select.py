"""Filter 3DAVG particle lists to classes chosen on Class Selection or STA classification."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from pyp.system import project_params
from pyp.system.logging import logger
from pyp.utils import symlink_relative


TOMO_CLASS_SELECT_BLOCKS = ("tomo-class-selection", "tomo_class_select")
SPLIT_CLASSIFY_BLOCKS = ("tomo-sva-classify", "tomo_sva_classify")

_STANDARD_3DAVG_COLUMNS = 33


def is_tomo_class_select(parameters) -> bool:
    return (parameters or {}).get("micromon_block") in TOMO_CLASS_SELECT_BLOCKS


def parent_is_sva_classify(parameters) -> bool:
    """True when Calculate reconstruction (or Class Selection) is downstream of SVA classification."""
    parent = project_params.primary_data_parent((parameters or {}).get("data_parent"))
    if not parent:
        return False
    parent_path = Path(parent)
    if parent_path.name.startswith("tomo-sva-classify"):
        return True
    if not parent_path.is_dir():
        return False
    try:
        parent_params = project_params.load_parameters(str(parent_path))
    except Exception:
        return False
    if not parent_params:
        return False
    return parent_params.get("micromon_block") in SPLIT_CLASSIFY_BLOCKS


def read_selected_class_nums(parameters=None):
    """1-based class numbers from selected_classes.txt (website selection)."""
    candidates = [Path("selected_classes.txt")]
    parent = project_params.primary_data_parent((parameters or {}).get("data_parent"))
    if parent:
        candidates.append(Path(parent) / "selected_classes.txt")
    for path in candidates:
        if not path.is_file():
            continue
        nums = []
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            token = line.strip()
            if token.isdigit():
                nums.append(int(token))
        if nums:
            return nums
    return []


def _split_row(line: str):
    if "\t" in line:
        return [part.strip() for part in line.split("\t")]
    if "," in line and "  " not in line:
        return [part.strip() for part in line.split(",") if part.strip()]
    return line.split()


def _looks_like_header(parts):
    if not parts:
        return False
    joined = " ".join(parts).lower()
    if "class" in joined or parts[0].lower() == "number":
        return True
    numeric = sum(1 for part in parts if _parse_int(part) is not None or _parse_float(part) is not None)
    return numeric == 0 and len(parts) >= 2


def _parse_int(token):
    try:
        value = float(token)
    except (TypeError, ValueError):
        return None
    if value != int(value):
        return None
    return int(value)


def _parse_float(token):
    try:
        return float(token)
    except (TypeError, ValueError):
        return None


def _class_header_index(headers):
    exact = []
    contains = []
    cut_offset = -1
    for index, header in enumerate(headers):
        name = header.lower().replace(" ", "")
        if name in ("class", "class_id", "classnumber", "rlnclassnumber"):
            exact.append(index)
        elif "class" in name and "beamtilt" not in name:
            contains.append(index)
        elif name == "cutoffset":
            cut_offset = index
    if exact:
        return exact[0]
    if contains:
        return contains[0]
    # 3DAVG writes the 0-based class id in cutOffset on iteration_*_classes.txt
    return cut_offset


def _detect_numeric_class_column(rows, expected_classes=None):
    if not rows:
        return -1
    width = max(len(row) for row in rows)
    best_index = -1
    best_unique = 10**9
    for col in range(width):
        values = []
        for row in rows:
            if col >= len(row):
                continue
            parsed = _parse_int(row[col])
            if parsed is not None:
                values.append(parsed)
        if len(values) < len(rows) * 8 // 10:
            continue
        unique = set(values)
        if len(unique) < 2 or len(unique) > 64:
            continue
        min_c = min(unique)
        max_c = max(unique)
        if min_c < 0 or len(unique) != max_c - min_c + 1:
            continue
        if expected_classes and len(unique) not in (expected_classes, expected_classes + 1):
            # still allow, but prefer matching the 3DAVG class count
            score = len(unique) + 100
        else:
            score = len(unique)
        if score < best_unique:
            best_unique = score
            best_index = col
    return best_index


def parse_particle_table(text: str, expected_classes=None):
    """Parse a STAR or tab/csv particle list and return (kind, preamble, rows, class_index, one_indexed)."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if any(line.lstrip().startswith("data_") or line.strip() == "loop_" for line in lines):
        return _parse_star(lines)
    return _parse_table(lines, expected_classes)


def _parse_star(lines):
    preamble = []
    rows = []
    in_loop = False
    headers = []
    class_index = -1
    in_particles = False
    headers_done = False
    for line in lines:
        trimmed = line.strip()
        if trimmed.startswith("data_"):
            name = trimmed[5:]
            in_particles = name in ("particles", "images", "") or "particle" in name.lower()
            in_loop = False
            headers = []
            headers_done = False
            class_index = -1
            preamble.append(line)
            continue
        if trimmed == "loop_":
            in_loop = True
            headers = []
            headers_done = False
            preamble.append(line)
            continue
        if in_loop and trimmed.startswith("_"):
            header = trimmed.split()[0]
            headers.append(header)
            if class_index < 0:
                class_index = _class_header_index(headers)
            preamble.append(line)
            continue
        if in_loop and headers and trimmed and not trimmed.startswith("#"):
            headers_done = True
            if in_particles:
                rows.append(_split_row(trimmed))
            else:
                preamble.append(line)
            continue
        preamble.append(line)
    return "star", preamble, rows, class_index, _needs_one_index(rows, class_index)


def _parse_table(lines, expected_classes=None):
    preamble = []
    rows = []
    headers = None
    for line in lines:
        trimmed = line.strip()
        if not trimmed or trimmed.startswith("#"):
            if not rows and headers is None:
                preamble.append(line)
            continue
        parts = _split_row(trimmed)
        if headers is None and not rows and _looks_like_header(parts):
            headers = parts
            preamble.append(line)
            continue
        rows.append(parts)
    class_index = _class_header_index(headers or [])
    if class_index < 0 and rows:
        widths = {len(row) for row in rows}
        if len(widths) == 1 and list(widths)[0] == _STANDARD_3DAVG_COLUMNS + 1:
            class_index = _STANDARD_3DAVG_COLUMNS - 1
        else:
            class_index = _detect_numeric_class_column(rows, expected_classes)
    return "table", preamble, rows, class_index, _needs_one_index(rows, class_index)


def _needs_one_index(rows, class_index):
    if class_index < 0:
        return False
    values = []
    for row in rows:
        if class_index < len(row):
            parsed = _parse_int(row[class_index])
            if parsed is not None:
                values.append(parsed)
    return bool(values) and min(values) == 0


def class_num_for_row(row, class_index, one_indexed):
    if class_index < 0 or class_index >= len(row):
        return None
    parsed = _parse_int(row[class_index])
    if parsed is None:
        return None
    if one_indexed:
        return parsed + 1 if parsed >= 0 else parsed
    return parsed


def filter_rows(rows, class_index, one_indexed, selected):
    selected_set = set(selected)
    kept = []
    for row in rows:
        cls = class_num_for_row(row, class_index, one_indexed)
        if cls is not None and cls in selected_set:
            kept.append(row)
    return kept


def _row_delimiter(preamble):
    for line in preamble:
        if "\t" in line:
            return "\t"
    return " "


def render_table(preamble, rows, kind="table"):
    delim = _row_delimiter(preamble)
    lines = list(preamble)
    for index, row in enumerate(rows, start=1):
        out = list(row)
        if kind == "table" and out and _parse_int(out[0]) is not None:
            out[0] = str(index)
        lines.append(delim.join(out))
    text = "\n".join(lines)
    if text and not text.endswith("\n"):
        text += "\n"
    return text


_ITERATION_CLASSES = re.compile(r"iteration_(\d+)_classes\.txt$", re.IGNORECASE)


def _score_candidate(path: Path, class_index, rows):
    if class_index < 0 or not rows:
        return -1
    name = path.name.lower()
    score = len(rows)
    iteration = _ITERATION_CLASSES.search(name)
    if iteration and "refined" not in name:
        score += 100_000 + int(iteration.group(1))
    elif "refined_classes" in name:
        # Mode-2 refined lists remap cutOffset; they are not the classification ids.
        score -= 20_000
    if "class" in name:
        score += 10_000
    if name.endswith("_volumes.txt") and "original" not in name:
        score += 8_000
    if "original" in name:
        score -= 5_000
    return score


def find_class_assigned_list(parent_root, expected_classes=None):
    """Return (path, kind, preamble, rows, class_index, one_indexed) from a 3DAVG parent job."""
    parent = Path(parent_root)
    folders = [parent / "3DAVG", parent / "frealign", parent]
    best = None
    for folder in folders:
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue
            ext = path.suffix.lower()
            if ext not in (".txt", ".star", ".csv", ".dat"):
                continue
            name = path.name.lower()
            if "webp" in name or name.endswith(".mrc") or "log" in name:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if not text.strip():
                continue
            kind, preamble, rows, class_index, one_indexed = parse_particle_table(text, expected_classes)
            score = _score_candidate(path, class_index, rows)
            if score < 0:
                continue
            if best is None or score > best[0]:
                best = (score, path, kind, preamble, rows, class_index, one_indexed)
    if best is None:
        return None
    return best[1:]


def filter_class_export(source, kind, preamble, rows, class_index, one_indexed, selected):
    """Filter an explicit export, resolving ambiguous native class-0 labels.

    Mode 1 writes both genuine class-0 members and unassigned particles with
    cutOffset=0. Its sibling serialized averages retain their distinct weights.
    Explicit class columns and other particle-list formats keep their existing
    class interpretation; ordinary refine/MRA never calls this export helper.
    """
    source = Path(source)
    native_source = source.resolve()
    headers = next(
        (_split_row(line.strip()) for line in preamble
         if line.strip() and not line.lstrip().startswith("#")),
        [],
    )
    native_cutoffset = (
        kind == "table" and _ITERATION_CLASSES.search(native_source.name)
        and 0 <= class_index < len(headers)
        and headers[class_index].lower() == "cutoffset"
    )
    if not native_cutoffset:
        return filter_rows(rows, class_index, one_indexed, selected)

    from pyp.refine.tomo_avg.ettk_helper import read_classification_memberships

    state = native_source.with_name(native_source.name[:-len("classes.txt")] + "averages.bin")
    if not state.is_file():
        raise ValueError(
            f"Cannot distinguish class-0 members from unassigned particles in {source}: "
            f"the matching native membership state {state.name} is missing"
        )
    try:
        memberships = read_classification_memberships(state)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot validate native class memberships in {state}: {exc}") from exc
    if headers.count("filename") != 1:
        raise ValueError(f"Native classification table needs one filename column: {source}")
    filename_index = headers.index("filename")
    selected_set = set(selected)
    seen = set()
    kept = []
    for row in rows:
        if len(row) != len(headers):
            raise ValueError(f"Malformed native classification row in {source}")
        filename = row[filename_index]
        if filename in seen or filename not in memberships:
            raise ValueError(f"Duplicate or unknown particle in native classification table: {filename}")
        seen.add(filename)
        native_class = memberships[filename]
        label = _parse_int(row[class_index])
        if native_class is None:
            if label not in (0, -1):
                raise ValueError(f"Native class label and membership state disagree for {filename}")
            continue
        if label != native_class:
            raise ValueError(f"Native class label and membership state disagree for {filename}")
        if native_class + 1 in selected_set:
            kept.append(row)
    return kept


def ensure_sva_layout():
    """Match Sub-tomogram averaging: real 3DAVG/ folder, frealign -> 3DAVG."""
    os.makedirs("3DAVG", exist_ok=True)
    if os.path.islink("frealign"):
        return Path("3DAVG")
    if os.path.isdir("frealign"):
        for name in os.listdir("frealign"):
            src = os.path.join("frealign", name)
            dst = os.path.join("3DAVG", name)
            if os.path.lexists(dst):
                if os.path.isdir(src) and not os.path.islink(src):
                    shutil.rmtree(src)
                else:
                    os.remove(src)
            else:
                shutil.move(src, dst)
        os.rmdir("frealign")
    symlink_relative("3DAVG", "frealign")
    return Path("3DAVG")


def run_tomo_class_select(parameters):
    """Write 3DAVG/{dataset}_original_volumes.txt (frealign is a symlink, as in 3DAVG)."""
    selected = read_selected_class_nums(parameters)
    if not selected:
        if is_tomo_class_select(parameters):
            raise Exception(
                "No classes selected. Include at least one class on the Class Selection View tab, then run the block."
            )
        raise Exception(
            "No classes selected. Include at least one class on the STA classification View tab."
        )

    parent = project_params.primary_data_parent(parameters.get("data_parent"))
    if not parent or not os.path.isdir(parent):
        raise Exception("Cannot find the upstream Sub-tomogram averaging block (data_parent)")

    expected_classes = parameters.get("sva_class_num")
    try:
        expected_classes = int(expected_classes) if expected_classes else None
    except (TypeError, ValueError):
        expected_classes = None

    found = find_class_assigned_list(parent, expected_classes)
    if found is None:
        raise Exception(
            "No class-assigned particle list found in the upstream Sub-tomogram averaging block"
        )
    source, kind, preamble, rows, class_index, one_indexed = found
    kept = filter_class_export(
        source, kind, preamble, rows, class_index, one_indexed, selected,
    )
    if not kept:
        raise Exception(
            f"No particles belong to selected classes {selected} in {source}"
        )

    dataset = parameters.get("data_set") or Path(os.getcwd()).name
    avg_dir = ensure_sva_layout()
    dest = avg_dir / f"{dataset}_original_volumes.txt"
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    dest.write_text(render_table(preamble, kept, kind), encoding="utf-8")
    from pyp.refine.tomo_avg.sva_origins import carry_sva_origins
    carry_sva_origins(
        source, dest, required=parameters.get("sva_permanent_recenter", False),
    )
    logger.info(
        "Class Selection kept %s / %s particles from classes %s (%s -> %s)",
        f"{len(kept):,}",
        f"{len(rows):,}",
        selected,
        source,
        dest,
    )
    return dest, len(kept)
