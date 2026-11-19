"""Helpers for linking parent-project files that belong to a .micrographs list."""

import glob
import logging
import os
import shutil
from pathlib import Path

try:
    from pyp.system.logging import logger
except ImportError:  # pragma: no cover - stdlib fallback for isolated tests
    logger = logging.getLogger("pyp")

RAW_METADATA_EXTENSIONS = {".xml", ".order", ".rawtlt"}


def micrograph_stem_matches_file(micrograph_stems, file_stem):
    """True when a raw/ file stem belongs to a parent micrograph list entry."""
    if not micrograph_stems:
        return True
    for micrograph_stem in micrograph_stems:
        if file_stem == micrograph_stem or file_stem.startswith(micrograph_stem + "_"):
            return True
    return False


def is_raw_metadata_file(filename):
    """True for per-tilt-series metadata files stored next to movies in raw/."""
    return os.path.splitext(filename)[1].lower() in RAW_METADATA_EXTENSIONS


def raw_file_allowed_for_micrographs(filename, micrograph_stems):
    """True when a raw/ basename should be linked for a parent micrograph list."""
    stem, ext = os.path.splitext(filename)
    if ext.lower() in RAW_METADATA_EXTENSIONS:
        return stem in micrograph_stems
    return micrograph_stem_matches_file(micrograph_stems, stem.replace(".tar", ""))


def associated_file_allowed_for_micrographs(basename, micrograph_stems):
    """True when an associated-folder basename belongs to a parent micrograph list."""
    stem, _ = os.path.splitext(basename)
    return micrograph_stem_matches_file(micrograph_stems, stem)


def find_parent_list_file(parent_root, extension):
    """Locate a parent project's .micrographs or .films list file."""
    candidates = []
    try:
        from pyp.system import project_params
    except ImportError:
        parent_params = 0
    else:
        parent_params = project_params.load_parameters(parent_root)
    if parent_params and parent_params.get("data_set"):
        candidates.append(os.path.join(parent_root, parent_params["data_set"] + extension))
    candidates.append(os.path.join(parent_root, Path(parent_root).name + extension))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    matches = sorted(glob.glob(os.path.join(parent_root, "*" + extension)))
    return matches[0] if len(matches) == 1 else None


def is_real_micrograph_list_file(path):
    """True for a regular .micrographs/.films file, not a symlink to a parent list."""
    return bool(path) and os.path.isfile(path) and not os.path.islink(path)


def read_micrograph_list_stems(path):
    """Read non-empty stems from a .micrographs or .films file."""
    stems = set()
    if not path or not os.path.isfile(path):
        return stems
    with open(path) as handle:
        for line in handle:
            name = line.strip()
            if name:
                stems.add(name)
    return stems


def local_micrographs_path(parameters=None):
    dataset = (parameters or {}).get("data_set") or os.path.split(os.getcwd())[-1]
    return os.path.join(os.getcwd(), f"{dataset}.micrographs")


def load_local_micrograph_stems(parameters=None):
    """Load stems from this block's .micrographs when it is a real filtered list."""
    path = local_micrographs_path(parameters)
    if not is_real_micrograph_list_file(path):
        return set()
    return read_micrograph_list_stems(path)


def load_parent_pkl_stems(data_parent_parts):
    """Load per-parent tilt-series stems from parent pkl/*.pkl files."""
    stems_by_root = {}
    for parent_root in data_parent_parts:
        parent_key = str(Path(parent_root.strip()).resolve())
        pkl_dir = Path(parent_root) / "pkl"
        stems = {
            path.stem
            for path in sorted(pkl_dir.glob("*.pkl"))
            if path.is_file()
        } if pkl_dir.is_dir() else set()
        stems_by_root[parent_key] = stems
    return stems_by_root


def load_parent_micrograph_stems(data_parent_parts, extensions=(".micrographs", ".films")):
    """Load per-parent stems from .micrographs, then .films, then pkl/*.pkl names."""
    stems_by_root = {}
    for parent_root in data_parent_parts:
        parent_key = str(Path(parent_root.strip()).resolve())
        stems = set()
        for ext in extensions:
            source = find_parent_list_file(parent_root, ext)
            if not source:
                continue
            stems = read_micrograph_list_stems(source)
            if stems:
                break
        if not stems:
            stems = load_parent_pkl_stems([parent_root]).get(parent_key, set())
        stems_by_root[parent_key] = stems
    return stems_by_root


def build_cross_parent_micrograph_rename_map(data_parent_parts, stems_by_parent=None):
    """Assign unique tilt-series names when the same name appears in multiple parents."""
    if stems_by_parent is None:
        stems_by_parent = load_parent_micrograph_stems(data_parent_parts)
    global_stems = set()
    rename_by_parent = {}
    for parent_root in data_parent_parts:
        parent_key = str(Path(parent_root.strip()).resolve())
        parent_map = {}
        for stem in sorted(stems_by_parent.get(parent_key, set())):
            unique = stem
            if unique in global_stems:
                counter = 1
                while f"{stem}_{counter}" in global_stems:
                    counter += 1
                unique = f"{stem}_{counter}"
            global_stems.add(unique)
            if unique != stem:
                parent_map[stem] = unique
        rename_by_parent[parent_key] = parent_map
    return rename_by_parent


def resolve_allowed_micrograph_stems_by_part(data_parent_parts, parameters=None):
    """Per-parent stems to link, preferring this block's .micrographs when present."""
    parent_stems = load_parent_micrograph_stems(data_parent_parts)
    local_stems = load_local_micrograph_stems(parameters)
    if not local_stems:
        return parent_stems
    if len(data_parent_parts) == 1:
        parent_key = str(Path(data_parent_parts[0].strip()).resolve())
        return {parent_key: set(local_stems)}

    rename_by_parent = build_cross_parent_micrograph_rename_map(
        data_parent_parts, parent_stems,
    )
    allowed = {}
    for parent_root in data_parent_parts:
        parent_key = str(Path(parent_root.strip()).resolve())
        orig_names = parent_stems.get(parent_key, set())
        parent_map = rename_by_parent.get(parent_key, {})
        if orig_names:
            allowed[parent_key] = {
                orig
                for orig in orig_names
                if orig in local_stems or parent_map.get(orig, orig) in local_stems
            }
        else:
            allowed[parent_key] = set(local_stems)
    return allowed


def apply_micrograph_rename_to_basename(basename, parent_micrograph_map):
    """Rename a raw/ basename using parent-level tilt-series renames."""
    if not parent_micrograph_map:
        return basename
    stem, ext = os.path.splitext(basename)
    for local_stem, renamed_stem in sorted(
        parent_micrograph_map.items(), key=lambda x: -len(x[0]),
    ):
        if stem == local_stem or stem.startswith(local_stem + "_"):
            return renamed_stem + stem[len(local_stem):] + ext
    return basename


def part_allowed_micrograph_stems(part, allowed_stems_by_part):
    if not allowed_stems_by_part:
        return None
    return allowed_stems_by_part.get(str(Path(part.strip()).resolve()))


def merge_parent_list_files(
    data_parent_parts,
    dataset,
    micrograph_rename_by_parent=None,
    extensions=(".micrographs", ".films"),
):
    """Build merged .micrographs/.films from linked pkl/*.pkl or parent pkl names."""
    target = dataset + extensions[0]
    if is_real_micrograph_list_file(target):
        names = sorted(read_micrograph_list_stems(target))
        logger.info(
            f"Keeping existing {target} with {len(names):,} tilt-series entries"
        )
        sync_films_to_local_micrographs(dataset)
        return

    micrograph_rename_by_parent = micrograph_rename_by_parent or {}
    names = []
    seen = set()

    local_pkl = Path("pkl")
    if local_pkl.is_dir():
        names = sorted(
            path.stem
            for path in local_pkl.glob("*.pkl")
            if path.is_file()
        )

    if not names:
        for parent_root in data_parent_parts:
            parent_key = str(Path(parent_root.strip()).resolve())
            parent_map = micrograph_rename_by_parent.get(parent_key, {})
            pkl_dir = Path(parent_root) / "pkl"
            if not pkl_dir.is_dir():
                continue
            for path in sorted(pkl_dir.glob("*.pkl")):
                if not path.is_file():
                    continue
                mapped = parent_map.get(path.stem, path.stem)
                if mapped not in seen:
                    names.append(mapped)
                    seen.add(mapped)

    for ext in extensions:
        target = dataset + ext
        if os.path.lexists(target):
            os.remove(target)

    if not names:
        logger.warning("No pkl/*.pkl files found to build merged .micrographs list")
        return

    with open(dataset + extensions[0], "w") as f:
        f.write("\n".join(names) + "\n")
    logger.info(
        f"Merged {len(names):,} tilt-series entries into {dataset}{extensions[0]} from pkl files"
    )

    sync_films_to_local_micrographs(dataset)


def sync_films_to_local_micrographs(dataset):
    """Rewrite .films from a real .micrographs list when the names differ.

    A symlink .micrographs is the full parent list and is left alone.
    Existing raw/ links are not touched. Extra links are harmless because
    processing follows these two lists.
    """
    micrographs = f"{dataset}.micrographs"
    if not is_real_micrograph_list_file(micrographs):
        return False
    films = f"{dataset}.films"
    micro_stems = read_micrograph_list_stems(micrographs)
    if os.path.isfile(films) and not os.path.islink(films):
        if read_micrograph_list_stems(films) == micro_stems:
            return False
    if os.path.lexists(films):
        os.remove(films)
    shutil.copy2(micrographs, films)
    logger.info(
        f"Updated {films} to match {micrographs} ({len(micro_stems):,} entries)"
    )
    return True


def fill_missing_symlinks(src_dir, dest_dir, include_name=None, rename_name=None):
    """Symlink source files whose destination names are not already present.

    Lists each directory once. Does not stat every expected file, and does not
    replace or delete names that are already there.

    Parallel jobs may race on the same destination; FileExistsError is treated
    as another worker having created the link and is not an error.
    """
    src_dir = Path(src_dir)
    dest_dir = Path(dest_dir)
    if dest_dir.is_symlink() or not src_dir.is_dir():
        return 0
    dest_dir.mkdir(parents=True, exist_ok=True)
    with os.scandir(dest_dir) as entries:
        present = {entry.name for entry in entries}
    missing = []
    with os.scandir(src_dir) as entries:
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    continue
            except OSError:
                continue
            name = entry.name
            if "Gain" in name:
                continue
            if include_name is not None and not include_name(name):
                continue
            dest_name = rename_name(name) if rename_name is not None else name
            if dest_name in present:
                continue
            missing.append((entry.path, dest_name))
    if not missing:
        return 0
    created = 0
    for src_path, dest_name in missing:
        dest = dest_dir / dest_name
        target = Path(src_path)
        if target.exists():
            target = target.resolve()
        try:
            os.symlink(os.path.relpath(target, dest_dir), dest)
        except FileExistsError:
            # Another parallel job created this link between scandir and symlink.
            present.add(dest_name)
            continue
        present.add(dest_name)
        created += 1
    return created


def copy_missing_parent_config(data_parent_parts):
    """Copy .pyp_config.toml from the first parent when this block has none."""
    local = Path(".pyp_config.toml")
    if local.exists() or not data_parent_parts:
        return False
    src = Path(data_parent_parts[0].strip()) / ".pyp_config.toml"
    if not src.is_file():
        return False
    shutil.copy2(src, local)
    logger.info(f"Copied missing .pyp_config.toml from {src}")
    return True


def finish_incomplete_parent_links(data_parent_parts, parameters, extra_folders=None):
    """Create parent links that a canceled init never wrote, and sync list files.

    Called when raw/ already has entries, so the full bulk link is skipped.
    Only names absent from one directory listing are created.
    """
    dataset = (parameters or {}).get("data_set") or os.path.split(os.getcwd())[-1]
    sync_films_to_local_micrographs(dataset)
    copy_missing_parent_config(data_parent_parts)
    raw = Path("raw")
    if raw.is_symlink() or not raw.is_dir():
        return 0
    allowed = resolve_allowed_micrograph_stems_by_part(data_parent_parts, parameters)
    if not allowed or not any(allowed.values()):
        allowed = None
    rename_by_parent = None
    if len(data_parent_parts) > 1:
        rename_by_parent = build_cross_parent_micrograph_rename_map(data_parent_parts)
    created = 0
    for part in data_parent_parts:
        part = part.strip()
        if Path(part).suffix != "":
            continue
        parent = Path(part)
        try:
            parent_key = str(parent.resolve())
        except OSError:
            parent_key = str(parent)
        stems = None if allowed is None else allowed.get(parent_key)
        if stems is not None and not stems:
            continue
        parent_map = (rename_by_parent or {}).get(parent_key) or {}

        def include_raw(name, stems=stems):
            if stems is None:
                return True
            return raw_file_allowed_for_micrographs(name, stems)

        def include_associated(name, stems=stems):
            if stems is None:
                return True
            return associated_file_allowed_for_micrographs(name, stems)

        def rename(name, parent_map=parent_map):
            return apply_micrograph_rename_to_basename(name, parent_map)

        rename_name = rename if parent_map else None
        created += fill_missing_symlinks(parent / "raw", raw, include_raw, rename_name)
        for folder in extra_folders or []:
            created += fill_missing_symlinks(
                parent / folder, Path(folder), include_associated, rename_name,
            )
    if created:
        logger.info(f"Created {created:,} missing link(s) from parent data")
    return created
