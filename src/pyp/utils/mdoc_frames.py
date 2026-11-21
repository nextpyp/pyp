"""Mdoc SubFramePath ↔ movie filename helpers (shared with Micromon Grouping)."""

from pathlib import Path


def as_bool(value) -> bool:
    """Coerce parameter values that may be bool or TOML/stringy."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def mdoc_series_name_from_path(mdoc_path) -> str:
    """Tilt-series name from an mdoc path (Next mdocDoubleStem).

    Examples:
        TS_54.mrc.mdoc -> TS_54
        1_ts11.mdoc -> 1_ts11
    """
    base = Path(mdoc_path).name
    if base.lower().endswith(".mdoc"):
        base = base[:-5]
    stem = Path(base).stem if "." in base else base
    return stem


def mdoc_prefixed_basename(series_name: str, basename: str, separator: str = "_") -> str:
    """Combine mdoc series name with SubFramePath basename (Next mdocPrefixedBasename).

    Overlap merge: 1_ts11 + ts11_000.tif -> 1_ts11_000.tif
    """
    if not basename:
        return basename
    if not series_name:
        return basename
    if basename.lower().startswith(series_name.lower()):
        return basename
    max_overlap = min(len(series_name), len(basename))
    series_lower = series_name.lower()
    base_lower = basename.lower()
    for k in range(max_overlap, 0, -1):
        if series_lower.endswith(base_lower[:k]):
            return series_name[:-k] + basename
    return series_name + separator + basename


def mdoc_frame_name_variants(frame_name: str) -> list:
    """Names a SubFramePath movie may have on disk, most literal first.

    SerialEM writes tilt angles in brackets (``Position_04_001[-10.00]_EER.eer``),
    which is often rewritten for storage/archiving (e.g. EMPIAR) by turning ``[`` into
    ``_`` and dropping ``]`` (``Position_04_001_-10.00_EER.eer``).
    """
    variants = [frame_name]
    if "[" in frame_name or "]" in frame_name:
        variants.append(frame_name.replace("[", "_").replace("]", ""))
    return variants


def resolve_mdoc_frame_path(
    frame_name,
    *directories,
    series_name=None,
    parameters=None,
):
    """Locate a movie referenced by an mdoc SubFramePath.

    Search each directory for the basename from the mdoc before giving up.
    When movie_mdoc_prefix is set, also try Next-style prefixed / overlap names
    and a unique suffix match (same rules as Micromon Grouping preview).
    """
    parameters = parameters or {}
    # SerialEM paths often use Windows separators; normalize before taking basename
    raw_name = str(frame_name).replace("\\", "/")
    frame_name = Path(raw_name).name
    prefix = as_bool(parameters.get("movie_mdoc_prefix"))
    separator = parameters.get("movie_mdoc_prefix_sep") or "_"
    if not isinstance(separator, str) or not separator:
        separator = "_"

    candidates = []

    def _add(name):
        if name and name not in candidates:
            candidates.append(name)

    for variant in mdoc_frame_name_variants(frame_name):
        _add(variant)
    if series_name:
        _add(series_name)
        if prefix:
            for variant in mdoc_frame_name_variants(frame_name):
                _add(mdoc_prefixed_basename(series_name, variant, separator))

    seen = set()
    dir_list = []
    for directory in directories:
        if not directory:
            continue
        directory = Path(directory)
        key = str(directory)
        if key in seen:
            continue
        seen.add(key)
        dir_list.append(directory)

    for directory in dir_list:
        for name in candidates:
            candidate = directory / name
            if candidate.is_file():
                return candidate

    # Unique suffix fallback (prefix mode only), matching Next findMdocMovie
    if prefix and frame_name:
        suffix = frame_name.lower()
        for directory in dir_list:
            if not directory.is_dir():
                continue
            try:
                hits = [
                    p
                    for p in directory.iterdir()
                    if p.is_file()
                    and p.name.lower() != suffix
                    and p.name.lower().endswith(suffix)
                ]
            except OSError:
                continue
            if len(hits) == 1:
                return hits[0]
    return None
