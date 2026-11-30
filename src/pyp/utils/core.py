import errno
import glob
import os
import re
from itertools import chain
from pathlib import Path
from typing import Union

cat = "".join
flatten = chain.from_iterable

# Filenames interpolated into /bin/sh commands. Quotes, parens, spaces, and
# similar characters terminate naive single-quoting and produce
# `Syntax error: ")" unexpected`.
_UNSAFE_FILENAME_CHARACTERS = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename_component(name):
    """Keep only characters that are safe in a filename and in /bin/sh."""
    cleaned = _UNSAFE_FILENAME_CHARACTERS.sub("", str(name))
    return cleaned or "unnamed"


def glob_name(prefix, pattern="*"):
    """List files starting with the literal ``prefix``, followed by ``pattern``.

    Raw data names routinely contain glob metacharacters (``[``, ``]``, ``*``,
    ``?``) that would otherwise be interpreted as wildcards and match either
    nothing or an unrelated file. Only ``prefix`` is escaped, so ``pattern``
    keeps its wildcards.
    """
    return glob.glob(glob.escape(str(prefix)) + pattern)


# %04d names keep a 4-digit minimum, then grow: _spk9999, _spk10000, ...
_SPIKE_INDEX_RE = re.compile(r"_spk(\d+)")
SPIKE_REC_GLOB = "_spk[0-9]*.rec"
SPIKE_PROJ_GLOB = "_spk[0-9]*.proj"
SPIKE_PROJ_MRC_GLOB = "_spk[0-9]*_proj.mrc"
VIRION_SPIKE_MRC_GLOB = "_vir????_spk[0-9]*.mrc"


def spike_index_from_name(path):
    """Return the integer encoded after ``_spk`` in a filename, or None."""
    match = _SPIKE_INDEX_RE.search(os.path.basename(str(path)))
    return int(match.group(1)) if match else None


def glob_spike_files(prefix, pattern=SPIKE_REC_GLOB):
    """List spike files for ``prefix``, sorted by numeric index rather than name."""
    files = [f for f in glob_name(prefix, pattern) if spike_index_from_name(f) is not None]
    return sorted(files, key=spike_index_from_name)


def has_files(basename, trailers, suffix=False):
    if suffix:
        return all(os.path.exists(f"{basename}{sufx}") for sufx in trailers)
    return all(os.path.exists(f"{basename}.{ext}") for ext in trailers)


def symlink_force(source, target):
    try:
        symlink_relative(source, target)
    except OSError as e:
        if e.errno == errno.EEXIST:
            os.remove(target)
            symlink_relative(source, target)
        else:
            raise e

def ensure_real_directory(path: Union[Path, str]) -> Path:
    """Return ``path`` as a real directory, replacing a directory symlink if needed.

    Writing files through a directory symlink can clobber an upstream block
    (for example Class2D ``relion/Micrographs`` pointing at picking ``mrc/``).
    """
    path = Path(path)
    if path.is_symlink():
        path.unlink()
    path.mkdir(parents=True, exist_ok=True)
    return path


def symlink_relative(target: Union[Path, str], destination: Union[Path, str]):
    """Create a symlink pointing to ``target`` from ``location``.
    Args:
        target: The target of the symlink (the file/directory that is pointed to)
        destination: The location of the symlink itself.
    """
    target = Path(target)
    destination = Path(destination)
    if target.exists():
        target = target.resolve()
    elif not target.is_absolute():
        target = Path.cwd() / target
    target_dir = destination.parent
    target_dir.mkdir(exist_ok=True, parents=True)
    # relpath must start from the real directory. The destination often sits under a
    # directory symlink (/nfs/bartesaghilab/micromon -> /fastrs/bartesaghi/micromon);
    # a link computed from the logical path does not resolve once the kernel walks it.
    relative_source = os.path.relpath(target, target_dir.resolve())
    dir_fd = os.open(str(target_dir.absolute()), os.O_RDONLY)
    try:
        os.symlink(relative_source, destination.name, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)

def symlink_relative_pattern(pattern, destination, exclude_substring=None):
    source = Path(pattern).parent
    wildcard = Path(pattern).name
    dest_dir = Path(destination)
    dest_dir.mkdir(parents=True, exist_ok=True)
    if not source.is_dir():
        return
    for src in sorted(source.glob(wildcard)):
        if exclude_substring and exclude_substring in src.name:
            continue
        if not src.is_file() and not src.is_symlink():
            continue
        dest = dest_dir / src.name
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        symlink_force(str(src), str(dest))

def makedirs_list(paths):
    [os.makedirs(f) for f in paths if not os.path.exists(f) and not os.path.islink(f)]


def get_project_root() -> Path:
    return Path(__file__).parent.parent.parent.parent.resolve()


def get_src_path() -> Path:
    """Returns Path of the src/ folder."""
    return get_project_root().joinpath("src")


def get_relative_path(path: Union[str, Path]) -> Path:
    """Returns Path relative to src/ folder."""
    # return Path(path).resolve().relative_to(get_src_path())
    try:
        return Path(path).resolve().relative_to(get_src_path())
    except:
        return path


def movie2regex(pattern, filename="*"):
    """Translate the pattern in movie_pattern to RegEx, used to search corresponding frame files

        The following tags in the pattern will be replaced by regular expression
        ---------------------------------------------------------
        TILTSERIES -> name of the tiltseries
        SCANORD -> scanning order (i.e. 000, 001, 002, ...)
        ANGLE -> tilt angles (i.e. -0.0, 10, 0.5, ...)

    Parameters
    ----------
    pattern : str
        Pattern of filename
    filename : str
        Name of the tilt-series

    Returns
    -------
    str
        RegEx
    """
    DELIMITERS = ["[", "]", "<", ">", "{", "}", "_", "-", ".", "(", ")", "|"]

    STAR = "[\\w,\\W]+"
    STAR_NUM_LETTER_ONLY = "[0-9a-zA-Z]+"

    # starts with
    regex = "^" + pattern

    # add escape to these special characters
    for d in DELIMITERS:
        regex = regex.replace(d, f"\\{d}")
        filename = filename.replace(d, f"\\{d}")

    if filename == "*":
        regex = regex.replace("TILTSERIES", "(%s)" % (STAR))
    else:
        regex = regex.replace("TILTSERIES", "(" + filename + ")")

    regex = regex.replace("SCANORD", "(\\d+)")
    regex = regex.replace("ANGLE", "([+-]?[0-9]+(\\.[0-9]+)?)")

    regex = regex.replace("*", STAR_NUM_LETTER_ONLY)

    # ends with
    regex += "$"

    return regex
