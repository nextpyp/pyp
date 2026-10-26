"""Per-class numbers from a scratch 2D classification parameter file.

Read the file while the iteration still has it. Callers send the aggregates to
the website and leave the parameter file in scratch.
"""

from pathlib import Path

import numpy as np

from pyp.inout.metadata import frealign_parfile
from pyp.inout.metadata.cistem_star_file import (
    BEST_2D_CLASS,
    OCCUPANCY,
    Parameters as CistemParameters,
    SCORE,
    SIGMA,
)


METADATA_LABELS = ("Occupancy", "Score", "Sigma")

_METADATA_KEYS = (
    ("occupancy", "Occupancy"),
    ("score", "Score"),
    ("sigma", "Sigma"),
)


def class_particle_count(value):
    """Particle count stored either as a number or as an aggregate dict."""

    if isinstance(value, dict):
        return value.get("num_particles", 0)
    return value


def website_classes_payload(occ_classes):
    """``(classes, metadata_labels)`` for ``write_classes``.

    Numeric values stay particle counts with no metadata. Dict values produced
    by :func:`class_table_from_parameter_file` fill occupancy, score, and sigma.
    """

    if not occ_classes:
        return [], []
    rows = []
    present = set()
    for cls, value in occ_classes.items():
        metadata = {}
        if isinstance(value, dict):
            for key, label in _METADATA_KEYS:
                if value.get(key) is not None:
                    metadata[label] = float(value[key])
        present.update(metadata.keys())
        rows.append({
            "class_num": int(cls),
            "num_particles": int(class_particle_count(value)),
            "metadata": metadata,
        })
    labels = [label for label in METADATA_LABELS if label in present]
    return rows, labels


def class_table_from_parameter_file(path, num_classes):
    """Aggregate one iteration's parameter file.

    ``path`` may be a FREALIGN ``.par`` or ``.parx``, or a binary ``.cistem``.
    Class id is ``FILM`` in the text formats and ``BEST_2D_CLASS`` in cisTEM.
    The returned dict is keyed by 1-based class number and includes empty classes.
    """

    path = Path(path)
    num_classes = int(num_classes)
    if str(path).endswith(".cistem"):
        data, class_col, _occ_col, sigma_col, score_col = _read_cistem(path)
    else:
        data, class_col, _occ_col, sigma_col, score_col = _read_par(path)
    return _aggregate(data, class_col, sigma_col, score_col, num_classes)


def _read_par(path):
    par = frealign_parfile.Parameters.from_file(path)
    data = par.data
    names = _header_names(getattr(par, "prologue", None))
    ncols = 0 if data is None or getattr(data, "size", 0) == 0 else int(data.shape[1])
    if names is None:
        names = _fallback_names(ncols)
    return (
        data,
        _name_index(names, "FILM", 7),
        _name_index(names, "OCC", 11 if ncols != 17 else 12),
        _name_index(names, "SIGMA", 13 if ncols != 17 else 14),
        _name_index(names, "SCORE", 14 if ncols != 17 else 15),
    )


def _header_names(prologue):
    for line in prologue or []:
        if not str(line).lstrip().startswith("C"):
            continue
        tokens = str(line).split()[1:]
        upper = [token.upper() for token in tokens]
        if "FILM" in upper:
            return upper
    return None


def _fallback_names(ncols):
    # FREALIGNX inserts PSHIFT before OCC. Extended files keep that prefix.
    if ncols == 17 or ncols == 46:
        return [
            "NO", "PSI", "THETA", "PHI", "SHX", "SHY", "MAG", "FILM",
            "DF1", "DF2", "ANGAST", "PSHIFT", "OCC", "LOGP", "SIGMA", "SCORE", "CHANGE",
        ]
    return [
        "NO", "PSI", "THETA", "PHI", "SHX", "SHY", "MAG", "FILM",
        "DF1", "DF2", "ANGAST", "OCC", "LOGP", "SIGMA", "SCORE", "CHANGE",
    ]


def _name_index(names, name, fallback):
    if names and name in names:
        return names.index(name)
    return fallback


def _read_cistem(path):
    par = CistemParameters.from_file(str(path))
    data = par.get_data()
    codes = [int(col[0]) for col in par._active_columns]

    def column(code):
        return codes.index(code) if code in codes else None

    return data, column(BEST_2D_CLASS), column(OCCUPANCY), column(SIGMA), column(SCORE)


def _aggregate(data, class_col, sigma_col, score_col, num_classes):
    result = {}
    total = 0
    class_ids = None
    if data is not None and getattr(data, "size", 0) and class_col is not None and data.shape[0] > 0:
        total = int(data.shape[0])
        class_ids = np.rint(data[:, class_col]).astype(int)
    for cls in range(1, num_classes + 1):
        if class_ids is None:
            count = 0
            mask = None
        else:
            mask = class_ids == cls
            count = int(np.count_nonzero(mask))
        result[cls] = {
            "num_particles": count,
            # refine2d leaves the OCC column at 0 and stores the class in FILM.
            # Class occupancy is the share of particles assigned to the class.
            "occupancy": (100.0 * count / total) if total else 0.0,
            "score": _mean(data, mask, score_col, count),
            "sigma": _mean(data, mask, sigma_col, count),
        }
    return result


def _mean(data, mask, column, count):
    if count == 0 or column is None or mask is None:
        return 0.0
    return float(np.mean(data[mask, column]))
