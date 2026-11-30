"""Build and write 3DAVG / MPI_Classification protocol files from live SVA settings."""

from __future__ import annotations

import os
import shutil
from copy import deepcopy
from xml.etree.ElementTree import Element, ElementTree

XML_SECTIONS = ("general", "center", "class", "refine", "mra")

# Mode 0 (centering) writes mask/filters/search into the mra section, matching parse_xml.
_ACTIVE_SECTION = {0: "mra", 1: "class", 2: "refine", 3: "mra"}
_SECTION_PREFIX = {"class": "class", "refine": "refine", "mra": "mra"}

def volumes_filename(dataset, iteration, mode, volumes=None):
    """Input volumes list for this iteration and mode."""
    if volumes:
        return str(volumes)
    dataset = str(dataset)
    iteration = int(iteration)
    mode = int(mode)
    if mode == 0:
        return f"{dataset}_original_volumes.txt"
    if mode == 1 and iteration > 1:
        return f"{dataset}_iteration_{iteration - 1:03d}_alignments_to_reference_0.txt"
    return f"{dataset}_volumes_pre_centered_clean.txt"


def protocol_stem(iteration, mode):
    return f"iteration_{int(iteration):03d}_mode_{int(mode)}"


def _lookup(mp, sp, name, default=None):
    """Prefer stripped 3DAVG keys in ``sp``, then ``sva_*`` / raw keys in ``mp``."""
    if sp is not None and name in sp and sp[name] is not None:
        return sp[name]
    if mp is not None:
        for key in (f"sva_{name}", name):
            if key in mp and mp[key] is not None:
                return mp[key]
    return default


def _as_int(value, default):
    if value is None:
        return default
    return int(value)


def _as_flag(value, default=1):
    if value is None:
        return default
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("0", "false", "no", "off"):
            return 0
        if lowered in ("1", "true", "yes", "on"):
            return 1
    return 1 if value else 0


def _split_pair(value, label):
    if value is None:
        raise ValueError(f"Filter setting is required - {label}")
    parts = [part.strip() for part in str(value).split(",")]
    if len(parts) != 2:
        raise ValueError(
            "Filter should be defined clearly by cutoff,sigma, which is separated by comma."
        )
    return _maybe_number(parts[0]), _maybe_number(parts[1])


def _split_mask(value):
    if value is None:
        raise ValueError("Mask should be defined by x,y,z, which is separated by comma.")
    parts = [part.strip() for part in str(value).split(",")]
    if len(parts) != 3:
        raise ValueError("Mask should be defined by x,y,z, which is separated by comma.")
    return tuple(_maybe_number(part) for part in parts)


def _maybe_number(token):
    text = str(token).strip()
    try:
        if any(char in text for char in ".eE"):
            return float(text)
        return int(text)
    except ValueError:
        return text


def _xml_text(value):
    if value is None:
        return ""
    return str(value)


def _default_config(dataset, iteration, mode, volumes):
    return {
        "general": {
            "volumes": volumes,
            "pattern": dataset,
            "current_iteration": iteration,
            "mode": mode,
            "image_geometry": {
                "volume_size": 100,
                "volume_cut_offset": 0,
            },
            "image_operations": {
                "padding_size": 1,
                "gaussian_filter": 0,
            },
            "metric": {
                "number_of_candidate_peaks_to_search": 25,
                "number_of_alignment_candidates": 1,
                "use_mutual_correlation": 1,
                "use_missing_wedge": 1,
                "use_wedge_overlap_normalization": 1,
                "alignment_mode": 2 if mode == 0 else 0,
            },
        },
        "center": {
            "loop_iterations": 1,
            "apply_rotational_symmetry": 1,
            "compute_variance_map": 0,
        },
        "class": {
            "class_number_of_classes": 10,
            "class_cutoff_percentage_pre": 0.9,
            "class_cutoff_percentage": 0.9,
            "class_cutoff_selection": 0.8,
            "class_binning_factor": 2,
            "class_use_symmetrization": 1,
            "class_image_window_x": 25,
            "class_image_window_y": 25,
            "class_image_window_z": 18,
            "class_image_window_sigma": 0,
            "class_file_image_window": "",
            "class_file_image_threshold": 0.252,
            "class_high_pass_cutoff": 0.05,
            "class_high_pass_decay": 0.01,
            "class_low_pass_cutoff": 0.25,
            "class_low_pass_decay": 0.05,
            "class_bfactor": 0,
        },
        "refine": {
            "refine_use_symmetrization": 1,
            "refinement_iterations": 3,
            "refinement_fsc": 0,
            "refine_image_window_x": 32,
            "refine_image_window_y": 32,
            "refine_image_window_z": 32,
            "refine_image_window_sigma": 4,
            "refine_file_image_window": "",
            "refine_file_image_threshold": 1.67,
            "refine_high_pass_cutoff": 0.05,
            "refine_high_pass_decay": 0.01,
            "refine_low_pass_cutoff": 0.1,
            "refine_low_pass_decay": 0.05,
            "refine_bfactor": 0,
            "refine_out_of_plane_search_range": 0.0,
            "refine_shifts_tolerance": 10.0,
        },
        "mra": {
            "mra_initial_classes": "",
            "mra_axis_correction_x": 0,
            "mra_axis_correction_y": 0,
            "mra_axis_correction_z": 0,
            "mra_reset_initial_alignments": 1,
            "mra_use_symmetrization": 1,
            "mra_image_window_x": 32,
            "mra_image_window_y": 32,
            "mra_image_window_z": 32,
            "mra_image_window_sigma": 4,
            "mra_raw_square_window_size": 5,
            "mra_file_image_window": "",
            "mra_file_image_threshold": 0.473,
            "mra_high_pass_cutoff": 0.05,
            "mra_high_pass_decay": 0.01,
            "mra_low_pass_cutoff": 0.1,
            "mra_low_pass_decay": 0.05,
            "mra_bfactor": 0,
            "mra_out_of_plane_search_range": 0.0,
            "mra_shifts_tolerance": 10.0,
        },
    }


def _apply_window_filters(section, prefix, mask, mask_sigma, highpass, lowpass, symmetry):
    window_x, window_y, window_z = mask
    high_cutoff, high_decay = highpass
    low_cutoff, low_decay = lowpass
    section[f"{prefix}_use_symmetrization"] = symmetry
    section[f"{prefix}_image_window_x"] = window_x
    section[f"{prefix}_image_window_y"] = window_y
    section[f"{prefix}_image_window_z"] = window_z
    section[f"{prefix}_image_window_sigma"] = mask_sigma
    section[f"{prefix}_high_pass_cutoff"] = high_cutoff
    section[f"{prefix}_high_pass_decay"] = high_decay
    section[f"{prefix}_low_pass_cutoff"] = low_cutoff
    section[f"{prefix}_low_pass_decay"] = low_decay


def build_sva_protocol(mp, sp, volumes=None):
    """Snapshot current SVA settings into a protocol dict for XML generation.

    ``mp`` is the pyp parameter dict (``sva_*`` keys). ``sp`` is the 3DAVG dict
    used by ``sva_iterate`` (stripped ``sva_`` prefix plus ``iter`` / ``mode``).
    """
    mp = mp or {}
    sp = sp or {}

    iteration = _as_int(_lookup(mp, sp, "iter", _lookup(mp, sp, "refine_iter")), None)
    mode = _as_int(_lookup(mp, sp, "mode"), None)
    if iteration is None or iteration < 1:
        raise ValueError("Iteration must be a positive integer.")
    if mode is None or mode < 0 or mode > 3:
        raise ValueError("Only modes 0 - 3 are supported")

    dataset = str(_lookup(mp, sp, "dataset", mp.get("data_set") or "DEFAULT_PATTERN"))
    volumes_path = volumes_filename(dataset, iteration, mode, volumes=volumes)

    highpass = _split_pair(_lookup(mp, sp, "highpass"), "highpass")
    lowpass = _split_pair(_lookup(mp, sp, "lowpass"), "lowpass")
    if float(highpass[0]) >= float(lowpass[0]):
        raise ValueError(
            f"Your low-pass cutoff {lowpass[0]} should be higher than high-pass cutoff {highpass[0]}"
        )
    mask = _split_mask(_lookup(mp, sp, "mask", "25,25,25"))
    mask_sigma = _maybe_number(_lookup(mp, sp, "mask_sigma", 4))
    symmetry = _as_int(_lookup(mp, sp, "symmetry", 1), 1)

    config = _default_config(dataset, iteration, mode, volumes_path)
    volume_size = _as_int(mp.get("tomo_ext_size"), 0)
    if volume_size <= 0:
        raise ValueError(
            "Sub-volume size is not set: average sub-volumes written by a Sub-volume "
            "Extraction block, with the STA blocks (STA centering first)."
        )
    config["general"]["image_geometry"]["volume_size"] = volume_size
    config["general"]["image_geometry"]["volume_cut_offset"] = _as_int(
        _lookup(mp, sp, "zcorr", 0), 0
    )
    config["class"]["class_number_of_classes"] = _as_int(
        _lookup(mp, sp, "classes", _lookup(mp, sp, "class_num", 10)), 10
    )

    centering_iterations = _lookup(mp, sp, "centering_iterations")
    if centering_iterations is not None:
        config["center"]["loop_iterations"] = _as_int(centering_iterations, 1)
    if _lookup(mp, sp, "centering_symmetry") is not None:
        config["center"]["apply_rotational_symmetry"] = _as_flag(
            _lookup(mp, sp, "centering_symmetry"), 1
        )

    # parse_xml remapped mode 0 onto the mra section before applying settings.
    mapped_mode = 3 if mode == 0 else mode
    section_name = _ACTIVE_SECTION[mode]
    prefix = _SECTION_PREFIX[section_name]
    _apply_window_filters(
        config[section_name],
        prefix,
        mask,
        mask_sigma,
        highpass,
        lowpass,
        symmetry,
    )

    if mapped_mode == 1:
        if _lookup(mp, sp, "pre_selection_fraction") is not None:
            config["class"]["class_cutoff_percentage_pre"] = _maybe_number(
                _lookup(mp, sp, "pre_selection_fraction")
            )
        if _lookup(mp, sp, "cluster_selection_fraction") is not None:
            config["class"]["class_cutoff_percentage"] = _maybe_number(
                _lookup(mp, sp, "cluster_selection_fraction")
            )
        if _lookup(mp, sp, "class_selection_fraction") is not None:
            config["class"]["class_cutoff_selection"] = _maybe_number(
                _lookup(mp, sp, "class_selection_fraction")
            )
    elif mapped_mode == 2:
        if _lookup(mp, sp, "class_refinement_iterations") is not None:
            config["refine"]["refinement_iterations"] = _as_int(
                _lookup(mp, sp, "class_refinement_iterations"), 3
            )
    elif mapped_mode == 3:
        if _lookup(mp, sp, "pre_selection_fraction_centering") is not None:
            config["class"]["class_cutoff_percentage"] = _maybe_number(
                _lookup(mp, sp, "pre_selection_fraction_centering")
            )

    if mapped_mode in (0, 2, 3) and _lookup(mp, sp, "use_mutual_correlation") is False:
        config["general"]["metric"]["use_mutual_correlation"] = 0

    if mapped_mode in (2, 3):
        config[section_name][f"{prefix}_out_of_plane_search_range"] = _maybe_number(
            _lookup(mp, sp, "tol_angle", 10)
        )
        config[section_name][f"{prefix}_shifts_tolerance"] = _maybe_number(
            _lookup(mp, sp, "tol_shifts", 10)
        )
        config["general"]["metric"]["number_of_candidate_peaks_to_search"] = _as_int(
            _lookup(mp, sp, "peaks_to_search", 25), 25
        )
        if _lookup(mp, sp, "use_missing_wedge") is False:
            config["general"]["metric"]["use_missing_wedge"] = 0
        elif _lookup(mp, sp, "use_missing_wedge_overlap_normalization") is False:
            config["general"]["metric"]["use_wedge_overlap_normalization"] = 0

    if mapped_mode == 3 and _lookup(mp, sp, "reset_alignments") is False:
        config["mra"]["mra_reset_initial_alignments"] = 0

    return {
        "dataset": dataset,
        "iter": iteration,
        "mode": mode,
        "general": config["general"],
        "center": config["center"],
        "class": config["class"],
        "refine": config["refine"],
        "mra": config["mra"],
    }


def _append_tree(parent, data):
    for key, value in data.items():
        child = Element(key)
        parent.append(child)
        if isinstance(value, dict):
            _append_tree(child, value)
        else:
            child.text = _xml_text(value)


def write_sva_xml(protocol, path):
    """Write the NBF XML that MPI_Classification consumes."""
    root = Element("config")
    for section in XML_SECTIONS:
        node = Element(section)
        root.append(node)
        _append_tree(node, protocol[section])

    tree = ElementTree(root)
    try:
        from xml.etree.ElementTree import indent

        indent(tree, space="\t")
    except ImportError:
        pass
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return path


def _toml_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    raise TypeError(f"Unsupported TOML value: {type(value)!r}")


def write_toml(data, path):
    """Write a nested dict of scalars as TOML tables."""

    def emit(handle, table, prefix=""):
        scalars = [(key, value) for key, value in table.items() if not isinstance(value, dict)]
        children = [(key, value) for key, value in table.items() if isinstance(value, dict)]
        for key, value in scalars:
            handle.write(f"{key} = {_toml_value(value)}\n")
        for key, value in children:
            path_name = f"{prefix}.{key}" if prefix else key
            handle.write(f"\n[{path_name}]\n")
            emit(handle, value, path_name)

    with open(path, "w") as handle:
        emit(handle, data)
    return path


def write_sva_protocol(protocol, dest_dir="protocol"):
    """Write a TOML snapshot and the XML used by MPI_Classification / MRA swarm."""
    os.makedirs(dest_dir, exist_ok=True)
    stem = protocol_stem(protocol["iter"], protocol["mode"])
    toml_path = os.path.join(dest_dir, f"{stem}.toml")
    xml_exe = os.path.join(dest_dir, f"{stem}.exe.xml")
    xml_path = os.path.join(dest_dir, f"{stem}.xml")

    write_toml(deepcopy(protocol), toml_path)
    write_sva_xml(protocol, xml_exe)
    shutil.copy2(xml_exe, xml_path)
    return xml_exe


def required_xml_fields_present(xml_root):
    """Fields MPI_Classification errors on if missing."""
    found = {
        "current_iteration": xml_root.find("general/current_iteration") is not None,
        "class_number_of_classes": xml_root.find("class/class_number_of_classes") is not None,
        "loop_iterations": xml_root.find("center/loop_iterations") is not None,
        "refinement_iterations": xml_root.find("refine/refinement_iterations") is not None,
    }
    return all(found.values()), found
