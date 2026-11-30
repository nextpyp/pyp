"""Final reference products and preserved particle inputs for TOMO ab initio.

Transformed VDAM poses accompany the website map. Downstream jobs start from
the unchanged pre-VDAM particles and membrane-normal priors. Their active reuse
assumes an upright reference whose directed +Z is the intended normal, with
free spin in the first search. Raw RELION checkpoints are never changed.
"""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shlex
import tempfile

import numpy as np

from pyp.analysis.geometry import relion_angles_from_matrix, relion_rotation_matrix


logger = logging.getLogger(__name__)
VERSION = "simple-symmetry-v6"
STATE = "initial_model_state.json"
VDAM_REQUEST = "vdam_request.json"
INPUT_RECORD = "particle_input/source.json"
ANGLES = ["_rlnAngle" + axis for axis in ("Rot", "Tilt", "Psi")]
ORIGINS = ["_rlnOrigin" + axis + "Angst" for axis in "XYZ"]


@contextmanager
def output_lock(job_dir):
    """One writer owns VDAM, its pending marker, and derived finalization."""
    with (Path(job_dir) / "initial_model.lock").open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another ab-initio job is writing {job_dir}") from error
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _json(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _fingerprint(path):
    path = Path(path).resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest()}


def effective_symmetry(settings):
    symmetry = settings["symmetry"].upper()
    if settings["run_c1"] and not re.fullmatch(r"[CD][1-9]\d*|T|O|I[1-4]?", symmetry):
        raise ValueError("C1 finalization supports proper Cn, Dn, T, O and I1–I4 groups; "
                         "disable Run in C1 for other native RELION symmetry modes")
    return "C1" if settings["run_c1"] else symmetry


def vdam_request(parameters, continue_key):
    """Conservative snapshot: scientific RELION fields and input-grid settings.

    A changed request must not relabel a complete raw map as a new VDAM result.
    SLURM resource changes and clearing Continue do not alter this snapshot.
    """
    from pyp.system.project_params import parameters_for_storage

    parameters = parameters_for_storage(parameters)
    if parameters.get("micromon_block"):
        from .relion5 import _ensure_spa_initial_particle_params

        _ensure_spa_initial_particle_params(parameters)
    inputs = {"data_parent", "data_mode", "data_bin", "extract_bin", "scope_pixel",
              "particle_rad", "particle_sym", "vdam_minibatches"}
    return {key: value for key, value in parameters.items()
            if key != continue_key and (key.startswith("relion_") or key in inputs)}


def check_vdam_request(job_dir, request, require_record=True):
    path = Path(job_dir) / VDAM_REQUEST
    if not path.is_file():
        if require_record:
            raise ValueError("The existing C1 map has no saved VDAM request. "
                             "Use a fresh ab-initio block; raw files were retained.")
        return
    if json.loads(path.read_text()) != request:
        raise ValueError("VDAM parameters changed after the raw result was created. "
                         "Use Continue for a compatible checkpoint or create a fresh block.")


def save_vdam_request(job_dir, request):
    _json(Path(job_dir) / VDAM_REQUEST, request)


def validate_continue(optimiser, expected_symmetry):
    """Check native checkpoint symmetry before Continue may prune later files."""
    from .relion5 import _relion_directory, _relion_scalar_values

    optimiser = Path(optimiser).resolve()
    values = _relion_scalar_values(optimiser, "data_optimiser_general")
    stored = values.get("_rlnOrientSamplingStarFile")
    if not stored:
        raise ValueError(f"Cannot establish native checkpoint symmetry: {optimiser}")
    sampling = Path(stored)
    if not sampling.is_absolute():
        root = next((parent for parent in optimiser.parents if parent.name == "relion"),
                    _relion_directory())
        sampling = root / sampling
    actual = _relion_scalar_values(sampling, "data_sampling_general").get("_rlnSymmetryGroup")
    if actual is None or actual.upper() != expected_symmetry.upper():
        raise ValueError(f"Checkpoint symmetry is {actual or 'unknown'}, expected {expected_symmetry}. "
                         "Start a fresh ab-initio block to change the VDAM symmetry.")


def _needs_alignment(settings):
    return settings["run_c1"] and settings["symmetry"].upper() != "C1"


def _particle_identity(path, labels=None):
    """Read stable identity keys; compare by key rather than row order."""
    from pyp.inout.metadata import pyp_metadata

    particles = pyp_metadata._particle_table_from_star_tables(
        pyp_metadata.parse_star_tables(str(path))
    )
    choices = (("rlnTomoParticleName",), ("rlnTomoName", "rlnTomoParticleId"),
               ("rlnImageName",))
    if labels is None:
        labels = next((names for names in choices if set(names).issubset(particles)), None)
    if labels is None or not set(labels).issubset(particles):
        raise ValueError(f"No matching stable particle identity fields in {path}")
    keys = particles[list(labels)]
    if keys.empty or keys.isna().to_numpy().any():
        raise ValueError(f"Missing particle identity in {path}")
    identities = [tuple(row) for row in keys.to_numpy().tolist()]
    if any(value in ("", ".", "?") for row in identities for value in row):
        raise ValueError(f"Missing particle identity in {path}")
    if len(set(identities)) != len(identities):
        raise ValueError(f"Duplicate particle identity in {path}")
    return tuple(labels), set(identities)


def _identity_digest(labels, identities):
    encoded = json.dumps([labels, sorted(identities)], separators=(",", ":"),
                         ensure_ascii=False).encode()
    return {"fields": list(labels), "count": len(identities),
            "sha256": hashlib.sha256(encoded).hexdigest()}


def input_record(job_dir):
    """Validate and return the immutable pre-VDAM particle-input snapshot."""
    job_dir = Path(job_dir).resolve()
    path = job_dir / INPUT_RECORD
    if not path.is_file():
        raise FileNotFoundError(f"Missing pre-VDAM particle input snapshot: {path}")
    payload = path.read_bytes()
    record = json.loads(payload)
    if record.get("version") != VERSION:
        raise ValueError(f"Incompatible pre-VDAM input snapshot: {path}")
    for entry in record.get("sources", []) + record.get("outputs", []):
        if _fingerprint(entry["path"]) != entry:
            raise ValueError(f"Pre-VDAM input changed; create a fresh block: {entry['path']}")
    source_lookup = {entry["path"]: entry for entry in record.get("sources", [])}
    if source_lookup.get(record.get("source_ios")) != record.get("source_ios_fingerprint"):
        raise ValueError(f"Inconsistent source IOS fingerprint in {path}")
    for label, entry in record.get("source_member_fingerprints", {}).items():
        if source_lookup.get(entry.get("path")) != entry:
            raise ValueError(f"Inconsistent source member fingerprint for {label} in {path}")
    recorded = {entry["path"] for entry in record.get("outputs", [])}
    required = {record.get("input_ios"), record.get("particles")}
    if not required.issubset(recorded):
        raise ValueError(f"Incomplete pre-VDAM input snapshot: {path}")
    stored_members = {}
    for line in Path(record["input_ios"]).read_text().splitlines():
        fields = shlex.split(line, comments=True)
        if len(fields) >= 2 and fields[0].startswith("_rlnTomo"):
            stored_members[fields[0]] = fields[1]
    expected_members = dict(record["source_members"])
    expected_members["_rlnTomoParticlesFile"] = record["particles"]
    for label, expected in expected_members.items():
        stored = stored_members.get(label)
        if stored is None or Path(stored).resolve() != Path(expected).resolve():
            raise ValueError(f"Pre-VDAM IOS member changed: {label} in {record['input_ios']}")
    labels, identities = _particle_identity(record["particles"])
    if _identity_digest(labels, identities) != record.get("identity"):
        raise ValueError(f"Particle identity changed in pre-VDAM input: {path}")
    if path.read_bytes() != payload:
        raise ValueError("Pre-VDAM input snapshot changed while validating it; retry")
    record["record_path"] = str(path)
    record["record_fingerprint"] = _fingerprint(path)
    return record


def capture_input(job_dir, source_ios, ios_members):
    """Freeze the exact IOS and full particle STAR passed to fresh TOMO VDAM."""
    job_dir = Path(job_dir).resolve()
    source_ios = Path(source_ios).resolve(strict=True)
    members = {label: Path(value).resolve(strict=True)
               for label, value in ios_members.items()}
    particle_label = "_rlnTomoParticlesFile"
    if particle_label not in members:
        raise ValueError("Pre-VDAM IOS has no particle STAR")
    labels, identities = _particle_identity(members[particle_label])
    source_entries = [_fingerprint(source_ios)]
    source_entries.extend(_fingerprint(value) for value in members.values())
    source_entries = sorted(
        {entry["path"]: entry for entry in source_entries}.values(),
        key=lambda entry: entry["path"],
    )
    snapshot_dir = job_dir / "particle_input"
    if snapshot_dir.is_symlink():
        raise ValueError(f"Particle-input snapshot must be owned by this block: {snapshot_dir}")
    record_path = job_dir / INPUT_RECORD
    if record_path.exists():
        existing = input_record(job_dir)
        if existing["source_ios"] != str(source_ios) or existing["sources"] != source_entries:
            raise ValueError("Pre-VDAM input differs from the immutable saved snapshot")
        return existing

    if snapshot_dir.exists() and any(snapshot_dir.iterdir()):
        raise ValueError(f"Incomplete pre-VDAM snapshot without a commit record: {snapshot_dir}")
    pending = Path(tempfile.mkdtemp(prefix="particle_input.pending-", dir=job_dir))
    particle_copy = pending / "particles.star"
    ios_copy = pending / "optimisation_set.star"
    final_particles = snapshot_dir / particle_copy.name
    final_ios = snapshot_dir / ios_copy.name
    if particle_copy.exists() or ios_copy.exists():
        raise ValueError(f"Refusing to overwrite an unrecorded pre-VDAM snapshot: {snapshot_dir}")
    particle_copy.write_bytes(members[particle_label].read_bytes())
    snapshot_members = dict(members)
    snapshot_members[particle_label] = final_particles
    _write_ios(source_ios, ios_copy, snapshot_members)
    output_entries = [_fingerprint(particle_copy), _fingerprint(ios_copy)]
    for entry, final_path in zip(output_entries, (final_particles, final_ios)):
        entry["path"] = str(final_path)
    for entry in source_entries:
        if _fingerprint(entry["path"]) != entry:
            raise ValueError("Pre-VDAM source changed while saving its input snapshot")
    source_lookup = {entry["path"]: entry for entry in source_entries}
    payload = {
        "version": VERSION,
        "source_ios": str(source_ios),
        "source_ios_fingerprint": source_lookup[str(source_ios)],
        "source_members": {label: str(value) for label, value in members.items()},
        "source_member_fingerprints": {
            label: source_lookup[str(value)] for label, value in members.items()
        },
        "sources": source_entries,
        "particles": str(final_particles),
        "input_ios": str(final_ios),
        "outputs": output_entries,
        "identity": _identity_digest(labels, identities),
    }
    # Commit the complete directory at once; an interrupted copy leaves only
    # an uncommitted staging folder and can be retried without touching inputs.
    _json(pending / "source.json", payload)
    os.replace(pending, snapshot_dir)
    return input_record(job_dir)


def particle_input(job_dir, raw_ios, settings=None):
    """Return the saved source-pose IOS for downstream reference-only use."""
    record = _ready(job_dir, settings)
    raw_ios = Path(raw_ios).resolve()
    if record is None:
        return raw_ios
    if str(raw_ios) != record["raw_ios"]:
        raise ValueError("The newest raw iteration differs from the finalized initial model")
    return Path(record["input_ios"])


def begin(job_dir, settings):
    """Invalidate an old handoff before continuation can change raw products."""
    job_dir = Path(job_dir).resolve()
    _json(job_dir / STATE, {"version": VERSION, "status": "pending",
                            "particle_policy": "reference_only", "settings": settings})


def _moved_record(record, job_dir):
    """Rebase a ready record that a project import or block copy brought from another folder.

    The raw iterations live in the job folder, so raw_ios names the folder the
    record was written in. The copy keeps every file byte for byte except the
    STAR files, whose block names it renames. So the block's own non-STAR files
    (maps, transforms.json) must still match their hashes. Files in other blocks
    are checked where they are when the copy stayed in the same project (a
    re-run parent makes the copy stale). After an import from another project
    they belong to that project and are not checked. Returns None for a record
    written here, raises when a product is missing or changed.
    """
    job_dir = Path(job_dir).resolve()
    old = Path(record.get("raw_ios") or "").parent
    if old == job_dir:
        return None
    if len(old.parents) < 4 or len(job_dir.parents) < 4:
        raise ValueError(f"Copied initial-model record is not in a block folder: {old}")
    # <project>/<block>/relion/InitialModel/job001
    old_block, new_block = old.parents[2], job_dir.parents[2]
    same_project = old_block.parent == new_block.parent

    def rebase(value):
        try:
            return new_block / Path(value).relative_to(old_block)
        except ValueError:
            return None

    rebased = dict(record)
    for key in ("map", "ios", "raw_ios", "input_ios"):
        path = rebase(record.get(key) or "")
        if path is None:
            raise ValueError(f"Copied initial-model record names a file outside its block: {record.get(key)}")
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Copied initial-model product is missing: {path}")
        rebased[key] = str(path)
    def matches(path, entry):
        try:
            return _fingerprint(path)["sha256"] == entry["sha256"]
        except OSError:
            return False

    for entry in record.get("sources", []) + record.get("outputs", []):
        path = rebase(entry["path"])
        if path is None:
            if same_project and not matches(entry["path"], entry):
                raise ValueError(f"Initial-model source changed; rerun finalization: {entry['path']}")
        elif path.suffix != ".star" and not matches(path, entry):
            raise ValueError(f"Copied initial-model product changed; rerun finalization: {path}")
    return rebased


def _ready(job_dir, settings=None):
    path = Path(job_dir) / STATE
    if not path.is_file():
        return None  # Legacy producers have no derived-frame contract.
    payload = path.read_bytes()
    record = json.loads(payload)
    if record.get("status") != "ready" or record.get("version") != VERSION:
        raise ValueError(f"Initial-model finalization is pending or incompatible: {path}")
    if record.get("particle_policy") == "reference_only" and record.get("raw_ios"):
        moved = _moved_record(record, job_dir)
        if moved is not None:
            if settings is not None and settings != record["settings"]:
                raise ValueError(f"Initial-model settings changed; rerun finalization: {path}")
            return moved
    if record.get("particle_policy") != "reference_only":
        raise ValueError(f"Initial-model particle handoff policy is missing: {path}")
    if settings is not None and settings != record["settings"]:
        raise ValueError(f"Initial-model settings changed; rerun finalization: {path}")
    for entry in record["sources"] + record["outputs"]:
        if _fingerprint(entry["path"]) != entry:
            raise ValueError(f"Initial-model product changed; rerun finalization: {entry['path']}")
    recorded = {entry["path"] for entry in record["sources"] + record["outputs"]}
    if not {record["map"], record["ios"], record["raw_ios"],
            record["input_ios"]}.issubset(recorded):
        raise ValueError(f"Incomplete initial-model product record: {path}")
    if path.read_bytes() != payload:
        raise ValueError("Initial-model state changed while resolving its products; retry")
    return record


def resolve(job_dir, raw_ios, settings=None):
    """Return one eligible reference-map/particle-IOS pair from this producer."""
    record = _ready(job_dir, settings)
    raw_ios = Path(raw_ios).resolve()
    if record is None:
        return raw_ios.with_name(raw_ios.name.replace("_optimisation_set.star", "_class001.mrc")), raw_ios
    if str(raw_ios) != record["raw_ios"]:
        raise ValueError("The newest raw iteration differs from the finalized initial model")
    return Path(record["map"]), Path(record["ios"])


def products(job_dir, iteration):
    """Use derived tables for ready final maps; live intermediate plots stay raw."""
    job_dir = Path(job_dir)
    path = job_dir / STATE
    if not path.is_file():
        return job_dir
    record = json.loads(path.read_text())
    if record.get("status") == "ready" and record["settings"]["iteration"] == iteration:
        return Path(_ready(job_dir)["map"]).parent
    return job_dir


def _quote(value):
    value = str(value)
    if "\n" in value or "\r" in value:
        raise ValueError("Multiline STAR values are not supported in native result loops")
    if not value or any(char.isspace() for char in value) or value[0] in "#_;'\"":
        for quote in ("'", '"'):
            if quote not in value:
                return quote + value + quote
        raise ValueError("Cannot quote STAR value containing both quote characters")
    return value


def _rewrite_loop(source, destination, block, change, drop=(), add=()):
    """Rewrite one native single-line STAR loop, retaining every other block."""
    lines = Path(source).read_text().splitlines(keepends=True)
    starts = [i for i, line in enumerate(lines) if line.strip() == block]
    if len(starts) != 1:
        raise ValueError(f"Expected one {block} block in {source}")
    start = starts[0] + 1
    stop = next((i for i in range(start, len(lines)) if lines[i].strip().startswith("data_")), len(lines))
    loops = [i for i in range(start, stop) if lines[i].strip() == "loop_"]
    if len(loops) != 1:
        raise ValueError(f"Expected one loop in {source}:{block}")
    first = loops[0] + 1
    while first < stop and (not lines[first].strip() or lines[first].lstrip().startswith("#")):
        first += 1
    end = first
    columns = []
    while end < stop and lines[end].lstrip().startswith("_"):
        columns.append(lines[end].split()[0])
        end += 1
    kept = [column for column in columns if column not in drop]
    kept += [column for column in add if column not in kept]
    output = lines[:first] + [f"{column} #{i + 1}\n" for i, column in enumerate(kept)]
    count = 0
    for line in lines[end:stop]:
        if not line.strip() or line.lstrip().startswith("#"):
            output.append(line)
            continue
        values = shlex.split(line, comments=True)
        if len(values) != len(columns):
            raise ValueError(f"Malformed native STAR row in {source}:{block}")
        row = dict(zip(columns, values))
        change(row, count)
        output.append(" ".join(_quote(row[column]) for column in kept) + "\n")
        count += 1
    if not count:
        raise ValueError(f"Empty {block} in {source}")
    Path(destination).write_text("".join(output + lines[stop:]))
    return count, [column for column in columns if column in drop]


def _validate_particle_frame(source):
    """Reject unsupported frame metadata before launching native map fitting."""
    text = Path(source).read_text()
    columns = set(re.findall(r"(?m)^\s*(_rln\w+)", text))
    if not set(ANGLES).issubset(columns):
        raise ValueError("Final initial-model particles lack refined Euler angles")
    normals = {"_rlnTomoSubtomogram" + axis for axis in ("Rot", "Tilt", "Psi")}
    if columns.intersection(normals) and not normals.issubset(columns):
        raise ValueError("Incomplete static native-normal angle triplet")
    if columns.intersection(ORIGINS) and not set(ORIGINS).issubset(columns):
        raise ValueError("Incomplete Angstrom origin triplet")
    if any("_rlnOrigin" + axis in columns for axis in "XYZ"):
        raise ValueError("Legacy pixel origins must be converted to Angstroms before alignment")
    # Priors belong to the original input frame. They remain intact in the
    # downstream snapshot and are omitted only from the transformed audit copy.
    dropped = [column for column in columns
               if (re.fullmatch(r"_rlnAngle\w*Prior", column)
                   or re.fullmatch(r"_rlnOrigin[XYZ](?:Prior(?:Angst)?|AngstPrior)", column)
                   or column in {"_rlnAnglePsiFlipRatio", "_rlnAngleRotFlipRatio"})]
    return dropped


def _transform_particles(source, destination, transforms):
    """For map y=R(x-c), P'=P R.T and origin'=origin-P c; static W is fixed."""
    dropped = _validate_particle_frame(source)
    unassigned = 0

    def change(row, index):
        nonlocal unassigned
        number = int(row.get("_rlnClassNumber", 1))
        if number != 0 and number not in transforms:
            raise ValueError(f"Invalid final class {number} in particle row {index + 1}")
        particle = relion_rotation_matrix(*(float(row[column]) for column in ANGLES))
        origin = np.array([float(row.get(column, 0)) for column in ORIGINS])
        if not np.isfinite(origin).all() or not np.isfinite(particle).all():
            raise ValueError(f"Nonfinite pose in particle row {index + 1}")
        static = [float(row.get("_rlnTomoSubtomogram" + axis, 0))
                  for axis in ("Rot", "Tilt", "Psi")]
        if not np.isfinite(static).all():
            raise ValueError(f"Nonfinite native normal in particle row {index + 1}")
        if number == 0:
            # An unvisited row has no assigned reference frame to transform.
            for column in ORIGINS:
                row.setdefault(column, "0")
            unassigned += 1
            return
        rotation, centre = transforms[number]
        new_rotation = particle @ rotation.T
        angles = relion_angles_from_matrix(new_rotation)
        new_origin = origin - particle @ centre
        if not np.allclose(relion_rotation_matrix(*angles), new_rotation, atol=1e-6, rtol=0):
            raise ValueError("Euler conversion failed to preserve the aligned particle frame")
        for column, value in zip(ANGLES + ORIGINS, list(angles) + list(new_origin)):
            row[column] = f"{value:.12g}"

    count, removed = _rewrite_loop(source, destination, "data_particles", change, dropped, ORIGINS)
    return {"particles": count, "cleared_prior_fields": removed,
            "unassigned_particles": unassigned,
            "unassigned_pose_policy": "Class 0 retained in its raw frame; excluded from class plots"}


def _write_ios(source, destination, members):
    lines = []
    replaced = set()
    for line in Path(source).read_text().splitlines(keepends=True):
        fields = shlex.split(line, comments=True)
        if fields and fields[0] in members:
            label = fields[0]
            line = f"{label} {_quote(Path(members[label]).resolve())}\n"
            replaced.add(label)
        lines.append(line)
    if replaced != set(members):
        raise ValueError("Native optimisation set is missing an expected member")
    Path(destination).write_text("".join(lines))


def finish(job_dir, settings, relion_bin, cpus, memory_bytes, ios_members, extension_grant=None):
    """Commit aligned map/audit products and the preserved source-input route."""
    from .symmetry import align_map

    job_dir = Path(job_dir).resolve()
    captured_input = input_record(job_dir)
    try:
        previous = _ready(job_dir, settings)
    except (OSError, ValueError, KeyError):
        previous = None
    if previous is not None:
        return previous["map"]
    begin(job_dir, settings)
    prefix = f"run_it{settings['iteration']:03d}"
    source_ios = job_dir / f"{prefix}_optimisation_set.star"
    members = ios_members(source_ios)
    source_data = members["_rlnTomoParticlesFile"]
    if Path(source_data).resolve() != (job_dir / f"{prefix}_data.star").resolve():
        raise ValueError("Final optimisation set does not reference its own iteration's particles")
    input_labels, input_ids = _particle_identity(captured_input["particles"])
    output_labels, output_ids = _particle_identity(source_data, input_labels)
    if input_labels != output_labels or input_ids != output_ids:
        raise ValueError("Final VDAM particles do not match the captured pre-VDAM population")
    source_model = job_dir / f"{prefix}_model.star"
    maps = [job_dir / f"{prefix}_class{number:03d}.mrc"
            for number in range(1, settings["classes"] + 1)]
    source_paths = list(maps) + [source_ios, source_data, source_model] + list(members.values())
    sources = [_fingerprint(path) for path in sorted({Path(path).resolve() for path in source_paths})]
    sources += captured_input["sources"] + captured_input["outputs"]
    sources.append(captured_input["record_fingerprint"])
    sources = sorted({entry["path"]: entry for entry in sources}.values(),
                     key=lambda entry: entry["path"])
    request_path = job_dir / VDAM_REQUEST
    if request_path.is_file():
        sources.append(_fingerprint(request_path))
    outputs = []
    result_map, result_ios = maps[0], source_ios
    pose_notes = {}
    if _needs_alignment(settings):
        request = hashlib.sha256(json.dumps([VERSION, settings, sources], sort_keys=True).encode()).hexdigest()[:20]
        derived = job_dir / "symmetry" / request
        derived.mkdir(parents=True, exist_ok=True)
        _validate_particle_frame(source_data)
        transforms = {}
        for number, source in enumerate(maps, 1):
            logger.info("Finalizing symmetry %s for initial-model class %s/%s",
                        settings["symmetry"], number, settings["classes"])
            options = {"extension_grant": extension_grant} if extension_grant is not None else {}
            result = align_map(source, derived / f"class{number:03d}", settings["diameter"],
                               settings["symmetry"], relion_bin, cpus, memory_bytes, **options)
            if result.get("scores", {}).get("at_bound"):
                logger.warning("Symmetry center reached its search bound for class %s; "
                               "inspect the final map and recorded alternatives", number)
            rotation = np.asarray(result["rotation"], dtype=float)
            centre = np.asarray(result["centre_A"], dtype=float)
            if (rotation.shape != (3, 3) or centre.shape != (3,)
                    or not np.isfinite(rotation).all() or not np.isfinite(centre).all()
                    or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-7, rtol=0)
                    or not np.isclose(np.linalg.det(rotation), 1, atol=1e-7, rtol=0)):
                raise ValueError("Invalid final symmetry transform")
            transforms[number] = rotation, centre
            # Preserve the native output under its real iteration name, in an
            # isolated derived folder outside the checkpoint-discovery glob.
            output = derived / source.name
            output.write_bytes(Path(result["symmetrized_map"]).read_bytes())
            outputs += [_fingerprint(output), _fingerprint(result["aligned_map"])]
            native_record = derived / f"class{number:03d}" / "RESULT.json"
            if native_record.is_file():
                outputs.append(_fingerprint(native_record))
        data = derived / f"{prefix}_data.star"
        pose_notes = _transform_particles(source_data, data, transforms)
        model = derived / source_model.name

        def reference(row, index):
            number = index + 1
            if number not in transforms:
                raise ValueError("Model class count differs from configured classes")
            if int(row.get("_rlnClassNumber", number)) != number:
                raise ValueError("Model class number disagrees with native class row order")
            if Path(row["_rlnReferenceImage"]).name != maps[index].name:
                raise ValueError("Model reference does not match its raw class map")
            row["_rlnReferenceImage"] = str(derived / maps[index].name)

        count, _ = _rewrite_loop(source_model, model, "data_model_classes", reference)
        if count != settings["classes"]:
            raise ValueError("Model class count differs from configured classes")
        members["_rlnTomoParticlesFile"] = data
        result_ios = derived / source_ios.name
        _write_ios(source_ios, result_ios, members)
        result_map = derived / maps[0].name
        _json(derived / "transforms.json", {
            "definition": "y=R(x-c); P'=P R.T; origin'=origin-P c; static W unchanged",
            "classes": {str(k): {"rotation": r.tolist(), "centre_A": c.tolist()}
                        for k, (r, c) in transforms.items()}, **pose_notes,
            "model_metadata": "Raw VDAM bandwidth/statistics retained; derived model is not a continuation checkpoint",
        })
        outputs += [_fingerprint(path) for path in (data, model, result_ios, derived / "transforms.json")]
        if pose_notes["cleared_prior_fields"]:
            logger.info("Aligned VDAM audit copy omits prior fields %s; downstream "
                        "particle input retains its original poses and priors unchanged.",
                        pose_notes["cleared_prior_fields"])
    # A source changing while finalization ran must never produce a ready pair.
    for entry in sources:
        if _fingerprint(entry["path"]) != entry:
            raise ValueError(f"Source changed during initial-model finalization: {entry['path']}")
    _json(job_dir / STATE, {
        "version": VERSION, "status": "ready", "settings": settings,
        "raw_ios": str(source_ios), "map": str(result_map), "ios": str(result_ios),
        "input_ios": captured_input["input_ios"],
        "particle_policy": "reference_only",
        "sources": sources, "outputs": outputs, **pose_notes,
    })
    return str(result_map)
