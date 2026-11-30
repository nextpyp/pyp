"""Request and completion records for owned TOMO Refine3D attempts."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import uuid

from .initial_model import _fingerprint, _identity_digest, _json


STATE = "refinement_state.json"
VERSION = 1
FINAL_NAMES = (
    "run_class001.mrc", "run_half1_class001_unfil.mrc",
    "run_half2_class001_unfil.mrc", "run_data.star", "run_model.star",
    "run_optimisation_set.star",
)
CHECKPOINT = re.compile(r"^run_it(\d+)_optimiser\.star$")


def file_signature(path):
    """Detect replacement/in-place writes without reading large image arrays."""
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns, "inode": stat.st_ino}


def changed_input(signatures):
    """Return the first replaced, rewritten or missing input at its native path."""
    for name, saved in signatures.items():
        try:
            if file_signature(name) == saved:
                continue
        except OSError:
            pass
        return name
    return None


def checkpoint_receipt(optimiser):
    """Bind the native checkpoint files and effective masks to one attempt."""
    from . import relion5

    optimiser = Path(optimiser).absolute()
    if optimiser.is_symlink() or CHECKPOINT.match(optimiser.name) is None:
        raise ValueError(f"Checkpoint must be an owned native optimiser: {optimiser}")
    root = next((parent for parent in optimiser.parents if parent.name == "relion"),
                optimiser.parent.parent.parent)
    relion5._validate_tomo_relion_continue_members(optimiser, root)
    values = relion5._relion_scalar_values(optimiser, "data_optimiser_general")
    prefix = optimiser.name[:-len("_optimiser.star")]
    expected_members = {
        "_rlnExperimentalDataStarFile": "_data.star",
        "_rlnOrientSamplingStarFile": "_sampling.star",
        "_rlnModelStarFile": "_half1_model.star",
        "_rlnModelStarFile2": "_half2_model.star",
    }
    members, masks = {}, {}
    for label in ("_rlnExperimentalDataStarFile", "_rlnOrientSamplingStarFile",
                  "_rlnModelStarFile", "_rlnModelStarFile2", "_rlnTomoTomogramsFile",
                  "_rlnTomoTrajectoriesFile", "_rlnSolventMaskName", "_rlnSolventMask2Name"):
        stored = values.get(label)
        if label.startswith("_rlnSolventMask") and stored is None:
            raise ValueError(f"Checkpoint does not record its effective mask: {optimiser}")
        if stored in (None, "", "None"):
            if label.startswith("_rlnSolventMask"):
                masks[label] = None
            continue
        path = Path(stored)
        if not path.is_absolute():
            path = root / path
        if label in expected_members:
            expected = optimiser.with_name(prefix + expected_members[label])
            if path.is_symlink() or path.resolve() != expected:
                raise ValueError(f"Refine3D checkpoint {label} must name its own iteration: {expected}")
        if label.startswith("_rlnSolventMask"):
            masks[label] = file_signature(path)
        elif label in ("_rlnOrientSamplingStarFile", "_rlnModelStarFile", "_rlnModelStarFile2"):
            members[label] = _fingerprint(path)
            if label.startswith("_rlnModelStarFile"):
                classes = list(relion5._iter_star_loop_rows(path, "data_model_classes"))
                if len(classes) != 1 or "_rlnReferenceImage" not in classes[0]:
                    raise ValueError(f"Missing single-class Refine3D checkpoint reference: {path}")
                reference = classes[0]["_rlnReferenceImage"]
                image = Path(relion5._absolutize_relion_image(reference, path))
                expected = path.with_name(path.name.replace("_model.star", "_class001.mrc"))
                if (image.resolve() != expected.resolve() or expected.is_symlink()
                        or not relion5._mrc_volume_is_complete(image)):
                    raise ValueError(f"Missing or mismatched Refine3D checkpoint map: {image}")
                members[label + ":" + str(reference)] = file_signature(image)
        else:
            members[label] = file_signature(path)
    return {"optimiser": _fingerprint(optimiser), "optimiser_signature": file_signature(optimiser),
            "members": members, "masks": masks}


def validate_checkpoint(job_dir, optimiser):
    """An older retained checkpoint cannot borrow the current request's record."""
    record = load(job_dir)
    if record is None:
        raise ValueError("An unrecorded checkpoint cannot verify its original scientific inputs. "
                         "Create a fresh Refine3D block.")
    receipt = checkpoint_receipt(optimiser)
    if receipt in record.get("checkpoints", []):
        return receipt
    # A killed process cannot save its final checkpoint receipts. Its durable
    # prelaunch inventory distinguishes new native output from retained files.
    before = record.get("checkpoint_inventory", [])
    chosen = CHECKPOINT.match(Path(record.get("checkpoint") or "").name)
    minimum_iteration = int(chosen.group(1)) if chosen else -1
    iteration = int(CHECKPOINT.match(Path(optimiser).name).group(1))
    if (record.get("status") == "running"
            and iteration > minimum_iteration
            and receipt["optimiser_signature"] not in before
            and receipt["masks"] == record.get("native_masks")):
        return receipt
    raise ValueError("Refine3D checkpoint is not bound to the recorded scientific request, "
                     "or its effective inputs/masks changed; use a compatible recorded "
                     "checkpoint or create a fresh Refine3D block")


def _record_checkpoints(job_dir, record):
    """Keep unchanged bound checkpoints and completed output from this launch."""
    receipts = []
    before = record.get("checkpoint_inventory", [])
    for optimiser in sorted(Path(job_dir).glob("run_it*_optimiser.star")):
        try:
            receipt = checkpoint_receipt(optimiser)
        except (OSError, ValueError, KeyError):
            continue  # An interrupted/incomplete checkpoint is not resumable.
        if (receipt in record.get("checkpoints", [])
                or (receipt["optimiser_signature"] not in before
                    and receipt["masks"] == record.get("native_masks", receipt["masks"]))):
            receipts.append(receipt)
    return dict(record, checkpoints=receipts)


def owned_directory(job_dir):
    """Reject inherited output or marker links before any attempt mutation."""
    job = Path(job_dir).absolute()
    root = next((path for path in job.parents if path.name == "relion"), Path.cwd())
    if job.resolve() != job or root.resolve() not in job.parents:
        raise ValueError(f"RELION output must be owned by this block: {job}")
    for name in (STATE, "refinement.lock", "RELION_JOB_EXIT_SUCCESS", "RELION_JOB_EXIT_FAILURE",
                 "RELION_JOB_EXIT_ABORTED"):
        if (job / name).is_symlink():
            raise ValueError(f"RELION attempt state must not be a symlink: {job / name}")
    return job


@contextmanager
def output_lock(job_dir):
    job = owned_directory(job_dir)
    job.mkdir(parents=True, exist_ok=True)
    with (job / "refinement.lock").open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another refinement is writing {job}") from error
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _written_elsewhere(record, job_dir):
    """A project import or block copy moves the folder; the record still names the source's files."""
    attempt = record.get("attempt")
    return bool(attempt) and Path(attempt).parent.parent != Path(job_dir).resolve()


def load(job_dir):
    path = Path(job_dir) / STATE
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if record.get("version") != VERSION or not isinstance(record.get("request"), dict):
        raise ValueError(f"Unrecognized Refine3D attempt record: {path}")
    if _written_elsewhere(record, job_dir):
        # Its paths and inodes belong to the source block. A copy supplies its
        # finished products like a pre-record block, and never a rerun or Continue.
        return None
    return record


def check_request(job_dir, request, continuing, iteration_limits=None):
    """Only explicit compatible Continue may supersede a recorded attempt."""
    record = load(job_dir)
    if record is None:
        if continuing or any(Path(job_dir).glob("run*")):
            raise ValueError("Existing unrecorded Refine3D outputs cannot be reused. "
                             "Create a fresh Refine3D block for a new Run or Continue.")
        return False
    old = record["request"]
    if request != old:
        raise ValueError("Refine3D scientific inputs/settings changed after processing began. "
                         "Create a fresh Refine3D block for this request.")
    if continuing:
        return False
    if (iteration_limits or {}) != record.get("iteration_limits", {}):
        raise ValueError("Changing Refine3D iteration limits requires an explicit compatible Continue")
    require_ready(job_dir)
    return True


def require_ready(job_dir):
    job_dir = owned_directory(job_dir)
    record = load(job_dir)
    if record is None or record.get("status") != "ready":
        raise ValueError("Refine3D has no verified successful current attempt; "
                         "use compatible explicit Continue or a fresh Refine3D block.")
    for marker in ("RELION_JOB_EXIT_FAILURE", "RELION_JOB_EXIT_ABORTED"):
        if (job_dir / marker).exists():
            raise ValueError(f"Refine3D completion conflicts with {marker}; use a fresh Refine3D block.")
    outputs = record.get("outputs", [])
    if len(outputs) != len(FINAL_NAMES):
        raise ValueError("Refine3D completion record is incomplete")
    for name, entry in zip(FINAL_NAMES, outputs):
        path = job_dir / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Refine3D completed output changed: {path}")
        current, saved = file_signature(path), entry["signature"]
        # Linking a complete input into an M project updates only the source inode's ctime.
        if current != saved and (any(current[k] != saved[k] for k in current if k != "ctime_ns")
                                 or _fingerprint(path)["sha256"] != entry["sha256"]):
            raise ValueError(f"Refine3D completed output changed: {path}")
    return record


def completed_source(job_dir):
    """Return the complete final products belonging to this Refine3D producer."""
    from . import relion5

    job_dir = owned_directory(job_dir)
    if load(job_dir) is None:
        # Pre-record blocks may supply finished native products, never a rerun or Continue.
        if (not (job_dir / "RELION_JOB_EXIT_SUCCESS").is_file()
                or any((job_dir / marker).exists() for marker in
                       ("RELION_JOB_EXIT_FAILURE", "RELION_JOB_EXIT_ABORTED"))):
            raise ValueError("No successful legacy Refine3D completion; create a fresh Refine3D block.")
        relion5._validate_relion_final_products(job_dir, 1)
        data = job_dir / "run_data.star"
        ios = relion5._resolved_tomo_ios_members(job_dir / "run_optimisation_set.star")
        if ios["_rlnTomoParticlesFile"] != data:
            raise ValueError(f"Legacy Refine3D optimisation set must name {data}")
        validate_population(data, data)
        return {"iteration": None, "outputs": final_receipts(job_dir)}
    record = require_ready(job_dir)
    if "geometry" in record:
        members = relion5._resolved_tomo_ios_members(job_dir / "run_optimisation_set.star")
        geometry = {label: file_signature(path) for label, path in members.items()
                    if label != "_rlnTomoParticlesFile"}
        if geometry != record["geometry"]:
            raise ValueError("The completed Refine3D optimisation set geometry has changed")
    return record


def begin(job_dir, request, checkpoint=None, native_masks=None, iteration_limits=None,
          runtime_images=None, split=None):
    """Retain old finals before removing them from the active attempt namespace."""
    job = owned_directory(job_dir)
    for name in FINAL_NAMES:
        if (job / name).is_symlink():
            raise ValueError(f"Refine3D final output is not owned: {job / name}")
    if (job / "refinement_attempts").is_symlink():
        raise ValueError("Refine3D attempt history must be owned by this block")
    attempt = job / "refinement_attempts" / uuid.uuid4().hex
    attempt.mkdir(parents=True)
    previous = load(job)
    if previous is not None:
        _json(attempt / "previous_state.json", previous)
    for name in FINAL_NAMES:
        path = job / name
        if path.is_file():
            shutil.copy2(path, attempt / name)
    # Published names must continue naming the old scientific generation while
    # native Continue replaces the mutable unnumbered final filenames.
    maps = job.parents[2] / "frealign/maps"
    if maps.exists() and maps.resolve() != maps:
        raise ValueError(f"Published Refine3D maps must be owned by this block: {maps}")
    retained = {(job / name).resolve(): attempt / name for name in FINAL_NAMES
                if (attempt / name).is_file()}
    if maps.is_dir():
        for link in maps.iterdir():
            if link.is_symlink() and link.resolve() in retained:
                temporary = link.with_name(link.name + "." + uuid.uuid4().hex + ".partial")
                temporary.symlink_to(os.path.relpath(retained[link.resolve()], maps))
                os.replace(temporary, link)
    checkpoints = list((previous or {}).get("checkpoints", []))
    if checkpoint is not None:
        chosen = checkpoint_receipt(checkpoint)
        if chosen not in checkpoints:
            checkpoints.append(chosen)
    record = {"version": VERSION, "status": "running", "request": request,
              "attempt": str(attempt), "checkpoint": str(checkpoint) if checkpoint else None,
              "native_masks": native_masks, "iteration_limits": iteration_limits or {},
              "runtime_images": runtime_images or {}, "split": split,
              "checkpoint_inventory": [file_signature(path) for path in job.glob("run_it*_optimiser.star")],
              "checkpoints": checkpoints}
    _json(job / STATE, record)
    _json(attempt / "attempt.json", record)
    for name in FINAL_NAMES:
        (job / name).unlink(missing_ok=True)
    return record


def finish(job_dir, record, iteration):
    outputs = final_receipts(job_dir)
    record = dict(_record_checkpoints(job_dir, record), status="ready", iteration=int(iteration), outputs=outputs)
    _json(Path(job_dir) / STATE, record)
    _json(Path(record["attempt"]) / "attempt.json", record)
    return record


def validate_population(source, result, *, initial=False):
    """Require matching particle IDs and preserve each previously assigned native half."""
    from pyp.inout.metadata import pyp_metadata

    def table(path):
        return pyp_metadata._particle_table_from_star_tables(pyp_metadata.parse_star_tables(str(path)))

    original = table(source)
    final = original if Path(source) == Path(result) else table(result)
    fields = next((cols for cols in (["rlnTomoName", "rlnTomoParticleId"],
                                     ["rlnTomoParticleName"], ["rlnImageName"])
                   if set(cols).issubset(original)), None)
    if fields is None or not set(fields).issubset(final):
        raise ValueError(f"Missing matching Refine3D particle identity in {source} or {result}")

    def assignment(rows, path):
        identities = rows[fields]
        if (rows.empty or identities.isna().any().any() or identities.duplicated().any()
                or identities.isin(["", ".", "?"]).any().any()):
            raise ValueError(f"Missing or duplicate Refine3D particle identities in {path}")
        halves = rows.get("rlnRandomSubset", [0] * len(rows))
        return dict(zip(identities.itertuples(index=False, name=None), map(float, halves)))

    before, after = assignment(original, source), assignment(final, result)
    if before.keys() != after.keys() or not set(after.values()) <= {1, 2}:
        raise ValueError(f"Refine3D particle membership or half labels differ: {result}")
    # RELION assigns halves for the first time when all input labels are zero or absent.
    if not (initial and set(before.values()) == {0}) and before != after:
        raise ValueError(f"Refine3D half assignments changed for the same particle IDs: {result}")
    return _identity_digest(fields + ["rlnRandomSubset"], [key + (int(half),) for key, half in after.items()])


def final_receipts(job_dir):
    """Hash once at completion or legacy handoff; subsequent recorded reads use file identity."""
    outputs = []
    for name in FINAL_NAMES:
        path = Path(job_dir) / name
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or unowned Refine3D final output: {path}")
        signature = file_signature(path)
        output = _fingerprint(path)
        if file_signature(path) != signature:
            raise ValueError(f"Refine3D output changed during completion: {path}")
        outputs.append(dict(output, signature=signature))
    return outputs


def failed(job_dir, record, *, inputs_changed=False):
    if not inputs_changed:
        record = _record_checkpoints(job_dir, record)
    record = dict(record, status="failed")
    _json(Path(job_dir) / STATE, record)
    _json(Path(record["attempt"]) / "attempt.json", record)
