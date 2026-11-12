"""Ordinary tomography correlations from one recorded M refinement.

The estimator fits the preceding producing refinement before the next M run.
Eligibility uses that producer's particle membership and min_particles, even
when the next form requests a different threshold. This is not a 1D FSC curve.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from pyp.inout.image import mrc
from pyp.inout.metadata.pyp_metadata import parse_star_tables


RECEIPT_NAME = "ordinary_weights.json"


def _param(root, name):
    return root.find(f"Param[@Name='{name}']").attrib["Value"]


def _table(path, column):
    tables = [table for table in parse_star_tables(path, dtype=str).values()
              if column in table]
    if len(tables) != 1:
        raise ValueError(f"Expected one {column} table in {path}")
    return tables[0]


def _source_inventory(population):
    sources = []
    for node in ET.parse(population).findall("Sources/Source"):
        path = population.parent / node.attrib["Path"]
        root = ET.parse(path).getroot()
        name = _param(root, "Name")
        if not name or Path(name).name != name:
            raise ValueError(f"Invalid M refinement source directory name: {name!r}")
        items = []
        for item in root.findall("Files/File"):
            item_path = path.parent / item.attrib["Name"]
            if item_path.suffix != ".tomostar":
                raise ValueError(f"Ordinary M weight checks require tomography items: {item_path}")
            xml = item_path.with_suffix(".xml")
            angles = ET.parse(xml).findtext("Angles", "") if xml.is_file() else ""
            ntilts = len(angles.split())
            if ntilts <= 1:  # TiltSeries falls back to its tomostar in this case.
                ntilts = len(_table(item_path, "wrpAngleTilt"))
            if ntilts < 1:
                raise ValueError(f"No tilt angles for M source item: {item_path}")
            items.append({"hash": item.attrib["Hash"], "name": item.attrib["Name"],
                          "ntilts": ntilts})
        if len({Path(item["name"]).stem for item in items}) != len(items):
            raise ValueError(f"M correlation filenames collide in source {name}")
        items.sort(key=lambda item: item["hash"])
        sources.append({"name": name, "guid": _param(root, "GUID"), "items": items})
    if not sources or len({source["name"] for source in sources}) != len(sources):
        raise ValueError("M ordinary weights require distinct registered source names")
    return sorted(sources, key=lambda source: source["name"])


def producer_inventory(population, min_particles):
    """Capture the early native producing threshold, before visibility filtering."""
    population = Path(population)
    sources = _source_inventory(population)
    counts = Counter()
    for node in ET.parse(population).findall("Species/Species"):
        species = population.parent / node.attrib["Path"]
        # NextPYP uses MTools' default output: NameSafe is already the file stem.
        particles = species.with_name(species.stem + "_particles.star")
        counts.update(_table(particles, "wrpSourceHash")["wrpSourceHash"])
    registered = {item["hash"] for source in sources for item in source["items"]}
    if counts.keys() - registered:
        raise ValueError(f"M particles have unregistered source hashes: {sorted(counts.keys() - registered)}")
    return {"producer": str(Path.cwd()), "min_particles": int(min_particles),
            "sources": sources, "particle_counts": {key: counts[key] for key in sorted(registered)}}


def _digest(path):
    result = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def product_files(refinement_root, inventory, for_fitting=True):
    """Return eligible relative filenames/tilt counts, rejecting incomplete or foreign sets."""
    files = {}
    for source in inventory["sources"]:
        directory = Path(refinement_root) / source["name"]
        expected = {Path(item["name"]).stem + "_fsc.mrc": item["ntilts"]
                    for item in source["items"]
                    if inventory["particle_counts"][item["hash"]] >= inventory["min_particles"]}
        ancillary = {f"{Path(item['name']).stem}_tilt{t:03d}_fsc.mrc"
                     for item in source["items"] for t in range(item["ntilts"])}
        ancillary -= {Path(item["name"]).stem + "_fsc.mrc" for item in source["items"]}
        actual = {path.name for path in directory.glob("*_fsc.mrc")}
        unexpected = actual - expected.keys() - ancillary
        if unexpected:
            raise ValueError(f"Unexpected ordinary correlations in source {source['name']}: {sorted(unexpected)}")
        missing = expected.keys() - actual
        if missing:
            raise FileNotFoundError(f"Missing eligible M correlations in source {source['name']}: {sorted(missing)}")
        if for_fitting and not expected:
            raise ValueError(f"Source {source['name']} has no eligible correlation products; the native estimator cannot fit this source")
        files.update({f"{source['name']}/{name}": ntilts for name, ntilts in expected.items()})
    return files


def require_products(refinement_root, inventory, fingerprints=None, for_fitting=True):
    """Check each eligible correlation array and its recorded producer fingerprint."""
    products = {}
    for relative, ntilts in product_files(refinement_root, inventory, for_fitting).items():
        path = Path(refinement_root) / relative
        data = mrc.read(str(path))
        # Native Fourier-half-plane AB/A2/B2 arrays have three planes per tilt.
        if data.shape != (3 * ntilts, 128, 65) or not np.all(np.isfinite(data)):
            raise ValueError(f"Invalid ordinary M correlation array: {path}")
        products[relative] = _digest(path)
        if fingerprints is not None and fingerprints.get(relative) != products[relative]:
            raise ValueError(f"M correlations no longer match their producing refinement: {path}")
    return products


def save_producer(population, inventory):
    """Record only complete outputs after a successful nonzero native refinement."""
    population = Path(population)
    inventory["products"] = require_products(
        population.parent / "refinement_temp", inventory, for_fitting=False)
    receipt = population.parent / RECEIPT_NAME
    temporary = receipt.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    temporary.replace(receipt)


def read_producer(population):
    receipt = Path(population).parent / RECEIPT_NAME
    if not receipt.is_file():
        raise FileNotFoundError(
            "Requested M weight fitting has no recorded producing refinement. "
            "Run a nonzero M refinement before enabling ordinary weight estimation."
        )
    return json.loads(receipt.read_text(encoding="utf-8"))


def require_producer_match(population, inventory):
    """The same registered sources/items must receive the producer's fitted weights."""
    current = _source_inventory(Path(population))
    if current != inventory["sources"]:
        raise ValueError("M weight producer does not match the active source identities/items/tilts")
