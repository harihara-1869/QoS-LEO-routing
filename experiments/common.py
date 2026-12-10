"""Small shared helpers for reproducible AM-DDQN scenario I/O."""
import hashlib
import json
from pathlib import Path

from packet_backend.build import ROOT


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def split_scenarios(manifest, split, expected_count):
    """Load split scenarios and verify canonical-JSON hashes and seed metadata."""
    entries = read_json(manifest)["splits"][split]
    if len(entries) != expected_count:
        raise ValueError(f"Expected {expected_count} {split} scenarios, found {len(entries)}")
    seen = set()
    for entry in entries:
        path = ROOT / entry["path"]
        scenario = read_json(path)
        digest = hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"Manifest scenario hash mismatch: {path}")
        if scenario["seed"] != entry["seed"] or entry["id"] in seen:
            raise ValueError(f"Invalid seed or duplicate ID: {entry}")
        seen.add(entry["id"])
        yield entry, scenario
