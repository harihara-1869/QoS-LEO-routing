"""Reserve a new, untouched confirmation scenario set without altering existing splits."""
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scenarios/v2_splits/manifest.json"
OUT = ROOT / "scenarios/v2_final_confirmation"


def main():
    source_manifest = json.loads(SOURCE.read_text())
    rng = random.Random(15000)
    rows = []
    for i, old in enumerate(source_manifest["splits"]["val"]):
        scenario = json.loads((ROOT / old["path"]).read_text())
        scenario["seed"] = 15000 + i
        scenario["orbital_start_s"] = round(rng.uniform(300.0, 340.0), 2)
        # Traffic demands, deadlines, scheduler, capacities, and topology settings are copied exactly.
        path = OUT / f"confirm_{i:03d}_{old['family']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(scenario, indent=2) + "\n", encoding="utf-8")
        digest = hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest()
        rows.append({"id": f"confirm_{i:03d}", "family": old["family"], "seed": scenario["seed"],
                     "orbital_start_s": scenario["orbital_start_s"],
                     "path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": digest})
    manifest = {"purpose": "final post-pilot confirmation only; do not use for tuning",
                "source_split_manifest_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                "scenarios": rows}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(OUT / "manifest.json")


if __name__ == "__main__":
    main()
