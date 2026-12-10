"""Choose frozen checkpoints using the manifest's validation split."""
import argparse
from shutil import copyfile
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.final_study import (
    ARTIFACTS, MANIFEST, TARGET, outcome_metrics, read_json, split_scenarios,
    terminal_counts, write_json,
)
from packet_backend.build import ROOT, build_engine
from packet_backend.controller import SELECTION_PATH, execute, resolve_policy
from packet_backend.learning.registry import compute_file_hash
from packet_backend.scenario import prepare


def probe(task):
    policy, checkpoint, binary, entry, template, output, signature = task
    name = checkpoint.stem
    case = output / "selection_runs" / policy / name / entry["id"]
    case.mkdir(parents=True, exist_ok=True)
    cache = case / "outcomes.json"
    identity = {"checkpoint": compute_file_hash(checkpoint), "scenario": entry["sha256"],
                "engine": compute_file_hash(binary),
                "controller": signature}
    if cache.exists():
        previous = read_json(cache)
        if previous.get("identity") == identity and "counts" in previous:
            return policy, checkpoint, previous["counts"]
    try:
        with TemporaryDirectory() as staging:
            staging = Path(staging)
            plan = read_json(template / "prepared.json")
            for artifact in ("engine.plan", "constellation.csv"):
                copyfile(template / artifact, staging / artifact)
            adapter = resolve_policy(f"{policy}:{checkpoint}", plan, staging)
            try:
                result = execute(binary, plan, staging, adapter, record=False)
            except Exception:
                if (staging / "engine.stderr").exists():
                    copyfile(staging / "engine.stderr", case / "engine.stderr")
                raise
            counts = terminal_counts(result["terminal"]["flow_telemetry"], plan["duration_s"])
    except Exception as exc:
        write_json(cache, {"identity": identity, "error": str(exc)})
        raise RuntimeError(f"Validation failed for {policy}/{name}/{entry['id']}: {exc}") from exc
    write_json(cache, {"identity": identity, "counts": counts})
    print(f"Validated {policy}/{name}/{entry['id']}", flush=True)
    return policy, checkpoint, counts


def source_signature():
    from hashlib import sha256
    paths = [*sorted((ROOT / "packet_backend").rglob("*.py")),
             *sorted((ROOT / "constellation").glob("*.py")), Path(__file__),
             ROOT / "experiments/final_study.py"]
    return sha256(b"".join(path.read_bytes() for path in paths)).hexdigest()


def trained_candidates(policy, directory):
    extension = "pt" if policy == "ns_crpo" else "json"
    paths = sorted((directory / "checkpoints").glob(f"step_*.{extension}"))
    unique = {}
    for path in [*paths, *(directory / f"{name}.{extension}"
                           for name in ("best_feasible", "best_pareto", "last_model"))]:
        if not path.is_file():
            continue
        if policy == "ns_crpo":
            # Re-serialized PyTorch archives can have different hashes for the same tensors.
            import torch
            from hashlib import sha256
            from packet_backend.learning.registry import CheckpointRegistry
            meta = CheckpointRegistry.verify_manifest(path)
            if meta.get("schema_version") != "leo_rl_v2" or meta.get("model_type") != "compact":
                raise ValueError(f"Expected trained Compact v2 checkpoint: {path}")
            state = torch.load(path, map_location="cpu", weights_only=True)
            identity = sha256(b"".join(t.numpy().tobytes() for _, t in sorted(state.items()))).hexdigest()
        else:
            identity = json_identity(path)
        unique.setdefault(identity, path)
    if not unique:
        raise FileNotFoundError(f"No trained checkpoints in {directory}")
    return list(unique.values())


def json_identity(path):
    from hashlib import sha256
    import json
    info = read_json(path)
    return sha256(json.dumps(info["weights"], separators=(",", ":")).encode()).hexdigest()


def historical_linear(paths, directory, scenarios, manifest):
    # This run saved full-split deterministic validation at every periodic checkpoint.
    if manifest.resolve() != MANIFEST.resolve():
        return {}
    resume = read_json(directory / "resume_state.json")
    settings = resume["settings"]
    if settings.get("val_scenarios") != [scenario for _, scenario in scenarios]:
        return {}
    history = {row["steps_done"]: row for row in read_json(directory / "train_history.json")
               if row.get("val_scenario_count") == len(scenarios)
               and row.get("val_duration_s") == sum(sc["duration_s"] for _, sc in scenarios)}
    rows = {}
    for path in paths:
        if not path.stem.startswith("step_"):
            continue
        step = int(path.stem.removeprefix("step_"))
        if step in history:
            row = history[step]
            rows[path] = dict(ctrl_on_time=row["val_ctrl_on_time_pct"] / 100,
                              rt_on_time=row["val_rt_on_time_pct"] / 100,
                              udp_pdr=row["val_pdr_pct"] / 100, bulk_kbps=row["val_bulk_kbps"],
                              qos_score=row["val_pareto_score"], feasible=int(row["val_feasible"]))
    return rows


def select(manifest, output, workers):
    output.mkdir(parents=True, exist_ok=True)
    scenarios = list(split_scenarios(manifest, "val"))
    binary = build_engine()
    signature = source_signature()
    templates = output / "selection_templates" / signature[:12]
    for entry, scenario in scenarios:
        directory = templates / entry["id"]
        directory.mkdir(parents=True, exist_ok=True)
        prepare(scenario, directory, class_routing=True, telemetry_v2=True)
    choices = {}
    tasks = []
    candidates = {}
    for policy, directory in ARTIFACTS.items():
        paths = trained_candidates(policy, directory)
        reused = historical_linear(paths, directory, scenarios, manifest) if policy == "linear_q" else {}
        for path in paths:
            if path in reused:
                candidates[policy, path] = {**reused[path], "source": "training_validation"}
            else:
                tasks.extend((policy, path, binary, entry, templates / entry["id"], output, signature)
                             for entry, _ in scenarios)
    groups = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for policy, checkpoint, counts in pool.map(probe, tasks):
            groups.setdefault((policy, checkpoint), []).append(counts)
    for key, counts in groups.items():
        pooled = {field: sum(row[field] for row in counts) for field in counts[0]}
        candidates[key] = {**outcome_metrics(pooled), "source": "LEO6_validation"}
    for (policy, path), row in candidates.items():
        if row["qos_score"] is None:
            raise ValueError(f"Insufficient resolved validation outcomes: {policy}/{path}")
        row.update(checkpoint=path.relative_to(ROOT).as_posix(), sha256=compute_file_hash(path),
                   control_shortfall=max(0, TARGET - row["ctrl_on_time"]),
                   realtime_shortfall=max(0, TARGET - row["rt_on_time"]))
        choices.setdefault(policy, []).append(row)
    selected = {policy: max(rows, key=lambda row: (row["feasible"], row["qos_score"]))
                for policy, rows in choices.items()}
    document = {"split": "val", "scenarios": [entry for entry, _ in scenarios],
                "selected": selected, "candidates": choices}
    write_json(output / SELECTION_PATH.name, document)
    return document


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=SELECTION_PATH.parent)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(select(args.manifest, args.output, args.workers)["selected"])
