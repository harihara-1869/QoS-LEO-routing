"""Run and analyze the eight-policy LEO6 benchmark on matched scenario seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from shutil import copyfile
from tempfile import TemporaryDirectory
from hashlib import sha256
from pathlib import Path

import numpy as np

from experiments.final_study import (
    ARTIFACTS, LABELS, MANIFEST, divide, outcome_metrics, read_json, split_scenarios,
    terminal_counts, write_json,
)
from experiments.run import run
from experiments.select_checkpoints import source_signature
from packet_backend.build import ROOT, build_engine
from packet_backend.controller import LEARNED_POLICIES, SELECTION_PATH, selected_checkpoint
from packet_backend.learning.registry import compute_file_hash
from packet_backend.qos_metrics import jain


METRICS_VERSION = 2

def distribution(values, prefix):
    if len(values) == 0:
        return {f"{prefix}_{key}": None for key in ("mean", "median", "p95", "p99")}
    median, p95, p99 = np.quantile(values, [0.5, 0.95, 0.99])
    return {f"{prefix}_{key}": float(number) for key, number in
            zip(("mean", "median", "p95", "p99"), (np.mean(values), median, p95, p99))}


def extract(result, timings):
    counts = terminal_counts(result["terminal_flow_telemetry"], result["duration_s"])
    classes = {f["flow_id"]: f["flow_type"] for f in result["flows"]}
    packets = [p for p in result["udp_packets"] if p["status"] == "delivered"]
    delays = {name: [p["delay_s"] * 1000 for p in packets if classes[p["flow_id"]] == name]
              for name in ("CONTROL", "REALTIME", "BULK")}
    hops = [len(p["path"]) - 1 for p in packets]
    churn = [f["route_changes"] for f in result["flows"]]
    gaps = result["qos"]["bulk_service"]
    bulk_flows = [f["active_goodput_bps"] for f in result["flows"] if f["flow_type"] == "BULK"]
    series = {"latency_ms": [p["delay_s"] * 1000 for p in packets],
              "hop_count": hops,
              "decision_ms": [r["decision_seconds"] * 1000 for r in timings],
              "inference_ms": [r["inference_seconds"] * 1000 for r in timings
                               if r["inference_seconds"] is not None],
              **{f"{name.lower()}_latency_ms": values for name, values in delays.items()}}
    counts.update(route_churn=sum(churn), stable_flows=churn.count(0), flows=len(churn))
    metrics = {
        **counts, **outcome_metrics(counts),
        "ctrl_on_time_count": counts["ctrl_on_time"], "rt_on_time_count": counts["rt_on_time"],
        "stable_flow_fraction": divide(churn.count(0), len(churn)),
        "bulk_jain": jain(bulk_flows),
        "bulk_service_gap_s": gaps["max_backlogged_service_gap_s"],
        "bulk_starvation_intervals": len(gaps["starvation_intervals"]),
        "bulk_starvation_direction_seconds": sum(a["duration_s"] for a in gaps["starvation_intervals"]),
        **{field: value for name, values in series.items()
           for field, value in distribution(values, name).items()},
    }
    if "checkpoint" in result:
        metrics.update({k: result["checkpoint"][k] for k in ("parameter_count", "size_bytes")})
    return {"counts": counts, "metrics": metrics, "samples": series, "bulk_flow_goodputs": bulk_flows}


def simulate(task):
    directory, key, scenario, checkpoint, identity = task
    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / "benchmark.json"
    if cache.is_file():
        previous = read_json(cache)
        if previous.get("identity") == identity and previous["status"] == "complete" and previous.get("metrics_version") == METRICS_VERSION:
            return previous
    write_json(cache, {**key, "identity": identity, "status": "running"})
    try:
        status = directory / "status.json"
        if (directory / "run_identity.json").is_file() and read_json(directory / "run_identity.json") == identity and (
            status.is_file() and read_json(status)["status"] == "complete"
        ):
            result = read_json(directory / "results.json")
        else:
            status.unlink(missing_ok=True)
            write_json(directory / "run_identity.json", identity)
            policy = key["policy"]
            # Keep the engine's many small event writes on the local Linux filesystem.
            # Publish status last so a partially copied simulation never looks complete.
            with TemporaryDirectory(prefix="leo-benchmark-") as staging:
                staging = Path(staging)
                try:
                    result = run(scenario, staging, policy=f"{policy}:{checkpoint}" if checkpoint else policy,
                                 telemetry_v2=True)
                finally:
                    for artifact in staging.iterdir():
                        if artifact.name != "status.json" and artifact.is_file():
                            copyfile(artifact, directory / artifact.name)
                    if (staging / "status.json").is_file():
                        write_json(status, read_json(staging / "status.json"))
        if result["engine_protocol"] != "LEO6" or result["scenario"]["seed"] != key["seed"]:
            raise ValueError("Engine protocol or scenario seed differs from requested benchmark")
        record = {**key, "identity": identity, "status": "complete", "metrics_version": METRICS_VERSION,
                  **extract(result, read_json(directory / "routing_timing.json"))}
    except Exception as exc:
        record = {**key, "identity": identity, "status": "failed", "error": str(exc)}
    write_json(cache, record)
    return record


def bootstrap_stats(values, draws=2000):
    values = np.asarray([v for v in values if v is not None])
    if not len(values):
        return {"mean": None, "std": None, "ci_low": None, "ci_high": None, "n": 0}
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(values), size=(draws, len(values)))
    low, high = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else None,
            "ci_low": float(low), "ci_high": float(high), "n": len(values)}


def pooled_outcomes(records):
    keys = set.intersection(*(set(row["counts"]) for row in records))
    counts = {key: sum(row["counts"][key] for row in records) for key in keys}
    return {**counts, **outcome_metrics(counts),
            "stable_flow_fraction": divide(counts["stable_flows"], counts["flows"])
            if "stable_flows" in counts else None,
            "bulk_jain": jain([value for row in records for value in row["bulk_flow_goodputs"]]),
            "bulk_service_gap_s": max(row["metrics"]["bulk_service_gap_s"] for row in records)}


def aggregate(records):
    macro = {key: bootstrap_stats(row["metrics"].get(key) for row in records)
             for key in sorted({key for row in records for key in row["metrics"]})}
    pooled = pooled_outcomes(records)
    for name in records[0]["samples"]:
        pooled.update(distribution([v for row in records for v in row["samples"][name]], name))
    # Scenario-cluster intervals for nonlinear pooled packet count ratios and weighted score.
    # With five scenarios there are only 126 unique unordered bootstrap resamples.
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(records), size=(2000, len(records)))
    weights = {}
    for draw in draws:
        key = tuple(sorted(draw))
        weights[key] = weights.get(key, 0) + 1
    estimates = {}
    for indices, frequency in weights.items():
        sample = [records[i] for i in indices]
        pooled_sample = pooled_outcomes(sample)
        for name in records[0]["samples"]:
            pooled_sample.update(distribution([v for row in sample for v in row["samples"][name]], name))
        for key, value in pooled_sample.items():
            if value is not None:
                estimates.setdefault(key, []).extend([value] * frequency)
    intervals = {key: dict(zip(("ci_low", "ci_high"), map(float, np.quantile(values, [.025, .975]))))
                 for key, values in estimates.items()}
    return {"macro": macro, "pooled": pooled, "pooled_ci95": intervals}


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def publish(output, records, splits, expected):
    groups = {}
    raw = []
    for row in records:
        raw.append({**{k: row.get(k) for k in ("split", "scenario", "family", "seed", "policy", "status", "error")},
                    **row.get("metrics", {})})
        if row["status"] == "complete":
            groups.setdefault((row["split"], row["policy"]), {})[(row["scenario"], row["seed"])] = row
    write_csv(output / "eval_raw.csv", raw)
    write_csv(output / "scenario_results.csv", raw)
    summary = {"expected_simulations": expected, "complete": sum(r["status"] == "complete" for r in records),
               "failures": [r for r in raw if r["status"] == "failed"], "splits": {}}
    table, comparisons = [], []
    for split in splits:
        report = {"policies": {}, "paired_ns_crpo_minus_baseline": {}}
        summary["splits"][split] = report
        proposed = groups.get((split, "ns_crpo"), {})
        for policy in LABELS:
            baseline = groups.get((split, policy), {})
            if not baseline:
                continue
            agg = aggregate(list(baseline.values()))
            report["policies"][policy] = agg
            table.extend({"split": split, "policy": policy, "metric": metric,
                          "pooled": agg["pooled"].get(metric),
                          "pooled_ci_low": agg["pooled_ci95"].get(metric, {}).get("ci_low"),
                          "pooled_ci_high": agg["pooled_ci95"].get(metric, {}).get("ci_high"), **stats}
                         for metric, stats in agg["macro"].items())
            if policy == "ns_crpo" or not proposed:
                continue
            keys = sorted(proposed.keys() & baseline.keys())
            paired = {}
            for metric in agg["macro"]:
                matched = [(proposed[k]["metrics"].get(metric), baseline[k]["metrics"].get(metric)) for k in keys]
                values = [a - b for a, b in matched if a is not None and b is not None]
                if values:
                    paired[metric] = bootstrap_stats(values)
                    comparisons.append({"split": split, "baseline": policy, "metric": metric,
                                        **paired[metric]})
            report["paired_ns_crpo_minus_baseline"][policy] = paired
    summary["training"] = {
        policy: {key: history[-1].get(key) for key in ("steps_done", "elapsed_s")}
        for policy, directory in ARTIFACTS.items()
        if (directory / "train_history.json").is_file()
        and (history := read_json(directory / "train_history.json"))
    }
    write_csv(output / "aggregate_comparison.csv", table)
    write_csv(output / "paired_comparison.csv", comparisons)
    write_json(output / "eval_summary.json", summary)
    return summary


def evaluate(manifest, splits, output, selection, workers, *,
             baselines_only=False, learned_only=False, analyze_only=False, simulate_only=False):
    output.mkdir(parents=True, exist_ok=True)
    cases = [(split, entry, scenario) for split in splits for entry, scenario in split_scenarios(manifest, split)]
    if len({entry["sha256"] for _, entry, _ in cases}) != len(cases):
        raise ValueError("Validation and test scenarios overlap")
    paths = {}
    if not baselines_only and (not analyze_only or selection.is_file()):
        selection_info = read_json(selection)
        if selection_info["split"] != "val" or selection_info["scenarios"] != [
            e for e, _ in split_scenarios(manifest, "val")
        ]:
            raise ValueError("Checkpoint selection does not match the validation manifest")
        paths = {p: selected_checkpoint(p, selection) for p in LEARNED_POLICIES}
    tasks, records = [], []
    source = None if analyze_only else sha256(
        source_signature().encode() + (ROOT / "experiments/run.py").read_bytes()
    ).hexdigest()
    engine = None if analyze_only else compute_file_hash(build_engine())
    policies = [p for p in LABELS if (not baselines_only or p not in LEARNED_POLICIES)
                and (not learned_only or p in LEARNED_POLICIES)]
    for split, entry, scenario in cases:
        for policy in policies:
            key = {"split": split, "scenario": entry["id"], "seed": entry["seed"],
                   "family": entry["family"], "policy": policy}
            directory = output / "simulations" / split / entry["id"] / policy
            checkpoint = paths.get(policy)
            if analyze_only:
                cache = directory / "benchmark.json"
                if cache.is_file():
                    saved = read_json(cache)
                    actual = saved["identity"]
                    expected_checkpoint = selection_info["selected"][policy]["sha256"] if checkpoint else None
                    if (actual["scenario"], actual["checkpoint"]) == (entry["sha256"], expected_checkpoint):
                        if saved["status"] == "complete" and saved.get("metrics_version") != METRICS_VERSION:
                            raise ValueError("Cached metrics need refreshing. Run evaluation without --analyze-only.")
                        records.append(saved)
            else:
                ident = {"scenario": entry["sha256"], "policy": policy, "source": source, "engine": engine,
                         "checkpoint": compute_file_hash(checkpoint) if checkpoint else None}
                tasks.append((directory, key, scenario, checkpoint, ident))
    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(simulate, task): task for task in tasks}
            for future in as_completed(futures):
                try:
                    row = future.result()
                except Exception as exc:
                    directory, key, _, _, identity = futures[future]
                    directory.mkdir(parents=True, exist_ok=True)
                    cache = directory / "benchmark.json"
                    recorded = read_json(cache) if cache.is_file() else {}
                    if recorded.get("identity") == identity and recorded.get("status") == "complete":
                        row = recorded
                    else:
                        row = {**key, "identity": identity, "status": "failed",
                               "error": f"{type(exc).__name__}: {exc}"}
                        write_json(cache, row)
                records.append(row)
                print(row["split"], row["scenario"], row["policy"], row["status"], row.get("error", ""), flush=True)
    completed = [row["identity"] for row in records if row["status"] == "complete"]
    versions = {(row["source"], row["engine"]) for row in completed}
    if len(versions) > 1:
        raise ValueError("Results use different controller or engine versions. Rerun the benchmark to reconcile caches.")
    records.sort(key=lambda r: (splits.index(r["split"]), r["scenario"], policies.index(r["policy"])))
    expected = len(cases) * len(policies)
    if simulate_only:
        return {"expected_simulations": expected, "complete": len(completed)}
    return publish(output, records, splits, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--split", choices=("val", "test", "both"), default="both")
    parser.add_argument("--output", type=Path, default=SELECTION_PATH.parent)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    policy_group = parser.add_mutually_exclusive_group()
    policy_group.add_argument("--baselines-only", action="store_true")
    policy_group.add_argument("--learned-only", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--analyze-only", action="store_true")
    mode.add_argument("--simulate-only", action="store_true")
    args = parser.parse_args()
    splits = ("val", "test") if args.split == "both" else (args.split,)
    summary = evaluate(args.manifest, splits, args.output, args.selection or args.output / SELECTION_PATH.name,
                       args.workers, baselines_only=args.baselines_only, learned_only=args.learned_only,
                       analyze_only=args.analyze_only, simulate_only=args.simulate_only)
    print(f"{summary['complete']}/{summary['expected_simulations']} simulations complete")
    return summary["complete"] != summary["expected_simulations"]


if __name__ == "__main__":
    raise SystemExit(main())
