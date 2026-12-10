"""Benchmark the V2 symbolic ground-access decoder on train and validation only."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.benchmark_symbolic_v2 import scenarios
from experiments.final_study import outcome_metrics, read_json, terminal_counts, write_json
from packet_backend.build import build_engine
from packet_backend.learning.ground_access_v2 import GroundAccessRoutingDecoder
from packet_backend.learning.registry import compute_file_hash
from packet_backend.results import percentile, summarize
from packet_backend.scenario import prepare
from packet_backend.controller import execute

OUT = Path("runs/compact_access_v2/decoder_benchmark")
BASELINE_DIR = Path("runs/symbolic_v2")


def run_one(task):
    binary, output, split, entry, scenario, engine_hash = task
    path = output / f"{entry['id']}.json"
    identity = {"engine": engine_hash, "scenario": entry["sha256"],
                "decoder": compute_file_hash(Path("packet_backend/learning/ground_access_v2.py"))}
    if path.exists():
        saved = read_json(path)
        if saved.get("identity") == identity and saved.get("status") == "complete":
            return saved
    row = {"split": split, "id": entry["id"], "family": entry["family"], "seed": entry["seed"],
           "policy": "ground_access_v2_symbolic", "identity": identity}
    try:
        with TemporaryDirectory(prefix="ground-access-v2-") as tmp:
            staging = Path(tmp)
            plan = prepare(scenario, staging, class_routing=True, telemetry_v2=True)
            observed = []
            def observe(state):
                observed.append({k: state[k] for k in ("time_s", "routes", "class_routes")})
            executed = execute(binary, plan, staging, GroundAccessRoutingDecoder(), observer=observe, record=False)
            counts = terminal_counts(executed["terminal"]["flow_telemetry"], plan["duration_s"])
            result = summarize(plan, staging, {"observations": observed})
            flow_class = {f["id"]: f["class_id"] for f in plan["flows"] if f["protocol"] == "udp"}
            class_packets = {name: {"generated": 0, "delivered": 0, "dropped": 0, "in_flight": 0}
                             for name in ("control", "realtime", "bulk")}
            for packet in result["udp_packets"]:
                name = ("control", "realtime", "bulk")[flow_class[packet["flow_id"]]]
                class_packets[name]["generated"] += 1
                class_packets[name][packet["status"]] += 1
            delays = [p["delay_s"]*1000 for p in result["udp_packets"] if p["delay_s"] is not None]
            metrics = {**outcome_metrics(counts),
                       "latency_ms_mean": sum(delays)/len(delays) if delays else None,
                       "latency_ms_p95": percentile(delays, .95),
                       "route_churn": sum(f["route_changes"] for f in result["flows"])}
            row.update(status="complete", counts=counts, class_packets=class_packets, metrics=metrics,
                       source="fresh LEO6 packet run")
    except Exception as exc:
        row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    write_json(path, row)
    return row


def build_report(output=OUT):
    rows = [read_json(p) for p in output.glob("*.json") if p.name != "summary.json"]
    expected = 15
    if len(rows) != expected or any(r.get("status") != "complete" for r in rows):
        raise RuntimeError(f"Expected {expected} complete train/validation runs; got {len(rows)}")
    comparisons = []
    for row in rows:
        comparison = {"split": row["split"], "id": row["id"], "family": row["family"],
                      "ground_access_v2": row["metrics"]}
        for policy in ("qos_current", "predictive", "linear_q", "ns_crpo"):
            base_path = BASELINE_DIR / f"{row['id']}_{policy}.json"
            baseline = read_json(base_path)
            comparison[policy] = baseline["metrics"]
        comparisons.append(comparison)
    policies = ("ground_access_v2", "qos_current", "predictive", "linear_q", "ns_crpo")
    report = {"scope": "train_and_validation_only", "test_split_used": False,
              "policies": list(policies), "scenarios": comparisons}
    write_json(output / "summary.json", report)
    lines = ["# Compact NS-CRPO V2 symbolic decoder benchmark", "",
             "No RL training was run. The new decoder was freshly simulated on 10 training and 5 validation "
             "scenarios. Existing QoS Current, Predictive, Linear Q, and trained Compact NS-CRPO rows were "
             "identity-matched to the previously completed same-scenario V1 packet runs. The held-out test split "
             "was not used for decoder tuning or evaluation.", "",
             "The main table omits the untrained Compact initialization policy. Its separate initialization "
             "ablation artifact remains under `runs/scenario_policy_comparison_20261205/`.", "",
             "| Scenario | Policy | Control on time | Realtime on time | PDR | Bulk kbps | Mean ms | P95 ms | Route churn |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    labels = {"ground_access_v2": "Ground-access V2 (symbolic)", "qos_current": "QoS Current",
              "predictive": "Predictive", "linear_q": "Linear Q", "ns_crpo": "Compact NS-CRPO V1"}
    for case in comparisons:
        for policy in policies:
            m = case[policy]
            lines.append(f"| {case['id']} ({case['family']}) | {labels[policy]} | {100*m['ctrl_on_time']:.2f}% | "
                         f"{100*m['rt_on_time']:.2f}% | {100*m['udp_pdr']:.2f}% | {m['bulk_kbps']:.1f} | "
                         f"{m['latency_ms_mean']:.1f} | {m['latency_ms_p95']:.1f} | {m['route_churn']} |")
    lines += ["", "## Mean results by split and stress family", "",
              "Means give equal weight to the two scenarios in each stress-family split.", "",
              "| Split | Family | Policy | Control on time | Realtime on time | PDR | Bulk kbps | P95 ms |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for split in ("val", "train"):
        for family in ("burst", "overload"):
            selected = [x for x in comparisons if x["split"] == split and x["family"] == family]
            for policy in policies:
                group = [x[policy] for x in selected]
                mean = lambda k: sum(m[k] for m in group)/len(group)
                lines.append(f"| {split} | {family} | {labels[policy]} | {100*mean('ctrl_on_time'):.2f}% | "
                             f"{100*mean('rt_on_time'):.2f}% | {100*mean('udp_pdr'):.2f}% | "
                             f"{mean('bulk_kbps'):.1f} | {mean('latency_ms_p95'):.1f} |")
    lines += ["", "Per-scenario V2 class generated/delivered/dropped counts are in each scenario JSON. "
              "Baseline validation Control/Realtime delivered/drop counts remain in the identity-matched V1 "
              "packet traces. Initialization ablation is intentionally separate from this comparative table.", ""]
    (output / "benchmark_report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    binary = build_engine()
    engine_hash = compute_file_hash(binary)
    tasks = [(binary, OUT, split, entry, scenario, engine_hash) for split, entry, scenario in scenarios()]
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_one, task) for task in tasks]
        for future in as_completed(futures):
            row = future.result()
            print(row["id"], row["status"], row.get("error", ""), flush=True)
    build_report()


if __name__ == "__main__":
    main()
