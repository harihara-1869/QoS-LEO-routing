"""Coordinate-search class/destination mixtures of causal routes on validation stress cases.

This tests whether localized decisions expose headroom beyond selecting one complete
routing policy for an entire class. It is a symbolic ablation, not an RL result.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from packet_backend.build import build_engine
from packet_backend.controller import execute, resolve_policy, validate_routes
from packet_backend.learning.ground_access_v2 import GroundAccessRoutingDecoder
from packet_backend.results import percentile, summarize
from packet_backend.scenario import prepare
from experiments.final_study import read_json, terminal_counts, outcome_metrics, write_json

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = [ROOT / "scenarios/v2_splits/val/val_002_burst.json",
             ROOT / "scenarios/v2_splits/val/val_004_overload.json"]
EXPERTS = ("qos_current", "predictive", "linear_q", "ground_access_v2")
OUT = ROOT / "runs/nscrpo_finalization/destination_mixture_benchmark"


class DestinationMixture:
    def __init__(self, policies, choices):
        self.policies, self.choices = policies, dict(choices)
        self.last_diagnostics = {}
        self.last_routes = {}

    def _sync_routes(self):
        for policy in self.policies.values():
            if hasattr(policy, "previous"):
                policy.previous = dict(self.last_routes)
            if hasattr(policy, "previous_routes"):
                policy.previous_routes = dict(self.last_routes)
            decoder = getattr(policy, "decoder", None)
            if decoder is not None and hasattr(decoder, "previous_routes"):
                decoder.previous_routes = dict(self.last_routes)
            feature_builder = getattr(policy, "feature_builder", None)
            if feature_builder is not None and hasattr(feature_builder, "commit_routes"):
                feature_builder.commit_routes(self.last_routes)

    def reset(self):
        for policy in self.policies.values():
            if hasattr(policy, "reset"):
                policy.reset()
        self.last_routes = {}

    def __call__(self, obs):
        self._sync_routes()
        candidates = {name: policy(obs) for name, policy in self.policies.items()}
        routes = {}
        for cls in range(3):
            for dst in obs["destinations"]:
                expert = self.choices.get((cls, dst), "qos_current")
                tree = candidates[expert]
                for key, nxt in tree.items():
                    if len(key) == 3 and key[0] == cls and key[2] == dst:
                        routes[key] = nxt
                    elif len(key) == 2 and key[1] == dst:
                        routes[(cls, key[0], key[1])] = nxt
        validate_routes(routes, obs, require_demands=True)
        self.last_routes = dict(routes)
        self.last_diagnostics = {"mixture": {f"{c}:{d}": self.choices.get((c, d), "qos_current")
                                              for c in range(3) for d in obs["destinations"]}}
        return routes


def evaluate(scenario_path: Path, choices: dict, binary: Path, eval_id: str):
    key = hashlib.sha256(json.dumps({f"{c}:{d}": e for (c, d), e in sorted(choices.items())},
                                    sort_keys=True).encode()).hexdigest()[:12]
    cache_file = OUT / "cache" / f"v2_{scenario_path.stem}_{key}.json"
    if cache_file.exists():
        return read_json(cache_file)
    config = read_json(scenario_path)
    with TemporaryDirectory(prefix="dest-mixture-") as tmp:
        staging = Path(tmp)
        plan = prepare(config, staging, class_routing=True, telemetry_v2=True)
        policies = {name: (GroundAccessRoutingDecoder() if name == "ground_access_v2"
                           else resolve_policy(name, plan, staging)) for name in EXPERTS}
        policy = DestinationMixture(policies, choices)
        started = time.perf_counter()
        execution = execute(binary, plan, staging, policy, record=True)
        elapsed = time.perf_counter() - started
        result = summarize(plan, staging, execution)
        counts = terminal_counts(execution["terminal"]["flow_telemetry"], plan["duration_s"])
        metrics = outcome_metrics(counts)
        latency_ms = [1000 * p["delay_s"] for p in result["udp_packets"]
                      if p["status"] == "delivered" and p["delay_s"] is not None]
        metrics.update({"mean_latency_ms": sum(latency_ms) / len(latency_ms) if latency_ms else None,
                        "p95_latency_ms": percentile(latency_ms, .95),
                        "route_churn": sum(f["route_changes"] for f in result["flows"]),
                        "elapsed_s": elapsed})
        packets = {cls: {"generated": 0, "delivered": 0, "dropped": 0, "on_time": 0, "late": 0}
                   for cls in ("CONTROL", "REALTIME", "BULK")}
        class_names = ("CONTROL", "REALTIME", "BULK")
        class_by_flow = {f["id"]: (class_names[f["class_id"]], f.get("deadline_s"))
                         for f in plan["flows"] if f["protocol"] == "udp"}
        for p in result["udp_packets"]:
            class_name, deadline = class_by_flow[p["flow_id"]]
            row = packets[class_name]
            row["generated"] += 1
            if p["status"] == "delivered":
                row["delivered"] += 1
                if p.get("delay_s") is not None and deadline is not None:
                    row["on_time" if p["delay_s"] <= deadline else "late"] += 1
            else:
                row["dropped"] += 1
        row = {"scenario": scenario_path.stem, "choices": {f"{c}:{d}": e for (c, d), e in choices.items()},
               "counts": counts, "metrics": metrics, "class_packets": packets}
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        write_json(cache_file, row)
        return row


def objective(row):
    m = row["metrics"]
    # First maximize timely service; use PDR and Bulk goodput to prevent drop-based gains.
    timely = (m["ctrl_on_time_generated"] + m["rt_on_time_generated"]) / 2
    return (timely, m["udp_pdr"], m["bulk_kbps"], -(m["mean_latency_ms"] or 1e9))


def run_case(path, binary):
    baseline = evaluate(path, {}, binary, "baseline")
    current = baseline
    choices = {}
    history = [baseline]
    config = read_json(path)
    # Use only actual class/destination pairs carrying offered traffic, not scenario labels.
    # Resolve stable numeric destinations from the prepared endpoint order.
    with TemporaryDirectory(prefix="dest-map-") as tmp:
        plan = prepare(config, Path(tmp), class_routing=True, telemetry_v2=True)
        name_by_node = {name: index for index, name in enumerate(plan["nodes"])}
    groups = sorted({(i, name_by_node[f["dst"]]) for f in config["flows"]
                     for i, name in enumerate(("CONTROL", "REALTIME", "BULK")) if f["flow_type"] == name})
    for sweep in range(3):
        improved = False
        for group in groups:
            best_name = choices.get(group, "qos_current")
            best_row = current
            for expert in EXPERTS:
                if expert == best_name:
                    continue
                trial = {**choices, group: expert}
                row = evaluate(path, trial, binary, f"s{sweep}_{group[0]}_{group[1]}_{expert}")
                history.append(row)
                print(path.stem, f"sweep={sweep}", f"group={group}", expert,
                      f"C={row['metrics']['ctrl_on_time_generated']:.4f}",
                      f"RT={row['metrics']['rt_on_time_generated']:.4f}", flush=True)
                if objective(row) > objective(best_row):
                    best_row, best_name = row, expert
            if best_name != choices.get(group, "qos_current"):
                choices[group] = best_name
                current = best_row
                improved = True
        if not improved:
            break
    return {"scenario": path.stem, "baseline_qos_current": baseline,
            "selected_mixture": current, "history": history,
            "groups": [{"class_id": c, "destination_node": d} for c, d in groups]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    binary = build_engine()
    results = []
    for path in SCENARIOS:
        config = read_json(path)
        realtime_destination = next(flow["dst"] for flow in config["flows"] if flow["flow_type"] == "REALTIME")
        with TemporaryDirectory(prefix="dest-map-") as tmp:
            plan = prepare(config, Path(tmp), class_routing=True, telemetry_v2=True)
            destination_id = plan["nodes"].index(realtime_destination)
        baseline = evaluate(path, {}, binary, "baseline")
        localized = evaluate(path, {(1, destination_id): "linear_q"}, binary, "rt_linear_q")
        results.append({"scenario": path.stem, "baseline_qos_current": baseline,
                        "realtime_destination_linear_q": localized,
                        "destination_node": destination_id})
    artifact = {"scope": "validation_burst_and_overload_only", "test_split_used": False,
                "policy_menu": list(EXPERTS),
                "method": "one-sweep coordinate search identified the burst Realtime destination; test the same class/destination policy in overload",
                "results": results}
    write_json(OUT / "targeted_benchmark.json", artifact)
    lines = ["# Class-destination routing mixture search", "",
             "Validation-only symbolic action-space diagnostic. Coordinate search selects an existing causal route expert per active class/destination group. This is not an RL result; it measures whether localized mixtures reveal headroom absent from class-wide selection.", "",
             "| Scenario | Candidate | Control on time | Realtime on time | PDR | Bulk kbps | Mean / P95 ms |", "|---|---|---:|---:|---:|---:|---:|"]
    for case in results:
        for label, row in (("QoS Current", case["baseline_qos_current"]),
                           ("Realtime destination uses Linear Q", case["realtime_destination_linear_q"])):
            m = row["metrics"]
            lines.append(f"| {case['scenario']} | {label} | {100*m['ctrl_on_time_generated']:.2f}% | {100*m['rt_on_time_generated']:.2f}% | {100*m['udp_pdr']:.2f}% | {m['bulk_kbps']:.1f} | {m['mean_latency_ms']:.1f} / {m['p95_latency_ms']:.1f} |")
        lines.append("")
        lines.append(f"\nLocalized action: Realtime destination node {case['destination_node']} selects Linear Q; all other class/destination trees use QoS Current.\n")
    (OUT / "targeted_benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT / "targeted_benchmark.md")


if __name__ == "__main__":
    main()
