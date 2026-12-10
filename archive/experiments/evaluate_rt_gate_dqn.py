"""Freeze and evaluate an RT gate DQN over all five validation scenarios."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.final_study import ROOT, outcome_metrics, read_json, split_scenarios, terminal_counts, write_json
from packet_backend.build import build_engine
from packet_backend.controller import execute, resolve_policy
from packet_backend.results import percentile, summarize
from packet_backend.scenario import prepare


def evaluate(entry, scenario, checkpoint, binary, output):
    out = output / entry["id"]
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite evaluation: {out}")
    out.mkdir(parents=True, exist_ok=True)
    plan = prepare(scenario, out, class_routing=True, telemetry_v2=True)
    policy = resolve_policy(f"rt_gate_dqn:{checkpoint}", plan, out)
    control = execute(binary, plan, out, policy)
    result = summarize(plan, out, control)
    counts = terminal_counts(control["terminal"]["flow_telemetry"], plan["duration_s"])
    metrics = outcome_metrics(counts)
    bulk_bytes = sum(flow["delivered_bytes"] for flow in result["flows"]
                     if flow.get("flow_type") == "BULK")
    metrics["bulk_kbps"] = bulk_bytes * 0.008 / plan["duration_s"]
    delays = [p["delay_s"] * 1000 for p in result["udp_packets"]
              if p["status"] == "delivered" and p["delay_s"] is not None]
    metrics.update({"latency_ms_mean": sum(delays) / len(delays) if delays else None,
                    "latency_ms_median": percentile(delays, .50), "latency_ms_p95": percentile(delays, .95),
                    "latency_ms_p99": percentile(delays, .99),
                    "route_churn": sum(f["route_changes"] for f in result["flows"])})
    class_packets = {name.lower(): {"generated": 0, "delivered": 0, "dropped": 0,
                                    "on_time": 0, "late": 0, "in_flight": 0}
                     for name in ("CONTROL", "REALTIME", "BULK")}
    flows_by_id = {f["id"]: f for f in plan["flows"] if f["protocol"] == "udp"}
    for packet in result["udp_packets"]:
        flow = flows_by_id[packet["flow_id"]]
        cls = flow["flow_type"].lower()
        row = class_packets[cls]
        row["generated"] += 1
        row[packet["status"]] += 1
        if packet["status"] == "delivered" and flow.get("deadline_s") is not None:
            row["on_time" if packet["delay_s"] <= flow["deadline_s"] else "late"] += 1
    action_counts = Counter()
    q_values = []
    for observation in control["observations"]:
        decision = observation.get("prediction", {}).get("decisions", [])
        for row in decision:
            action_counts[row["realtime_expert"]] += 1
            q_values.append(row["q_values"])
    metrics["action_counts"] = dict(action_counts)
    metrics["policy_action_count"] = sum(action_counts.values())
    metrics["mean_q_values"] = [sum(row[i] for row in q_values) / len(q_values)
                                 for i in range(2)] if q_values else None
    metrics["parameter_count"] = sum(p.numel() for p in policy.model.parameters())
    result_out = {k: v for k, v in result.items() if k != "events"}
    write_json(out / "results.json", result_out)
    benchmark = {"scenario_id": entry["id"], "family": entry["family"], "seed": entry["seed"],
                 "policy": "rt_gate_dqn", "metrics": metrics, "counts": counts,
                 "class_packets": class_packets, "source": "frozen Double-DQN checkpoint; validation"}
    write_json(out / "benchmark.json", benchmark)
    return benchmark


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--scenario-manifest", default="scenarios/v2_splits/manifest.json")
    parser.add_argument("--split", default="val", choices=("val",))
    parser.add_argument("--output", default="runs/v6_rt_gate_dqn_seed42/validation")
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    scenarios = list(split_scenarios(args.scenario_manifest, "val"))
    binary = build_engine()
    rows = [evaluate(entry, scenario, checkpoint, binary, output) for entry, scenario in scenarios]
    c_gen = sum(r["counts"]["ctrl_generated"] for r in rows)
    rt_gen = sum(r["counts"]["rt_generated"] for r in rows)
    c_on = sum(r["counts"]["ctrl_on_time"] for r in rows)
    rt_on = sum(r["counts"]["rt_on_time"] for r in rows)
    generated = sum(r["counts"]["generated"] for r in rows)
    delivered = sum(r["counts"]["delivered"] for r in rows)
    aggregate = {"control_on_time_generated": c_on / max(c_gen, 1),
                 "realtime_on_time_generated": rt_on / max(rt_gen, 1),
                 "udp_pdr": delivered / max(generated, 1),
                 "bulk_kbps_mean_equal_duration": sum(r["metrics"]["bulk_kbps"] for r in rows) / len(rows),
                 "macro_control_on_time": sum(r["metrics"]["ctrl_on_time_generated"] for r in rows) / len(rows),
                 "macro_realtime_on_time": sum(r["metrics"]["rt_on_time_generated"] for r in rows) / len(rows),
                 "macro_pdr": sum(r["metrics"]["udp_pdr"] for r in rows) / len(rows)}
    report = {"split": "validation_only", "test_split_used": False, "checkpoint": str(checkpoint),
              "scenarios": rows, "aggregate": aggregate}
    write_json(output / "evaluation.json", report)
    print(json.dumps({"output": str(output / "evaluation.json"), "aggregate": aggregate}, indent=2))


if __name__ == "__main__":
    main()
