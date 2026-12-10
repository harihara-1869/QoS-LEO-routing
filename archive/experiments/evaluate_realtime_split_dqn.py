"""Evaluate a discrete Realtime split Double-DQN checkpoint on all validation scenarios."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from experiments.final_study import split_scenarios, write_json
from experiments.run import run
from packet_backend.learning.realtime_split_dqn import RealtimeSplitDQNPolicy
from packet_backend.prediction import settings as prediction_settings
from packet_backend.results import percentile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", default="scenarios/v2_splits/manifest.json")
    p.add_argument("--output", required=True)
    p.add_argument("--decision-hold-s", type=float, default=.20)
    p.add_argument("--split", choices=("train", "val"), default="val")
    p.add_argument("--scenario-ids", nargs="*",
                   help="optional manifest IDs, e.g. train_007 train_009 for the controlled sweep scenarios")
    args = p.parse_args()
    root = Path(args.output)
    rows = []
    expected_count = 10 if args.split == "train" else 5
    scenario_rows = list(split_scenarios(args.manifest, args.split, expected_count=expected_count))
    if args.scenario_ids:
        requested = set(args.scenario_ids)
        scenario_rows = [(entry, scenario) for entry, scenario in scenario_rows
                         if entry["id"] in requested]
        if {entry["id"] for entry, _ in scenario_rows} != requested:
            raise ValueError(f"Requested scenario IDs not found in {args.split} manifest: {requested}")
    for entry, scenario in scenario_rows:
        out = root / entry["id"]
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"Refusing to overwrite evaluation: {out}")
        policy = RealtimeSplitDQNPolicy(args.checkpoint,
            prediction_settings(scenario.get("prediction")), decision_interval_s=args.decision_hold_s)
        result = run(scenario, out, policy=policy, telemetry_v2=True)
        classes = result["qos"]["classes"]
        delays = [pkt["delay_s"]*1000 for pkt in result["udp_packets"]
                  if pkt["status"] == "delivered" and pkt["delay_s"] is not None]
        rt_ids = {f["flow_id"] for f in result["flows"] if f["flow_type"] == "REALTIME"}
        rt_packets = [pkt for pkt in result["udp_packets"] if pkt["flow_id"] in rt_ids]
        variants = {str(v): sum(pkt.get("route_variant") == v for pkt in rt_packets)
                    for v in (0, 1)}
        controls = json.loads((out / "control.json").read_text())
        decisions = []
        for row in controls:
            prediction = row.get("prediction") or {}
            if prediction.get("action_decision_made"):
                decisions.append(prediction)
        counts = {name.lower(): {k: classes[name][k] for k in
                  ("generated", "delivered", "dropped", "on_time_count", "late_count")}
                  for name in ("CONTROL", "REALTIME", "BULK")}
        generated = sum(c["generated"] for c in classes.values())
        delivered = sum(c["delivered"] for c in classes.values())
        q_values = [d["q_values"] for d in decisions]
        action_count = len(policy.action_shares)
        row = {
            "scenario_id": entry["id"], "family": entry["family"], "seed": entry["seed"],
            "control_on_time_pct": classes["CONTROL"]["deadline_success_rate_pct"],
            "realtime_on_time_pct": classes["REALTIME"]["deadline_success_rate_pct"],
            "pdr_pct": 100*delivered/max(generated, 1),
            "bulk_kbps": classes["BULK"]["goodput_bps"]/1000,
            "mean_latency_ms": mean(delays) if delays else None,
            "p95_latency_ms": percentile(delays, .95),
            "route_churn": sum(f["route_changes"] for f in result["flows"]),
            "counts": counts, "realtime_route_variant_packets": variants,
            "observed_realtime_alternate_share": variants["1"]/max(sum(variants.values()), 1),
            "action_counts": {str(i): sum(d["action_index"] == i for d in decisions)
                              for i in range(action_count)},
            "mean_q_values": [mean(q[i] for q in q_values) for i in range(action_count)]
                             if q_values else None,
            "mean_selected_split": mean(d["action_share"] for d in decisions) if decisions else 0.0,
            "decision_count": len(decisions), "decision_hold_s": args.decision_hold_s,
            "scheduler": scenario.get("qos", {}).get("scheduler"),
            "scheduler_update_command_sent": False,
            "parameter_count": result["checkpoint"]["parameter_count"],
            "result": str(out / "results.json"),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    class_totals = {c: {k: sum(r["counts"][c][k] for r in rows) for k in
                   ("generated", "delivered", "dropped", "on_time_count", "late_count")}
                   for c in ("control", "realtime", "bulk")}
    all_gen = sum(v["generated"] for v in class_totals.values())
    all_del = sum(v["delivered"] for v in class_totals.values())
    aggregate = {
        "control_on_time_pct": 100*class_totals["control"]["on_time_count"]/
                              max(class_totals["control"]["generated"], 1),
        "realtime_on_time_pct": 100*class_totals["realtime"]["on_time_count"]/
                               max(class_totals["realtime"]["generated"], 1),
        "pdr_pct": 100*all_del/max(all_gen, 1),
        "bulk_kbps_macro": mean(r["bulk_kbps"] for r in rows),
        "class_counts": class_totals,
    }
    write_json(root / "evaluation.json", {
        "split": args.split, "checkpoint": str(args.checkpoint), "test_split_used": False,
        "scenario_results": rows, "aggregate": aggregate,
    })


if __name__ == "__main__":
    main()
