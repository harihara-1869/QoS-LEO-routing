"""Evaluate a frozen direct-control PPO checkpoint on the five validation scenarios."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from statistics import mean

from experiments.final_study import split_scenarios, write_json
from experiments.run import run
from packet_backend.learning.direct_control import DirectControlRLPolicy
from packet_backend.prediction import settings as prediction_settings
from packet_backend.results import percentile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default="scenarios/v2_splits/manifest.json")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--ablation", choices=("full", "no_access_price", "no_multipath",
                                                "no_dynamic_scheduler"), default="full")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root, rows = Path(args.output), []
    scenarios = list(split_scenarios(args.manifest, args.split))
    for entry, scenario in scenarios:
        out = root/entry["id"]
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"Refusing to overwrite existing evaluation: {out}")
        policy = DirectControlRLPolicy(args.checkpoint,
                                       prediction_settings(scenario.get("prediction")),
                                       ablation=args.ablation)
        result = run(scenario, out, policy=policy, telemetry_v2=True)
        classes = result["qos"]["classes"]
        delays = [p["delay_s"]*1000 for p in result["udp_packets"]
                  if p["status"] == "delivered" and p["delay_s"] is not None]
        counts = {cls.lower(): {key: classes[cls][key] for key in
                  ("generated", "delivered", "dropped", "on_time_count", "late_count")}
                  for cls in ("CONTROL", "REALTIME", "BULK")}
        generated = sum(c["generated"] for c in classes.values())
        delivered = sum(c["delivered"] for c in classes.values())
        timing = json.loads((out/"routing_timing.json").read_text())
        controls = json.loads((out/"control.json").read_text())
        actions = [r.get("prediction", {}) for r in controls]
        action_rows = [x for x in actions if x]
        scenario_row = {
            "scenario_id": entry["id"], "family": entry["family"], "seed": entry["seed"],
            "control_on_time_pct": classes["CONTROL"]["deadline_success_rate_pct"],
            "realtime_on_time_pct": classes["REALTIME"]["deadline_success_rate_pct"],
            "pdr_pct": 100*delivered/max(generated,1),
            "bulk_kbps": classes["BULK"]["goodput_bps"]/1000,
            "mean_latency_ms": mean(delays) if delays else None,
            "p95_latency_ms": percentile(delays,.95), "p99_latency_ms": percentile(delays,.99),
            "route_churn": sum(f["route_changes"] for f in result["flows"]),
            "mean_decision_ms": 1000*mean(x["decision_seconds"] for x in timing),
            "mean_inference_ms": 1000*mean(x["inference_seconds"] or 0 for x in timing),
            "parameter_count": result["checkpoint"]["parameter_count"],
            "counts": counts, "actions": action_rows,
            "result": str(out/"results.json"),
        }
        rows.append(scenario_row)
        write_json(out/"benchmark.json", scenario_row)
        print(json.dumps({k:v for k,v in scenario_row.items() if k not in ("counts","actions")}), flush=True)
    totals = {name: {k: sum(r["counts"][name][k] for r in rows)
                     for k in ("generated","delivered","dropped","on_time_count","late_count")}
              for name in ("control","realtime","bulk")}
    for name, c in totals.items():
        c["on_time_pct"] = 100*c["on_time_count"]/max(c["generated"],1)
        c["pdr_pct"] = 100*c["delivered"]/max(c["generated"],1)
    aggregate = {"control_on_time_pct": totals["control"]["on_time_pct"],
                 "realtime_on_time_pct": totals["realtime"]["on_time_pct"],
                 "udp_pdr_pct": 100*sum(c["delivered"] for c in totals.values())/
                                  max(sum(c["generated"] for c in totals.values()),1),
                 "bulk_kbps_macro": mean(r["bulk_kbps"] for r in rows),
                 "macro_control_on_time_pct": mean(r["control_on_time_pct"] for r in rows),
                 "macro_realtime_on_time_pct": mean(r["realtime_on_time_pct"] for r in rows),
                 "macro_pdr_pct": mean(r["pdr_pct"] for r in rows), "class_counts": totals}
    report = {"split": args.split, "ablation": args.ablation, "heldout_confirmation_used": False,
              "checkpoint": str(args.checkpoint), "scenario_results": rows,
              "aggregate": aggregate}
    write_json(root/"evaluation.json", report)
    print(json.dumps({"aggregate": aggregate, "output": str(root/"evaluation.json")}, indent=2))


if __name__ == "__main__":
    main()
