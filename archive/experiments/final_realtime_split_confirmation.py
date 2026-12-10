"""Post-selection confirmation evaluation for the frozen Realtime Split Double-DQN.

Validates every manifest SHA before running any scenario. Results are descriptive
confirmation only and must not be used for checkpoint or hyperparameter tuning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from experiments.run import run
from experiments.benchmark_realtime_split_extensions import ExtensionProbePolicy
from packet_backend.controller import selected_checkpoint
from packet_backend.results import percentile


def _manifest(path: Path):
    data = json.loads(path.read_text())
    entries = data["scenarios"]
    for item in entries:
        scenario = Path(item["path"])
        # The reservation script records hashes of canonical JSON objects,
        # independent of pretty-printing and line endings.
        canonical = json.dumps(json.loads(scenario.read_text()), sort_keys=True).encode()
        digest = hashlib.sha256(canonical).hexdigest()
        if digest != item["sha256"]:
            raise ValueError(f"Confirmation scenario hash mismatch: {scenario}")
    return data, entries


def _scenario(path: Path):
    data = json.loads(path.read_text())
    return data


def evaluate(manifest: Path, output: Path):
    manifest_data, entries = _manifest(manifest)
    policies = [
        ("propagation", "propagation"), ("congestion", "congestion"),
        ("qos_current", "qos_current"), ("lifetime", "lifetime"),
        ("queue_forecast", "queue_forecast"), ("predictive", "predictive"),
        ("linear_q", f"linear_q:{selected_checkpoint('linear_q')}"),
        ("ns_crpo_v1", f"ns_crpo:{selected_checkpoint('ns_crpo')}"),
        ("double_dqn_v2_2", "realtime_split_dqn:runs/realtime_split_dqn_v22/stage_2000/checkpoint_step_002000.pt"),
        ("fixed_split_0", ExtensionProbePolicy(share=0.0)),
        ("fixed_split_40", ExtensionProbePolicy(share=.40)),
        ("final_realtime_split_dqn", f"realtime_split_dqn:{selected_checkpoint('realtime_split_dqn')}"),
    ]
    rows = []
    for entry in entries:
        scenario_path = Path(entry["path"])
        scenario = _scenario(scenario_path)
        for policy_name, policy in policies:
            dest = output / entry["id"] / policy_name
            saved_result = dest / "results.json"
            if saved_result.is_file():
                # Resume-safe: completed outputs are immutable and never rerun.
                result = json.loads(saved_result.read_text())
            else:
                result = run(scenario, dest, policy=policy, telemetry_v2=True)
            classes = result["qos"]["classes"]
            delay_ms = [pkt["delay_s"] * 1000 for pkt in result.get("udp_packets", [])
                        if pkt.get("status") == "delivered" and pkt.get("delay_s") is not None]
            class_metrics = {}
            for label in ("CONTROL", "REALTIME", "BULK"):
                c = classes[label]
                generated = c.get("generated", c.get("udp_generated", 0))
                delivered = c.get("delivered", c.get("udp_delivered", 0))
                dropped = c.get("dropped", c.get("udp_dropped", 0))
                class_metrics[label.lower()] = {
                    "generated": generated, "delivered": delivered, "dropped": dropped,
                    "on_time": c.get("on_time_count", 0), "late": c.get("late_count", 0),
                    "on_time_pct": c.get("deadline_success_rate_pct", 0.0),
                    "goodput_kbps": c.get("goodput_bps", 0.0) / 1000,
                    "mean_latency_ms": (c.get("delay_mean_s") or 0) * 1000,
                    "p95_latency_ms": (c.get("delay_p95_s") or 0) * 1000,
                }
            generated = sum(m["generated"] for m in class_metrics.values())
            delivered = sum(m["delivered"] for m in class_metrics.values())
            row = {
                "scenario_id": entry["id"], "family": entry["family"], "seed": entry["seed"],
                "policy": policy_name, "classes": class_metrics,
                "pdr_pct": 100 * delivered / max(generated, 1),
                "bulk_goodput_kbps": class_metrics["bulk"]["goodput_kbps"],
                "mean_latency_ms": mean(delay_ms) if delay_ms else None,
                "p95_latency_ms": percentile(delay_ms, .95),
                "route_churn": sum(f.get("route_changes", 0) for f in result.get("flows", [])),
                "scheduler": scenario.get("qos", {}).get("scheduler"),
                "scheduler_update_command_sent": False,
                "result_path": str(dest / "results.json"),
            }
            rows.append(row)
            print(json.dumps({k: row[k] for k in ("scenario_id", "policy", "pdr_pct", "bulk_goodput_kbps", "route_churn")}
                             | {"control_on_time_pct": class_metrics["control"]["on_time_pct"],
                                "realtime_on_time_pct": class_metrics["realtime"]["on_time_pct"]}), flush=True)

    aggregates = {}
    for name, _ in policies:
        pr = [r for r in rows if r["policy"] == name]
        pooled = {}
        for label in ("control", "realtime", "bulk"):
            totals = {key: sum(r["classes"][label][key] for r in pr)
                      for key in ("generated", "delivered", "dropped", "on_time", "late")}
            totals["on_time_pct"] = 100 * totals["on_time"] / max(totals["generated"], 1)
            totals["pdr_pct"] = 100 * totals["delivered"] / max(totals["generated"], 1)
            pooled[label] = totals
        aggregates[name] = {
            "pooled_classes": pooled,
            "macro_control_on_time_pct": mean(r["classes"]["control"]["on_time_pct"] for r in pr),
            "macro_realtime_on_time_pct": mean(r["classes"]["realtime"]["on_time_pct"] for r in pr),
            "macro_pdr_pct": mean(r["pdr_pct"] for r in pr),
            "macro_bulk_goodput_kbps": mean(r["bulk_goodput_kbps"] for r in pr),
            "macro_mean_latency_ms": mean(r["mean_latency_ms"] for r in pr if r["mean_latency_ms"] is not None),
            "macro_p95_latency_ms": mean(r["p95_latency_ms"] for r in pr if r["p95_latency_ms"] is not None),
            "total_route_churn": sum(r["route_churn"] for r in pr),
        }
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "purpose": "post-selection confirmation only; not used for tuning",
        "manifest": str(manifest), "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "manifest_purpose": manifest_data.get("purpose"),
        "confirmation_scenario_hashes_verified_before_execution": True,
        "policies": [name for name, _ in policies], "scenario_results": rows,
        "aggregates": aggregates,
    }
    (output / "confirmation_results.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("scenarios/v2_final_confirmation/manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/final_realtime_split_dqn/confirmation"))
    args = parser.parse_args()
    evaluate(args.manifest, args.output)


if __name__ == "__main__":
    main()
