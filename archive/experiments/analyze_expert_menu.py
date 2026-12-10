"""Estimate validation-only per-class expert-menu headroom from matched policy artifacts.

This is an episode-level hindsight envelope, not a deployable policy or a joint
counterfactual: it selects each class's best observed policy after seeing results.
"""
import argparse
import json
from pathlib import Path

POLICIES = ("propagation", "congestion", "qos_current", "lifetime", "queue_forecast",
            "predictive", "linear_q", "ns_crpo")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/final_evaluation/simulations/val"))
    p.add_argument("--ids", nargs="*", default=[f"val_{i:03}" for i in range(5)])
    p.add_argument("--output", type=Path, default=Path("runs/nscrpo_finalization"))
    a = p.parse_args()
    scenarios = []
    for sid in a.ids:
        policy_rows = {}
        for policy in POLICIES:
            path = a.root / sid / policy / "benchmark.json"
            row = json.loads(path.read_text())
            if row.get("status") != "complete":
                raise ValueError(f"Incomplete/missing matched artifact: {path}")
            policy_rows[policy] = row["metrics"]
        best_ctrl = max(POLICIES, key=lambda name: policy_rows[name]["ctrl_on_time"])
        best_rt = max(POLICIES, key=lambda name: policy_rows[name]["rt_on_time"])
        scenarios.append({"scenario_id": sid, "policies": policy_rows,
                          "best_control_policy": best_ctrl,
                          "best_control_on_time_pct": 100 * policy_rows[best_ctrl]["ctrl_on_time"],
                          "best_realtime_policy": best_rt,
                          "best_realtime_on_time_pct": 100 * policy_rows[best_rt]["rt_on_time"],
                          "qos_current_control_pct": 100 * policy_rows["qos_current"]["ctrl_on_time"],
                          "qos_current_realtime_pct": 100 * policy_rows["qos_current"]["rt_on_time"]})
    a.output.mkdir(parents=True, exist_ok=True)
    result = {"split": "validation_only", "test_split_used": False,
              "interpretation": "Episode-wise hindsight marginal envelope; not jointly achievable evidence or a deployable policy.",
              "scenarios": scenarios}
    (a.output / "expert_menu_headroom.json").write_text(json.dumps(result, indent=2))
    lines = ["# Causal expert-menu validation headroom", "",
             "This table is a per-scenario, per-class hindsight envelope across existing policy outcomes. The best Control and best Realtime rows can come from different policies. It does not combine their routes and is not a deployable estimate. Validation only; no test artifacts were used.", "",
             "| Scenario | QoS Current C / RT | Best menu C | Best menu RT | Best C expert | Best RT expert |", "|---|---:|---:|---:|---|---|"]
    for s in scenarios:
        lines.append(f"| {s['scenario_id']} | {s['qos_current_control_pct']:.2f}% / {s['qos_current_realtime_pct']:.2f}% | "
                     f"{s['best_control_on_time_pct']:.2f}% | {s['best_realtime_on_time_pct']:.2f}% | "
                     f"{s['best_control_policy']} | {s['best_realtime_policy']} |")
    (a.output / "expert_menu_headroom.md").write_text("\n".join(lines) + "\n")
    print(a.output / "expert_menu_headroom.md")


if __name__ == "__main__":
    main()
