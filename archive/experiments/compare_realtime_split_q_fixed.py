"""Compare learned Realtime split Q rankings with controlled fixed-ratio outcomes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.final_study import write_json
from packet_backend.learning.realtime_split_dqn import ACTION_SHARES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixed-sweep", default="runs/realtime_split_headroom/training_sweep/benchmark.json")
    p.add_argument("--q-evaluation", default=(
        "runs/realtime_split_dqn_seed62/eval_step50_train_sweep_scenarios/evaluation.json"))
    p.add_argument("--output", default="runs/realtime_split_dqn_seed62/q_values_vs_fixed_training.json")
    args = p.parse_args()
    fixed = json.loads(Path(args.fixed_sweep).read_text())
    q_eval = json.loads(Path(args.q_evaluation).read_text())
    fixed_rows = {}
    for row in fixed["results"]:
        if row["alternate_share_requested"] is None:
            continue
        fixed_rows.setdefault(row["scenario"].replace("_burst", "").replace("_overload", ""), {})[
            round(float(row["alternate_share_requested"]), 2)] = row
    out = []
    for row in q_eval["scenario_results"]:
        sid = row["scenario_id"]
        values = fixed_rows[sid]
        q_values = row["mean_q_values"]
        selected = ACTION_SHARES[max(range(len(q_values)), key=lambda i: q_values[i])]
        controls = []
        for action_idx, share in enumerate(ACTION_SHARES):
            measured = values[share]
            rt = measured["counts"]["realtime"]
            controls.append({"alternate_share": share,
                "fixed_realtime_on_time_pct": measured["realtime_on_time_pct"],
                "fixed_control_on_time_pct": measured["control_on_time_pct"],
                "fixed_pdr_pct": measured["pdr_pct"], "fixed_bulk_kbps": measured["bulk_kbps"],
                "fixed_realtime_counts": rt,
                "learned_mean_q_value": q_values[action_idx]})
        best_fixed = max(controls, key=lambda x: x["fixed_realtime_on_time_pct"])
        out.append({"scenario_id": sid, "learned_argmax_share": selected,
                    "learned_policy_observed_share": row["observed_realtime_alternate_share"],
                    "best_fixed_realtime_compliance_share": best_fixed["alternate_share"],
                    "best_fixed_realtime_compliance_pct": best_fixed["fixed_realtime_on_time_pct"],
                    "q_ranking_matches_best_fixed_rt_compliance": selected == best_fixed["alternate_share"],
                    "actions": controls})
    write_json(Path(args.output), {"train_scenarios_only": True, "validation_gradients": False,
                                  "results": out})
    print(json.dumps({"output": args.output, "results": out}, indent=2))


if __name__ == "__main__":
    main()
