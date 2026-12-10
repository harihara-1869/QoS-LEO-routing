"""Merge a selected V7 validation evaluation into the frozen all-policy report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="runs/nscrpo_finalization/matched_validation_comparison.json")
    parser.add_argument("--evaluation", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--policy-name", default="V7 direct-control RL")
    args = parser.parse_args()
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    evaluation = json.loads(Path(args.evaluation).read_text(encoding="utf-8"))
    if evaluation.get("split") != "val" or evaluation.get("heldout_confirmation_used"):
        raise ValueError("V7 comparison must be validation-only")
    v7_by_id = {row["scenario_id"]: row for row in evaluation["scenario_results"]}
    merged = []
    for scenario in baseline["scenarios"]:
        sid = scenario["scenario_id"]
        if sid not in v7_by_id:
            raise ValueError(f"V7 evaluation is missing validation scenario {sid}")
        row = v7_by_id[sid]
        direct_classes = {}
        for cls, counts in row["counts"].items():
            direct_classes[cls] = {**counts, "on_time": counts.get("on_time_count", 0),
                                   "late": counts.get("late_count", 0)}
        direct = {
            "metrics": {
                "ctrl_on_time_generated": row["control_on_time_pct"]/100,
                "rt_on_time_generated": row["realtime_on_time_pct"]/100,
                "udp_pdr": row["pdr_pct"]/100,
                "bulk_kbps": row["bulk_kbps"],
                "latency_ms_mean": row["mean_latency_ms"],
                "latency_ms_p95": row["p95_latency_ms"],
                "route_churn": row["route_churn"],
            },
            "classes": direct_classes, "source": row["result"],
        }
        policies = dict(scenario["policies"])
        policies[args.policy_name] = direct
        merged.append({"scenario_id": sid, "family": scenario["family"], "policies": policies})
    names = list(merged[0]["policies"])
    aggregates = {}
    for name in names:
        classes = {}
        for cls in ("control", "realtime", "bulk"):
            members = [s["policies"][name]["classes"][cls] for s in merged]
            classes[cls] = {key: sum(int(m.get(key) or 0) for m in members)
                            for key in ("generated", "delivered", "dropped", "on_time", "late")}
        control = classes["control"]["on_time"] / max(classes["control"]["generated"], 1)
        realtime = classes["realtime"]["on_time"] / max(classes["realtime"]["generated"], 1)
        total_gen = sum(c["generated"] for c in classes.values())
        total_del = sum(c["delivered"] for c in classes.values())
        bulk_rates = [s["policies"][name]["metrics"].get("bulk_kbps") for s in merged]
        metrics = [s["policies"][name]["metrics"] for s in merged]
        aggregates[name] = {
            "control_on_time_pct": control*100, "realtime_on_time_pct": realtime*100,
            "pdr_pct": 100*total_del/max(total_gen, 1),
            "bulk_kbps_macro": mean(float(x) for x in bulk_rates if x is not None),
            "mean_latency_ms_macro": mean(float(m["latency_ms_mean"]) for m in metrics
                                           if m.get("latency_ms_mean") is not None),
            "p95_latency_ms_macro": mean(float(m["latency_ms_p95"]) for m in metrics
                                          if m.get("latency_ms_p95") is not None),
            "route_churn_total": sum(float(m.get("route_churn") or 0) for m in metrics),
            "class_counts": classes,
        }
    result = {"split": "validation_only", "test_split_used": False,
              "confirmation_set_used": False, "scenario_ids": [x["scenario_id"] for x in merged],
              "policy_names": names, "scenarios": merged, "aggregates": aggregates}
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite comparison report: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    md = output.with_suffix(".md")
    lines = [f"# All-policy validation comparison including {args.policy_name}", "",
             "UDP Bulk goodput counts delivered payload once. The held-out confirmation set was not used. "
             "The previous V1 test split was historically inspected and is not a V7 tuning input.", ""]
    for scenario in merged:
        lines += [f"## {scenario['scenario_id']} ({scenario['family']})", "",
                  "| Policy | Control on time | Realtime on time | Control delivered/dropped | Realtime delivered/dropped | Bulk delivered/dropped | PDR | Bulk kbps | Mean/P95 ms | Route churn |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, item in scenario["policies"].items():
            m = item["metrics"]
            c = item["classes"]
            fmt = lambda value, scale=1.0: "—" if value is None else f"{float(value)*scale:.2f}"
            cnt = lambda cls: f"{c[cls]['delivered']}/{c[cls]['dropped']}"
            lines.append(f"| {name} | {fmt(m.get('ctrl_on_time_generated'),100)}% | "
                         f"{fmt(m.get('rt_on_time_generated'),100)}% | {cnt('control')} | {cnt('realtime')} | "
                         f"{cnt('bulk')} | {fmt(m.get('udp_pdr'),100)}% | {fmt(m.get('bulk_kbps'))} | "
                         f"{fmt(m.get('latency_ms_mean'))}/{fmt(m.get('latency_ms_p95'))} | "
                         f"{fmt(m.get('route_churn'))} |")
        lines.append("")
    lines += ["## Pooled aggregates", "",
              "| Policy | Control on time | Realtime on time | PDR | Bulk kbps macro | Mean/P95 latency ms macro | Route churn total |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in aggregates.items():
        lines.append(f"| {name} | {row['control_on_time_pct']:.2f}% | {row['realtime_on_time_pct']:.2f}% | "
                     f"{row['pdr_pct']:.2f}% | {row['bulk_kbps_macro']:.2f} | "
                     f"{row['mean_latency_ms_macro']:.2f}/{row['p95_latency_ms_macro']:.2f} | "
                     f"{row['route_churn_total']:.0f} |")
    md.write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps({"json": str(output), "markdown": str(md)}, indent=2))


if __name__ == "__main__":
    main()
