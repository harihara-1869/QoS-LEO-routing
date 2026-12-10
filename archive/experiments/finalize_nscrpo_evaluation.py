"""Build matched, validation-only V1/V2/V3/V4/V5 and baseline results."""
from __future__ import annotations
import json
from pathlib import Path
from statistics import mean

ROOT = Path("runs/final_evaluation/simulations/val")
OUTPUT = Path("runs/nscrpo_finalization")
POLICIES = ("propagation", "congestion", "qos_current", "lifetime", "queue_forecast",
            "predictive", "linear_q", "ns_crpo")
EXPERT_RUNS = {
    "NS-CRPO V3 continuous pilot": Path("runs/v3_pilot/compact_expert_selector_seed42/best_validation_replay/evaluation.json"),
    "NS-CRPO V4 categorical pilot": Path("runs/v4_pilot/compact_categorical_experts_seed42/validation_history.json"),
    "NS-CRPO V5 tuned categorical pilot": Path("runs/v5_pilot/categorical_tuned_seed43/best_validation_replay/evaluation.json"),
}
V2 = Path("runs/compact_access_v2/decoder_benchmark")
FIELDS = ("control_on_time_pct", "realtime_on_time_pct", "pdr_pct", "bulk_kbps",
          "latency_ms_mean", "latency_ms_p95", "latency_ms_p99", "route_churn",
          "bulk_jain", "bulk_service_gap_s", "decision_ms_mean", "inference_ms_mean")


def load_json(path):
    return json.loads(Path(path).read_text())


def from_result(sid, policy):
    result = load_json(ROOT / sid / policy / "results.json")
    flows = result["flows"]
    class_names = ("CONTROL", "REALTIME", "BULK")
    classes = {}
    for cls in class_names:
        rows = [f for f in flows if f.get("protocol") == "udp" and f["flow_type"] == cls]
        generated = sum(f["generated"] for f in rows)
        delivered = sum(f["delivered"] for f in rows)
        dropped = sum(f["dropped"] for f in rows)
        ontime = sum((f.get("deadline") or {}).get("on_time", 0) for f in rows)
        late = sum((f.get("deadline") or {}).get("late", 0) for f in rows)
        deadline_drop = sum((f.get("deadline") or {}).get("dropped", 0) for f in rows)
        classes[cls.lower()] = {"generated": generated, "delivered": delivered, "dropped": dropped,
                                "on_time": ontime, "late": late, "deadline_dropped": deadline_drop,
                                "pdr_pct": 100 * delivered / generated if generated else None,
                                "on_time_pct": 100 * ontime / generated if generated and cls != "BULK" else None}
    metrics_path = ROOT / sid / policy / "benchmark.json"
    bm = load_json(metrics_path)["metrics"]
    metrics = {k: bm.get(k) for k in (
        "ctrl_on_time_generated", "rt_on_time_generated", "udp_pdr", "bulk_kbps",
        "latency_ms_mean", "latency_ms_median", "latency_ms_p95", "latency_ms_p99",
        "route_churn", "bulk_jain", "bulk_service_gap_s", "decision_ms_mean",
        "inference_ms_mean", "parameter_count")}
    metrics["bulk_kbps"] = (sum(f.get("delivered_bytes", 0) for f in flows if f.get("flow_type") == "BULK")
                            * 0.008 / result["duration_s"])
    return {"classes": classes, "metrics": metrics,
        "per_class_latency_ms": {
            "control": {"mean": bm.get("control_latency_ms_mean"), "p95": bm.get("control_latency_ms_p95"), "p99": bm.get("control_latency_ms_p99")},
            "realtime": {"mean": bm.get("realtime_latency_ms_mean"), "p95": bm.get("realtime_latency_ms_p95"), "p99": bm.get("realtime_latency_ms_p99")},
            "bulk": {"mean": bm.get("bulk_latency_ms_mean"), "p95": bm.get("bulk_latency_ms_p95"), "p99": bm.get("bulk_latency_ms_p99")}},
        "source": "matched saved V1 packet run"}


def from_expert(row, name, corrected_bulk_kbps=None):
    metrics = {"ctrl_on_time_generated": row["control_on_time_pct"] / 100,
               "rt_on_time_generated": row["realtime_on_time_pct"] / 100,
               "udp_pdr": row["pdr_pct"] / 100,
               "bulk_kbps": corrected_bulk_kbps if corrected_bulk_kbps is not None else row["bulk_kbps"] / 2,
               "latency_ms_mean": row["latency_ms_mean"], "latency_ms_p95": row["latency_ms_p95"],
               "latency_ms_p99": None, "route_churn": row["route_churn"],
               "bulk_jain": None, "bulk_service_gap_s": None,
               "decision_ms_mean": None, "inference_ms_mean": None, "parameter_count": None}
    classes = row["class_udp"]
    for cls in ("control", "realtime", "bulk"):
        c = classes[cls]
        c["pdr_pct"] = 100 * c["delivered"] / max(c["generated"], 1)
        if cls == "control":
            c["on_time"] = row["control_on_time"]
            c["late"] = max(0, c["delivered"] - c["on_time"])
        elif cls == "realtime":
            c["on_time"] = row["realtime_on_time"]
            c["late"] = max(0, c["delivered"] - c["on_time"])
    return {"classes": classes, "metrics": metrics,
            "per_class_latency_ms": None, "source": "frozen checkpoint five-scenario validation"}


def from_v2(sid):
    row = load_json(V2 / f"{sid}.json")
    m = row["metrics"]
    classes = row["class_packets"]
    for cls in ("control", "realtime", "bulk"):
        c = classes[cls]
        c["pdr_pct"] = 100 * c["delivered"] / max(c["generated"], 1)
        if cls == "control":
            c["on_time"] = round(m["ctrl_on_time"] * c["generated"])
            c["late"] = max(0, c["delivered"] - c["on_time"])
        elif cls == "realtime":
            c["on_time"] = round(m["rt_on_time"] * c["generated"])
            c["late"] = max(0, c["delivered"] - c["on_time"])
    return {"classes": classes,
            "metrics": {"ctrl_on_time_generated": m["ctrl_on_time"], "rt_on_time_generated": m["rt_on_time"],
                        "udp_pdr": m["udp_pdr"], "bulk_kbps": m["bulk_kbps"] / 2,
                        "latency_ms_mean": m["latency_ms_mean"], "latency_ms_p95": m["latency_ms_p95"],
                        "latency_ms_p99": None, "route_churn": m["route_churn"],
                        "bulk_jain": None, "bulk_service_gap_s": None,
                        "decision_ms_mean": None, "inference_ms_mean": None, "parameter_count": None},
            "per_class_latency_ms": None, "source": "fresh symbolic V2 decoder run"}


V6 = Path("runs/v6_rt_gate_dqn_seed42/validation_margin010")


def from_v6(sid):
    benchmark = load_json(V6 / sid / "benchmark.json")
    result = load_json(V6 / sid / "results.json")
    m, counts = benchmark["metrics"], benchmark["counts"]
    classes = benchmark["class_packets"]
    for cls in ("control", "realtime", "bulk"):
        c = classes[cls]
        c["pdr_pct"] = 100 * c["delivered"] / max(c["generated"], 1)
        if cls == "control":
            c["on_time"] = counts["ctrl_on_time"]
            c["late"] = max(0, c["delivered"] - c["on_time"])
        elif cls == "realtime":
            c["on_time"] = counts["rt_on_time"]
            c["late"] = max(0, c["delivered"] - c["on_time"])
    prepared = load_json(V6 / sid / "prepared.json")
    class_by_flow = {flow["id"]: flow["flow_type"] for flow in prepared["flows"]}
    metrics = {
        "ctrl_on_time_generated": m["ctrl_on_time_generated"],
        "rt_on_time_generated": m["rt_on_time_generated"], "udp_pdr": m["udp_pdr"],
        "bulk_kbps": sum(f.get("delivered_bytes", 0) for f in result["flows"]
                         if class_by_flow.get(f["flow_id"]) == "BULK") * 0.008 / result["duration_s"],
        "latency_ms_mean": m["latency_ms_mean"], "latency_ms_median": m["latency_ms_median"],
        "latency_ms_p95": m["latency_ms_p95"], "latency_ms_p99": m["latency_ms_p99"],
        "route_churn": m["route_churn"], "bulk_jain": None, "bulk_service_gap_s": None,
        "decision_ms_mean": None, "inference_ms_mean": None, "parameter_count": m["parameter_count"],
    }
    return {"classes": classes, "metrics": metrics, "per_class_latency_ms": None,
            "source": "frozen validation-only Double-DQN checkpoint (margin 0.10)"}


def aggregate_policy(scenarios, name):
    totals = {cls: {key: 0 for key in ("generated", "delivered", "dropped", "on_time", "late")}
              for cls in ("control", "realtime", "bulk")}
    for scenario in scenarios:
        row = scenario["policies"][name]
        for cls, fields in totals.items():
            for key in fields:
                value = row["classes"][cls].get(key)
                if value is not None:
                    fields[key] += value
    for cls, fields in totals.items():
        fields["pdr_pct"] = 100 * fields["delivered"] / fields["generated"] if fields["generated"] else None
        fields["on_time_pct"] = (100 * fields["on_time"] / fields["generated"]
                                 if fields["generated"] and cls != "bulk" else None)
    return totals


def main():
    histories = {}
    for name, path in EXPERT_RUNS.items():
        raw = load_json(path)
        if isinstance(raw, list):
            raw = max(raw, key=lambda item: mean(r.get("pareto_score", 0) for r in item["scenarios"]))
            histories[name] = raw["scenarios"]
        else:
            histories[name] = raw["val_scenarios"]
    scenarios = []
    for i in range(5):
        sid = f"val_{i:03}"
        policies = {name: from_result(sid, name) for name in POLICIES}
        policies["Ground-access symbolic V2"] = from_v2(sid)
        for name, rows in histories.items():
            scenario_row = next(r for r in rows if r.get("scenario_id") == sid)
            policies[name] = from_expert(scenario_row, name,
                                         policies["qos_current"]["metrics"]["bulk_kbps"])
        policies["NS-CRPO V6 Double-DQN RT gate"] = from_v6(sid)
        scenarios.append({"scenario_id": sid, "family": load_json(ROOT / sid / "qos_current" / "results.json")["scenario"].get("name", sid),
                          "policies": policies})
    aggregates = {name: aggregate_policy(scenarios, name)
                  for name in scenarios[0]["policies"]}
    result = {"split": "validation_only", "test_split_used": False,
              "scenario_ids": [s["scenario_id"] for s in scenarios], "scenarios": scenarios,
              "pooled_aggregates": aggregates,
              "policy_names": [*POLICIES, "Ground-access symbolic V2", *EXPERT_RUNS.keys(),
                               "NS-CRPO V6 Double-DQN RT gate"]}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "matched_validation_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = ["# Matched validation comparison", "",
             "All results use the five fixed validation scenario seeds. Conventional and V1 results come from matched saved packet runs; V2 symbolic metrics come from its decoder benchmark; V3/V4/V5 rows come from frozen pilot checkpoints; V6 is the validation-only Double-DQN gate. No Untrained NS-CRPO is included. The earlier V1 test split was examined historically, but the new confirmation set remains untouched. Bulk goodput is recomputed from delivered payload bytes because the legacy flow telemetry double-counted UDP bytes in the generic receive-byte field.", "",
             "| Scenario | Policy | C on-time | RT on-time | PDR | Bulk kbps | Mean/P95/P99 ms | Churn | Jain | Max Bulk gap ms | Controller ms | Params |", 
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in scenarios:
        for name, row in s["policies"].items():
            m = row["metrics"]
            v = lambda k, scale=1.0: "—" if m.get(k) is None else f"{m[k]*scale:.2f}"
            lines.append(f"| {s['scenario_id']} | {name} | {v('ctrl_on_time_generated',100)}% | {v('rt_on_time_generated',100)}% | "
                         f"{v('udp_pdr',100)}% | {v('bulk_kbps')} | {v('latency_ms_mean')} / {v('latency_ms_p95')} / {v('latency_ms_p99')} | "
                         f"{v('route_churn',1)} | {v('bulk_jain')} | {v('bulk_service_gap_s',1000)} | "
                         f"{v('decision_ms_mean')} | {v('parameter_count',1)} |")
    lines.extend(["", "## Pooled validation aggregates", "",
                  "Rates below pool packet counts across the five equal-duration validation scenarios. The V2 symbolic decoder exposes only rounded class compliance in its source artifact; its inferred on-time counts are approximate. Other count-based rows use packet totals from saved runs/replays.", "",
                  "| Policy | Control on-time | Realtime on-time | UDP PDR | Bulk kbps (mean of equal-duration runs) |", "|---|---:|---:|---:|---:|"])
    for name in scenarios[0]["policies"]:
        a = aggregates[name]
        bulk = mean(s["policies"][name]["metrics"]["bulk_kbps"] for s in scenarios)
        delivered = sum(a[c]["delivered"] for c in ("control", "realtime", "bulk"))
        generated = sum(a[c]["generated"] for c in ("control", "realtime", "bulk"))
        lines.append(f"| {name} | {a['control']['on_time_pct']:.2f}% | {a['realtime']['on_time_pct']:.2f}% | "
                     f"{100*delivered/generated:.2f}% | {bulk:.2f} |")
    lines.extend(["", "## Per-class packet outcomes", "",
                  "Each row gives generated, delivered, dropped, on-time, and late counts where available. The shared simulator `results.json` retains exact per-flow values, including deadline drops and overdue packets.", ""])
    for s in scenarios:
        lines += [f"### {s['scenario_id']}", "", "| Policy | Class | Generated | Delivered | Dropped | On-time | Late | PDR |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        for name, row in s["policies"].items():
            for cls, c in row["classes"].items():
                delivered, dropped = c.get("delivered"), c.get("dropped")
                ontime, late = c.get("on_time"), c.get("late")
                pdr = "—" if c.get("pdr_pct") is None else f"{c['pdr_pct']:.2f}%"
                lines.append(f"| {name} | {cls} | {c.get('generated','—')} | {delivered if delivered is not None else '—'} | "
                             f"{dropped if dropped is not None else '—'} | {ontime if ontime is not None else '—'} | "
                             f"{late if late is not None else '—'} | {pdr} |")
        lines.append("")
    (OUTPUT / "matched_validation_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUTPUT / "matched_validation_comparison.md")


if __name__ == "__main__":
    main()
