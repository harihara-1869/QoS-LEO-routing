"""Create a compact Markdown result from the immutable V2 experiment JSON."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "runs/symbolic_v2"
POLICIES = ("deadline_residual_v2", "predictive", "qos_current", "linear_q", "ns_crpo")
LABELS = {"deadline_residual_v2": "Symbolic deadline/residual", "predictive": "Predictive",
          "qos_current": "QoS Current", "linear_q": "Linear Q", "ns_crpo": "Compact NS-CRPO"}


def rows():
    return [json.loads(p.read_text()) for p in DATA.glob("*.json")
            if p.name.startswith(("train_", "val_"))]


def pct(x):
    return f"{100*x:.2f}%"


def validation_class_packet_counts(row):
    if row["policy"] == "deadline_residual_v2":
        return None
    directory = ROOT / "runs/final_evaluation/simulations" / row["split"] / row["id"] / row["policy"]
    prepared = json.loads((directory / "prepared.json").read_text())
    result = json.loads((directory / "results.json").read_text())
    class_ids = {f["id"]: f["class_id"] for f in prepared["flows"] if f["protocol"] == "udp"}
    counts = {"control": {"delivered": 0, "dropped": 0}, "realtime": {"delivered": 0, "dropped": 0}}
    for packet in result["udp_packets"]:
        class_id = class_ids[packet["flow_id"]]
        class_name = {0: "control", 1: "realtime", 2: "bulk"}[class_id]
        if class_name in counts and packet["status"] in ("delivered", "dropped"):
            counts[class_name][packet["status"]] += 1
    return counts


def main():
    cases = rows()
    assert len(cases) == 75 and all(r["status"] == "complete" for r in cases)
    out = ["# Symbolic V2 deadline-routing benchmark", "",
           "This is a frozen, no-RL experiment over 10 training and 5 validation scenarios. "
           "Validation rows for existing policies reuse identity-checked V1 packet-run artifacts; "
           "training rows and the experimental decoder are fresh packet runs. No test split is used. "
           "The table intentionally omits the untrained Compact policy.", "",
           "Each percentage is the ratio of on-time packets to generated packets. Goodput is total Bulk "
           "payload delivered per scenario duration. Churn is the aggregate flow route-change counter.", ""]
    for split in ("val", "train"):
        out += [f"## {split.title()} scenario results", "",
                "| Scenario | Policy | Control on time | Realtime on time | PDR | Bulk kbps | Mean ms | P95 ms | Churn |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        selected = sorted((r for r in cases if r["split"] == split), key=lambda x: (x["id"], POLICIES.index(x["policy"])))
        for r in selected:
            m = r["metrics"]
            out.append(f"| {r['id']} ({r['family']}) | {LABELS[r['policy']]} | {pct(m['ctrl_on_time'])} | "
                       f"{pct(m['rt_on_time'])} | {pct(m['udp_pdr'])} | {m['bulk_kbps']:.1f} | "
                       f"{m['latency_ms_mean']:.1f} | {m['latency_ms_p95']:.1f} | {m['route_churn']} |")
        out.append("")
    out += ["## Stress-family means", "",
            "Mean of the two burst or two overload cases in each split (not pooled by packet count). "
            "Individual scenario data and class counts remain in the JSON files.", "",
            "| Split | Scenario family | Policy | Control on time | Realtime on time | PDR | Bulk kbps | Mean ms | P95 ms | Churn |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for split in ("val", "train"):
        for family in ("burst", "overload"):
            for policy in POLICIES:
                group = [r["metrics"] for r in cases if r["split"] == split and r["family"] == family and r["policy"] == policy]
                mean = lambda key: sum(m[key] for m in group) / len(group)
                out.append(f"| {split} | {family} | {LABELS[policy]} | {pct(mean('ctrl_on_time'))} | "
                           f"{pct(mean('rt_on_time'))} | {pct(mean('udp_pdr'))} | {mean('bulk_kbps'):.1f} | "
                           f"{mean('latency_ms_mean'):.1f} | {mean('latency_ms_p95'):.1f} | {mean('route_churn'):.0f} |")
    out += ["", "## Per-class generated and on-time counts", "",
            "Control and Realtime on-time/generated counts cover every policy. Per-class UDP delivered/drop "
            "counts below come from the saved V1 validation packet traces; the experimental decoder's compact "
            "run summary did not preserve per-packet class status, so those two columns are unavailable for it.", "",
            "| Scenario | Policy | Control on-time / generated | Realtime on-time / generated | Control delivered / dropped | Realtime delivered / dropped |",
            "|---|---|---:|---:|---:|---:|"]
    for r in sorted((r for r in cases if r["split"] == "val"), key=lambda x: (x["id"], POLICIES.index(x["policy"]))):
        c = r["counts"]
        class_counts = validation_class_packet_counts(r)
        control = "—" if class_counts is None else f"{class_counts['control']['delivered']} / {class_counts['control']['dropped']}"
        realtime = "—" if class_counts is None else f"{class_counts['realtime']['delivered']} / {class_counts['realtime']['dropped']}"
        out.append(f"| {r['id']} | {LABELS[r['policy']]} | {c.get('ctrl_on_time', 0)} / {c.get('ctrl_generated', 0)} | "
                   f"{c.get('rt_on_time', 0)} / {c.get('rt_generated', 0)} | {control} | {realtime} |")
    out += ["", "## Feasibility upper bound", "",
            "`physical_bounds.json` gives an optimistic, route-agnostic fractional access-cut capacity bound under "
            "the observed topology windows and per-terminal serialization opportunities. It excludes queueing, "
            "scheduler contention, control-plane overhead, and forwarding choices, so it is a necessary ceiling, "
            "not a demonstrated achievable rate or strict maximum for the actual simulator. The burst cases' "
            "Realtime ceilings are 99.55–99.89%; Control ceilings are 100%. Both overload classes have 100% "
            "individual and common-rate bounds in the modeled window. The burst common-rate ceiling is only "
            "77.2–77.5% when both urgent classes are scaled together; on validation burst `val_002`, the "
            "Realtime ceiling is 66.0% conditional on Control being at least 98%. So joint 98% compliance is "
            "not physically feasible for that burst under this relaxed access-cut model, even with Bulk excluded. "
            "For overload, the bound does not rule out 98–99% for either class, including Realtime conditional "
            "on Control at 98%; it still does not prove achievability under the existing scheduler and routes.", "",
            "## Delay attribution", "",
            "For the prior held-out overload trace, each late delivered Realtime packet was reconstructed from its "
            "per-hop trace and matched to the endpoint latency within 3.2 ns. Compact NS-CRPO's 1,072 late packets "
            "averaged 134.13 ms end-to-end: ground-link queue wait 65.85 ms (52.08 ms uplink and 13.77 ms "
            "downlink), ISL queue wait 0.28 ms, ground propagation 7.85 ms, ISL propagation 47.59 ms, ground "
            "serialization 6.64 ms, and ISL serialization 5.92 ms. With queues removed but the observed routes, "
            "none exceeded the 100 ms deadline. Queueing dominates; ground ingress queueing is the largest "
            "component. Per-packet waits include interference from class scheduling, but the trace does not provide "
            "counterfactual scheduler attribution, so scheduler contention cannot be isolated as an independent "
            "causal quantity. Policy route snapshots differ for 408/1,072 packets; route-table installation matched "
            "the enqueue-time path in all audited packets. Predictive's 611 late packets averaged 162.29 ms with "
            "95.49 ms of ground queue waiting and 0.25 ms ISL queue waiting.", "",
            "## Interpretation and limits", "",
            "The deadline/residual decoder is a deterministic symbolic comparator, not a trained NS-CRPO V2. "
            "It improves some validation burst cases but does not solve burst degradation consistently; overload "
            "Realtime compliance remains near 19.5% in `val_004`. In the held-out overload analysis, NS-CRPO's "
            "13.67% versus Predictive's 35% Realtime on-time rate is consistent with ground-link queue buildup "
            "rather than insufficient packet delivery. Do not infer statistical significance: there are only two "
            "scenarios per stress family and the simulator runs are deterministic single-seed cases.", "",
            "## Reward and optimizer audit", "",
            "The V1 reward normalizes per-tick on-time counts by fixed references (Control 50, Realtime 20) and "
            "Bulk bytes by 250,000, then weights Control/Realtime/Bulk as 4/3/1. Thus one on-time Realtime packet "
            "is worth 0.15 reward units, one Control packet 0.08, while Bulk reward scales with 250 KB; deadline "
            "misses contribute indirectly through zero on-time credit and a separate aggregate loss term, not a "
            "per-packet lateness penalty. CMDP residuals are normalized by 50 and 20 resolved packets and subtract "
            "a 5% target miss rate. The dual step is 0.02 per rollout, initialized near 0.1 and stayed far below "
            "its cap (Realtime rose only to about 0.35). This makes constraint pressure grow slowly relative to "
            "the reward scale. The action supplies 18 global class routing factors; state is a 32-value pooled "
            "summary, lacking flow-specific backlog/deadline slack and shared bottleneck residual capacity. The "
            "20k transitions were only about 40 PPO updates with 512-step rollouts; 10 KL early stops, median "
            "clip fraction about 0.28, median approximate KL 0.012, and a small dual movement indicate limited, "
            "noisy policy adaptation rather than evidence that more of the same training would fix a missing "
            "routing signal.", "",
            "## Recommended next experiment", "",
            "Keep V1 checkpoints frozen. For a future trained V2, add per-(source,destination,class) queue/backlog "
            "and deadline slack features, per-candidate-path propagation plus queue/service-time estimates, and "
            "residual-capacity/shared-bottleneck features. Expand actions to choose among a small set of loop-free "
            "candidate next hops/paths per flow, with deterministic feasibility filtering and symbolic fallback. "
            "Then tune reward and constraints against per-packet deadline violation/tardiness, calibrate dual "
            "updates per generated packet or use a larger, validated dual step, and report on-time confidence "
            "intervals over multiple seeds. These are evidence-based design recommendations, not yet trained or "
            "validated changes. Full RL training was not started.", ""]
    dest = DATA / "symbolic_v2_report.md"
    dest.write_text("\n".join(out), encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    main()
