"""Matched ns-3 headroom test for two-path packet splitting and live DRR shares."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from packet_backend.learning.realtime_split import RealtimeSplitDecoder
from experiments.run import run
from packet_backend.results import percentile


class FixedRealtimeSplitPolicy:
    """Non-RL split baseline; changes only Realtime flow variants."""
    name = "fixed_realtime_split"
    scheduler_weights = None

    def __init__(self, alternate_share):
        self.alternate_share = float(alternate_share)
        self.decoder = RealtimeSplitDecoder()

    @property
    def flow_splits(self):
        return self.decoder.flow_splits

    @property
    def last_diagnostics(self):
        return self.decoder.last_diagnostics

    def reset(self):
        self.decoder.reset()

    def __call__(self, observation):
        return self.decoder.decode(observation, [self.alternate_share])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenarios", nargs="+", default=[
        "scenarios/v2_splits/train/train_007_burst.json",
        "scenarios/v2_splits/train/train_009_overload.json",
        "scenarios/v2_splits/val/val_002_burst.json",
        "scenarios/v2_splits/val/val_004_overload.json",
    ])
    p.add_argument("--output", default="runs/v7_direct_control_headroom")
    p.add_argument("--alternate-shares", nargs="+", type=float, default=[0.20, 0.35, 0.50, 0.75],
                   help="fraction of Realtime UDP packets sent on the alternate path")
    p.add_argument("--realtime-splits", nargs="+", type=float,
                   help="deprecated: primary-path shares, retained for old command lines")
    args = p.parse_args()
    root = Path(args.output)
    rows = []
    for source in args.scenarios:
        sid = Path(source).stem
        scenario = json.loads(Path(source).read_text())
        policies = [("qos_current", "qos_current", None)]
        alternate_shares = ([1.0-v for v in args.realtime_splits]
                            if args.realtime_splits is not None else args.alternate_shares)
        for alt_share in alternate_shares:
            if not 0.0 <= alt_share <= 1.0:
                raise ValueError("Realtime alternate shares must be in [0,1]")
            split_name = f"direct_rt_alt_{round(alt_share*100):02d}"
            policy = FixedRealtimeSplitPolicy(alt_share)
            policies.append((split_name, policy, alt_share))
        scenario_results = {}
        for label, policy, alt_share in policies:
            out = root / sid / label
            if out.exists() and any(out.iterdir()):
                raise FileExistsError(f"Refusing to overwrite run directory: {out}")
            result = run(scenario, out, policy=policy, telemetry_v2=True)
            classes = result["qos"]["classes"]
            delays = [pkt["delay_s"]*1000 for pkt in result["udp_packets"]
                      if pkt["status"] == "delivered" and pkt["delay_s"] is not None]
            counts = {}
            for name in ("CONTROL", "REALTIME", "BULK"):
                c = classes[name]
                counts[name.lower()] = {key: c[key] for key in ("generated", "delivered", "dropped", "on_time_count", "late_count")}
            realtime_ids = {f["flow_id"] for f in result["flows"] if f["flow_type"] == "REALTIME"}
            realtime_packets = [p for p in result["udp_packets"] if p["flow_id"] in realtime_ids]
            variant_counts = {str(v): sum(p.get("route_variant") == v for p in realtime_packets)
                              for v in (0, 1)}
            row = {
                "scenario": sid, "policy": label,
                "control_on_time_pct": classes["CONTROL"]["deadline_success_rate_pct"],
                "realtime_on_time_pct": classes["REALTIME"]["deadline_success_rate_pct"],
                "pdr_pct": 100*sum(c["delivered"] for c in classes.values())/max(sum(c["generated"] for c in classes.values()), 1),
                "bulk_kbps": classes["BULK"]["goodput_bps"]/1000,
                "mean_latency_ms": sum(delays)/len(delays) if delays else None,
                "p95_latency_ms": percentile(delays, .95),
                "route_churn": sum(f["route_changes"] for f in result["flows"]),
                "counts": counts, "realtime_route_variant_packets": variant_counts,
                "alternate_share_requested": alt_share,
                "scheduler_update_command_sent": bool(getattr(policy, "scheduler_weights", None) is not None),
                "scheduler": scenario.get("qos", {}).get("scheduler"),
                "counts": counts, "result": str(out/"results.json"),
            }
            rows.append(row)
            scenario_results[label] = result
            print(json.dumps(row), flush=True)
        if "direct_rt_alt_00" in scenario_results:
            baseline = scenario_results["qos_current"]
            zero = scenario_results["direct_rt_alt_00"]
            for cls in ("CONTROL", "REALTIME", "BULK"):
                for key in ("generated", "delivered", "dropped", "on_time_count", "late_count", "goodput_bps"):
                    if baseline["qos"]["classes"][cls][key] != zero["qos"]["classes"][cls][key]:
                        raise AssertionError(f"0% alternate split failed QoS Current parity: {cls}.{key}")
            baseline_packets = [(p["flow_id"], p["status"], p["path"]) for p in baseline["udp_packets"]]
            zero_packets = [(p["flow_id"], p["status"], p["path"]) for p in zero["udp_packets"]]
            if baseline_packets != zero_packets:
                raise AssertionError("0% alternate split failed packet-path parity with QoS Current")
    scope = "training_only" if all("/train/" in str(s).replace("\\", "/") for s in args.scenarios) else "explicit_scenario_list"
    output = {"split": scope, "test_split_used": False, "results": rows}
    (root/"benchmark.json").write_text(json.dumps(output, indent=2)+"\n")


if __name__ == "__main__":
    main()
