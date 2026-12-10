"""Matched training-scenario headroom tests for direct Realtime split extensions.

This is a non-learning ablation: it measures finer global split ratios,
per-flow allocation, and a second loop-free alternate-path candidate before
adding any of those choices to the Double-DQN action space.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.run import run
from packet_backend.learning.realtime_split import RealtimeSplitDecoder


class ExtensionProbePolicy:
    name = "realtime_split_extension_probe"
    scheduler_weights = None

    def __init__(self, *, share: float = 0.0, per_flow: str | None = None,
                 bottleneck: str = "access", realtime_flow_ids=()):
        self.share = float(share)
        self.per_flow = per_flow
        self.realtime_flow_ids = tuple(sorted(int(fid) for fid in realtime_flow_ids))
        self.decoder = RealtimeSplitDecoder(max_alternate_share=.75,
                                             alternate_bottleneck=bottleneck)
        self.flow_splits = None
        self.last_diagnostics = {}

    def reset(self):
        self.decoder.reset()

    @staticmethod
    def _path_cost(path, obs):
        links = {frozenset((int(e["a"]), int(e["b"]))): e for e in obs["links"]}
        queues = {(int(q["link_id"]), int(q["direction"])): q for q in obs["queues"]}
        cost = 0.0
        for u, v in zip(path[:-1], path[1:]):
            edge = links[frozenset((int(u), int(v)))]
            direction = 0 if (int(edge["a"]), int(edge["b"])) == (int(u), int(v)) else 1
            row = queues.get((int(edge["id"]), direction), {})
            capacity = max(float(edge["capacity_bps"]), 1.0)
            queued = float(row.get("bytes", 0.0))
            cost += float(edge.get("applied_delay_s", edge["delay_s"])) + 8.0*queued/capacity
        return cost

    def __call__(self, obs):
        routes = self.decoder.decode(obs, [self.share])
        self.flow_splits = self.decoder.flow_splits
        if self.flow_splits is not None and self.per_flow:
            active = sorted((f for f in obs.get("active_flows", [])
                             if f.get("protocol") == "udp" and int(f.get("class_id", -1)) == 1),
                            key=lambda f: int(f["id"]))
            selected = {}
            for position, flow in enumerate(active):
                fid = int(flow["id"])
                if fid not in self.flow_splits:
                    continue
                primary_share = 1.0
                if self.per_flow == "alternating_0_50":
                    alternate = .50 if position % 2 == 0 else 0.0
                elif self.per_flow == "delay_gated_0_50":
                    primary, alternate_path, _, alt_tree = self.decoder.candidate_paths(obs, routes, flow)
                    if alt_tree is None or not alternate_path:
                        alternate = 0.0
                    else:
                        alternate = (.50 if self._path_cost(alternate_path, obs) <
                                     self._path_cost(primary, obs) else 0.0)
                elif self.per_flow.startswith("mask:"):
                    mask = int(self.per_flow.split(":", 1)[1])
                    rank = self.realtime_flow_ids.index(fid)
                    alternate = .50 if (mask >> rank) & 1 else 0.0
                else:
                    raise ValueError(self.per_flow)
                self.flow_splits[fid] = primary_share-alternate
                selected[fid] = alternate
            self.last_diagnostics = {"per_flow_alternate_shares": selected,
                                     "scheduler_update_command_sent": False}
        else:
            self.last_diagnostics = {"uniform_alternate_share": self.share,
                                     "scheduler_update_command_sent": False}
        return routes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+", default=[
        "scenarios/v2_splits/train/train_007_burst.json",
        "scenarios/v2_splits/train/train_009_overload.json"])
    parser.add_argument("--output", default="runs/realtime_split_headroom/targeted_extensions_initial")
    parser.add_argument("--fixed-shares", nargs="+", type=float,
                        default=[0.0, .10, .20, .30, .40, .50])
    parser.add_argument("--only-fixed", action="store_true",
                        help="run uniform shares only (for a compact second-stage sweep)")
    parser.add_argument("--flow-mask-sweep", action="store_true",
                        help="test each fixed 0/50% assignment across Realtime flows")
    args = parser.parse_args()
    root = Path(args.output)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite benchmark output: {root}")
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for scenario_file in args.scenarios:
        scenario = json.loads(Path(scenario_file).read_text(encoding="utf-8"))
        sid = Path(scenario_file).stem
        realtime_flow_ids = [int(f["flow_id"]) for f in scenario["flows"]
                             if f["flow_type"] == "REALTIME"]
        if args.flow_mask_sweep:
            variants = [(f"per_flow_mask_{mask:02d}", .50, f"mask:{mask}", "access")
                        for mask in range(1, (1 << len(realtime_flow_ids))-1)]
        else:
            variants = [("qos_current", None, None, "access")]
            variants += [(f"uniform_{round(x*100):02d}_access", x, None, "access")
                         for x in args.fixed_shares]
            if not args.only_fixed:
                variants += [("uniform_50_pressure_path", .50, None, "pressure"),
                             ("per_flow_alternating_0_50", .50, "alternating_0_50", "access"),
                             ("per_flow_delay_gated_0_50", .50, "delay_gated_0_50", "access")]
        for label, share, per_flow, bottleneck in variants:
            out = root / sid / label
            if label == "qos_current":
                policy = "qos_current"
            else:
                policy = ExtensionProbePolicy(share=share, per_flow=per_flow,
                                               bottleneck=bottleneck,
                                               realtime_flow_ids=realtime_flow_ids)
            result = run(scenario, out, policy=policy, telemetry_v2=True)
            classes = result["qos"]["classes"]
            counts = {cls.lower(): {k: classes[cls][k] for k in
                       ("generated", "delivered", "dropped", "on_time_count", "late_count")}
                      for cls in ("CONTROL", "REALTIME", "BULK")}
            generated = sum(x["generated"] for x in counts.values())
            delivered = sum(x["delivered"] for x in counts.values())
            rt = classes["REALTIME"]
            bulk = classes["BULK"]
            row = {"scenario_id": sid, "policy": label, "alternate_share": share,
                   "per_flow_rule": per_flow, "alternate_bottleneck": bottleneck,
                   "control_on_time_pct": classes["CONTROL"]["deadline_success_rate_pct"],
                   "realtime_on_time_pct": rt["deadline_success_rate_pct"],
                   "realtime_pdr_pct": 100*counts["realtime"]["delivered"]/
                                      max(counts["realtime"]["generated"], 1),
                   "pdr_pct": 100*delivered/max(generated, 1),
                   "bulk_kbps": bulk["goodput_bps"]/1000,
                   "counts": counts,
                   "scheduler": scenario.get("qos", {}).get("scheduler"),
                   "scheduler_update_command_sent": False,
                   "run_dir": str(out)}
            rows.append(row)
            print(json.dumps(row), flush=True)
    payload = {"split": "training_only", "test_split_used": False,
               "validation_gradients": False, "results": rows}
    (root/"benchmark.json").write_text(json.dumps(payload, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
