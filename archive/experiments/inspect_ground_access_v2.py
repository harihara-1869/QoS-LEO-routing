"""Inspect one validation overload run's symbolic predictions vs packet outcomes."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from experiments.benchmark_symbolic_v2 import scenarios
from packet_backend.build import build_engine
from packet_backend.controller import execute
from packet_backend.learning.ground_access_v2 import GroundAccessRoutingDecoder
from packet_backend.results import percentile, summarize
from packet_backend.scenario import prepare


def main():
    split, entry, scenario = next(row for row in scenarios() if row[0] == "val" and row[1]["family"] == "overload")
    with TemporaryDirectory(prefix="inspect-ground-access-") as td:
        out = Path(td)
        plan = prepare(scenario, out, class_routing=True, telemetry_v2=True)
        policy = GroundAccessRoutingDecoder()
        observed = []
        def observer(state):
            observed.append({"time_s": state["time_s"], "routes": state["routes"],
                             "class_routes": state["class_routes"],
                             "predictions": policy.last_diagnostics.get("flows", [])})
        execute(build_engine(), plan, out, policy, observer=observer, record=False)
        result = summarize(plan, out, {"observations": observed})
        flows = {f["id"]: f for f in plan["flows"] if f["protocol"] == "udp"}
        report = {"scenario": entry["id"], "seed": entry["seed"], "classes": {},
                  "realtime_predictions": [], "route_snapshots": []}
        for c, name in enumerate(("CONTROL", "REALTIME", "BULK")):
            packets = [p for p in result["udp_packets"] if flows[p["flow_id"]]["class_id"] == c and p["delay_s"] is not None]
            report["classes"][name] = {"delivered": len(packets),
                "mean_delay_ms": mean([p["delay_s"]*1000 for p in packets]) if packets else None,
                "p95_delay_ms": percentile([p["delay_s"]*1000 for p in packets], .95),
                "mean_hops": mean([len(p["path"])-1 for p in packets]) if packets else None}
        rt_flows = [f for f in flows.values() if f["class_id"] == 1]
        rt_ids = {f["id"] for f in rt_flows}
        for state in observed:
            for prediction in state["predictions"]:
                if prediction["flow_id"] in rt_ids:
                    report["realtime_predictions"].append({"time_s": state["time_s"], **prediction})
            paths = []
            routes = {(c, s, d): n for c, s, d, n in state["class_routes"]}
            for flow in rt_flows:
                path, node, seen = [flow["src"]], flow["src"], set()
                while node != flow["dst"] and node not in seen:
                    seen.add(node)
                    node = routes.get((1, node, flow["dst"]))
                    if node is None:
                        break
                    path.append(node)
                paths.append(path)
            report["route_snapshots"].append({"time_s": state["time_s"], "realtime_paths": paths})
        target = Path("runs/compact_access_v2/decoder_benchmark/diagnostics/val_overload_path_diagnostics.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2))
        print(target)
        print(json.dumps(report["classes"], indent=2))
        print("RT prediction mean ms", mean([p["predicted_delay_s"]*1000 for p in report["realtime_predictions"]]))


if __name__ == "__main__":
    main()
