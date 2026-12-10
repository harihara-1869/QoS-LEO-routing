"""Run the route-only V2 experiment on the committed train and validation workloads."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.final_study import MANIFEST, read_json, write_json, outcome_metrics, terminal_counts
from packet_backend.build import ROOT, build_engine
from packet_backend.controller import execute, resolve_policy, selected_checkpoint
from packet_backend.learning.registry import compute_file_hash
from packet_backend.results import summarize
from packet_backend.scenario import prepare

BASELINES = ("predictive", "qos_current", "linear_q", "ns_crpo")
EXPERIMENT = "deadline_residual_v2"
OUTPUT = Path("runs/symbolic_v2")
V1 = Path("runs/final_evaluation")


def scenarios():
    manifest = read_json(MANIFEST)["splits"]
    for split in ("train", "val"):
        for entry in manifest[split]:
            scenario = read_json(ROOT / entry["path"])
            assert scenario["seed"] == entry["seed"]
            assert hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest() == entry["sha256"]
            assert scenario["qos"]["scheduler"] == "hybrid_edf_drr"
            for name, target in (("CONTROL", .075), ("REALTIME", .100)):
                assert scenario["qos"]["targets"][name]["deadline_s"] == target
            yield split, entry, scenario


def run_case(task):
    binary, output, split, entry, scenario, policy, checkpoint, identity = task
    path = output / f"{entry['id']}_{policy}.json"
    if path.exists():
        saved = read_json(path)
        if saved.get("identity") == identity and saved.get("status") == "complete" and "class_packet_counts" in saved:
            return saved
    row = dict(split=split, id=entry["id"], family=entry["family"], seed=entry["seed"],
               policy=policy, identity=identity)
    try:
        if split == "val" and policy in BASELINES:
            old = read_json(V1 / "simulations" / split / entry["id"] / policy / "benchmark.json")
            for key in ("scenario", "engine", "checkpoint"):
                if old["identity"][key] != identity[key]:
                    raise ValueError(f"Saved validation case differs in {key}")
            data = {"counts": old["counts"], "metrics": old["metrics"], "source": "V1 saved packet run"}
        else:
            with TemporaryDirectory(prefix="symbolic-v2-") as temporary:
                staging = Path(temporary)
                plan = prepare(scenario, staging, class_routing=True, telemetry_v2=True)
                if policy == EXPERIMENT:
                    from packet_backend.learning.deadline_decoder import DeadlineResidualDecoder
                    adapter = DeadlineResidualDecoder()
                else:
                    adapter = resolve_policy(f"{policy}:{checkpoint}" if checkpoint else policy, plan, staging)
                # Retain just route trees for churn. The engine writes the authoritative UDP traces.
                observed = []
                def observe(state):
                    observed.append({k:state[k] for k in ("time_s", "routes", "class_routes")})
                executed = execute(binary, plan, staging, adapter, observer=observe, record=False)
                counts = terminal_counts(executed["terminal"]["flow_telemetry"], plan["duration_s"])
                result = summarize(plan, staging, {"observations": observed})
                flow_classes = {flow["id"]: flow["class_id"] for flow in plan["flows"] if flow["protocol"] == "udp"}
                class_packet_counts = {}
                for packet in result["udp_packets"]:
                    class_name = {0: "control", 1: "realtime", 2: "bulk"}[flow_classes[packet["flow_id"]]]
                    bucket = class_packet_counts.setdefault(class_name, {"generated": 0, "delivered": 0, "dropped": 0, "in_flight": 0})
                    bucket["generated"] += 1
                    bucket[packet["status"]] += 1
                delays = sorted(p["delay_s"] * 1000 for p in result["udp_packets"] if p["delay_s"] is not None)
                from packet_backend.results import percentile
                metrics = {**outcome_metrics(counts),
                           "latency_ms_mean": sum(delays)/len(delays) if delays else None,
                           "latency_ms_p95": percentile(delays, .95),
                           "route_churn": sum(f["route_changes"] for f in result["flows"])}
                data = {"counts": counts, "class_packet_counts": class_packet_counts,
                        "metrics": metrics, "source": "fresh LEO6 packet run"}
        row.update(status="complete", **data)
    except Exception as exc:
        row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    write_json(path, row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baselines", "decoder", "all"), default="all")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    binary = build_engine()
    engine = compute_file_hash(binary)
    args.output.mkdir(parents=True, exist_ok=True)
    policies = BASELINES if args.mode == "baselines" else (EXPERIMENT,) if args.mode == "decoder" else (*BASELINES, EXPERIMENT)
    selected = {p: selected_checkpoint(p) for p in ("linear_q", "ns_crpo")}
    tasks = []
    for split, entry, scenario in scenarios():
        for policy in policies:
            checkpoint = selected.get(policy)
            identity = dict(engine=engine, scenario=entry["sha256"], checkpoint=compute_file_hash(checkpoint) if checkpoint else None)
            if policy == EXPERIMENT:
                identity["decoder"] = compute_file_hash(ROOT / "packet_backend/learning/deadline_decoder.py")
            tasks.append((binary, args.output, split, entry, scenario, policy, checkpoint, identity))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run_case, task) for task in tasks]):
            row = future.result()
            print(row["id"], row["policy"], row["status"], row.get("error", ""), flush=True)
            rows.append(row)
    return int(any(row["status"] != "complete" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())

