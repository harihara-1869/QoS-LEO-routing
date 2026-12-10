"""Targeted validation sweep of fixed DRR service shares (no workload changes)."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

from experiments.final_study import write_json
from packet_backend.results import percentile
from experiments.run import run


VARIANTS = {
    "hybrid_baseline": None,
    "packet_edf_drr": "packet_edf_drr",
    "drr_4_2_1": (4, 2, 1),
    "drr_2_4_1": (2, 4, 1),
    "drr_1_4_1": (1, 4, 1),
    "drr_1_2_1": (1, 2, 1),
}
RESULTS_ROOT = Path("runs/final_evaluation/simulations/val")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+", default=["val_002", "val_004"])
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--output", default="runs/v7_scheduler_sweep")
    args = parser.parse_args()
    root = Path(args.output)
    rows = []
    for scenario_id in args.scenarios:
        source = RESULTS_ROOT / scenario_id / "qos_current" / "prepared.json"
        scenario = deepcopy(json.loads(source.read_text())["source_scenario"])
        for variant in args.variants:
            weights = VARIANTS[variant]
            config = deepcopy(scenario)
            if weights == "packet_edf_drr":
                config["qos"]["scheduler"] = weights
            elif weights is not None:
                config["qos"]["scheduler"] = "drr"
                config["qos"]["weights"] = dict(zip(("CONTROL", "REALTIME", "BULK"), weights))
            out = root / scenario_id / variant
            if out.exists() and any(out.iterdir()):
                raise FileExistsError(f"Refusing to overwrite existing run: {out}")
            result = run(config, out, policy="qos_current")
            qos = result["qos"]
            flows = [f for f in result["flows"] if f["protocol"] == "udp"]
            generated = sum(f["generated"] for f in flows)
            delivered = sum(f["delivered"] for f in flows)
            row = {
                "scenario_id": scenario_id,
                "family": config.get("name", scenario_id),
                "variant": variant,
                "scheduler": config["qos"]["scheduler"],
                "weights": config["qos"].get("weights"),
                "control_on_time_pct": qos["classes"]["CONTROL"]["deadline_success_rate_pct"],
                "realtime_on_time_pct": qos["classes"]["REALTIME"]["deadline_success_rate_pct"],
                "pdr_pct": 100 * delivered / max(generated, 1),
                "bulk_kbps": qos["classes"]["BULK"]["goodput_bps"] / 1000,
                "latency_ms_mean": 1000 * sum(p["delay_s"] for p in result["udp_packets"]
                                               if p["status"] == "delivered") / max(delivered, 1),
                "latency_ms_p95": 1000 * percentile([p["delay_s"] for p in result["udp_packets"]
                                                     if p["status"] == "delivered"], .95),
                "route_churn": sum(f["route_changes"] for f in flows),
                "class_counts": {
                    cls.lower(): {key: sum(f.get(key, 0) for f in flows if f["flow_type"] == cls)
                                  for key in ("generated", "delivered", "dropped")}
                    for cls in ("CONTROL", "REALTIME", "BULK")
                },
                "source": str(out / "results.json"),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    write_json(root / "benchmark.json", {"split": "validation_targeted", "test_split_used": False,
                                          "variants": args.variants, "scenarios": rows})


if __name__ == "__main__":
    main()
