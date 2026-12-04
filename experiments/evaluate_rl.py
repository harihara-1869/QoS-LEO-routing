"""Multi-seed, multi-policy evaluation with paired bootstrap 95% confidence intervals."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List
import numpy as np

from experiments.run import run


def paired_bootstrap_ci(values: List[float], n_boot: int = 1000, seed: int = 42) -> Dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "ci_low": None, "ci_high": None, "n": 0}
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 1:
        v = float(arr[0])
        return {"mean": v, "median": v, "ci_low": v, "ci_high": v, "n": 1}
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        means.append(float(np.mean(sample)))
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
        "n": len(arr),
    }


def extract_metrics(res: dict) -> Dict[str, float | None]:
    qos = res.get("qos", {}).get("classes", {})
    flows = res.get("flows", [])
    ctrl = qos.get("CONTROL", {})
    rt = qos.get("REALTIME", {})
    bulk = qos.get("BULK", {})

    def _ratio(c_dict):
        dl = c_dict.get("deadline", {})
        res_cnt = dl.get("resolved", 0)
        return (dl.get("on_time", 0) / res_cnt * 100.0) if res_cnt else None

    return {
        "delivered": float(sum(f.get("delivered", 0) for f in flows)),
        "dropped": float(sum(f.get("dropped", 0) for f in flows)),
        "route_churn": float(sum(f.get("route_changes", 0) for f in flows)),
        "ctrl_gen_pct": (ctrl["on_time_count"] / ctrl["udp_generated"] * 100.0) if ctrl.get("udp_generated") else None,
        "ctrl_res_pct": _ratio(ctrl),
        "rt_gen_pct": (rt["on_time_count"] / rt["udp_generated"] * 100.0) if rt.get("udp_generated") else None,
        "rt_res_pct": _ratio(rt),
        "bulk_kbps": float(bulk.get("goodput_bps", 0.0)) / 1000.0,
        "bulk_jain": res.get("qos", {}).get("bulk_jain_active_goodput"),
    }


def evaluate_policies(
    policies: List[str],
    scenarios: List[dict],
    seeds: List[int],
    output_dir: Path,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = []
    summary = {}

    for p in policies:
        p_label = p.replace(":", "_").replace("/", "_")
        per_metric: Dict[str, List[float]] = {
            "delivered": [], "dropped": [], "route_churn": [],
            "ctrl_gen_pct": [], "rt_gen_pct": [], "bulk_kbps": [],
        }
        for s_idx, base_sc in enumerate(scenarios):
            for seed in seeds:
                sc = json.loads(json.dumps(base_sc))
                sc["seed"] = seed
                run_dir = output_dir / p_label / f"sc{s_idx}_seed{seed}"
                res = run(sc, run_dir, policy=p)
                m = extract_metrics(res)
                raw_rows.append({"policy": p, "scenario_idx": s_idx, "seed": seed, **m})
                for k in per_metric:
                    if m[k] is not None:
                        per_metric[k].append(float(m[k]))

        summary[p] = {k: paired_bootstrap_ci(vals) for k, vals in per_metric.items()}

    (output_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    if raw_rows:
        with (output_dir / "eval_raw.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
            writer.writeheader()
            writer.writerows(raw_rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate policies across scenarios/seeds with bootstrap CIs")
    parser.add_argument("--policies", nargs="+", required=True)
    parser.add_argument("--scenario", type=Path, default=Path("scenarios/phase5/normal.json"))
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 11, 13])
    parser.add_argument("--output", type=Path, default=Path("runs/v2_eval"))
    args = parser.parse_args()

    if args.manifest is not None:
        m = json.loads(args.manifest.read_text())
        scenarios = [json.loads(Path(e["path"]).read_text()) for e in m["splits"][args.split]]
        seeds = [scenarios[0]["seed"]] if len(scenarios) > 1 else args.seeds
    else:
        scenarios = [json.loads(args.scenario.read_text())]
        seeds = args.seeds

    summary = evaluate_policies(args.policies, scenarios, seeds, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
