"""Select a frozen V7 checkpoint using only the five validation scenarios."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from statistics import mean

from experiments.final_study import split_scenarios, write_json
from experiments.run import run


def evaluate(checkpoint: Path, manifest: str, split: str, output: Path):
    scenarios, rows = list(split_scenarios(manifest, split)), []
    for entry, scenario in scenarios:
        out = output/entry["id"]
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"Refusing to overwrite evaluation directory: {out}")
        result = run(scenario, out, policy=f"direct_control_rl:{checkpoint}")
        classes = result["qos"]["classes"]
        generated = sum(c["generated"] for c in classes.values())
        delivered = sum(c["delivered"] for c in classes.values())
        rows.append({
            "scenario_id": entry["id"], "family": entry["family"], "seed": entry["seed"],
            "control_on_time_pct": classes["CONTROL"]["deadline_success_rate_pct"],
            "realtime_on_time_pct": classes["REALTIME"]["deadline_success_rate_pct"],
            "pdr_pct": 100*delivered/max(generated, 1),
            "bulk_kbps": classes["BULK"]["goodput_bps"]/1000,
            "counts": {name.lower(): {k: classes[name][k] for k in
                       ("generated", "delivered", "dropped", "on_time_count", "late_count")}
                       for name in ("CONTROL", "REALTIME", "BULK")},
            "result": str(out/"results.json"),
        })
    ctrl_gen = sum(r["counts"]["control"]["generated"] for r in rows)
    rt_gen = sum(r["counts"]["realtime"]["generated"] for r in rows)
    control = 100*sum(r["counts"]["control"]["on_time_count"] for r in rows)/max(ctrl_gen, 1)
    realtime = 100*sum(r["counts"]["realtime"]["on_time_count"] for r in rows)/max(rt_gen, 1)
    pdr_generated = sum(sum(c["generated"] for c in r["counts"].values()) for r in rows)
    pdr_delivered = sum(sum(c["delivered"] for c in r["counts"].values()) for r in rows)
    pdr = 100*pdr_delivered/max(pdr_generated, 1)
    bulk = mean(r["bulk_kbps"] for r in rows)
    # QoS-compliance-weighted validation score. Bulk contributes at most 5% to
    # checkpoint choice so a throughput gain cannot mask deadline loss.
    score = .45*control + .45*realtime + .05*pdr + .05*min(100*bulk/5500, 150)
    return {"checkpoint": str(checkpoint), "split": split, "test_split_used": False,
            "scenario_results": rows,
            "aggregate": {"control_on_time_pct": control, "realtime_on_time_pct": realtime,
                          "pdr_pct": pdr, "bulk_kbps_macro": bulk,
                          "validation_selection_score": score}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", default="runs/v7_direct_access_ppo_seed50")
    parser.add_argument("--manifest", default="scenarios/v2_splits/manifest.json")
    parser.add_argument("--output", default="runs/v7_direct_access_ppo_seed50/validation_selection")
    args = parser.parse_args()
    source, output = Path(args.checkpoint_dir), Path(args.output)
    checkpoints = sorted(source.glob("checkpoint_step_*.pt"))
    final = source/"model.pt"
    if final.is_file() and all(p.resolve() != final.resolve() for p in checkpoints):
        checkpoints.append(final)
    if not checkpoints:
        raise FileNotFoundError(f"No completed V7 checkpoints found in {source}")
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for checkpoint in checkpoints:
        if checkpoint.name == "model.pt" and any(p.name.endswith("005000.pt") for p in checkpoints):
            continue  # step-5,000 snapshot and final file are identical
        report = evaluate(checkpoint, args.manifest, "val", output/checkpoint.stem)
        write_json(output/checkpoint.stem/"evaluation.json", report)
        reports.append(report)
        print(json.dumps({"checkpoint": checkpoint.name, **report["aggregate"]}), flush=True)
    selected = max(reports, key=lambda r: r["aggregate"]["validation_selection_score"])
    selected_path = Path(selected["checkpoint"])
    copy_path = output/"best_validation.pt"
    if copy_path.exists():
        raise FileExistsError(f"Refusing to overwrite selected checkpoint: {copy_path}")
    shutil.copy2(selected_path, copy_path)
    report = {"split": "validation_only", "confirmation_set_used": False,
              "selected_checkpoint": str(copy_path), "source_checkpoint": str(selected_path),
              "selection_metric": "0.45*Control + 0.45*Realtime + 0.05*PDR + 0.05*min(Bulk/5500, 1.5)",
              "candidates": reports, "selected": selected}
    write_json(output/"selection.json", report)
    print(json.dumps({"selected_checkpoint": str(copy_path),
                      "selected_aggregate": selected["aggregate"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
