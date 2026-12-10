"""Evaluate the one-action Realtime split controller on a manifest split."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from statistics import mean

from experiments.final_study import split_scenarios, write_json
from experiments.run import run
from packet_backend.learning.realtime_split import RealtimeSplitRLPolicy
from packet_backend.prediction import settings as prediction_settings
from packet_backend.results import percentile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", default="scenarios/v2_splits/manifest.json")
    p.add_argument("--split", choices=("train","val"), default="val")
    p.add_argument("--output", required=True)
    args=p.parse_args()
    root=Path(args.output); rows=[]
    for entry,scenario in split_scenarios(args.manifest,args.split):
        out=root/entry["id"]
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"Refusing to overwrite evaluation: {out}")
        policy=RealtimeSplitRLPolicy(args.checkpoint,
                                     prediction_settings(scenario.get("prediction")))
        result=run(scenario,out,policy=policy,telemetry_v2=True)
        classes=result["qos"]["classes"]
        delays=[p["delay_s"]*1000 for p in result["udp_packets"]
                if p["status"]=="delivered" and p["delay_s"] is not None]
        realtime_ids={f["flow_id"] for f in result["flows"] if f["flow_type"]=="REALTIME"}
        realtime_packets=[p for p in result["udp_packets"] if p["flow_id"] in realtime_ids]
        variants={str(v):sum(p.get("route_variant")==v for p in realtime_packets)
                  for v in (0,1)}
        action_rows=[x.get("prediction",{}) for x in json.loads((out/"control.json").read_text())
                     if x.get("prediction")]
        applied=[x.get("applied_realtime_alternate_share") for x in action_rows
                 if x.get("applied_realtime_alternate_share") is not None]
        generated=sum(c["generated"] for c in classes.values())
        delivered=sum(c["delivered"] for c in classes.values())
        counts={name.lower():{k:classes[name][k] for k in
                 ("generated","delivered","dropped","on_time_count","late_count")}
                for name in ("CONTROL","REALTIME","BULK")}
        timing=json.loads((out/"routing_timing.json").read_text())
        row={
            "scenario_id":entry["id"],"family":entry["family"],"seed":entry["seed"],
            "control_on_time_pct":classes["CONTROL"]["deadline_success_rate_pct"],
            "realtime_on_time_pct":classes["REALTIME"]["deadline_success_rate_pct"],
            "pdr_pct":100*delivered/max(generated,1),
            "bulk_kbps":classes["BULK"]["goodput_bps"]/1000,
            "mean_latency_ms":mean(delays) if delays else None,
            "p95_latency_ms":percentile(delays,.95),"p99_latency_ms":percentile(delays,.99),
            "route_churn":sum(f["route_changes"] for f in result["flows"]),
            "counts":counts,"realtime_route_variant_packets":variants,
            "observed_realtime_alternate_share":variants["1"]/max(sum(variants.values()),1),
            "mean_applied_neural_alternate_share":mean(applied) if applied else 0.0,
            "scheduler_update_command_sent":False,
            "scheduler":scenario.get("qos",{}).get("scheduler"),
            "mean_decision_ms":1000*mean(x["decision_seconds"] for x in timing),
            "mean_inference_ms":1000*mean(x["inference_seconds"] or 0 for x in timing),
            "parameter_count":result["checkpoint"]["parameter_count"],
            "result":str(out/"results.json")}
        rows.append(row); print(json.dumps(row),flush=True)
    classes_totals={c:{k:sum(r["counts"][c][k] for r in rows) for k in
                    ("generated","delivered","dropped","on_time_count","late_count")}
                    for c in ("control","realtime","bulk")}
    total_gen=sum(v["generated"] for v in classes_totals.values())
    total_del=sum(v["delivered"] for v in classes_totals.values())
    aggregate={
        "control_on_time_pct":100*classes_totals["control"]["on_time_count"]/max(classes_totals["control"]["generated"],1),
        "realtime_on_time_pct":100*classes_totals["realtime"]["on_time_count"]/max(classes_totals["realtime"]["generated"],1),
        "pdr_pct":100*total_del/max(total_gen,1),
        "bulk_kbps_macro":mean(r["bulk_kbps"] for r in rows),
        "class_counts":classes_totals}
    write_json(root/"evaluation.json",{
        "split":args.split,"checkpoint":str(args.checkpoint),"test_split_used":False,
        "scenario_results":rows,"aggregate":aggregate})


if __name__=="__main__": main()
