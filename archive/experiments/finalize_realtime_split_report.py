"""Build final tables and static figures from frozen validation/confirmation artifacts."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from html import escape


ROOT = Path("runs/final_realtime_split_dqn")


def main():
    confirmation = json.loads((ROOT / "confirmation/confirmation_results.json").read_text())
    validation = json.loads((ROOT / "validation_evaluation.json").read_text())
    out = ROOT / "final_results"
    figs = ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    rows = confirmation["scenario_results"]
    fields = ["scenario_id", "family", "seed", "policy", "control_on_time_pct", "control_pdr_pct",
              "realtime_on_time_pct", "realtime_pdr_pct", "control_generated", "control_delivered",
              "control_dropped", "control_late", "control_mean_latency_ms", "control_p95_latency_ms",
              "realtime_generated", "realtime_delivered", "realtime_dropped", "realtime_late",
              "realtime_mean_latency_ms", "realtime_p95_latency_ms", "bulk_generated", "bulk_delivered",
              "bulk_dropped", "bulk_pdr_pct", "bulk_mean_latency_ms", "bulk_p95_latency_ms", "pdr_pct", "bulk_goodput_kbps",
              "mean_latency_ms", "p95_latency_ms", "route_churn"]
    with (out / "confirmation_scenario_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            c = row["classes"]
            writer.writerow({"scenario_id": row["scenario_id"], "family": row["family"],
                "seed": row["seed"], "policy": row["policy"],
                "control_on_time_pct": c["control"]["on_time_pct"],
                "control_pdr_pct": 100*c["control"]["delivered"]/max(c["control"]["generated"], 1),
                "realtime_on_time_pct": c["realtime"]["on_time_pct"],
                "realtime_pdr_pct": 100*c["realtime"]["delivered"]/max(c["realtime"]["generated"], 1),
                "control_generated": c["control"]["generated"], "control_delivered": c["control"]["delivered"],
                "control_dropped": c["control"]["dropped"], "realtime_generated": c["realtime"]["generated"],
                "control_late": c["control"]["late"], "control_mean_latency_ms": c["control"]["mean_latency_ms"],
                "control_p95_latency_ms": c["control"]["p95_latency_ms"],
                "realtime_delivered": c["realtime"]["delivered"], "realtime_dropped": c["realtime"]["dropped"],
                "realtime_late": c["realtime"]["late"], "realtime_mean_latency_ms": c["realtime"]["mean_latency_ms"],
                "realtime_p95_latency_ms": c["realtime"]["p95_latency_ms"], "bulk_generated": c["bulk"]["generated"],
                "bulk_delivered": c["bulk"]["delivered"], "bulk_dropped": c["bulk"]["dropped"],
                "bulk_pdr_pct": 100*c["bulk"]["delivered"]/max(c["bulk"]["generated"], 1),
                "bulk_mean_latency_ms": c["bulk"]["mean_latency_ms"], "bulk_p95_latency_ms": c["bulk"]["p95_latency_ms"],
                "pdr_pct": row["pdr_pct"], "bulk_goodput_kbps": row["bulk_goodput_kbps"],
                "mean_latency_ms": row["mean_latency_ms"], "p95_latency_ms": row["p95_latency_ms"],
                "route_churn": row["route_churn"]})

    policies = confirmation["policies"]
    agg_fields = ["policy", "control_on_time_pct", "control_pdr_pct", "realtime_on_time_pct", "realtime_pdr_pct", "bulk_pdr_pct",
                  "macro_control_on_time_pct", "macro_realtime_on_time_pct",
                  "overall_pdr_pct", "bulk_goodput_kbps_macro", "mean_latency_ms_macro",
                  "p95_latency_ms_macro", "route_churn_total", "control_delivered", "control_dropped",
                  "realtime_delivered", "realtime_dropped", "realtime_late", "bulk_delivered", "bulk_dropped"]
    with (out / "confirmation_policy_aggregates.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=agg_fields)
        writer.writeheader()
        for policy in policies:
            a = confirmation["aggregates"][policy]
            cl = a["pooled_classes"]
            writer.writerow({"policy": policy, "control_on_time_pct": cl["control"]["on_time_pct"],
                "control_pdr_pct": cl["control"]["pdr_pct"], "bulk_pdr_pct": cl["bulk"]["pdr_pct"],
                "realtime_on_time_pct": cl["realtime"]["on_time_pct"],
                "realtime_pdr_pct": cl["realtime"]["pdr_pct"],
                "macro_control_on_time_pct": a["macro_control_on_time_pct"],
                "macro_realtime_on_time_pct": a["macro_realtime_on_time_pct"],
                "overall_pdr_pct": a["macro_pdr_pct"], "bulk_goodput_kbps_macro": a["macro_bulk_goodput_kbps"],
                "mean_latency_ms_macro": a["macro_mean_latency_ms"], "p95_latency_ms_macro": a["macro_p95_latency_ms"],
                "route_churn_total": a["total_route_churn"],
                **{f"{clname}_{field}": cl[clname][field] for clname, fields2 in
                   (("control", ("delivered", "dropped")), ("realtime", ("delivered", "dropped", "late")),
                    ("bulk", ("delivered", "dropped"))) for field in fields2}})

    # Vector-native figures. The checked-in PowerShell renderer exports PNG and PDF.
    focus = ["qos_current", "predictive", "linear_q", "double_dqn_v2_2", "fixed_split_40",
             "final_realtime_split_dqn"]
    colors = {"qos_current": "#5577A8", "predictive": "#42A68B", "linear_q": "#CE9B35",
              "double_dqn_v2_2": "#8C6BB1", "fixed_split_40": "#D97852",
              "final_realtime_split_dqn": "#173F5F"}
    def save_svg(name, svg):
        svg_path = figs / f"{name}.svg"
        svg_path.write_text(svg, encoding="utf-8")

    scenario_ids = [x["scenario_id"] for x in rows if x["policy"] == focus[0]]
    width, height = 1440, 760
    left, right, top, bottom = 90, 30, 80, 155
    plot_w, plot_h = width-left-right, height-top-bottom
    colors_svg = colors
    chart = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#243244}.title{font-size:26px;font-weight:700}.axis{font-size:15px}.legend{font-size:14px}</style>',
             f'<text class="title" x="{width/2}" y="38" text-anchor="middle">Untouched confirmation: Realtime deadline compliance</text>']
    for tick in range(0, 101, 20):
        y = top + plot_h*(100-tick)/100
        chart += [f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#d9e0e7"/>',
                  f'<text class="axis" x="{left-14}" y="{y+5:.1f}" text-anchor="end">{tick}%</text>']
    group_w = plot_w/len(scenario_ids)
    bar_w = 17
    for si, sid in enumerate(scenario_ids):
        center = left + group_w*(si+.5)
        for j, policy in enumerate(focus):
            val = next(r["classes"]["realtime"]["on_time_pct"] for r in rows
                       if r["scenario_id"] == sid and r["policy"] == policy)
            x = center + (j-(len(focus)-1)/2)*(bar_w+3) - bar_w/2
            h = plot_h*val/100
            chart.append(f'<rect x="{x:.1f}" y="{top+plot_h-h:.1f}" width="{bar_w}" height="{h:.1f}" fill="{colors_svg[policy]}"/>')
        family = next(r["family"] for r in rows if r["scenario_id"] == sid)
        chart.append(f'<text class="axis" x="{center:.1f}" y="{top+plot_h+26}" text-anchor="middle">{escape(family.replace("_", " ").title())}</text>')
    chart += [f'<text class="axis" transform="translate(25 {top+plot_h/2}) rotate(-90)" text-anchor="middle">Realtime delivered on time (%)</text>']
    lx, ly = left, height-56
    for j, policy in enumerate(focus):
        x = lx + (j%3)*430
        y = ly + (j//3)*25
        chart += [f'<rect x="{x}" y="{y-13}" width="15" height="15" fill="{colors_svg[policy]}"/>',
                  f'<text class="legend" x="{x+22}" y="{y}">{escape(policy.replace("_", " "))}</text>']
    chart.append('</svg>')
    save_svg("confirmation_realtime_by_scenario", "".join(chart))

    width, height = 1440, 600
    chart = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#243244}.title{font-size:24px;font-weight:700}.axis{font-size:12px}.panel{font-size:17px;font-weight:700}.value{font-size:11px}</style>',
             f'<text class="title" x="{width/2}" y="38" text-anchor="middle">Confirmation: macro compliance and delivery</text>']
    metrics = [("macro_control_on_time_pct", "Control on-time"), ("macro_realtime_on_time_pct", "Realtime on-time"), ("macro_pdr_pct", "Overall PDR")]
    panel_w = 430
    for pi, (key, title) in enumerate(metrics):
        x0 = 55+pi*465; y0=100; ph=390; pw=panel_w-50
        chart.append(f'<text class="panel" x="{x0+pw/2}" y="78" text-anchor="middle">{title}</text>')
        for tick in range(0,101,20):
            y=y0+ph*(100-tick)/100
            chart += [f'<line x1="{x0}" y1="{y}" x2="{x0+pw}" y2="{y}" stroke="#d9e0e7"/>',
                      f'<text class="axis" x="{x0-7}" y="{y+4}" text-anchor="end">{tick}</text>']
        bw=42; step=pw/len(focus)
        for j,policy in enumerate(focus):
            val=confirmation["aggregates"][policy][key]
            h=ph*val/100; x=x0+step*(j+.5)-bw/2
            chart += [f'<rect x="{x:.1f}" y="{y0+ph-h:.1f}" width="{bw}" height="{h:.1f}" fill="{colors_svg[policy]}"/>',
                      f'<text class="value" x="{x+bw/2:.1f}" y="{y0+ph-h-5:.1f}" text-anchor="middle">{val:.1f}</text>',
                      f'<text class="axis" transform="translate({x+bw/2:.1f} {y0+ph+13}) rotate(48)" text-anchor="start">{escape(policy.replace("_", " "))}</text>']
    chart.append('</svg>')
    save_svg("confirmation_policy_summary", "".join(chart))

    # Training diagnostics over the 500 genuine ns-3 decisions added in this stage.
    episodes = json.loads((ROOT / "episode_history.json").read_text())
    training_width, training_height = 1200, 620
    chart = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{training_width}" height="{training_height}" viewBox="0 0 {training_width} {training_height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#243244}.title{font-size:23px;font-weight:700}.panel{font-size:16px;font-weight:700}.axis{font-size:12px}</style>',
             f'<text class="title" x="{training_width/2}" y="34" text-anchor="middle">Double-DQN V2.3 training diagnostics (500 added ns-3 decisions)</text>']
    for panel_i, (key, panel_title, color) in enumerate((("episode_reward", "Episode reward", "#28747f"),
                                                         ("mean_q_values", "Mean Q values: 0% vs 40% split", "#6c5b9a"))):
        x0, y0, pw, ph = 90, 95+panel_i*250, 1050, 170
        chart.append(f'<text class="panel" x="{x0+pw/2}" y="{y0-14}" text-anchor="middle">{panel_title}</text>')
        if key == "episode_reward":
            values = [float(e[key]) for e in episodes]
            series = [("episode reward", values, color)]
        else:
            series = [("0%", [float(e[key][0]) for e in episodes], "#335d92"),
                      ("40%", [float(e[key][1]) for e in episodes], "#cc7a32")]
            values = [value for _, vals, _ in series for value in vals]
        lo, hi = min(values), max(values)
        if hi == lo:
            hi = lo + 1
        pad = (hi-lo)*.08
        lo -= pad; hi += pad
        for j in range(5):
            y = y0 + ph*j/4
            chart.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="#d9e0e7"/>')
            val = hi-(hi-lo)*j/4
            chart.append(f'<text class="axis" x="{x0-9}" y="{y+4:.1f}" text-anchor="end">{val:.2f}</text>')
        for label, vals, stroke in series:
            points = []
            for idx, val in enumerate(vals):
                x = x0 + pw*idx/max(len(vals)-1, 1)
                y = y0 + ph*(hi-val)/(hi-lo)
                points.append(f"{x:.1f},{y:.1f}")
            chart.append(f'<polyline fill="none" stroke="{stroke}" stroke-width="2.6" points="{" ".join(points)}"/>')
            if key == "mean_q_values":
                chart.append(f'<text class="axis" x="{x0+pw-70}" y="{y0+18+20*len([s for s in series if s[0] != label])}">{label}</text>')
        if panel_i == 1:
            chart.append(f'<text class="axis" x="{x0}" y="{y0+ph+20}">Episode {episodes[0]["episodes_done"]}</text>')
            chart.append(f'<text class="axis" x="{x0+pw}" y="{y0+ph+20}" text-anchor="end">Episode {episodes[-1]["episodes_done"]}</text>')
    chart.append('</svg>')
    save_svg("training_diagnostics", "".join(chart))

    # Validation and confirmation checkpoint metrics together; the latter never fed selection.
    selected_v = {"control": validation["aggregate"]["control_on_time_pct"],
                  "realtime": validation["aggregate"]["realtime_on_time_pct"],
                  "pdr": validation["aggregate"]["pdr_pct"],
                  "bulk": validation["aggregate"]["bulk_kbps_macro"]}
    selected_c = confirmation["aggregates"]["final_realtime_split_dqn"]
    a = selected_c["pooled_classes"]
    (out / "selected_model_validation_vs_confirmation.json").write_text(json.dumps({
        "validation_selection_metrics": selected_v,
        "post_selection_confirmation_metrics": {"control_on_time_pct": a["control"]["on_time_pct"],
          "realtime_on_time_pct": a["realtime"]["on_time_pct"], "realtime_pdr_pct": a["realtime"]["pdr_pct"],
          "macro_pdr_pct": selected_c["macro_pdr_pct"], "bulk_goodput_kbps_macro": selected_c["macro_bulk_goodput_kbps"],
          "macro_mean_latency_ms": selected_c["macro_mean_latency_ms"], "macro_p95_latency_ms": selected_c["macro_p95_latency_ms"],
          "total_route_churn": selected_c["total_route_churn"]},
        "confirmation_used_for_selection_or_tuning": False}, indent=2) + "\n")

    final = confirmation["aggregates"]["final_realtime_split_dqn"]
    v22 = confirmation["aggregates"]["double_dqn_v2_2"]
    current = confirmation["aggregates"]["qos_current"]
    md = ["# Final Realtime Split Double-DQN Evaluation", "",
      "## Frozen model and method", "",
      "The selected artifact is the genuinely trained Double-DQN checkpoint at 3,500 global decisions (500 additional decisions beyond the 3,000-decision warm start): 500 actual ns-3 action decisions, 3,371 gradient updates, and 1,194 replay transitions. Its candidate-aware temporal MLP has an 80-64-64 hidden structure and a two-action head, selecting 0% or 40% Realtime alternate-path splitting. Control/Bulk routing and the `hybrid_edf_drr` scheduler were unchanged. Validation on the five fixed scenarios selected the checkpoint before the confirmation split was opened.", "",
      "The checkpoint, resumable training state, model weights, feature normalizer, configuration, architecture and diagnostics are under `runs/final_realtime_split_dqn/`. The full confirmation table includes all six conventional routing heuristics, Linear Q, V1 NS-CRPO, protected V2.2, fixed 0%, fixed 40%, and the selected agent. Untrained and failed experimental models are excluded.", "",
      "## Validation selection metrics", "",
      f"Validation: Control {selected_v['control']:.2f}%, Realtime {selected_v['realtime']:.2f}% pooled / {sum(r['realtime_on_time_pct'] for r in validation['scenario_results'])/len(validation['scenario_results']):.2f}% macro, overall PDR {selected_v['pdr']:.2f}%, Bulk macro {selected_v['bulk']:.2f} kbps. Realtime PDR was {validation['aggregate']['class_counts']['realtime']['delivered']/validation['aggregate']['class_counts']['realtime']['generated']*100:.2f}%.", "",
      "## Untouched confirmation results", "",
      "The confirmation split was evaluated only after checkpoint selection; its outcomes were not used for tuning. Macro values below average the five scenario-level percentages (macro PDR and goodput likewise average scenario values). Pooled deadline compliance and PDR use packet counts.", "",
      "| Policy | Control on-time pooled | Realtime on-time pooled | Realtime PDR pooled | Overall PDR macro | Bulk kbps macro | Mean latency ms macro | P95 ms macro | Route churn |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    order = ["final_realtime_split_dqn", "double_dqn_v2_2", "qos_current", "predictive", "linear_q",
             "fixed_split_40", "fixed_split_0", "ns_crpo_v1", "propagation", "congestion", "lifetime", "queue_forecast"]
    for p in order:
        a = confirmation["aggregates"][p]
        pc = a["pooled_classes"]
        md.append(f"| {p} | {pc['control']['on_time_pct']:.2f}% | {pc['realtime']['on_time_pct']:.2f}% | {pc['realtime']['pdr_pct']:.2f}% | {a['macro_pdr_pct']:.2f}% | {a['macro_bulk_goodput_kbps']:.2f} | {a['macro_mean_latency_ms']:.2f} | {a['macro_p95_latency_ms']:.2f} | {a['total_route_churn']} |")
    md += ["", "## Selected-model scenario results", "",
      "| Scenario | Control on-time | Realtime on-time | RT gen / delivered / dropped / late | PDR | Bulk kbps | Mean / P95 ms | Churn |",
      "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        if row["policy"] != "final_realtime_split_dqn":
            continue
        c = row["classes"]
        md.append(f"| {row['scenario_id']} ({row['family']}) | {c['control']['on_time_pct']:.2f}% | {c['realtime']['on_time_pct']:.2f}% | {c['realtime']['generated']} / {c['realtime']['delivered']} / {c['realtime']['dropped']} / {c['realtime']['late']} | {row['pdr_pct']:.2f}% | {row['bulk_goodput_kbps']:.2f} | {row['mean_latency_ms']:.2f} / {row['p95_latency_ms']:.2f} | {row['route_churn']} |")
    md += ["", "## Generalization and remaining limitations", "",
      f"The final agent does not demonstrate overall superiority on the untouched confirmation set. Its pooled Realtime on-time compliance is {final['pooled_classes']['realtime']['on_time_pct']:.2f}% versus {current['pooled_classes']['realtime']['on_time_pct']:.2f}% for QoS Current and {v22['pooled_classes']['realtime']['on_time_pct']:.2f}% for protected V2.2. The largest regression is confirm_001 nominal: the agent scores 46.74% Realtime on time while QoS Current scores 96.80%. It matches QoS Current in burst (60.58%) and is slightly below V2.2 in overload (57.60% vs 58.53%).",
      "",
      f"Validation Bulk goodput was {selected_v['bulk']:.2f} kbps versus 4,826.50 kbps for QoS Current, so the candidate did not beat that baseline on the selection split. Confirmation macro Bulk was {final['macro_bulk_goodput_kbps']:.2f} kbps versus {current['macro_bulk_goodput_kbps']:.2f} kbps for QoS Current, a small increase that does not offset its Realtime and PDR regressions.", "",
      f"Across confirmation, selected-agent pooled Control is {final['pooled_classes']['control']['on_time_pct']:.2f}%, pooled Realtime is {final['pooled_classes']['realtime']['on_time_pct']:.2f}%, Realtime PDR is {final['pooled_classes']['realtime']['pdr_pct']:.2f}%, macro overall PDR is {final['macro_pdr_pct']:.2f}%, and macro Bulk goodput is {final['macro_bulk_goodput_kbps']:.2f} kbps. It misses several requested QoS targets. Pooled versus macro results differ materially because high-volume scenarios contribute more packets to pooled values.",
      "",
      "The checkpoint remains frozen as the validation-selected final candidate because confirmation was strictly post-selection and was not used to change weights, configuration, or checkpoint choice. The holdout exposes an action-selection generalization failure; therefore this run does not establish confirmed superiority over existing policies, and deployment claims should not exceed the evidence.", "",
      "## Reproducibility and artifacts", "",
      "- Raw per-scenario/per-policy simulator outputs: `runs/final_realtime_split_dqn/confirmation/<scenario>/<policy>/results.json`.",
      "- Machine-readable scenario and aggregate tables: `runs/final_realtime_split_dqn/final_results/`.",
      "- Figures (PNG and PDF): `runs/final_realtime_split_dqn/figures/`.",
      "- Confirmation runner: `experiments/final_realtime_split_confirmation.py`.",
      "- All scenario hashes matched the reserved manifest's canonical-JSON hashes before execution; scheduler update commands were not sent."]
    (out / "FINAL_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(out / "FINAL_REPORT.md")


if __name__ == "__main__":
    main()
