"""Create repository-local PNG figures for V7 mechanism and validation results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLORS = ["#4472C4", "#70AD47", "#A5A5A5", "#8064A2", "#ED7D31"]


def draw_panel(draw, box, title, labels, series, *, maximum):
    x0, y0, x1, y1 = box
    left, right, top, bottom = x0+54, x1-12, y0+34, y1-52
    draw.text((x0+8, y0+8), title, fill="#202020")
    for tick in range(5):
        value = maximum*tick/4
        y = bottom-(bottom-top)*tick/4
        draw.line((left, y, right, y), fill="#D9D9D9", width=1)
        draw.text((x0+4, y-7), f"{value:.0f}", fill="#555555")
    group = (right-left)/max(len(labels), 1)
    bar_w = min(28, group*.68/max(len(series), 1))
    for index, label in enumerate(labels):
        center = left+group*(index+.5)
        for j, (name, values, color) in enumerate(series):
            value = max(0, float(values[index] or 0))
            height = min(bottom-top, (bottom-top)*value/maximum)
            bx = center+(j-(len(series)-1)/2)*bar_w-bar_w/2
            draw.rectangle((bx, bottom-height, bx+bar_w-1, bottom), fill=color)
        text = label.replace("train_", "tr ").replace("val_", "v ")
        draw.text((center-24, bottom+10), text, fill="#333333")


def draw_legend(draw, x, y, labels):
    for name, color in labels:
        draw.rectangle((x, y, x+13, y+13), fill=color)
        draw.text((x+20, y-2), name, fill="#333333")
        x += 205


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headroom", default="runs/v7_direct_headroom_confirm/benchmark.json")
    parser.add_argument("--baseline", default="runs/nscrpo_finalization/matched_validation_comparison.json")
    parser.add_argument("--evaluation", default=None,
                        help="Optional V7 evaluation.json; enables the learned-policy comparison figure.")
    parser.add_argument("--output", default="runs/v7_direct_access_ppo_seed49/figures")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    headroom = json.loads(Path(args.headroom).read_text(encoding="utf-8"))["results"]
    scenarios = list(dict.fromkeys(row["scenario"] for row in headroom))
    lookup = {(row["scenario"], row["policy"]): row for row in headroom}
    image = Image.new("RGB", (1440, 820), "white")
    draw = ImageDraw.Draw(image)
    draw.text((60, 24), "V7 mechanism headroom: direct path splitting is scenario-dependent",
              fill="#202020")
    metrics = [
        ("control_on_time_pct", "Control on-time compliance (%)", 100),
        ("realtime_on_time_pct", "Realtime on-time compliance (%)", 100),
        ("pdr_pct", "PDR (%)", 100),
        ("bulk_kbps", "Bulk goodput (kbps)", 6000),
    ]
    series = []
    for name, policy, color in (("QoS Current", "qos_current", COLORS[0]),
                                ("Direct 50% Realtime split", "direct_rt_split_50", COLORS[4])):
        series.append((name, [lookup[s, policy]["control_on_time_pct"] for s in scenarios], color))
    draw_panel(draw, (25, 70, 710, 420), metrics[0][1], scenarios, series, maximum=metrics[0][2])
    series = [(name, [lookup[s, policy]["realtime_on_time_pct"] for s in scenarios], color)
              for name, policy, color in (("QoS Current", "qos_current", COLORS[0]),
                                           ("Direct 50% Realtime split", "direct_rt_split_50", COLORS[4]))]
    draw_panel(draw, (735, 70, 1420, 420), metrics[1][1], scenarios, series, maximum=metrics[1][2])
    series = [(name, [lookup[s, policy]["pdr_pct"] for s in scenarios], color)
              for name, policy, color in (("QoS Current", "qos_current", COLORS[0]),
                                           ("Direct 50% Realtime split", "direct_rt_split_50", COLORS[4]))]
    draw_panel(draw, (25, 430, 710, 780), metrics[2][1], scenarios, series, maximum=metrics[2][2])
    series = [(name, [lookup[s, policy]["bulk_kbps"] for s in scenarios], color)
              for name, policy, color in (("QoS Current", "qos_current", COLORS[0]),
                                           ("Direct 50% Realtime split", "direct_rt_split_50", COLORS[4]))]
    draw_panel(draw, (735, 430, 1420, 780), metrics[3][1], scenarios, series, maximum=metrics[3][2])
    draw_legend(draw, 60, 785, [("QoS Current", COLORS[0]), ("Direct 50% Realtime split", COLORS[4])])
    image.save(output/"mechanism_headroom.png")

    if not args.evaluation:
        return
    comparison = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    v7 = json.loads(Path(args.evaluation).read_text(encoding="utf-8"))
    base_by_id = {row["scenario_id"]: row for row in comparison["scenarios"]}
    eval_by_id = {row["scenario_id"]: row for row in v7["scenario_results"]}
    ids = [row["scenario_id"] for row in v7["scenario_results"]]
    names = ["QoS Current", "Predictive", "Linear Q", "NS-CRPO V1", "V7 direct RL"]
    keys = ["qos_current", "predictive", "linear_q", "ns_crpo", None]
    fields = [("control_on_time_pct", "Control on-time (%)"),
              ("realtime_on_time_pct", "Realtime on-time (%)")]
    image = Image.new("RGB", (1600, 650), "white")
    draw = ImageDraw.Draw(image)
    draw.text((60, 20), "Validation: direct-control RL against frozen routing baselines", fill="#202020")
    colors = COLORS
    for panel, (field, title) in enumerate(fields):
        series = []
        for name, key, color in zip(names, keys, colors):
            vals = []
            for sid in ids:
                if key is None:
                    vals.append(eval_by_id[sid][field])
                else:
                    metric = "ctrl_on_time_generated" if field.startswith("control") else "rt_on_time_generated"
                    vals.append(base_by_id[sid]["policies"][key]["metrics"][metric]*100)
            series.append((name, vals, color))
        x0 = 35+panel*790
        draw_panel(draw, (x0, 70, x0+760, 570), title, ids, series, maximum=100)
    draw_legend(draw, 55, 600, list(zip(names, colors)))
    image.save(output/"validation_deadline_compliance.png")


if __name__ == "__main__":
    main()
