"""Export publication figures from final evaluation outputs and recorded training history."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
import numpy as np

from experiments.final_study import ARTIFACTS, LABELS, TARGET, read_json
from packet_backend.controller import SELECTION_PATH

COLORS = dict(zip(LABELS, ("#6b7280", "#28747f", "#6c5b9a", "#97723e", "#5c7f49",
                           "#335d92", "#cc7a32", "#a22949")))
PRIMARY = {
    "ctrl_on_time": "Control on-time rate",
    "rt_on_time": "Realtime on-time rate",
    "bulk_kbps": "Bulk goodput (kb/s)",
    "latency_ms_p95": "P95 UDP latency (ms)",
    "qos_score": "Weighted QoS score",
    "udp_pdr": "UDP delivery ratio",
}
PERCENT = {"ctrl_on_time", "rt_on_time", "udp_pdr"}


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def series(ax, history, fields):
    for field, label in fields.items():
        rows = [row for row in history if row.get(field) is not None]
        if rows:
            ax.plot([r["steps_done"] for r in rows], [r[field] for r in rows], label=label)
    if len(ax.lines) > 1:
        ax.legend()
    ax.set_xlabel("Training transitions")


def training(out, selection=None):
    panels = [
        ("ns_crpo", "Compact NS-CRPO training reward", {"mean_step_reward": "Mean step reward"}),
        ("linear_q", "Linear Q-learning training reward", {"mean_step_reward": "Mean step reward"}),
        ("ns_crpo", "PPO actor loss", {"loss_policy": "Actor"}),
        ("ns_crpo", "PPO critic loss", {"loss_critic": "Critic"}),
        ("ns_crpo", "PPO entropy", {"entropy": "Entropy"}),
        ("ns_crpo", "PPO approximate KL", {"approx_kl": "Approximate KL"}),
        ("ns_crpo", "Lagrangian multipliers", {"mu_control": "Control", "mu_realtime": "Realtime"}),
        ("linear_q", "Linear Q-learning exploration", {"epsilon": "Epsilon"}),
    ]
    fig, axes = plt.subplots(4, 2, figsize=(10, 11), layout="constrained")
    history = {p: read_json(d / "train_history.json") for p, d in ARTIFACTS.items()}
    for ax, (policy, title, fields) in zip(axes.flat, panels):
        ax.set_title(title)
        series(ax, history[policy], fields)
    save(fig, out, "training_convergence")
    if selection is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, (policy, rows) in zip(axes, selection["candidates"].items()):
        steps = [dict(steps_done=int(Path(r["checkpoint"]).stem.removeprefix("step_")), **r)
                 for r in rows if Path(r["checkpoint"]).stem.startswith("step_")]
        steps.sort(key=lambda row: row["steps_done"])
        series(ax, steps, {"ctrl_on_time": "Control", "rt_on_time": "Realtime"})
        ax.axhline(TARGET, color="#555", linestyle="--", linewidth=1, label="95% target")
        selected = Path(selection["selected"][policy]["checkpoint"]).stem
        if selected.startswith("step_"):
            ax.axvline(int(selected.removeprefix("step_")), color="#555",
                       linestyle=":", linewidth=1, label="Selected checkpoint")
        ax.legend(loc="center right", fontsize=8)
        ax.set_title(LABELS[policy])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle("Five-scenario validation versus training transitions")
    save(fig, out, "validation_convergence")


def intervals(ax, policies, rows, field, *, paired=False):
    for y, policy in enumerate(policies):
        dataset = rows[policy] if paired else rows[policy]["macro"]
        stat = dataset.get(field)
        if not stat or stat["mean"] is None:
            continue
        lo, hi, center = (stat[key] for key in ("ci_low", "ci_high", "mean"))
        ax.hlines(y, lo, hi, colors=COLORS[policy], linewidth=1.6)
        ax.plot(center, y, "o", color=COLORS[policy], markersize=5)
    ax.set_yticks(range(len(policies)), [LABELS[p] for p in policies])
    ax.invert_yaxis()
    axis_label = PRIMARY.get(field, field)
    if field in PERCENT:
        ax.xaxis.set_major_locator(MaxNLocator(5))
        if paired:
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * 100:g}"))
            axis_label += " (percentage points)"
        else:
            ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel(axis_label)
    ax.grid(axis="x", alpha=.24)


def network(split, groups, pairs, runs, out):
    policies = list(groups)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    for ax, field in zip(axes.flat, PRIMARY):
        intervals(ax, policies, groups, field)
    fig.suptitle(f"{split.title()} performance · scenario means and bootstrap 95% intervals")
    save(fig, out, f"{split}_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, field in zip(axes, ("ctrl_on_time", "rt_on_time")):
        intervals(ax, policies, groups, field)
        ax.axvline(TARGET, color="black", linestyle="--", label="95% target")
        ax.legend(loc="lower left")
    fig.suptitle(f"{split.title()} deadline constraints · resolved UDP packets")
    save(fig, out, f"{split}_qos_targets")

    if pairs:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
        for ax, field in zip(axes.flat, ("ctrl_on_time", "rt_on_time", "bulk_kbps", "qos_score")):
            intervals(ax, list(pairs), pairs, field, paired=True)
            ax.axvline(0, color="#333", linestyle="--", linewidth=1)
        fig.suptitle(f"{split.title()} paired differences · Compact NS-CRPO minus baseline")
        save(fig, out, f"{split}_paired_forest")

    scenarios = sorted({r["scenario"] for r in runs})
    by_key = {(r["policy"], r["scenario"]): r for r in runs}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, field in zip(axes, ("qos_score", "rt_on_time")):
        data = np.array([[float(row[field]) if (row := by_key.get((p, s))) and row.get(field) not in ("", None) else np.nan
                          for s in scenarios] for p in policies])
        plot = ax.pcolormesh(data, cmap="cividis")
        ax.invert_yaxis()
        fig.colorbar(plot, ax=ax, shrink=.8)
        ax.set_title(PRIMARY[field])
        ax.set_xticks(np.arange(len(scenarios)) + .5, [next(r["family"] for r in runs if r["scenario"] == s)
                                              for s in scenarios], rotation=32, ha="right")
        ax.set_yticks(np.arange(len(policies)) + .5, [LABELS[p] for p in policies])
    fig.suptitle(f"{split.title()} scenario performance")
    save(fig, out, f"{split}_scenario_heatmaps")

    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    points = []
    for policy in policies:
        pooled = groups[policy]["pooled"]
        x, y = pooled["latency_ms_p95"], pooled["bulk_kbps"]
        if x is not None:
            points.append((x, y))
            ax.scatter(x, y, color=COLORS[policy], label=LABELS[policy], zorder=4)
    frontier = [(x, y) for x, y in sorted(set(points)) if
                not any(a <= x and b >= y and (a, b) != (x, y) for a, b in points)]
    if frontier:
        ax.plot(*zip(*frontier), color="#333", linestyle="--", label="Observed Pareto frontier")
    ax.set(xlabel="Pooled P95 UDP latency (ms)", ylabel="Pooled Bulk goodput (kb/s)")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
    save(fig, out, f"{split}_pareto")


def packet_plots(split, groups, runs, root, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for policy in groups:
        samples = [[], [], []]
        for row in runs:
            if row["policy"] != policy:
                continue
            directory = root / "simulations" / split / row["scenario"] / policy
            raw = read_json(directory / "benchmark.json")["samples"]
            for i, name in enumerate(("control", "realtime", "bulk")):
                samples[i].extend(raw[f"{name}_latency_ms"])
        for ax, values in zip(axes, samples):
            if values:
                x = np.sort(values)
                ax.step(np.r_[x[0], x], np.arange(len(x) + 1) / len(x), where="post",
                        color=COLORS[policy], label=LABELS[policy], linewidth=1.4)
    for ax, name, deadline in zip(axes, ("Control", "Realtime", "Bulk"), (75, 100, None)):
        ax.set(xlabel="Delivered UDP latency (ms)", title=name, ylim=(0, 1.02))
        if deadline is not None:
            ax.axvline(deadline, color="#555", linestyle="--", linewidth=1)
    axes[0].set_ylabel("Empirical cumulative probability")
    axes[-1].legend(fontsize=8)
    fig.suptitle(f"{split.title()} latency ECDF from delivered datagrams")
    save(fig, out, f"{split}_latency_ecdf")

    handover = [r for r in runs if r["family"] == "handover"]
    if handover:
        fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
        for row in handover:
            policy = row["policy"]
            directory = root / "simulations" / split / row["scenario"] / policy
            result = read_json(directory / "results.json")
            changes = sorted(change["time_s"] for flow in result["flows"]
                             for change in flow["computed_route_history"][1:])
            axes[0].step([0, *changes, result["duration_s"]],
                         [*range(len(changes) + 1), len(changes)], where="post",
                         color=COLORS[policy], label=LABELS[policy])
            delivered = sorted(p["ended_s"] for p in result["udp_packets"] if p["status"] == "delivered")
            axes[1].step(delivered, np.arange(1, len(delivered) + 1), where="post", color=COLORS[policy])
        axes[0].set_ylabel("Computed path changes")
        axes[1].set(xlabel="Simulation time (s)", ylabel="Delivered UDP packets")
        axes[0].legend(ncol=2, fontsize=8)
        fig.suptitle(f"{split.title()} handover scenario")
        save(fig, out, f"{split}_routing_timeline")


def complexity(test, training_summary, out):
    policies = [p for p in ("linear_q", "ns_crpo") if p in test]
    if not policies:
        return
    fields = (("parameter_count", "Parameters"), ("size_bytes", "Checkpoint (bytes)"),
              ("elapsed_s", "Recorded training duration (s)"), ("inference_ms_median", "Median inference (ms)"),
              ("decision_ms_median", "Median routing decision (ms)"))
    fig, axes = plt.subplots(1, len(fields), figsize=(13, 4), layout="constrained")
    for ax, (key, title) in zip(axes, fields):
        for policy in policies:
            value = (training_summary[policy].get(key) if key == "elapsed_s"
                     else test[policy]["macro"].get(key, {}).get("mean"))
            if value is not None:
                ax.bar(LABELS[policy], value, color=COLORS[policy])
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="x", rotation=35, labelsize=8)
    save(fig, out, "model_complexity_efficiency")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "legend.frameon": False})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=SELECTION_PATH.parent)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    root = args.evaluation
    out = args.output or root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    if args.training_only:
        selection = root / SELECTION_PATH.name
        training(out, read_json(selection) if selection.is_file() else None)
        return
    summary = read_json(root / "eval_summary.json")
    if summary["complete"] != 80 or summary["expected_simulations"] != 80:
        raise ValueError("Publication figures require all 80 benchmark simulations")
    training(out, read_json(root / SELECTION_PATH.name))
    with (root / "eval_raw.csv").open(newline="", encoding="utf-8") as stream:
        raw = list(csv.DictReader(stream))
    for split, result in summary["splits"].items():
        rows = [r for r in raw if r["split"] == split and r["status"] == "complete"]
        groups = result["policies"]
        network(split, groups, result["paired_ns_crpo_minus_baseline"], rows, out)
        packet_plots(split, groups, rows, root, out)
    complexity(summary["splits"]["test"]["policies"], summary["training"], out)


if __name__ == "__main__":
    main()
