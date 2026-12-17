"""Generate IEEE-standard vector PDF and 300-DPI PNG figures for apogee_paper.tex.

All plotted numbers are read directly from checked-in repository JSON artifacts:
  - results/learning_nscrpo/train_history.json
  - models/am_ddqn/training_diagnostics.json
  - results/simpler_rl/training.json
  - calibrations/lens_victoria_seattle_v1.json
  - docs/evidence/fidelity.json
  - results/paper/multi_seed.json
  - results/AM-DDQN/metrics.json
  - results/paper/large_scale.json
  - results/paper/ablations.json
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe IEEE palette
BLUE = "#0072B2"
ORANGE = "#E69F00"
RED = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
DARK = "#222222"
GRAY = "#666666"
LIGHT_BG = "#F7F9FB"

POLICY_SHORT = {
    "Propagation": "Prop.",
    "Congestion": "Cong.",
    "QoS Current": "QoS Cur.",
    "Lifetime": "Lifetime",
    "Queue Forecast": "Q-Fcst",
    "Predictive": "Pred.",
    "Simpler RL": "SimplerRL",
    "NS-CRPO": "NS-CRPO",
    "Linear Q": "Linear Q",
    "AM-DDQN": "AM-DDQN",
}


def setup_ieee_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.7,
        "axes.grid": True,
        "grid.color": "#D8D8D8",
        "grid.linestyle": "--",
        "grid.linewidth": 0.45,
        "axes.axisbelow": True,
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = OUT / f"{stem}.pdf"
    png_path = OUT / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_path.relative_to(ROOT)} and {png_path.relative_to(ROOT)}")


def _box(ax, x, y, w, h, title, body, *, ec=BLUE, fc="#F3F7FB", title_color=DARK,
         lw=1.0, fontsize_title=7.5, fontsize_body=6.5):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.01,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if body:
        ax.text(cx, y + h * 0.75, title, ha="center", va="center",
                fontsize=fontsize_title, fontweight="bold", color=title_color)
        ax.text(cx, y + h * 0.34, body, ha="center", va="center",
                fontsize=fontsize_body, color="#333333", linespacing=1.22)
    else:
        ax.text(cx, y + h / 2.0, title, ha="center", va="center",
                fontsize=fontsize_title, fontweight="bold", color=title_color)


def _arrow(ax, x1, y1, x2, y2, *, color=DARK, lw=1.05, ls="-", rad=0.0,
           label=None, label_pos=(0, 0), fontsize=6.4):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.0,head_width=2.3",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=0, shrinkB=0,
    )
    ax.add_patch(arr)
    if label:
        ax.text(label_pos[0], label_pos[1], label, ha="center", va="center",
                fontsize=fontsize, color=color,
                bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.9))


def fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.16, 2.55))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    _box(ax, 0.02, 0.58, 0.24, 0.34,
         "Scenario & Ephemeris",
         "Skyfield / SGP4 (10x20 Walker)\nLENS v1.1.0 access channel\nTraffic & terminal budgets",
         ec=BLUE, fc="#EEF5FB")
    _box(ax, 0.35, 0.56, 0.31, 0.38,
         "Compiled ns-3.44 Engine",
         "LEO4 / LEO5 / LEO5E / LEO6 plan\nReserved slots + WDRR / hybrid EDF-DRR\nNanosecond clock & packet drops",
         ec=RED, fc="#FDF3EE", lw=1.15)
    _box(ax, 0.75, 0.58, 0.23, 0.34,
         "Outputs & Provenance",
         "Censored QoS & latency stats\nRoute churn & forecast MAE\nSHA-256 manifest & hashes",
         ec=GREEN, fc="#EEF8F4")

    _arrow(ax, 0.27, 0.75, 0.34, 0.75, color=BLUE, label="Plan", label_pos=(0.305, 0.805))
    _arrow(ax, 0.67, 0.75, 0.74, 0.75, color=GREEN, label="Logs", label_pos=(0.705, 0.805))

    _box(ax, 0.02, 0.07, 0.26, 0.34,
         "Strictly Causal Forecasters",
         "OrbitalForecaster (SGP4 replay)\nQueueForecaster (EWMA a=0.5)\nNo future schedules or outcomes",
         ec=PURPLE, fc="#FAF2F7")
    _box(ax, 0.35, 0.07, 0.31, 0.34,
         "Controller & Policy Suite",
         "Heuristics (Prop, Cong, QoS, Pred)\nSimpler RL / Linear Q (preset trees)\nFrozen NS-CRPO or AM-DDQN",
         ec=BLUE, fc="#EEF5FB")
    _box(ax, 0.74, 0.07, 0.24, 0.34,
         "Symbolic Safety Decoder",
         "Loop-free reverse Dijkstra\nNon-transit GS rule & guards\nvalidate_routes() + SPLITS",
         ec=ORANGE, fc="#FEF8EC")

    _arrow(ax, 0.44, 0.55, 0.44, 0.42, color=DARK)
    ax.text(0.42, 0.485, "STATE", fontsize=6.4, fontweight="bold", color=DARK, ha="right", va="center")
    _arrow(ax, 0.29, 0.24, 0.34, 0.24, color=PURPLE)
    _arrow(ax, 0.67, 0.24, 0.73, 0.24, color=BLUE)
    _arrow(ax, 0.86, 0.42, 0.67, 0.61, color=ORANGE, rad=0.16,
           label="ROUTES / SPLITS", label_pos=(0.78, 0.505))
    _arrow(ax, 0.14, 0.57, 0.14, 0.42, color=GRAY, ls="--",
           label="Public OMM", label_pos=(0.075, 0.495))

    save_fig(fig, "fig1_architecture")


def fig2_rl_controllers() -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7.16, 4.05))
    for ax in axes:
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.0)
        ax.axis("off")

    # Panel (a): NS-CRPO (full width)
    ax = axes[0]
    ax.set_title("(a) NS-CRPO: Offline PPO-Lagrangian with Edge-Potential Reverse-Dijkstra Decoder", pad=4)
    _box(ax, 0.015, 0.46, 0.22, 0.46,
         "Graph Encoder",
         "State s_t in R^16100\n500 links x 2 dir x 16 feat\n+ 20 flows x 5 feat\nCensored L_e / 60",
         ec=BLUE, fc="#EEF5FB", fontsize_title=7.4, fontsize_body=6.3)
    _box(ax, 0.27, 0.46, 0.25, 0.46,
         "Actor-Critic (4,331,803)",
         "Backbone 256 -> 128 (LN+LReLU)\nActor mean in [0,1]^(388x3)\n3 detached critics (r, ctrl, rt)\nFixed 388-edge action head",
         ec=PURPLE, fc="#FAF2F7", fontsize_title=7.4, fontsize_body=6.3)
    _box(ax, 0.555, 0.46, 0.22, 0.46,
         "Symbolic Decoder",
         "Reverse Dijkstra per (c, d)\nScale alpha_c in {5,20,80} ms\nOrbital mask + Phi_drain\nvalidate_routes() check",
         ec=ORANGE, fc="#FEF8EC", fontsize_title=7.4, fontsize_body=6.3)
    _box(ax, 0.805, 0.46, 0.18, 0.46,
         "Offline Training",
         "40 eps (seed 42), 10 PPO\nA_eff = A^r - mu_k A^k\neps_ctrl=0, eps_rt=0.01\nBest ckpt: ep 25",
         ec=GRAY, fc=LIGHT_BG, fontsize_title=7.4, fontsize_body=6.3)
    _box(ax, 0.015, 0.04, 0.97, 0.30,
         "Frozen Inference & Scope Boundary",
         "Deterministic mean action a_t = mu_theta(s_t); no gradient or dual step at evaluation.\n"
         "Architectural limit: fixed 388-edge head fails when topology exceeds 388 edges (e.g., 1,000-sat graph with 2,070 active links).",
         ec=GRAY, fc="#FAFAFA", fontsize_title=7.2, fontsize_body=6.1)

    _arrow(ax, 0.24, 0.69, 0.265, 0.69, color=BLUE)
    _arrow(ax, 0.525, 0.69, 0.55, 0.69, color=PURPLE)
    # Route offline training feedback cleanly in the gap between rows (y=0.40)
    ax.plot([0.895, 0.895, 0.395], [0.45, 0.40, 0.40], color=GRAY, linestyle="--", linewidth=1.0)
    _arrow(ax, 0.395, 0.40, 0.395, 0.455, color=GRAY, ls="--")

    # Panel (b): AM-DDQN (full width)
    ax = axes[1]
    ax.set_title("(b) AM-DDQN: 5-Step Double-DQN Controlling Realtime Multipath Split Share", pad=4)
    _box(ax, 0.015, 0.46, 0.22, 0.46,
         "Causal State (80-D)",
         "32 graph + 19 ground access\n+ 22 cand. paths + 7 temporal\nOnline Welford norm [-5, 5]\nTopology-size invariant",
         ec=GREEN, fc="#EEF8F4", fontsize_title=7.4, fontsize_body=6.3)
    _box(ax, 0.27, 0.46, 0.25, 0.46,
         "Online Q-MLP (9,925)",
         "80 -> 64 -> 64 -> 5 (LN + SiLU)\nZero-init head (0% tie-break)\nArgmax share alpha held 200 ms\nNo gradient updates at test",
         ec=BLUE, fc="#EEF5FB", fontsize_title=7.4, fontsize_body=6.3)
    _box(ax, 0.555, 0.46, 0.22, 0.46,
         "Multipath Decoder",
         "RT alpha in {0, 25, 40, 50, 75}%\nPrimary (1-alpha) + alt (alpha)\nTrees refresh every 50 ms\nCtrl/Bulk stay QoS Current",
         ec=RED, fc="#FDF3EE", fontsize_title=7.4, fontsize_body=6.3)
    _box(ax, 0.805, 0.46, 0.18, 0.46,
         "Offline Double DQN",
         "10 V2 train scenarios\n80 eps, 2,000 decisions\n5-step y, gamma=0.98\nSmoothL1, lr=1e-4",
         ec=GRAY, fc=LIGHT_BG, fontsize_title=7.4, fontsize_body=6.2)
    _box(ax, 0.015, 0.04, 0.97, 0.30,
         "LEO6 Execution & Safeguards",
         "At alpha=0%, no split table is sent (exact QoS Current parity); hybrid EDF-DRR scheduler is preserved untouched.\n"
         "Fixed 80-D state and per-flow loop-free decoder generalize cleanly to 1,000-satellite / 60-station topologies.",
         ec=GRAY, fc="#FAFAFA", fontsize_title=7.2, fontsize_body=6.1)

    _arrow(ax, 0.24, 0.69, 0.265, 0.69, color=GREEN)
    _arrow(ax, 0.525, 0.69, 0.55, 0.69, color=BLUE)
    ax.plot([0.895, 0.895, 0.395], [0.45, 0.40, 0.40], color=GRAY, linestyle="--", linewidth=1.0)
    _arrow(ax, 0.395, 0.40, 0.395, 0.455, color=GRAY, ls="--")

    fig.subplots_adjust(hspace=0.18)
    save_fig(fig, "fig2_rl_controllers")


def fig3_rl_training() -> None:
    nscrpo = json.loads((ROOT / "results/learning_nscrpo/train_history.json").read_text())
    am_diag = json.loads((ROOT / "models/am_ddqn/training_diagnostics.json").read_text())
    simpler = json.loads((ROOT / "results/simpler_rl/training.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.0))

    # (a) NS-CRPO Return
    ax = axes[0, 0]
    eps = [r["episode"] for r in nscrpo]
    rew = [r["reward"] for r in nscrpo]
    ax.plot(eps, rew, color=BLUE, marker="o", markersize=2.5, linewidth=1.0, alpha=0.85, label="Episode return")
    w = 5
    ma = np.convolve(rew, np.ones(w) / w, mode="valid")
    ax.plot(eps[w - 1:], ma, color=RED, linewidth=1.5, label="5-ep moving avg")
    ax.axvline(25, color=GREEN, linestyle=":", linewidth=1.2, label="Best ckpt (ep 25)")
    ax.scatter([19], [rew[18]], color=ORANGE, zorder=5, s=30, label="Peak (ep 19: 47.68)")
    ax.set_ylim(44.4, 49.0)
    ax.set_title("(a) NS-CRPO Episode Return (Seed 42)")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Episode Return")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=6.0)

    # (b) NS-CRPO Dual Multipliers & Violations
    ax = axes[0, 1]
    mu_c = [r["mu_ctrl"] for r in nscrpo]
    mu_r = [r["mu_rt"] for r in nscrpo]
    cv = [r["ctrl_violations"] for r in nscrpo]
    rv = [r["rt_violations"] for r in nscrpo]
    ax2 = ax.twinx()
    ax2.grid(False)
    l1, = ax.plot(eps, mu_c, color=RED, linewidth=1.5, label=r"$\mu_{\mathrm{ctrl}}$ (left)")
    l2, = ax.plot(eps, mu_r, color=PURPLE, linewidth=1.5, linestyle="--", label=r"$\mu_{\mathrm{rt}}$ (left)")
    l3, = ax2.plot(eps, cv, color=BLUE, marker="s", markersize=2.2, linewidth=0.8, alpha=0.55, label="Ctrl viol. (right)")
    l4, = ax2.plot(eps, rv, color=GREEN, marker="^", markersize=2.2, linewidth=0.8, alpha=0.55, label="RT viol. (right)")
    ax.set_ylim(-0.02, 0.56)
    ax2.set_ylim(-0.5, 11.2)
    ax.set_title("(b) NS-CRPO Dual Multipliers & Violations")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Dual Multiplier")
    ax2.set_ylabel("Violating Steps / Ep")
    ax.legend([l1, l2, l3, l4], [l.get_label() for l in (l1, l2, l3, l4)],
              loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=6.0)

    # (c) AM-DDQN Continuation Action Distribution
    ax = axes[1, 0]
    shares = am_diag["action_shares"]
    counts = [am_diag["action_counts"][str(i)] for i in range(len(shares))]
    tot = sum(counts)
    labels = [f"{int(round(s * 100))}%" for s in shares]
    bars = ax.bar(labels, counts, color=[GRAY, BLUE, GREEN, ORANGE, PURPLE], edgecolor=DARK, linewidth=0.6, width=0.55)
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2.0, c + 3, f"{c}\n({100*c/tot:.1f}%)",
                ha="center", va="bottom", fontsize=6.3)
    ax.set_ylim(0, max(counts) * 1.25)
    ax.set_title("(c) AM-DDQN Continuation Actions (250 Decisions)")
    ax.set_xlabel("Selected Realtime Alternate-Path Share")
    ax.set_ylabel("Selection Count")

    # (d) Simpler RL Candidate Search
    ax = axes[1, 1]
    cands = simpler["candidates"]
    idxs = [c["index"] for c in cands]
    tscores = [c["train_score"] for c in cands]
    vscores = [c["validation_score"] for c in cands]
    cols = [RED if i == 1 else GRAY if i == 0 else BLUE for i in idxs]
    ax.bar(idxs, tscores, color=cols, edgecolor=DARK, linewidth=0.5, width=0.68, label="Train score (seed 101)")
    val_x = [i for i, v in zip(idxs, vscores) if v is not None]
    val_y = [v for v in vscores if v is not None]
    ax.scatter(val_x, val_y, color=ORANGE, edgecolor=DARK, s=36, zorder=5, label="Val score (seed 113)")
    ax.annotate("Selected #1\n(val 49.58)", xy=(1, tscores[1]), xytext=(3.8, 52.0),
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.8),
                fontsize=6.3, fontweight="bold", color=RED)
    ax.set_ylim(36, 56.5)
    ax.set_xticks(idxs)
    ax.set_title("(d) Simpler RL Candidate Search (16 Candidates)")
    ax.set_xlabel("Candidate Index (0 = Default)")
    ax.set_ylabel("Composite Objective")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.0)

    fig.tight_layout(h_pad=1.0, w_pad=1.2)
    save_fig(fig, "fig3_rl_training")


def fig4_calibration_v11() -> None:
    cal = json.loads((ROOT / "calibrations/lens_victoria_seattle_v1.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.65))

    # (a) Test split RTT quantiles
    ax = axes[0]
    tr = cal["test_report"]
    metrics = [("Min", "min_ms"), ("Med", "median_ms"), ("Mean", "mean_ms"), ("P95", "p95_ms"), ("P99", "p99_ms")]
    emp = [tr["empirical_rtt_ms"][k] for _, k in metrics]
    uncal = [tr["uncalibrated_sim"]["rtt_ms"][k] for _, k in metrics]
    calib = [tr["calibrated_sim"]["rtt_ms"][k] for _, k in metrics]
    x = np.arange(len(metrics))
    w = 0.26
    ax.bar(x - w, emp, w, label="Empirical LENS", color=DARK)
    ax.bar(x, uncal, w, label="Uncalibrated ns-3", color=GRAY, hatch="//", edgecolor=DARK, linewidth=0.4)
    ax.bar(x + w, calib, w, label="Calibrated v1.1.0", color=BLUE)
    for i in range(len(metrics)):
        ax.text(x[i] - w, emp[i] + 0.8, f"{emp[i]:.1f}", ha="center", va="bottom", fontsize=5.8)
        ax.text(x[i] + w, calib[i] + 0.8, f"{calib[i]:.1f}", ha="center", va="bottom", fontsize=5.8, color=BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics])
    ax.set_ylim(0, 68)
    ax.set_ylabel("RTT (ms)")
    ax.set_title("(a) Held-Out Test Split RTT (12k Probes vs 7.32k Pairs)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # (b) Validation, Test, and w1-w5 calibrated errors vs gates
    ax = axes[1]
    splits = [("Val", cal["validation_report"]["calibrated_errors"]),
              ("Test", cal["test_report"]["calibrated_errors"])]
    for rep in cal["window_benchmarks"]["reports"]:
        splits.append((rep["split_file"].replace(".csv", ""), rep["calibrated_errors"]))
    sx = np.arange(len(splits))
    err_keys = [
        ("Min RTT (<=3.0)", "min_rtt_error_ms", SKY, "o"),
        ("Med RTT (<=3.0)", "median_rtt_error_ms", GREEN, "s"),
        ("P95 RTT (<=6.0)", "p95_rtt_error_ms", ORANGE, "^"),
        ("P99 RTT (<=8.5)", "p99_rtt_error_ms", RED, "D"),
    ]
    for lbl, key, col, mk in err_keys:
        ys = [e[key] for _, e in splits]
        ax.plot(sx, ys, color=col, marker=mk, markersize=4.0, linewidth=1.2, label=lbl)
    ax.axhline(8.5, color=RED, linestyle=":", linewidth=0.95, label="P99 gate (8.5 ms)")
    ax.axhline(3.0, color=GREEN, linestyle=":", linewidth=0.95, label="Min/Med gate (3.0 ms)")
    ax.set_xticks(sx)
    ax.set_xticklabels([s[0] for s in splits])
    ax.set_ylim(0, 11.8)
    ax.set_ylabel("Absolute RTT Error (ms)")
    ax.set_title("(b) v1.1.0 Held-Out Splits & Full-Hour Windows (w1–w5)")
    ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.94, fontsize=5.6)

    fig.tight_layout(w_pad=1.1)
    save_fig(fig, "fig4_calibration_v11")


def fig5_fidelity_scaling() -> None:
    fid = json.loads((ROOT / "docs/evidence/fidelity.json").read_text())
    order = [
        ("normal_propagation", "Norm.\nProp."),
        ("normal_predictive", "Norm.\nPred."),
        ("burst_predictive", "Burst\nPred."),
        ("overload_predictive", "Over.\nPred."),
        ("capacity_x2_fixed_demand", "2x Cap\nFixed"),
        ("capacity_x2_matched_demand", "2x Cap\nMatch."),
    ]
    ctrl = [100.0 * fid[k]["classes"]["CONTROL"]["deadline"]["success_ratio"] for k, _ in order]
    rt = [100.0 * fid[k]["classes"]["REALTIME"]["deadline"]["success_ratio"] for k, _ in order]

    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    x = np.arange(len(order))
    w = 0.36
    b1 = ax.bar(x - w / 2, ctrl, w, label="Control (50 ms target)", color=RED)
    b2 = ax.bar(x + w / 2, rt, w, label="Realtime (100 ms target)", color=BLUE)
    for b in b1:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=5.6)
    for b in b2:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=5.6)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=6.4)
    ax.set_ylim(0, 114)
    ax.set_ylabel("On-Time Deadline Success (%)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.5)
    fig.tight_layout()
    save_fig(fig, "fig5_fidelity_scaling")


def fig6_multiseed_qos() -> None:
    ms = json.loads((ROOT / "results/paper/multi_seed.json").read_text())
    policies = ms["policies"]
    short = [POLICY_SHORT[p] for p in policies]
    cases = [("normal", "Normal", BLUE), ("burst", "Burst", ORANGE),
             ("overload", "Overload", RED), ("leo5", "LEO5 Calibrated", GREEN)]

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.4))
    x = np.arange(len(policies))
    w = 0.20

    # (a) Realtime On-Time %
    ax = axes[0, 0]
    for i, (cid, clbl, col) in enumerate(cases):
        means = [ms["summary"][p][cid]["realtime_on_time_pct"]["mean"] for p in policies]
        cis = [ms["summary"][p][cid]["realtime_on_time_pct"]["ci95"] for p in policies]
        ax.bar(x + (i - 1.5) * w, means, w, yerr=cis, capsize=1.6,
               error_kw={"elinewidth": 0.65, "ecolor": DARK},
               color=col, label=clbl)
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=26, ha="right")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Realtime On-Time (%)")
    ax.set_title("(a) Realtime Compliance (Mean +/- 95% CI, n=5)")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=6.0)

    # (b) Control On-Time %
    ax = axes[0, 1]
    for i, (cid, clbl, col) in enumerate(cases):
        means = [ms["summary"][p][cid]["control_on_time_pct"]["mean"] for p in policies]
        cis = [ms["summary"][p][cid]["control_on_time_pct"]["ci95"] for p in policies]
        ax.bar(x + (i - 1.5) * w, means, w, yerr=cis, capsize=1.6,
               error_kw={"elinewidth": 0.65, "ecolor": DARK},
               color=col, label=clbl)
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=26, ha="right")
    ax.set_ylim(0, 30)
    ax.set_ylabel("Control On-Time (%)")
    ax.set_title("(b) Control 50 ms Compliance (Mean +/- 95% CI, n=5)")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=6.0)

    # (c) Macro Overall PDR vs Macro Bulk Goodput (zoomed on 9 adaptive policies; Prop noted)
    ax = axes[1, 0]
    pcolors = {
        "Congestion": SKY, "QoS Current": BLUE, "Lifetime": "#3B82F6",
        "Queue Forecast": ORANGE, "Predictive": "#B45309", "Simpler RL": GREEN,
        "NS-CRPO": RED, "Linear Q": PURPLE, "AM-DDQN": DARK,
    }
    markers = {
        "Congestion": "v", "QoS Current": "o", "Lifetime": "^",
        "Queue Forecast": "D", "Predictive": "p", "Simpler RL": "P",
        "NS-CRPO": "*", "Linear Q": "X", "AM-DDQN": "h",
    }
    # Careful non-overlapping annotation offsets (points)
    ann_c = {
        "NS-CRPO": (-42, -3, "NS-CRPO"),
        "Congestion": (-15, 11, "Cong."),
        "Simpler RL": (-42, 7, "SimplerRL"),
        "Linear Q": (9, -3, "Linear Q"),
        "Queue Forecast": (9, 10, "Q-Fcst"),
        "Predictive": (9, -15, "Pred."),
        "QoS Current": (-40, 14, "QoS Cur."),
        "Lifetime": (-40, 1, "Lifetime"),
        "AM-DDQN": (-28, -20, "AM-DDQN"),
    }
    for p, col in pcolors.items():
        m = ms["summary"][p]["macro_across_cases"]
        px, ex = m["overall_pdr_pct"]["mean"], m["overall_pdr_pct"]["ci95"]
        py, ey = m["bulk_goodput_kbps"]["mean"], m["bulk_goodput_kbps"]["ci95"]
        ax.errorbar(px, py, xerr=ex, yerr=ey, fmt=markers[p], color=col,
                    markersize=5.5, elinewidth=0.75, capsize=2)
        dx, dy, lbl = ann_c[p]
        ax.annotate(lbl, (px, py), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.0, fontweight="bold" if p in ("NS-CRPO", "AM-DDQN", "Simpler RL") else "normal",
                    color=col, arrowprops=dict(arrowstyle="-", color=col, lw=0.45, alpha=0.6))
    ax.text(0.03, 0.94, "Off-axis baseline: Prop. = (59.68%, 3,013 kb/s)",
            transform=ax.transAxes, fontsize=5.9, color=GRAY,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#F8F8F8", edgecolor="#CCCCCC"))
    ax.set_xlim(75.3, 82.0)
    ax.set_ylim(4540, 5350)
    ax.set_xlabel("Macro Overall PDR (%)")
    ax.set_ylabel("Macro Bulk Goodput (kb/s)")
    ax.set_title("(c) Macro Delivery vs Bulk Goodput (n=5)")

    # (d) Macro RT P95 Latency vs Macro Route Churn (zoomed on 9 adaptive policies; Prop noted)
    ax = axes[1, 1]
    ann_d = {
        "NS-CRPO": (-22, 10, "NS-CRPO"),
        "Linear Q": (8, 5, "Linear Q"),
        "Congestion": (-34, -8, "Cong."),
        "Predictive": (7, 6, "Pred."),
        "Queue Forecast": (7, -8, "Q-Fcst"),
        "Simpler RL": (-42, 4, "SimplerRL"),
        "QoS Current": (11, 7, "QoS Cur."),
        "Lifetime": (11, -8, "Lifetime"),
        "AM-DDQN": (-44, -6, "AM-DDQN"),
    }
    for p, col in pcolors.items():
        m = ms["summary"][p]["macro_across_cases"]
        px, ex = m["route_churn"]["mean"], m["route_churn"]["ci95"]
        py, ey = m["realtime_p95_latency_ms"]["mean"], m["realtime_p95_latency_ms"]["ci95"]
        ax.errorbar(px, py, xerr=ex, yerr=ey, fmt=markers[p], color=col,
                    markersize=5.5, elinewidth=0.75, capsize=2)
        dx, dy, lbl = ann_d[p]
        ax.annotate(lbl, (px, py), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.0, fontweight="bold" if p in ("NS-CRPO", "AM-DDQN", "Simpler RL") else "normal",
                    color=col, arrowprops=dict(arrowstyle="-", color=col, lw=0.45, alpha=0.6))
    ax.text(0.03, 0.94, "Off-axis baseline: Prop. = (0.7 churn, 183.3 ms)",
            transform=ax.transAxes, fontsize=5.9, color=GRAY,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#F8F8F8", edgecolor="#CCCCCC"))
    ax.set_xlim(305, 462)
    ax.set_ylim(134, 170)
    ax.set_xlabel("Macro Route Churn (changes/run)")
    ax.set_ylabel("Macro Realtime P95 Latency (ms)")
    ax.set_title("(d) Macro Tail Latency vs Route Churn (n=5)")

    fig.tight_layout(h_pad=1.0, w_pad=1.1)
    save_fig(fig, "fig6_multiseed_qos")


def fig7_amddqn_confirmation() -> None:
    data = json.loads((ROOT / "results/AM-DDQN/metrics.json").read_text())
    pids = data["policy_ids"]
    sids = data["scenario_ids"]
    snames = ["Low\nfeasible", "Nominal", "Burst", "Handover", "Overload"]
    agg = {x["policy_id"]: x for x in data["aggregates"]}
    lookup = {(r["policy_id"], r["scenario_id"]): r["realtime_compliance_pct"] for r in data["scenario_metrics"]}

    plabels = {
        "propagation": "Propagation",
        "congestion": "Congestion",
        "qos_current": "QoS Current",
        "lifetime": "Lifetime",
        "queue_forecast": "Queue Forecast",
        "predictive": "Predictive",
        "linear_q": "Linear Q",
        "fixed_split_0": "Fixed 0% split",
        "fixed_split_40": "Fixed 40% split",
        "double_dqn_v2_2": "AM-DDQN",
    }

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.9), gridspec_kw={"width_ratios": [1.16, 1.0]})

    # (a) Heatmap
    ax = axes[0]
    mat = np.array([[lookup[(pid, sid)] for sid in sids] for pid in pids])
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(sids)))
    ax.set_xticklabels(snames, fontsize=6.6)
    ax.set_yticks(np.arange(len(pids)))
    ax.set_yticklabels([plabels[p] for p in pids], fontsize=6.6)
    for i in range(len(pids)):
        for j in range(len(sids)):
            v = mat[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                    fontsize=6.0, color="white" if v > 58 else DARK,
                    fontweight="bold" if pids[i] in ("double_dqn_v2_2", "fixed_split_40") else "normal")
    ax.grid(False)
    ax.set_title("(a) Realtime On-Time (%) Across Confirmation Suite")
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.ax.tick_params(labelsize=6.2)

    # (b) Tradeoff scatter (zoomed onto adaptive/heuristic cluster; Propagation noted)
    ax = axes[1]
    # Group exact identical points (qos_current == lifetime == fixed_split_0)
    points = [
        ("congestion", "Congestion", SKY, "v", (8, -6)),
        ("linear_q", "Linear Q", PURPLE, "X", (8, 3)),
        ("queue_forecast", "Queue Forecast", ORANGE, "D", (-48, -14)),
        ("predictive", "Predictive", "#B45309", "p", (-18, 12)),
        ("qos_current", "QoS Cur. / Life. / 0%", BLUE, "o", (-48, 12)),
        ("fixed_split_40", "Fixed 40% split", GREEN, "P", (-45, -14)),
        ("double_dqn_v2_2", "AM-DDQN", RED, "*", (-40, 11)),
    ]
    for pid, lbl, col, mk, (dx, dy) in points:
        xval = agg[pid]["realtime_compliance_pooled_pct"]
        yval = agg[pid]["bulk_goodput_macro_kbps"]
        sz = 75 if pid == "double_dqn_v2_2" else 36
        ax.scatter(xval, yval, color=col, marker=mk, s=sz, zorder=4)
        ax.annotate(lbl, (xval, yval), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.0, fontweight="bold" if pid in ("double_dqn_v2_2", "fixed_split_40") else "normal",
                    color=col, arrowprops=dict(arrowstyle="-", color=col, lw=0.5, alpha=0.7))

    ax.text(0.03, 0.05, "Off-axis baseline: Propagation = (38.13%, 3,154 kb/s)",
            transform=ax.transAxes, fontsize=5.9, color=GRAY,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#F8F8F8", edgecolor="#CCCCCC"))
    ax.set_xlim(54, 81.5)
    ax.set_ylim(4450, 4900)
    ax.set_xlabel("Pooled Realtime On-Time (%)")
    ax.set_ylabel("Macro Bulk Goodput (kb/s)")
    ax.set_title("(b) Multipath Gain Isolation (Confirmation)")

    fig.tight_layout(w_pad=1.0)
    save_fig(fig, "fig7_amddqn_confirmation")


def fig8_largescale() -> None:
    ls = json.loads((ROOT / "results/paper/large_scale.json").read_text())
    ms = json.loads((ROOT / "results/paper/multi_seed.json").read_text())

    dec200 = {}
    for p in ls["policies"]:
        vals = [r["timing"]["decision"]["mean_ms"] for r in ms["rows"]
                if r["policy"] == p and not r.get("failed") and r.get("timing", {}).get("decision", {}).get("mean_ms") is not None]
        dec200[p] = float(np.mean(vals)) if vals else None

    rows_by_p = {r["policy"]: r for r in ls["rows"]}
    policies = ls["policies"]
    short = [POLICY_SHORT[p] for p in policies]

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75))

    # (a) Decision time scaling
    ax = axes[0]
    x = np.arange(len(policies))
    w = 0.27
    y200 = [dec200[p] or 0.0 for p in policies]
    y1000m = [0.0 if rows_by_p[p].get("failed") else rows_by_p[p]["timing"]["decision"]["mean_ms"] for p in policies]
    y1000p = [0.0 if rows_by_p[p].get("failed") else rows_by_p[p]["timing"]["decision"]["p95_ms"] for p in policies]

    ax.bar(x - w, y200, w, color=SKY, label="200-sat mean")
    ax.bar(x, y1000m, w, color=BLUE, label="1,000-sat mean")
    ax.bar(x + w, y1000p, w, color=RED, label="1,000-sat P95")
    ax.axhline(500.0, color=DARK, linestyle="--", linewidth=0.9, label="500 ms control interval")
    fail_idx = policies.index("NS-CRPO")
    ax.text(fail_idx + 0.05, 560, "FAILED\n(388-edge head)", ha="center", va="bottom",
            fontsize=5.8, fontweight="bold", color=RED, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=28, ha="right")
    ax.set_ylabel("Controller Decision Time (ms)")
    ax.set_ylim(0, 2500)
    ax.set_title("(a) Decision Latency Scaling (200 vs 1,000 Sat.)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.0)

    # (b) 4 x 5s windows on 1,000-sat topology
    ax = axes[1]
    wx = np.arange(1, 5)
    w_labels = ["W1\n(0–5s)", "W2\n(5–10s)", "W3\n(10–15s)", "W4\n(15–20s)"]
    focus = [
        ("AM-DDQN", RED, "o", "-"),
        ("Linear Q", PURPLE, "s", "--"),
        ("Predictive", BLUE, "^", "-."),
        ("QoS Current", GREEN, "D", ":"),
        ("Propagation", GRAY, "v", "-"),
        ("Simpler RL", ORANGE, "P", "--"),
    ]
    for pname, col, mk, ls_style in focus:
        r = rows_by_p[pname]
        ys = [wrow["realtime_on_time_pct"] for wrow in r["windows"]]
        ax.plot(wx, ys, color=col, marker=mk, markersize=4.0, linestyle=ls_style, linewidth=1.25, label=POLICY_SHORT[pname])
    ax.set_xticks(wx)
    ax.set_xticklabels(w_labels)
    ax.set_ylim(-0.6, 14.8)
    ax.set_ylabel("Realtime On-Time (%)")
    ax.set_title("(b) 1,000-Sat Window Stability (4 x 5 s)")
    ax.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.92, fontsize=5.8)

    fig.tight_layout(w_pad=1.1)
    save_fig(fig, "fig8_largescale")


def fig9_ablations() -> None:
    ab = json.loads((ROOT / "results/paper/ablations.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.6))
    w = 0.36

    def ablation_bars(ax, variables, title):
        x = np.arange(len(variables))
        rt_m = [ab["summary"][k]["macro_across_cases"]["realtime_on_time_pct"]["mean"] for k, _ in variables]
        rt_c = [ab["summary"][k]["macro_across_cases"]["realtime_on_time_pct"]["ci95"] for k, _ in variables]
        pdr_m = [ab["summary"][k]["macro_across_cases"]["overall_pdr_pct"]["mean"] for k, _ in variables]
        pdr_c = [ab["summary"][k]["macro_across_cases"]["overall_pdr_pct"]["ci95"] for k, _ in variables]
        ax.bar(x - w / 2, rt_m, w, yerr=rt_c, capsize=1.6,
               error_kw={"elinewidth": 0.65}, color=BLUE, label="RT On-Time (%)")
        ax.bar(x + w / 2, pdr_m, w, yerr=pdr_c, capsize=1.6,
               error_kw={"elinewidth": 0.65}, color=GREEN, label="Overall PDR (%)")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in variables], rotation=24, ha="right", fontsize=6.3)
        ax.set_ylabel("Percentage (%)")
        ax.set_title(title)
        ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.0)

    # (a) Heuristic ablations
    ax = axes[0, 0]
    h_vars = [
        ("Propagation", "Prop."),
        ("Congestion", "Cong."),
        ("QoS Current", "QoS Cur."),
        ("Lifetime", "Lifetime"),
        ("Queue Forecast", "Q-Fcst"),
        ("Predictive (full)", "Pred. full"),
        ("Predictive - orbital", "- orbital"),
        ("Predictive - change penalty", "- churn pen."),
        ("Predictive - safeguards", "- safeguards"),
    ]
    ablation_bars(ax, h_vars, "(a) Heuristic Component Ablations (n=3)")
    ax.set_ylim(0, 98)

    # (b) NS-CRPO & Simpler RL ablations
    ax = axes[0, 1]
    rl_vars = [
        ("NS-CRPO (full)", "NS-CRPO\nfull"),
        ("NS-CRPO current-state", "NS-CRPO\ncurr.-state"),
        ("NS-CRPO zero potentials", "NS-CRPO\nzero pot."),
        ("NS-CRPO - change penalty", "NS-CRPO\n- chg. pen."),
        ("Simpler RL (trained)", "SimplerRL\ntrained"),
        ("Simpler RL (default weights)", "SimplerRL\ndefault"),
    ]
    ablation_bars(ax, rl_vars, "(b) NS-CRPO & Simpler RL Ablations (n=3)")
    ax.set_ylim(0, 98)

    # (c) AM-DDQN multipath ablations
    ax = axes[1, 0]
    ddqn_vars = [
        ("QoS Current", "QoS Cur.\n(=0%)"),
        ("AM-DDQN fixed 40%", "Fixed\n40%"),
        ("AM-DDQN (full)", "AM-DDQN\n(full)"),
    ]
    ablation_bars(ax, ddqn_vars, "(c) AM-DDQN Multipath Ablations (n=3)")
    ax.set_ylim(0, 98)

    # (d) Linear Q ablations
    ax = axes[1, 1]
    lq_vars = [
        ("Linear Q (full)", "Trained"),
        ("Linear Q current-state", "Current-\nstate"),
        ("Linear Q untrained (zero weights)", "Untrained\n(preset 0)"),
    ]
    ablation_bars(ax, lq_vars, "(d) Linear Q Ablations (n=3)")
    ax.set_ylim(0, 98)

    fig.tight_layout(h_pad=1.0, w_pad=1.1)
    save_fig(fig, "fig9_ablations")


def main() -> None:
    setup_ieee_style()
    fig1_architecture()
    fig2_rl_controllers()
    fig3_rl_training()
    fig4_calibration_v11()
    fig5_fidelity_scaling()
    fig6_multiseed_qos()
    fig7_amddqn_confirmation()
    fig8_largescale()
    fig9_ablations()


if __name__ == "__main__":
    main()
