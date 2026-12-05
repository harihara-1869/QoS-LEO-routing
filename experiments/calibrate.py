"""Fit and validate simulator ground/access parameters against real LENS IRTT splits.

Uses the compiled ns-3 packet engine on a matched Victoria -> Seattle probe
topology to fit observable access-layer parameters on the calibration split
only, then evaluates held-out error on validation.csv and test.csv (comparing
uncalibrated vs. calibrated simulator accuracy).

v1.1.0 changes (see docs/research/CALIBRATION_REPORT.md §7):

* Loss is calibrated per UDL leg.  The empirical ``uplink``/``downlink``
  rates are per-probe marginal probabilities (one uplink and one downlink
  crossing per IRTT probe), so they are applied directly to the corresponding
  UDL direction.  The simulated probe loss is the mean of the forward and
  return leg loss, which has the same denominator as the empirical
  ``lost_probes / total`` rate.  The old ``/ 2.0`` divisor and the
  pair-loss denominator are gone.
* The fit target uses robust block-wise tail statistics (median of 60 s block
  p95/p99/median values) instead of a single transient tail realization.
* Held-out evaluation uses a multi-seed probe ensemble, reducing single-seed
  binomial variance in the loss estimate.
* ``validation_passed`` checks min, median, p95, p99, mean and loss errors.
* Optional ``w1-w5`` benchmark windows can be evaluated against the frozen
  artifact.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from constellation.omm import generate_omm_csv, get_satellite_data
from constellation.snapshots import TopologySnapshots
from constellation.topology import LogicalConfig
from experiments.lens_loader import LensLoader, compute_statistics, percentile
from experiments.run import run
from packet_backend.calibration import verify_calibration_hash

CALIBRATION_PATH = REPO_ROOT / "calibrations/lens_victoria_seattle_v1.json"
CALIBRATION_VERSION = "1.1.0"

# Held-out acceptance thresholds.  These are deliberately explicit so a
# favourable median cannot hide a bad tail or mean.
GATE_THRESHOLDS = {
    "min_rtt_error_ms": 3.0,
    "median_rtt_error_ms": 3.0,
    "p95_rtt_error_ms": 6.0,
    "p99_rtt_error_ms": 8.5,
    "mean_rtt_error_ms": 3.0,
    "loss_rate_error_pct": 0.5,
}

# Robust target: median of per-block quantiles.  A single 60 s block with a
# handover burst should not dominate the fitted tail.
ROBUST_BLOCK_S = 60.0


def build_probe_scenario(
    *,
    duration_s: float = 20.0,
    seed: int = 101,
    orbital_start_s: float = 0.0,
    link_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a Victoria -> Seattle probe scenario matching LENS IRTT 10ms / 60B settings."""
    links = {
        "isl_max_km": 5000,
        "min_elev_deg": 25.0,
        "iol_cone_deg": 60,
        "enable_iol": False,
        "isl_capacity_bps": 100_000_000,
        "ground_capacity_bps": 20_000_000,
        "ground_links_per_station": 2,
        "ground_beams_per_satellite": 4,
        "isl_terminals_per_satellite": 4,
        "ground_acquisition_s": 0.0,
        "isl_acquisition_s": 0.0,
        "ground_hysteresis_deg": 0.5,
        "ground_min_dwell_s": 0.5,
        "initial_links_ready": True,
    }
    if link_overrides:
        links.update(link_overrides)
    return {
        "schema_version": 1,
        "epoch": "2026-01-15T00:00:00+00:00",
        "seed": seed,
        "duration_s": duration_s,
        "orbital_start_s": orbital_start_s,
        "step_s": 0.25,
        "control_interval_s": 0.5,
        "allow_ground_transit": False,
        "record_control_details": False,
        "constellation": {
            "n_planes": 10,
            "sats_per_plane": 20,
            "inclination": 53.0,
            "altitude_km": 550,
        },
        "links": links,
        "ground_stations": [
            ["GS_VICTORIA", 48.4284, -123.3656, 0],
            ["GS_SEATTLE", 47.6062, -122.3321, 0],
        ],
        "network": {"queue_packets": 100, "mtu_bytes": 1500, "ttl": 32},
        "qos": None,
        # 60-byte UDP probes every 10 ms (48,000 bps) forward + echo return.
        "flows": [
            {
                "flow_id": 1,
                "flow_type": "BULK",
                "protocol": "udp",
                "src": "GS_VICTORIA",
                "dst": "GS_SEATTLE",
                "start_time": 0.1,
                "end_time": duration_s - 0.5,
                "packet_size_bytes": 60,
                "data_rate_bps": 48_000,
            },
            {
                "flow_id": 2,
                "flow_type": "BULK",
                "protocol": "udp",
                "src": "GS_SEATTLE",
                "dst": "GS_VICTORIA",
                "start_time": 0.1,
                "end_time": duration_s - 0.5,
                "packet_size_bytes": 60,
                "data_rate_bps": 48_000,
            },
        ],
    }


def _sample_explicit_topology(scenario: dict[str, Any]) -> dict[str, Any]:
    """Sample Skyfield orbital snapshots once so channel-parameter sweeps reuse geometry."""
    with tempfile.TemporaryDirectory(prefix="leo-topo-") as tmp:
        csv_path = Path(tmp) / "constellation.csv"
        generate_omm_csv(str(csv_path), **scenario["constellation"], epoch=scenario["epoch"])
        sats = get_satellite_data(csv_file=str(csv_path))
        sim = TopologySnapshots(
            sats,
            scenario["epoch"],
            LogicalConfig(**scenario["links"]),
            scenario["ground_stations"],
            scenario.get("orbital_start_s", 0.0),
        )
        step = scenario["step_s"]
        ticks = math.ceil(scenario["duration_s"] / step)
        for tick in range(ticks):
            sim.update_topology(tick * step)
        return {"nodes": sim.snapshots[0]["nodes"], "snapshots": sim.snapshots}


def _probe_runs(
    *,
    duration_s: float,
    seed: int,
    orbital_start_s: float,
    link_overrides: dict[str, Any] | None,
    cached_topology: dict[str, Any] | None,
) -> dict[str, Any]:
    """Run one ns-3 probe realization and return raw RTTs plus per-leg loss counts."""
    scenario = build_probe_scenario(
        duration_s=duration_s,
        seed=seed,
        orbital_start_s=orbital_start_s,
        link_overrides=link_overrides,
    )
    if cached_topology is not None:
        scenario["topology"] = deepcopy(cached_topology)
    with tempfile.TemporaryDirectory(prefix="leo-cal-") as tmp:
        res = run(scenario, Path(tmp), policy="propagation")

    fwd = [p for p in res["udp_packets"] if p["flow_id"] == 1]
    rev = [p for p in res["udp_packets"] if p["flow_id"] == 2]
    n_pairs = min(len(fwd), len(rev))
    rtts_ms: list[float] = []
    forward_lost = 0
    return_lost = 0
    for i in range(n_pairs):
        pf, pr = fwd[i], rev[i]
        if pf["status"] == "delivered" and pr["status"] == "delivered":
            rtts_ms.append((pf["delay_s"] + pr["delay_s"]) * 1000.0)
        else:
            if pf["status"] != "delivered":
                forward_lost += 1
            if pr["status"] != "delivered":
                return_lost += 1
    return {
        "seed": seed,
        "pair_count": n_pairs,
        "rtts_ms": rtts_ms,
        "forward_lost": forward_lost,
        "return_lost": return_lost,
    }


def _rtt_summary(rtts_ms: Iterable[float]) -> dict[str, float]:
    ordered = sorted(rtts_ms)
    if not ordered:
        raise RuntimeError("No probe pairs delivered during calibration run")
    mean_rtt = sum(ordered) / len(ordered)
    var_rtt = sum((x - mean_rtt) ** 2 for x in ordered) / len(ordered)
    return {
        "min_ms": round(ordered[0], 3),
        "p25_ms": round(percentile(ordered, 0.25) or 0.0, 3),
        "median_ms": round(percentile(ordered, 0.50) or 0.0, 3),
        "p75_ms": round(percentile(ordered, 0.75) or 0.0, 3),
        "p95_ms": round(percentile(ordered, 0.95) or 0.0, 3),
        "p99_ms": round(percentile(ordered, 0.99) or 0.0, 3),
        "max_ms": round(ordered[-1], 3),
        "mean_ms": round(mean_rtt, 3),
        "stddev_ms": round(math.sqrt(var_rtt), 3),
    }


def _summarize_probe_runs(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pool one or more probe realizations into a single matched-denominator summary.

    ``loss_rate_pct`` is the mean per-leg loss probability.  An IRTT probe has
    one uplink and one downlink crossing, so this is directly comparable to the
    empirical ``lost_probes / total`` rate.  ``pair_loss_rate_pct`` is retained
    only as a diagnostic: it counts a pair as lost when either leg is lost and
    therefore has a different denominator.
    """
    rtts = [x for r in runs for x in r["rtts_ms"]]
    n_pairs = sum(r["pair_count"] for r in runs)
    forward_lost = sum(r["forward_lost"] for r in runs)
    return_lost = sum(r["return_lost"] for r in runs)
    delivered_pairs = len(rtts)
    lost_pairs = n_pairs - delivered_pairs
    if n_pairs == 0:
        raise RuntimeError("No probe pairs were generated during calibration run")
    forward_pct = round((forward_lost / n_pairs) * 100.0, 4)
    return_pct = round((return_lost / n_pairs) * 100.0, 4)
    probe_pct = round(((forward_lost + return_lost) / (2.0 * n_pairs)) * 100.0, 4)
    return {
        "pair_count": n_pairs,
        "delivered_pairs": delivered_pairs,
        "loss_rate_pct": probe_pct,
        "forward_leg_loss_rate_pct": forward_pct,
        "return_leg_loss_rate_pct": return_pct,
        "pair_loss_rate_pct": round((lost_pairs / n_pairs) * 100.0, 4),
        # Backwards-compatible aliases for the old forward/return leg names.
        "uplink_loss_rate_pct": forward_pct,
        "downlink_loss_rate_pct": return_pct,
        "rtt_ms": _rtt_summary(rtts),
    }


def simulate_probe_metrics(
    *,
    duration_s: float = 40.0,
    seed: int = 101,
    orbital_start_s: float = 0.0,
    link_overrides: dict[str, Any] | None = None,
    cached_topology: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one compiled ns-3 Victoria <-> Seattle probe realization."""
    run_data = _probe_runs(
        duration_s=duration_s,
        seed=seed,
        orbital_start_s=orbital_start_s,
        link_overrides=link_overrides,
        cached_topology=cached_topology,
    )
    return _summarize_probe_runs([run_data])


def simulate_probe_ensemble(
    *,
    seeds: Sequence[int],
    duration_s: float = 40.0,
    orbital_start_s: float = 0.0,
    link_overrides: dict[str, Any] | None = None,
    cached_topology: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a multi-seed probe ensemble and pool RTT/loss observations."""
    seeds = tuple(int(s) for s in seeds)
    if not seeds:
        raise ValueError("At least one probe seed is required")
    runs = [
        _probe_runs(
            duration_s=duration_s,
            seed=seed,
            orbital_start_s=orbital_start_s,
            link_overrides=link_overrides,
            cached_topology=cached_topology,
        )
        for seed in seeds
    ]
    summary = _summarize_probe_runs(runs)
    summary["seeds"] = list(seeds)
    summary["per_seed"] = [_summarize_probe_runs([r]) for r in runs]
    return summary


def robust_target_statistics(
    samples: Sequence[Any], block_s: float = ROBUST_BLOCK_S
) -> dict[str, Any]:
    """Return block-wise robust RTT targets (median of per-block quantiles).

    The raw calibration split contains a transient handover tail.  Fitting a
    single p99 realization over-predicts held-out tails, so the fit target uses
    the median of per-block p95/p99/median values and the mean of block means.
    """
    if not samples:
        return {}
    start = samples[0].time_s
    end = samples[-1].time_s
    blocks: list[dict[str, float]] = []
    cursor = start
    while cursor <= end:
        sub = [s for s in samples if cursor <= s.time_s < cursor + block_s]
        if sub:
            stats = compute_statistics(sub)
            if stats.get("rtt_ms"):
                blocks.append(stats["rtt_ms"])
        cursor += block_s
    if not blocks:
        return {}

    def median_of(key: str) -> float:
        return round(percentile(sorted(b[key] for b in blocks), 0.5) or 0.0, 3)

    return {
        "block_s": block_s,
        "block_count": len(blocks),
        "min_ms": round(min(b["min_ms"] for b in blocks), 3),
        "median_ms": median_of("median_ms"),
        "p95_ms": median_of("p95_ms"),
        "p99_ms": median_of("p99_ms"),
        "mean_ms": round(sum(b["mean_ms"] for b in blocks) / len(blocks), 3),
    }


def _quantile_loss(sim_rtt: dict[str, float], target_rtt: dict[str, float]) -> float:
    return (
        abs(sim_rtt["min_ms"] - target_rtt["min_ms"]) * 0.5
        + abs(sim_rtt["median_ms"] - target_rtt["median_ms"]) * 2.0
        + abs(sim_rtt["p95_ms"] - target_rtt["p95_ms"]) * 1.5
        + abs(sim_rtt["p99_ms"] - target_rtt["p99_ms"]) * 1.0
        + abs(sim_rtt["mean_ms"] - target_rtt["mean_ms"]) * 1.0
    )


def fit_calibration_parameters(calibration_csv: Path) -> dict[str, Any]:
    """Fit observable simulator parameters against calibration_csv using ns-3."""
    samples = LensLoader(calibration_csv).load()
    cal_stats = compute_statistics(samples)
    raw_target_rtt = cal_stats["rtt_ms"]
    robust_target = robust_target_statistics(samples)
    # Fit against robust block-wise targets; keep the raw realization for provenance.
    target_rtt = {
        **raw_target_rtt,
        "min_ms": robust_target.get("min_ms", raw_target_rtt["min_ms"]),
        "median_ms": robust_target.get("median_ms", raw_target_rtt["median_ms"]),
        "p95_ms": robust_target.get("p95_ms", raw_target_rtt["p95_ms"]),
        "p99_ms": robust_target.get("p99_ms", raw_target_rtt["p99_ms"]),
        "mean_ms": robust_target.get("mean_ms", raw_target_rtt["mean_ms"]),
    }

    # 1. Measure uncalibrated simulator geometric RTT baseline.
    fit_duration_s = 20.0
    baseline_scenario = build_probe_scenario(duration_s=fit_duration_s, seed=101, orbital_start_s=0.0)
    baseline_topo = _sample_explicit_topology(baseline_scenario)
    baseline_sim = simulate_probe_metrics(
        duration_s=fit_duration_s, seed=101, orbital_start_s=0.0, cached_topology=baseline_topo
    )
    base_min_rtt = baseline_sim["rtt_ms"]["min_ms"]

    # 4 UDLs per round-trip (Victoria->Sat, Sat->Seattle, Seattle->Sat, Sat->Victoria).
    excess_floor_ms = max(0.0, target_rtt["min_ms"] - base_min_rtt)
    fitted_access_delay_s = round((excess_floor_ms / 4.0) / 1000.0, 6)

    # 2. Per-UDL directional loss.  The empirical uplink/downlink rates are
    # marginal per-probe probabilities (one crossing of each per IRTT probe),
    # so they are applied directly to the corresponding UDL direction.  The
    # simulated probe loss is the mean of the forward and return leg loss,
    # matching the empirical lost_probes/total denominator.
    up_loss = max(0.0, min(0.25, cal_stats["uplink_loss_rate_pct"] / 100.0))
    down_loss = max(0.0, min(0.25, cal_stats["downlink_loss_rate_pct"] / 100.0))

    # Empirical outage gap upper tail from 10 ms IRTT trace (rounded to 0.05 s minimum).
    gap_s = cal_stats.get("max_outage_duration_s", 0.08)
    fitted_acq_s = round(max(0.05, min(0.30, gap_s)), 3)

    # Pre-sample fitted orbital geometry once for ns-3 channel parameter search.
    fitted_topo = _sample_explicit_topology(
        build_probe_scenario(
            duration_s=fit_duration_s,
            seed=101,
            orbital_start_s=0.0,
            link_overrides={"ground_acquisition_s": fitted_acq_s},
        )
    )

    # 3. Coordinate search over (ground_jitter_median_s, ground_jitter_sigma) running ns-3.
    # Analytical starting point: 4 independent log-normal draws sum to ~target_excess_median.
    excess_med_s = max(0.0005, (target_rtt["median_ms"] - target_rtt["min_ms"]) / 1000.0)
    best_med = round(excess_med_s / 5.2, 6)
    best_sig = 0.90
    best_score = math.inf
    best_sim = baseline_sim

    def score_overrides(j_med: float, j_sig: float) -> tuple[float, dict[str, Any]]:
        overrides = {
            "ground_access_delay_s": fitted_access_delay_s,
            "ground_jitter_median_s": j_med,
            "ground_jitter_sigma": j_sig,
            "ground_jitter_step_s": 0.02,
            "ground_uplink_loss_rate": up_loss,
            "ground_downlink_loss_rate": down_loss,
            "ground_acquisition_s": fitted_acq_s,
        }
        sim = simulate_probe_metrics(
            duration_s=fit_duration_s,
            seed=101,
            orbital_start_s=0.0,
            link_overrides=overrides,
            cached_topology=fitted_topo,
        )
        return _quantile_loss(sim["rtt_ms"], target_rtt), sim

    med_candidates = sorted({round(best_med * f, 6) for f in (0.6, 0.8, 1.0, 1.2, 1.4)})
    sig_candidates = (0.6, 0.8, 1.0, 1.2)

    for j_med in med_candidates:
        score, sim = score_overrides(j_med, best_sig)
        if score < best_score:
            best_score, best_med, best_sim = score, j_med, sim

    for j_sig in sig_candidates:
        score, sim = score_overrides(best_med, j_sig)
        if score < best_score:
            best_score, best_sig, best_sim = score, j_sig, sim

    # Fine local refinement around the best pair.
    for factor in (0.9, 1.0, 1.1):
        j_med = round(best_med * factor, 6)
        score, sim = score_overrides(j_med, best_sig)
        if score < best_score:
            best_score, best_med, best_sim = score, j_med, sim
    for factor in (0.9, 1.0, 1.1):
        j_sig = round(best_sig * factor, 6)
        score, sim = score_overrides(best_med, j_sig)
        if score < best_score:
            best_score, best_sig, best_sim = score, j_sig, sim

    return {
        "version": CALIBRATION_VERSION,
        "calibration_name": "LENS Victoria -> Seattle (sttlwax1) Starlink rev3_proto2",
        "source_split": calibration_csv.name,
        "source_sha256": hashlib.sha256(calibration_csv.read_bytes()).hexdigest(),
        "sample_count": len(samples),
        "loss_semantics": {
            "empirical": "uplink/downlink are per-probe marginal loss probabilities (one crossing each per IRTT probe)",
            "simulated": "ground_uplink_loss_rate/ground_downlink_loss_rate apply per UDL direction; loss_rate_pct is the mean of forward and return leg loss",
            "matched_denominator": "simulated loss_rate_pct vs empirical lost_probes/total",
            "removed": "the v1.0.0 / 2.0 divisor and pair-loss denominator",
        },
        "observable_parameters": {
            "ground_acquisition_s": fitted_acq_s,
            "ground_hysteresis_deg": 0.5,
            "ground_min_dwell_s": 0.5,
            "ground_access_delay_s": fitted_access_delay_s,
            "ground_jitter_median_s": best_med,
            "ground_jitter_sigma": best_sig,
            "ground_jitter_step_s": 0.02,
            "ground_uplink_loss_rate": round(up_loss, 6),
            "ground_downlink_loss_rate": round(down_loss, 6),
            "empirical_rtt_ms": raw_target_rtt,
            "robust_fit_target_rtt_ms": target_rtt,
            "robust_block_statistics": robust_target,
            "empirical_loss_rate_pct": cal_stats["loss_rate_pct"],
            "empirical_uplink_loss_rate_pct": cal_stats["uplink_loss_rate_pct"],
            "empirical_downlink_loss_rate_pct": cal_stats["downlink_loss_rate_pct"],
            "uncalibrated_sim_rtt_ms": baseline_sim["rtt_ms"],
            "calibrated_fit_sim_rtt_ms": best_sim["rtt_ms"],
            "calibrated_fit_sim_loss_rate_pct": best_sim["loss_rate_pct"],
        },
        "simulation_overrides": {
            "links": {
                "ground_acquisition_s": fitted_acq_s,
                "ground_hysteresis_deg": 0.5,
                "ground_min_dwell_s": 0.5,
                "ground_access_delay_s": fitted_access_delay_s,
                "ground_jitter_median_s": best_med,
                "ground_jitter_sigma": best_sig,
                "ground_jitter_step_s": 0.02,
                "ground_uplink_loss_rate": round(up_loss, 6),
                "ground_downlink_loss_rate": round(down_loss, 6),
            }
        },
        "architectural_limits": [
            "Fitted strictly on observable Victoria -> Seattle (sttlwax1) endpoint RTT and directional loss.",
            "Does not infer internal Starlink ISL queues, beam scheduling algorithms, or proprietary gateway routing.",
            "Constellation shell (10x20 at 550 km, 53 deg) is a synthetic Walker proxy rather than live Starlink TLE snapshots.",
            "Validates clear-sky / winter trace conditions (2026-01-15 00:00 UTC); heavy rain fade or congested scenarios are outside fit scope.",
        ],
    }


def evaluate_gate(errors: dict[str, float]) -> dict[str, Any]:
    """Apply the explicit held-out acceptance gate to a set of error metrics."""
    checks = {key: bool(errors[key] <= limit) for key, limit in GATE_THRESHOLDS.items()}
    return {
        "thresholds": dict(GATE_THRESHOLDS),
        "checks": checks,
        "passed": all(checks.values()),
    }


def evaluate_against_split(
    artifact: dict[str, Any],
    split_csv: Path,
    *,
    seeds: Sequence[int] | None = None,
    seed: int = 202,
    orbital_start_s: float,
    duration_s: float = 60.0,
) -> dict[str, Any]:
    """Compare uncalibrated and calibrated ns-3 ensembles against a held-out empirical split."""
    samples = LensLoader(split_csv).load()
    emp = compute_statistics(samples)
    emp_rtt = emp["rtt_ms"]
    if seeds is None:
        seeds = (seed, seed + 1, seed + 2)
    seeds = tuple(int(s) for s in seeds)

    uncal_sim = simulate_probe_ensemble(
        seeds=seeds,
        duration_s=duration_s,
        orbital_start_s=orbital_start_s,
    )
    cal_sim = simulate_probe_ensemble(
        seeds=seeds,
        duration_s=duration_s,
        orbital_start_s=orbital_start_s,
        link_overrides=artifact["simulation_overrides"]["links"],
    )

    def errors(sim: dict[str, Any]) -> dict[str, float]:
        sr = sim["rtt_ms"]
        return {
            "min_rtt_error_ms": round(abs(sr["min_ms"] - emp_rtt["min_ms"]), 3),
            "median_rtt_error_ms": round(abs(sr["median_ms"] - emp_rtt["median_ms"]), 3),
            "p95_rtt_error_ms": round(abs(sr["p95_ms"] - emp_rtt["p95_ms"]), 3),
            "p99_rtt_error_ms": round(abs(sr["p99_ms"] - emp_rtt["p99_ms"]), 3),
            "mean_rtt_error_ms": round(abs(sr["mean_ms"] - emp_rtt["mean_ms"]), 3),
            "loss_rate_error_pct": round(abs(sim["loss_rate_pct"] - emp["loss_rate_pct"]), 4),
        }

    cal_err = errors(cal_sim)
    gate = evaluate_gate(cal_err)
    return {
        "split_file": split_csv.name,
        "split_sha256": hashlib.sha256(split_csv.read_bytes()).hexdigest(),
        "empirical_sample_count": len(samples),
        "simulated_probe_pairs": cal_sim["pair_count"],
        "seeds": list(seeds),
        "empirical_rtt_ms": emp_rtt,
        "empirical_loss_rate_pct": emp["loss_rate_pct"],
        "empirical_uplink_loss_rate_pct": emp["uplink_loss_rate_pct"],
        "empirical_downlink_loss_rate_pct": emp["downlink_loss_rate_pct"],
        "uncalibrated_sim": uncal_sim,
        "calibrated_sim": cal_sim,
        "uncalibrated_errors": errors(uncal_sim),
        "calibrated_errors": cal_err,
        "validation_gate": gate,
        "validation_passed": gate["passed"],
    }


def benchmark_windows(
    artifact: dict[str, Any],
    windows_dir: Path,
    *,
    seeds: Sequence[int] | None = None,
    duration_s: float = 60.0,
    include_w0: bool = False,
) -> dict[str, Any]:
    """Evaluate the frozen artifact against untouched 10-minute windows (w1-w5)."""
    windows_dir = Path(windows_dir)
    reports: list[dict[str, Any]] = []
    skipped: list[str] = []
    for path in sorted(windows_dir.glob("w*.csv")):
        if not include_w0 and path.stem == "w0":
            skipped.append(path.stem)
            continue
        # Each window starts at its own trace time; use the window index as a
        # deterministic orbital phase offset so the proxy geometry is not
        # identical across windows.
        try:
            index = int(path.stem.lstrip("w"))
        except ValueError:
            index = len(reports)
        report = evaluate_against_split(
            artifact,
            path,
            seeds=seeds,
            orbital_start_s=float(index * 600),
            duration_s=duration_s,
        )
        reports.append(report)
    passed = sum(1 for r in reports if r["validation_passed"])
    return {
        "windows_dir": str(windows_dir),
        "window_count": len(reports),
        "passed_count": passed,
        "all_passed": bool(reports) and passed == len(reports),
        "skipped": skipped,
        "reports": reports,
    }


def export_calibration(
    calibration_csv: Path,
    validation_csv: Path,
    test_csv: Path,
    output_file: Path,
    *,
    windows_dir: Path | None = None,
    seeds: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Fit on calibration_csv, validate on validation_csv + test_csv, and export frozen artifact."""
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    fitted = fit_calibration_parameters(calibration_csv)
    val_report = evaluate_against_split(
        fitted, validation_csv, seeds=seeds, seed=202, orbital_start_s=360.0, duration_s=25.0
    )
    test_report = evaluate_against_split(
        fitted, test_csv, seeds=seeds, seed=303, orbital_start_s=480.0, duration_s=25.0
    )

    artifact = {
        **fitted,
        "validation_report": val_report,
        "test_report": test_report,
    }
    if windows_dir is not None:
        artifact["window_benchmarks"] = benchmark_windows(
            artifact, windows_dir, seeds=seeds, duration_s=25.0
        )
    digest = hashlib.sha256(
        (json.dumps(artifact, sort_keys=True, indent=2) + "\n").encode("utf-8")
    ).hexdigest()
    artifact["calibration_sha256"] = digest
    verify_calibration_hash(artifact)
    output_file.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return artifact


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data/measurements/lens")
    parser.add_argument("--output", type=Path, default=CALIBRATION_PATH)
    parser.add_argument(
        "--windows-dir",
        type=Path,
        default=REPO_ROOT / "data/measurements/lens/windows",
        help="Optional directory of untouched w1-w5 CSVs for held-out benchmarking.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Probe seeds for held-out ensembles (default: seed, seed+1, seed+2).",
    )
    parser.add_argument(
        "--skip-fit",
        action="store_true",
        help="Evaluate an existing artifact instead of re-fitting.",
    )
    args = parser.parse_args()

    if args.skip_fit:
        from packet_backend.calibration import load_calibration

        artifact = load_calibration(args.output)
        windows = args.windows_dir if args.windows_dir.exists() else None
        if windows is not None:
            artifact["window_benchmarks"] = benchmark_windows(
                artifact, windows, seeds=args.seeds, duration_s=25.0
            )
            artifact.pop("calibration_sha256", None)
            artifact["calibration_sha256"] = hashlib.sha256(
                (json.dumps(artifact, sort_keys=True, indent=2) + "\n").encode("utf-8")
            ).hexdigest()
            verify_calibration_hash(artifact)
            args.output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
            print(f"Updated {args.output}")
        print(json.dumps(artifact.get("window_benchmarks", {}), indent=2)[:4000])
        raise SystemExit(0)

    windows = args.windows_dir if args.windows_dir.exists() else None
    result = export_calibration(
        args.data_dir / "calibration.csv",
        args.data_dir / "validation.csv",
        args.data_dir / "test.csv",
        args.output,
        windows_dir=windows,
        seeds=args.seeds,
    )
    print(f"Exported {args.output} (v{result['version']})")
    print("Overrides:", json.dumps(result["simulation_overrides"]["links"], indent=2))
    print(
        "Validation errors (uncal -> cal):",
        result["validation_report"]["uncalibrated_errors"],
        "->",
        result["validation_report"]["calibrated_errors"],
    )
    print(
        "Test errors       (uncal -> cal):",
        result["test_report"]["uncalibrated_errors"],
        "->",
        result["test_report"]["calibrated_errors"],
    )
    print("Validation passed:", result["validation_report"]["validation_passed"])
    print("Test passed      :", result["test_report"]["validation_passed"])
    if "window_benchmarks" in result:
        print(
            "Window benchmarks:",
            result["window_benchmarks"]["passed_count"],
            "/",
            result["window_benchmarks"]["window_count"],
            "passed",
        )
