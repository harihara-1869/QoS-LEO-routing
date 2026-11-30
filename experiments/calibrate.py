"""Fit and validate simulator ground/access parameters against real LENS IRTT splits.

Uses the compiled ns-3 packet engine on a matched Victoria -> Seattle probe
topology to fit observable access-layer parameters on the calibration split
only, then evaluates held-out error on validation.csv and test.csv (comparing
uncalibrated vs. calibrated simulator accuracy).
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
from typing import Any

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


def simulate_probe_metrics(
    *,
    duration_s: float = 40.0,
    seed: int = 101,
    orbital_start_s: float = 0.0,
    link_overrides: dict[str, Any] | None = None,
    cached_topology: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run compiled ns-3 on the Victoria <-> Seattle path and summarize echo RTT + loss."""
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
    lost_pairs = 0
    fwd_lost = 0
    rev_lost = 0
    for i in range(n_pairs):
        pf, pr = fwd[i], rev[i]
        if pf["status"] == "delivered" and pr["status"] == "delivered":
            rtts_ms.append((pf["delay_s"] + pr["delay_s"]) * 1000.0)
        else:
            lost_pairs += 1
            if pf["status"] != "delivered":
                fwd_lost += 1
            if pr["status"] != "delivered":
                rev_lost += 1

    rtts_sorted = sorted(rtts_ms)
    if not rtts_sorted:
        raise RuntimeError("No probe pairs delivered during calibration run")
    mean_rtt = sum(rtts_sorted) / len(rtts_sorted)
    var_rtt = sum((x - mean_rtt) ** 2 for x in rtts_sorted) / len(rtts_sorted)
    return {
        "pair_count": n_pairs,
        "delivered_pairs": len(rtts_sorted),
        "loss_rate_pct": round((lost_pairs / n_pairs) * 100.0, 4),
        "uplink_loss_rate_pct": round((fwd_lost / n_pairs) * 100.0, 4),
        "downlink_loss_rate_pct": round((rev_lost / n_pairs) * 100.0, 4),
        "rtt_ms": {
            "min_ms": round(rtts_sorted[0], 3),
            "p25_ms": round(percentile(rtts_sorted, 0.25) or 0.0, 3),
            "median_ms": round(percentile(rtts_sorted, 0.50) or 0.0, 3),
            "p75_ms": round(percentile(rtts_sorted, 0.75) or 0.0, 3),
            "p95_ms": round(percentile(rtts_sorted, 0.95) or 0.0, 3),
            "p99_ms": round(percentile(rtts_sorted, 0.99) or 0.0, 3),
            "max_ms": round(rtts_sorted[-1], 3),
            "mean_ms": round(mean_rtt, 3),
            "stddev_ms": round(math.sqrt(var_rtt), 3),
        },
    }


def _quantile_loss(sim_rtt: dict[str, float], target_rtt: dict[str, float]) -> float:
    return (
        abs(sim_rtt["min_ms"] - target_rtt["min_ms"]) * 0.5
        + abs(sim_rtt["median_ms"] - target_rtt["median_ms"]) * 2.0
        + abs(sim_rtt["p95_ms"] - target_rtt["p95_ms"]) * 1.5
        + abs(sim_rtt["p99_ms"] - target_rtt["p99_ms"]) * 1.0
    )


def fit_calibration_parameters(calibration_csv: Path) -> dict[str, Any]:
    """Fit observable simulator parameters against calibration_csv using ns-3."""
    samples = LensLoader(calibration_csv).load()
    cal_stats = compute_statistics(samples)
    target_rtt = cal_stats["rtt_ms"]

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

    # 2. Estimate directional UDL packet loss rates and empirical handover outage floor.
    # An echo probe crosses 2 uplink UDLs and 2 downlink UDLs per round-trip, so divide by 2.
    up_loss = max(0.0, min(0.25, (cal_stats["uplink_loss_rate_pct"] / 100.0) / 2.0))
    down_loss = max(0.0, min(0.25, (cal_stats["downlink_loss_rate_pct"] / 100.0) / 2.0))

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

    med_candidates = sorted({round(best_med * f, 6) for f in (0.65, 0.85, 1.0, 1.15)})
    sig_candidates = (0.75, 0.95, 1.15)

    for j_med in med_candidates:
        overrides = {
            "ground_access_delay_s": fitted_access_delay_s,
            "ground_jitter_median_s": j_med,
            "ground_jitter_sigma": best_sig,
            "ground_jitter_step_s": 0.02,
            "ground_uplink_loss_rate": up_loss,
            "ground_downlink_loss_rate": down_loss,
            "ground_acquisition_s": fitted_acq_s,
        }
        sim = simulate_probe_metrics(
            duration_s=fit_duration_s, seed=101, orbital_start_s=0.0, link_overrides=overrides, cached_topology=fitted_topo
        )
        score = _quantile_loss(sim["rtt_ms"], target_rtt)
        if score < best_score:
            best_score, best_med, best_sim = score, j_med, sim

    for j_sig in sig_candidates:
        overrides = {
            "ground_access_delay_s": fitted_access_delay_s,
            "ground_jitter_median_s": best_med,
            "ground_jitter_sigma": j_sig,
            "ground_jitter_step_s": 0.02,
            "ground_uplink_loss_rate": up_loss,
            "ground_downlink_loss_rate": down_loss,
            "ground_acquisition_s": fitted_acq_s,
        }
        sim = simulate_probe_metrics(
            duration_s=fit_duration_s, seed=101, orbital_start_s=0.0, link_overrides=overrides, cached_topology=fitted_topo
        )
        score = _quantile_loss(sim["rtt_ms"], target_rtt)
        if score < best_score:
            best_score, best_sig, best_sim = score, j_sig, sim

    # Fine local refinement around best_med
    for factor in (0.90, 1.0, 1.10):
        j_med = round(best_med * factor, 6)
        overrides = {
            "ground_access_delay_s": fitted_access_delay_s,
            "ground_jitter_median_s": j_med,
            "ground_jitter_sigma": best_sig,
            "ground_jitter_step_s": 0.02,
            "ground_uplink_loss_rate": up_loss,
            "ground_downlink_loss_rate": down_loss,
            "ground_acquisition_s": fitted_acq_s,
        }
        sim = simulate_probe_metrics(
            duration_s=fit_duration_s, seed=101, orbital_start_s=0.0, link_overrides=overrides, cached_topology=fitted_topo
        )
        score = _quantile_loss(sim["rtt_ms"], target_rtt)
        if score < best_score:
            best_score, best_med, best_sim = score, j_med, sim

    return {
        "version": "1.0.0",
        "calibration_name": "LENS Victoria -> Seattle (sttlwax1) Starlink rev3_proto2",
        "source_split": calibration_csv.name,
        "source_sha256": hashlib.sha256(calibration_csv.read_bytes()).hexdigest(),
        "sample_count": len(samples),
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
            "empirical_rtt_ms": target_rtt,
            "empirical_loss_rate_pct": cal_stats["loss_rate_pct"],
            "uncalibrated_sim_rtt_ms": baseline_sim["rtt_ms"],
            "calibrated_fit_sim_rtt_ms": best_sim["rtt_ms"],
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


def evaluate_against_split(
    artifact: dict[str, Any],
    split_csv: Path,
    *,
    seed: int,
    orbital_start_s: float,
    duration_s: float = 60.0,
) -> dict[str, Any]:
    """Compare uncalibrated and calibrated ns-3 runs against a held-out empirical split."""
    samples = LensLoader(split_csv).load()
    emp = compute_statistics(samples)
    emp_rtt = emp["rtt_ms"]

    uncal_sim = simulate_probe_metrics(
        duration_s=duration_s,
        seed=seed,
        orbital_start_s=orbital_start_s,
    )
    cal_sim = simulate_probe_metrics(
        duration_s=duration_s,
        seed=seed,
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
    return {
        "split_file": split_csv.name,
        "split_sha256": hashlib.sha256(split_csv.read_bytes()).hexdigest(),
        "empirical_sample_count": len(samples),
        "simulated_probe_pairs": cal_sim["pair_count"],
        "empirical_rtt_ms": emp_rtt,
        "empirical_loss_rate_pct": emp["loss_rate_pct"],
        "uncalibrated_sim": uncal_sim,
        "calibrated_sim": cal_sim,
        "uncalibrated_errors": errors(uncal_sim),
        "calibrated_errors": cal_err,
        "validation_passed": (
            cal_err["median_rtt_error_ms"] <= 3.0
            and cal_err["p95_rtt_error_ms"] <= 6.0
            and cal_err["loss_rate_error_pct"] <= 0.5
        ),
    }


def export_calibration(
    calibration_csv: Path,
    validation_csv: Path,
    test_csv: Path,
    output_file: Path,
) -> dict[str, Any]:
    """Fit on calibration_csv, validate on validation_csv + test_csv, and export frozen artifact."""
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    fitted = fit_calibration_parameters(calibration_csv)
    val_report = evaluate_against_split(fitted, validation_csv, seed=202, orbital_start_s=360.0, duration_s=25.0)
    test_report = evaluate_against_split(fitted, test_csv, seed=303, orbital_start_s=480.0, duration_s=25.0)

    artifact = {
        **fitted,
        "validation_report": val_report,
        "test_report": test_report,
    }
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
    args = parser.parse_args()

    result = export_calibration(
        args.data_dir / "calibration.csv",
        args.data_dir / "validation.csv",
        args.data_dir / "test.csv",
        args.output,
    )
    print(f"Exported {args.output}")
    print("Overrides:", json.dumps(result["simulation_overrides"]["links"], indent=2))
    print("Validation errors (uncal -> cal):", result["validation_report"]["uncalibrated_errors"], "->", result["validation_report"]["calibrated_errors"])
    print("Test errors       (uncal -> cal):", result["test_report"]["uncalibrated_errors"], "->", result["test_report"]["calibrated_errors"])
    print("Validation passed:", result["validation_report"]["validation_passed"])
