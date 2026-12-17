"""Reproducible evaluation harness for the paper results.

Produces the raw summary data for RESULTS.md:
  * multi-seed matched comparisons across all policies and four scenarios
  * a 1,000+ satellite / 50+ ground-station long-duration experiment
  * heuristic, NS-CRPO, SimplerRL, Linear Q and AM-DDQN ablations

Raw ns-3 artifacts are written to a scratch directory and deleted after the
summary metrics are extracted, so only compact JSON/CSV summaries are kept in
results/paper/.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import multiprocessing
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CLASSES = ("CONTROL", "REALTIME", "BULK")

CORE_POLICIES = [
    "propagation",
    "congestion",
    "qos_current",
    "lifetime",
    "queue_forecast",
    "predictive",
    "simpler_rl",
    "ns_crpo:results/learning_nscrpo/best_model.pt",
]
EXTRA_POLICIES = ["linear_q", "am_ddqn"]
DISPLAY_NAMES = {
    "propagation": "Propagation",
    "congestion": "Congestion",
    "qos_current": "QoS Current",
    "lifetime": "Lifetime",
    "queue_forecast": "Queue Forecast",
    "predictive": "Predictive",
    "simpler_rl": "Simpler RL",
    "ns_crpo": "NS-CRPO",
    "linear_q": "Linear Q",
    "am_ddqn": "AM-DDQN",
}

MULTI_SEED_SEEDS = [7, 19, 31, 43, 59]
MULTI_SEED_CASES = ["normal", "burst", "overload", "leo5"]
ABLATION_SEEDS = [7, 19, 31]
ABLATION_CASES = ["normal", "burst", "overload", "leo5"]
LARGE_SEED = 7
LARGE_DURATION = 20.0


def _thread_env():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


def _limit_torch_threads():
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass


def _phase_for_seed(seed: int) -> float:
    """Deterministic orbital phase offset so each replicate is distinct/matched."""
    return round(12.0 + ((seed * 7) % 45) + (seed % 5) * 0.1, 3)


def multi_seed_config(case: str, seed: int) -> dict:
    from packet_backend.calibration import apply_calibration
    from packet_backend.orbital_workloads import orbital_workload

    if case == "leo5":
        cfg = orbital_workload("normal", seed=seed)
        cfg["orbital_start_s"] = _phase_for_seed(seed)
        return apply_calibration(cfg, "lens_victoria_seattle_v1")
    if case not in ("normal", "burst", "overload"):
        raise ValueError(f"Unknown multi-seed case: {case}")
    cfg = orbital_workload(case, seed=seed)
    cfg["orbital_start_s"] = _phase_for_seed(seed)
    return cfg


def large_scale_config() -> dict:
    from packet_backend.orbital_workloads import STATIONS

    stations = [list(s) for s in STATIONS]
    idx = 0
    for lat in (-70, -50, -30, -10, 10, 30, 50, 70):
        for lon in (-150, -100, -50, 0, 50, 100, 150):
            stations.append([f"GS_G{idx:02d}", lat, lon, 0])
            idx += 1
    flow_specs = [
        ("CONTROL", "GS_INDIA", "GS_AUSTRALIA", 0.5, 128),
        ("REALTIME", "GS_INDIA", "GS_USA", 1.5, 800),
        ("BULK", "GS_USA", "GS_BRAZIL", 3.0, 1200),
        ("BULK", "GS_BRAZIL", "GS_AUSTRALIA", 3.0, 1200),
        ("BULK", "GS_INDIA", "GS_USA", 2.0, 1200),
    ]
    flows = []
    for fid, (ftype, src, dst, mbps, size) in enumerate(flow_specs, 1):
        flows.append(
            {
                "flow_id": fid,
                "flow_type": ftype,
                "protocol": "udp",
                "src": src,
                "dst": dst,
                "start_time": round(0.5 + 0.0001 * fid, 6),
                "end_time": LARGE_DURATION - 1.0,
                "packet_size_bytes": size,
                "data_rate_bps": int(mbps * 1e6),
            }
        )
    return {
        "schema_version": 1,
        "epoch": "2025-01-01T00:00:00+00:00",
        "seed": LARGE_SEED,
        "duration_s": LARGE_DURATION,
        "orbital_start_s": 12.0,
        "step_s": 1.0,
        "control_interval_s": 0.5,
        "allow_ground_transit": False,
        "record_control_details": False,
        "constellation": {
            "n_planes": 20,
            "sats_per_plane": 50,
            "inclination": 53,
            "altitude_km": 550,
        },
        "links": {
            "isl_max_km": 5000,
            "min_elev_deg": 5,
            "iol_cone_deg": 60,
            "enable_iol": False,
            "isl_capacity_bps": 10_000_000,
            "ground_capacity_bps": 2_000_000,
            "ground_links_per_station": 2,
            "ground_beams_per_satellite": 2,
            "isl_terminals_per_satellite": 4,
            "ground_acquisition_s": 0.15,
            "isl_acquisition_s": 1.0,
            "ground_hysteresis_deg": 0.5,
            "ground_min_dwell_s": 0.5,
            "initial_links_ready": True,
        },
        "ground_stations": stations,
        "network": {"queue_packets": 40, "mtu_bytes": 9000, "ttl": 32},
        "qos": {},
        "flows": flows,
        "prediction": {
            "queue_horizon_s": 0.1,
            "orbital_horizon_s": 1.0,
            "orbital_step_s": 1.0,
            "link_guard_s": 0.05,
        },
    }


def telemetry_v2_for(policy_spec) -> bool:
    if isinstance(policy_spec, str):
        return policy_spec.split(":", 1)[0] in ("linear_q", "am_ddqn")
    if isinstance(policy_spec, dict):
        return (
            policy_spec.get("kind") in ("linear_q_ablation", "am_ddqn_fixed_split")
            or bool(policy_spec.get("telemetry_v2"))
        )
    return False


def policy_label(spec) -> str:
    if isinstance(spec, str):
        base = spec.split(":", 1)[0]
        return DISPLAY_NAMES.get(base, base)
    if isinstance(spec, dict):
        return spec.get("name") or spec.get("kind", "ablation")
    return getattr(spec, "name", str(spec))


def config_sha256(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def make_orbital(plan: dict, output: Path):
    if plan.get("topology_source") != "skyfield_sgp4":
        return None
    from constellation.omm import get_satellite_data
    from packet_backend.prediction import OrbitalForecaster

    source = plan["source_scenario"]
    return OrbitalForecaster(
        get_satellite_data(csv_file=output / "constellation.csv"),
        source["epoch"],
        source["links"],
        source["ground_stations"],
        plan["prediction"],
        orbital_start_s=source.get("orbital_start_s", 0),
        topology_step_s=source["step_s"],
    )


class ZeroPotentialPolicy:
    """NS-CRPO ablation: keep the symbolic decoder and forecasts, drop learned potentials."""

    def __init__(self, base, orbital, name="ns_crpo_zero_potentials"):
        import numpy as np

        self._np = np
        self.base = base
        self.orbital = orbital
        self.decoder = base.decoder
        self.name = name
        self.last_diagnostics = {"fallback_triggered": False}

    def reset(self):
        self.base.reset()
        self.decoder.reset()

    def __call__(self, observation):
        from packet_backend.controller import validate_routes

        forecasts = {}
        if self.orbital is not None:
            forecasts = {f["link_id"]: f for f in self.orbital.predict(observation)}
        potentials = self._np.zeros((len(observation["links"]), 3), dtype=self._np.float32)
        routes = self.decoder.decode(observation, potentials, forecasts)
        validate_routes(routes, observation)
        return routes


class FixedRealtimeSplitPolicy:
    """AM-DDQN ablation: keep the QoS Current tree and force one alternate share."""

    def __init__(self, share, name="am_ddqn_fixed_split", max_alternate_share=0.75):
        from packet_backend.learning.multipath import AMDDNNPathDecoder

        self.share = float(share)
        self.name = name
        self.decoder = AMDDNNPathDecoder(max_alternate_share=float(max_alternate_share))
        self.inference_seconds = 0.0
        self.last_diagnostics = {}

    @property
    def flow_splits(self):
        return self.decoder.flow_splits

    @property
    def scheduler_weights(self):
        return None

    def reset(self):
        self.decoder.reset()
        self.last_diagnostics = {}

    def __call__(self, observation):
        routes = self.decoder.decode(observation, [self.share])
        self.last_diagnostics = dict(self.decoder.last_diagnostics)
        return routes


def build_policy(spec, plan: dict, output: Path):
    if callable(spec):
        return spec
    if isinstance(spec, dict):
        kind = spec.get("kind")
        if kind == "linear_q_ablation":
            from packet_backend.learning.linear_q import LinearQPolicy

            checkpoint = (
                None
                if spec.get("untrained")
                else ROOT / spec.get("checkpoint", "models/linear_q/checkpoint.json")
            )
            orbital = None if spec.get("no_orbital") else make_orbital(plan, output)
            policy = LinearQPolicy(
                weight_file=checkpoint,
                orbital_forecaster=orbital,
                prediction_config=plan.get("prediction", {}),
            )
            policy.name = spec.get("name", "linear_q_ablation")
            return policy
        if kind == "am_ddqn_fixed_split":
            return FixedRealtimeSplitPolicy(
                spec["share"],
                spec.get("name", "am_ddqn_fixed_split"),
                max_alternate_share=spec.get("max_alternate_share", 0.75),
            )
        if kind == "simpler_rl_weights":
            import numpy as np
            from packet_backend.learning.simpler_rl import SimplerRLPolicy

            policy = SimplerRLPolicy()
            policy.weights = np.asarray(spec["weights"], dtype=np.float32)
            policy.name = spec.get("name", "simpler_rl_candidate")
            return policy
        if kind == "simpler_rl_default":
            from packet_backend.learning.simpler_rl import SimplerRLPolicy

            return SimplerRLPolicy()
        if kind == "simpler_rl_trained":
            from packet_backend.learning.simpler_rl import SimplerRLPolicy

            return SimplerRLPolicy(weight_file=ROOT / spec.get("path", "results/simpler_rl/checkpoint.json"))
        if kind == "predictive_ablation":
            from packet_backend.predictive import PredictivePolicy

            cfg = deepcopy(plan["prediction"])
            if spec.get("change_penalty_s") is not None:
                cfg["change_penalty_s"] = float(spec["change_penalty_s"])
            orbital = None if spec.get("no_orbital") else make_orbital(plan, output)
            policy = PredictivePolicy(
                "predictive", cfg, orbital, safeguards=bool(spec.get("safeguards", True))
            )
            policy.name = spec.get("name", "predictive_ablation")
            return policy
        if kind == "ns_crpo_ablation":
            from packet_backend.learning.policy_adapter import LearnedPolicy

            orbital = None if spec.get("no_orbital") else make_orbital(plan, output)
            policy = LearnedPolicy(
                spec.get("checkpoint", "results/learning_nscrpo/best_model.pt"),
                plan.get("prediction", {}) if plan else {},
                orbital,
                strict=True,
                name=spec.get("name", "ns_crpo_ablation"),
            )
            if spec.get("zero_potentials"):
                return ZeroPotentialPolicy(policy, orbital, spec.get("name", "ns_crpo_zero_potentials"))
            if spec.get("change_penalty_s") is not None:
                policy.decoder.change_penalty_s = float(spec["change_penalty_s"])
            return policy
        raise ValueError(f"Unknown policy spec: {spec}")
    from packet_backend.controller import resolve_policy

    return resolve_policy(spec, plan, output)


def _percentile(values, fraction):
    from packet_backend.results import percentile

    return percentile(values, fraction)


def extract_metrics(result: dict, plan: dict) -> dict:
    qos = result.get("qos") or {}
    classes = qos.get("classes", {})

    def cls(name, key, default=0.0):
        value = classes.get(name, {}).get(key)
        return default if value is None else value

    generated = sum(cls(name, "generated") for name in CLASSES)
    delivered = sum(cls(name, "delivered") for name in CLASSES)
    dropped = sum(cls(name, "dropped") for name in CLASSES)
    packets = result.get("udp_packets", [])
    delays = [
        p["delay_s"]
        for p in packets
        if p.get("status") == "delivered" and p.get("delay_s") is not None
    ]

    def pct(num, den):
        return (100.0 * num / den) if den else None

    def ms(value):
        return None if value is None else 1000.0 * value

    return {
        "generated": generated,
        "delivered": delivered,
        "dropped": dropped,
        "overall_pdr_pct": pct(delivered, generated),
        "control_on_time_pct": cls("CONTROL", "deadline_success_rate_pct"),
        "realtime_on_time_pct": cls("REALTIME", "deadline_success_rate_pct"),
        "control_pdr_pct": pct(cls("CONTROL", "delivered"), cls("CONTROL", "generated")),
        "realtime_pdr_pct": pct(cls("REALTIME", "delivered"), cls("REALTIME", "generated")),
        "bulk_goodput_kbps": cls("BULK", "goodput_bps") / 1000.0,
        "control_mean_latency_ms": ms(cls("CONTROL", "delay_mean_s", None)),
        "control_p95_latency_ms": ms(cls("CONTROL", "delay_p95_s", None)),
        "realtime_mean_latency_ms": ms(cls("REALTIME", "delay_mean_s", None)),
        "realtime_p95_latency_ms": ms(cls("REALTIME", "delay_p95_s", None)),
        "realtime_p99_latency_ms": ms(cls("REALTIME", "delay_p99_s", None)),
        "bulk_mean_latency_ms": ms(cls("BULK", "delay_mean_s", None)),
        "bulk_p95_latency_ms": ms(cls("BULK", "delay_p95_s", None)),
        "overall_mean_latency_ms": ms(statistics.mean(delays)) if delays else None,
        "overall_p95_latency_ms": ms(_percentile(delays, 0.95)),
        "bulk_jain": qos.get("bulk_jain_active_goodput"),
        "route_churn": sum(int(f.get("route_changes", 0) or 0) for f in result.get("flows", [])),
        "fallback_count": len((result.get("prediction") or {}).get("fallbacks", []) or []),
        "engine_protocol": result.get("engine_protocol"),
    }


def compute_window_metrics(result: dict, plan: dict, windows: int = 4) -> list[dict]:
    duration = float(plan["duration_s"])
    flow_meta = {f["id"]: f for f in plan["flows"]}
    packets = result.get("udp_packets", [])
    churn_times = []
    for flow in result.get("flows", []):
        history = flow.get("computed_route_history") or []
        for previous, current in zip(history, history[1:]):
            if previous.get("path") != current.get("path"):
                churn_times.append(float(current["time_s"]))
    rows = []
    for index in range(windows):
        start = duration * index / windows
        end = duration * (index + 1) / windows
        cohort = [p for p in packets if start <= float(p["created_s"]) < end]
        generated = len(cohort)
        delivered = sum(1 for p in cohort if p.get("status") == "delivered")

        def class_rows(class_id):
            return [p for p in cohort if int(flow_meta[p["flow_id"]]["class_id"]) == class_id]

        def on_time(rows):
            hits = 0
            for packet in rows:
                deadline = flow_meta[packet["flow_id"]].get("deadline_s")
                delay = packet.get("delay_s")
                if (
                    packet.get("status") == "delivered"
                    and deadline is not None
                    and delay is not None
                    and float(delay) <= float(deadline) + 1e-9
                ):
                    hits += 1
            return (100.0 * hits / len(rows)) if rows else None

        control_rows = class_rows(0)
        realtime_rows = class_rows(1)
        bulk_rows = class_rows(2)
        bulk_bytes = sum(
            int(p["size_bytes"]) for p in bulk_rows if p.get("status") == "delivered"
        )
        delays = [
            float(p["delay_s"])
            for p in cohort
            if p.get("status") == "delivered" and p.get("delay_s") is not None
        ]
        rows.append(
            {
                "window_start_s": round(start, 3),
                "window_end_s": round(end, 3),
                "generated": generated,
                "overall_pdr_pct": (100.0 * delivered / generated) if generated else None,
                "control_on_time_pct": on_time(control_rows),
                "realtime_on_time_pct": on_time(realtime_rows),
                "realtime_pdr_pct": (
                    100.0
                    * sum(1 for p in realtime_rows if p.get("status") == "delivered")
                    / len(realtime_rows)
                )
                if realtime_rows
                else None,
                "bulk_goodput_kbps": bulk_bytes * 8.0 / (end - start) / 1000.0,
                "mean_latency_ms": (1000.0 * statistics.mean(delays)) if delays else None,
                "p95_latency_ms": (1000.0 * _percentile(delays, 0.95)) if delays else None,
                "route_churn": sum(1 for t in churn_times if start <= t < end),
            }
        )
    return rows


def _read_routing_timing(output: Path) -> dict:
    path = output / "routing_timing.json"
    if not path.exists():
        return {}
    try:
        rows = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    decisions = [
        float(r["decision_seconds"]) for r in rows if r.get("decision_seconds") is not None
    ]
    inference = [
        float(r["inference_seconds"])
        for r in rows
        if r.get("inference_seconds") is not None
    ]

    def ms_stats(values):
        if not values:
            return {"mean_ms": None, "p95_ms": None}
        return {
            "mean_ms": 1000.0 * statistics.mean(values),
            "p95_ms": 1000.0 * _percentile(values, 0.95),
        }

    return {
        "decisions": len(rows),
        "decision": ms_stats(decisions),
        "inference": ms_stats(inference),
    }


def run_one(task: dict) -> dict:
    _thread_env()
    _limit_torch_threads()

    from packet_backend.build import build_engine
    from packet_backend.controller import execute, policy_name
    from packet_backend.prediction_metrics import summarize_predictions
    from packet_backend.qos_metrics import summarize_qos
    from packet_backend.results import summarize
    from packet_backend.scenario import prepare

    output = Path(task["output"])
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True, exist_ok=True)
    config = task["config"]
    telemetry_v2 = bool(task.get("telemetry_v2", False))
    start_all = time.time()
    try:
        if task.get("template"):
            template = Path(task["template"])
            for name in ("engine.plan", "prepared.json", "constellation.csv"):
                if (template / name).exists():
                    shutil.copy2(template / name, output / name)
            plan = json.loads((output / "prepared.json").read_text())
            prepare_seconds = 0.0
        else:
            t0 = time.time()
            with contextlib.redirect_stdout(io.StringIO()):
                plan = prepare(config, output, class_routing=True, telemetry_v2=telemetry_v2)
            prepare_seconds = time.time() - t0
            (output / "scenario.json").write_text(json.dumps(config, indent=2) + "\n")

        binary = Path(task["binary"]) if task.get("binary") else build_engine()
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            policy = build_policy(task["policy"], plan, output)
        resolve_seconds = time.time() - t0

        t0 = time.time()
        control = execute(binary, plan, output, policy, timeout_s=task.get("timeout_s", 900))
        execute_wall = time.time() - t0

        result = summarize(plan, output, control)
        if plan.get("qos"):
            result["qos"] = summarize_qos(plan, result)
        if plan.get("class_routing"):
            result["prediction"] = summarize_predictions(control["observations"], plan["prediction"])
            result["qos"]["fallback_decisions"] = result["prediction"]["fallbacks"]
        result["routing_policy"] = policy_name(policy)
        result["engine_protocol"] = (output / "engine.plan").read_text().splitlines()[0].split()[0]
        if control.get("terminal") is not None:
            result["terminal_flow_telemetry"] = control["terminal"]["flow_telemetry"]

        metrics = extract_metrics(result, plan)
        metrics.update(
            {
                "policy_label": policy_label(task["policy"]),
                "routing_policy": result["routing_policy"],
                "prepare_seconds": prepare_seconds,
                "resolve_seconds": resolve_seconds,
                "execute_wall_seconds": execute_wall,
                "total_seconds": time.time() - start_all,
                "controller_wall_seconds": control.get("controller_wall_seconds"),
                "timing": _read_routing_timing(output),
                "checkpoint_sha256": (
                    getattr(policy, "checkpoint_path", None)
                    and hashlib.sha256(Path(policy.checkpoint_path).read_bytes()).hexdigest()
                ),
            }
        )
        if task.get("windows"):
            metrics["windows"] = compute_window_metrics(result, plan, int(task["windows"]))
        if task.get("measure_memory"):
            import resource

            metrics["worker_peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
            metrics["engine_peak_rss_mb"] = (
                resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
            )
        metrics["failed"] = False
    except Exception as exc:  # recorded as a result, not silently dropped
        metrics = {
            "failed": True,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "policy_label": policy_label(task["policy"]),
            "prepare_seconds": 0.0,
            "execute_wall_seconds": time.time() - start_all,
            "total_seconds": time.time() - start_all,
        }
    finally:
        if not task.get("keep_raw"):
            shutil.rmtree(output, ignore_errors=True)
    return metrics


def _ci95(values: list[float]) -> dict:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "ci95": None}
    mean = statistics.mean(clean)
    if len(clean) < 2:
        return {"n": len(clean), "mean": mean, "std": 0.0, "ci95": 0.0}
    std = statistics.stdev(clean)
    try:
        from scipy.stats import t as student_t

        half = float(student_t.ppf(0.975, len(clean) - 1)) * std / math.sqrt(len(clean))
    except Exception:
        half = 1.96 * std / math.sqrt(len(clean))
    return {"n": len(clean), "mean": mean, "std": std, "ci95": half}


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _scenario_metadata():
    from packet_backend.calibration import load_calibration

    calibration = load_calibration("lens_victoria_seattle_v1")
    return {
        "seeds": MULTI_SEED_SEEDS,
        "cases": MULTI_SEED_CASES,
        "seed_phase_rule": "orbital_start_s = 12 + ((seed*7) % 45) + (seed % 5)*0.1",
        "calibration": {
            "id": "lens_victoria_seattle_v1",
            "sha256": calibration.get("calibration_sha256"),
            "version": calibration.get("version"),
        },
    }


def _git_revision():
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        return None


def cmd_multi_seed(args) -> None:
    _thread_env()
    tmp_root = Path(tempfile.mkdtemp(prefix="paper-multi-", dir=args.scratch or None))
    binary = str(build_engine_cached())
    policies = CORE_POLICIES + EXTRA_POLICIES
    tasks, meta_rows = [], []
    configs = {}
    for case in MULTI_SEED_CASES:
        for seed in MULTI_SEED_SEEDS:
            config = multi_seed_config(case, seed)
            digest = config_sha256(config)
            configs[f"{case}_seed{seed}"] = config
            for spec in policies:
                slug = policy_label(spec).lower().replace(" ", "_").replace("-", "_")
                task = {
                    "config": config,
                    "policy": spec,
                    "telemetry_v2": telemetry_v2_for(spec),
                    "output": str(tmp_root / f"{case}_{seed}_{slug}"),
                    "binary": binary,
                }
                tasks.append(task)
                meta_rows.append(
                    {
                        "case": case,
                        "seed": seed,
                        "policy": policy_label(spec),
                        "policy_spec": spec if isinstance(spec, str) else str(spec),
                        "config_sha256": digest,
                    }
                )
    rows = []
    failures = []
    total = len(tasks)
    print(f"[multi-seed] {total} runs on {args.workers} workers", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = {pool.submit(run_one, task): meta for task, meta in zip(tasks, meta_rows)}
        done = 0
        for future in as_completed(futures):
            done += 1
            meta = futures[future]
            try:
                metrics = future.result()
            except Exception as exc:  # worker crashed
                metrics = {"failed": True, "error_type": type(exc).__name__, "error": str(exc)}
            row = {**meta, **metrics}
            if row.get("failed"):
                failures.append(row)
            else:
                rows.append(row)
            if done % 20 == 0 or done == total:
                print(f"[multi-seed] {done}/{total} done ({len(failures)} failures)", flush=True)
    shutil.rmtree(tmp_root, ignore_errors=True)

    metrics_keys = [
        "control_on_time_pct",
        "realtime_on_time_pct",
        "overall_pdr_pct",
        "realtime_pdr_pct",
        "bulk_goodput_kbps",
        "realtime_p95_latency_ms",
        "overall_p95_latency_ms",
        "bulk_jain",
        "route_churn",
        "execute_wall_seconds",
    ]
    summary = {}
    for policy in [policy_label(p) for p in policies]:
        policy_summary = {}
        for case in MULTI_SEED_CASES:
            subset = [r for r in rows if r["policy"] == policy and r["case"] == case]
            policy_summary[case] = {
                key: _ci95([r.get(key) for r in subset]) for key in metrics_keys
            }
        macro = {}
        for key in metrics_keys:
            per_seed = []
            for seed in MULTI_SEED_SEEDS:
                vals = [
                    r.get(key)
                    for r in rows
                    if r["policy"] == policy and r["seed"] == seed
                ]
                vals = [v for v in vals if v is not None]
                if vals:
                    per_seed.append(statistics.mean(vals))
            macro[key] = _ci95(per_seed)
        policy_summary["macro_across_cases"] = macro
        summary[policy] = policy_summary

    payload = {
        "generated_by": "experiments.paper_eval multi-seed",
        "git_revision": _git_revision(),
        "scenario": _scenario_metadata(),
        "policies": [policy_label(p) for p in policies],
        "core_policies": [policy_label(p) for p in CORE_POLICIES],
        "rows": rows,
        "failures": failures,
        "summary": summary,
    }
    out = ROOT / "results/paper"
    _write_json(out / "multi_seed.json", payload)
    _write_json(out / "scenarios/multi_seed_configs.json", configs)
    with (out / "multi_seed_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "case", "seed", "policy", "config_sha256", "generated", "delivered", "dropped",
            "control_on_time_pct", "realtime_on_time_pct", "overall_pdr_pct",
            "realtime_pdr_pct", "bulk_goodput_kbps", "realtime_mean_latency_ms",
            "realtime_p95_latency_ms", "overall_mean_latency_ms", "overall_p95_latency_ms",
            "bulk_jain", "route_churn", "fallback_count", "execute_wall_seconds",
            "controller_wall_seconds", "engine_protocol",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[multi-seed] wrote {out / 'multi_seed.json'} ({len(rows)} ok, {len(failures)} failed)")


def build_engine_cached() -> Path:
    from packet_backend.build import build_engine

    return build_engine()


def cmd_simpler_train(args) -> None:
    """Seeded search for SimplerRL linear weights on held-out-from-eval training seeds."""
    _thread_env()
    import numpy as np

    train_seed = args.train_seed
    validation_seed = args.validation_seed
    cases = ["normal", "burst", "overload"]
    rng = np.random.default_rng(202601)
    weights_list = [{"hop": 0.0, "delay": 1.0, "queue": 0.005, "drop": 0.1}]
    for _ in range(args.candidates - 1):
        weights_list.append(
            {
                "hop": float(rng.choice([0.0, 0.002, 0.005, 0.01, 0.02])),
                "delay": float(10 ** rng.uniform(-0.3, 0.45)),
                "queue": float(rng.choice([0.0, 0.001, 0.002, 0.005, 0.01, 0.02])),
                "drop": float(rng.choice([0.0, 0.02, 0.05, 0.1, 0.25, 0.5])),
            }
        )

    def vector(w):
        return [-w["hop"], -w["delay"], -w["queue"], -w["drop"]]

    def score(metrics):
        rt = metrics.get("realtime_on_time_pct") or 0.0
        ctrl = metrics.get("control_on_time_pct") or 0.0
        pdr = metrics.get("overall_pdr_pct") or 0.0
        bulk = metrics.get("bulk_goodput_kbps") or 0.0
        return 0.40 * rt + 0.25 * ctrl + 0.15 * pdr + 0.20 * min(bulk, 6000.0) / 60.0

    def run_candidates(indices, seed):
        tmp_root = Path(tempfile.mkdtemp(prefix="simpler-train-", dir=args.scratch or None))
        binary = str(build_engine_cached())
        tasks, meta = [], []
        for idx in indices:
            for case in cases:
                config = multi_seed_config(case, seed)
                spec = {
                    "kind": "simpler_rl_weights",
                    "weights": vector(weights_list[idx]),
                    "name": f"candidate_{idx}",
                }
                tasks.append(
                    {
                        "config": config,
                        "policy": spec,
                        "telemetry_v2": False,
                        "output": str(tmp_root / f"{idx}_{case}"),
                        "binary": binary,
                    }
                )
                meta.append((idx, case))
        rows = {}
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = [pool.submit(run_one, task) for task in tasks]
            for (idx, case), future in zip(meta, futures):
                try:
                    metrics = future.result()
                except Exception as exc:
                    metrics = {"failed": True, "error": str(exc)}
                rows[(idx, case)] = metrics
        shutil.rmtree(tmp_root, ignore_errors=True)
        return rows

    search_rows = run_candidates(list(range(len(weights_list))), train_seed)
    candidate_scores = {}
    for idx in range(len(weights_list)):
        val = []
        for case in cases:
            m = search_rows[(idx, case)]
            if not m.get("failed"):
                val.append(score(m))
        candidate_scores[idx] = statistics.mean(val) if val else float("-inf")
    ranked = sorted(candidate_scores, key=candidate_scores.get, reverse=True)
    top = ranked[: min(3, len(ranked))]
    validation_rows = run_candidates(top, validation_seed)
    validation_scores = {}
    for idx in top:
        vals = [score(validation_rows[(idx, case)]) for case in cases if not validation_rows[(idx, case)].get("failed")]
        validation_scores[idx] = statistics.mean(vals) if vals else float("-inf")
    best_idx = max(top, key=lambda i: validation_scores[i])
    best_weights = vector(weights_list[best_idx])
    checkpoint = {
        "name": "packet_backend.learning.simpler_rl",
        "weights": best_weights,
        "weights_mode": "frozen",
        "training": {
            "method": "seeded random search over linear edge-cost weights",
            "train_seed": train_seed,
            "validation_seed": validation_seed,
            "scenarios": cases,
            "objective": "0.40*realtime_on_time + 0.25*control_on_time + 0.15*overall_pdr + 0.20*min(bulk_goodput_kbps,6000)/60",
            "candidates": len(weights_list),
            "selected_candidate": best_idx,
            "selected_hyperparameters": weights_list[best_idx],
            "train_score": candidate_scores[best_idx],
            "validation_score": validation_scores[best_idx],
            "default_weights": [-0.0, -1.0, -0.005, -0.1],
            "default_train_score": candidate_scores.get(0),
            "default_validation_score": validation_scores.get(0),
        },
    }
    out_dir = ROOT / "results/simpler_rl"
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / "checkpoint.json", checkpoint)
    _write_json(
        out_dir / "training.json",
        {
            "candidates": [
                {
                    "index": i,
                    "weights": vector(w),
                    "hyperparameters": w,
                    "train_score": candidate_scores[i],
                    "validation_score": validation_scores.get(i),
                }
                for i, w in enumerate(weights_list)
            ],
            "search_rows": [
                {"candidate": idx, "case": case, **{k: v for k, v in m.items() if k in (
                    "control_on_time_pct", "realtime_on_time_pct", "overall_pdr_pct",
                    "bulk_goodput_kbps", "failed")}}
                for (idx, case), m in search_rows.items()
            ],
        },
    )
    print(
        f"[simpler-rl] selected candidate {best_idx}: weights={best_weights} "
        f"train={candidate_scores[best_idx]:.2f} validation={validation_scores[best_idx]:.2f}"
    )


def cmd_large_scale(args) -> None:
    _thread_env()
    from experiments.paper_eval import build_engine_cached

    out_dir = ROOT / "results/paper"
    config = large_scale_config()
    _write_json(out_dir / "scenarios/large_scale_1000sat.json", config)

    tmp_root = Path(tempfile.mkdtemp(prefix="paper-large-", dir=args.scratch or None))
    template = tmp_root / "template"
    template.mkdir()
    from packet_backend.scenario import prepare

    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        plan = prepare(config, template, class_routing=True, telemetry_v2=False)
    prepare_seconds = time.time() - t0
    binary = str(build_engine_cached())
    topology = {
        "satellites": 1000,
        "ground_stations": len(config["ground_stations"]),
        "nodes": len(plan["nodes"]),
        "links_union": len(plan["links"]),
        "snapshots": len(plan["snapshots"]),
        "duration_s": config["duration_s"],
        "step_s": config["step_s"],
        "control_interval_s": config["control_interval_s"],
        "prepare_seconds": prepare_seconds,
        "config_sha256": config_sha256(config),
    }
    print(
        f"[large-scale] prepared {topology['nodes']} nodes / {topology['links_union']} links "
        f"in {prepare_seconds:.1f}s",
        flush=True,
    )

    rows = []
    policies = CORE_POLICIES + EXTRA_POLICIES
    for spec in policies:
        label = policy_label(spec)
        task = {
            "config": config,
            "policy": spec,
            "template": str(template),
            "telemetry_v2": False,
            "output": str(tmp_root / f"run_{label.lower().replace(' ', '_')}"),
            "binary": binary,
            "measure_memory": True,
            "windows": 4,
            "timeout_s": 1200,
        }
        task_path = tmp_root / "task.json"
        result_path = tmp_root / "result.json"
        _write_json(task_path, task)
        env = dict(os.environ)
        env.update(
            {
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "LEO_BUILD_DIR": os.environ.get("LEO_BUILD_DIR", str(ROOT / "runs/build")),
            }
        )
        t0 = time.time()
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "experiments.paper_eval",
                "_single",
                "--task",
                str(task_path),
                "--result",
                str(result_path),
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        metrics = (
            json.loads(result_path.read_text())
            if result_path.exists()
            else {
                "failed": True,
                "error_type": "WorkerExit",
                "error": (proc.stderr or proc.stdout)[-1500:],
            }
        )
        metrics.update({"policy": label, "policy_spec": spec, "subprocess_wall_seconds": time.time() - t0})
        rows.append(metrics)
        status = (
            f"FAILED {metrics.get('error_type')}: {str(metrics.get('error'))[:120]}"
            if metrics.get("failed")
            else f"wall={metrics.get('execute_wall_seconds', 0):.1f}s "
                 f"RSS worker={metrics.get('worker_peak_rss_mb', 0):.0f}MB "
                 f"engine={metrics.get('engine_peak_rss_mb', 0):.0f}MB "
                 f"RT-on={metrics.get('realtime_on_time_pct', 0):.1f}%"
        )
        print(f"[large-scale] {label}: {status}", flush=True)
        if result_path.exists():
            result_path.unlink()

    shutil.rmtree(tmp_root, ignore_errors=True)
    payload = {
        "generated_by": "experiments.paper_eval large-scale",
        "git_revision": _git_revision(),
        "topology": topology,
        "policies": [policy_label(p) for p in policies],
        "rows": rows,
    }
    _write_json(out_dir / "large_scale.json", payload)
    print(f"[large-scale] wrote {out_dir / 'large_scale.json'}")


def ablation_variants() -> list[dict]:
    return [
        {"label": "Propagation", "spec": "propagation", "group": "heuristic"},
        {"label": "Congestion", "spec": "congestion", "group": "heuristic"},
        {"label": "QoS Current", "spec": "qos_current", "group": "heuristic"},
        {"label": "Queue Forecast", "spec": "queue_forecast", "group": "heuristic"},
        {"label": "Lifetime", "spec": "lifetime", "group": "heuristic"},
        {"label": "Predictive (full)", "spec": "predictive", "group": "heuristic"},
        {
            "label": "Predictive - orbital",
            "spec": {"kind": "predictive_ablation", "name": "predictive_no_orbital", "no_orbital": True},
            "group": "heuristic",
        },
        {
            "label": "Predictive - change penalty",
            "spec": {"kind": "predictive_ablation", "name": "predictive_no_change_penalty", "change_penalty_s": 0.0},
            "group": "heuristic",
        },
        {
            "label": "Predictive - safeguards",
            "spec": {"kind": "predictive_ablation", "name": "predictive_no_safeguards", "safeguards": False},
            "group": "heuristic",
        },
        {"label": "NS-CRPO (full)", "spec": "ns_crpo:results/learning_nscrpo/best_model.pt", "group": "ns_crpo"},
        {
            "label": "NS-CRPO current-state",
            "spec": {"kind": "ns_crpo_ablation", "name": "ns_crpo_current_state", "no_orbital": True},
            "group": "ns_crpo",
        },
        {
            "label": "NS-CRPO zero potentials",
            "spec": {"kind": "ns_crpo_ablation", "name": "ns_crpo_zero_potentials", "zero_potentials": True},
            "group": "ns_crpo",
        },
        {
            "label": "NS-CRPO - change penalty",
            "spec": {"kind": "ns_crpo_ablation", "name": "ns_crpo_no_change_penalty", "change_penalty_s": 0.0},
            "group": "ns_crpo",
        },
        {"label": "Simpler RL (trained)", "spec": {"kind": "simpler_rl_trained", "name": "simpler_rl_trained"}, "group": "simpler_rl"},
        {"label": "Simpler RL (default weights)", "spec": {"kind": "simpler_rl_default", "name": "simpler_rl_default"}, "group": "simpler_rl"},
        {"label": "Linear Q (full)", "spec": "linear_q", "group": "linear_q"},
        {
            "label": "Linear Q current-state",
            "spec": {"kind": "linear_q_ablation", "name": "linear_q_current_state", "no_orbital": True},
            "group": "linear_q",
        },
        {
            "label": "Linear Q untrained (zero weights)",
            "spec": {"kind": "linear_q_ablation", "name": "linear_q_untrained", "untrained": True},
            "group": "linear_q",
        },
        {"label": "AM-DDQN (full)", "spec": "am_ddqn", "group": "am_ddqn"},
        {
            "label": "AM-DDQN fixed 0%",
            "spec": {"kind": "am_ddqn_fixed_split", "name": "am_ddqn_fixed_0", "share": 0.0},
            "group": "am_ddqn",
        },
        {
            "label": "AM-DDQN fixed 40%",
            "spec": {"kind": "am_ddqn_fixed_split", "name": "am_ddqn_fixed_40", "share": 0.4},
            "group": "am_ddqn",
        },
    ]


def cmd_ablations(args) -> None:
    _thread_env()
    out_dir = ROOT / "results/paper"
    variants = ablation_variants()
    if not (ROOT / "results/simpler_rl/checkpoint.json").exists():
        variants = [v for v in variants if v["label"] != "Simpler RL (trained)"]
    binary = str(build_engine_cached())
    tmp_root = Path(tempfile.mkdtemp(prefix="paper-ablation-", dir=args.scratch or None))
    tasks, metas = [], []
    for case in ABLATION_CASES:
        for seed in ABLATION_SEEDS:
            config = multi_seed_config(case, seed)
            digest = config_sha256(config)
            for variant in variants:
                slug = variant["label"].lower().replace(" ", "_").replace("-", "_").replace("(", "").replace(")", "")
                tasks.append(
                    {
                        "config": config,
                        "policy": variant["spec"],
                        "telemetry_v2": telemetry_v2_for(variant["spec"]),
                        "output": str(tmp_root / f"{case}_{seed}_{slug}"),
                        "binary": binary,
                    }
                )
                metas.append(
                    {
                        "case": case,
                        "seed": seed,
                        "variant": variant["label"],
                        "group": variant["group"],
                        "policy": variant["label"],
                        "config_sha256": digest,
                    }
                )
    rows, failures = [], []
    total = len(tasks)
    print(f"[ablations] {total} runs on {args.workers} workers", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = {pool.submit(run_one, task): meta for task, meta in zip(tasks, metas)}
        done = 0
        for future in as_completed(futures):
            done += 1
            meta = futures[future]
            try:
                metrics = future.result()
            except Exception as exc:
                metrics = {"failed": True, "error_type": type(exc).__name__, "error": str(exc)}
            row = {**meta, **metrics}
            if row.get("failed"):
                failures.append(row)
            else:
                rows.append(row)
            if done % 25 == 0 or done == total:
                print(f"[ablations] {done}/{total} done ({len(failures)} failures)", flush=True)
    shutil.rmtree(tmp_root, ignore_errors=True)

    metrics_keys = [
        "control_on_time_pct", "realtime_on_time_pct", "overall_pdr_pct",
        "bulk_goodput_kbps", "realtime_p95_latency_ms", "bulk_jain",
        "route_churn", "fallback_count", "execute_wall_seconds",
    ]
    summary = {}
    for variant in variants:
        label = variant["label"]
        per_case = {}
        for case in ABLATION_CASES:
            subset = [r for r in rows if r["variant"] == label and r["case"] == case]
            per_case[case] = {k: _ci95([r.get(k) for r in subset]) for k in metrics_keys}
        macro = {}
        for key in metrics_keys:
            per_seed = []
            for seed in ABLATION_SEEDS:
                vals = [r.get(key) for r in rows if r["variant"] == label and r["seed"] == seed]
                vals = [v for v in vals if v is not None]
                if vals:
                    per_seed.append(statistics.mean(vals))
            macro[key] = _ci95(per_seed)
        summary[label] = {"group": variant["group"], "cases": per_case, "macro_across_cases": macro}
    payload = {
        "generated_by": "experiments.paper_eval ablations",
        "git_revision": _git_revision(),
        "seeds": ABLATION_SEEDS,
        "cases": ABLATION_CASES,
        "variants": [v["label"] for v in variants],
        "rows": rows,
        "failures": failures,
        "summary": summary,
    }
    _write_json(out_dir / "ablations.json", payload)
    with (out_dir / "ablations_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "case", "seed", "variant", "group", "config_sha256", "control_on_time_pct",
            "realtime_on_time_pct", "overall_pdr_pct", "bulk_goodput_kbps",
            "realtime_p95_latency_ms", "bulk_jain", "route_churn", "fallback_count",
            "execute_wall_seconds",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[ablations] wrote {out_dir / 'ablations.json'} ({len(rows)} ok, {len(failures)} failed)")


def cmd_single(args) -> None:
    task = json.loads(Path(args.task).read_text())
    metrics = run_one(task)
    _write_json(Path(args.result), metrics)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("multi-seed")
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(func=cmd_multi_seed)
    p = sub.add_parser("large-scale")
    p.set_defaults(func=cmd_large_scale)
    p = sub.add_parser("ablations")
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(func=cmd_ablations)
    p = sub.add_parser("train-simpler")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--candidates", type=int, default=16)
    p.add_argument("--train-seed", type=int, default=101)
    p.add_argument("--validation-seed", type=int, default=113)
    p.set_defaults(func=cmd_simpler_train)
    p = sub.add_parser("_single")
    p.add_argument("--task", required=True)
    p.add_argument("--result", required=True)
    p.set_defaults(func=cmd_single)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
