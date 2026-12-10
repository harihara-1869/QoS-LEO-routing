"""NS-CRPO v2 Resumable PPO-Lagrangian Training Pipeline."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List
import numpy as np
import yaml
from packet_backend.learning.constraints import ConstraintConfig
from packet_backend.learning.env import SatelliteRoutingEnv
from packet_backend.learning.rewards import RewardConfig
from packet_backend.results import percentile, summarize
try:
    import torch
    HAS_TORCH = True
except ImportError as err:
    HAS_TORCH = False
    TORCH_ERR = err

if HAS_TORCH:
    from packet_backend.learning.constraints import ConstraintConfig
    from packet_backend.learning.env import SatelliteRoutingEnv
    from packet_backend.learning.graph_encoder import COMPACT_FEAT_DIM, DEFAULT_FACTOR_BASELINES
    from packet_backend.learning.ground_access_v2 import COMPACT_ACCESS_FEAT_DIM
    from packet_backend.learning.graph_models import CompactActorCritic, CompactExpertCategoricalActorCritic, CorrectedMLPActorCritic, GNNActorCritic
    from packet_backend.learning.ppo_lagrangian import PPOConfig, PPOLagrangianTrainerV2
    from packet_backend.learning.rewards import RewardConfig
    from packet_backend.learning.vector_env import VectorRoutingEnv


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def _build_model(model_type: str, hidden_dim: int, init_std: float, num_edges: int = 388,
                 expert_init_prob: float = 0.9):
    if model_type == "compact":
        return CompactActorCritic(state_dim=COMPACT_FEAT_DIM, hidden_dim=hidden_dim, init_std=init_std), "compact", "CompactActorCritic"
    if model_type == "compact_access_v2":
        return CompactActorCritic(state_dim=COMPACT_ACCESS_FEAT_DIM, hidden_dim=hidden_dim, init_std=init_std), "compact_access", "CompactAccessActorCritic"
    if model_type == "compact_expert_v3":
        return CompactActorCritic(state_dim=COMPACT_ACCESS_FEAT_DIM, action_dim=3, hidden_dim=hidden_dim, init_std=init_std), "compact_expert_v3", "CompactExpertSelectorV3"
    if model_type == "compact_expert_v4":
        return CompactExpertCategoricalActorCritic(state_dim=COMPACT_ACCESS_FEAT_DIM, hidden_dim=hidden_dim,
                                                    expert_init_prob=expert_init_prob), "compact_expert_v3", "CompactExpertCategoricalV4"
    if model_type == "gnn":
        return GNNActorCritic(hidden_dim=hidden_dim, init_std=init_std), "graph", "GNNActorCritic"
    if model_type == "corrected_mlp":
        return CorrectedMLPActorCritic(state_dim=16100, num_edges=num_edges, hidden_dim=hidden_dim), "flat", "CorrectedMLPActorCritic"
    raise ValueError(f"Unsupported model_type: {model_type}")

def evaluate_frozen(
    trainer,
    val_scenarios,
    eval_dir,
    *,
    obs_mode,
    use_queue_forecast,
    use_orbital_forecast,
    reward_cfg,
    constraint_cfg,
    factor_baselines=None,
    seed_base=7000,
    linear_policy=None,
):
    """Evaluate a frozen policy using deterministic actions."""

    if not val_scenarios:
        raise ValueError("Validation scenarios cannot be empty")

    if linear_policy is None:
        trainer.model.eval()

    env = SatelliteRoutingEnv(
        val_scenarios[0],
        eval_dir / "val_scratch",
        obs_mode=obs_mode,
        use_queue_forecast=use_queue_forecast,
        use_orbital_forecast=use_orbital_forecast,
        reward_config=reward_cfg,
        constraint_config=constraint_cfg,
        factor_baselines=factor_baselines,
        binary=None,
    )

    ep_rewards = []
    scenario_metrics = []

    ctrl_v = ctrl_r = 0.0
    rt_v = rt_r = 0.0

    bulk_bytes = 0.0
    total_gen = total_deliv = 0.0
    total_dur_s = 0.0

    try:
        for i, sc in enumerate(val_scenarios):

            seed = (
                int(sc["seed"])
                if seed_base is None
                else seed_base + i
            )

            obs, _ = env.reset(
                seed=seed,
                scenario_override=sc
            )

            done = False
            ep_reward = 0.0
            route_observations = []
            if obs_mode == "compact_expert_v3":
                from packet_backend.learning.expert_selector import EXPERTS
                expert_counts = {name: {expert: 0 for expert in EXPERTS}
                                 for name in ("CONTROL", "REALTIME", "BULK")}
            else:
                expert_counts = None

            while not done:

                if linear_policy is not None:
                    from packet_backend.learning.linear_q import (
                        LINEAR_Q_PRESETS
                    )

                    action = linear_policy.select_action(
                        obs,
                        deterministic=True
                    )

                    env.factor_baselines = (
                        LINEAR_Q_PRESETS[action]
                    )

                    act = np.zeros(
                        18,
                        dtype=np.float32
                    )

                else:
                    _, u, *_ = trainer.act(
                        obs,
                        deterministic=True
                    )

                    act = (
                        0.5 * (u + 1.0)
                        if obs_mode == "flat"
                        else u
                    )

                action_time = float(env.last_observation["time_s"])
                obs, reward, _, terminated, truncated, info = (
                    env.step(act)
                )
                if obs_mode in ("compact_access", "compact_expert_v3"):
                    route_observations.append({
                        "time_s": action_time,
                        "routes": [],
                        "class_routes": [(*key, value) for key, value in sorted(env.last_routes.items())]
                        if env.last_routes else [],
                    })
                if expert_counts is not None and env.expert_router is not None:
                    for cls, expert in env.expert_router.last_diagnostics.get("expert_by_class", {}).items():
                        expert_counts[cls][expert] += 1

                done = terminated or truncated

                ep_reward += reward

                bulk_bytes += info[
                    "reward_terms"
                ]["delta_bulk_bytes"]

            total_dur_s += float(info["time_s"])

            telemetry = info.get(
                "flow_telemetry", {}
            )

            for f in telemetry.values():

                total_gen += f.get("udp_generated", 0)
                total_deliv += f.get("udp_delivered", 0)

                violations = (
                    f["late"]
                    + f["deadline_dropped"]
                    + f["deadline_expired"]
                )

                resolved = f["on_time"] + violations

                if f["class_id"] == 0:
                    ctrl_v += violations
                    ctrl_r += resolved

                elif f["class_id"] == 1:
                    rt_v += violations
                    rt_r += resolved

            ep_rewards.append(ep_reward)
            if obs_mode in ("compact_access", "compact_expert_v3"):
                packet_result = summarize(env.plan, env.output_dir, {"observations": route_observations})
                flow_classes = {f["id"]: f["class_id"] for f in env.plan["flows"] if f["protocol"] == "udp"}
                class_udp = {name: {"generated": 0, "delivered": 0, "dropped": 0, "in_flight": 0}
                             for name in ("control", "realtime", "bulk")}
                for packet in packet_result["udp_packets"]:
                    name = ("control", "realtime", "bulk")[flow_classes[packet["flow_id"]]]
                    class_udp[name]["generated"] += 1
                    class_udp[name][packet["status"]] += 1
                delays_ms = [p["delay_s"] * 1000 for p in packet_result["udp_packets"] if p["delay_s"] is not None]
                duration = max(float(info["time_s"]), 1e-9)
                c_ontime = sum(f["on_time"] for f in telemetry.values() if f["class_id"] == 0)
                c_gen = sum(f["udp_generated"] for f in telemetry.values() if f["class_id"] == 0)
                r_ontime = sum(f["on_time"] for f in telemetry.values() if f["class_id"] == 1)
                r_gen = sum(f["udp_generated"] for f in telemetry.values() if f["class_id"] == 1)
                ep_gen = sum(f.get("udp_generated", 0) for f in telemetry.values())
                ep_delivered = sum(f.get("udp_delivered", 0) for f in telemetry.values())
                ep_bulk_bytes = sum((f.get("udp_delivered_bytes", 0) if f.get("udp_generated", 0)
                                     else f.get("tcp_delivered_bytes", 0))
                                    for f in telemetry.values() if f["class_id"] == 2)
                ep_bulk_kbps = ep_bulk_bytes * 8 / duration / 1000
                ep_pdr = ep_delivered / max(ep_gen, 1)
                c_rate, r_rate = c_ontime/max(c_gen, 1), r_ontime/max(r_gen, 1)
                score = (0.40*c_rate + 0.40*r_rate + 0.10*min(ep_bulk_kbps/5500.0, 1.5)
                         + 0.10*ep_pdr)
                scenario_row = {
                    "scenario": sc.get("_v2_family", sc.get("name", "validation")),
                    "scenario_id": sc.get("_v2_id"),
                    "seed": int(sc["seed"]), "duration_s": duration,
                    "control_on_time_pct": 100 * c_ontime / max(c_gen, 1),
                    "realtime_on_time_pct": 100 * r_ontime / max(r_gen, 1),
                    "control_on_time": c_ontime, "control_generated": c_gen,
                    "realtime_on_time": r_ontime, "realtime_generated": r_gen,
                    "class_udp": class_udp,
                    "pdr_pct": 100 * ep_pdr,
                    "bulk_kbps": ep_bulk_kbps,
                    "latency_ms_mean": float(np.mean(delays_ms)) if delays_ms else None,
                    "latency_ms_p95": percentile(delays_ms, .95),
                    "route_churn": sum(f["route_changes"] for f in packet_result["flows"]),
                    "pareto_score": float(score),
                }
                if expert_counts is not None:
                    scenario_row["expert_selection_counts"] = expert_counts
                scenario_metrics.append(scenario_row)

    finally:
        env.close()

    if not ctrl_r or not rt_r or not total_gen:
        raise ValueError(
            "Validation produced insufficient packet outcomes"
        )

    ctrl_miss = ctrl_v / ctrl_r
    rt_miss = rt_v / rt_r

    ctrl_rate = 1.0 - ctrl_miss
    rt_rate = 1.0 - rt_miss

    pdr = total_deliv / total_gen

    bulk_kbps = (
        bulk_bytes * 8.0
        / max(total_dur_s, 1e-6)
        / 1000.0
    )

    pareto = (
        0.40 * ctrl_rate
        + 0.40 * rt_rate
        + 0.10 * min(bulk_kbps / 5500.0, 1.5)
        + 0.10 * pdr
    )

    if obs_mode not in ("compact_access", "compact_expert_v3") and (ctrl_rate < 0.85 or rt_rate < 0.85):
        pareto -= 0.50

    result = {
        "val_scenario_count": len(val_scenarios),
        "val_duration_s": total_dur_s,
        "val_udp_generated": total_gen,
        "val_udp_delivered": total_deliv,

        "val_ctrl_resolved": ctrl_r,
        "val_rt_resolved": rt_r,

        "val_mean_reward": float(np.mean(ep_rewards)),

        "val_ctrl_miss_rate": float(ctrl_miss),
        "val_rt_miss_rate": float(rt_miss),

        "val_ctrl_on_time_pct": float(
            ctrl_rate * 100.0
        ),

        "val_rt_on_time_pct": float(
            rt_rate * 100.0
        ),

        "val_pdr_pct": float(pdr * 100.0),

        "val_bulk_kbps": float(bulk_kbps),
        "val_bulk_bytes": float(bulk_bytes),

        "val_pareto_score": float(pareto),
    }
    if obs_mode in ("compact_access", "compact_expert_v3"):
        result["val_scenarios"] = scenario_metrics
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train NS-CRPO v2 (resumable PPO-Lagrangian)")
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config file")
    parser.add_argument("--model", type=str, choices=["compact", "compact_access_v2", "compact_expert_v3", "compact_expert_v4", "gnn", "corrected_mlp"], default=None)
    parser.add_argument("--scenario", type=Path, default=None)
    parser.add_argument("--scenario-manifest", type=Path, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=None, help="Optional episode cap (legacy compat)")
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/v2/run"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="Resume from output-dir/resume_state.pt")
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--no-constraints", action="store_true")
    parser.add_argument("--no-orbital", action="store_true")
    parser.add_argument("--no-queue-forecast", action="store_true")
    parser.add_argument("--pure-bulk", action="store_true")
    parser.add_argument("--actor-lr", type=float, default=None)
    parser.add_argument("--critic-lr", type=float, default=None)
    parser.add_argument("--dual-lr", type=float, default=None)
    parser.add_argument("--target-ctrl", type=float, default=None)
    parser.add_argument("--target-rt", type=float, default=None)
    return parser.parse_args(argv)


def train(args) -> Path:
    if not HAS_TORCH:
        print(f"Missing PyTorch: {TORCH_ERR}", file=sys.stderr)
        sys.exit(1)

    cfg: Dict[str, Any] = {}
    if args.config is not None:
        cfg = yaml.safe_load(args.config.read_text()) or {}

    model_type = args.model or cfg.get("model_type", "compact")
    hidden_dim = int(cfg.get("hidden_dim", 128 if model_type in ("compact", "compact_access_v2", "compact_expert_v3", "compact_expert_v4") else 64))
    init_std = float(cfg.get("init_std", 0.15))
    use_q = False if args.no_queue_forecast else bool(cfg.get("use_queue_forecast", True))
    use_o = False if args.no_orbital else bool(cfg.get("use_orbital_forecast", True))
    raw_baselines = cfg.get("factor_baselines")
    factor_baselines = (
        DEFAULT_FACTOR_BASELINES.copy()
        if raw_baselines is None
        else np.asarray(raw_baselines, dtype=np.float32).reshape(3, 6)
    )

    scenario_path = Path(args.scenario or cfg.get("scenario", "scenarios/phase5/normal.json"))
    total_steps = int(args.total_steps or (args.episodes * 100 if args.episodes else cfg.get("total_steps", 5000)))
    rollout_steps = int(args.rollout_steps or cfg.get("rollout_steps", 512))
    workers = int(args.workers or cfg.get("workers", 1))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    device = _select_device(args.device or cfg.get("device", "auto"))
    eval_every = int(args.eval_every or cfg.get("eval_every_updates", 5))
    eval_episodes = int(args.eval_episodes or cfg.get("eval_episodes", 2))
    patience = int(args.patience if args.patience is not None else cfg.get("patience", 0))
    scheduler_override = cfg.get("scheduler")
    ctrl_dl_override = cfg.get("ctrl_deadline_s")
    rt_dl_override = cfg.get("rt_deadline_s")

    ppo_raw = dict(cfg.get("ppo", {}))
    if args.actor_lr is not None:
        ppo_raw["actor_lr"] = args.actor_lr
    if args.critic_lr is not None:
        ppo_raw["critic_lr"] = args.critic_lr
    if args.dual_lr is not None:
        ppo_raw["dual_lr"] = args.dual_lr
    if args.target_ctrl is not None:
        ppo_raw["target_ctrl_miss"] = args.target_ctrl
    if args.target_rt is not None:
        ppo_raw["target_rt_miss"] = args.target_rt
    if args.no_constraints:
        ppo_raw["enable_constraints"] = False
    ppo_cfg = PPOConfig(**ppo_raw)

    rew_raw = dict(cfg.get("reward", {}))
    if args.pure_bulk:
        rew_raw["mode"] = "pure_bulk"
    rew_cfg = RewardConfig(**rew_raw)

    cons_cfg = ConstraintConfig(
        target_ctrl_miss=ppo_cfg.target_ctrl_miss,
        target_rt_miss=ppo_cfg.target_rt_miss,
        ref_ctrl_resolved=float(cfg.get("constraint_ref_ctrl_resolved", 50.0)),
        ref_rt_resolved=float(cfg.get("constraint_ref_rt_resolved", 20.0)),
        normalization=str(cfg.get("constraint_normalization", "fixed_reference")),
    )

    out_dir = Path(args.output_dir)
    if model_type in ("compact_access_v2", "compact_expert_v3", "compact_expert_v4") and out_dir.exists() and any(out_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"V2 output directory is not empty; use a new path or --resume: {out_dir}")
    if model_type in ("compact_access_v2", "compact_expert_v3", "compact_expert_v4") and args.resume and not (out_dir / "resume_state.pt").is_file():
        raise FileNotFoundError(f"Cannot resume V2 pilot without {out_dir / 'resume_state.pt'}")
    out_dir.mkdir(parents=True, exist_ok=True)
    _seed_everything(seed)

    # Load train/val scenarios
    if args.scenario_manifest is not None:
        manifest = json.loads(args.scenario_manifest.read_text())
        train_scenarios = [json.loads(Path(e["path"]).read_text()) for e in manifest["splits"]["train"]]
        val_entries = manifest["splits"]["val"][:eval_episodes]
        val_scenarios = [json.loads(Path(e["path"]).read_text()) for e in val_entries]
        for scenario, entry in zip(val_scenarios, val_entries):
            scenario["_v2_id"] = entry["id"]
            scenario["_v2_family"] = entry["family"]
    else:
        base_sc = json.loads(scenario_path.read_text())
        train_scenarios = [base_sc]
        val_scenarios = [base_sc for _ in range(eval_episodes)]

    for sc in train_scenarios + val_scenarios:
        qos_d = sc.setdefault("qos", {})
        if scheduler_override:
            qos_d["scheduler"] = scheduler_override
        targets_d = qos_d.setdefault("targets", {})
        if ctrl_dl_override is not None:
            targets_d.setdefault("CONTROL", {})["deadline_s"] = float(ctrl_dl_override)
        if rt_dl_override is not None:
            targets_d.setdefault("REALTIME", {})["deadline_s"] = float(rt_dl_override)

    model, obs_mode, arch_name = _build_model(model_type, hidden_dim, init_std,
                                               expert_init_prob=float(cfg.get("expert_init_prob", 0.9)))
    state_dim = (COMPACT_ACCESS_FEAT_DIM if obs_mode in ("compact_access", "compact_expert_v3") else
                 COMPACT_FEAT_DIM if obs_mode == "compact" else 16100)
    trainer = PPOLagrangianTrainerV2(model, obs_mode=obs_mode, config=ppo_cfg, device=device)

    steps_done = 0
    episodes_done = 0
    history: List[Dict[str, Any]] = []
    validation_history: List[Dict[str, Any]] = []
    best_pareto_score = -float("inf")
    best_feasible_score = -float("inf")
    no_improve_evals = 0

    resume_path = out_dir / "resume_state.pt"
    if args.resume and resume_path.exists():
        extra = trainer.load_resume_state(resume_path)
        steps_done = int(extra.get("steps_done", 0))
        episodes_done = int(extra.get("episodes_done", 0))
        best_pareto_score = float(extra.get("best_pareto_score", -float("inf")))
        best_feasible_score = float(extra.get("best_feasible_score", -float("inf")))
        no_improve_evals = int(extra.get("no_improve_evals", 0))
        hist_file = out_dir / "train_history.json"
        if hist_file.exists():
            history = json.loads(hist_file.read_text())
        val_hist_file = out_dir / "validation_history.json"
        if val_hist_file.exists():
            validation_history = json.loads(val_hist_file.read_text())
        print(f"[TrainRL] Resumed from {resume_path} at steps={steps_done}, updates={trainer.update_count}", flush=True)

    resolved = {
        "model_type": model_type,
        "architecture": arch_name,
        "hidden_dim": hidden_dim,
        "obs_mode": obs_mode,
        "use_queue_forecast": use_q,
        "use_orbital_forecast": use_o,
        "total_steps": total_steps,
        "rollout_steps": rollout_steps,
        "workers": workers,
        "seed": seed,
        "device": device,
        "ppo": asdict(ppo_cfg),
        "reward": asdict(rew_cfg),
        "scheduler": scheduler_override or "scenario_defined",
        "ctrl_deadline_s": ctrl_dl_override,
        "rt_deadline_s": rt_dl_override,
        "patience": patience,
        "scenario": str(scenario_path),
        "scenario_manifest": str(args.scenario_manifest) if args.scenario_manifest else None,
        "scenario_manifest_sha256": (hashlib.sha256(Path(args.scenario_manifest).read_bytes()).hexdigest()
                                      if args.scenario_manifest else None),
        "validation_episode_count": eval_episodes,
    }
    (out_dir / "resolved_config.json").write_text(json.dumps(resolved, indent=2))

    vec = VectorRoutingEnv(
        workers,
        scenario_path,
        out_dir / "workers",
        obs_mode=obs_mode,
        use_queue_forecast=use_q,
        use_orbital_forecast=use_o,
        reward_config=rew_cfg,
        constraint_config=cons_cfg,
        factor_baselines=factor_baselines,
    )

    try:
        worker_obs = []
        worker_ep_ids = [0] * workers
        for w in range(workers):
            sc = train_scenarios[(episodes_done + w) % len(train_scenarios)]
            ob, _ = vec.reset_at(w, seed=seed + episodes_done + w, scenario_override=sc)
            worker_obs.append(ob)
            worker_ep_ids[w] = episodes_done + w
        episodes_done += workers

        t0 = time.perf_counter()
        while steps_done < total_steps:
            # Collect rollout_steps transitions across workers
            reward_term_sums = {}
            cost_packet_sums = {"ctrl_violations": 0.0, "ctrl_resolved": 0.0,
                                 "rt_violations": 0.0, "rt_resolved": 0.0}
            fallback_steps = 0
            while len(trainer.buffer) < rollout_steps and steps_done + len(trainer.buffer) < total_steps:
                actions_env = []
                step_meta = []
                for w in range(workers):
                    z, u, lp, vp, vc, vr, vb = trainer.act(worker_obs[w], deterministic=False)
                    act_env = 0.5 * (u + 1.0) if obs_mode == "flat" else u
                    actions_env.append(act_env)
                    step_meta.append((z, lp, vp, vc, vr, vb))

                results = vec.step_all(actions_env)
                for w, (next_ob, rew, costs, term, trunc, info) in enumerate(results):
                    z, lp, vp, vc, vr, vb = step_meta[w]
                    if term:
                        nvp = nvc = nvr = nvb = 0.0
                    else:
                        nvp, nvc, nvr, nvb = trainer.value_only(next_ob)

                    trainer.buffer.add(
                        obs=worker_obs[w],
                        latent=z,
                        log_prob=lp,
                        reward=rew,
                        cost_ctrl=costs["cost_control"],
                        cost_rt=costs["cost_realtime"],
                        cost_bulk=costs["cost_bulk"],
                        dt=info["dt"],
                        terminated=term,
                        truncated=trunc,
                        v_primal=vp,
                        v_ctrl=vc,
                        v_rt=vr,
                        v_bulk=vb,
                        next_v_primal=nvp,
                        next_v_ctrl=nvc,
                        next_v_rt=nvr,
                        next_v_bulk=nvb,
                        episode_id=worker_ep_ids[w],
                        worker_id=w,
                        ctrl_violations=costs["ctrl_violations"],
                        ctrl_resolved=costs["ctrl_resolved"],
                        rt_violations=costs["rt_violations"],
                        rt_resolved=costs["rt_resolved"],
                    )
                    for key, value in info.get("reward_terms", {}).items():
                        if key.startswith("r_") or key.endswith("_norm") or key.startswith("delta_"):
                            reward_term_sums[key] = reward_term_sums.get(key, 0.0) + float(value)
                    for key in cost_packet_sums:
                        cost_packet_sums[key] += float(costs.get(key, 0.0))
                    fallback_steps += int(bool(info.get("fallback_triggered")))

                    if term or trunc:
                        sc = train_scenarios[episodes_done % len(train_scenarios)]
                        next_ob, _ = vec.reset_at(w, seed=seed + episodes_done, scenario_override=sc)
                        worker_ep_ids[w] = episodes_done
                        episodes_done += 1
                    worker_obs[w] = next_ob

            collected = len(trainer.buffer)
            steps_done += collected
            stats = trainer.train_step()
            stats["steps_done"] = steps_done
            stats["episodes_done"] = episodes_done
            stats["elapsed_s"] = round(time.perf_counter() - t0, 2)
            stats["rollout_fallback_steps"] = fallback_steps
            stats["cost_control_miss_rate_rollout"] = (cost_packet_sums["ctrl_violations"] /
                                                        max(cost_packet_sums["ctrl_resolved"], 1.0))
            stats["cost_realtime_miss_rate_rollout"] = (cost_packet_sums["rt_violations"] /
                                                         max(cost_packet_sums["rt_resolved"], 1.0))
            for key, value in reward_term_sums.items():
                stats[f"rollout_{key}_mean"] = value / max(collected, 1)

            # Periodic frozen validation
            if trainer.update_count % eval_every == 0 or steps_done >= total_steps:
                val_stats = evaluate_frozen(
                    trainer,
                    val_scenarios,
                    out_dir,
                    obs_mode=obs_mode,
                    use_queue_forecast=use_q,
                    use_orbital_forecast=use_o,
                    reward_cfg=rew_cfg,
                    constraint_cfg=cons_cfg,
                    factor_baselines=factor_baselines,
                    seed_base=None if obs_mode in ("compact_access", "compact_expert_v3") else 7000,
                )
                stats.update(val_stats)
                if obs_mode in ("compact_access", "compact_expert_v3"):
                    validation_history.append({"steps_done": steps_done,
                                               "scenarios": val_stats.get("val_scenarios", [])})
                    (out_dir / "validation_history.json").write_text(json.dumps(validation_history, indent=2))
                ckpt_dir = out_dir / "checkpoints"
                trainer.save_checkpoint(
                    ckpt_dir / f"step_{steps_done:06d}.pt",
                    architecture=arch_name,
                    model_type=model_type,
                    state_dim=state_dim,
                    hidden_dim=hidden_dim,
                    use_queue_forecast=use_q,
                    use_orbital_forecast=use_o,
                    factor_baselines=factor_baselines,
                )
                pareto = val_stats["val_pareto_score"]
                if pareto > best_pareto_score:
                    best_pareto_score = pareto
                    no_improve_evals = 0
                    trainer.save_checkpoint(
                        out_dir / "best_pareto.pt",
                        architecture=arch_name,
                        model_type=model_type,
                        state_dim=state_dim,
                        hidden_dim=hidden_dim,
                        use_queue_forecast=use_q,
                        use_orbital_forecast=use_o,
                        factor_baselines=factor_baselines,
                    )
                    (out_dir / "best_pareto_info.json").write_text(json.dumps({"step": steps_done, **val_stats}, indent=2))
                else:
                    no_improve_evals += 1
                rt_miss = val_stats["val_rt_miss_rate"]
                ctrl_miss = val_stats["val_ctrl_miss_rate"]
                if (
                    rt_miss is not None
                    and ctrl_miss is not None
                    and rt_miss <= ppo_cfg.target_rt_miss
                    and ctrl_miss <= ppo_cfg.target_ctrl_miss
                    and pareto > best_feasible_score
                ):
                    best_feasible_score = pareto
                    trainer.save_checkpoint(
                        out_dir / "best_feasible.pt",
                        architecture=arch_name,
                        model_type=model_type,
                        state_dim=state_dim,
                        hidden_dim=hidden_dim,
                        use_queue_forecast=use_q,
                        use_orbital_forecast=use_o,
                        factor_baselines=factor_baselines,
                    )

            history.append(stats)
            (out_dir / "train_history.json").write_text(json.dumps(history, indent=2))
            trainer.save_checkpoint(
                out_dir / "last_model.pt",
                architecture=arch_name,
                model_type=model_type,
                state_dim=state_dim,
                hidden_dim=hidden_dim,
                use_queue_forecast=use_q,
                use_orbital_forecast=use_o,
                factor_baselines=factor_baselines,
            )
            trainer.save_resume_state(
                resume_path,
                extra={
                    "steps_done": steps_done,
                    "episodes_done": episodes_done,
                    "best_pareto_score": best_pareto_score,
                    "best_feasible_score": best_feasible_score,
                    "no_improve_evals": no_improve_evals,
                },
            )
            print(
                f"[TrainRL] Upd {stats['update']:3d} | Steps {steps_done:6d}/{total_steps} | "
                f"Rew {stats['mean_step_reward']:+.3f} | KL {stats['approx_kl']:.4f} | "
                f"mu_C {stats['mu_control']:.3f} mu_R {stats['mu_realtime']:.3f} | "
                f"val_ctrl {stats.get('val_ctrl_on_time_pct', float('nan')):.1f}% "
                f"val_rt {stats.get('val_rt_on_time_pct', float('nan')):.1f}% "
                f"pareto {stats.get('val_pareto_score', float('nan')):.3f}",
                flush=True,
            )
            if patience > 0 and no_improve_evals >= patience:
                print(f"[TrainRL] Early stopping triggered after {no_improve_evals} evals without Pareto improvement.", flush=True)
                break
    finally:
        vec.close()

    return out_dir / "last_model.pt"


def main(argv=None):
    args = parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
