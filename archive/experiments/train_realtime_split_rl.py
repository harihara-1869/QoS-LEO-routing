"""Train a one-action Realtime path-splitting residual against ns-3 directly."""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiments.final_study import split_scenarios, write_json
from packet_backend.build import build_engine
from packet_backend.learning.constraints import ConstraintConfig
from packet_backend.learning.env import SatelliteRoutingEnv
from packet_backend.learning.graph_models import CompactActorCritic
from packet_backend.learning.ppo_lagrangian import PPOConfig, PPOLagrangianTrainerV2
from packet_backend.learning.rewards import RewardConfig


def save_policy(path: Path, model: CompactActorCritic, steps: int, seed: int):
    torch.save({
        "model": model.state_dict(), "state_dim": 51, "action_dim": 1,
        "hidden_dim": 32, "init_std": .22, "max_alternate_share": .75,
        "action_schema": "realtime_alternate_share_clip_v1",
        "state_feature_schema": "compact_access_51_ground_class_congestion_slack_v1",
        "steps_done": steps, "seed": seed,
    }, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="scenarios/v2_splits/manifest.json")
    parser.add_argument("--seed", type=int, default=61)
    parser.add_argument("--total-steps", type=int, default=1000)
    parser.add_argument("--rollout-steps", type=int, default=200)
    parser.add_argument("--snapshot-interval", type=int, default=1000)
    parser.add_argument("--output", default="runs/realtime_split_rl_seed61")
    parser.add_argument("--resume-state")
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists() and any(out.iterdir()) and not args.resume_state:
        raise FileExistsError(f"Refusing to overwrite existing run: {out}")
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    train_rows = list(split_scenarios(args.manifest, "train", expected_count=10))
    train_scenarios = [scenario for _, scenario in train_rows]

    model = CompactActorCritic(state_dim=51, action_dim=1, hidden_dim=32, init_std=.22)
    ppo = PPOConfig(
        actor_lr=3e-4, critic_lr=3e-4,
        dual_lr_control=.5, dual_lr_realtime=1.0,
        target_ctrl_miss=.02, target_rt_miss=.20,
        init_mu_control=.3, init_mu_realtime=.6, mu_cap=12.0,
        ppo_epochs=4, minibatch_size=128, target_kl=.02,
        entropy_coef=.008, normalize_advantage=True,
        normalize_component_advantages=True)
    reward_scale=.1
    reward = RewardConfig(
        mode="shaped", w_ctrl=5*reward_scale, w_rt=5*reward_scale,
        w_bulk=.35*reward_scale, w_loss=1.5*reward_scale,
        w_churn=.05*reward_scale, w_util=.02*reward_scale,
        ref_rt_packets=20, ref_bulk_bytes=250_000,
        w_deadline_violation=2.0*reward_scale,
        w_tardiness=.25*reward_scale, w_bulk_starvation=.2*reward_scale)
    constraint = ConstraintConfig(target_ctrl_miss=.02, target_rt_miss=.20,
                                  normalization="per_resolved")
    env = SatelliteRoutingEnv(
        train_scenarios[0], out/"environment", obs_mode="realtime_split",
        use_queue_forecast=True, use_orbital_forecast=True,
        reward_config=reward, constraint_config=constraint,
        binary=build_engine())
    trainer = PPOLagrangianTrainerV2(
        model, obs_mode="compact_access", config=ppo, device="cpu")

    config = {
        "algorithm": "PPO-Lagrangian", "model": "Compact MLP 51x32x32x1",
        "learned_action": "Realtime alternate-path fraction only",
        "action_transform": "clip(tanh_gaussian_action, 0, 0.75)",
        "primary_routes": "QoS Current unchanged",
        "control_bulk_splits": "disabled; class routes unchanged",
        "scheduler": "scenario hybrid_edf_drr; no SCHEDULER commands sent",
        "network_capacity_workloads_deadlines_unchanged": True,
        "training_split_only": True, "validation_used_for_gradient_updates": False,
        "heldout_confirmation_used": False,
        "state_feature_schema": "compact_access_51_ground_class_congestion_slack_v1",
        "train_scenarios": [{"id": e["id"], "seed": e["seed"]} for e, _ in train_rows],
        "reward": asdict(reward), "constraints": asdict(constraint),
        "ppo": asdict(ppo), "max_alternate_share": .75,
        "total_steps": args.total_steps, "rollout_steps": args.rollout_steps,
        "snapshot_interval": args.snapshot_interval, "seed": args.seed,
    }
    if not (out/"resolved_config.json").exists():
        write_json(out/"resolved_config.json", config)

    steps_done=0; episode=0; current_scenario=0
    history=[]; action_history=[]; ep_reward=0.0; ep_terms={}
    if args.resume_state:
        extra=trainer.load_resume_state(args.resume_state)
        steps_done=int(extra["steps_done"])
        episode=int(extra["episode"])
        current_scenario=int(extra["current_scenario"])
        state,_=env.reset(seed=args.seed+episode,
                          scenario_override=train_scenarios[current_scenario])
    else:
        save_policy(out/"checkpoint_step_000000.pt", model, 0, args.seed)
        state,_=env.reset(seed=args.seed, scenario_override=train_scenarios[0])

    start=time.perf_counter()
    try:
        while steps_done < args.total_steps:
            z, action, logp, vp, vc, vr, vb = trainer.act(state, deterministic=False)
            obs, reward_value, costs, terminated, truncated, info = env.step(action)
            steps_done += 1
            if terminated:
                nvp=nvc=nvr=nvb=0.0
            else:
                nvp,nvc,nvr,nvb=trainer.value_only(obs)
            trainer.buffer.add(
                obs=state, latent=z, log_prob=logp, reward=reward_value,
                cost_ctrl=costs["cost_control"], cost_rt=costs["cost_realtime"],
                cost_bulk=costs["cost_bulk"], dt=info["dt"], terminated=terminated,
                truncated=truncated, v_primal=vp, v_ctrl=vc, v_rt=vr, v_bulk=vb,
                next_v_primal=nvp, next_v_ctrl=nvc, next_v_rt=nvr, next_v_bulk=nvb,
                episode_id=episode, worker_id=0,
                ctrl_violations=costs["ctrl_violations"], ctrl_resolved=costs["ctrl_resolved"],
                rt_violations=costs["rt_violations"], rt_resolved=costs["rt_resolved"])
            ep_reward += reward_value
            if info.get("direct_action") is not None:
                action_history.append({"steps_done": steps_done, **info["direct_action"]})
            for key,value in info.get("reward_terms", {}).items():
                ep_terms[key]=ep_terms.get(key,0.0)+float(value)
            state=obs
            if terminated or truncated:
                write_json(out/f"episode_{episode:04d}.json", {
                    "episode":episode, "scenario_id":train_rows[current_scenario][0]["id"],
                    "seed":train_scenarios[current_scenario]["seed"],
                    "steps_done":steps_done, "episode_reward":ep_reward,
                    "reward_term_sums":ep_terms})
                episode += 1
                current_scenario=(current_scenario+1)%len(train_rows)
                state,_=env.reset(seed=args.seed+episode,
                                  scenario_override=train_scenarios[current_scenario])
                ep_reward=0.0; ep_terms={}
            if len(trainer.buffer) >= args.rollout_steps or steps_done >= args.total_steps:
                stats=trainer.train_step()
                stats.update(steps_done=steps_done, transitions_done=steps_done,
                             elapsed_seconds=time.perf_counter()-start)
                history.append(stats)
                write_json(out/"train_history.json", history)
                write_json(out/"action_history.json", action_history)
                save_policy(out/"last.pt", model, steps_done, args.seed)
                if args.snapshot_interval > 0 and steps_done % args.snapshot_interval == 0:
                    save_policy(out/f"checkpoint_step_{steps_done:06d}.pt", model, steps_done, args.seed)
                trainer.save_resume_state(out/"resume_state.pt", {
                    "steps_done":steps_done, "episode":episode,
                    "current_scenario":current_scenario})
                print(json.dumps(stats), flush=True)
        save_policy(out/"model.pt", model, steps_done, args.seed)
    finally:
        env.close()
    write_json(out/"training_diagnostics.json", {
        "transitions":steps_done, "episodes":episode,
        "training_seconds":time.perf_counter()-start,
        "adv_reward_std":[r["adv_reward_std"] for r in history],
        "adv_control_cost_std":[r["adv_control_weighted_std"] for r in history],
        "adv_realtime_cost_std":[r["adv_realtime_weighted_std"] for r in history],
        "single_learned_action":"Realtime alternate-path share"})


if __name__ == "__main__":
    main()
