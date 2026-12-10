"""Train direct flow-split and deadline-slack resource-control PPO on train scenarios only."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import random
import time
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="scenarios/v2_splits/manifest.json")
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--total-steps", type=int, default=2000)
    parser.add_argument("--rollout-steps", type=int, default=200)
    parser.add_argument("--snapshot-interval", type=int, default=1000)
    parser.add_argument("--output", default="runs/v7_direct_control_ppo_seed47")
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing training run: {out}")
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    train_rows = list(split_scenarios(args.manifest, "train", expected_count=10))
    train_scenarios = [scenario for _, scenario in train_rows]
    model = CompactActorCritic(state_dim=51, action_dim=9, hidden_dim=128, init_std=.22)
    # Initialize at the measured simulator service baseline (4:2:1). Scheduler
    # outputs are bounded residuals, so exploration cannot starve Realtime or
    # Control by jumping to an extreme class share.
    with torch.no_grad():
        model.actor_mean.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 2.5, 0.0, 2.5,
                                                   0.0, 0.0, 0.0]))
    ppo = PPOConfig(actor_lr=1.5e-4, critic_lr=3e-4, dual_lr=.5,
                    dual_lr_control=.5, dual_lr_realtime=1.0,
                    target_ctrl_miss=.02, target_rt_miss=.20,
                    init_mu_control=.3, init_mu_realtime=.6, mu_cap=12,
                    ppo_epochs=4, minibatch_size=128, target_kl=.02,
                    entropy_coef=.008, normalize_advantage=True,
                    normalize_component_advantages=True)
    trainer = PPOLagrangianTrainerV2(model, obs_mode="direct_control", config=ppo, device="cpu")
    # The unscaled reward advantage was ~100x larger than multiplier-weighted
    # deadline-cost advantages. A common factor preserves objective tradeoffs
    # while making primal and dual signals commensurate before PPO normalization.
    reward_scale = .1
    reward = RewardConfig(mode="shaped", w_ctrl=5*reward_scale, w_rt=5*reward_scale,
                          w_bulk=.35*reward_scale, w_loss=1.5*reward_scale,
                          w_churn=.05*reward_scale, w_util=.02*reward_scale,
                          ref_rt_packets=20, ref_bulk_bytes=250_000,
                          w_deadline_violation=2.0*reward_scale, w_tardiness=.25*reward_scale,
                          w_bulk_starvation=.2*reward_scale)
    constraint = ConstraintConfig(target_ctrl_miss=.02, target_rt_miss=.20,
                                  normalization="per_resolved")
    env = SatelliteRoutingEnv(train_scenarios[0], out/"environment", obs_mode="direct_control",
                              use_queue_forecast=True, use_orbital_forecast=True,
                              reward_config=reward, constraint_config=constraint,
                              scheduler_residual=True,
                              path_share_logits=True,
                              qos_current_primary=True,
                              binary=build_engine())
    config = {"algorithm": "PPO-Lagrangian", "model": "CompactActorCritic 51x128x128x6",
              "action": ["Control ground-access congestion price", "Realtime ground-access congestion price",
                         "Bulk ground-access congestion price", "Control path-0 share",
                         "Realtime path-0 share", "Bulk path-0 share", "Control deadline-slack urgency",
                         "Realtime deadline-slack urgency", "Bulk service share"],
              "physical_network_unchanged": True, "scenario_manifest": args.manifest,
              "state_feature_schema": "unique_udp_payload_bytes_v1",
              "scheduler_action_schema": "bounded_421_residual_v1",
              "path_share_action_schema": "sigmoid_logits_v1",
              "route_action_schema": "qos_current_flow_split_v1",
              "train_scenarios": [{"id": e["id"], "seed": e["seed"]} for e, _ in train_rows],
              "validation_scenarios_used_for_training": False, "heldout_splits_used": False,
              "control_deadline_scenario_defined": True, "ppo": asdict(ppo),
              "reward": asdict(reward), "constraints": asdict(constraint),
              "reward_scale": reward_scale,
              "initial_reward_to_weighted_cost_advantage_target": "component-normalized advantages; multipliers set relative policy influence",
              "total_steps": args.total_steps, "rollout_steps": args.rollout_steps,
              "snapshot_interval": args.snapshot_interval,
              "seed": args.seed, "device": "cpu"}
    write_json(out/"resolved_config.json", config)
    history, episode, steps_done, action_history = [], 0, 0, []
    state, _ = env.reset(seed=args.seed, scenario_override=train_scenarios[0])
    current_scenario = 0
    ep_reward, ep_terms = 0.0, {}
    start = time.perf_counter()
    try:
        while steps_done < args.total_steps:
            z, action, logp, vp, vc, vr, vb = trainer.act(state, deterministic=False)
            obs, reward_value, costs, terminated, truncated, info = env.step(action)
            steps_done += 1
            if terminated:
                nvp = nvc = nvr = nvb = 0.0
            else:
                nvp, nvc, nvr, nvb = trainer.value_only(obs)
            trainer.buffer.add(obs=state, latent=z, log_prob=logp, reward=reward_value,
                               cost_ctrl=costs["cost_control"], cost_rt=costs["cost_realtime"],
                               cost_bulk=costs["cost_bulk"], dt=info["dt"], terminated=terminated,
                               truncated=truncated, v_primal=vp, v_ctrl=vc, v_rt=vr, v_bulk=vb,
                               next_v_primal=nvp, next_v_ctrl=nvc, next_v_rt=nvr, next_v_bulk=nvb,
                               episode_id=episode, worker_id=0,
                               ctrl_violations=costs["ctrl_violations"], ctrl_resolved=costs["ctrl_resolved"],
                               rt_violations=costs["rt_violations"], rt_resolved=costs["rt_resolved"])
            ep_reward += reward_value
            if info.get("direct_action"):
                action_history.append({"steps_done": steps_done, **info["direct_action"]})
            for key, value in info.get("reward_terms", {}).items():
                ep_terms[key] = ep_terms.get(key, 0.0)+float(value)
            state = obs
            if terminated or truncated:
                row = {"episode": episode, "scenario_id": train_rows[current_scenario][0]["id"],
                       "seed": train_scenarios[current_scenario]["seed"],
                       "steps_done": steps_done, "episode_reward": ep_reward,
                       "reward_term_sums": ep_terms}
                write_json(out/f"episode_{episode:04d}.json", row)
                episode += 1
                current_scenario = (current_scenario+1) % len(train_scenarios)
                state, _ = env.reset(seed=args.seed+episode,
                                     scenario_override=train_scenarios[current_scenario])
                ep_reward, ep_terms = 0.0, {}
            if len(trainer.buffer) >= args.rollout_steps or steps_done >= args.total_steps:
                stats = trainer.train_step()
                stats["steps_done"] = steps_done
                stats["transitions_done"] = steps_done
                stats["elapsed_seconds"] = time.perf_counter()-start
                history.append(stats)
                write_json(out/"train_history.json", history)
                write_json(out/"action_history.json", action_history)
                torch.save({"model": model.state_dict(), "state_dim": 51, "hidden_dim": 128,
                            "action_dim": 9, "init_std": .22, "seed": args.seed,
                            "state_feature_schema": "unique_udp_payload_bytes_v1",
                            "scheduler_action_schema": "bounded_421_residual_v1",
                            "path_share_action_schema": "sigmoid_logits_v1",
                            "route_action_schema": "qos_current_flow_split_v1",
                            "steps_done": stats["transitions_done"], "update": trainer.update_count}, out/"last.pt")
                if args.snapshot_interval > 0 and steps_done % args.snapshot_interval == 0:
                    torch.save({"model": model.state_dict(), "state_dim": 51, "hidden_dim": 128,
                                "action_dim": 9, "init_std": .22, "seed": args.seed,
                                "state_feature_schema": "unique_udp_payload_bytes_v1",
                                "scheduler_action_schema": "bounded_421_residual_v1",
                                "path_share_action_schema": "sigmoid_logits_v1",
                                "route_action_schema": "qos_current_flow_split_v1",
                                "steps_done": steps_done, "update": trainer.update_count},
                               out/f"checkpoint_step_{steps_done:06d}.pt")
                print(json.dumps(stats), flush=True)
        torch.save({"model": model.state_dict(), "state_dim": 51, "hidden_dim": 128,
                    "action_dim": 9, "init_std": .22, "seed": args.seed,
                    "state_feature_schema": "unique_udp_payload_bytes_v1",
                    "scheduler_action_schema": "bounded_421_residual_v1",
                    "path_share_action_schema": "sigmoid_logits_v1",
                    "route_action_schema": "qos_current_flow_split_v1",
                    "steps_done": args.total_steps, "update": trainer.update_count}, out/"model.pt")
    finally:
        env.close()
    write_json(out/"training_diagnostics.json", {"transitions": steps_done,
        "episodes": episode, "updates": trainer.update_count,
        "training_seconds": time.perf_counter()-start,
        "mean_reward_advantage_std": [r["adv_reward_std"] for r in history],
        "control_weighted_cost_advantage_std": [r["adv_control_weighted_std"] for r in history],
        "realtime_weighted_cost_advantage_std": [r["adv_realtime_weighted_std"] for r in history],
        "action_adaptation": "per-state six-dimensional direct continuous routing and scheduler actions"})


if __name__ == "__main__":
    main()
