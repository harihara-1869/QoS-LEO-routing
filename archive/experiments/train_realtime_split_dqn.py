"""Short Double-DQN pilot for discrete Realtime path-splitting ratios only."""
from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

from experiments.final_study import split_scenarios, write_json
from packet_backend.build import build_engine
from packet_backend.learning.env import SatelliteRoutingEnv
from packet_backend.learning.realtime_split_dqn import (
    ACTION_HOLD_S, ACTION_SHARES, RealtimeSplitQNetwork,
)


def _delta(after, before, key):
    return max(0, int(after.get(key, 0)) - int(before.get(key, 0)))


def packet_outcome_reward(previous: dict, current: dict, plan: dict) -> tuple[float, dict]:
    """Reward unique observed packet outcomes over one held-action interval."""
    old = previous.get("flow_telemetry", {})
    new = current.get("flow_telemetry", {})
    per_class = {i: {"generated": 0, "delivered": 0, "dropped": 0,
                     "on_time": 0, "late": 0, "delivered_bytes": 0}
                 for i in range(3)}
    flow_meta = {int(f["id"]): f for f in plan["flows"]}
    for fid, after in new.items():
        fid = int(fid)
        before = old.get(fid, {})
        cls = int(after.get("class_id", flow_meta.get(fid, {}).get("class_id", 2)))
        row = per_class[cls]
        row["generated"] += _delta(after, before, "udp_generated")
        row["delivered"] += _delta(after, before, "udp_delivered")
        row["dropped"] += _delta(after, before, "udp_dropped")
        row["on_time"] += _delta(after, before, "on_time")
        row["late"] += _delta(after, before, "late")
        meta = flow_meta.get(fid, {})
        byte_key = "udp_delivered_bytes" if meta.get("protocol") == "udp" else "tcp_delivered_bytes"
        row["delivered_bytes"] += _delta(after, before, byte_key)

    control, realtime, bulk = per_class[0], per_class[1], per_class[2]
    c_resolved = max(control["generated"], 20)
    rt_resolved = max(realtime["generated"], 20)
    total_generated = max(sum(v["generated"] for v in per_class.values()), 20)
    total_dropped = sum(v["dropped"] for v in per_class.values())
    c_failure = control["late"] + control["dropped"]
    rt_score = (realtime["on_time"] - .75*realtime["late"] - .90*realtime["dropped"]) / rt_resolved
    control_score = .8*(control["on_time"] - 1.2*c_failure) / c_resolved
    rt_expired = sum(_delta(new.get(fid, {}), old.get(fid, {}), "deadline_expired")
                     for fid, meta in flow_meta.items() if meta.get("class_id") == 1)
    # Expiration is a modest early-risk signal; final late/drop remains the unique outcome penalty.
    deadline_risk_penalty = .1*rt_expired/rt_resolved
    bulk_goodput_reward = .05*bulk["delivered_bytes"]/100_000.0
    bulk_drop_penalty = .10*bulk["dropped"]/max(bulk["generated"], 20)
    pdr_drop_penalty = .20*total_dropped/total_generated
    parts = {
        "realtime_on_time_and_failure_score": float(rt_score),
        "control_preservation_score": float(control_score),
        "bulk_goodput_reward": float(bulk_goodput_reward),
        "deadline_expiry_risk_penalty": float(-deadline_risk_penalty),
        "bulk_drop_penalty": float(-bulk_drop_penalty),
        "all_class_pdr_drop_penalty": float(-pdr_drop_penalty),
        "reward": float(rt_score + control_score + bulk_goodput_reward
                         - deadline_risk_penalty - bulk_drop_penalty - pdr_drop_penalty),
        "outcomes": {"control": control, "realtime": realtime, "bulk": bulk},
    }
    return parts["reward"], parts


class Replay:
    def __init__(self, capacity: int = 4000):
        self.rows = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.rows.append((np.asarray(state, np.float32).copy(), int(action), float(reward),
                          np.asarray(next_state, np.float32).copy(), float(done)))

    def sample(self, size: int, rng: np.random.Generator):
        idx = rng.choice(len(self.rows), size=size, replace=False)
        rows = [self.rows[int(i)] for i in idx]
        s, a, r, n, d = zip(*rows)
        return (torch.as_tensor(np.stack(s)), torch.as_tensor(a, dtype=torch.long),
                torch.as_tensor(r, dtype=torch.float32), torch.as_tensor(np.stack(n)),
                torch.as_tensor(d, dtype=torch.float32))


def _save(path, model, target, steps, seed, optimizer=None, replay_size=0):
    payload = {"architecture": "realtime_split_double_dqn_v1", "state_dim": model.state_dim,
               "hidden_dim": model.hidden_dim, "action_shares": ACTION_SHARES,
               "decision_hold_s": ACTION_HOLD_S, "steps_done": steps, "seed": seed,
               "model": model.state_dict(), "target": target.state_dict(),
               "replay_size": replay_size}
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="scenarios/v2_splits/manifest.json")
    p.add_argument("--seed", type=int, default=62)
    p.add_argument("--decision-steps", type=int, default=50,
                   help="DQN decisions; default is two 5-second burst/overload episodes")
    p.add_argument("--output", default="runs/realtime_split_dqn_seed62")
    p.add_argument("--resume-checkpoint",
                   help="continue optimizer/model state from a preserved pilot checkpoint")
    args = p.parse_args()
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    train_rows = list(split_scenarios(args.manifest, "train", expected_count=10))
    selected_ids = (("train_000", "train_001", "train_009") if args.resume_checkpoint
                    else ("train_007", "train_009"))
    selected = [next(row for row in train_rows if row[0]["id"] == name)
                for name in selected_ids]
    if args.decision_steps < 25 or args.decision_steps > 100:
        raise ValueError("Keep this pilot short: decision-steps must be in [25,100]")
    hold_ticks = 4  # 4 x the configured 50 ms simulator control interval = 200 ms.
    model = RealtimeSplitQNetwork().cpu()
    target = RealtimeSplitQNetwork().cpu()
    target.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    start_steps = 0
    if args.resume_checkpoint:
        resumed = torch.load(args.resume_checkpoint, map_location="cpu", weights_only=True)
        if resumed.get("architecture") != "realtime_split_double_dqn_v1":
            raise ValueError("Cannot continue from a different model architecture")
        model.load_state_dict(resumed["model"])
        target.load_state_dict(resumed.get("target", resumed["model"]))
        if "optimizer" in resumed:
            optimizer.load_state_dict(resumed["optimizer"])
        start_steps = int(resumed.get("steps_done", 0))
    loss_fn = nn.SmoothL1Loss()
    replay = Replay()
    _save(out / f"checkpoint_step_{start_steps:06d}.pt", model, target, start_steps, args.seed)
    env = SatelliteRoutingEnv(selected[0][0]["path"], out / "environment",
                              obs_mode="realtime_split", use_queue_forecast=True,
                              use_orbital_forecast=True, binary=build_engine())
    decisions = start_steps
    local_decisions = 0
    gradient_steps = 0
    history, action_log, q_rows, reward_terms = [], [], [], []
    started = time.perf_counter()
    try:
        episode_index = 0
        state, reset_info = env.reset(seed=selected[0][0]["seed"],
                                      scenario_override=selected[0][1])
        obs = reset_info["observation"]
        while local_decisions < args.decision_steps:
            scenario_row = selected[episode_index % len(selected)]
            if episode_index > 0:
                state, reset_info = env.reset(seed=scenario_row[0]["seed"],
                                              scenario_override=scenario_row[1])
                obs = reset_info["observation"]
            ep_start = local_decisions
            ep_reward = 0.0
            while local_decisions < args.decision_steps and local_decisions - ep_start < 25:
                state_before = np.asarray(state, np.float32).copy()
                q = model(torch.as_tensor(state_before).unsqueeze(0)).detach().numpy()[0]
                epsilon = max(.10, .80 - .70*local_decisions/max(args.decision_steps, 1))
                if rng.random() < epsilon:
                    action = int(rng.integers(0, len(ACTION_SHARES)))
                else:
                    action = int(np.argmax(q))
                start_obs = obs
                next_state = state
                done = False
                used_ticks = 0
                for _ in range(hold_ticks):
                    next_state, _, _, terminated, truncated, info = env.step(
                        np.asarray([ACTION_SHARES[action]], dtype=np.float32))
                    obs = info["observation"]
                    used_ticks += 1
                    done = bool(terminated or truncated)
                    if done:
                        break
                outcome_reward, terms = packet_outcome_reward(start_obs, obs, env.plan)
                replay.add(state_before, action, outcome_reward, next_state, done)
                ep_reward += outcome_reward
                decisions += 1
                local_decisions += 1
                action_log.append({"decision": decisions, "scenario_id": scenario_row[0]["id"],
                                   "seed": scenario_row[0]["seed"], "time_s": start_obs["time_s"],
                                   "action_index": action, "alternate_share": ACTION_SHARES[action],
                                   "epsilon": epsilon, "q_values": q.tolist(),
                                   "held_control_ticks": used_ticks,
                                   "simulated_hold_s": used_ticks*scenario_row[1]["control_interval_s"],
                                   "reward_terms": terms})
                q_rows.append({"scenario_id": scenario_row[0]["id"],
                               "state_time_s": start_obs["time_s"],
                               "q_values": q.tolist(), "chosen_action": action})
                reward_terms.append(terms)
                if len(replay.rows) >= 16:
                    states, actions, rewards, next_states, dones = replay.sample(16, rng)
                    q_taken = model(states).gather(1, actions[:, None]).squeeze(1)
                    with torch.no_grad():
                        next_actions = model(next_states).argmax(dim=1, keepdim=True)
                        bootstrap = target(next_states).gather(1, next_actions).squeeze(1)
                        targets = rewards + .97*(1.0-dones)*bootstrap
                    loss = loss_fn(q_taken, targets)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
                    gradient_steps += 1
                    if gradient_steps % 20 == 0:
                        target.load_state_dict(model.state_dict())
                state = next_state
                if done:
                    break
            episode_index += 1
            history.append({"episode": episode_index-1, "scenario_id": scenario_row[0]["id"],
                            "seed": scenario_row[0]["seed"], "decisions": decisions-ep_start,
                            "episode_reward": ep_reward, "steps_done": decisions,
                            "replay_size": len(replay.rows), "gradient_steps": gradient_steps})
            write_json(out / "train_history.json", history)
            if decisions % 25 == 0:
                _save(out / f"checkpoint_step_{decisions:06d}.pt", model, target,
                      decisions, args.seed, optimizer, len(replay.rows))
        _save(out / "model.pt", model, target, decisions, args.seed,
              optimizer, len(replay.rows))
    finally:
        env.close()
    write_json(out / "action_history.json", action_log)
    write_json(out / "q_value_training_states.json", q_rows)
    write_json(out / "reward_terms.json", reward_terms)
    write_json(out / "training_diagnostics.json", {
        "algorithm": "Double DQN", "steps_done": decisions,
        "additional_decisions": local_decisions, "simulator_control_steps": local_decisions*hold_ticks,
        "decision_hold_s": ACTION_HOLD_S, "topology_and_route_updates_s": .05,
        "action_shares": list(ACTION_SHARES), "replay_size": len(replay.rows),
        "gradient_steps": gradient_steps,
        "action_counts": {str(i): sum(x["action_index"] == i for x in action_log)
                          for i in range(len(ACTION_SHARES))},
        "mean_reward": float(np.mean([x["reward_terms"]["reward"] for x in action_log])),
        "training_seconds": time.perf_counter()-started,
        "scheduler_update_command_sent": False, "scheduler": "hybrid_edf_drr",
        "train_scenarios": [{"id": row[0]["id"], "seed": row[0]["seed"]} for row in selected],
        "resumed_from": args.resume_checkpoint,
        "validation_gradients": False, "test_split_used": False,
    })
    write_json(out / "resolved_config.json", {
        "algorithm": "Double DQN", "architecture": "51-64-64-4 compact MLP",
        "state_features": "causal compact-access: ground-link queue delay/backlog, offered load, residual capacity, competing class demand, deadline slack and recent packet outcomes",
        "action_semantics": "direct Realtime alternate-path share; QoS Current primary routing; Control/Bulk routes unchanged",
        "action_shares": list(ACTION_SHARES), "action_hold_s": ACTION_HOLD_S,
        "route_topology_refresh_s": .05, "discount_per_decision": .97,
        "replay_capacity": 4000, "batch_size": 16, "replay_warmup": 16,
        "target_sync_gradient_steps": 20, "learning_rate": .0003,
        "epsilon": {"start": .80, "end": .10, "schedule": "linear over pilot decisions"},
        "reward": "Realtime on-time outcomes with late/drop penalties, Control preservation, Bulk delivered payload, deadline-expiry risk and all-class PDR drop penalties",
        "scheduler": "scenario hybrid_edf_drr; no scheduler commands",
        "training_split_only": True, "validation_used_for_gradients": False,
        "confirmation_split_used": False, "seed": args.seed,
        "decision_steps": args.decision_steps, "resume_checkpoint": args.resume_checkpoint,
    })
    print(json.dumps({"steps_done": decisions, "additional_decisions": local_decisions,
                      "replay_size": len(replay.rows),
                      "gradient_steps": gradient_steps, "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
