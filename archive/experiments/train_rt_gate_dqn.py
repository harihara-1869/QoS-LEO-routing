"""Train a compact Double-DQN gate for Realtime routing on the train split only."""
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

from experiments.final_study import ROOT, split_scenarios, write_json
from packet_backend.build import build_engine
from packet_backend.learning.env import SatelliteRoutingEnv
from packet_backend.learning.rt_gate_dqn import RTGateQNetwork


def local_realtime_reward(previous: dict, current: dict, realtime_flow_ids: set[int]) -> float:
    old = previous.get("flow_telemetry", {})
    new = current.get("flow_telemetry", {})
    ontime = delivered = dropped = violations = 0
    for fid in realtime_flow_ids:
        before, after = old.get(fid, {}), new.get(fid, {})
        delta = lambda key: max(0, int(after.get(key, 0)) - int(before.get(key, 0)))
        ontime += delta("on_time")
        delivered += delta("udp_delivered")
        dropped += delta("udp_dropped")
        violations += delta("late") + delta("deadline_dropped") + delta("deadline_expired")
    # Timely packets dominate; delivery and drops keep the gate from improving compliance
    # by shedding difficult packets. Reference scale is 20 RT packets per control interval.
    return (ontime - .35 * violations + .10 * delivered - .10 * dropped) / 20.0


class Replay:
    def __init__(self, capacity=20_000):
        self.rows = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.rows.append((np.asarray(state, np.float32).copy(), int(action), float(reward),
                          np.asarray(next_state, np.float32).copy(), float(done)))

    def sample(self, size, rng):
        rows = rng.sample(self.rows, size)
        s, a, r, n, d = zip(*rows)
        return (torch.as_tensor(np.stack(s)), torch.as_tensor(a, dtype=torch.long),
                torch.as_tensor(r, dtype=torch.float32), torch.as_tensor(np.stack(n)),
                torch.as_tensor(d, dtype=torch.float32))


def expert_bin(expert):
    return -1.0 + (int(expert) + .5) * (2.0 / 7.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-manifest", default="scenarios/v2_splits/manifest.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-steps", type=int, default=1000)
    parser.add_argument("--output-dir", default="runs/v6_rt_gate_dqn_seed42")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np_rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train_rows = list(split_scenarios(args.scenario_manifest, "train", expected_count=10))
    if len(train_rows) != 10:
        raise ValueError(f"Expected 10 train scenarios, found {len(train_rows)}")
    model, target = RTGateQNetwork().to(device), RTGateQNetwork().to(device)
    target.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    loss_fn = nn.SmoothL1Loss()
    replay, history, losses = Replay(), [], []
    action_counts = [0, 0]
    steps, gradient_steps, episodes = 0, 0, 0
    started = time.perf_counter()
    env = SatelliteRoutingEnv(train_rows[0][0]["path"], out / "environment", obs_mode="compact_expert_v3",
                              use_queue_forecast=True, use_orbital_forecast=True, binary=build_engine())
    try:
        order = list(range(len(train_rows)))
        random.shuffle(order)
        while steps < args.total_steps:
            idx = order[episodes % len(order)]
            entry, scenario = train_rows[idx]
            state, _ = env.reset(scenario_override=scenario)
            obs = env.last_observation
            rt_ids = {int(f["id"]) for f in env.plan["flows"]
                      if f["class_id"] == 1 and f["protocol"] == "udp"}
            ep_reward, ep_actions, ep_losses, ep_steps = 0.0, [0, 0], [], 0
            terminated = False
            while not terminated and steps < args.total_steps:
                epsilon = max(.08, 1.0 - .92 * steps / max(args.total_steps, 1))
                if np_rng.random() < epsilon:
                    action = int(np_rng.integers(0, 2))
                else:
                    with torch.no_grad():
                        action = int(model(torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)).argmax(-1).item())
                action_counts[action] += 1
                ep_actions[action] += 1
                # Control and Bulk retain QoS Current; action selects RT QoS Current (0)
                # or the existing Linear Q routing tree (1).
                rt_expert = 3 if action == 0 else 5
                env_action = np.asarray([expert_bin(3), expert_bin(rt_expert), expert_bin(3)], np.float32)
                previous_obs = obs
                next_state, _, _, terminated, truncated, info = env.step(env_action)
                next_obs = info["observation"]
                reward = local_realtime_reward(previous_obs, next_obs, rt_ids)
                replay.add(state, action, reward, next_state, terminated or truncated)
                ep_reward += reward
                ep_steps += 1
                steps += 1
                if len(replay.rows) >= 64:
                    batch = replay.sample(64, random)
                    s, a, r, ns, done = (x.to(device) for x in batch)
                    q = model(s).gather(1, a[:, None]).squeeze(1)
                    with torch.no_grad():
                        next_a = model(ns).argmax(dim=1, keepdim=True)
                        next_q = target(ns).gather(1, next_a).squeeze(1)
                        y = r + .97 * (1.0 - done) * next_q
                    loss = loss_fn(q, y)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
                    gradient_steps += 1
                    losses.append(float(loss.detach().cpu()))
                    ep_losses.append(float(loss.detach().cpu()))
                    if gradient_steps % 100 == 0:
                        target.load_state_dict(model.state_dict())
                state, obs = next_state, next_obs
                if truncated:
                    terminated = True
            history.append({"episode": episodes, "scenario_id": entry["id"], "seed": entry["seed"],
                            "steps": ep_steps, "rt_local_reward": ep_reward,
                            "action_counts_qos_current_linear_q": ep_actions,
                            "mean_td_loss": float(np.mean(ep_losses)) if ep_losses else None,
                            "epsilon_end": max(.08, 1.0 - .92 * steps / max(args.total_steps, 1)),
                            "steps_done": steps})
            write_json(out / "train_history.json", history)
            torch.save({"architecture": "rt_gate_double_dqn_v1", "state_dim": model.state_dim,
                        "hidden_dim": 128, "actions": ["qos_current", "linear_q"],
                        "gate_margin": .05,
                        "seed": args.seed, "steps_done": steps, "model": model.state_dict(),
                        "target": target.state_dict(), "optimizer": optimizer.state_dict(),
                        "replay_size": len(replay.rows), "rng_state": np_rng.bit_generator.state},
                       out / "last_model.pt")
            episodes += 1
            print(entry["id"], f"steps={steps}", f"reward={ep_reward:.4f}",
                  f"actions={ep_actions}", f"td_loss={history[-1]['mean_td_loss']}", flush=True)
        torch.save({"architecture": "rt_gate_double_dqn_v1", "state_dim": model.state_dim,
                    "hidden_dim": 128, "actions": ["qos_current", "linear_q"],
                    "gate_margin": .05,
                    "seed": args.seed, "steps_done": steps, "model": model.state_dict()}, out / "model.pt")
    finally:
        env.close()
    diagnostics = {"steps": steps, "episodes": episodes, "gradient_steps": gradient_steps,
                   "replay_size": len(replay.rows), "action_counts_qos_current_linear_q": action_counts,
                   "mean_td_loss": float(np.mean(losses)) if losses else None,
                   "training_seconds": time.perf_counter() - started,
                   "mean_q_values_train_states": None}
    write_json(out / "training_diagnostics.json", diagnostics)
    write_json(out / "resolved_config.json", {"architecture": "rt_gate_double_dqn_v1", "algo": "Double DQN",
                "state_dim": model.state_dim, "actions": ["qos_current", "linear_q"],
                "learning_rate": .0005, "discount": .97, "replay_capacity": 20000,
                "batch_size": 64, "target_sync_gradient_steps": 100,
                "epsilon": {"start": 1.0, "end": .08, "schedule": "linear over total_steps"},
                "reward": "local RT on-time - 0.35 violations + 0.10 delivered - 0.10 dropped; /20 packets",
                "train_split_only": True, "manifest": args.scenario_manifest,
                "seed": args.seed, "total_steps": args.total_steps})
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
