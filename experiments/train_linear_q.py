"""Train genuine Linear Q-learning (linear_q) baseline over 7 valid routing presets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from packet_backend.learning.env import SatelliteRoutingEnv
from packet_backend.learning.simpler_rl import LINEAR_Q_PRESETS, LinearQPolicy


def train_linear_q(
    scenario: Path,
    episodes: int,
    output_dir: Path,
    seed: int = 42,
    lr: float = 0.01,
    gamma: float = 0.99,
    epsilon_start: float = 0.3,
    epsilon_end: float = 0.05,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    env = SatelliteRoutingEnv(scenario, output_dir / "sim_scratch", obs_mode="compact")
    policy = LinearQPolicy(lr=lr, gamma=gamma, epsilon=epsilon_start, seed=seed)

    history = []
    try:
        for ep in range(1, episodes + 1):
            frac = (ep - 1) / max(episodes - 1, 1)
            policy.epsilon = epsilon_start + frac * (epsilon_end - epsilon_start)
            state, _ = env.reset(seed=seed + ep)
            done = False
            ep_reward = 0.0
            steps = 0
            while not done:
                action_idx = policy.select_action(state, deterministic=False)
                factors = LINEAR_Q_PRESETS[action_idx]
                # Map preset factors back to inverse tanh? Instead, pass u=0? No, env expects u_tanh,
                # so let's decode directly OR step env with preset via small helper:
                # Actually, we can step env using factor_baselines=factors and action=zeros!
                env.factor_baselines = factors
                next_state, reward, costs, terminated, truncated, info = env.step(np.zeros(18, dtype=np.float32))
                done = terminated or truncated
                td_err = policy.td_update(state, action_idx, reward, next_state, terminated)
                state = next_state
                ep_reward += reward
                steps += 1
            history.append({"episode": ep, "reward": ep_reward, "steps": steps, "epsilon": policy.epsilon})
            print(f"[LinearQ] Ep {ep}/{episodes} | Reward={ep_reward:.3f} | Eps={policy.epsilon:.3f}", flush=True)
    finally:
        env.close()

    ckpt_path = output_dir / "linear_q.json"
    policy.save(ckpt_path)
    (output_dir / "train_history.json").write_text(json.dumps(history, indent=2))
    return ckpt_path


def main():
    parser = argparse.ArgumentParser(description="Train genuine LinearQPolicy baseline")
    parser.add_argument("--scenario", type=Path, default=Path("scenarios/phase5/normal.json"))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/v2_linear_q"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.01)
    args = parser.parse_args()
    ckpt = train_linear_q(args.scenario, args.episodes, args.output_dir, args.seed, args.lr)
    print(f"Saved LinearQ weights to {ckpt}")


if __name__ == "__main__":
    main()
