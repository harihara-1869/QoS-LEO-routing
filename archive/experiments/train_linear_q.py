"""Train genuine Linear Q-learning with matched scenario splits."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from packet_backend.learning.env import SatelliteRoutingEnv
from packet_backend.learning.linear_q import (
    LINEAR_Q_PRESETS,
    LinearQPolicy,
)
from packet_backend.learning.constraints import ConstraintConfig


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def packet_metrics(flows, duration):

    flows = list(flows.values())

    def compliance(class_id):

        members = [
            f for f in flows
            if f["class_id"] == class_id
        ]

        on_time = sum(f["on_time"] for f in members)

        resolved = on_time + sum(
            f["late"]
            + f["deadline_dropped"]
            + f["deadline_expired"]
            for f in members
        )

        return on_time, resolved

    ctrl_on, ctrl_res = compliance(0)
    rt_on, rt_res = compliance(1)

    generated = sum(f["udp_generated"] for f in flows)
    delivered = sum(f["udp_delivered"] for f in flows)

    bulk_bytes = sum(
        (f["udp_delivered_bytes"] if f["udp_generated"] else f["tcp_delivered_bytes"])
        for f in flows
        if f["class_id"] == 2
    )

    return {
        "ctrl_on": ctrl_on,
        "ctrl_res": ctrl_res,
        "rt_on": rt_on,
        "rt_res": rt_res,
        "generated": generated,
        "delivered": delivered,
        "bulk_bytes": bulk_bytes,
        "duration": duration,
    }


def summarize(rows):

    totals = {
        key: sum(r[key] for r in rows)
        for key in rows[0]
    }

    def percentage(a, b):
        return 100.0 * a / b if b else None

    return {
        "ctrl_on_time_pct": percentage(
            totals["ctrl_on"], totals["ctrl_res"]
        ),
        "rt_on_time_pct": percentage(
            totals["rt_on"], totals["rt_res"]
        ),
        "pdr_pct": percentage(
            totals["delivered"], totals["generated"]
        ),
        "bulk_kbps": (
            totals["bulk_bytes"] * 8
            / max(totals["duration"], 1e-9)
            / 1000
        ),
    }


def validate(policy, scenarios, output_dir):

    env = SatelliteRoutingEnv(
        scenarios[0],
        output_dir / "val_scratch",
        obs_mode="compact",
        constraint_config=ConstraintConfig(
            target_ctrl_miss=0.05,
            target_rt_miss=0.05,
        ),
    )

    rows = []

    try:
        for sc in scenarios:

            state, _ = env.reset(
                seed=int(sc["seed"]),
                scenario_override=sc,
            )

            done = False

            while not done:

                action = policy.select_action(
                    state,
                    deterministic=True,
                )

                env.factor_baselines = LINEAR_Q_PRESETS[action]

                state, _, _, terminated, truncated, info = (
                    env.step(np.zeros(18, dtype=np.float32))
                )

                done = terminated or truncated

            rows.append(
                packet_metrics(
                    info["flow_telemetry"],
                    float(info["time_s"]),
                )
            )

    finally:
        env.close()

    metrics = summarize(rows)

    ctrl = metrics["ctrl_on_time_pct"]
    rt = metrics["rt_on_time_pct"]
    pdr = metrics["pdr_pct"]
    bulk = metrics["bulk_kbps"]

    if any(v is None for v in (ctrl, rt, pdr)):
        raise RuntimeError("Insufficient validation packet outcomes")

    score = (
        0.40 * ctrl / 100
        + 0.40 * rt / 100
        + 0.10 * min(bulk / 5500, 1.5)
        + 0.10 * pdr / 100
    )

    if ctrl < 85 or rt < 85:
        score -= 0.50

    return {
        **{f"val_{k}": v for k, v in metrics.items()},
        "val_pareto_score": score,
        "val_scenario_count": len(scenarios),
        "val_duration_s": sum(r["duration"] for r in rows),
        "val_feasible": ctrl >= 95 and rt >= 95,
    }


def train_linear_q(
    scenario,
    episodes,
    output_dir,
    seed=42,
    lr=0.01,
    gamma=0.99,
    epsilon_start=0.30,
    epsilon_end=0.05,
    *,
    scenario_manifest=None,
    total_steps=None,
    eval_every=1024,
    resume=False,
):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if total_steps is None and episodes is None:
        episodes = 20

    if total_steps is not None and total_steps <= 0:
        raise ValueError("total_steps must be positive")

    if episodes is not None and episodes <= 0:
        raise ValueError("episodes must be positive")

    if eval_every <= 0:
        raise ValueError("eval_every must be positive")

    # Load the same training and validation scenarios
    # used by Compact NS-CRPO.

    if scenario_manifest is not None:

        manifest = json.loads(
            Path(scenario_manifest).read_text()
        )

        train_scenarios = [
            json.loads(Path(entry["path"]).read_text())
            for entry in manifest["splits"]["train"]
        ]

        val_scenarios = [
            json.loads(Path(entry["path"]).read_text())
            for entry in manifest["splits"]["val"]
        ]

        assert len(train_scenarios) == 10
        assert len(val_scenarios) == 5

        for sc in train_scenarios + val_scenarios:

            qos = sc["qos"]

            assert qos["scheduler"] == "hybrid_edf_drr"
            assert qos["targets"]["CONTROL"]["deadline_s"] == 0.075
            assert qos["targets"]["REALTIME"]["deadline_s"] == 0.100

    else:

        sc = json.loads(Path(scenario).read_text())
        train_scenarios = [sc]
        val_scenarios = []

    policy = LinearQPolicy(
        lr=lr,
        gamma=gamma,
        epsilon=epsilon_start,
        seed=seed,
    )

    settings = {
        "train_scenarios": train_scenarios,
        "val_scenarios": val_scenarios,
        "seed": seed,
        "lr": lr,
        "gamma": gamma,
        "epsilon_start": epsilon_start,
        "epsilon_end": epsilon_end,
        "total_steps": total_steps,
        "episodes": episodes,
        "eval_every": eval_every,
    }

    history = []
    steps_done = 0
    episodes_done = 0
    next_eval = eval_every

    best_score = None
    best_feasible = None

    elapsed_before = 0.0

    resume_path = output_dir / "resume_state.json"

    if resume:

        saved = json.loads(resume_path.read_text())

        if saved["settings"] != settings:
            raise ValueError("Training settings changed")

        policy.weights = np.asarray(
            saved["weights"],
            dtype=np.float32,
        )

        policy.rng.bit_generator.state = saved["rng_state"]

        history = saved["history"]
        steps_done = saved["steps_done"]
        episodes_done = saved["episodes_done"]
        next_eval = saved["next_eval"]

        best_score = saved["best_score"]
        best_feasible = saved["best_feasible"]

        elapsed_before = saved["elapsed_s"]

        print(
            f"Resumed at {steps_done} transitions",
            flush=True,
        )

    elif resume_path.exists() or (output_dir / "linear_q.json").exists():
        raise FileExistsError(
            "Output already exists. Use --resume or another directory."
        )

    env = SatelliteRoutingEnv(
        train_scenarios[0],
        output_dir / "sim_scratch",
        obs_mode="compact",
        constraint_config=ConstraintConfig(
            target_ctrl_miss=0.05,
            target_rt_miss=0.05,
        ),
    )

    start = time.perf_counter()

    def finished():

        if total_steps is not None:
            return steps_done >= total_steps

        return episodes_done >= episodes

    try:

        while not finished():

            # Rotate through all ten training scenarios.
            scenario_index = episodes_done % len(train_scenarios)

            state, _ = env.reset(
                seed=seed + episodes_done,
                scenario_override=train_scenarios[scenario_index],
            )

            done = False
            ep_reward = 0.0
            ep_steps = 0

            while not done and not (
                total_steps is not None
                and steps_done >= total_steps
            ):

                if total_steps is not None:
                    fraction = steps_done / max(total_steps - 1, 1)
                else:
                    fraction = episodes_done / max(episodes - 1, 1)

                policy.epsilon = (
                    epsilon_start
                    + fraction * (epsilon_end - epsilon_start)
                )

                action = policy.select_action(
                    state,
                    deterministic=False,
                )

                env.factor_baselines = LINEAR_Q_PRESETS[action]

                next_state, reward, costs, terminated, truncated, info = (
                    env.step(np.zeros(18, dtype=np.float32))
                )

                # Existing Q-learning algorithm is unchanged.
                policy.td_update(
                    state,
                    action,
                    reward,
                    next_state,
                    terminated,
                )

                if not np.isfinite(policy.weights).all():
                    raise FloatingPointError("Nonfinite Q-learning weights")

                state = next_state
                ep_reward += reward

                ep_steps += 1
                steps_done += 1

                done = terminated or truncated

            env.close()

            episodes_done += 1

            metrics = summarize([
                packet_metrics(
                    info["flow_telemetry"],
                    float(info["time_s"]),
                )
            ])

            row = {
                "episode": episodes_done,
                "scenario_index": scenario_index,
                "steps": ep_steps,
                "steps_done": steps_done,
                "reward": ep_reward,
                "mean_step_reward": ep_reward / ep_steps,
                "epsilon": policy.epsilon,
                "partial_episode": not done,
                **metrics,
            }

            # Periodic validation on all five scenarios.
            if val_scenarios and (
                steps_done >= next_eval or finished()
            ):

                stats = validate(
                    policy,
                    val_scenarios,
                    output_dir,
                )

                row.update(stats)

                score = stats["val_pareto_score"]

                policy.save(
                    output_dir / "checkpoints"
                    / f"step_{steps_done:06d}.json"
                )

                if best_score is None or score > best_score:

                    best_score = score

                    policy.save(
                        output_dir / "best_pareto.json"
                    )

                if stats["val_feasible"] and (
                    best_feasible is None
                    or score > best_feasible
                ):

                    best_feasible = score

                    policy.save(
                        output_dir / "best_feasible.json"
                    )

                while next_eval <= steps_done:
                    next_eval += eval_every

                print(
                    f"[Validation] "
                    f"Scenarios={stats['val_scenario_count']} | "
                    f"Ctrl={stats['val_ctrl_on_time_pct']:.2f}% | "
                    f"RT={stats['val_rt_on_time_pct']:.2f}% | "
                    f"PDR={stats['val_pdr_pct']:.2f}% | "
                    f"Bulk={stats['val_bulk_kbps']:.2f} kbps | "
                    f"Score={score:.6f}",
                    flush=True,
                )

            row["elapsed_s"] = (
                elapsed_before + time.perf_counter() - start
            )

            history.append(row)

            policy.save(output_dir / "last_model.json")

            write_json(
                output_dir / "train_history.json",
                history,
            )

            write_json(
                resume_path,
                {
                    "settings": settings,
                    "weights": policy.weights.tolist(),
                    "rng_state": policy.rng.bit_generator.state,
                    "history": history,
                    "steps_done": steps_done,
                    "episodes_done": episodes_done,
                    "next_eval": next_eval,
                    "best_score": best_score,
                    "best_feasible": best_feasible,
                    "elapsed_s": row["elapsed_s"],
                },
            )

            budget = (
                total_steps
                if total_steps is not None
                else f"{episodes} episodes"
            )

            def fmt(value):
                return "--" if value is None else f"{value:.2f}"

            print(
                f"[LinearQ] Ep {episodes_done} | "
                f"Steps {steps_done}/{budget} | "
                f"Rew {ep_reward:+.3f} | "
                f"Eps {policy.epsilon:.3f} | "
                f"Ctrl {fmt(metrics['ctrl_on_time_pct'])}% | "
                f"RT {fmt(metrics['rt_on_time_pct'])}% | "
                f"PDR {fmt(metrics['pdr_pct'])}% | "
                f"Bulk {metrics['bulk_kbps']:.2f} kbps | "
                f"{row['elapsed_s']:.1f}s",
                flush=True,
            )

    finally:
        env.close()

    # Select best feasible model, otherwise best weighted score.
    if best_feasible is not None:
        selected = output_dir / "best_feasible.json"
    elif best_score is not None:
        selected = output_dir / "best_pareto.json"
    else:
        selected = output_dir / "last_model.json"

    checkpoint = output_dir / "linear_q.json"

    write_json(
        checkpoint,
        json.loads(selected.read_text()),
    )

    return checkpoint


def main():

    parser = argparse.ArgumentParser(
        description="Train genuine LinearQPolicy baseline"
    )

    sources = parser.add_mutually_exclusive_group()

    sources.add_argument(
        "--scenario",
        type=Path,
        default=Path("scenarios/phase5/normal.json"),
    )

    sources.add_argument(
        "--scenario-manifest",
        type=Path,
    )

    budget = parser.add_mutually_exclusive_group()

    budget.add_argument("--episodes", type=int)
    budget.add_argument("--total-steps", type=int)

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/v2_linear_q"),
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=1024)
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    checkpoint = train_linear_q(
        args.scenario,
        args.episodes,
        args.output_dir,
        args.seed,
        args.lr,
        scenario_manifest=args.scenario_manifest,
        total_steps=args.total_steps,
        eval_every=args.eval_every,
        resume=args.resume,
    )

    print(f"Saved Linear Q weights to {checkpoint}")


if __name__ == "__main__":
    main()
