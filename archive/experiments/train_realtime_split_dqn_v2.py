"""Balanced, resumable Double-DQN training for state-dependent Realtime splitting."""
from __future__ import annotations

import argparse
from collections import deque
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from experiments.final_study import split_scenarios, write_json
from packet_backend.build import build_engine
from packet_backend.learning.env import SatelliteRoutingEnv
from packet_backend.learning.realtime_split_dqn import (
    ACTION_HOLD_S, ACTION_SHARES, DQN_V2_STATE_DIM, DQN_V2_TEMPORAL_STATE_DIM,
    RealtimeSplitCandidateStateBuilder, RealtimeSplitQNetwork, RunningFeatureNormalizer,
)


GAMMA = .97
N_STEP = 3
REPLAY_CAPACITY = 4000
V2_BATCH_SIZE = 32
V21_BATCH_SIZE = 64
WARMUP = 128
TARGET_SYNC_GRADIENTS = 100
V2_EPSILON_START = .90
V2_EPSILON_END = .10
V2_EPSILON_DECAY_DECISIONS = 2500
EPSILON_START = .55
EPSILON_END = .08
EPSILON_DECAY_DECISIONS = 1500
GAMMA_V21 = .98
N_STEP_V21 = 5
RT_DROP_PENALTY_V21 = 1.50


def _delta(after, before, key):
    return max(0, int(after.get(key, 0)) - int(before.get(key, 0)))


def packet_outcome_reward(previous: dict, current: dict, plan: dict, *,
                          realtime_drop_penalty: float = .90,
                          realtime_pdr_bonus: float = 0.0) -> tuple[float, dict]:
    """Scenario-balanced reward from unique measured outcomes over the 200 ms action hold."""
    old, new = previous.get("flow_telemetry", {}), current.get("flow_telemetry", {})
    dt = max(float(current.get("time_s", 0))-float(previous.get("time_s", 0)), 1e-9)
    per_class = {i: {"generated": 0, "delivered": 0, "dropped": 0, "on_time": 0,
                     "late": 0, "delivered_bytes": 0} for i in range(3)}
    flow_meta = {int(f["id"]): f for f in plan["flows"]}
    bulk_target_bytes = 0.0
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
        if cls == 2:
            if meta.get("protocol") == "udp":
                bulk_target_bytes += _delta(after, before, "udp_generated") * float(meta.get("size", 1000))
            else:
                bulk_target_bytes += float(meta.get("min_goodput_bps") or 20_000.0) * dt / 8.0

    control, realtime, bulk = per_class[0], per_class[1], per_class[2]
    rt_gen = max(realtime["generated"], 1)
    c_gen = max(control["generated"], 1)
    total_gen = max(sum(row["generated"] for row in per_class.values()), 1)
    total_dropped = sum(row["dropped"] for row in per_class.values())
    rt_expired = sum(_delta(new.get(fid, {}), old.get(fid, {}), "deadline_expired")
                     for fid, meta in flow_meta.items() if meta.get("class_id") == 1)

    rt_score = (realtime["on_time"] - .75*realtime["late"] -
                float(realtime_drop_penalty)*realtime["dropped"]) / rt_gen
    control_penalty = -1.25*(control["late"] + control["dropped"]) / c_gen
    bulk_ratio = bulk["delivered_bytes"] / max(bulk_target_bytes, 50_000.0)
    bulk_reward = .12*min(bulk_ratio, 1.25)
    bulk_drop_penalty = -.15*bulk["dropped"] / max(bulk["generated"], 1)
    pdr_penalty = -.20*total_dropped/total_gen
    deadline_risk_penalty = -.05*rt_expired/rt_gen
    realtime_pdr_reward = float(realtime_pdr_bonus)*realtime["delivered"]/rt_gen
    reward = (rt_score + realtime_pdr_reward + control_penalty + bulk_reward +
              bulk_drop_penalty + pdr_penalty + deadline_risk_penalty)
    return float(reward), {
        "reward": float(reward), "realtime_score": float(rt_score),
        "realtime_drop_penalty_weight": float(realtime_drop_penalty),
        "realtime_pdr_bonus_weight": float(realtime_pdr_bonus),
        "realtime_pdr_reward": float(realtime_pdr_reward),
        "control_penalty": float(control_penalty), "bulk_reward": float(bulk_reward),
        "bulk_drop_penalty": float(bulk_drop_penalty), "all_class_pdr_penalty": float(pdr_penalty),
        "deadline_risk_penalty": float(deadline_risk_penalty),
        "outcomes": {"control": control, "realtime": realtime, "bulk": bulk},
    }


class NStepAccumulator:
    def __init__(self, n: int = N_STEP, gamma: float = GAMMA):
        self.n, self.gamma = int(n), float(gamma)
        self.pending = deque()

    def add(self, state, action, reward, next_state, done, scenario_id):
        self.pending.append((np.asarray(state, np.float32).copy(), int(action), float(reward),
                             np.asarray(next_state, np.float32).copy(), bool(done), str(scenario_id)))
        emitted = []
        if len(self.pending) >= self.n:
            # Sliding n-step returns retain one transition for every action.
            emitted.append(self._pop(self.n, pop_count=1))
        if done:
            while self.pending:
                emitted.append(self._pop(min(self.n, len(self.pending)), pop_count=1))
        return emitted

    def _pop(self, count, pop_count=1):
        rows = list(self.pending)[:count]
        first = rows[0]
        ret = sum((self.gamma**i)*row[2] for i, row in enumerate(rows))
        last = rows[-1]
        for _ in range(pop_count):
            self.pending.popleft()
        return (first[0], first[1], float(ret), last[3], float(last[4]),
                self.gamma**count, first[5])


class BalancedReplay:
    def __init__(self, capacity=REPLAY_CAPACITY):
        self.rows = deque(maxlen=capacity)

    def add(self, row):
        self.rows.append(row)

    def sample(self, size, rng):
        groups = {}
        for row in self.rows:
            groups.setdefault(row[6], []).append(row)
        scenario_ids = sorted(groups)
        chosen_ids = rng.choice(scenario_ids, size=size, replace=True)
        rows = [groups[sid][int(rng.integers(0, len(groups[sid])))] for sid in chosen_ids]
        states, actions, rewards, next_states, dones, discounts, _ = zip(*rows)
        return (torch.as_tensor(np.stack(states)), torch.as_tensor(actions, dtype=torch.long),
                torch.as_tensor(rewards, dtype=torch.float32), torch.as_tensor(np.stack(next_states)),
                torch.as_tensor(dones, dtype=torch.float32), torch.as_tensor(discounts, dtype=torch.float32))

    def state_dict(self):
        return [{"state": torch.as_tensor(row[0]), "action": row[1], "reward": row[2],
                 "next_state": torch.as_tensor(row[3]), "done": row[4], "discount": row[5],
                 "scenario_id": row[6]} for row in self.rows]

    def load_state_dict(self, rows):
        self.rows.clear()
        for row in rows:
            self.rows.append((row["state"].cpu().numpy().astype(np.float32), int(row["action"]),
                              float(row["reward"]), row["next_state"].cpu().numpy().astype(np.float32),
                              float(row["done"]), float(row["discount"]), str(row["scenario_id"])))


def _checkpoint(path, model, target, optimizer, normalizer, replay, *, steps, gradient_steps,
                rng, seed, episodes_done, state_dim, temporal, gamma, n_step, batch_size,
                realtime_drop_penalty, epsilon_origin, epsilon_start, epsilon_end,
                epsilon_decay, action_shares=ACTION_SHARES, realtime_pdr_bonus=0.0,
                include_replay=True):
    architecture = ("realtime_split_double_dqn_v2_2" if tuple(action_shares) != ACTION_SHARES
                    else "realtime_split_double_dqn_v2_temporal" if temporal
                    else "realtime_split_double_dqn_v2")
    feature_schema = ("compact_access_candidate_paths_temporal_v2_1" if temporal
                      else "compact_access_candidate_paths_v2")
    payload = {
        "architecture": architecture, "state_feature_schema": feature_schema,
        "state_dim": state_dim, "hidden_dim": model.hidden_dim,
        "action_shares": tuple(action_shares), "decision_hold_s": ACTION_HOLD_S,
        "steps_done": int(steps), "gradient_steps": int(gradient_steps),
        "episodes_done": int(episodes_done), "seed": int(seed),
        "gamma": float(gamma), "n_step": int(n_step), "batch_size": int(batch_size),
        "realtime_drop_penalty": float(realtime_drop_penalty),
        "realtime_pdr_bonus": float(realtime_pdr_bonus),
        "epsilon_schedule_origin": int(epsilon_origin), "epsilon_start": float(epsilon_start),
        "epsilon_end": float(epsilon_end), "epsilon_decay_decisions": int(epsilon_decay),
        "model": model.state_dict(), "target": target.state_dict(),
        "optimizer": optimizer.state_dict(), "state_normalizer": normalizer.state_dict(),
        "numpy_rng_state": rng.bit_generator.state, "torch_rng_state": torch.get_rng_state(),
        "replay_size": len(replay.rows),
    }
    if include_replay:
        payload["replay"] = replay.state_dict()
    tmp = Path(path).with_suffix(Path(path).suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _padded_feature_state(state, *, old_dim, new_dim):
    x = state.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(state) else np.asarray(state, np.float32)
    if x.shape != (old_dim,):
        raise ValueError(f"Unexpected replay feature vector shape {x.shape}; expected {(old_dim,)}")
    return np.pad(x, (0, new_dim-old_dim)).astype(np.float32)


def _migrate_v2_payload(saved, model, target, normalizer, replay, history_files, *,
                        new_state_dim, gamma, n_step, realtime_drop_penalty):
    """Warm-expand V2 by temporal inputs; relabel old rewards from logged packet outcomes."""
    old_dim = int(saved["state_dim"])
    if old_dim != DQN_V2_STATE_DIM or new_state_dim != DQN_V2_TEMPORAL_STATE_DIM:
        raise ValueError("Only the recorded 73-to-80 V2 temporal migration is supported")
    model_state = model.state_dict()
    target_state = target.state_dict()
    for destination, source in ((model_state, saved["model"]), (target_state, saved["target"])):
        for key, value in source.items():
            if key == "net.0.weight":
                destination[key].zero_()
                destination[key][:, :old_dim].copy_(value)
            else:
                destination[key].copy_(value)
    model.load_state_dict(model_state)
    target.load_state_dict(target_state)

    old_norm = saved["state_normalizer"]
    normalizer.count = int(old_norm["count"])
    normalizer.mean[:old_dim] = np.asarray(old_norm["mean"], np.float64)
    normalizer.m2[:old_dim] = np.asarray(old_norm["m2"], np.float64)
    # Give new bounded temporal features a unit-variance prior until observations accumulate.
    normalizer.mean[old_dim:] = 0.0
    normalizer.m2[old_dim:] = max(normalizer.count-1, 0)

    logs = []
    for path in history_files:
        with open(path, "r", encoding="utf-8") as handle:
            logs.extend(json.load(handle))
    logs.sort(key=lambda row: int(row["decision"]))
    replay_rows = saved.get("replay", [])
    if len(logs) != len(replay_rows):
        raise ValueError(f"Cannot relabel replay: {len(logs)} action records vs {len(replay_rows)} replay rows")
    immediate = []
    for index, (log, row) in enumerate(zip(logs, replay_rows)):
        if int(log["action_index"]) != int(row["action"]) or str(log["scenario_id"]) != str(row["scenario_id"]):
            raise ValueError(f"Action history/replay order mismatch at transition {index}")
        rt = log["reward_terms"]["outcomes"]["realtime"]
        generated = max(int(rt["generated"]), 1)
        old_reward = float(log["reward_terms"]["reward"])
        old_penalty = float(log["reward_terms"].get("realtime_drop_penalty_weight", .90))
        immediate.append(old_reward-(realtime_drop_penalty-old_penalty)*int(rt["dropped"])/generated)

    converted = []
    for index, row in enumerate(replay_rows):
        scenario = str(row["scenario_id"])
        end = index
        while end+1 < len(replay_rows) and end-index+1 < n_step and str(replay_rows[end+1]["scenario_id"]) == scenario:
            end += 1
        ret = sum((gamma**offset)*immediate[index+offset] for offset in range(end-index+1))
        done = end+1 == len(replay_rows) or str(replay_rows[end+1]["scenario_id"]) != scenario
        next_state = (_padded_feature_state(replay_rows[end]["next_state"], old_dim=old_dim, new_dim=new_state_dim)
                      if done else _padded_feature_state(replay_rows[end+1]["state"], old_dim=old_dim, new_dim=new_state_dim))
        converted.append({
            "state": torch.as_tensor(_padded_feature_state(row["state"], old_dim=old_dim, new_dim=new_state_dim)),
            "action": int(row["action"]), "reward": float(ret), "next_state": torch.as_tensor(next_state),
            "done": float(done), "discount": float(gamma**(end-index+1)), "scenario_id": scenario,
        })
    replay.load_state_dict(converted)
    return int(len(logs))


def _migrate_action_set(saved, model, target, normalizer, replay, history_files, *,
                        old_action_shares, new_action_shares, realtime_pdr_bonus,
                        zero_action_prior=0.0):
    """Warm-start a compact action set, retaining compatible replay transitions."""
    if int(saved["state_dim"]) != DQN_V2_TEMPORAL_STATE_DIM:
        raise ValueError("Action-set migration requires the established 80-feature temporal state")
    if not history_files:
        raise ValueError("Action-set migration requires ordered action histories to relabel replay")
    old_map = {float(v): i for i, v in enumerate(old_action_shares)}
    new_map = {float(v): i for i, v in enumerate(new_action_shares)}
    old_model = saved["model"]
    old_target = saved["target"]
    for destination, source in ((model.state_dict(), old_model), (target.state_dict(), old_target)):
        for key, value in source.items():
            if key not in ("net.6.weight", "net.6.bias"):
                destination[key].copy_(value)
                continue
            for share, new_index in new_map.items():
                if share in old_map:
                    destination[key][new_index].copy_(value[old_map[share]])
                else:
                    lower = max((x for x in old_map if x < share), default=min(old_map))
                    upper = min((x for x in old_map if x > share), default=max(old_map))
                    if lower == upper:
                        destination[key][new_index].copy_(value[old_map[lower]])
                    else:
                        mix = (share-lower)/(upper-lower)
                        destination[key][new_index].copy_(
                            (1-mix)*value[old_map[lower]] + mix*value[old_map[upper]])
    if 0.0 in new_map and zero_action_prior:
        # Training-only fixed-split evidence supports no detour as the
        # conservative prior; the agent still learns when to select 40%.
        model.state_dict()["net.6.bias"][new_map[0.0]].add_(float(zero_action_prior))
        target.state_dict()["net.6.bias"][new_map[0.0]].add_(float(zero_action_prior))
    model.load_state_dict(model.state_dict())
    target.load_state_dict(target.state_dict())
    normalizer.load_state_dict(saved["state_normalizer"])

    logs = []
    for path in history_files:
        with open(path, "r", encoding="utf-8") as handle:
            logs.extend(json.load(handle))
    logs.sort(key=lambda row: int(row["decision"]))
    replay_rows = saved.get("replay", [])
    if len(logs) != len(replay_rows):
        raise ValueError(f"History/replay count mismatch: {len(logs)} vs {len(replay_rows)}")
    converted = []
    discarded = 0
    old_pdr_bonus = float(saved.get("realtime_pdr_bonus", 0.0))
    gamma = float(saved["gamma"])
    for i, (log, row) in enumerate(zip(logs, replay_rows)):
        old_idx = int(row["action"])
        old_share = float(old_action_shares[old_idx]) if old_idx < len(old_action_shares) else float("nan")
        if (old_idx >= len(old_action_shares) or
                abs(float(log["alternate_share"])-old_share) > 1e-6 or
                str(log["scenario_id"]) != str(row["scenario_id"])):
            raise ValueError(f"History/replay action alignment failed at transition {i}")
        # Never relabel a transition as a different physical action.
        if old_share not in new_map:
            discarded += 1
            continue
        try:
            horizon = max(1, int(round(np.log(float(row["discount"]))/np.log(gamma))))
        except (ValueError, ZeroDivisionError):
            horizon = int(saved["n_step"])
        bonus = 0.0
        for offset in range(horizon):
            if i+offset >= len(logs):
                break
            rt = logs[i+offset]["reward_terms"]["outcomes"]["realtime"]
            generated = max(int(rt["generated"]), 1)
            bonus += gamma**offset * (realtime_pdr_bonus-old_pdr_bonus) * int(rt["delivered"])/generated
        converted.append({**row, "action": new_map[old_share],
                          "reward": float(row["reward"])+bonus})
    replay.load_state_dict(converted)
    return len(converted), discarded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="scenarios/v2_splits/manifest.json")
    p.add_argument("--seed", type=int, default=63)
    p.add_argument("--target-decisions", type=int, required=True,
                   choices=(500, 1000, 1500, 1750, 2000, 2250, 2500, 3000, 3500, 4000, 5000))
    p.add_argument("--output", required=True)
    p.add_argument("--resume-checkpoint")
    p.add_argument("--history-files", nargs="+", default=[],
                   help="ordered action-history files required to migrate V2 replay to temporal features/reward")
    p.add_argument("--temporal-features", action="store_true",
                   help="append causal trends, sustained-overload duration and relative path slack (V2.1)")
    p.add_argument("--realtime-drop-penalty", type=float, default=None)
    p.add_argument("--realtime-pdr-bonus", type=float, default=0.0,
                   help="additional per-interval reward weight for Realtime delivered/generated PDR")
    p.add_argument("--action-shares", nargs="+", type=float, default=None,
                   help="direct alternate shares; legacy default remains the frozen V2 action set")
    p.add_argument("--zero-action-prior", type=float, default=0.0,
                   help="Q-value bias for the 0% action during action-set migration")
    p.add_argument("--randomize-orbital-start", action="store_true",
                   help="randomize only the orbital epoch/seed within training scenarios")
    p.add_argument("--q-prior-checkpoint",
                   help="optional frozen warm-start Q function for conservative DQN regularization")
    p.add_argument("--q-prior-regularization", type=float, default=0.0,
                   help="MSE weight anchoring current Q values to the frozen prior function")
    p.add_argument("--initialize-only", action="store_true",
                   help="write an initial V2 checkpoint without starting simulator interaction")
    p.add_argument("--max-episodes", type=int, default=0,
                   help="optional diagnostic cap; normal milestone runs omit this")
    args = p.parse_args()
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    rows = list(split_scenarios(args.manifest, "train", expected_count=10))
    scenario_rows = sorted(rows, key=lambda item: item[0]["id"])
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    temporal = bool(args.temporal_features)
    action_shares = tuple(float(x) for x in (args.action_shares or ACTION_SHARES))
    if (not action_shares or len(set(action_shares)) != len(action_shares) or
            any(not 0.0 <= x <= .75 for x in action_shares)):
        raise ValueError("Action shares must be unique fractions in [0,.75]")
    if temporal is False and (args.realtime_pdr_bonus or tuple(action_shares) != ACTION_SHARES):
        raise ValueError("V2.2 action/reward extensions require --temporal-features")
    if args.realtime_pdr_bonus < 0:
        raise ValueError("Realtime PDR bonus must be nonnegative")
    if args.q_prior_regularization < 0 or (args.q_prior_regularization and not args.q_prior_checkpoint):
        raise ValueError("Q-prior regularization must be nonnegative and requires --q-prior-checkpoint")
    state_dim = DQN_V2_TEMPORAL_STATE_DIM if temporal else DQN_V2_STATE_DIM
    gamma = GAMMA_V21 if temporal else GAMMA
    n_step_value = N_STEP_V21 if temporal else N_STEP
    batch_size = V21_BATCH_SIZE if temporal else V2_BATCH_SIZE
    learning_rate = 1e-4 if temporal else 2e-4
    realtime_drop_penalty = (RT_DROP_PENALTY_V21 if temporal else .90
                             ) if args.realtime_drop_penalty is None else float(args.realtime_drop_penalty)
    epsilon_start = EPSILON_START if temporal else V2_EPSILON_START
    epsilon_end = EPSILON_END if temporal else V2_EPSILON_END
    epsilon_decay = EPSILON_DECAY_DECISIONS if temporal else V2_EPSILON_DECAY_DECISIONS
    model = RealtimeSplitQNetwork(state_dim=state_dim, hidden_dim=64, num_actions=len(action_shares))
    target = RealtimeSplitQNetwork(state_dim=state_dim, hidden_dim=64, num_actions=len(action_shares))
    target.load_state_dict(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    normalizer = RunningFeatureNormalizer(state_dim)
    replay = BalancedReplay()
    rng = np.random.default_rng(args.seed)
    start_steps = gradient_steps = episodes_done = 0
    epsilon_origin = 0
    replay_migrated = False
    action_migrated = False
    migrated_replay_count = 0
    discarded_replay_count = 0
    if args.resume_checkpoint:
        saved = torch.load(args.resume_checkpoint, map_location="cpu", weights_only=True)
        saved_arch = saved.get("architecture")
        saved_shares = tuple(float(x) for x in saved.get("action_shares", ACTION_SHARES))
        if (temporal and saved_arch in ("realtime_split_double_dqn_v2_temporal",
                                        "realtime_split_double_dqn_v2_2") and
                saved_shares != action_shares):
            migrated_count, discarded_count = _migrate_action_set(saved, model, target, normalizer, replay,
                args.history_files, old_action_shares=saved_shares,
                new_action_shares=action_shares,
                realtime_pdr_bonus=args.realtime_pdr_bonus,
                zero_action_prior=args.zero_action_prior)
            migrated_replay_count = migrated_count
            discarded_replay_count = discarded_count
            action_migrated = True
            epsilon_origin = int(saved.get("steps_done", 0))
            print(json.dumps({"migrated_action_set_transitions": migrated_count,
                              "discarded_removed_action_transitions": discarded_count,
                              "old_action_shares": saved_shares,
                              "new_action_shares": action_shares,
                              "realtime_pdr_bonus": args.realtime_pdr_bonus,
                              "zero_action_prior": args.zero_action_prior,
                              "optimizer_state": "reset_after_q_head_expansion"}), flush=True)
        elif temporal and saved_arch == "realtime_split_double_dqn_v2":
            if not args.history_files:
                raise ValueError("V2 temporal migration requires --history-files to preserve/relabel replay")
            migrated_count = _migrate_v2_payload(saved, model, target, normalizer, replay,
                args.history_files, new_state_dim=state_dim, gamma=gamma, n_step=n_step_value,
                realtime_drop_penalty=realtime_drop_penalty)
            replay_migrated = True
            epsilon_origin = int(saved.get("steps_done", 0))
            print(json.dumps({"migrated_v2_transitions": migrated_count,
                              "state_dim": state_dim, "gamma": gamma, "n_step": n_step_value,
                              "rt_drop_penalty": realtime_drop_penalty,
                              "optimizer_state": "reset_after_input_schema_migration"}), flush=True)
        else:
            expected_arch = ("realtime_split_double_dqn_v2_2" if action_shares != ACTION_SHARES
                             else "realtime_split_double_dqn_v2_temporal" if temporal
                             else "realtime_split_double_dqn_v2")
            if (saved_arch != expected_arch or int(saved.get("state_dim", -1)) != state_dim or
                    saved_shares != action_shares):
                raise ValueError(f"Resume checkpoint must be {expected_arch} with {state_dim} inputs")
            model.load_state_dict(saved["model"])
            target.load_state_dict(saved["target"])
            if not action_migrated:
                optimizer.load_state_dict(saved["optimizer"])
            normalizer.load_state_dict(saved["state_normalizer"])
            replay.load_state_dict(saved.get("replay", []))
        start_steps = int(saved["steps_done"])
        gradient_steps = int(saved["gradient_steps"])
        episodes_done = int(saved["episodes_done"])
        if not action_migrated:
            epsilon_origin = int(saved.get("epsilon_schedule_origin", epsilon_origin))
        rng.bit_generator.state = saved["numpy_rng_state"]
        torch.set_rng_state(saved["torch_rng_state"])
    if start_steps >= args.target_decisions and not args.initialize_only:
        raise ValueError("Resume checkpoint has already reached the requested cumulative budget")
    if args.target_decisions % 25:
        raise ValueError("Milestone budgets must align with 25 decisions per scenario episode")

    prior_model = prior_normalizer = None
    if args.q_prior_checkpoint and args.q_prior_regularization:
        prior_payload = torch.load(args.q_prior_checkpoint, map_location="cpu", weights_only=True)
        if (int(prior_payload.get("state_dim", -1)) != state_dim or
                int(prior_payload.get("hidden_dim", -1)) != model.hidden_dim or
                tuple(float(x) for x in prior_payload.get("action_shares", ())) != action_shares):
            raise ValueError("Frozen Q prior must match the active state and action schema")
        prior_model = RealtimeSplitQNetwork(state_dim, model.hidden_dim, len(action_shares))
        prior_model.load_state_dict(prior_payload["model"])
        prior_model.eval().requires_grad_(False)
        prior_normalizer = RunningFeatureNormalizer(state_dim)
        prior_normalizer.load_state_dict(prior_payload["state_normalizer"])

    _checkpoint(out / f"checkpoint_step_{start_steps:06d}.pt", model, target, optimizer,
                normalizer, replay, steps=start_steps, gradient_steps=gradient_steps,
                rng=rng, seed=args.seed, episodes_done=episodes_done, state_dim=state_dim,
                temporal=temporal, gamma=gamma, n_step=n_step_value, batch_size=batch_size,
                realtime_drop_penalty=realtime_drop_penalty, epsilon_origin=epsilon_origin,
                epsilon_start=epsilon_start, epsilon_end=epsilon_end, epsilon_decay=epsilon_decay,
                action_shares=action_shares, realtime_pdr_bonus=args.realtime_pdr_bonus)
    if args.initialize_only:
        print(json.dumps({"steps_done": start_steps, "initialized_only": True,
                          "checkpoint": str(out / f"checkpoint_step_{start_steps:06d}.pt")}, indent=2))
        return
    env = SatelliteRoutingEnv(scenario_rows[0][0]["path"], out / "environment",
                              obs_mode="realtime_split", use_queue_forecast=True,
                              use_orbital_forecast=True, binary=build_engine())
    nstep = NStepAccumulator(n=n_step_value, gamma=gamma)
    loss_fn = nn.SmoothL1Loss()
    histories, actions_log, q_log = [], [], []
    scenario_action_counts = {row[0]["id"]: [0]*len(action_shares) for row in scenario_rows}
    started = time.perf_counter()
    steps = start_steps
    local_episodes = 0
    try:
        while steps < args.target_decisions:
            if args.max_episodes and local_episodes >= args.max_episodes:
                break
            entry, scenario = scenario_rows[episodes_done % len(scenario_rows)]
            episode_scenario = copy.deepcopy(scenario)
            episode_seed = int(entry["seed"])
            if args.randomize_orbital_start:
                episode_seed = int(rng.integers(20_000, 2_000_000_000))
                episode_scenario["seed"] = episode_seed
                base_orbit = float(scenario.get("orbital_start_s", 0.0))
                episode_scenario["orbital_start_s"] = float(np.clip(
                    base_orbit + rng.uniform(-20.0, 20.0), 0.0, None))
            state_base, reset_info = env.reset(seed=episode_seed, scenario_override=episode_scenario)
            obs = reset_info["observation"]
            state_builder = RealtimeSplitCandidateStateBuilder(temporal_features=temporal)
            raw_state = state_builder.augment(obs, state_base)
            ep_reward = 0.0
            ep_action_counts = [0]*len(action_shares)
            ep_q = []
            done = False
            action_blocks = 0
            while not done and steps < args.target_decisions:
                normalizer.update(raw_state)
                state = normalizer.transform(raw_state)
                q_values = model(torch.as_tensor(state).unsqueeze(0)).detach().numpy()[0]
                epsilon_progress = max(0, steps-epsilon_origin)
                epsilon = max(epsilon_end, epsilon_start -
                              (epsilon_start-epsilon_end)*epsilon_progress/epsilon_decay)
                action = int(rng.integers(len(action_shares))) if rng.random() < epsilon else int(np.argmax(q_values))
                interval_start = obs
                next_base = state_base
                used_ticks = 0
                for _ in range(4):
                    next_base, _, _, terminated, truncated, info = env.step(
                        np.asarray([action_shares[action]], dtype=np.float32))
                    obs = info["observation"]
                    used_ticks += 1
                    done = bool(terminated or truncated)
                    if done:
                        break
                next_raw = state_builder.augment(obs, next_base)
                reward, terms = packet_outcome_reward(interval_start, obs, env.plan,
                    realtime_drop_penalty=realtime_drop_penalty,
                    realtime_pdr_bonus=args.realtime_pdr_bonus)
                emitted = nstep.add(raw_state, action, reward, next_raw, done, entry["id"])
                for transition in emitted:
                    replay.add(transition)
                steps += 1
                action_blocks += 1
                ep_reward += reward
                ep_action_counts[action] += 1
                scenario_action_counts[entry["id"]][action] += 1
                ep_q.append(q_values)
                actions_log.append({"decision": steps, "scenario_id": entry["id"], "seed": episode_seed,
                    "orbital_start_s": episode_scenario.get("orbital_start_s"),
                    "time_s": float(interval_start["time_s"]), "action_index": action,
                    "alternate_share": action_shares[action], "epsilon": epsilon,
                    "q_values": q_values.tolist(), "held_control_ticks": used_ticks,
                    "simulated_hold_s": used_ticks*float(scenario["control_interval_s"]),
                    "reward_terms": terms})
                q_log.append({"decision": steps, "scenario_id": entry["id"],
                              "q_values": q_values.tolist(), "selected_action": action})

                if len(replay.rows) >= WARMUP:
                    states, act, rewards, next_states, dones, discounts = replay.sample(batch_size, rng)
                    raw_states = [x.numpy() for x in states]
                    states = torch.as_tensor(np.stack([normalizer.transform(x.numpy()) for x in states]))
                    next_states = torch.as_tensor(np.stack([normalizer.transform(x.numpy()) for x in next_states]))
                    q = model(states).gather(1, act[:, None]).squeeze(1)
                    with torch.no_grad():
                        next_actions = model(next_states).argmax(dim=1, keepdim=True)
                        next_q = target(next_states).gather(1, next_actions).squeeze(1)
                        y = rewards + discounts*(1.0-dones)*next_q
                    td_loss = loss_fn(q, y)
                    if prior_model is not None:
                        prior_states = torch.as_tensor(np.stack(
                            [prior_normalizer.transform(x) for x in raw_states]))
                        with torch.no_grad():
                            prior_q = prior_model(prior_states)
                        loss = td_loss + args.q_prior_regularization * nn.functional.mse_loss(
                            model(states), prior_q)
                    else:
                        loss = td_loss
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
                    gradient_steps += 1
                    if gradient_steps % TARGET_SYNC_GRADIENTS == 0:
                        target.load_state_dict(model.state_dict())
                state_base, raw_state = next_base, next_raw

            episodes_done += 1
            local_episodes += 1
            history = {"episodes_done": episodes_done, "scenario_id": entry["id"], "seed": entry["seed"],
                "decisions": action_blocks, "steps_done": steps, "episode_reward": ep_reward,
                "action_counts": ep_action_counts, "replay_size": len(replay.rows),
                "gradient_steps": gradient_steps,
                "mean_q_values": np.mean(np.asarray(ep_q), axis=0).tolist() if ep_q else []}
            histories.append(history)
            write_json(out / "episode_history.json", histories)
            # Save complete resumable state at 100-decision boundaries and every requested budget.
            if steps % 100 == 0 or steps == args.target_decisions:
                _checkpoint(out / f"checkpoint_step_{steps:06d}.pt", model, target, optimizer,
                    normalizer, replay, steps=steps, gradient_steps=gradient_steps,
                    rng=rng, seed=args.seed, episodes_done=episodes_done, state_dim=state_dim,
                    temporal=temporal, gamma=gamma, n_step=n_step_value, batch_size=batch_size,
                    realtime_drop_penalty=realtime_drop_penalty, epsilon_origin=epsilon_origin,
                    epsilon_start=epsilon_start, epsilon_end=epsilon_end, epsilon_decay=epsilon_decay,
                    action_shares=action_shares, realtime_pdr_bonus=args.realtime_pdr_bonus)
                _checkpoint(out / "resume_state.pt", model, target, optimizer, normalizer, replay,
                    steps=steps, gradient_steps=gradient_steps, rng=rng, seed=args.seed,
                    episodes_done=episodes_done, state_dim=state_dim, temporal=temporal,
                    gamma=gamma, n_step=n_step_value, batch_size=batch_size,
                    realtime_drop_penalty=realtime_drop_penalty, epsilon_origin=epsilon_origin,
                    epsilon_start=epsilon_start, epsilon_end=epsilon_end, epsilon_decay=epsilon_decay,
                    action_shares=action_shares, realtime_pdr_bonus=args.realtime_pdr_bonus)
            print(json.dumps({"steps_done": steps, "scenario_id": entry["id"],
                "episode_reward": ep_reward, "action_counts": ep_action_counts,
                "replay_size": len(replay.rows), "gradient_steps": gradient_steps,
                "epsilon": max(epsilon_end, epsilon_start -
                               (epsilon_start-epsilon_end)*max(0, steps-epsilon_origin)/epsilon_decay)}), flush=True)
        _checkpoint(out / "model.pt", model, target, optimizer, normalizer, replay,
                    steps=steps, gradient_steps=gradient_steps, rng=rng,
                    seed=args.seed, episodes_done=episodes_done, state_dim=state_dim,
                    temporal=temporal, gamma=gamma, n_step=n_step_value, batch_size=batch_size,
                    realtime_drop_penalty=realtime_drop_penalty, epsilon_origin=epsilon_origin,
                    epsilon_start=epsilon_start, epsilon_end=epsilon_end, epsilon_decay=epsilon_decay,
                    action_shares=action_shares, realtime_pdr_bonus=args.realtime_pdr_bonus)
    finally:
        env.close()

    write_json(out / "action_history.json", actions_log)
    write_json(out / "q_value_history.json", q_log)
    write_json(out / "training_diagnostics.json", {
        "algorithm": "Double DQN", "architecture": f"candidate-aware {state_dim}-64-64-{len(action_shares)} MLP",
        "steps_done": steps, "additional_decisions": steps-start_steps,
        "episodes_done": episodes_done, "local_episodes": local_episodes,
        "simulator_control_steps": (steps-start_steps)*4, "action_hold_s": ACTION_HOLD_S,
        "topology_and_route_update_s": .05, "action_shares": list(action_shares),
        "replay_capacity": REPLAY_CAPACITY, "replay_size": len(replay.rows),
        "batch_size": batch_size, "n_step": n_step_value, "gamma": gamma,
        "learning_rate": learning_rate, "realtime_drop_penalty": realtime_drop_penalty,
        "temporal_state_features": temporal, "replay_reward_relabelled_at_migration": replay_migrated,
        "action_set_migration": action_migrated,
        "migrated_compatible_replay": migrated_replay_count,
        "discarded_removed_action_replay": discarded_replay_count,
        "gradient_steps": gradient_steps,
        "action_counts": {str(i): sum(row["action_index"] == i for row in actions_log)
                          for i in range(len(action_shares))},
        "per_scenario_action_counts": scenario_action_counts,
        "epsilon_start": epsilon_start, "epsilon_end": epsilon_end,
        "epsilon_decay_decisions": epsilon_decay, "epsilon_schedule_origin": epsilon_origin,
        "training_seconds": time.perf_counter()-started,
        "randomize_orbital_start": args.randomize_orbital_start,
        "q_prior_checkpoint": args.q_prior_checkpoint,
        "q_prior_regularization": args.q_prior_regularization,
        "scheduler_update_command_sent": False, "scheduler": "hybrid_edf_drr",
        "all_ten_train_scenarios_balanced": True, "validation_gradients": False,
        "test_split_used": False, "resumed_from": args.resume_checkpoint,
    })
    write_json(out / "resolved_config.json", {
        "algorithm": "Double DQN", "architecture": f"candidate-aware {state_dim}-64-64-{len(action_shares)} MLP",
        "state_feature_schema": ("compact_access_candidate_paths_temporal_v2_1" if temporal
                                  else "compact_access_candidate_paths_v2"),
        "action_shares": list(action_shares), "action_hold_s": ACTION_HOLD_S,
        "zero_action_prior": args.zero_action_prior,
        "randomize_orbital_start": args.randomize_orbital_start,
        "q_prior_checkpoint": args.q_prior_checkpoint,
        "q_prior_regularization": args.q_prior_regularization,
        "route_tree_refresh_s": .05, "state_normalization": "online Welford; persisted across resumes",
        "reward": "per-interval rates for Realtime on-time/late/drop; Control failure penalty; Bulk demand-normalized delivered payload; Bulk/all-class PDR drops; deadline risk",
        "realtime_drop_penalty": realtime_drop_penalty,
        "realtime_pdr_bonus": args.realtime_pdr_bonus,
        "n_step": n_step_value, "discount": gamma, "replay_capacity": REPLAY_CAPACITY,
        "balanced_replay_by_scenario": True, "batch_size": batch_size, "warmup": WARMUP,
        "target_sync_gradient_steps": TARGET_SYNC_GRADIENTS, "learning_rate": learning_rate,
        "epsilon": {"start": epsilon_start, "end": epsilon_end,
                    "decay_decisions": epsilon_decay, "schedule_origin": epsilon_origin},
        "warm_started_from_v2": replay_migrated,
        "action_set_migration": action_migrated,
        "migrated_compatible_replay": migrated_replay_count,
        "discarded_removed_action_replay": discarded_replay_count,
        "optimizer_state_reset_on_action_migration": action_migrated,
        "optimizer_state_reset_on_feature_migration": replay_migrated,
        "training_split_only": True, "validation_gradients": False,
        "confirmation_split_used": False, "target_cumulative_decisions": args.target_decisions,
        "resumed_from": args.resume_checkpoint, "scheduler": "hybrid_edf_drr; no updates",
    })
    print(json.dumps({"steps_done": steps, "training_seconds": time.perf_counter()-started,
                      "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
