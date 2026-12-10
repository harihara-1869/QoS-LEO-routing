"""Rollout buffer with exact per-episode/worker GAE, truncation bootstrapping, and variable dt."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple
import numpy as np


@dataclass
class RolloutBufferV2:
    """Stores trajectory transitions across workers/episodes for PPO-Lagrangian."""

    obs: List[Any] = field(default_factory=list)
    latents: List[np.ndarray] = field(default_factory=list)
    action_masks: List[np.ndarray | None] = field(default_factory=list)
    log_probs: List[float] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    costs_ctrl: List[float] = field(default_factory=list)
    costs_rt: List[float] = field(default_factory=list)
    costs_bulk: List[float] = field(default_factory=list)
    dts: List[float] = field(default_factory=list)
    terminated: List[bool] = field(default_factory=list)
    truncated: List[bool] = field(default_factory=list)
    values_primal: List[float] = field(default_factory=list)
    values_ctrl: List[float] = field(default_factory=list)
    values_rt: List[float] = field(default_factory=list)
    values_bulk: List[float] = field(default_factory=list)
    next_values_primal: List[float] = field(default_factory=list)
    next_values_ctrl: List[float] = field(default_factory=list)
    next_values_rt: List[float] = field(default_factory=list)
    next_values_bulk: List[float] = field(default_factory=list)
    episode_ids: List[int] = field(default_factory=list)
    worker_ids: List[int] = field(default_factory=list)

    # Authoritative packet outcome counts for aggregate dual updates
    ctrl_violations: List[float] = field(default_factory=list)
    ctrl_resolved: List[float] = field(default_factory=list)
    rt_violations: List[float] = field(default_factory=list)
    rt_resolved: List[float] = field(default_factory=list)

    def add(
        self,
        *,
        obs: Any,
        latent: np.ndarray,
        log_prob: float,
        reward: float,
        cost_ctrl: float,
        cost_rt: float,
        cost_bulk: float,
        dt: float,
        terminated: bool,
        truncated: bool,
        v_primal: float,
        v_ctrl: float,
        v_rt: float,
        v_bulk: float,
        next_v_primal: float,
        next_v_ctrl: float,
        next_v_rt: float,
        next_v_bulk: float,
        episode_id: int = 0,
        worker_id: int = 0,
        action_mask: np.ndarray | None = None,
        ctrl_violations: float = 0.0,
        ctrl_resolved: float = 0.0,
        rt_violations: float = 0.0,
        rt_resolved: float = 0.0,
    ) -> None:
        self.obs.append(obs)
        self.latents.append(np.asarray(latent, dtype=np.float32))
        self.action_masks.append(None if action_mask is None else np.asarray(action_mask, dtype=np.float32))
        self.log_probs.append(float(log_prob))
        self.rewards.append(float(reward))
        self.costs_ctrl.append(float(cost_ctrl))
        self.costs_rt.append(float(cost_rt))
        self.costs_bulk.append(float(cost_bulk))
        self.dts.append(float(dt))
        self.terminated.append(bool(terminated))
        self.truncated.append(bool(truncated))
        self.values_primal.append(float(v_primal))
        self.values_ctrl.append(float(v_ctrl))
        self.values_rt.append(float(v_rt))
        self.values_bulk.append(float(v_bulk))
        self.next_values_primal.append(float(next_v_primal))
        self.next_values_ctrl.append(float(next_v_ctrl))
        self.next_values_rt.append(float(next_v_rt))
        self.next_values_bulk.append(float(next_v_bulk))
        self.episode_ids.append(int(episode_id))
        self.worker_ids.append(int(worker_id))
        self.ctrl_violations.append(float(ctrl_violations))
        self.ctrl_resolved.append(float(ctrl_resolved))
        self.rt_violations.append(float(rt_violations))
        self.rt_resolved.append(float(rt_resolved))

    def __len__(self) -> int:
        return len(self.rewards)

    def clear(self) -> None:
        for attr in self.__dataclass_fields__:
            getattr(self, attr).clear()

    def compute_gae_for_stream(
        self,
        rewards: List[float],
        values: List[float],
        next_values: List[float],
        gamma_ref: float = 0.99,
        gae_lambda: float = 0.95,
        ref_dt: float = 0.05,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute GAE and returns strictly per (worker_id, episode_id) segment.

        - True terminal (`terminated=True`): bootstrap value is 0.0.
        - Truncated or partial rollout end (`terminated=False`): bootstrap value is `next_values[t]`.
        - Variable dt: `gamma_t = gamma_ref ** (dt / ref_dt)`.
        """
        n = len(rewards)
        adv = np.zeros(n, dtype=np.float32)
        ret = np.zeros(n, dtype=np.float32)
        if n == 0:
            return adv, ret

        # Group indices by (worker_id, episode_id) preserving insertion order
        segments: Dict[Tuple[int, int], List[int]] = {}
        for i in range(n):
            key = (self.worker_ids[i], self.episode_ids[i])
            segments.setdefault(key, []).append(i)

        for seg_indices in segments.values():
            gae = 0.0
            for pos in reversed(range(len(seg_indices))):
                t = seg_indices[pos]
                dt = max(self.dts[t], 1e-6)
                gamma_t = gamma_ref ** (dt / ref_dt)
                is_last_in_seg = (pos == len(seg_indices) - 1)

                if self.terminated[t]:
                    non_terminal = 0.0
                    next_v = 0.0
                elif self.truncated[t] or is_last_in_seg:
                    # Truncation or partial rollout boundary: bootstrap with next_v,
                    # and do not carry GAE across boundary.
                    non_terminal = 1.0
                    next_v = next_values[t]
                    gae = 0.0
                else:
                    non_terminal = 1.0
                    next_v = values[seg_indices[pos + 1]]

                delta = rewards[t] + gamma_t * next_v * non_terminal - values[t]
                gae = delta + gamma_t * gae_lambda * non_terminal * gae
                adv[t] = gae
                ret[t] = gae + values[t]

        return adv, ret
