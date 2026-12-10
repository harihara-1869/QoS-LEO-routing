"""PPO-Lagrangian trainer v2 with RolloutBufferV2, aggregate dual updates, and resumable state."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any, Dict
import numpy as np

from packet_backend.learning.rollout_buffer import RolloutBufferV2
from packet_backend.learning.registry import CheckpointRegistry

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from packet_backend.learning.graph_models import collate_graph_batch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@dataclass
class PPOConfig:
    actor_lr: float = 1e-4
    critic_lr: float = 3e-4
    dual_lr: float = 0.02
    dual_lr_control: float | None = None
    dual_lr_realtime: float | None = None
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ref_dt: float = 0.05
    clip_eps: float = 0.15
    ppo_epochs: int = 4
    minibatch_size: int = 128
    max_grad_norm: float = 0.5
    entropy_coef: float = 0.005
    value_coef: float = 0.5
    target_kl: float = 0.015
    target_ctrl_miss: float = 0.90
    target_rt_miss: float = 0.25
    init_mu: float = 0.1
    init_mu_control: float | None = None
    init_mu_realtime: float | None = None
    mu_cap: float = 15.0
    enable_constraints: bool = True
    normalize_advantage: bool = True
    # Optional V7-only scaling: normalize each reward/cost GAE stream before
    # applying its dual multiplier. Defaults off to preserve frozen V1-V6.
    normalize_component_advantages: bool = False


if HAS_TORCH:
    class PPOLagrangianTrainerV2:
        """Primal-dual PPO-Lagrangian trainer supporting compact, GNN, and corrected_mlp models."""

        def __init__(
            self,
            model: nn.Module,
            *,
            obs_mode: str = "compact",
            config: PPOConfig | None = None,
            device: str = "cpu",
        ):
            self.cfg = config or PPOConfig()
            self.obs_mode = obs_mode
            self.device = torch.device(device)
            self.model = model.to(self.device)

            # Separate parameter groups for actor vs critic heads while sharing backbone cleanly
            actor_params, critic_params, shared_params = [], [], []
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                if "critic_" in name:
                    critic_params.append(param)
                elif "actor_" in name:
                    actor_params.append(param)
                else:
                    shared_params.append(param)

            param_groups = []
            if shared_params:
                param_groups.append({"params": shared_params, "lr": self.cfg.actor_lr})
            if actor_params:
                param_groups.append({"params": actor_params, "lr": self.cfg.actor_lr})
            if critic_params:
                param_groups.append({"params": critic_params, "lr": self.cfg.critic_lr})

            self.optimizer = optim.Adam(param_groups, eps=1e-5)
            self.buffer = RolloutBufferV2()

            self.mu_ctrl = float(self.cfg.init_mu_control if self.cfg.init_mu_control is not None else self.cfg.init_mu) if self.cfg.enable_constraints else 0.0
            self.mu_rt = float(self.cfg.init_mu_realtime if self.cfg.init_mu_realtime is not None else self.cfg.init_mu) if self.cfg.enable_constraints else 0.0
            self.mu_bulk = 0.0
            self.update_count = 0

        def _collate_obs(self, obs_slice: list[Any]):
            if self.obs_mode == "graph":
                return collate_graph_batch(obs_slice, device=self.device)
            arr = np.asarray(obs_slice, dtype=np.float32)
            return torch.from_numpy(arr).to(self.device)

        def act(self, obs: Any, deterministic: bool = False):
            batch_obs = self._collate_obs([obs])
            z, u, lp, vp, vc, vr, vb = self.model.get_action(batch_obs, deterministic=deterministic)
            return (
                z.squeeze(0).cpu().numpy(),
                u.squeeze(0).cpu().numpy(),
                float(lp.item()),
                float(vp.item()),
                float(vc.item()),
                float(vr.item()),
                float(vb.item()),
            )

        def value_only(self, obs: Any) -> tuple[float, float, float, float]:
            batch_obs = self._collate_obs([obs])
            _, _, _, vp, vc, vr, vb = self.model.get_action(batch_obs, deterministic=True)
            return float(vp.item()), float(vc.item()), float(vr.item()), float(vb.item())

        def train_step(self) -> Dict[str, float]:
            n = len(self.buffer)
            if n == 0:
                return {}

            adv_p, ret_p = self.buffer.compute_gae_for_stream(
                self.buffer.rewards,
                self.buffer.values_primal,
                self.buffer.next_values_primal,
                gamma_ref=self.cfg.gamma,
                gae_lambda=self.cfg.gae_lambda,
                ref_dt=self.cfg.ref_dt,
            )
            adv_c, ret_c = self.buffer.compute_gae_for_stream(
                self.buffer.costs_ctrl,
                self.buffer.values_ctrl,
                self.buffer.next_values_ctrl,
                gamma_ref=self.cfg.gamma,
                gae_lambda=self.cfg.gae_lambda,
                ref_dt=self.cfg.ref_dt,
            )
            adv_r, ret_r = self.buffer.compute_gae_for_stream(
                self.buffer.costs_rt,
                self.buffer.values_rt,
                self.buffer.next_values_rt,
                gamma_ref=self.cfg.gamma,
                gae_lambda=self.cfg.gae_lambda,
                ref_dt=self.cfg.ref_dt,
            )
            adv_b, ret_b = self.buffer.compute_gae_for_stream(
                self.buffer.costs_bulk,
                self.buffer.values_bulk,
                self.buffer.next_values_bulk,
                gamma_ref=self.cfg.gamma,
                gae_lambda=self.cfg.gae_lambda,
                ref_dt=self.cfg.ref_dt,
            )

            # Cost critics can have much smaller numeric scales than the
            # reward critic. For direct-control V7, normalize each stream
            # separately before applying multipliers so constraints retain
            # their intended influence. Legacy models keep the old path.
            if self.cfg.normalize_component_advantages and n > 1:
                def normalize_component(value):
                    std = float(np.std(value))
                    if std < 1e-8:
                        return np.zeros_like(value)
                    return (value - float(np.mean(value))) / std
                adv_p_eff = normalize_component(adv_p)
                adv_c_eff = normalize_component(adv_c)
                adv_r_eff = normalize_component(adv_r)
                adv_b_eff = normalize_component(adv_b)
            else:
                adv_p_eff, adv_c_eff, adv_r_eff, adv_b_eff = adv_p, adv_c, adv_r, adv_b
            eff_adv = adv_p_eff - (self.mu_ctrl * adv_c_eff) - (self.mu_rt * adv_r_eff) - (self.mu_bulk * adv_b_eff)
            advantage_diagnostics = {
                "adv_reward_std": float(np.std(adv_p)),
                "adv_control_cost_std": float(np.std(adv_c)),
                "adv_realtime_cost_std": float(np.std(adv_r)),
                "adv_bulk_cost_std": float(np.std(adv_b)),
                "adv_control_weighted_std": float(self.mu_ctrl * np.std(adv_c)),
                "adv_realtime_weighted_std": float(self.mu_rt * np.std(adv_r)),
                "adv_bulk_weighted_std": float(self.mu_bulk * np.std(adv_b)),
                "adv_effective_raw_std": float(np.std(eff_adv)),
                "component_advantage_normalization": float(self.cfg.normalize_component_advantages),
                "adv_reward_policy_scale": float(np.std(adv_p_eff)),
                "adv_control_weighted_policy_scale": float(self.mu_ctrl * np.std(adv_c_eff)),
                "adv_realtime_weighted_policy_scale": float(self.mu_rt * np.std(adv_r_eff)),
                "adv_bulk_weighted_policy_scale": float(self.mu_bulk * np.std(adv_b_eff)),
            }

            eff_adv_t = torch.tensor(eff_adv, dtype=torch.float32, device=self.device)
            if self.cfg.normalize_advantage and n > 1:
                std = eff_adv_t.std(unbiased=False)
                eff_adv_t = (eff_adv_t - eff_adv_t.mean()) / (std + 1e-8)

            latents_t = torch.tensor(np.asarray(self.buffer.latents), dtype=torch.float32, device=self.device)
            old_lp_t = torch.tensor(self.buffer.log_probs, dtype=torch.float32, device=self.device)
            ret_p_t = torch.tensor(ret_p, dtype=torch.float32, device=self.device)
            ret_c_t = torch.tensor(ret_c, dtype=torch.float32, device=self.device)
            ret_r_t = torch.tensor(ret_r, dtype=torch.float32, device=self.device)
            ret_b_t = torch.tensor(ret_b, dtype=torch.float32, device=self.device)

            huber = nn.SmoothL1Loss(beta=1.0)
            indices = np.arange(n)
            mb_size = min(self.cfg.minibatch_size, n)

            policy_losses, critic_losses, kls, clip_fracs, entropies, grad_norms = [], [], [], [], [], []
            early_stopped = False

            self.model.train()
            for _ in range(self.cfg.ppo_epochs):
                np.random.shuffle(indices)
                for start in range(0, n, mb_size):
                    mb_idx = indices[start : start + mb_size]
                    mb_obs = self._collate_obs([self.buffer.obs[int(i)] for i in mb_idx])
                    mb_lat = latents_t[mb_idx]
                    mb_old_lp = old_lp_t[mb_idx]
                    mb_adv = eff_adv_t[mb_idx]

                    new_lp, entropy, vp, vc, vr, vb = self.model.evaluate(mb_obs, mb_lat)
                    log_ratio = new_lp - mb_old_lp
                    ratio = torch.exp(log_ratio)

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean()
                        clip_frac = ((ratio - 1.0).abs() > self.cfg.clip_eps).float().mean()

                    surr1 = ratio * mb_adv
                    surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * mb_adv
                    actor_loss = -torch.min(surr1, surr2).mean() - self.cfg.entropy_coef * entropy.mean()

                    critic_loss = (
                        huber(vp, ret_p_t[mb_idx])
                        + huber(vc, ret_c_t[mb_idx])
                        + huber(vr, ret_r_t[mb_idx])
                        + huber(vb, ret_b_t[mb_idx])
                    )
                    total_loss = actor_loss + self.cfg.value_coef * critic_loss

                    if not torch.isfinite(total_loss):
                        raise RuntimeError(f"Non-finite PPO loss detected: {total_loss.item()}")

                    self.optimizer.zero_grad(set_to_none=True)
                    total_loss.backward()
                    gnorm = nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                    if not torch.isfinite(gnorm):
                        raise RuntimeError(f"Non-finite gradient norm detected: {gnorm}")
                    self.optimizer.step()

                    policy_losses.append(float(actor_loss.item()))
                    critic_losses.append(float(critic_loss.item()))
                    kls.append(float(approx_kl.item()))
                    clip_fracs.append(float(clip_frac.item()))
                    entropies.append(float(entropy.mean().item()))
                    grad_norms.append(float(gnorm.item()))

                if kls and float(np.mean(kls[-max(1, n // mb_size):])) > 1.5 * self.cfg.target_kl:
                    early_stopped = True
                    break

            # Aggregate packet-outcome dual update (skip if denominator == 0)
            sum_ctrl_viol = float(np.sum(self.buffer.ctrl_violations))
            sum_ctrl_res = float(np.sum(self.buffer.ctrl_resolved))
            sum_rt_viol = float(np.sum(self.buffer.rt_violations))
            sum_rt_res = float(np.sum(self.buffer.rt_resolved))
            old_mu_ctrl, old_mu_rt = self.mu_ctrl, self.mu_rt

            ctrl_miss_rate = (sum_ctrl_viol / sum_ctrl_res) if sum_ctrl_res > 0 else None
            rt_miss_rate = (sum_rt_viol / sum_rt_res) if sum_rt_res > 0 else None

            if self.cfg.enable_constraints:
                if ctrl_miss_rate is not None:
                    lr = self.cfg.dual_lr if self.cfg.dual_lr_control is None else self.cfg.dual_lr_control
                    self.mu_ctrl = float(
                        np.clip(
                            self.mu_ctrl + lr * (ctrl_miss_rate - self.cfg.target_ctrl_miss),
                            0.0,
                            self.cfg.mu_cap,
                        )
                    )
                if rt_miss_rate is not None:
                    lr = self.cfg.dual_lr if self.cfg.dual_lr_realtime is None else self.cfg.dual_lr_realtime
                    self.mu_rt = float(
                        np.clip(
                            self.mu_rt + lr * (rt_miss_rate - self.cfg.target_rt_miss),
                            0.0,
                            self.cfg.mu_cap,
                        )
                    )

            self.update_count += 1
            mean_reward = float(np.mean(self.buffer.rewards))
            self.buffer.clear()

            return {
                "update": self.update_count,
                "loss_policy": float(np.mean(policy_losses)),
                "loss_critic": float(np.mean(critic_losses)),
                "approx_kl": float(np.mean(kls)),
                "clip_frac": float(np.mean(clip_fracs)),
                "entropy": float(np.mean(entropies)),
                "grad_norm": float(np.mean(grad_norms)),
                "kl_early_stop": float(early_stopped),
                "mu_control": float(self.mu_ctrl),
                "mu_realtime": float(self.mu_rt),
                "dual_delta_control": float(self.mu_ctrl - old_mu_ctrl),
                "dual_delta_realtime": float(self.mu_rt - old_mu_rt),
                **advantage_diagnostics,
                "mu_saturated": float(self.mu_ctrl >= self.cfg.mu_cap or self.mu_rt >= self.cfg.mu_cap),
                "ctrl_miss_rate": ctrl_miss_rate,
                "rt_miss_rate": rt_miss_rate,
                "ctrl_resolved": sum_ctrl_res,
                "rt_resolved": sum_rt_res,
                "mean_step_reward": mean_reward,
            }

        def save_checkpoint(
            self,
            path: Path | str,
            *,
            architecture: str,
            model_type: str,
            state_dim: int,
            num_edges: int = 0,
            hidden_dim: int = 128,
            use_queue_forecast: bool = True,
            use_orbital_forecast: bool = True,
            factor_baselines: np.ndarray | None = None,
            scenario_tag: str = "phase5",
        ) -> Path:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".pt.tmp")
            torch.save(self.model.state_dict(), tmp)
            tmp.replace(path)

            CheckpointRegistry.create_manifest(
                checkpoint_path=path,
                architecture=architecture,
                state_dim=state_dim,
                num_edges=num_edges,
                scenario_compatibility=[scenario_tag, "walker_200_satellites"],
                hyperparameters={
                    "gamma": self.cfg.gamma,
                    "clip_eps": self.cfg.clip_eps,
                    "target_ctrl_miss": self.cfg.target_ctrl_miss,
                    "target_rt_miss": self.cfg.target_rt_miss,
                },
                weights_mode="frozen",
                schema_version="leo_rl_v2",
                model_type=model_type,
                hidden_dim=hidden_dim,
                use_queue_forecast=use_queue_forecast,
                use_orbital_forecast=use_orbital_forecast,
                factor_baselines=None if factor_baselines is None else np.asarray(factor_baselines).tolist(),
            )
            return path

        def save_resume_state(self, path: Path | str, extra: dict | None = None) -> Path:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".resume.tmp")
            state = {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "mu_ctrl": self.mu_ctrl,
                "mu_rt": self.mu_rt,
                "mu_bulk": self.mu_bulk,
                "update_count": self.update_count,
                "py_rng": random.getstate(),
                "np_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "extra": extra or {},
            }
            torch.save(state, tmp)
            tmp.replace(path)
            return path

        def load_resume_state(self, path: Path | str) -> dict:
            state = torch.load(Path(path), map_location=self.device, weights_only=False)
            self.model.load_state_dict(state["model"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.mu_ctrl = float(state["mu_ctrl"])
            self.mu_rt = float(state["mu_rt"])
            self.mu_bulk = float(state.get("mu_bulk", 0.0))
            self.update_count = int(state["update_count"])
            random.setstate(state["py_rng"])
            np.random.set_state(state["np_rng"])
            torch.set_rng_state(state["torch_rng"])
            return state.get("extra", {})


    # Backward alias
    PPOLagrangianTrainer = PPOLagrangianTrainerV2
else:
    class PPOLagrangianTrainerV2:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for PPOLagrangianTrainerV2.")

    PPOLagrangianTrainer = PPOLagrangianTrainerV2
