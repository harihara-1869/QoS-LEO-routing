"""Exact PPO-compatible bounded continuous and masked discrete action distributions."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal


class LatentTanhGaussian:
    """Latent Gaussian z with deterministic tanh mapping to bounded actions.

    Stores and evaluates exact Normal(mean, std).log_prob(z) on the unbounded
    latent `z`, avoiding clipped-Normal logprob mismatch and boundary NaNs.
    The downstream transform `u = tanh(z)` is deterministic given `z`.
    """

    def __init__(self, mean: torch.Tensor, log_std: torch.Tensor, log_std_min: float = -4.0, log_std_max: float = 0.5):
        self.mean = mean
        self.log_std = torch.clamp(log_std, log_std_min, log_std_max)
        self.std = torch.exp(self.log_std)
        self.dist = Normal(self.mean, self.std)

    def sample(self, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (latent_z, transformed_u_in_minus1_1, joint_log_prob)."""
        if deterministic:
            z = self.mean
        else:
            z = self.dist.rsample()
        u = torch.tanh(z)
        log_prob = self.dist.log_prob(z).sum(dim=-1)
        return z, u, log_prob

    def evaluate(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate exact latent log_prob and entropy for stored latent `z`."""
        lp = self.dist.log_prob(z)
        ent = self.dist.entropy()
        if mask is not None:
            lp = lp * mask
            ent = ent * mask
        return lp.sum(dim=-1), ent.sum(dim=-1)


class MaskedCategorical:
    """Masked discrete action distribution for finite preset/heuristic selection."""

    def __init__(self, logits: torch.Tensor, mask: torch.Tensor | None = None):
        if mask is not None:
            logits = logits.masked_fill(~mask.bool(), -1e9)
        self.dist = Categorical(logits=logits)

    def sample(self, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        if deterministic:
            action = torch.argmax(self.dist.logits, dim=-1)
        else:
            action = self.dist.sample()
        return action, self.dist.log_prob(action)

    def evaluate(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.dist.log_prob(actions), self.dist.entropy()
