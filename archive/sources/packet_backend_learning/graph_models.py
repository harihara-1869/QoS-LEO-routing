"""Stage A/B/C actor-critic architectures for NS-CRPO v2."""
from __future__ import annotations

import math
from typing import Any, Dict, List
import torch
import torch.nn as nn

from packet_backend.learning.action_distributions import LatentTanhGaussian
from packet_backend.learning.graph_encoder import COMPACT_FEAT_DIM, EDGE_FEAT_DIM, FLOW_FEAT_DIM, NODE_FEAT_DIM


def _init_zero_head(layer: nn.Linear, std: float = 1e-3) -> None:
    nn.init.orthogonal_(layer.weight, gain=std)
    nn.init.zeros_(layer.bias)


class CorrectedMLPActorCritic(nn.Module):
    """Stage A: Corrected flat MLP with exact LatentTanhGaussian and joint gradients."""

    def __init__(self, state_dim: int, num_edges: int = 388, num_classes: int = 3, hidden_dim: int = 256):
        super().__init__()
        self.num_edges = num_edges
        self.num_classes = num_classes
        self.action_dim = num_edges * num_classes
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
        )
        self.actor_mean = nn.Linear(hidden_dim // 2, self.action_dim)
        _init_zero_head(self.actor_mean, std=0.01)
        self.actor_log_std = nn.Parameter(torch.full((self.action_dim,), math.log(0.2)))

        h = hidden_dim // 2
        self.critic_primal = nn.Sequential(nn.Linear(h, 64), nn.SiLU(), nn.Linear(64, 1))
        self.critic_cost_control = nn.Sequential(nn.Linear(h, 64), nn.SiLU(), nn.Linear(64, 1))
        self.critic_cost_realtime = nn.Sequential(nn.Linear(h, 64), nn.SiLU(), nn.Linear(64, 1))
        self.critic_cost_bulk = nn.Sequential(nn.Linear(h, 64), nn.SiLU(), nn.Linear(64, 1))

    def _dist(self, features: torch.Tensor) -> LatentTanhGaussian:
        mean = self.actor_mean(features)
        return LatentTanhGaussian(mean, self.actor_log_std.expand_as(mean))

    def get_action(self, state: torch.Tensor, deterministic: bool = False):
        with torch.no_grad():
            features = self.backbone(state)
            dist = self._dist(features)
            z, u, log_prob = dist.sample(deterministic=deterministic)
            action = 0.5 * (u + 1.0)
            vp = self.critic_primal(features).squeeze(-1)
            vc = self.critic_cost_control(features).squeeze(-1)
            vr = self.critic_cost_realtime(features).squeeze(-1)
            vb = self.critic_cost_bulk(features).squeeze(-1)
        return z, action, log_prob, vp, vc, vr, vb

    def evaluate(self, states: torch.Tensor, latents: torch.Tensor, mask: torch.Tensor | None = None):
        features = self.backbone(states)
        dist = self._dist(features)
        log_probs, entropy = dist.evaluate(latents, mask=mask)
        vp = self.critic_primal(features).squeeze(-1)
        vc = self.critic_cost_control(features).squeeze(-1)
        vr = self.critic_cost_realtime(features).squeeze(-1)
        vb = self.critic_cost_bulk(features).squeeze(-1)
        return log_probs, entropy, vp, vc, vr, vb


class CompactActorCritic(nn.Module):
    """Stage B: Compact causal aggregate MLP outputting 18 bounded routing factors."""

    def __init__(self, state_dim: int = COMPACT_FEAT_DIM, action_dim: int = 18, hidden_dim: int = 128, init_std: float = 0.15):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        _init_zero_head(self.actor_mean, std=1e-3)
        self.actor_log_std = nn.Parameter(torch.full((action_dim,), math.log(max(init_std, 1e-3))))

        self.critic_primal = nn.Sequential(nn.Linear(hidden_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        self.critic_cost_control = nn.Sequential(nn.Linear(hidden_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        self.critic_cost_realtime = nn.Sequential(nn.Linear(hidden_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        self.critic_cost_bulk = nn.Sequential(nn.Linear(hidden_dim, 64), nn.SiLU(), nn.Linear(64, 1))

    def _dist(self, features: torch.Tensor) -> LatentTanhGaussian:
        mean = self.actor_mean(features)
        return LatentTanhGaussian(mean, self.actor_log_std.expand_as(mean))

    def get_action(self, state: torch.Tensor, deterministic: bool = False):
        with torch.no_grad():
            features = self.backbone(state)
            dist = self._dist(features)
            z, u, log_prob = dist.sample(deterministic=deterministic)
            vp = self.critic_primal(features).squeeze(-1)
            vc = self.critic_cost_control(features).squeeze(-1)
            vr = self.critic_cost_realtime(features).squeeze(-1)
            vb = self.critic_cost_bulk(features).squeeze(-1)
        return z, u, log_prob, vp, vc, vr, vb

    def evaluate(self, states: torch.Tensor, latents: torch.Tensor, mask: torch.Tensor | None = None):
        features = self.backbone(states)
        dist = self._dist(features)
        log_probs, entropy = dist.evaluate(latents, mask=mask)
        vp = self.critic_primal(features).squeeze(-1)
        vc = self.critic_cost_control(features).squeeze(-1)
        vr = self.critic_cost_realtime(features).squeeze(-1)
        vb = self.critic_cost_bulk(features).squeeze(-1)
        return log_probs, entropy, vp, vc, vr, vb


class CompactExpertCategoricalActorCritic(nn.Module):
    """Compact three-head categorical PPO over seven causal routing experts/class."""

    def __init__(self, state_dim: int = 51, num_classes: int = 3, num_experts: int = 7,
                 hidden_dim: int = 128, expert_init_prob: float = 0.9):
        super().__init__()
        if num_experts < 2 or not 0.5 < expert_init_prob < 1.0:
            raise ValueError("Invalid expert-selector dimensions or initialization probability")
        self.state_dim, self.num_classes, self.num_experts = state_dim, num_classes, num_experts
        self.action_dim = num_classes
        self.hidden_dim = hidden_dim
        self.backbone = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
                                      nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.actor_logits = nn.Linear(hidden_dim, num_classes * num_experts)
        nn.init.zeros_(self.actor_logits.weight)
        with torch.no_grad():
            self.actor_logits.bias.fill_(math.log((1.0 - expert_init_prob) / (num_experts - 1)))
            self.actor_logits.bias.view(num_classes, num_experts)[:, 3] = math.log(expert_init_prob)
        self.critic_primal = nn.Sequential(nn.Linear(hidden_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        self.critic_cost_control = nn.Sequential(nn.Linear(hidden_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        self.critic_cost_realtime = nn.Sequential(nn.Linear(hidden_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        self.critic_cost_bulk = nn.Sequential(nn.Linear(hidden_dim, 64), nn.SiLU(), nn.Linear(64, 1))

    def _distribution(self, state):
        logits = self.actor_logits(self.backbone(state)).view(-1, self.num_classes, self.num_experts)
        return torch.distributions.Categorical(logits=logits)

    def get_action(self, state: torch.Tensor, deterministic: bool = False):
        with torch.no_grad():
            features = self.backbone(state)
            dist = torch.distributions.Categorical(logits=self.actor_logits(features).view(-1, self.num_classes, self.num_experts))
            actions = dist.logits.argmax(dim=-1) if deterministic else dist.sample()
            log_prob = dist.log_prob(actions).sum(dim=-1)
            # Env's continuous API receives the midpoint of each categorical bin.
            u = -1.0 + (actions.to(torch.float32) + 0.5) * (2.0 / self.num_experts)
            vp = self.critic_primal(features).squeeze(-1)
            vc = self.critic_cost_control(features).squeeze(-1)
            vr = self.critic_cost_realtime(features).squeeze(-1)
            vb = self.critic_cost_bulk(features).squeeze(-1)
        return actions.to(torch.float32), u, log_prob, vp, vc, vr, vb

    def evaluate(self, states: torch.Tensor, latents: torch.Tensor, mask: torch.Tensor | None = None):
        features = self.backbone(states)
        dist = torch.distributions.Categorical(logits=self.actor_logits(features).view(-1, self.num_classes, self.num_experts))
        actions = latents.long().view(-1, self.num_classes)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        vp = self.critic_primal(features).squeeze(-1)
        vc = self.critic_cost_control(features).squeeze(-1)
        vr = self.critic_cost_realtime(features).squeeze(-1)
        vb = self.critic_cost_bulk(features).squeeze(-1)
        return log_probs, entropy, vp, vc, vr, vb


class EdgeAwareMPNNLayer(nn.Module):
    """Directed edge-aware message passing layer using pure PyTorch scatter ops."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.upd_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, e_emb: torch.Tensor) -> torch.Tensor:
        N = h.shape[0]
        if edge_index.shape[1] == 0:
            zeros = torch.zeros_like(h)
            return self.norm(h + self.upd_mlp(torch.cat([h, zeros, zeros], dim=-1)))

        src, dst = edge_index[0], edge_index[1]
        m_in = torch.cat([h[src], h[dst], e_emb], dim=-1)
        msg = self.msg_mlp(m_in)

        agg_in = torch.zeros(N, h.shape[1], device=h.device, dtype=h.dtype)
        agg_out = torch.zeros(N, h.shape[1], device=h.device, dtype=h.dtype)
        deg_in = torch.zeros(N, 1, device=h.device, dtype=h.dtype)
        deg_out = torch.zeros(N, 1, device=h.device, dtype=h.dtype)

        agg_in.index_add_(0, dst, msg)
        agg_out.index_add_(0, src, msg)
        ones = torch.ones(src.shape[0], 1, device=h.device, dtype=h.dtype)
        deg_in.index_add_(0, dst, ones)
        deg_out.index_add_(0, src, ones)

        agg_in = agg_in / deg_in.clamp_min(1.0)
        agg_out = agg_out / deg_out.clamp_min(1.0)

        upd = self.upd_mlp(torch.cat([h, agg_in, agg_out], dim=-1))
        return self.norm(h + upd)


def collate_graph_batch(obs_list: List[Dict[str, Any]], device: str | torch.device = "cpu") -> Dict[str, torch.Tensor]:
    """Collate a list of variable-size graph dicts into a single disjoint batched graph."""
    node_xs, edge_indices, edge_attrs, flow_indices, flow_attrs = [], [], [], [], []
    node_batch, flow_batch = [], []
    compact_vecs = []
    node_offset = 0

    for b_idx, g in enumerate(obs_list):
        nx = torch.as_tensor(g["node_x"], dtype=torch.float32, device=device)
        ei = torch.as_tensor(g["edge_index"], dtype=torch.long, device=device)
        ea = torch.as_tensor(g["edge_attr"], dtype=torch.float32, device=device)
        fi = torch.as_tensor(g["flow_index"], dtype=torch.long, device=device)
        fa = torch.as_tensor(g["flow_attr"], dtype=torch.float32, device=device)
        cv = torch.as_tensor(g["compact_vec"], dtype=torch.float32, device=device)

        n_nodes = nx.shape[0]
        node_xs.append(nx)
        node_batch.append(torch.full((n_nodes,), b_idx, dtype=torch.long, device=device))

        if ei.shape[1] > 0:
            edge_indices.append(ei + node_offset)
            edge_attrs.append(ea)
        if fi.shape[1] > 0:
            flow_indices.append(fi + node_offset)
            flow_attrs.append(fa)
            flow_batch.append(torch.full((fi.shape[1],), b_idx, dtype=torch.long, device=device))
        compact_vecs.append(cv)
        node_offset += n_nodes

    return {
        "batch_size": len(obs_list),
        "node_x": torch.cat(node_xs, dim=0),
        "node_batch": torch.cat(node_batch, dim=0),
        "edge_index": torch.cat(edge_indices, dim=1) if edge_indices else torch.zeros((2, 0), dtype=torch.long, device=device),
        "edge_attr": torch.cat(edge_attrs, dim=0) if edge_attrs else torch.zeros((0, EDGE_FEAT_DIM), dtype=torch.float32, device=device),
        "flow_index": torch.cat(flow_indices, dim=1) if flow_indices else torch.zeros((2, 0), dtype=torch.long, device=device),
        "flow_attr": torch.cat(flow_attrs, dim=0) if flow_attrs else torch.zeros((0, FLOW_FEAT_DIM), dtype=torch.float32, device=device),
        "flow_batch": torch.cat(flow_batch, dim=0) if flow_batch else torch.zeros((0,), dtype=torch.long, device=device),
        "compact_vec": torch.stack(compact_vecs, dim=0),
    }


class GNNActorCritic(nn.Module):
    """Stage C: 3-layer edge-aware MPNN with demand-conditioned pooling."""

    def __init__(
        self,
        node_dim: int = NODE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        flow_dim: int = FLOW_FEAT_DIM,
        compact_dim: int = COMPACT_FEAT_DIM,
        hidden_dim: int = 64,
        num_layers: int = 3,
        action_dim: int = 18,
        init_std: float = 0.15,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.action_dim = action_dim

        self.node_enc = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.edge_enc = nn.Sequential(nn.Linear(edge_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.layers = nn.ModuleList([EdgeAwareMPNNLayer(hidden_dim) for _ in range(num_layers)])

        self.flow_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + flow_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        # Pooled representation: node_mean (H) + node_max (H) + flow_mean (H) + compact_dim
        trunk_in = hidden_dim * 3 + compact_dim
        self.trunk = nn.Sequential(
            nn.Linear(trunk_in, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.actor_mean = nn.Linear(128, action_dim)
        _init_zero_head(self.actor_mean, std=1e-3)
        self.actor_log_std = nn.Parameter(torch.full((action_dim,), math.log(max(init_std, 1e-3))))

        self.critic_primal = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))
        self.critic_cost_control = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))
        self.critic_cost_realtime = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))
        self.critic_cost_bulk = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))

    def encode_graph(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        B = batch["batch_size"]
        device = batch["node_x"].device
        h = self.node_enc(batch["node_x"])
        e_emb = self.edge_enc(batch["edge_attr"]) if batch["edge_attr"].shape[0] > 0 else torch.zeros((0, self.hidden_dim), device=device)

        for layer in self.layers:
            h = layer(h, batch["edge_index"], e_emb)

        nb = batch["node_batch"]
        node_sum = torch.zeros(B, self.hidden_dim, device=device, dtype=h.dtype)
        node_cnt = torch.zeros(B, 1, device=device, dtype=h.dtype)
        node_sum.index_add_(0, nb, h)
        node_cnt.index_add_(0, nb, torch.ones(h.shape[0], 1, device=device, dtype=h.dtype))
        node_mean = node_sum / node_cnt.clamp_min(1.0)

        node_max = torch.full((B, self.hidden_dim), -1e9, device=device, dtype=h.dtype)
        node_max.index_reduce_(0, nb, h, reduce="amax", include_self=True)
        node_max = torch.where(node_cnt > 0, node_max, torch.zeros_like(node_max))

        flow_pool = torch.zeros(B, self.hidden_dim, device=device, dtype=h.dtype)
        if batch["flow_attr"].shape[0] > 0:
            fi = batch["flow_index"]
            fb = batch["flow_batch"]
            f_in = torch.cat([h[fi[0]], h[fi[1]], batch["flow_attr"]], dim=-1)
            f_emb = self.flow_mlp(f_in)
            f_cnt = torch.zeros(B, 1, device=device, dtype=h.dtype)
            flow_pool.index_add_(0, fb, f_emb)
            f_cnt.index_add_(0, fb, torch.ones(f_emb.shape[0], 1, device=device, dtype=h.dtype))
            flow_pool = flow_pool / f_cnt.clamp_min(1.0)

        joined = torch.cat([node_mean, node_max, flow_pool, batch["compact_vec"]], dim=-1)
        return self.trunk(joined)

    def _dist(self, features: torch.Tensor) -> LatentTanhGaussian:
        mean = self.actor_mean(features)
        return LatentTanhGaussian(mean, self.actor_log_std.expand_as(mean))

    def get_action(self, batch: Dict[str, torch.Tensor], deterministic: bool = False):
        with torch.no_grad():
            features = self.encode_graph(batch)
            dist = self._dist(features)
            z, u, log_prob = dist.sample(deterministic=deterministic)
            vp = self.critic_primal(features).squeeze(-1)
            vc = self.critic_cost_control(features).squeeze(-1)
            vr = self.critic_cost_realtime(features).squeeze(-1)
            vb = self.critic_cost_bulk(features).squeeze(-1)
        return z, u, log_prob, vp, vc, vr, vb

    def evaluate(self, batch: Dict[str, torch.Tensor], latents: torch.Tensor, mask: torch.Tensor | None = None):
        features = self.encode_graph(batch)
        dist = self._dist(features)
        log_probs, entropy = dist.evaluate(latents, mask=mask)
        vp = self.critic_primal(features).squeeze(-1)
        vc = self.critic_cost_control(features).squeeze(-1)
        vr = self.critic_cost_realtime(features).squeeze(-1)
        vb = self.critic_cost_bulk(features).squeeze(-1)
        return log_probs, entropy, vp, vc, vr, vb
