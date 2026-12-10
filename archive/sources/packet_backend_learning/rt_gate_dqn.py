"""Realtime-specific Double-DQN gate for causal forwarding-policy actions."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from packet_backend.learning.expert_selector import EXPERTS, build_policy_committee
from packet_backend.learning.feature_pipeline import CausalFeaturePipeline
from packet_backend.learning.ground_access_v2 import GroundAccessFeatureBuilder, COMPACT_ACCESS_FEAT_DIM
from packet_backend.learning.graph_encoder import GraphFeatureBuilder


class RTGateQNetwork(nn.Module):
    """Small Q network over two measured Realtime route actions."""

    def __init__(self, state_dim: int = COMPACT_ACCESS_FEAT_DIM, hidden_dim: int = 128, num_actions: int = 2):
        super().__init__()
        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.net = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
                                 nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
                                 nn.Linear(hidden_dim, num_actions))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class RTGateDQNPolicy:
    """Deployable causal policy: select QoS Current or Linear Q for Realtime each tick."""

    name = "rt_gate_dqn"

    def __init__(self, checkpoint: Path | str, prediction_config: dict, orbital=None, device="cpu"):
        self.checkpoint_path = Path(checkpoint)
        self.device = torch.device(device)
        payload = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        if payload.get("architecture") != "rt_gate_double_dqn_v1":
            raise ValueError(f"Unsupported Realtime gate checkpoint: {self.checkpoint_path}")
        self.model = RTGateQNetwork(state_dim=payload["state_dim"], hidden_dim=payload["hidden_dim"]).to(self.device)
        self.model.load_state_dict(payload["model"])
        self.model.eval().requires_grad_(False)
        self.gate_margin = float(payload.get("gate_margin", 0.05))
        self.pipeline = CausalFeaturePipeline(prediction_config, orbital,
                                              use_queue_forecast=True, use_orbital_forecast=True)
        self.builder = GroundAccessFeatureBuilder(GraphFeatureBuilder(
            orbital_horizon_s=float(prediction_config.get("orbital_horizon_s", .5)),
            preserve_legacy_udp_byte_feature=True))
        self.router = build_policy_committee(prediction_config, orbital)
        self.last_diagnostics = {}
        self.inference_seconds = None

    def reset(self):
        self.pipeline.reset(self.pipeline.orbital)
        self.builder.reset()
        self.router.reset()
        self.last_diagnostics = {}

    @staticmethod
    def _expert_bin(expert_index: int) -> float:
        return -1.0 + (int(expert_index) + .5) * (2.0 / len(EXPERTS))

    def __call__(self, observation: dict):
        bundle = self.pipeline.compute(observation)
        state = self.builder.build(observation, bundle)
        start = perf_counter()
        with torch.inference_mode():
            values = self.model(torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0))[0]
        self.inference_seconds = perf_counter() - start
        q_values = values.detach().cpu().numpy()
        action = int(q_values[1] > q_values[0] + self.gate_margin)
        # Action 0 is QoS Current (expert 3); action 1 is trained Linear Q (expert 5).
        realtime_expert = 3 if action == 0 else 5
        route_action = np.asarray([self._expert_bin(3), self._expert_bin(realtime_expert),
                                   self._expert_bin(3)], dtype=np.float32)
        routes = self.router.decode(observation, route_action)
        self.builder.commit_routes(routes)
        self.last_diagnostics = {"q_values": q_values.tolist(), "action": action,
                                 "q_value_margin": self.gate_margin,
                                 "realtime_expert": EXPERTS[realtime_expert], "fallback_triggered": False,
                                 "decisions": [{"action": action, "realtime_expert": EXPERTS[realtime_expert],
                                                "q_values": q_values.tolist(),
                                                "deadline_at_risk": False, "bulk_floor_at_risk": False}]}
        return routes
