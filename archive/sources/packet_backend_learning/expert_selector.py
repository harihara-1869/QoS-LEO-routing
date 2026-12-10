"""Compact policy-gradient selector over causal routing experts.

Each of the three latent action coordinates selects one complete class-specific
forwarding tree from a fixed menu of existing policies. The action is applied to
the current observation only; no scenario label or packet future is consulted.
"""
from __future__ import annotations

import math
import numpy as np

EXPERTS = ("propagation", "congestion", "predictive", "qos_current",
           "queue_forecast", "linear_q", "ground_access_v2")


def action_to_expert(action: float, count: int = len(EXPERTS)) -> int:
    """Map a bounded tanh latent to fixed equal-width categorical action bins."""
    value = float(np.clip(action, -1.0, 1.0))
    return min(count - 1, max(0, int(math.floor((value + 1.0) * 0.5 * count))))


class ExpertRoutingCommittee:
    """Evaluate causal experts and merge the chosen loop-free tree per class."""

    def __init__(self, prediction_config: dict, orbital=None, linear_checkpoint=None):
        from packet_backend.controller import congestion_routes, shortest_routes
        from packet_backend.learning.ground_access_v2 import GroundAccessRoutingDecoder
        from packet_backend.learning.linear_q import LinearQPolicy
        from packet_backend.prediction import settings
        from packet_backend.predictive import PredictivePolicy

        config = settings(prediction_config)
        self.policies = {
            "propagation": shortest_routes,
            "congestion": congestion_routes,
            "predictive": PredictivePolicy("predictive", config, orbital),
            "qos_current": PredictivePolicy("qos_current", config),
            "queue_forecast": PredictivePolicy("queue_forecast", config),
            "linear_q": LinearQPolicy(weight_file=linear_checkpoint, orbital_forecaster=orbital,
                                       prediction_config=config),
            "ground_access_v2": GroundAccessRoutingDecoder(),
        }
        self.last_diagnostics = {}

    def reset(self):
        for policy in self.policies.values():
            if hasattr(policy, "reset"):
                policy.reset()
        self.last_diagnostics = {}

    def decode(self, observation: dict, action: np.ndarray):
        choices = [action_to_expert(x) for x in np.asarray(action).reshape(3)]
        names = {EXPERTS[index] for index in choices}
        candidates = {name: self.policies[name](observation) for name in names}
        routes = {}
        for cls, index in enumerate(choices):
            name = EXPERTS[index]
            for key, nxt in candidates[name].items():
                if len(key) == 3:
                    if int(key[0]) == cls:
                        routes[key] = nxt
                elif len(key) == 2:
                    routes[(cls, int(key[0]), int(key[1]))] = nxt
        self.last_diagnostics = {"expert_by_class": {
            "CONTROL": EXPERTS[choices[0]], "REALTIME": EXPERTS[choices[1]], "BULK": EXPERTS[choices[2]]}}
        return routes


def build_policy_committee(prediction_config: dict, orbital=None):
    """Build deployment-time expert menu using the repository's selected Linear Q model."""
    from packet_backend.controller import selected_checkpoint
    return ExpertRoutingCommittee(prediction_config, orbital, selected_checkpoint("linear_q"))
