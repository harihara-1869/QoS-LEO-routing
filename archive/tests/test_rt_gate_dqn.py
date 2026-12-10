import numpy as np
import torch

from packet_backend.learning.expert_selector import action_to_expert
from packet_backend.learning.rt_gate_dqn import RTGateQNetwork, RTGateDQNPolicy


def test_rt_gate_has_two_finite_q_values():
    model = RTGateQNetwork()
    values = model(torch.zeros(4, 51))
    assert values.shape == (4, 2)
    assert torch.isfinite(values).all()


def test_rt_gate_action_bins_map_to_the_two_evaluated_experts():
    for action, expected in ((0, 3), (1, 5)):
        bin_value = RTGateDQNPolicy._expert_bin(expected)
        assert action_to_expert(bin_value) == expected
