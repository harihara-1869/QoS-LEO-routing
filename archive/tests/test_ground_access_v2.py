"""Focused regression checks for Compact NS-CRPO V2 state, decoder and reward terms."""
import unittest
import numpy as np

from packet_backend.controller import validate_routes
from packet_backend.learning.constraints import ConstraintConfig, compute_packet_costs
from packet_backend.learning.graph_encoder import GraphFeatureBuilder
from packet_backend.learning.ground_access_v2 import (
    COMPACT_ACCESS_FEAT_DIM,
    GroundAccessFeatureBuilder,
    GroundAccessRoutingDecoder,
    _shortest_path_delay,
)
from packet_backend.learning.expert_selector import action_to_expert, EXPERTS
from packet_backend.learning.direct_control import DirectControlDecoder
from packet_backend.learning.rewards import RewardConfig, compute_packet_reward
from packet_backend.qos import CLASSES, normalize


def make_observation(*, time_s=0.0, queue_bytes=0, arrived_bytes=0, on_time=0, late=0, generated=0):
    edges = [(0, 1, .010), (1, 3, .010), (0, 2, .015), (2, 3, .015)]
    queues = []
    for lid, _ in enumerate(edges):
        for direction in (0, 1):
            classes = {c: {"packets": 0, "bytes": 0, "arrived_bytes": 0, "served_bytes": 0,
                           "rejected_bytes": 0} for c in CLASSES}
            if lid == 0 and direction == 0:
                classes["REALTIME"].update(bytes=queue_bytes, packets=int(queue_bytes > 0),
                                            arrived_bytes=arrived_bytes)
            queues.append({"link_id": lid, "direction": direction, "packets": 0, "bytes": 0,
                           "classes": classes})
    flow = {"id": 1, "src": 0, "dst": 3, "class_id": 1, "flow_type": "REALTIME",
            "protocol": "udp", "size": 800, "deadline_s": .100, "min_goodput_bps": None}
    return {
        "time_s": time_s, "nodes": ["GS_A", "SAT_A", "SAT_B", "GS_B"], "destinations": [3],
        "non_transit_nodes": [0, 3], "mtu_bytes": 1500,
        "qos": normalize({"scheduler": "hybrid_edf_drr"}),
        "links": [{"id": i, "a": a, "b": b, "delay_s": delay, "applied_delay_s": delay,
                   "capacity_bps": 2_000_000, "queue_packets": 40} for i, (a, b, delay) in enumerate(edges)],
        "queues": queues, "active_flows": [flow],
        "flow_telemetry": {1: {"flow_id": 1, "class_id": 1, "active": True,
                               "udp_generated": generated, "udp_delivered": on_time + late,
                               "udp_dropped": 0, "udp_in_flight": 0, "udp_delivered_bytes": (on_time+late)*800,
                               "on_time": on_time, "late": late, "deadline_dropped": 0,
                               "deadline_expired": 0, "overdue_in_flight": 0, "pending_not_due": 0,
                               "tcp_accepted_bytes": 0, "tcp_delivered_bytes": 0,
                               "tcp_retransmissions": 0}},
    }


class GroundAccessV2Tests(unittest.TestCase):
    def test_direct_control_sigmoid_shares_are_not_hard_clipped(self):
        values = DirectControlDecoder.split_probabilities(np.array([-2.0, 0.0, 2.0]), sigmoid=True)
        self.assertTrue(np.all(np.diff(values) > 0))
        self.assertGreater(values[0], 0.0)
        self.assertLess(values[-1], 1.0)
        legacy = DirectControlDecoder.split_probabilities(np.array([-2.0, 0.0, 2.0]))
        self.assertEqual(legacy.tolist(), [0.0, 0.5, 1.0])

    def test_expert_selector_bins_are_total_and_zero_initializes_to_qos_current(self):
        self.assertEqual(action_to_expert(-1.0), 0)
        self.assertEqual(action_to_expert(0.0), EXPERTS.index("qos_current"))
        self.assertEqual(action_to_expert(1.0), len(EXPERTS) - 1)

    def test_state_has_expected_shape_and_causal_ground_queue_response(self):
        base = GraphFeatureBuilder()
        builder = GroundAccessFeatureBuilder(base)
        first = builder.build(make_observation())
        self.assertEqual(first.shape, (COMPACT_ACCESS_FEAT_DIM,))
        second = builder.build(make_observation(time_s=.05, queue_bytes=10_000, arrived_bytes=10_000))
        self.assertTrue(np.isfinite(second).all())
        self.assertGreater(float(second[32:38].sum()), float(first[32:38].sum()))
        np.testing.assert_array_equal(second, builder.build(make_observation(time_s=.05, queue_bytes=999_999)))

    def test_deadline_slack_uses_each_traffic_classes_own_queue_estimate(self):
        directed = {
            (0, 1): {"propagation": .01, "queue_delay": [.05, .01, .02]},
            (1, 3): {"propagation": .01, "queue_delay": [.05, .01, .02]},
        }
        control = _shortest_path_delay([0, 1, 3], directed, 0, 3, set(), traffic_class=0)
        realtime = _shortest_path_delay([0, 1, 3], directed, 0, 3, set(), traffic_class=1)
        self.assertAlmostEqual(control, .12)
        self.assertAlmostEqual(realtime, .04)

    def test_decoder_avoids_congested_ground_attachment_and_is_loop_free(self):
        decoder = GroundAccessRoutingDecoder()
        decoder(make_observation())
        obs = make_observation(time_s=.05, queue_bytes=10_000, arrived_bytes=10_000, generated=20)
        routes = decoder(obs)
        validate_routes(routes, obs, require_demands=True)
        self.assertEqual(routes[1, 0, 3], 2)
        self.assertGreaterEqual(decoder.last_diagnostics["ground_access_edges"], 1)

    def test_v2_reward_penalizes_exact_violations_and_predicted_tardiness(self):
        before = make_observation(queue_bytes=20_000, arrived_bytes=20_000, generated=0)
        after = make_observation(time_s=.05, queue_bytes=20_000, arrived_bytes=20_000,
                                 generated=4, on_time=1, late=3)
        routes = {(1, 0, 3): 1, (1, 1, 3): 3, (1, 0, 2): 2, (1, 2, 3): 3}
        cfg = RewardConfig(w_deadline_violation=2.0, w_tardiness=1.0)
        _, terms = compute_packet_reward(before, after, None, routes, .05, cfg)
        self.assertEqual(terms["delta_rt_violations"], 3.0)
        self.assertLess(terms["r_deadline_violation_term"], 0.0)
        self.assertLess(terms["r_tardiness_term"], 0.0)

    def test_udp_bulk_bytes_are_not_counted_twice_in_reward(self):
        before = make_observation()
        after = make_observation(time_s=.05)
        before["active_flows"] = after["active_flows"] = [{
            "id": 9, "src": 0, "dst": 3, "class_id": 2, "flow_type": "BULK",
            "protocol": "udp", "size": 800, "deadline_s": None, "min_goodput_bps": 0,
        }]
        before["flow_telemetry"] = {9: {"flow_id": 9, "class_id": 2, "udp_generated": 10,
            "udp_delivered_bytes": 0, "tcp_delivered_bytes": 0, "tcp_accepted_bytes": 2560,
            "on_time": 0, "udp_dropped": 0, "deadline_expired": 0, "late": 0,
            "deadline_dropped": 0}}
        after["flow_telemetry"] = {9: {"flow_id": 9, "class_id": 2, "udp_generated": 10,
            "udp_delivered_bytes": 800, "tcp_delivered_bytes": 800, "tcp_accepted_bytes": 2560,
            "on_time": 0, "udp_dropped": 0, "deadline_expired": 0, "late": 0,
            "deadline_dropped": 0}}
        cfg = RewardConfig(w_ctrl=0, w_rt=0, w_bulk=1, w_loss=0, w_churn=0, w_util=0,
                           ref_bulk_bytes=1000)
        _, terms = compute_packet_reward(before, after, None, {}, .05, cfg)
        self.assertAlmostEqual(terms["delta_bulk_bytes"], 800)
        self.assertAlmostEqual(terms["r_bulk_term"], .8)

    def test_udp_bulk_bytes_are_not_counted_twice_in_compact_state(self):
        before = make_observation()
        before["active_flows"] = [{"id": 9, "src": 0, "dst": 3, "class_id": 2,
                                   "flow_type": "BULK", "protocol": "udp", "size": 800,
                                   "deadline_s": None, "min_goodput_bps": 0}]
        before["flow_telemetry"] = {9: {"udp_generated": 10, "udp_delivered_bytes": 0,
                                       "tcp_delivered_bytes": 0, "on_time": 0, "late": 0,
                                       "deadline_dropped": 0, "deadline_expired": 0}}
        after = {**before, "time_s": .05,
                 "flow_telemetry": {9: {"udp_generated": 10, "udp_delivered_bytes": 800,
                                        "tcp_delivered_bytes": 800, "on_time": 0, "late": 0,
                                        "deadline_dropped": 0, "deadline_expired": 0}}}
        builder = GraphFeatureBuilder()
        builder.build(before)
        state = builder.build(after)
        self.assertAlmostEqual(float(state["flow_attr"][0, 8]), .0128, places=6)
        legacy = GraphFeatureBuilder(preserve_legacy_udp_byte_feature=True)
        legacy.build(before)
        legacy_state = legacy.build(after)
        self.assertAlmostEqual(float(legacy_state["flow_attr"][0, 8]), .0256, places=6)

    def test_per_resolved_constraint_normalization_is_rate_scaled(self):
        before = make_observation()
        after = make_observation(time_s=.05, generated=10, on_time=8, late=2)
        plan = {"flows": [{"id": 1, "protocol": "udp", "class_id": 1,
                           "deadline_s": .1, "min_goodput_bps": 0}]}
        costs = compute_packet_costs(before, after, plan, .05,
                                     ConstraintConfig(target_rt_miss=.1, normalization="per_resolved"))
        self.assertAlmostEqual(costs["cost_realtime"], .1, places=6)


if __name__ == "__main__":
    unittest.main()
