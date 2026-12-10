"""Final benchmark and real LEO6 deployment acceptance tests."""
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.evaluate_rl import bootstrap_stats, extract
from experiments.final_study import ARTIFACTS, LABELS, MANIFEST, outcome_metrics, split_scenarios, terminal_counts
from experiments.run import run
from packet_backend.build import ROOT, build_engine
from packet_backend.controller import BENCHMARK_POLICIES, resolve_policy
from packet_backend.scenario import prepare
from tests.test_engine_protocol import _base_explicit_scenario

COMPACT = ARTIFACTS["ns_crpo"] / "checkpoints/step_020000.pt"
LINEAR = ARTIFACTS["linear_q"] / "checkpoints/step_020000.json"


def dynamic():
    config = _base_explicit_scenario(start=0.10, end=0.85, deadline_s=0.075)
    config["control_interval_s"] = 0.05
    config["qos"]["scheduler"] = "hybrid_edf_drr"
    config["topology"] = {
        "nodes": ["a", "b", "c", "d"],
        "snapshots": [
            {"time_s": 0, "links": [{"a": "a", "b": "b", "delay_s": .008},
                                     {"a": "b", "b": "d", "delay_s": .008}]},
            {"time_s": .4, "links": [{"a": "a", "b": "c", "delay_s": .008},
                                      {"a": "c", "b": "d", "delay_s": .008}]},
        ],
    }
    control = config["flows"][0]
    control["dst"] = "d"
    config["flows"] += [dict(control, flow_id=2, flow_type="REALTIME", deadline_s=.1),
                        dict(control, flow_id=3, flow_type="BULK", deadline_s=None)]
    return config


class FinalStudyTests(unittest.TestCase):
    def test_policy_inventory_and_removed_alias(self):
        self.assertEqual(tuple(LABELS), BENCHMARK_POLICIES)
        self.assertEqual(len(LABELS), 10)
        retired = "simpler" + "_rl"
        self.assertFalse((ROOT / f"packet_backend/learning/{retired}.py").exists())
        with self.assertRaisesRegex(ValueError, "Unknown routing policy"):
            resolve_policy(retired)

    def test_split_seeds_and_weighted_metrics(self):
        val = list(split_scenarios(MANIFEST, "val"))
        test = list(split_scenarios(MANIFEST, "test"))
        self.assertEqual([s["seed"] for _, s in val], list(range(5000, 5005)))
        self.assertEqual([s["seed"] for _, s in test], list(range(9000, 9005)))
        self.assertTrue({r["sha256"] for r, _ in val}.isdisjoint(r["sha256"] for r, _ in test))
        counts = {"ctrl_on_time": 95, "ctrl_resolved": 100, "ctrl_generated": 101,
                  "ctrl_violated": 5, "rt_on_time": 96, "rt_resolved": 100, "rt_generated": 100,
                  "rt_violated": 4, "generated": 250, "delivered": 240,
                  "bulk_bytes": 687500, "duration_s": 1}
        row = outcome_metrics(counts)
        self.assertEqual(row["feasible"], 1)
        self.assertEqual(row["ctrl_on_time_generated"], 95 / 101)
        self.assertAlmostEqual(row["qos_score"], .96)
        stats = bootstrap_stats([1.0, 2.0, 3.0])
        self.assertEqual((stats["mean"], stats["std"], stats["n"]), (2, 1, 3))

    def test_terminal_bulk_bytes_do_not_double_count_udp_received_bytes(self):
        telemetry = {
            1: {"udp_generated": 100, "udp_delivered": 90, "udp_dropped": 10,
                "udp_delivered_bytes": 23040, "tcp_delivered_bytes": 23040, "class_id": 2},
            2: {"udp_generated": 0, "udp_delivered": 0, "udp_dropped": 0,
                "udp_delivered_bytes": 0, "tcp_delivered_bytes": 12000, "class_id": 2},
        }
        self.assertEqual(terminal_counts(telemetry, 1)["bulk_bytes"], 35040)

    def test_packet_edf_drr_scheduler_is_a_valid_qos_configuration(self):
        from packet_backend.qos import normalize

        self.assertEqual(normalize({"scheduler": "packet_edf_drr"})["scheduler"], "packet_edf_drr")

    def test_missing_and_invalid_linear_weights_raise(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.json"
            with self.assertRaises(FileNotFoundError):
                resolve_policy(f"linear_q:{path}")
            path.write_text('{"weights": [[0]], "weights_mode": "frozen"}')
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                resolve_policy(f"linear_q:{path}")


@unittest.skipUnless(shutil.which("g++") and Path(os.environ.get("LEO_NS3_PYTHON", "/missing")).is_file()
                     and COMPACT.is_file() and LINEAR.is_file(),
                     "Requires the ns-3 toolchain and both completed local training runs")
class FrozenDeploymentTests(unittest.TestCase):
    def test_training_and_deployment_share_observations_actions_and_routes(self):
        import torch
        from packet_backend.learning.env import SatelliteRoutingEnv

        binary = build_engine()
        policy = resolve_policy(f"ns_crpo:{COMPACT}")
        self.assertFalse(policy.model.training)
        self.assertTrue(all(not p.requires_grad for p in policy.model.parameters()))
        weights = {k: tensor.clone() for k, tensor in policy.model.state_dict().items()}
        with TemporaryDirectory() as directory:
            env = SatelliteRoutingEnv(dynamic(), directory, binary=binary, factor_baselines=policy.baselines,
                                      preserve_legacy_udp_byte_feature=True)
            try:
                state, _ = env.reset()
                for _ in range(12):
                    obs = env.last_observation
                    self.assertIn("flow_telemetry", obs)
                    with torch.inference_mode():
                        _, action, *_ = policy.model.get_action(torch.from_numpy(state).unsqueeze(0), deterministic=True)
                    from copy import deepcopy
                    observed = deepcopy(policy.graph_builder).build(obs, policy.pipeline.compute(obs))["compact_vec"]
                    np.testing.assert_array_equal(state, observed)
                    routes = policy(obs)
                    state, *_ = env.step(action[0].numpy())
                    self.assertEqual(routes, env.last_routes)
            finally:
                env.close()
        self.assertTrue(all(torch.equal(weights[k], v) for k, v in policy.model.state_dict().items()))

    def test_multiclass_installations_and_runtime_message_use_ns3_forwarding(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            def poll(observation):
                if abs(observation["time_s"] - .60) < 1e-9:
                    return [{"id": "runtime", "source": "d", "destination": "a", "traffic_class": "REALTIME"}]
                return []
            result = run(dynamic(), directory, policy=f"ns_crpo:{COMPACT}", message_source=poll)
            self.assertEqual(result["engine_protocol"], "LEO6")
            by_class = {f["flow_id"]: f["flow_type"] for f in result["flows"]}
            self.assertEqual(set(by_class.values()), {"CONTROL", "REALTIME", "BULK"})
            self.assertEqual(result["flows"][-1]["message_id"], "runtime")
            runtime = [p for p in result["udp_packets"] if p["flow_id"] == result["flows"][-1]["flow_id"]]
            self.assertEqual(len(runtime), 1)
            self.assertEqual(runtime[0]["status"], "delivered")
            self.assertEqual(runtime[0]["path"], ["d", "c", "a"])
            for fid in (1, 2, 3):
                paths = {tuple(p["path"]) for p in result["udp_packets"]
                         if p["flow_id"] == fid and p["status"] == "delivered"}
                self.assertEqual(paths, {("a", "b", "d"), ("a", "c", "d")})
            tables = [e for e in result["events"] if e["kind"] == "class_route"]
            self.assertTrue(all(any(e["detail"] == str(c) and e["b"] == 2
                                    and e["time_s"] == .4 for e in tables) for c in range(3)))
            diagnostics = json.loads((directory / "control.json").read_text())[0]["prediction"]
            self.assertEqual(np.asarray(diagnostics["routing_factors"]).shape, (3, 6))
            self.assertFalse(diagnostics["fallback_triggered"])
            metrics = extract(result, json.loads((directory / "routing_timing.json").read_text()))["metrics"]
            self.assertGreater(metrics["route_churn"], 0)
            self.assertEqual(metrics["hop_count_mean"], 2)
            self.assertLessEqual(metrics["ctrl_on_time"], 1)
            self.assertGreater(metrics["ctrl_on_time_count"], 1)
            self.assertLessEqual(metrics["rt_on_time"], 1)

    def test_linear_q_frozen_decisions_use_real_packet_engine(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            plan = prepare(dynamic(), directory, class_routing=True, telemetry_v2=True)
            policy = resolve_policy(f"linear_q:{LINEAR}", plan, directory)
            self.assertFalse(policy.weights.flags.writeable)
            before = policy.weights.copy()
            first = run(dynamic(), directory / "first", policy=policy)
            second = run(dynamic(), directory / "second", policy=policy)
            np.testing.assert_array_equal(policy.weights, before)
            self.assertEqual(first["udp_packets"], second["udp_packets"])
            self.assertEqual(first["route_snapshots"], second["route_snapshots"])

    def test_dashboard_worker_sends_requested_message_through_trained_checkpoint(self):
        from dashboard.data import atomic_json
        from dashboard.worker import main as run_worker
        scenario = json.loads((ROOT / "scenarios/v2_splits/val/val_000_low_feasible.json").read_text())
        scenario.update(duration_s=.25, flows=[], step_s=.1)
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            atomic_json(directory / "job.json", dict(id="demo", name="Demo", scenario=scenario, scenario_hash="test",
                        policy="ns_crpo", checkpoint=str(COMPACT)))
            atomic_json(directory / "messages" / "requested.json",
                        {"id": "requested", "source": "SAT-00-00", "destination": "SAT-00-02", "traffic_class": "CONTROL"})
            run_worker(directory)
            replay = json.loads((directory / "replay.json").read_text())
            self.assertEqual(replay["policy"], "ns_crpo")
            sent, = replay["messages"]
            self.assertEqual(sent["message_id"], "requested")
            self.assertEqual(sent["status"], "delivered")
            self.assertTrue(sent["deadline_met"])
            self.assertGreaterEqual(len(sent["path"]), 3)
            self.assertEqual(sent["path"], sent["computed_path_at_send"])
