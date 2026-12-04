"""Integration and unit tests for LEO6 engine telemetry, EngineSession, and P0 protocol correctness."""
from copy import deepcopy
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from packet_backend.build import ROOT, build_engine
from packet_backend.controller import shortest_routes, validate_demand_reachability, validate_routes
from packet_backend.engine_session import EngineProtocolError, EngineSession
from packet_backend.prediction import QueueForecaster, settings as prediction_settings
from packet_backend.scenario import prepare


def _base_explicit_scenario(*, duration_s=1.0, delay_s=0.01, deadline_s=0.05, rate_bps=8000, size=100, start=0.1, end=0.5):
    return {
        "schema_version": 1,
        "duration_s": duration_s,
        "seed": 7,
        "network": {"capacity_bps": 1_000_000, "queue_packets": 30, "mtu_bytes": 1500, "ttl": 32},
        "qos": {
            "weights": {"CONTROL": 4, "REALTIME": 2, "BULK": 1},
            "quantum_bytes": 1500,
            "targets": {
                "CONTROL": {"deadline_s": deadline_s},
                "REALTIME": {"deadline_s": 0.1},
                "BULK": {"min_goodput_bps": 1000},
            },
        },
        "topology": {
            "nodes": ["a", "b"],
            "snapshots": [{"time_s": 0.0, "links": [{"a": "a", "b": "b", "delay_s": delay_s}]}],
        },
        "flows": [
            {
                "flow_id": 1,
                "flow_type": "CONTROL",
                "protocol": "udp",
                "src": "a",
                "dst": "b",
                "start_time": start,
                "end_time": end,
                "packet_size_bytes": size,
                "data_rate_bps": rate_bps,
                "deadline_s": deadline_s,
            }
        ],
    }


@unittest.skipUnless(
    shutil.which("g++") and Path(os.environ.get("LEO_NS3_PYTHON", str(ROOT / ".venv-ns3/bin/python"))).exists(),
    "Install requirements/ns3.txt in .venv-ns3 and g++ to run LEO6 integration tests",
)
class Leo6EngineProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = build_engine()

    def _run_leo6(self, cfg, policy_fn=None):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            plan = prepare(cfg, out, class_routing=True, telemetry_v2=True)
            states = []
            terminal = None
            with EngineSession(self.binary, plan, out, timeout_s=30.0) as sess:
                while True:
                    kind, obs = sess.read_observation()
                    if kind == "DONE":
                        break
                    if kind == "TERMINAL":
                        terminal = obs
                        continue
                    states.append(obs)
                    if policy_fn is not None:
                        routes = policy_fn(obs)
                    else:
                        base = shortest_routes(obs)
                        routes = {(c, s, d): nxt for c in range(3) for (s, d), nxt in base.items()}
                    sess.send_routes(routes)
            return states, terminal

    def test_exact_deadline_boundary_and_terminal_block(self):
        # 100 B payload + 30 B header = 130 B = 1040 bits -> 1.04 ms serialization at 1 Mbps.
        # Prop = 10.0 ms -> total = 11.04 ms = 0.01104 s.
        # Set deadline = 0.01104 s -> exact boundary should count as on_time!
        cfg = _base_explicit_scenario(duration_s=0.5, delay_s=0.01, deadline_s=0.01104, rate_bps=800, size=100, start=0.1, end=0.15)
        states, terminal = self._run_leo6(cfg)
        self.assertGreaterEqual(len(states), 1)
        self.assertIsNotNone(terminal)
        ft = terminal["flow_telemetry"][1]
        self.assertEqual(ft["udp_generated"], 1)
        self.assertEqual(ft["udp_delivered"], 1)
        self.assertEqual(ft["on_time"], 1)
        self.assertEqual(ft["late"], 0)
        self.assertEqual(ft["deadline_expired"], 0)
        self.assertEqual(ft["deadline_dropped"], 0)

    def test_expired_in_flight_then_delivered_not_double_charged(self):
        # Prop = 0.05 s, ser = 0.00104 s -> delivery at 0.05104 s.
        # Deadline = 0.02 s -> expires in flight at 0.02s, delivered at 0.05104s.
        # Must count deadline_expired=1, late=0, overdue_in_flight=0 at terminal!
        cfg = _base_explicit_scenario(duration_s=0.5, delay_s=0.05, deadline_s=0.02, rate_bps=800, size=100, start=0.1, end=0.15)
        _, terminal = self._run_leo6(cfg)
        ft = terminal["flow_telemetry"][1]
        self.assertEqual(ft["udp_generated"], 1)
        self.assertEqual(ft["udp_delivered"], 1)
        self.assertEqual(ft["on_time"], 0)
        self.assertEqual(ft["deadline_expired"], 1)
        self.assertEqual(ft["late"], 0)
        self.assertEqual(ft["overdue_in_flight"], 0)
        self.assertEqual(ft["pending_not_due"], 0)

    def test_pending_not_due_censored_at_horizon(self):
        # Send at 0.49 s, delay 0.05 s -> in-flight at horizon 0.50 s, deadline 0.05 s -> due at 0.54 s > 0.50 s.
        cfg = _base_explicit_scenario(duration_s=0.5, delay_s=0.05, deadline_s=0.05, rate_bps=800, size=100, start=0.49, end=0.5)
        _, terminal = self._run_leo6(cfg)
        ft = terminal["flow_telemetry"][1]
        self.assertEqual(ft["udp_generated"], 1)
        self.assertEqual(ft["udp_in_flight"], 1)
        self.assertEqual(ft["pending_not_due"], 1)
        self.assertEqual(ft["overdue_in_flight"], 0)
        self.assertEqual(ft["deadline_expired"], 0)
        self.assertEqual(ft["udp_dropped"], 0)

    def test_early_drop_records_deadline_dropped_once(self):
        # Drop via no_route at start
        cfg = _base_explicit_scenario(duration_s=0.5, delay_s=0.01, deadline_s=0.05, rate_bps=800, size=100, start=0.1, end=0.15)
        _, terminal = self._run_leo6(cfg, policy_fn=lambda obs: {})
        ft = terminal["flow_telemetry"][1]
        self.assertEqual(ft["udp_generated"], 1)
        self.assertEqual(ft["udp_dropped"], 1)
        self.assertEqual(ft["deadline_dropped"], 1)
        self.assertEqual(ft["deadline_expired"], 0)


class ProtocolAndValidationUnitTests(unittest.TestCase):
    def test_queue_forecaster_repeated_timestamp_idempotent(self):
        qf = QueueForecaster(prediction_settings({"queue_horizon_s": 0.1}))
        obs0 = {
            "time_s": 0.0,
            "mtu_bytes": 1500,
            "qos": {"weights": {"CONTROL": 4, "REALTIME": 2, "BULK": 1}},
            "links": [{"id": 0, "a": 0, "b": 1, "capacity_bps": 10_000_000, "queue_packets": 30, "delay_s": 0.01}],
            "queues": [
                {
                    "link_id": 0,
                    "direction": 0,
                    "packets": 0,
                    "bytes": 0,
                    "classes": {
                        "CONTROL": {"packets": 0, "bytes": 0, "arrived_bytes": 0, "served_bytes": 0, "rejected_bytes": 0},
                        "REALTIME": {"packets": 0, "bytes": 0, "arrived_bytes": 0, "served_bytes": 0, "rejected_bytes": 0},
                        "BULK": {"packets": 0, "bytes": 0, "arrived_bytes": 0, "served_bytes": 0, "rejected_bytes": 0},
                    },
                }
            ],
        }
        obs1 = deepcopy(obs0)
        obs1["time_s"] = 0.05
        obs1["queues"][0]["classes"]["BULK"]["bytes"] = 2400
        obs1["queues"][0]["classes"]["BULK"]["arrived_bytes"] = 5000

        qf.predict(obs0)
        r1 = qf.predict(obs1)
        r2 = qf.predict(obs1)  # repeated same timestamp must not wipe EWMA!
        self.assertEqual(r1[0]["classes"]["BULK"]["arrival_bytes_s"], r2[0]["classes"]["BULK"]["arrival_bytes_s"])
        self.assertGreater(r2[0]["classes"]["BULK"]["arrival_bytes_s"], 0.0)

    def test_demand_reachability_distinguishes_omitted_vs_disconnected(self):
        obs = {
            "nodes": ["a", "b", "c"],
            "destinations": [1, 2],
            "non_transit_nodes": [],
            "links": [{"id": 0, "a": 0, "b": 1, "capacity_bps": 1e6, "delay_s": 0.01}],
            "active_flows": [
                {"id": 1, "src": 0, "dst": 1, "class_id": 0, "protocol": "udp"},
                {"id": 2, "src": 0, "dst": 2, "class_id": 2, "protocol": "udp"},
            ],
        }
        # Node 2 is disconnected, node 1 is reachable.
        routes = {(0, 0, 1): 1}
        summary = validate_demand_reachability(routes, obs)
        self.assertEqual(summary["reachable_demands"], 1)
        self.assertEqual(summary["disconnected_demands"], 1)
        self.assertEqual(summary["omitted_reachable"], [])
        validate_routes(routes, obs, require_demands=True)

        # Omitting reachable (0, 0, 1) must fail when require_demands=True
        with self.assertRaises(ValueError):
            validate_routes({}, obs, require_demands=True)
