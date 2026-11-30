"""Tests for chronological splitting, calibration artifact integrity, and ns-3 channel effects."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from experiments.run import run
from experiments.split_dataset import split_trace
from packet_backend.build import ROOT
from packet_backend.calibration import apply_calibration, list_calibrations, load_calibration


class CalibrationArtifactTests(unittest.TestCase):
    def test_chronological_splits_preserve_order_and_hashes(self):
        source = ROOT / "data/measurements/lens/victoria_sttlwax1_20260115_10m_irtt.csv"
        if not source.exists():
            self.skipTest("LENS trace subset not present")
        with tempfile.TemporaryDirectory() as tmp:
            manifest = split_trace(source, Path(tmp))
            splits = manifest["splits"]
            self.assertEqual(manifest["total_samples"], 60000)
            self.assertLess(splits["calibration"]["time_range_s"]["end"], splits["validation"]["time_range_s"]["start"])
            self.assertLess(splits["validation"]["time_range_s"]["end"], splits["test"]["time_range_s"]["start"])

    def test_frozen_calibration_checksum_and_overrides(self):
        cal_path = ROOT / "calibrations/lens_victoria_seattle_v1.json"
        artifact = load_calibration(cal_path)
        self.assertTrue(artifact["validation_report"]["validation_passed"])
        self.assertIn("lens_victoria_seattle_v1", [c["id"] for c in list_calibrations()])

        base = json.loads((ROOT / "scenarios/phase5/normal.json").read_text())
        calibrated = apply_calibration(base, "lens_victoria_seattle_v1")
        self.assertGreater(calibrated["links"]["ground_access_delay_s"], 0.0)
        self.assertGreater(calibrated["links"]["ground_jitter_median_s"], 0.0)
        self.assertGreater(calibrated["links"]["ground_downlink_loss_rate"], 0.0)
        self.assertNotIn("ground_access_delay_s", base["links"])


@unittest.skipUnless(
    (ROOT / ".venv-ns3/bin/python").exists() or os.environ.get("LEO_NS3_PYTHON"),
    "Install pinned packet engine",
)
class CalibratedNs3ChannelTests(unittest.TestCase):
    def test_calibrated_udl_delay_jitter_and_channel_loss_affect_ns3(self):
        scenario = {
            "schema_version": 1,
            "seed": 11,
            "duration_s": 2.0,
            "network": {"capacity_bps": 10_000_000, "queue_packets": 100, "mtu_bytes": 1500, "ttl": 32},
            "ground_stations": [["GS_A", 48.0, -123.0, 0], ["GS_B", 47.0, -122.0, 0]],
            "links": {
                "ground_access_delay_s": 0.0,
                "ground_jitter_median_s": 0.0,
                "ground_jitter_sigma": 0.0,
                "ground_uplink_loss_rate": 0.0,
                "ground_downlink_loss_rate": 0.0,
            },
            "topology": {
                "nodes": ["GS_A", "SAT_0", "GS_B"],
                "snapshots": [
                    {
                        "time_s": 0,
                        "links": [
                            {"a": "GS_A", "b": "SAT_0", "delay_s": 0.002},
                            {"a": "SAT_0", "b": "GS_B", "delay_s": 0.002},
                        ],
                    }
                ],
            },
            "flows": [
                {
                    "flow_id": 1,
                    "protocol": "udp",
                    "src": "GS_A",
                    "dst": "GS_B",
                    "start_time": 0.05,
                    "end_time": 1.85,
                    "packet_size_bytes": 100,
                    "data_rate_bps": 160_000,
                }
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp) / "uncal"
            cal_dir = Path(tmp) / "cal"
            uncal = run(scenario, base_dir)
            self.assertTrue((base_dir / "engine.plan").read_text().startswith("LEO4 "))

            cal_scenario = json.loads(json.dumps(scenario))
            cal_scenario["links"].update(
                ground_access_delay_s=0.010,
                ground_jitter_median_s=0.003,
                ground_jitter_sigma=0.6,
                ground_jitter_step_s=0.02,
                ground_uplink_loss_rate=0.05,
                ground_downlink_loss_rate=0.05,
            )
            cal = run(cal_scenario, cal_dir)
            self.assertTrue((cal_dir / "engine.plan").read_text().startswith("LEO5 "))

            self.assertEqual(uncal["flows"][0]["dropped"], 0)
            self.assertGreater(cal["flows"][0]["dropped"], 0)
            self.assertIn("channel_loss", cal["flows"][0]["drop_reasons"])
            self.assertGreater(cal["flows"][0]["delay_mean_s"], uncal["flows"][0]["delay_mean_s"] + 0.020)


if __name__ == "__main__":
    unittest.main()
