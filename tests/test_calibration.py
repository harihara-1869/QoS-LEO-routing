"""Tests for chronological splitting, calibration artifact integrity, and ns-3 channel effects."""

import csv
import gzip
import json
import os
import tempfile
import unittest
from pathlib import Path

from experiments.calibrate import (
    GATE_THRESHOLDS,
    _summarize_probe_runs,
    evaluate_gate,
    robust_target_statistics,
)
from experiments.fetch_lens import extract_windows
from experiments.lens_loader import LensLoader, compute_statistics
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
        self.assertEqual(artifact["version"], "1.1.0")
        self.assertIn("loss_semantics", artifact)
        self.assertTrue(artifact["validation_report"]["validation_passed"])
        self.assertTrue(artifact["test_report"]["validation_passed"])
        self.assertIn("p99_rtt_error_ms", artifact["validation_report"]["validation_gate"]["thresholds"])
        self.assertIn("mean_rtt_error_ms", artifact["validation_report"]["validation_gate"]["thresholds"])
        if "window_benchmarks" in artifact:
            self.assertTrue(artifact["window_benchmarks"]["all_passed"])
            self.assertEqual(artifact["window_benchmarks"]["passed_count"], 5)
        self.assertIn("lens_victoria_seattle_v1", [c["id"] for c in list_calibrations()])

        base = json.loads((ROOT / "scenarios/phase5/normal.json").read_text())
        calibrated = apply_calibration(base, "lens_victoria_seattle_v1")
        self.assertGreater(calibrated["links"]["ground_access_delay_s"], 0.0)
        self.assertGreater(calibrated["links"]["ground_jitter_median_s"], 0.0)
        self.assertGreater(calibrated["links"]["ground_downlink_loss_rate"], 0.0)
        self.assertNotIn("ground_access_delay_s", base["links"])


class CalibrationMathTests(unittest.TestCase):
    def test_probe_loss_uses_matched_denominator(self):
        # 100 pairs: 3 forward-leg losses, 2 return-leg losses, 5 lost pairs.
        runs = [{"seed": 1, "pair_count": 100, "rtts_ms": [20.0] * 95, "forward_lost": 3, "return_lost": 2}]
        summary = _summarize_probe_runs(runs)
        # Mean per-leg loss: (3 + 2) / (2 * 100) = 2.5%.
        self.assertAlmostEqual(summary["loss_rate_pct"], 2.5)
        self.assertAlmostEqual(summary["forward_leg_loss_rate_pct"], 3.0)
        self.assertAlmostEqual(summary["return_leg_loss_rate_pct"], 2.0)
        # Pair loss is a diagnostic with a different denominator.
        self.assertAlmostEqual(summary["pair_loss_rate_pct"], 5.0)

    def test_gate_rejects_v100_p99_miss(self):
        passing = {key: 0.0 for key in GATE_THRESHOLDS}
        self.assertTrue(evaluate_gate(passing)["passed"])
        old_miss = {**passing, "p99_rtt_error_ms": 12.486}
        self.assertFalse(evaluate_gate(old_miss)["passed"])
        self.assertFalse(evaluate_gate(old_miss)["checks"]["p99_rtt_error_ms"])
        # The v1.1.0 test split is a tight but honest pass.
        self.assertTrue(evaluate_gate({**passing, "p99_rtt_error_ms": 7.875})["passed"])

    def test_robust_target_uses_block_medians(self):
        source = ROOT / "data/measurements/lens/calibration.csv"
        if not source.exists():
            self.skipTest("LENS calibration split not present")
        samples = LensLoader(source).load()
        raw = compute_statistics(samples)["rtt_ms"]
        robust = robust_target_statistics(samples)
        self.assertGreater(robust["block_count"], 1)
        self.assertLess(robust["p99_ms"], raw["p99_ms"])
        self.assertGreater(robust["p99_ms"], raw["p95_ms"])

    def test_bilateral_loss_is_reported_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "irtt.csv"
            rows = [
                ["timestamp", "rtt", "uplink", "downlink"],
                ["1768435200000000000", "24.5", "14.1", "10.4"],
                ["1768435200010000000", "-1", "0", "0"],
                ["1768435200020000000", "0", "-1", "0"],
                ["1768435200030000000", "0", "0", "-1"],
            ]
            with path.open("w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerows(rows)
            stats = compute_statistics(LensLoader(path).load())
            self.assertAlmostEqual(stats["bilateral_loss_rate_pct"], 25.0)
            self.assertAlmostEqual(stats["uplink_only_loss_rate_pct"], 25.0)
            self.assertAlmostEqual(stats["downlink_only_loss_rate_pct"], 25.0)
            # Marginal directional rates include bilateral losses.
            self.assertAlmostEqual(stats["uplink_loss_rate_pct"], 50.0)
            self.assertAlmostEqual(stats["downlink_loss_rate_pct"], 50.0)

    def test_window_extraction_splits_by_sample_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            archive = tmp_path / "trace.json.gz"
            rounds = []
            for i in range(5):
                rounds.append(
                    {
                        "timestamps": {"client": {"send": {"wall": 1768435200000000000 + i * 10_000_000}}},
                        "lost": "false",
                        "delay": {"rtt": 24_500_000, "send": 14_100_000, "receive": 10_400_000},
                    }
                )
            payload = {"round_trips": rounds, "config": {"params": {"interval": 10_000_000, "length": 60}}}
            with gzip.open(archive, "wt", encoding="utf-8") as fh:
                json.dump(payload, fh)
            manifest = extract_windows(archive, tmp_path / "windows", window_samples=2, max_windows=3)
            self.assertEqual(manifest["windows"]["w0"]["sample_count"], 2)
            self.assertEqual(manifest["windows"]["w1"]["sample_count"], 2)
            self.assertEqual(manifest["windows"]["w2"]["sample_count"], 1)
            self.assertEqual(manifest["source_total_samples"], 5)
            # w0 is byte-identical to the bounded-prefix extraction convention.
            with (tmp_path / "windows" / "w0.csv").open() as fh:
                rows = list(csv.reader(fh))
            self.assertEqual(rows[0], ["timestamp", "rtt", "uplink", "downlink"])
            self.assertEqual(len(rows), 3)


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
