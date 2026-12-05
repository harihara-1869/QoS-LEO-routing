"""Unit tests for LENS measurement loader, nanosecond precision, and IRTT loss rules."""

import csv
import tempfile
import unittest
from pathlib import Path

from experiments.lens_loader import LensLoader, MeasurementSample, compute_statistics


class LensLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_timestamp_unit_normalization(self):
        self.assertEqual(LensLoader.parse_timestamp_ns("1768435200076257819"), 1768435200076257819)
        self.assertEqual(LensLoader.parse_timestamp_ns("1768435200076257"), 1768435200076257000)
        self.assertEqual(LensLoader.parse_timestamp_ns("1768435200076"), 1768435200076000000)
        self.assertEqual(LensLoader.parse_timestamp_ns("1768435200.5"), 1768435200500000000)

    def test_irtt_directional_loss_never_becomes_zero_latency(self):
        csv_file = self.temp_path / "irtt.csv"
        rows = [
            ["timestamp", "rtt", "uplink", "downlink"],
            ["1768435200000000000", "24.5", "14.1", "10.4"],
            ["1768435200010000000", "-1", "0", "0"],
            ["1768435200020000000", "0", "-1", "0"],
            ["1768435200030000000", "0", "0", "-1"],
            ["1768435200040000000", "28.5", "16.5", "12.0"],
        ]
        with csv_file.open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows)

        samples = LensLoader(csv_file).load()
        self.assertEqual(len(samples), 5)
        self.assertEqual(samples[0].loss_type, "none")
        self.assertAlmostEqual(samples[0].rtt_ms, 24.5)
        self.assertEqual([s.loss_type for s in samples[1:4]], ["bilateral", "uplink", "downlink"])
        for lost in samples[1:4]:
            self.assertTrue(lost.is_loss)
            self.assertIsNone(lost.rtt_ms)
            self.assertIsNone(lost.uplink_ms)
            self.assertIsNone(lost.downlink_ms)

        stats = compute_statistics(samples)
        self.assertEqual(stats["delivered_probes"], 2)
        self.assertEqual(stats["lost_probes"], 3)
        self.assertAlmostEqual(stats["rtt_ms"]["median_ms"], 26.5)
        self.assertAlmostEqual(stats["bilateral_loss_rate_pct"], 20.0)
        self.assertAlmostEqual(stats["uplink_only_loss_rate_pct"], 20.0)
        self.assertAlmostEqual(stats["downlink_only_loss_rate_pct"], 20.0)
        # Marginal directional rates include bilateral losses.
        self.assertAlmostEqual(stats["uplink_loss_rate_pct"], 40.0)
        self.assertAlmostEqual(stats["downlink_loss_rate_pct"], 40.0)


if __name__ == "__main__":
    unittest.main()
