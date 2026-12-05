"""Loader and parser for LENS LEO satellite empirical measurement traces.

Preserves 64-bit integer nanosecond timestamps, distinguishes RTT from one-way
uplink/downlink delays, and treats IRTT loss markers (-1 and companion 0s) as
losses/missing rather than zero-millisecond latencies.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MeasurementSample:
    """Individual parsed measurement probe."""

    timestamp_ns: int
    time_s: float
    rtt_ms: float | None
    uplink_ms: float | None
    downlink_ms: float | None
    is_loss: bool
    loss_type: str  # 'none', 'bilateral', 'uplink', 'downlink'


def percentile(ordered: list[float], fraction: float) -> float | None:
    """Linear-interpolated quantile on a pre-sorted non-empty list."""
    if not ordered:
        return None
    pos = (len(ordered) - 1) * fraction
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


class LensLoader:
    """Load and validate LENS IRTT and Ping CSV files."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"LENS trace file not found: {self.path}")

    @staticmethod
    def parse_timestamp_ns(raw_val: str | int | float) -> int:
        """Parse timestamp into integer nanoseconds using magnitude detection."""
        text = str(raw_val).strip()
        if text.isdigit():
            val = int(text)
            if val > 10**17:
                return val
            if val > 10**14:
                return val * 1_000
            if val > 10**11:
                return val * 1_000_000
            return val * 1_000_000_000
        fval = float(text)
        if fval > 10**17:
            return int(fval)
        if fval > 10**14:
            return round(fval * 1_000)
        if fval > 10**11:
            return round(fval * 1_000_000)
        return round(fval * 1_000_000_000)

    def load(self) -> list[MeasurementSample]:
        """Parse the CSV trace into MeasurementSample records."""
        samples: list[MeasurementSample] = []
        with self.path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = [fn.strip().lower() for fn in (reader.fieldnames or [])]
            is_irtt = "uplink" in fieldnames and "downlink" in fieldnames
            start_ns: int | None = None

            for row in reader:
                clean = {k.strip().lower(): v.strip() for k, v in row.items()}
                raw_ts = clean.get("timestamp") or clean.get("time")
                if not raw_ts:
                    continue
                t_ns = self.parse_timestamp_ns(raw_ts)
                if start_ns is None:
                    start_ns = t_ns
                time_s = (t_ns - start_ns) / 1e9

                if is_irtt:
                    raw_rtt = float(clean["rtt"])
                    raw_up = float(clean["uplink"])
                    raw_down = float(clean["downlink"])
                    if (
                        (raw_rtt < 0 and raw_up < 0 and raw_down < 0)
                        or (raw_rtt < 0 and raw_up == 0.0 and raw_down == 0.0)
                        or raw_rtt < 0
                        or (raw_rtt == 0.0 and raw_up == 0.0 and raw_down == 0.0)
                    ):
                        is_loss, loss_type = True, "bilateral"
                    elif raw_up < 0:
                        is_loss, loss_type = True, "uplink"
                    elif raw_down < 0:
                        is_loss, loss_type = True, "downlink"
                    else:
                        is_loss, loss_type = False, "none"

                    samples.append(
                        MeasurementSample(
                            timestamp_ns=t_ns,
                            time_s=time_s,
                            rtt_ms=None if is_loss else raw_rtt,
                            uplink_ms=None if is_loss or raw_up <= 0 else raw_up,
                            downlink_ms=None if is_loss or raw_down <= 0 else raw_down,
                            is_loss=is_loss,
                            loss_type=loss_type,
                        )
                    )
                else:
                    raw_rtt = float(clean["rtt"])
                    is_loss = raw_rtt < 0
                    samples.append(
                        MeasurementSample(
                            timestamp_ns=t_ns,
                            time_s=time_s,
                            rtt_ms=None if is_loss else raw_rtt,
                            uplink_ms=None,
                            downlink_ms=None,
                            is_loss=is_loss,
                            loss_type="bilateral" if is_loss else "none",
                        )
                    )
        return samples


def compute_statistics(samples: list[MeasurementSample]) -> dict[str, Any]:
    """Compute delay quantiles, directional loss rates, jitter, and outage gaps."""
    total = len(samples)
    if total == 0:
        return {"total_probes": 0}

    lost = [s for s in samples if s.is_loss]
    delivered = [s for s in samples if not s.is_loss and s.rtt_ms is not None]
    up_loss = sum(1 for s in lost if s.loss_type in ("uplink", "bilateral"))
    down_loss = sum(1 for s in lost if s.loss_type in ("downlink", "bilateral"))
    bilateral_loss = sum(1 for s in lost if s.loss_type == "bilateral")
    up_only_loss = sum(1 for s in lost if s.loss_type == "uplink")
    down_only_loss = sum(1 for s in lost if s.loss_type == "downlink")

    rtts = sorted(s.rtt_ms for s in delivered if s.rtt_ms is not None)
    rtt_stats: dict[str, Any] = {}
    if rtts:
        mean_rtt = sum(rtts) / len(rtts)
        var = sum((x - mean_rtt) ** 2 for x in rtts) / len(rtts)
        rtt_stats = {
            "count": len(rtts),
            "min_ms": round(rtts[0], 3),
            "p25_ms": round(percentile(rtts, 0.25) or 0.0, 3),
            "median_ms": round(percentile(rtts, 0.50) or 0.0, 3),
            "p75_ms": round(percentile(rtts, 0.75) or 0.0, 3),
            "p95_ms": round(percentile(rtts, 0.95) or 0.0, 3),
            "p99_ms": round(percentile(rtts, 0.99) or 0.0, 3),
            "max_ms": round(rtts[-1], 3),
            "mean_ms": round(mean_rtt, 3),
            "stddev_ms": round(math.sqrt(var), 3),
        }

    ipdv = sorted(
        abs(delivered[i].rtt_ms - delivered[i - 1].rtt_ms)  # type: ignore[operator]
        for i in range(1, len(delivered))
    )
    jitter_stats: dict[str, Any] = {}
    if ipdv:
        jitter_stats = {
            "mean_jitter_ms": round(sum(ipdv) / len(ipdv), 3),
            "median_jitter_ms": round(percentile(ipdv, 0.50) or 0.0, 3),
            "p95_jitter_ms": round(percentile(ipdv, 0.95) or 0.0, 3),
            "p99_jitter_ms": round(percentile(ipdv, 0.99) or 0.0, 3),
        }

    gaps: list[dict[str, Any]] = []
    gap_start: float | None = None
    gap_count = 0
    for idx, sample in enumerate(samples):
        if sample.is_loss:
            if gap_start is None:
                gap_start = sample.time_s
            gap_count += 1
        elif gap_start is not None:
            gaps.append({"duration_s": round(sample.time_s - gap_start, 3), "packets": gap_count})
            gap_start = None
            gap_count = 0
    if gap_start is not None:
        gaps.append({"duration_s": round(samples[-1].time_s - gap_start, 3), "packets": gap_count})

    return {
        "total_probes": total,
        "delivered_probes": len(delivered),
        "lost_probes": len(lost),
        "loss_rate_pct": round((len(lost) / total) * 100.0, 4),
        "uplink_loss_rate_pct": round((up_loss / total) * 100.0, 4),
        "downlink_loss_rate_pct": round((down_loss / total) * 100.0, 4),
        "bilateral_loss_rate_pct": round((bilateral_loss / total) * 100.0, 4),
        "uplink_only_loss_rate_pct": round((up_only_loss / total) * 100.0, 4),
        "downlink_only_loss_rate_pct": round((down_only_loss / total) * 100.0, 4),
        "rtt_ms": rtt_stats,
        "jitter_ms": jitter_stats,
        "outage_events": len(gaps),
        "max_outage_duration_s": max((g["duration_s"] for g in gaps), default=0.0),
    }
