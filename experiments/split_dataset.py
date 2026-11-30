"""Chronologically split a LENS CSV trace into calibration, validation, and test sets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.lens_loader import LensLoader, compute_statistics


def split_trace(
    input_csv: Path,
    output_dir: Path,
    ratios: tuple[float, float, float] = (0.60, 0.20, 0.20),
) -> dict[str, Any]:
    """Partition input_csv strictly chronologically without shuffling."""
    if abs(sum(ratios) - 1.0) > 1e-9 or any(r <= 0 for r in ratios):
        raise ValueError("Split ratios must be positive and sum to 1.0")
    input_csv = Path(input_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = LensLoader(input_csv).load()
    total = len(samples)
    if total < 3:
        raise ValueError("Need at least 3 samples to create 3 chronological splits")

    cal_end = int(total * ratios[0])
    val_end = int(total * (ratios[0] + ratios[1]))

    with input_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    header, data_rows = rows[0], rows[1:]
    if len(data_rows) != total:
        raise ValueError("Parsed sample count does not match CSV row count")

    bounds = {
        "calibration": (0, cal_end),
        "validation": (cal_end, val_end),
        "test": (val_end, total),
    }
    manifest: dict[str, Any] = {
        "source_file": input_csv.name,
        "source_sha256": hashlib.sha256(input_csv.read_bytes()).hexdigest(),
        "total_samples": total,
        "split_ratios": {"calibration": ratios[0], "validation": ratios[1], "test": ratios[2]},
        "splits": {},
    }

    for name, (start_i, end_i) in bounds.items():
        out_csv = output_dir / f"{name}.csv"
        with out_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            writer.writerows(data_rows[start_i:end_i])
        sub_samples = samples[start_i:end_i]
        manifest["splits"][name] = {
            "filename": out_csv.name,
            "sample_count": len(sub_samples),
            "sha256": hashlib.sha256(out_csv.read_bytes()).hexdigest(),
            "time_range_s": {
                "start": round(sub_samples[0].time_s, 6),
                "end": round(sub_samples[-1].time_s, 6),
                "duration_s": round(sub_samples[-1].time_s - sub_samples[0].time_s, 3),
            },
            "statistics": compute_statistics(sub_samples),
        }

    (output_dir / "splits.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=REPO_ROOT / "data/measurements/lens/victoria_sttlwax1_20260115_10m_irtt.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data/measurements/lens")
    args = parser.parse_args()

    result = split_trace(args.input, args.output_dir)
    for name, info in result["splits"].items():
        print(
            f"{name:12}: {info['sample_count']} probes, "
            f"{info['time_range_s']['duration_s']}s, "
            f"median={info['statistics']['rtt_ms']['median_ms']}ms, "
            f"p95={info['statistics']['rtt_ms']['p95_ms']}ms, "
            f"loss={info['statistics']['loss_rate_pct']}%"
        )
