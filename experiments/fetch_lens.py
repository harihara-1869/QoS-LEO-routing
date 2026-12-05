"""Acquire and extract a bounded real LENS IRTT measurement subset with provenance.

Downloads or reads a real Starlink IRTT archive published by the LENS project
(University of Victoria, https://github.com/clarkzjw/LENS / https://lens-starlink.jinwei.me/),
verifies the raw archive SHA-256, and converts a bounded contiguous prefix using
the official LENS IRTT loss and unit conventions.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

SOURCE_URL = (
    "https://lens-starlink.jinwei.me/victoria/irtt/2026/01/2026-01-15/"
    "irtt-sttlwax1-10ms-1h-2026-01-15-00-00-00.json.gz"
)
RAW_ARCHIVE_SHA256 = "e5593e829a346d6b95723b65f16af68cb369ade9ae45e17ab796edb7bc64d2b5"

LENS_PROVENANCE = {
    "dataset": "LENS: A LEO Satellite Network Measurement Dataset",
    "authors": "Jinwei Zhao and Jianping Pan (University of Victoria)",
    "publication": "ACM MMSys 2024 (Open-Source Software and Dataset track)",
    "repository_url": "https://github.com/clarkzjw/LENS",
    "archive_url": SOURCE_URL,
    "raw_archive_filename": "irtt-sttlwax1-10ms-1h-2026-01-15-00-00-00.json.gz",
    "raw_archive_sha256": RAW_ARCHIVE_SHA256,
    "station_id": "victoria",
    "station_location": "Victoria, BC, Canada",
    "station_coordinates": [48.4284, -123.3656, 0],
    "dish_generation": "rev3_proto2",
    "service_tier": "Standard",
    "point_of_presence": "Seattle (sttlwax1)",
    "pop_coordinates": [47.6062, -122.3321, 0],
    "date_utc": "2026-01-15",
    "license": "CC BY-SA 4.0 (dataset files), GPL-3.0 (LENS repository code)",
    "trace_type": "IRTT (Isochronous Round Trip Tester)",
    "measurement_kind": "empirical_public_trace",
    "timestamp_units": "nanoseconds (Unix epoch wall clock)",
    "metric_units": "milliseconds (ms)",
    "loss_encoding": (
        "-1 signals packet loss for that metric; companion 0 fields accompany "
        "bilateral or directional losses per clarkzjw/LENS scripts/util.py"
    ),
}


def download_raw_archive(dest: Path, url: str = SOURCE_URL, expected_sha256: str = RAW_ARCHIVE_SHA256) -> Path:
    """Download the raw LENS .json.gz archive if missing and verify its SHA-256."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        # The LENS host rejects the default urllib user agent with HTTP 403.
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request) as response, dest.open("wb") as fh:
            shutil.copyfileobj(response, fh)
    actual = hashlib.sha256(dest.read_bytes()).hexdigest()
    if expected_sha256 and actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {dest}: expected {expected_sha256}, got {actual}")
    return dest


def _round_to_row(item: dict) -> tuple[int, float | int, float | int, float | int]:
    """Convert one LENS IRTT round_trip object to (timestamp_ns, rtt, uplink, downlink)."""
    ts_ns = int(item["timestamps"]["client"]["send"]["wall"])
    lost = item.get("lost", "false")
    if lost == "true":
        rtt_val, up_val, down_val = -1, 0, 0
    elif lost == "true_up":
        rtt_val, up_val, down_val = 0, -1, 0
    elif lost == "true_down":
        rtt_val, up_val, down_val = 0, 0, -1
    else:
        delay = item["delay"]
        rtt_val = round(float(delay["rtt"]) / 1_000_000.0, 6)
        up_val = round(float(delay["send"]) / 1_000_000.0, 6)
        down_val = round(float(delay["receive"]) / 1_000_000.0, 6)
    return ts_ns, rtt_val, up_val, down_val


def _write_csv(rows: list[tuple[int, float | int, float | int, float | int]], output_csv: Path) -> str:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["timestamp", "rtt", "uplink", "downlink"])
        writer.writerows(rows)
    return hashlib.sha256(output_csv.read_bytes()).hexdigest()


def extract_bounded_csv(
    raw_json_gz: Path,
    output_csv: Path,
    *,
    max_samples: int = 60_000,
) -> dict:
    """Convert a contiguous prefix of a real LENS IRTT .json.gz archive to CSV."""
    raw_json_gz = Path(raw_json_gz)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    raw_bytes = raw_json_gz.read_bytes()
    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    with gzip.open(raw_json_gz, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)

    rounds = payload.get("round_trips", [])
    if not rounds:
        raise ValueError(f"No round_trips entries found in {raw_json_gz}")
    selected = rounds[:max_samples]

    rows = [_round_to_row(item) for item in selected]
    csv_sha256 = _write_csv(rows, output_csv)

    params = payload.get("config", {}).get("params", {})
    duration_s = (rows[-1][0] - rows[0][0]) / 1e9

    manifest = {
        **LENS_PROVENANCE,
        "raw_archive_sha256": raw_sha256,
        "filename": output_csv.name,
        "sha256": csv_sha256,
        "filesize_bytes": output_csv.stat().st_size,
        "sample_count": len(rows),
        "source_total_samples": len(rounds),
        "collection_settings": {
            "ip_version": payload.get("config", {}).get("ip_version"),
            "interval_ns": params.get("interval"),
            "payload_length_bytes": params.get("length"),
            "clock": params.get("clock"),
            "stamp_at": params.get("stamp_at"),
        },
        "time_span": {
            "start_timestamp_ns": rows[0][0],
            "end_timestamp_ns": rows[-1][0],
            "duration_s": round(duration_s, 3),
        },
    }
    (output_csv.parent / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def extract_windows(
    raw_json_gz: Path,
    output_dir: Path,
    *,
    window_samples: int = 60_000,
    window_s: float = 600.0,
    max_windows: int = 6,
) -> dict:
    """Split a LENS IRTT archive into contiguous, non-overlapping sample windows.

    The first window (``w0``) matches the bounded calibration subset; ``w1-w5``
    are the untouched held-out windows used by the v1.1.0 benchmark.  Windows
    are split by sample count (60,000 probes, ~600.9 s at the 10 ms IRTT
    interval) so ``w0`` is byte-identical to the checked-in calibration subset.
    """
    raw_json_gz = Path(raw_json_gz)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_bytes = raw_json_gz.read_bytes()
    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    with gzip.open(raw_json_gz, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    rounds = payload.get("round_trips", [])
    if not rounds:
        raise ValueError(f"No round_trips entries found in {raw_json_gz}")

    rows = [_round_to_row(item) for item in rounds]
    if window_samples <= 0:
        raise ValueError("window_samples must be positive")
    manifest: dict = {
        "raw_archive_sha256": raw_sha256,
        "raw_archive_filename": raw_json_gz.name,
        "window_samples": window_samples,
        "nominal_window_s": window_s,
        "max_windows": max_windows,
        "source_total_samples": len(rows),
        "windows": {},
    }
    for index in range(max_windows):
        start_i = index * window_samples
        if start_i >= len(rows):
            break
        window_rows = rows[start_i : start_i + window_samples]
        name = f"w{index}"
        path = output_dir / f"{name}.csv"
        sha = _write_csv(window_rows, path)
        duration = (window_rows[-1][0] - window_rows[0][0]) / 1e9
        manifest["windows"][name] = {
            "filename": path.name,
            "sample_count": len(window_rows),
            "sha256": sha,
            "filesize_bytes": path.stat().st_size,
            "time_span": {
                "start_timestamp_ns": window_rows[0][0],
                "end_timestamp_ns": window_rows[-1][0],
                "duration_s": round(duration, 3),
            },
        }
    (output_dir / "windows.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-archive",
        type=Path,
        default=Path("/tmp/lens-raw/irtt-sttlwax1-10ms-1h-2026-01-15-00-00-00.json.gz"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "data/measurements/lens/victoria_sttlwax1_20260115_10m_irtt.csv",
    )
    parser.add_argument("--max-samples", type=int, default=60_000)
    parser.add_argument(
        "--windows-dir",
        type=Path,
        default=None,
        help="Also extract contiguous 10-minute windows (w0-w5) into this directory.",
    )
    parser.add_argument("--window-s", type=float, default=600.0)
    parser.add_argument("--window-samples", type=int, default=60_000)
    parser.add_argument("--max-windows", type=int, default=6)
    args = parser.parse_args()

    archive = download_raw_archive(args.raw_archive)
    manifest = extract_bounded_csv(archive, args.output, max_samples=args.max_samples)
    print(
        f"Extracted {manifest['sample_count']} real LENS probes "
        f"({manifest['time_span']['duration_s']}s) -> {args.output} "
        f"[sha256={manifest['sha256'][:16]}]"
    )
    if args.windows_dir is not None:
        windows = extract_windows(
            archive,
            args.windows_dir,
            window_samples=args.window_samples,
            window_s=args.window_s,
            max_windows=args.max_windows,
        )
        print(
            f"Extracted {len(windows['windows'])} windows -> {args.windows_dir} "
            f"({', '.join(sorted(windows['windows']))})"
        )
