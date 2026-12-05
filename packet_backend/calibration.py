"""Load, verify, and apply versioned empirical calibration profiles to scenarios."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any

from packet_backend.build import ROOT

CALIBRATIONS_DIR = ROOT / "calibrations"


def verify_calibration_hash(artifact: dict[str, Any]) -> None:
    """Verify calibration_sha256 matches the serialized payload excluding the hash field."""
    expected = artifact.get("calibration_sha256")
    if not expected:
        raise ValueError("Calibration artifact is missing calibration_sha256")
    payload = {k: v for k, v in artifact.items() if k != "calibration_sha256"}
    actual = hashlib.sha256(
        (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode("utf-8")
    ).hexdigest()
    if actual != expected:
        raise ValueError(f"Calibration checksum mismatch: expected {expected}, got {actual}")


def load_calibration(identifier: str | Path) -> dict[str, Any]:
    """Load and verify a calibration profile by ID (in calibrations/) or file path."""
    candidate = Path(identifier)
    if not candidate.exists():
        candidate = CALIBRATIONS_DIR / f"{identifier}.json"
    if not candidate.exists():
        raise FileNotFoundError(f"Calibration profile not found: {identifier}")
    data = json.loads(candidate.read_text(encoding="utf-8"))
    verify_calibration_hash(data)
    return data


def list_calibrations() -> list[dict[str, Any]]:
    """Return metadata for all valid calibration artifacts under calibrations/."""
    if not CALIBRATIONS_DIR.exists():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(CALIBRATIONS_DIR.glob("*.json")):
        try:
            data = load_calibration(path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        items.append(
            {
                "id": path.stem,
                "name": data.get("calibration_name", path.stem),
                "version": data.get("version", "1.0.0"),
                "calibration_sha256": data["calibration_sha256"],
                "observable_parameters": data.get("observable_parameters", {}),
                "simulation_overrides": data.get("simulation_overrides", {}),
                "validation_passed": bool(data.get("validation_report", {}).get("validation_passed", False)),
                "test_passed": bool(data.get("test_report", {}).get("validation_passed", False)),
                "window_benchmark_passed": bool(
                    data.get("window_benchmarks", {}).get("all_passed", False)
                ),
                "window_benchmark_count": int(
                    data.get("window_benchmarks", {}).get("window_count", 0)
                ),
                "window_benchmark_passed_count": int(
                    data.get("window_benchmarks", {}).get("passed_count", 0)
                ),
                "architectural_limits": data.get("architectural_limits", []),
            }
        )
    return items


def apply_calibration(scenario: dict[str, Any], calibration: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Return a copy of scenario with verified observable calibration overrides applied."""
    artifact = load_calibration(calibration) if isinstance(calibration, (str, Path)) else calibration
    verify_calibration_hash(artifact)
    result = deepcopy(scenario)
    overrides = artifact.get("simulation_overrides", {})
    links_override = overrides.get("links", {})
    if links_override:
        result.setdefault("links", {}).update(links_override)
    return result
