"""Shared split, checkpoint and score definitions for the final study."""
import hashlib
import json
from pathlib import Path

from packet_backend.build import ROOT

MANIFEST = ROOT / "scenarios/v2_splits/manifest.json"
ARTIFACTS = {
    "ns_crpo": ROOT / "runs/v2_final/compact_seed42",
    "linear_q": ROOT / "runs/v2_final/linear_q_seed42",
}
LABELS = {
    "propagation": "Propagation",
    "congestion": "Congestion-aware",
    "qos_current": "Current-state QoS",
    "lifetime": "Link lifetime",
    "queue_forecast": "Queue forecast",
    "predictive": "Joint predictive",
    "linear_q": "Linear Q-learning",
    "ns_crpo": "Compact NS-CRPO",
    "rt_gate_dqn": "NS-CRPO V6 Realtime Gate DQN",
    "direct_control_rl": "Direct-control PPO multipath and scheduler",
}
TARGET = 0.95


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def split_scenarios(manifest, split, expected_count=5):
    entries = read_json(manifest)["splits"][split]
    if len(entries) != expected_count:
        raise ValueError(f"Expected {expected_count} {split} scenarios")
    seen = set()
    for entry in entries:
        file = ROOT / entry["path"]
        scenario = read_json(file)
        canonical = json.dumps(scenario, sort_keys=True).encode()
        if hashlib.sha256(canonical).hexdigest() != entry["sha256"]:
            raise ValueError(f"Manifest scenario hash mismatch: {file}")
        if scenario["seed"] != entry["seed"] or entry["id"] in seen:
            raise ValueError(f"Invalid seed or duplicate ID: {entry}")
        seen.add(entry["id"])
        yield entry, scenario


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def qos_score(ctrl, rt, bulk_kbps, pdr):
    if None in (ctrl, rt, pdr):
        return None
    return (0.4 * ctrl + 0.4 * rt + 0.1 * min(bulk_kbps / 5500, 1.5)
            + 0.1 * pdr - (0.5 if min(ctrl, rt) < 0.85 else 0))


def terminal_counts(flows, duration):
    flows = list(flows.values())
    counts = dict(
        generated=sum(f["udp_generated"] for f in flows),
        delivered=sum(f["udp_delivered"] for f in flows),
        dropped=sum(f["udp_dropped"] for f in flows),
        # For UDP, `tcp_delivered_bytes` is the generic received-byte counter and
        # mirrors `udp_delivered_bytes`; summing both double-counts datagrams.
        # TCP flows have no UDP generator, so their byte-stream counter is used.
        bulk_bytes=sum((f["udp_delivered_bytes"] if f["udp_generated"] else f["tcp_delivered_bytes"])
                       for f in flows if f["class_id"] == 2),
        duration_s=duration,
    )
    for class_id, key in enumerate(("ctrl", "rt")):
        members = [f for f in flows if f["class_id"] == class_id]
        counts[f"{key}_on_time"] = sum(f["on_time"] for f in members)
        counts[f"{key}_violated"] = sum(f["late"] + f["deadline_dropped"] + f["deadline_expired"]
                                        for f in members)
        counts[f"{key}_generated"] = sum(f["udp_generated"] for f in members)
        counts[f"{key}_resolved"] = counts[f"{key}_on_time"] + counts[f"{key}_violated"]
    return counts


def outcome_metrics(counts):
    result = {}
    for key in ("ctrl", "rt"):
        on_time = counts[f"{key}_on_time"]
        resolved = counts[f"{key}_resolved"]
        result[f"{key}_on_time"] = divide(on_time, resolved)
        result[f"{key}_on_time_generated"] = divide(on_time, counts[f"{key}_generated"])
        result[f"{key}_violation"] = divide(counts[f"{key}_violated"], resolved)
    ctrl, rt = result["ctrl_on_time"], result["rt_on_time"]
    result["feasible"] = None if None in (ctrl, rt) else int(min(ctrl, rt) >= TARGET)
    result["udp_pdr"] = divide(counts["delivered"], counts["generated"])
    result["bulk_kbps"] = counts["bulk_bytes"] * 0.008 / counts["duration_s"]
    result["qos_score"] = qos_score(ctrl, rt, result["bulk_kbps"], result["udp_pdr"])
    return result
