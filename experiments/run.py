"""Run packet simulation with the compiled ns-3 backend."""

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import time
from pathlib import Path

from packet_backend.build import ROOT, build_engine
from packet_backend.calibration import apply_calibration, load_calibration
from packet_backend.controller import (
    BENCHMARK_POLICIES,
    LEARNED_POLICIES,
    execute,
    policy_name,
    resolve_policy,
    shortest_routes,
)
from packet_backend.results import summarize
from packet_backend.scenario import prepare


def _run(
    scenario,
    output,
    *,
    ns3_python=None,
    policy=shortest_routes,
    timeout_s=120,
    observer=None,
    calibration=None,
    telemetry_v2=False,
    message_source=None,
):
    config = (
        json.loads(Path(scenario).read_text())
        if not isinstance(scenario, dict)
        else scenario
    )
    calibration_meta = None
    if calibration:
        artifact = load_calibration(calibration)
        config = apply_calibration(config, artifact)
        calibration_meta = {
            "id": Path(calibration).stem if Path(calibration).exists() else str(calibration),
            "name": artifact.get("calibration_name"),
            "version": artifact.get("version"),
            "calibration_sha256": artifact.get("calibration_sha256"),
        }
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    from packet_backend.predictive import MODES, PredictivePolicy

    key = policy.partition(":")[0] if isinstance(policy, str) else ""
    learned = key in LEARNED_POLICIES or hasattr(policy, "checkpoint_path")
    legacy_learned = (
        key in ("simpler_rl", "ns_crpo", "learned")
        or key.startswith("ns_crpo")
        or (
            hasattr(policy, "name")
            and any(tag in getattr(policy, "name", "") for tag in ("learned", "simpler_rl", "ns_crpo"))
        )
    )
    telemetry_v2 = telemetry_v2 or learned or message_source is not None
    class_routing = (
        telemetry_v2
        or "prediction" in config
        or key in MODES
        or isinstance(policy, PredictivePolicy)
        or legacy_learned
    )
    plan = prepare(config, output, class_routing=class_routing, telemetry_v2=telemetry_v2)
    policy = resolve_policy(policy, plan, output)
    if isinstance(policy, PredictivePolicy) and policy.config != plan["prediction"]:
        raise ValueError(
            "Custom predictive policy settings must match the scenario prediction configuration"
        )
    binary = build_engine(ns3_python)
    start = time.perf_counter()
    control = execute(binary, plan, output, policy, timeout_s, observer=observer, message_source=message_source)
    if message_source is not None:
        (output / "prepared.json").write_text(json.dumps(plan, indent=2) + "\n")
    elapsed = time.perf_counter() - start
    result = summarize(plan, output, control)
    if plan["qos"]:
        from packet_backend.qos_metrics import summarize_qos

        result["schema_version"] = 3
        result["qos"] = summarize_qos(plan, result)
        result["assumptions"]["queue"] = (
            "Weighted byte DRR; reserved per-class packet limits; non-preemptive; TCP and ACKs are Bulk"
        )
    if plan["class_routing"]:
        from packet_backend.prediction_metrics import summarize_predictions

        result["schema_version"] = 4
        result["prediction"] = summarize_predictions(
            control["observations"], plan["prediction"]
        )
        result["qos"]["fallback_decisions"] = result["prediction"]["fallbacks"]
        result["qos"]["fallback_note"] = (
            "Recorded predictive safeguard fallbacks replace an entire class/destination tree with current-state congestion routing."
            if hasattr(policy, "last_diagnostics")
            else "Conventional policy; no predictive fallback."
        )
    result["routing_policy"] = policy_name(policy)
    with (output / "engine.plan").open() as engine_plan:
        result["engine_protocol"] = engine_plan.readline().split()[0]
    if control["terminal"] is not None:
        result["terminal_flow_telemetry"] = control["terminal"]["flow_telemetry"]
    if getattr(policy, "checkpoint_path", None):
        from packet_backend.checksums import compute_file_hash
        checkpoint = policy.checkpoint_path
        result["checkpoint"] = {
            "path": str(checkpoint),
            "sha256": compute_file_hash(checkpoint),
            "size_bytes": checkpoint.stat().st_size,
            "parameter_count": (
                sum(p.numel() for p in policy.model.parameters())
                if hasattr(policy, "model") else int(policy.weights.size)
            ),
        }
    if calibration_meta is not None:
        result["calibration"] = calibration_meta
        result["assumptions"]["calibration"] = (
            f"{calibration_meta['name']} ({calibration_meta['calibration_sha256'][:12]})"
        )
    # The raw event log already lives in events.tsv; duplicating it here made
    # congested runs tens of megabytes each. Keep it in the returned dict for
    # in-process consumers, but not in the serialized result.
    encoded = (
        json.dumps(
            {key: value for key, value in result.items() if key != "events"},
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    (output / "results.json").write_text(encoded)
    sources = [
        *sorted((ROOT / "experiments").glob("*.py")),
        *sorted((ROOT / "constellation").glob("*.py")),
        *sorted((ROOT / "packet_backend").rglob("*.py")),
        ROOT / "packet_backend/engine.cc",
        *sorted((ROOT / "packet_backend").glob("*.h")),
        ROOT / "requirements/base.txt",
        ROOT / "requirements/ns3.txt",
    ]
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True
        ).stdout
    )
    manifest = {
        "result_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
        "git_revision": revision,
        "working_tree_dirty": dirty,
        "source_sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        },
        "ns3": "3.44.post0",
        "policy": policy_name(policy),
        "dependencies": {
            p: importlib.metadata.version(p)
            for p in ("numpy", "skyfield", "sgp4", "igraph")
        },
        "engine_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "engine_wall_seconds": elapsed,
        "controller_wall_seconds": control["controller_wall_seconds"],
        **({"calibration": calibration_meta} if calibration_meta is not None else {}),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return result


def run(
    scenario,
    output,
    *,
    ns3_python=None,
    policy=shortest_routes,
    timeout_s=120,
    observer=None,
    calibration=None,
    telemetry_v2=False,
    message_source=None,
):
    """Overwrite generated results in output; a failed run never retains stale success files."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name in ("results.json", "manifest.json"):
        (output / name).unlink(missing_ok=True)
    status = output / "status.json"
    status.write_text(json.dumps({"status": "running"}) + "\n")
    try:
        result = _run(
            scenario,
            output,
            ns3_python=ns3_python,
            policy=policy,
            timeout_s=timeout_s,
            observer=observer,
            calibration=calibration,
            telemetry_v2=telemetry_v2,
            message_source=message_source,
        )
    except Exception as exc:
        status.write_text(json.dumps({"status": "failed", "error": str(exc)}) + "\n")
        raise
    status.write_text(json.dumps({"status": "complete"}) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="scenarios/packet_baseline.json")
    parser.add_argument("--output", default="runs/packet-baseline")
    parser.add_argument(
        "--policy",
        choices=BENCHMARK_POLICIES,
        default="propagation",
    )
    parser.add_argument(
        "--ns3-python", help="Python executable in the pinned ns-3 environment"
    )
    parser.add_argument(
        "--calibration",
        help="Optional verified calibration profile ID (under calibrations/) or JSON path",
    )
    parser.add_argument("--checkpoint", type=Path, help="Explicit frozen checkpoint for a learned policy")
    parser.add_argument("--message", nargs=3, metavar=("SOURCE", "DESTINATION", "CLASS"),
                        help="Send one UDP message in the selected scenario")
    args = parser.parse_args()
    if args.checkpoint and args.policy not in LEARNED_POLICIES:
        parser.error("--checkpoint requires a learned policy")
    scenario = args.scenario
    if args.message:
        from packet_backend.scenario import with_message
        scenario = with_message(json.loads(Path(scenario).read_text()), *args.message)
    result = run(
                scenario,
                args.output,
                ns3_python=args.ns3_python,
                policy=f"{args.policy}:{args.checkpoint}" if args.checkpoint else args.policy,
                calibration=args.calibration,
            )
    records = ([
        packet for packet in result["udp_packets"] if packet["flow_id"] == scenario["message_flow_id"]
    ] if args.message else result["flows"])
    print(json.dumps(records, indent=2))

