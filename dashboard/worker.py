"""Owned worker: browser clients never drive the packet clock."""

import csv
import json
import hashlib
import sys
import time
from pathlib import Path

from dashboard.data import (
    Geometry,
    Metrics,
    atomic_json,
    flow_routes,
    metadata,
    read_json,
)
from experiments.run import run


def main(directory):
    directory = Path(directory)
    job = read_json(directory / "job.json")
    config = job["scenario"]
    last_frame = None
    last_frame_time = None
    frame_offsets = []
    events = []
    last_links = None
    plan = geometry = metrics = source = None
    seq = 0
    atomic_json(
        directory / "ui-state.json", dict(status="preparing", time_s=0, sequence=seq)
    )

    seen_requests = set()

    def poll_messages(_observation):
        requests = []
        for path in sorted((directory / "messages").glob("*.json")):
            if path not in seen_requests:
                requests.append(read_json(path))
                seen_requests.add(path)
        return requests

    def observe(obs):
        nonlocal plan, geometry, metrics, source, seq, last_links, last_frame, last_frame_time
        if plan is None:
            plan = read_json(directory / "prepared.json")
            geometry = Geometry(config, directory / "constellation.csv")
            metrics = Metrics(plan["flows"])
            source = (directory / "events.tsv").open()
            header = source.readline().strip().split("\t")
            observe.header = header
        for flow in obs.get("active_flows", []):
            if flow["id"] not in metrics.flows:
                metrics.flows[flow["id"]] = flow
                plan["flows"].append(flow)
        while line := source.readline():
            row = dict(zip(observe.header, next(csv.reader([line], delimiter="\t"))))
            metrics.event(row)
        now = obs["time_s"]
        active = {e["id"] for e in obs["links"]}
        if last_links is not None and last_links != active:
            events.append(
                dict(
                    time_s=now,
                    kind="handover",
                    title="Link state changed",
                    detail=f"{len(last_links - active)} removed · {len(active - last_links)} established",
                )
            )
        last_links = active
        frame = dict(
            time_s=now,
            positions=geometry.positions(now),
            links=obs["links"],
            metrics=metrics.at(now),
            routes=flow_routes(plan, obs),
            queues=obs["queues"],
            forecast=obs.get("prediction", {}).get("decisions", []),
            learned_routing=obs.get("learned_routing"),
        )
        if last_frame is None or now - last_frame_time >= 0.099999:
            encoded = (json.dumps(frame, separators=(",", ":")) + "\n").encode()
            with (directory / "frames.jsonl").open("ab") as file:
                frame_offsets.append([now, file.tell()])
                file.write(encoded)
            last_frame, last_frame_time = frame, now
        seq += 1

        def publish(status):
            atomic_json(
                directory / "ui-state.json",
                dict(
                    status=status,
                    time_s=now,
                    sequence=seq,
                    frame=frame,
                    nodes=metadata(config, plan["nodes"]),
                    events=events[-100:],
                    wall_seconds=time.time() - started,
                ),
            )

        command = read_json(directory / "command.json", {}).get("command")
        if command == "pause":
            publish("paused")
            while read_json(directory / "command.json", {}).get("command") == "pause":
                time.sleep(0.1)
        publish("running")

    started = time.time()
    try:
        checkpoint = job.get("checkpoint")
        policy = f"{job['policy']}:{checkpoint}" if checkpoint else job["policy"]
        result = run(config, directory, policy=policy, observer=observe,
                     message_source=poll_messages if "qos" in config else None)
        message_flows = {f["flow_id"]: f for f in result["flows"]
                         if "message_id" in f or f["flow_id"] == config.get("message_flow_id")}
        messages = []
        for packet in result["udp_packets"]:
            flow = message_flows.get(packet["flow_id"])
            if flow is None:
                continue
            deadline = flow["deadline_s"]
            computed = flow["computed_route_history"]
            before = [r for r in computed if r["time_s"] <= packet["created_s"] + 1e-9]
            changes = [r for r in computed if packet["created_s"] + 1e-9 < r["time_s"] <= packet["ended_s"]]
            messages.append({**packet, "message_id": flow.get("message_id"), "flow_type": flow["flow_type"],
                             "deadline_s": deadline,
                             "deadline_met": (packet["delay_s"] <= deadline + 1e-9
                                              if packet["delay_s"] is not None and deadline is not None else
                                              False if deadline is not None and (
                                                  packet["status"] == "dropped" or
                                                  packet["ended_s"] - packet["created_s"] > deadline
                                              ) else None),
                             "computed_path_at_send": before[-1]["path"] if before else [],
                             "computed_changes": changes})
        processed = {m["message_id"] for m in messages}
        unsent_messages = [{**request, "status": "not_sent"}
                           for path in (directory / "messages").glob("*.json")
                           if (request := read_json(path))["id"] not in processed]
        if source:
            while line := source.readline():
                metrics.event(
                    dict(zip(observe.header, next(csv.reader([line], delimiter="\t"))))
                )
            source.close()
        if plan is not None:
            final = {
                **last_frame,
                "time_s": config["duration_s"],
                "positions": geometry.positions(config["duration_s"]),
                "metrics": metrics.at(config["duration_s"]),
                "messages": messages,
            }
            encoded = (json.dumps(final, separators=(",", ":")) + "\n").encode()
            with (directory / "frames.jsonl").open("ab") as file:
                frame_offsets.append([final["time_s"], file.tell()])
                file.write(encoded)
            last_frame = final
        bundle = dict(
            schema_version=1,
            id=job["id"],
            name=job["name"],
            policy=job["policy"],
            status="completed",
            scenario=config,
            nodes=metadata(config, plan["nodes"]),
            duration_s=config["duration_s"],
            frames=[],
            events=events,
            frame="ECEF",
            units="km",
            scenario_hash=job["scenario_hash"],
            calibration=job.get("calibration"),
            calibration_name=job.get("calibration_name"),
            calibration_sha256=job.get("calibration_sha256"),
            summary=result.get("qos"),
            model_checkpoint=result.get("checkpoint"),
            messages=messages,
            unsent_messages=unsent_messages,
            source=(
                f"Calibrated ns-3 simulation ({job.get('calibration')})"
                if job.get("calibration")
                else "Recorded ns-3 packet simulation"
            ),
            capabilities=dict(
                metrics=True, geometry=True, forecast="prediction" in result
            ),
        )
        manifest = read_json(directory / "manifest.json", {})
        bundle.update(
            result_hash=manifest.get("result_sha256"),
            source_hashes=manifest.get("source_sha256", {}),
        )
        # Keep frame payloads independently addressable. The API can seek into
        # large runs without deserializing the entire replay bundle.
        atomic_json(directory / "replay-index.json", {"schema_version": 1, "file": "frames.jsonl", "frames": frame_offsets})
        bundle["frames"] = []
        bundle["frame_count"] = len(frame_offsets)
        bundle["provenance"] = {
            "scenario_hash": job.get("scenario_hash"),
            "policy": job.get("policy"),
            "checkpoint": job.get("checkpoint"),
            "encoder_version": job.get("encoder_version"),
            "calibration": job.get("calibration"),
            "source_version": job.get("source_version"),
            "manifest_sha256": hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest()
            if (directory / "manifest.json").exists() else None,
        }
        atomic_json(directory / "replay.json", bundle)
        atomic_json(
            directory / "ui-state.json",
            dict(
                status="completed",
                time_s=config["duration_s"],
                sequence=seq + 1,
                frame=last_frame,
                wall_seconds=time.time() - started,
            ),
        )
    except Exception as exc:
        atomic_json(
            directory / "ui-state.json",
            dict(
                status="failed",
                error=str(exc),
                time_s=last_frame["time_s"] if last_frame else 0,
                sequence=seq + 1,
            ),
        )
        raise


if __name__ == "__main__":
    main(sys.argv[1])
