"""Shared strict protocol session for ns-3 LEO4/LEO5/LEO6 engine subprocesses."""
from __future__ import annotations

import math
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Thread
from typing import Any, Dict, List

from packet_backend.qos import CLASSES


class EngineProtocolError(RuntimeError):
    """Raised on malformed, non-monotonic, truncated, or timed-out engine protocol data."""


class EngineSession:
    """Context-managed subprocess session with strict LEO6/LEO5/LEO4 parsing."""

    def __init__(self, binary: Path, plan: dict, output_dir: Path, timeout_s: float = 120.0):
        self.binary = Path(binary)
        self.plan = plan
        self.output_dir = Path(output_dir)
        self.timeout_s = float(timeout_s)
        self.telemetry_v2 = bool(plan.get("telemetry_v2", False))

        self.destinations = sorted(
            {f["dst"] for f in plan["flows"]}
            | {f["src"] for f in plan["flows"] if f["protocol"] == "tcp"}
        )
        self.non_transit_nodes = (
            []
            if plan.get("allow_ground_transit", True)
            else [
                i
                for i, n in enumerate(plan["nodes"])
                if n in {gs[0] for gs in plan["source_scenario"].get("ground_stations", [])}
            ]
        )

        self._stderr_file = None
        self._process: subprocess.Popen | None = None
        self._reader_thread: Thread | None = None
        self._inbox: Queue[str | None] = Queue()
        self._snap_idx = 0
        self._last_time_s: float | None = None
        self._prev_flow_counters: dict[int, dict[str, int]] = {}
        self._closed = False

    def __enter__(self) -> "EngineSession":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def start(self) -> None:
        if self._process is not None:
            raise RuntimeError("EngineSession already started")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._inbox = Queue()
        self._snap_idx = 0
        self._last_time_s = None
        self._prev_flow_counters = {}
        self._closed = False

        self._stderr_file = (self.output_dir / "engine.stderr").open("w")
        self._process = subprocess.Popen(
            [str(self.binary), str(self.output_dir / "engine.plan"), str(self.output_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file,
            text=True,
            bufsize=1,
        )
        self._reader_thread = Thread(target=self._stdout_reader, args=(self._process.stdout,), daemon=True)
        self._reader_thread.start()

    def _stdout_reader(self, stream) -> None:
        try:
            for line in stream:
                self._inbox.put(line)
        finally:
            self._inbox.put(None)

    def _read_line(self) -> str:
        try:
            line = self._inbox.get(timeout=self.timeout_s)
        except Empty as exc:
            stderr_tail = self._read_stderr_tail()
            raise TimeoutError(
                f"ns-3 observation timed out after {self.timeout_s}s; stderr={stderr_tail}"
            ) from exc
        if line is None:
            stderr_tail = self._read_stderr_tail()
            raise EngineProtocolError(
                f"ns-3 exited before completing protocol; stderr={stderr_tail}"
            )
        return line.strip()

    def _read_stderr_tail(self, max_chars: int = 1000) -> str:
        p = self.output_dir / "engine.stderr"
        if not p.exists():
            return ""
        try:
            txt = p.read_text(errors="replace")
            return txt[-max_chars:]
        except OSError:
            return ""

    def read_observation(self) -> tuple[str, dict[str, Any] | None]:
        """Read next protocol block.

        Returns:
            ("STATE", obs_dict) for a control decision tick,
            ("TERMINAL", obs_dict) for the final horizon summary (LEO6 only),
            ("DONE", None) when the engine has finished and exited cleanly.
        """
        header = self._read_line().split()
        if len(header) == 1 and header[0] == "DONE":
            self._wait_clean_exit()
            return "DONE", None

        if len(header) != 3 or header[0] not in ("STATE", "TERMINAL"):
            raise EngineProtocolError(f"Unexpected engine header: {header}")

        kind = header[0]
        time_s = float(header[1])
        num_queues = int(header[2])
        if not math.isfinite(time_s) or time_s < 0.0:
            raise EngineProtocolError(f"Non-finite or negative timestamp: {time_s}")
        if num_queues != len(self.plan["links"]) * 2:
            raise EngineProtocolError(
                f"Queue count mismatch: got {num_queues}, expected {len(self.plan['links']) * 2}"
            )

        if kind == "STATE":
            if self._snap_idx >= len(self.plan["snapshots"]):
                raise EngineProtocolError("Received extra STATE beyond prepared snapshots")
            expected_snap = self.plan["snapshots"][self._snap_idx]
            if abs(time_s - expected_snap["time_s"]) > 1e-8:
                raise EngineProtocolError(
                    f"Exact snapshot timestamp mismatch: got {time_s}, expected {expected_snap['time_s']}"
                )
            if self._last_time_s is not None and time_s <= self._last_time_s:
                raise EngineProtocolError(
                    f"Non-monotonic STATE timestamp: {time_s} <= {self._last_time_s}"
                )
            self._snap_idx += 1
        else:
            if not self.telemetry_v2:
                raise EngineProtocolError("Received TERMINAL block in non-LEO6 session")
            if abs(time_s - self.plan["duration_s"]) > 1e-7:
                raise EngineProtocolError(
                    f"TERMINAL timestamp mismatch: got {time_s}, expected {self.plan['duration_s']}"
                )
            expected_snap = self.plan["snapshots"][-1]

        self._last_time_s = time_s

        queues: List[Dict[str, Any]] = []
        for _ in range(num_queues):
            parts = self._read_line().split()
            try:
                row = [int(x) for x in parts]
            except ValueError as exc:
                raise EngineProtocolError(f"Non-integer queue row: {parts}") from exc
            if self.plan["qos"]:
                if len(row) != 19:
                    raise EngineProtocolError(f"Expected 19 QoS queue columns, got {len(row)}")
            else:
                if len(row) != 4:
                    raise EngineProtocolError(f"Expected 4 FIFO queue columns, got {len(row)}")
            link, direction, packets, size = row[:4]
            if not (0 <= link < len(self.plan["links"])) or direction not in (0, 1):
                raise EngineProtocolError(f"Invalid queue link/direction: {link}, {direction}")
            if packets < 0 or size < 0:
                raise EngineProtocolError(f"Negative queue occupancy: {packets}, {size}")
            q_entry: Dict[str, Any] = {
                "link_id": link,
                "direction": direction,
                "packets": packets,
                "bytes": size,
            }
            if self.plan["qos"]:
                q_entry["classes"] = {}
                for i, name in enumerate(CLASSES):
                    cp, cb = row[4 + 2 * i], row[5 + 2 * i]
                    arr, srv, rej = row[10 + 3 * i : 13 + 3 * i]
                    if min(cp, cb, arr, srv, rej) < 0:
                        raise EngineProtocolError(f"Negative class counter in queue row: {row}")
                    q_entry["classes"][name] = {
                        "packets": cp,
                        "bytes": cb,
                        "arrived_bytes": arr,
                        "served_bytes": srv,
                        "rejected_bytes": rej,
                    }
            queues.append(q_entry)

        links_state: dict[int, dict[str, Any]] = {}
        flows_telemetry: dict[int, dict[str, Any]] = {}

        if self.telemetry_v2:
            l_hdr = self._read_line().split()
            if len(l_hdr) != 2 or l_hdr[0] != "LINKS" or int(l_hdr[1]) != len(self.plan["links"]):
                raise EngineProtocolError(f"Invalid LINKS header: {l_hdr}")
            for _ in range(int(l_hdr[1])):
                lp = self._read_line().split()
                if len(lp) != 4:
                    raise EngineProtocolError(f"Invalid LINKS row: {lp}")
                lid, active_i = int(lp[0]), int(lp[1])
                nom_d, app_d = float(lp[2]), float(lp[3])
                if not (math.isfinite(nom_d) and math.isfinite(app_d)):
                    raise EngineProtocolError(f"Non-finite link delay: {lp}")
                links_state[lid] = {
                    "active": bool(active_i),
                    "nominal_delay_s": nom_d,
                    "applied_delay_s": app_d,
                }

            f_hdr = self._read_line().split()
            if len(f_hdr) != 2 or f_hdr[0] != "FLOWS" or int(f_hdr[1]) != len(self.plan["flows"]):
                raise EngineProtocolError(f"Invalid FLOWS header: {f_hdr}")
            for _ in range(int(f_hdr[1])):
                fp = self._read_line().split()
                if len(fp) != 17:
                    raise EngineProtocolError(f"Invalid FLOWS row (expected 17 cols): {fp}")
                vals = [int(x) for x in fp]
                fid = vals[0]
                if any(v < 0 for v in vals[1:]):
                    raise EngineProtocolError(f"Negative flow counter: {vals}")
                rec = {
                    "flow_id": fid,
                    "class_id": vals[1],
                    "active": bool(vals[2]),
                    "udp_generated": vals[3],
                    "udp_delivered": vals[4],
                    "udp_dropped": vals[5],
                    "udp_in_flight": vals[6],
                    "udp_delivered_bytes": vals[7],
                    "on_time": vals[8],
                    "late": vals[9],
                    "deadline_dropped": vals[10],
                    "deadline_expired": vals[11],
                    "overdue_in_flight": vals[12],
                    "pending_not_due": vals[13],
                    "tcp_accepted_bytes": vals[14],
                    "tcp_delivered_bytes": vals[15],
                    "tcp_retransmissions": vals[16],
                }
                if rec["udp_generated"] != rec["udp_delivered"] + rec["udp_dropped"] + rec["udp_in_flight"]:
                    raise EngineProtocolError(f"UDP conservation violated in telemetry: {rec}")
                if rec["udp_in_flight"] != rec["overdue_in_flight"] + rec["pending_not_due"]:
                    raise EngineProtocolError(f"In-flight deadline partition violated: {rec}")
                prev = self._prev_flow_counters.get(fid)
                if prev is not None:
                    for mono_k in (
                        "udp_generated",
                        "udp_delivered",
                        "udp_dropped",
                        "udp_delivered_bytes",
                        "on_time",
                        "late",
                        "deadline_dropped",
                        "deadline_expired",
                        "tcp_accepted_bytes",
                        "tcp_delivered_bytes",
                        "tcp_retransmissions",
                    ):
                        if rec[mono_k] < prev[mono_k]:
                            raise EngineProtocolError(
                                f"Non-monotonic flow counter {mono_k} for flow {fid}: {rec[mono_k]} < {prev[mono_k]}"
                            )
                self._prev_flow_counters[fid] = rec
                flows_telemetry[fid] = rec

        if self._read_line() != "END":
            raise EngineProtocolError("Invalid observation terminator from ns-3 (expected END)")

        # Build active links strictly from exact snapshot (or LINKS block)
        links = []
        for edge in expected_snap["links"]:
            eid = edge["id"]
            link_meta = {**self.plan["links"][eid], "delay_s": edge["delay_s"]}
            if eid in links_state:
                link_meta["applied_delay_s"] = links_state[eid]["applied_delay_s"]
                if kind == "STATE" and not links_state[eid]["active"]:
                    raise EngineProtocolError(f"Snapshot link {eid} reported inactive by engine")
            links.append(link_meta)

        # Causal active flows: do NOT expose future end_time or future rate.
        active_flows = []
        for f in self.plan["flows"]:
            if kind == "STATE" and f["start"] <= time_s < f["end"] and (f["protocol"] == "tcp" or f["rate"] > 0):
                active_flows.append(
                    {
                        "id": f["id"],
                        "src": f["src"],
                        "dst": f["dst"],
                        "class_id": f["class_id"],
                        "flow_type": f["flow_type"],
                        "protocol": f["protocol"],
                        "size": f["size"],
                        "rate_bps": f["rate"],
                        "deadline_s": f["deadline_s"],
                        "min_goodput_bps": f["min_goodput_bps"],
                    }
                )

        observation = {
            "time_s": time_s,
            "nodes": list(self.plan["nodes"]),
            "links": links,
            "queues": queues,
            "destinations": list(self.destinations),
            "qos": self.plan["qos"],
            "mtu_bytes": self.plan["mtu_bytes"],
            "non_transit_nodes": list(self.non_transit_nodes),
            "active_flows": active_flows,
        }
        if self.telemetry_v2:
            observation["flow_telemetry"] = flows_telemetry
            observation["links_state"] = links_state

        return kind, observation

    def inject_messages(self, requests, observation):
        """Extend the current state with newly registered, unsent UDP messages."""
        if not self.telemetry_v2 or not self.plan["class_routing"]:
            raise EngineProtocolError("Runtime messages require LEO6 class routing")
        if self._process is None or self._process.stdin is None:
            raise EngineProtocolError("Cannot inject messages: engine process is not running")
        flows = self.plan["flows"]
        by_name = {name: index for index, name in enumerate(self.plan["nodes"])}
        assigned = []
        for request in requests:
            src, dst = by_name[request["source"]], by_name[request["destination"]]
            class_id = CLASSES.index(request["traffic_class"])
            if src == dst:
                raise ValueError("Message endpoints must be distinct")
            fid = max((flow["id"] for flow in flows), default=0) + 1
            if fid > 2**32 - 1 or len(flows) >= 56000:
                raise ValueError("Simulation has reached its flow limit")
            flow = dict(id=fid, src=src, dst=dst, class_id=class_id, flow_type=CLASSES[class_id],
                        protocol="udp", size=256, deadline_s=(.075, .100, None)[class_id],
                        min_goodput_bps=0, start=observation["time_s"], end=self.plan["duration_s"],
                        rate=2048 / (self.plan["duration_s"] + 1), max_bytes=0,
                        message_id=request["id"])
            flows.append(flow)
            assigned.append(flow)
            observation["active_flows"].append({
                key: flow[key] for key in ("id", "src", "dst", "class_id", "flow_type", "protocol",
                                           "size", "deadline_s", "min_goodput_bps")
            })
            observation["flow_telemetry"][fid] = dict(
                flow_id=fid, class_id=class_id, active=True,
                **dict.fromkeys(("udp_generated", "udp_delivered", "udp_dropped",
                                 "udp_in_flight", "udp_delivered_bytes", "on_time", "late",
                                 "deadline_dropped", "deadline_expired", "overdue_in_flight",
                                 "pending_not_due", "tcp_accepted_bytes", "tcp_delivered_bytes",
                                 "tcp_retransmissions"), 0),
            )
        self.destinations = sorted(set(self.destinations).union(f["dst"] for f in assigned))
        observation["destinations"] = list(self.destinations)
        rows = "".join(f"{f['id']} {f['src']} {f['dst']} {f['class_id']}\n" for f in assigned)
        self._process.stdin.write(f"INJECT {len(assigned)}\n" + rows)
        self._process.stdin.flush()
        return assigned

    def send_routes(self, routes: dict, splits: dict[int, float] | None = None,
                    scheduler_weights: tuple[int, int, int] | None = None) -> None:
        if self._process is None or self._process.stdin is None:
            raise EngineProtocolError("Cannot send routes: engine process is not running")
        rows = [(*key, nxt) for key, nxt in sorted(routes.items())]
        payload = ""
        if splits is not None:
            payload += f"SPLITS {len(splits)}\n" + "".join(f"{fid} {ratio:.9g}\n" for fid, ratio in sorted(splits.items()))
        if scheduler_weights is not None:
            payload += "SCHEDULER 3\n" + " ".join(str(max(1, min(1000, int(w)))) for w in scheduler_weights) + "\n"
        payload += f"ROUTES {len(rows)}\n" + "".join(" ".join(map(str, row)) + "\n" for row in rows)
        self._process.stdin.write(payload)
        self._process.stdin.flush()

    def _wait_clean_exit(self) -> None:
        if self._process is None:
            return
        rc = self._process.wait(timeout=self.timeout_s)
        if rc != 0:
            raise EngineProtocolError(f"ns-3 exited with non-zero code {rc}; stderr={self._read_stderr_tail()}")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._process is not None:
                try:
                    if self._process.stdin and not self._process.stdin.closed:
                        self._process.stdin.close()
                except OSError:
                    pass
                if self._process.poll() is None:
                    self._process.terminate()
                    try:
                        self._process.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        self._process.kill()
                        self._process.wait(timeout=2.0)
                if self._reader_thread is not None and self._reader_thread.is_alive():
                    self._reader_thread.join(timeout=1.0)
                if self._process.stdout is not None:
                    self._process.stdout.close()
        finally:
            if self._stderr_file is not None:
                try:
                    self._stderr_file.close()
                except OSError:
                    pass
                self._stderr_file = None
            self._process = None
            self._reader_thread = None
