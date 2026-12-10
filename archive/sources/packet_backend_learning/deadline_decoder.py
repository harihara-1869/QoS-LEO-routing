"""Experimental class/destination routing with deadline and directed capacity estimates."""
from collections import defaultdict

from packet_backend.predictive import path_edges, tree
from packet_backend.qos import CLASSES

UDP_WIRE_OVERHEAD = 30
TCP_WIRE_OVERHEAD = 60


class DeadlineResidualDecoder:
    """Choose one loop-free tree per class and destination, using causal telemetry."""

    name = "deadline_residual_v2"

    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = {}
        self.last_time = None
        self.arrivals = {}
        self.generated = {}
        self.flow_rates = {}
        self.last_diagnostics = {}

    def _measure(self, observation):
        now = observation["time_s"]
        dt = now - self.last_time if self.last_time is not None else 0
        self.last_time = now
        queues = {(q["link_id"], q["direction"]): q["classes"] for q in observation["queues"]}
        arrivals = {key: tuple(q[name]["arrived_bytes"] for name in CLASSES) for key, q in queues.items()}
        rates = {
            key: tuple(max(0, new - old) * 8 / dt if dt else 0
                       for old, new in zip(self.arrivals.get(key, values), values))
            for key, values in arrivals.items()
        }
        self.arrivals = arrivals
        generated = {fid: row["udp_generated"] for fid, row in observation["flow_telemetry"].items()}
        active_rates = {}
        for flow in observation["active_flows"]:
            fid = flow["id"]
            overhead = TCP_WIRE_OVERHEAD if flow["protocol"] == "tcp" else UDP_WIRE_OVERHEAD
            if flow["protocol"] == "tcp":
                active_rates[fid] = flow["min_goodput_bps"] or 0
            else:
                delta = generated[fid] - self.generated.get(fid, 0)
                if delta > 0 and dt:
                    measured = delta * (flow["size"] + overhead) * 8 / dt
                    active_rates[fid] = (self.flow_rates.get(fid, measured) + measured) / 2
                else:
                    active_rates[fid] = self.flow_rates.get(fid, 0)
        self.generated, self.flow_rates = generated, active_rates
        return queues, rates

    def __call__(self, observation):
        queues, recent = self._measure(observation)
        hybrid = observation["qos"]["scheduler"] in ("hybrid_edf_drr", "packet_edf_drr")
        quantum = observation["qos"]["quantum_bytes"]
        weights = observation["qos"]["weights"]
        nodes, links = observation["nodes"], observation["links"]
        non_transit = observation["non_transit_nodes"]
        groups = defaultdict(list)
        for flow in observation["active_flows"]:
            groups[flow["class_id"], flow["dst"]].append(flow)
            # TCP acknowledgements keep Bulk forwarding in the reverse direction.
        pairs = {(u, v): (edge, direction) for edge in links
                 for direction, (u, v) in enumerate(((edge["a"], edge["b"]), (edge["b"], edge["a"])))}
        reservations = defaultdict(lambda: [0.0, 0.0, 0.0])
        routes = {}
        diagnostics = []
        for cls, name in enumerate(CLASSES):
            destinations = sorted(observation["destinations"], key=lambda d: (
                min((f["deadline_s"] or float("inf") for f in groups[cls, d]), default=float("inf")),
                -sum(self.flow_rates[f["id"]] for f in groups[cls, d]), d,
            ))
            for dst in destinations:
                demands = groups[cls, dst]
                demand_bps = sum(self.flow_rates[f["id"]] for f in demands)
                wire = max((f["size"] + (TCP_WIRE_OVERHEAD if f["protocol"] == "tcp" else UDP_WIRE_OVERHEAD)
                            for f in demands), default=(158, 830, 1230)[cls])
                estimates, pressure = {}, {}
                for (u, v), (edge, direction) in pairs.items():
                    key = edge["id"], direction
                    q = queues[key]
                    cap = edge["capacity_bps"]
                    prop = edge.get("applied_delay_s", edge["delay_s"])
                    competing = max((data["bytes"] / data["packets"] for label, data in q.items()
                                     if data["packets"] and label != name), default=0)
                    if hybrid:
                        urgent = q["CONTROL"]["bytes"] + q["REALTIME"]["bytes"]
                        bulk = q["BULK"]
                        bulk_packet = bulk["bytes"]/bulk["packets"] if bulk["packets"] else 0
                        guard_fraction = bulk_packet/(3*quantum + bulk_packet)
                        priority_bps = sum(max(recent[key][i], reservations[key][i]) for i in range(cls))
                        priority_backlog = sum(q[c]["bytes"] for c in CLASSES[:cls])
                        if cls == 2:
                            # Backlogged Bulk receives guard service even under urgent saturation.
                            available = max(cap - priority_bps, cap * 1230/(3*quantum + 1230))
                            waiting_bytes = q[name]["bytes"] + min(urgent, 3*quantum)
                        else:
                            available = max(cap * (1-guard_fraction) - priority_bps, cap * .10)
                            waiting_bytes = q[name]["bytes"] + priority_backlog * available/cap
                    else:
                        competing_weights = sum(weights[c] for c in CLASSES if q[c]["bytes"] or c == name)
                        available = cap * weights[name] / competing_weights
                        waiting_bytes = q[name]["bytes"]
                    estimates[u, v] = prop + (wire + competing)*8/cap + waiting_bytes*8/available
                    assigned = sum(reservations[key])
                    pressure[u, v] = max(0.0, (assigned + demand_bps)/cap - .75)
                def build(congestion_weight, switching):
                    return tree(nodes, dst, links, lambda e,d,a,b: (
                        estimates[a,b] + congestion_weight * pressure[a,b]
                        + (switching if self.previous.get((cls,a,dst),b)!=b else 0)
                    ), non_transit)
                def assess(candidate):
                    connected = violations = 0
                    tardiness = delay_sum = load_sum = 0.0
                    allocations = defaultdict(float)
                    decisions = []
                    for f in demands:
                        path = path_edges(candidate, f["src"], dst, pairs)
                        if path is None:
                            continue
                        connected += 1
                        delay = 0.0
                        for edge, direction in path:
                            u, v = (edge["a"], edge["b"]) if direction == 0 else (edge["b"], edge["a"])
                            delay += estimates[u, v]
                            load_sum += pressure[u, v]**2
                            allocations[edge["id"], direction] += self.flow_rates[f["id"]]
                        late = max(0.0, delay - f["deadline_s"]) if f["deadline_s"] else 0.0
                        violations += late > 0
                        tardiness += late
                        delay_sum += delay
                        decisions.append((f["id"], delay, bool(late)))
                    changes = sum(self.previous.get((cls,u,d),v)!=v for (u,d),v in candidate.items())
                    rank = (-connected, violations, tardiness,
                            delay_sum + (0.025 if cls == 2 else 0.012)*load_sum + .00002*changes)
                    return rank, allocations, decisions

                candidates = [build(0, 0)]
                if demands:
                    candidates.extend((build(0, .0005), build(.008, .0005), build(.025, .0005)))
                winner, chosen = min(((r, assess(r)) for r in candidates), key=lambda x: x[1][0])
                _, allocations, decisions = chosen
                for direction, rate in allocations.items():
                    reservations[direction][cls] += rate
                diagnostics.extend({"flow_id": fid, "predicted_delay_s": delay, "predicted_late": late}
                                   for fid, delay, late in decisions)
                routes.update({(cls, u, d): v for (u, d), v in winner.items()})
        self.previous = routes
        self.last_diagnostics = {"deadline_estimates": diagnostics}
        return routes
