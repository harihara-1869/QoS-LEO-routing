"""Causal compact features and loop-free ground-access-aware symbolic routing for NS-CRPO V2."""
from __future__ import annotations

from collections import defaultdict
import heapq
import math
import numpy as np

from packet_backend.learning.graph_encoder import GraphFeatureBuilder
from packet_backend.prediction import QueueForecaster, settings
from packet_backend.predictive import path_edges, tree
from packet_backend.qos import CLASSES

COMPACT_ACCESS_FEAT_DIM = 51
ACCESS_FACTOR_BASELINES = np.asarray([
    [1.0, 1.0, 0.8, 1.0, 0.7, 0.010],
    [1.0, 1.2, 0.9, 1.5, 1.0, 0.015],
    [1.0, 0.8, 1.0, 0.5, 0.8, 0.020],
], dtype=np.float32)
ACCESS_FACTOR_BOUNDS = np.asarray([
    [0.5, 2.0], [0.25, 3.0], [0.1, 4.0], [0.25, 3.0], [0.1, 3.0], [0.0, 0.05]
], dtype=np.float32)
WIRE_OVERHEAD = {"udp": 30, "tcp": 60}


def map_access_latent_to_factors(action: np.ndarray) -> np.ndarray:
    """Map tanh actor outputs into the six V2 path-cost weights per traffic class."""
    u = np.asarray(action, dtype=np.float32).reshape(3, 6)
    lo, hi = ACCESS_FACTOR_BOUNDS[:, 0], ACCESS_FACTOR_BOUNDS[:, 1]
    return np.clip(ACCESS_FACTOR_BASELINES + np.where(u >= 0, u * (hi - ACCESS_FACTOR_BASELINES),
                                                      u * (ACCESS_FACTOR_BASELINES - lo)), lo, hi)


def _edge_metrics(observation: dict, arrival_rates: dict[tuple[int, int], tuple[float, ...]] | None = None):
    queues = {(q["link_id"], q["direction"]): q.get("classes", {}) for q in observation.get("queues", [])}
    links = observation["links"]
    ground = set(observation.get("non_transit_nodes", []))
    qos = observation.get("qos") or {}
    weights = qos.get("weights", {"CONTROL": 4, "REALTIME": 2, "BULK": 1})
    hybrid = qos.get("scheduler") in ("hybrid_edf_drr", "packet_edf_drr")
    directed = {}
    wire_sizes = (158.0, 830.0, 1230.0)
    for edge in links:
        cap = max(float(edge["capacity_bps"]), 1.0)
        for direction, (u, v) in enumerate(((edge["a"], edge["b"]), (edge["b"], edge["a"]))):
            q = queues.get((edge["id"], direction), {})
            backlog = [float(q.get(cls, {}).get("bytes", 0)) for cls in CLASSES]
            rates = list((arrival_rates or {}).get((edge["id"], direction), (0.0, 0.0, 0.0)))
            higher_backlog = [backlog[0], backlog[0] + backlog[1], backlog[0] + backlog[1] + backlog[2]]
            higher_rate = [0.0, rates[0], rates[0] + rates[1]]
            estimates = []
            for c in range(3):
                if hybrid:
                    service = max(cap - higher_rate[c], cap * (0.10 if c else 0.25))
                else:
                    active_weights = sum(weights[CLASSES[i]] for i in range(3) if backlog[i] or i == c)
                    service = cap * weights[CLASSES[c]] / max(active_weights, 1)
                wait = higher_backlog[c] * 8 / max(service, 1.0)
                serialization = wire_sizes[c] * 8 / cap
                estimates.append(wait + serialization)
            directed[u, v] = {
                "edge": edge, "direction": direction, "queue_delay": estimates,
                "backlog": backlog, "arrival": rates, "capacity": cap,
                "residual": [max(0.0, cap - sum(rates[:c])) for c in range(3)],
                "ground": u in ground or v in ground,
                "uplink": u in ground, "downlink": v in ground,
                "propagation": float(edge.get("applied_delay_s", edge.get("delay_s", 0.0))),
            }
    return directed


def _shortest_path_delay(nodes, directed, source, destination, non_transit, traffic_class=0):
    adjacency = defaultdict(list)
    for (u, v), data in directed.items():
        adjacency[u].append((v, data))
    best = {source: 0.0}
    queue = [(0.0, source)]
    while queue:
        cost, u = heapq.heappop(queue)
        if cost != best[u]:
            continue
        if u == destination:
            return cost
        if u != source and u in non_transit:
            continue
        for v, data in adjacency[u]:
            c = cost + data["propagation"] + data["queue_delay"][traffic_class]
            if c < best.get(v, math.inf):
                best[v] = c
                heapq.heappush(queue, (c, v))
    return math.inf


class GroundAccessFeatureBuilder:
    """Append causal access-link, class backlog/capacity and urgent deadline slack features."""

    def __init__(self, base_builder: GraphFeatureBuilder | None = None):
        self.base = base_builder or GraphFeatureBuilder()
        self.reset()

    def reset(self):
        self.base.reset()
        self.prev_time = None
        self.prev_arrived = {}
        self.cached_time = None
        self.cached = None

    def commit_routes(self, routes):
        self.base.commit_routes(routes)

    def build(self, observation: dict, forecast_bundle: dict | None = None):
        now = float(observation["time_s"])
        if self.cached_time is not None and abs(now - self.cached_time) < 1e-12:
            return self.cached
        dt = now - self.prev_time if self.prev_time is not None and now > self.prev_time else 0.0
        raw_queues = {(q["link_id"], q["direction"]): q.get("classes", {}) for q in observation.get("queues", [])}
        arrived = {key: tuple(float(row.get(cls, {}).get("arrived_bytes", 0)) for cls in CLASSES)
                   for key, row in raw_queues.items()}
        rates = {key: tuple(max(0.0, n-o) * 8 / dt if dt > 0 else 0.0
                            for n, o in zip(values, self.prev_arrived.get(key, values)))
                 for key, values in arrived.items()}
        directed = _edge_metrics(observation, rates)
        ground_rows = [d for d in directed.values() if d["ground"]]
        access_q = []
        for c, deadline in ((0, .075), (1, .100), (2, .5)):
            for side in ("uplink", "downlink"):
                values = [d["queue_delay"][c] / deadline for d in ground_rows if d[side]]
                access_q.append(min(float(np.mean(values)) if values else 0.0, 4.0))
        backlog_features = [min(sum(d["backlog"][c] for d in ground_rows) / 1_000_000.0, 4.0) for c in range(3)]
        residual_features = []
        competition_features = []
        for c in range(3):
            ratios = [d["residual"][c] / d["capacity"] for d in ground_rows if d["capacity"]]
            comp = [sum(rate for j, rate in enumerate(d["arrival"]) if j != c) / d["capacity"]
                    for d in ground_rows if d["capacity"]]
            residual_features.append(float(np.mean(ratios)) if ratios else 0.0)
            competition_features.append(min(float(np.mean(comp)) if comp else 0.0, 4.0))
        non_transit = set(observation.get("non_transit_nodes", []))
        slack_values = {0: [], 1: []}
        for flow in observation.get("active_flows", []):
            c = int(flow["class_id"])
            deadline = flow.get("deadline_s")
            if c not in slack_values or not deadline:
                continue
            delay = _shortest_path_delay(observation["nodes"], directed, flow["src"], flow["dst"],
                                         non_transit, traffic_class=c)
            slack_values[c].append(max(-4.0, min(4.0, (deadline - delay) / deadline)))
        slacks = []
        for c in (0, 1):
            vals = slack_values[c]
            slacks.extend((min(vals) if vals else 1.0, float(np.mean(vals)) if vals else 1.0))
        base_data = self.base.build(observation, forecast_bundle)
        vector = np.concatenate([base_data["compact_vec"], np.asarray(access_q + backlog_features + residual_features +
                                   competition_features + slacks, dtype=np.float32)])
        if vector.shape != (COMPACT_ACCESS_FEAT_DIM,) or not np.isfinite(vector).all():
            raise ValueError(f"Invalid Compact Access state shape/values: {vector.shape}")
        self.prev_time, self.prev_arrived = now, arrived
        self.cached_time, self.cached = now, vector
        return vector


class GroundAccessRoutingDecoder:
    """Causal, residual-capacity-aware, deadline-first forwarding trees with gateway balancing."""

    name = "ground_access_v2"

    def __init__(self):
        self.previous_routes = {}
        self.last_diagnostics = {}
        self._prev_time = None
        self._prev_arrivals = {}
        self._rates = {}
        self._last_generated = {}
        self._last_flow_time = None
        self._flow_rates = {}
        # Use the established causal queue model as a calibrated path candidate.
        self._qos_current = QueueForecaster(settings())

    def reset(self):
        self.previous_routes.clear()
        self.last_diagnostics = {}
        self._prev_time = None
        self._prev_arrivals.clear()
        self._rates.clear()
        self._last_generated = {}
        self._last_flow_time = None
        self._flow_rates = {}
        self._qos_current = QueueForecaster(settings())

    def commit_routes(self, routes):
        self.previous_routes = dict(routes)

    def _observe(self, obs):
        now = float(obs["time_s"])
        dt = now - self._prev_time if self._prev_time is not None and now > self._prev_time else 0.0
        arrived = {}
        rates = {}
        for q in obs.get("queues", []):
            key = (q["link_id"], q["direction"])
            row = q.get("classes", {})
            values = tuple(float(row.get(c, {}).get("arrived_bytes", 0)) for c in CLASSES)
            arrived[key] = values
            rates[key] = tuple(max(0.0, n-o) * 8 / dt if dt else self._rates.get(key, (0, 0, 0))[i]
                               for i, (n, o) in enumerate(zip(values, self._prev_arrivals.get(key, values))))
        self._prev_time, self._prev_arrivals, self._rates = now, arrived, rates
        return _edge_metrics(obs, rates)

    def decode(self, observation: dict, factors: np.ndarray | None = None):
        factors = ACCESS_FACTOR_BASELINES if factors is None else np.asarray(factors, dtype=np.float32).reshape(3, 6)
        nodes, links = observation["nodes"], observation["links"]
        non_transit = set(observation.get("non_transit_nodes", []))
        directed = self._observe(observation)
        reference_queue_rows = {(q["link_id"], q["direction"]): q for q in self._qos_current.predict(observation)}
        flows = observation.get("active_flows", [])
        rates_by_flow = {}
        telemetry = observation.get("flow_telemetry", {})
        for f in flows:
            fid = f["id"]
            counter = telemetry.get(fid, {}).get("udp_generated", 0)
            prior = getattr(self, "_last_generated", {}).get(fid, counter)
            prior_time = observation["time_s"] if self._last_flow_time is None else self._last_flow_time
            dt = max(float(observation["time_s"]) - prior_time, 1e-9)
            if f.get("protocol") == "tcp":
                r = float(f.get("min_goodput_bps") or 0)
            else:
                measured = max(0, counter-prior) * (float(f.get("size", 1000)) + WIRE_OVERHEAD["udp"]) * 8 / dt
                r = 0.5 * (self._flow_rates.get(fid, measured) + measured) if measured else self._flow_rates.get(fid, 0.0)
            rates_by_flow[fid] = r
        self._last_generated = {f["id"]: telemetry.get(f["id"], {}).get("udp_generated", 0) for f in flows}
        self._last_flow_time = float(observation["time_s"])
        groups = defaultdict(list)
        for f in flows:
            groups[int(f["class_id"]), int(f["dst"])].append(f)
        arrivals_total = {edge: sum(d["arrival"]) for edge, d in directed.items()}
        reservations = defaultdict(float)
        routes, diagnostics = {}, []
        for cls in range(3):
            cname = CLASSES[cls]
            prop_w, queue_w, capacity_w, urgency_w, competition_w, switch_w = map(float, factors[cls])
            destinations = sorted(observation["destinations"], key=lambda dst: (
                min((f.get("deadline_s") or math.inf for f in groups[cls, dst]), default=math.inf),
                -sum(rates_by_flow[f["id"]] for f in groups[cls, dst]), dst))
            for dst in destinations:
                demands = groups[cls, dst]
                demand_rate = sum(rates_by_flow[f["id"]] for f in demands)
                estimates, edge_pressure = {}, {}
                for (u, v), data in directed.items():
                    cap = data["capacity"]
                    qdelay = data["queue_delay"][cls]
                    residual = max(data["residual"][cls] - reservations[u, v], cap * .02)
                    projected_load = max(arrivals_total[u, v], demand_rate) + reservations[u, v]
                    pressure = projected_load / max(residual, 1.0)
                    if observation["qos"].get("scheduler") == "hybrid_edf_drr":
                        higher = sum(data["arrival"][:cls])
                        lower = sum(data["arrival"][cls+1:])
                        competition = (higher + .10*lower) / cap
                    else:
                        competition = sum(data["arrival"][i] for i in range(3) if i != cls) / cap
                    # Ground access is priced in each direction, so source and destination gateway queues matter separately.
                    access_weight = 1.35 if data["ground"] else 1.0
                    estimates[u, v] = (prop_w * data["propagation"] + queue_w * access_weight * qdelay
                                        + capacity_w * max(0.0, pressure - .65) * .004
                                        + competition_w * competition * .003)
                    edge_pressure[u, v] = pressure

                active_sources = {flow["src"] for flow in demands}

                flow_size = max((float(f.get("size", (158, 830, 1230)[cls])) for f in demands),
                                default=(158, 830, 1230)[cls])
                wire = flow_size + (60.0 if any(f.get("protocol") == "tcp" for f in demands) else 30.0)

                def qos_current_cost(edge, direction, a, b):
                    q = reference_queue_rows.get((edge["id"], direction), {}).get("classes", {}).get(cname, {})
                    observed = next((row for row in observation.get("queues", [])
                                     if row["link_id"] == edge["id"] and row["direction"] == direction), None)
                    current = (observed or {}).get("classes", {}).get(cname, {})
                    bytes_wait = (float(q.get("predicted_bytes", current.get("bytes", 0)))
                                  if reference_queue_rows.get((edge["id"], direction), {}).get("warmup") is False
                                  else float(current.get("bytes", 0)))
                    service = max(float(q.get("nominal_share_bytes_s", 0)),
                                  float(q.get("expected_service_bytes_s", 0)), 1.0)
                    blocking = max((float(v.get("bytes", 0)) / max(float(v.get("packets", 1)), 1.0)
                                    for name, v in (observed or {}).get("classes", {}).items()
                                    if name != cname and float(v.get("packets", 0)) > 0), default=0.0)
                    return (max(float(edge.get("delay_s", 0.0)), float(edge.get("applied_delay_s", 0.0)))
                            + bytes_wait / service + (wire + blocking) * 8
                            / max(float(edge["capacity_bps"]), 1.0))

                calibrated_candidate = tree(nodes, dst, links, qos_current_cost, non_transit)

                def make_tree(congestion_scale, queue_scale, switch_scale):
                    def edge_cost(edge, direction, a, b):
                        info = directed[a, b]
                        old_hop = self.previous_routes.get((cls, a, dst))
                        switch_penalty = (switch_scale * switch_w
                                          if a in active_sources and old_hop is not None and old_hop != b else 0.0)
                        return (estimates[a, b]
                                + congestion_scale * max(0.0, edge_pressure[a, b] - .65) * .002
                                + (queue_scale-1.0) * info["queue_delay"][cls]
                                * (1.35 if info["ground"] else 1.0)
                                + switch_penalty)
                    return tree(nodes, dst, links, lambda e, direction, a, b: (
                        edge_cost(e, direction, a, b)), non_transit)

                candidates = [calibrated_candidate, make_tree(0.0, 1.0, 0.0), make_tree(.5, 1.10, .5),
                              make_tree(1.25, 1.25, .5), make_tree(2.0, 1.5, 1.0)]
                scored = []
                for candidate in candidates:
                    connected, violations, tardiness, normalized_tardiness = 0, 0, 0.0, 0.0
                    delay_sum, pressure_sum, changes = 0.0, 0.0, 0
                    allocation = defaultdict(float)
                    decisions = []
                    for flow in demands:
                        path = path_edges(candidate, flow["src"], dst,
                                          {(u, v): (d["edge"], d["direction"]) for (u, v), d in directed.items()})
                        if path is None:
                            continue
                        connected += 1
                        delay, pressure_acc = 0.0, 0.0
                        for edge, direction in path:
                            u, v = (edge["a"], edge["b"]) if direction == 0 else (edge["b"], edge["a"])
                            data = directed[u, v]
                            delay += data["propagation"] + data["queue_delay"][cls]
                            pressure_acc += max(0.0, edge_pressure[u, v] - .65)
                            allocation[u, v] += rates_by_flow[flow["id"]]
                        deadline = flow.get("deadline_s")
                        slack = deadline - delay if deadline else math.inf
                        if slack < 0:
                            violations += 1
                            tardiness += -slack
                            normalized_tardiness += (-slack / max(deadline, 1e-6)) * max(rates_by_flow[flow["id"]], 1.0)
                        delay_sum += delay
                        pressure_sum += pressure_acc
                        decisions.append({"flow_id": flow["id"], "predicted_delay_s": delay,
                                          "deadline_slack_s": slack, "predicted_violation": slack < 0})
                    changes = 0
                    for flow in demands:
                        node, seen = flow["src"], set()
                        while node != dst and node not in seen:
                            seen.add(node)
                            new_hop = candidate.get((node, dst))
                            old_hop = self.previous_routes.get((cls, node, dst))
                            if old_hop is not None and old_hop != new_hop:
                                changes += 1
                            if new_hop is None:
                                break
                            node = new_hop
                    # Deadline feasibility dominates; among infeasible trees minimize packet-weighted normalized tardiness.
                    score = (-connected, violations, urgency_w * normalized_tardiness,
                             delay_sum + capacity_w * pressure_sum * .0005 + switch_w * changes)
                    scored.append((score, candidate, allocation, decisions))
                _, winner, allocation, decisions = min(scored, key=lambda row: row[0])
                for direction, rate in allocation.items():
                    reservations[direction] += rate
                diagnostics.extend(decisions)
                routes.update({(cls, src, dest): nxt for (src, dest), nxt in winner.items()})
        self.previous_routes = dict(routes)
        self._flow_rates = dict(rates_by_flow)
        self.last_diagnostics = {"flows": diagnostics, "ground_access_edges": sum(d["ground"] for d in directed.values()),
                                 "reserved_directed_demand_bps": dict(reservations)}
        return routes

    def __call__(self, observation):
        return self.decode(observation)


def build_compact_access_state(observation: dict, base_builder: GraphFeatureBuilder, access_builder: GroundAccessFeatureBuilder,
                               forecast_bundle: dict | None = None):
    base_data = base_builder.build(observation, forecast_bundle)
    state = access_builder.build(observation, forecast_bundle)
    return {**base_data, "compact_access_vec": state}
