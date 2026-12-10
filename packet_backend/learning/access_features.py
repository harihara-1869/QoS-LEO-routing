"""Shared causal ground-access feature extraction used by AM-DDQN."""
from __future__ import annotations
from collections import defaultdict
import heapq
import math
import numpy as np
from packet_backend.learning.features import GraphFeatureBuilder
from packet_backend.prediction import QueueForecaster, settings
from packet_backend.predictive import path_edges, tree
from packet_backend.qos import CLASSES

COMPACT_ACCESS_FEAT_DIM = 51
ACCESS_FACTOR_BASELINES = np.asarray([[1.0,1.0,0.8,1.0,0.7,0.010],[1.0,1.2,0.9,1.5,1.0,0.015],[1.0,0.8,1.0,0.5,0.8,0.020]],dtype=np.float32)
ACCESS_FACTOR_BOUNDS = np.asarray([[0.5,2.0],[0.25,3.0],[0.1,4.0],[0.25,3.0],[0.1,3.0],[0.0,0.05]],dtype=np.float32)
WIRE_OVERHEAD = {"udp":30,"tcp":60}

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


