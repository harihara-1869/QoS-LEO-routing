"""Direct flow-level routing and resource-allocation actions for the ns-3 engine.

The actor controls how UDP flows are distributed over two loop-free physical
paths and sets per-interval DRR quanta. It never selects a routing expert.
"""
from __future__ import annotations

import heapq
import math
import numpy as np

from packet_backend.controller import congestion_routes
from packet_backend.predictive import tree


class DirectControlDecoder:
    ACTION_DIM = 9  # access-cost bias, path-0 share, weighted-slack service logits

    def __init__(self, dynamic_scheduler: bool = True, scheduler_residual: bool = False,
                 path_share_logits: bool = False, qos_current_primary: bool = False):
        self.dynamic_scheduler = dynamic_scheduler
        # New policies learn bounded changes around the simulator's measured
        # 4:2:1 service baseline. Legacy checkpoints retain their original map.
        self.scheduler_residual = bool(scheduler_residual)
        self.path_share_logits = bool(path_share_logits)
        self.qos_current_primary = bool(qos_current_primary)
        self.base_policy = None
        self.flow_splits: dict[int, float] = {}
        self.scheduler_weights = (4, 2, 1)
        self.last_routes = {}
        self.base_policy = None
        self.last_diagnostics = {}
        from packet_backend.learning.ground_access_v2 import GroundAccessRoutingDecoder
        self.access_router = GroundAccessRoutingDecoder()
        self.flow_rates = {}
        self.last_generated = {}
        self.last_flow_time = None
        self.reset()

    def reset(self):
        self.flow_splits = {}
        self.scheduler_weights = (4, 2, 1)
        self.last_routes = {}
        self.last_diagnostics = {}
        self.access_router.reset()
        self.flow_rates = {}
        self.last_generated = {}
        self.last_flow_time = None
        if self.base_policy is not None:
            self.base_policy.reset()

    @staticmethod
    def _path(obs, src, dst, excluded_link=None, *, cls=1, access_scale=1.0, demand_bps=0.0):
        ground = set(obs.get("non_transit_nodes", []))
        adj = [[] for _ in obs["nodes"]]
        queues = {(q["link_id"], q["direction"]): q for q in obs["queues"]}
        names = ("CONTROL", "REALTIME", "BULK")
        qos_weights = obs.get("qos", {}).get("weights", {"CONTROL": 4, "REALTIME": 2, "BULK": 1})
        for edge in obs["links"]:
            if edge["id"] == excluded_link:
                continue
            cap = max(float(edge["capacity_bps"]), 1.0)
            for direction, (a, b) in enumerate(((edge["a"], edge["b"]), (edge["b"], edge["a"]))):
                if b in ground and b != dst:
                    continue
                row = queues.get((edge["id"], direction), {})
                class_rows = row.get("classes", {})
                own = float(class_rows.get(names[cls], {}).get("bytes", 0))
                higher = sum(float(class_rows.get(names[i], {}).get("bytes", 0)) for i in range(cls))
                active_weight = sum(float(qos_weights[names[i]]) for i in range(3)
                                    if float(class_rows.get(names[i], {}).get("packets", 0)) > 0 or i == cls)
                service = cap if cls == 0 and obs.get("qos", {}).get("scheduler") in ("hybrid_edf_drr", "packet_edf_drr") \
                    else cap*float(qos_weights[names[cls]])/max(active_weight, 1.0)
                queue_delay = (own + higher)*8/max(service, 1.0)
                ground_scale = access_scale if a in ground or b in ground else 1.0
                capacity_pressure = max(0.0, demand_bps/cap-.65)*.004
                cost = (float(edge.get("applied_delay_s", edge["delay_s"]))
                        + queue_delay*ground_scale + capacity_pressure)
                adj[a].append((b, cost, edge["id"]))
        dist, parent = {src: 0.0}, {}
        todo = [(0.0, src)]
        while todo:
            d, u = heapq.heappop(todo)
            if d != dist[u]:
                continue
            if u == dst:
                break
            for v, w, edge_id in sorted(adj[u]):
                nd = d+w
                if nd < dist.get(v, math.inf):
                    dist[v], parent[v] = nd, (u, edge_id)
                    heapq.heappush(todo, (nd, v))
        if dst not in dist:
            return None
        path, edges, cur = [dst], [], dst
        while cur != src:
            prev, edge_id = parent[cur]
            edges.append(edge_id)
            path.append(prev)
            cur = prev
        return list(reversed(path)), list(reversed(edges)), dist[dst]

    @staticmethod
    def split_probabilities(logits, *, sigmoid: bool = False):
        values = np.asarray(logits, dtype=np.float32)
        if sigmoid:
            return 1.0/(1.0+np.exp(-np.clip(values, -20.0, 20.0)))
        return np.clip((np.clip(values, -1, 1)+1.0)/2.0, 0.0, 1.0)

    @staticmethod
    def _tree_path(routes, cls, src, dst):
        path, seen, node = [src], set(), src
        while node != dst:
            if node in seen or (cls, node, dst) not in routes:
                return None
            seen.add(node)
            node = routes[cls, node, dst]
            path.append(node)
        return path

    def decode(self, obs, action):
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        if a.size not in (6, self.ACTION_DIM):
            raise ValueError(f"direct-control action must have 6 legacy or {self.ACTION_DIM} outputs")
        legacy = a.size == 6
        if legacy:
            # Preserve reproducibility for the initial six-output direct-split
            # diagnostic checkpoint, which was trained against QoS Current.
            if self.base_policy is None:
                from packet_backend.predictive import PredictivePolicy
                from packet_backend.prediction import settings
                self.base_policy = PredictivePolicy("qos_current", settings(obs.get("prediction", {})))
            routes = self.base_policy(obs)
            a = np.concatenate([np.zeros(3, dtype=np.float32), a])
        else:
            if self.qos_current_primary:
                if self.base_policy is None:
                    from packet_backend.predictive import PredictivePolicy
                    from packet_backend.prediction import settings
                    self.base_policy = PredictivePolicy("qos_current", settings(obs.get("prediction", {})))
                routes = self.base_policy(obs)
            else:
                routes = self._learned_access_routes(obs, a[:3])
        access_bias, split_logits, scheduler_logits = a[:3], a[3:6], a[6:9]
        if self.path_share_logits:
            # A smooth one-to-one latent-to-share transform avoids the hard
            # saturation that froze Control/Bulk shares in the diagnostic run.
            probs = self.split_probabilities(split_logits, sigmoid=True)
        else:
            probs = self.split_probabilities(split_logits)
        self.flow_splits = {}
        active = {f["id"]: f for f in obs.get("active_flows", []) if f.get("protocol") == "udp"}
        for fid, flow in active.items():
            src, dst = flow["src"], flow["dst"]
            cls = int(flow["class_id"])
            access_scale = float(np.exp(1.2*np.clip(access_bias[cls], -1, 1))) if not legacy else 1.0
            flow_demand = self.flow_rates.get(int(fid), float(flow.get("min_goodput_bps") or 0.0))
            primary = self._tree_path(routes, flow["class_id"], src, dst)
            edge_lookup = {frozenset((e["a"], e["b"])): e["id"] for e in obs["links"]}
            if primary is not None:
                first = (primary, [edge_lookup[frozenset((u,v))] for u,v in zip(primary[:-1],primary[1:])], 0.0)
            else:
                first = self._path(obs, src, dst, cls=cls, access_scale=access_scale, demand_bps=flow_demand)
            if first is None:
                continue
            p0, edge0, _ = first
            if src in set(obs.get("non_transit_nodes", [])):
                bottleneck = edge0[0] if edge0 else None
            elif dst in set(obs.get("non_transit_nodes", [])):
                bottleneck = edge0[-1] if edge0 else None
            else:
                qbytes = {(q["link_id"], q["direction"]): q.get("bytes", 0) for q in obs["queues"]}
                edge_by_id = {e["id"]: e for e in obs["links"]}
                def pressure(eid):
                    e = edge_by_id[eid]
                    return float(e["delay_s"]) + max(qbytes.get((eid,d),0)*8/max(e["capacity_bps"],1)
                                                      for d in (0,1))
                bottleneck = max(edge0, key=pressure, default=None)
            second = (self._path(obs, src, dst, bottleneck, cls=cls, access_scale=access_scale,
                                 demand_bps=flow_demand) if bottleneck is not None else None)
            p1 = second[0] if second is not None else p0
            self.flow_splits[fid] = float(probs[flow["class_id"]]) if p1 != p0 else 1.0
            code0, code1 = 3 + 2*int(fid), 4 + 2*int(fid)
            for (c, u, d), v in list(routes.items()):
                if c == flow["class_id"] and d == dst:
                    routes[code0, u, d] = v
            if second is not None and p1 != p0:
                from packet_backend.predictive import tree as dijkstra_tree
                qbytes = {(q["link_id"], q["direction"]): q.get("bytes", 0) for q in obs["queues"]}
                def alt_cost(edge, direction, u, v):
                    if edge["id"] == bottleneck:
                        return None
                    return float(edge.get("applied_delay_s", edge["delay_s"])) + qbytes.get((edge["id"], direction), 0)*8/max(edge["capacity_bps"], 1)
                alt_tree = dijkstra_tree(obs["nodes"], dst, obs["links"], alt_cost,
                                         obs.get("non_transit_nodes", ()))
                for (u, d), v in alt_tree.items():
                    if d == dst:
                        routes[code1, u, d] = v
            else:
                for (c, u, d), v in list(routes.items()):
                    if c == flow["class_id"] and d == dst:
                        routes[code1, u, d] = v

        # The six-output diagnostic checkpoint has no learned scheduler logits;
        # its final three outputs retain the earlier scheduler interpretation.
        scheduler_logits = a[6:9]
        if self.dynamic_scheduler:
            if self.scheduler_residual:
                base = np.asarray((4.0, 2.0, 1.0), dtype=np.float32)
                weights = np.maximum(1.0, np.rint(base*np.exp(.30*np.tanh(scheduler_logits))))
            else:
                weights = np.maximum(1.0, np.rint(4.0*np.exp(1.5*np.clip(scheduler_logits, -1, 1))))
            self.scheduler_weights = tuple(int(v) for v in weights)
        else:
            self.scheduler_weights = None
        self.last_routes = routes
        self.last_diagnostics = {"action": a.tolist(), "flow_splits": dict(self.flow_splits),
                                 "access_bias": access_bias.tolist(),
                                 "scheduler_weights": list(self.scheduler_weights or ())}
        return routes

    def _learned_access_routes(self, obs, access_bias):
        # Directly price each class's ground attachment using observed queueing,
        # class demand, residual service and competing-class arrivals. The actor
        # controls the access-cost multiplier; reverse-Dijkstra keeps every
        # destination tree loop-free and ground stations non-transit.
        directed = self.access_router._observe(obs)
        links = obs["links"]
        ground = set(obs.get("non_transit_nodes", []))
        now = float(obs["time_s"])
        dt = max(now - self.last_flow_time, 1e-9) if self.last_flow_time is not None else 0.0
        telemetry = obs.get("flow_telemetry", {})
        demand_by_class_destination = {}
        for flow in obs.get("active_flows", []):
            fid = int(flow["id"])
            if flow.get("protocol") == "tcp":
                rate = float(flow.get("min_goodput_bps") or 0.0)
            else:
                counter = int(telemetry.get(fid, {}).get("udp_generated", 0))
                prior = self.last_generated.get(fid, counter)
                measured = max(0, counter-prior) * (float(flow.get("size", 1000))+30.0) * 8.0 / dt if dt else 0.0
                rate = .5*(self.flow_rates.get(fid, measured)+measured) if measured else self.flow_rates.get(fid, 0.0)
                self.last_generated[fid] = counter
            self.flow_rates[fid] = rate
            key = int(flow["class_id"]), int(flow["dst"])
            demand_by_class_destination[key] = demand_by_class_destination.get(key, 0.0) + rate
        self.last_flow_time = now
        routes = {}
        reserved = {}
        for cls in range(3):
            cname = ("CONTROL", "REALTIME", "BULK")[cls]
            access_scale = float(np.exp(1.2*np.clip(access_bias[cls], -1, 1)))
            destinations = sorted({int(f["dst"]) for f in obs.get("active_flows", [])
                                   if int(f["class_id"]) == cls})
            for dst in destinations:
                demand = demand_by_class_destination.get((cls, dst), 0.0)
                def edge_cost(edge, direction, u, v):
                    info = directed[u, v]
                    residual = max(info["residual"][cls] - reserved.get((u, v), 0.0),
                                   info["capacity"]*.02)
                    pressure = (sum(info["arrival"]) + demand) / residual
                    higher = sum(info["arrival"][:cls])
                    lower = sum(info["arrival"][cls+1:])
                    competition = (higher + .1*lower) / info["capacity"]
                    access_q = info["queue_delay"][cls] * (access_scale if info["ground"] else 1.0)
                    residual_penalty = max(0.0, pressure-.65) * .004
                    deadline = min((float(f["deadline_s"]) for f in obs.get("active_flows", [])
                                    if int(f["class_id"]) == cls and int(f["dst"]) == dst
                                    and f.get("deadline_s")), default=.5)
                    # Urgent classes increasingly price queue delay as available
                    # slack shrinks; bulk retains residual-capacity pressure.
                    deadline_pressure = min(2.0, .1/max(deadline, .05)) if cls < 2 else 0.0
                    slack_factor = 1.0 + .5*deadline_pressure*min(2.0, access_scale)
                    return (info["propagation"] + slack_factor*access_q + residual_penalty
                            + competition*.003)
                route_tree = tree(obs["nodes"], dst, links, edge_cost, ground)
                routes.update({(cls, u, d): v for (u, d), v in route_tree.items() if d == dst})
                for flow in obs.get("active_flows", []):
                    if int(flow["class_id"]) != cls or int(flow["dst"]) != dst:
                        continue
                    node, visited = int(flow["src"]), set()
                    while node != dst and node not in visited:
                        visited.add(node)
                        nxt = route_tree.get((node, dst))
                        if nxt is None or (node, nxt) not in directed:
                            break
                        reserved[node, nxt] = reserved.get((node, nxt), 0.0) + self.flow_rates.get(int(flow["id"]), 0.0)
                        node = nxt
        return routes


class DirectControlPolicy:
    """Fixed-action direct-control policy, used only for mechanism headroom tests."""

    name = "direct_rt_split_half"

    def __init__(self, action=None, *, dynamic_scheduler=False):
        self.decoder = DirectControlDecoder(dynamic_scheduler=dynamic_scheduler)
        default = [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -0.4621, -0.9242]
        self.action = np.asarray(default if action is None else action, np.float32)

    @property
    def flow_splits(self):
        return self.decoder.flow_splits

    @property
    def scheduler_weights(self):
        return self.decoder.scheduler_weights

    def reset(self):
        self.decoder.reset()

    def __call__(self, observation):
        return self.decoder.decode(observation, self.action)


class DirectControlRLPolicy:
    """Frozen compact actor that directly controls flow splits and live scheduler weights."""

    name = "direct_control_rl"

    def __init__(self, checkpoint, prediction_config, orbital=None, device="cpu", ablation="full"):
        import torch
        from time import perf_counter
        from packet_backend.learning.feature_pipeline import CausalFeaturePipeline
        from packet_backend.learning.graph_encoder import GraphFeatureBuilder
        from packet_backend.learning.ground_access_v2 import GroundAccessFeatureBuilder
        from packet_backend.learning.graph_models import CompactActorCritic

        self.checkpoint_path = __import__("pathlib").Path(checkpoint)
        if ablation not in ("full", "no_access_price", "no_multipath", "no_dynamic_scheduler"):
            raise ValueError(f"Unknown direct-control ablation: {ablation}")
        self.ablation = ablation
        payload = torch.load(self.checkpoint_path, map_location=device, weights_only=True)
        self.device = torch.device(device)
        action_dim = int(payload.get("action_dim", 6))
        self.model = CompactActorCritic(state_dim=int(payload.get("state_dim", 51)),
                                        action_dim=action_dim,
                                        hidden_dim=int(payload.get("hidden_dim", 128)),
                                        init_std=float(payload.get("init_std", .25))).to(self.device)
        self.model.load_state_dict(payload["model"] if "model" in payload else payload)
        self.model.eval().requires_grad_(False)
        self.pipeline = CausalFeaturePipeline(prediction_config, orbital,
                                              use_queue_forecast=True, use_orbital_forecast=True)
        preserve_legacy_state = payload.get("state_feature_schema", "legacy" if action_dim == 6 else "unique_udp_bytes") == "legacy"
        self.builder = GroundAccessFeatureBuilder(GraphFeatureBuilder(
            orbital_horizon_s=float(prediction_config.get("orbital_horizon_s", .5)),
            preserve_legacy_udp_byte_feature=preserve_legacy_state))
        self.decoder = DirectControlDecoder(
            dynamic_scheduler=True,
            scheduler_residual=payload.get("scheduler_action_schema") == "bounded_421_residual_v1",
            path_share_logits=payload.get("path_share_action_schema") == "sigmoid_logits_v1",
            qos_current_primary=payload.get("route_action_schema") == "qos_current_flow_split_v1")
        if self.ablation == "no_dynamic_scheduler":
            self.decoder.dynamic_scheduler = False
        self.inference_seconds = None
        self.last_diagnostics = {}

    @property
    def flow_splits(self):
        return self.decoder.flow_splits

    @property
    def scheduler_weights(self):
        return self.decoder.scheduler_weights

    def reset(self):
        self.pipeline.reset(self.pipeline.orbital)
        self.builder.reset()
        self.decoder.reset()

    def __call__(self, observation):
        import torch
        from time import perf_counter
        bundle = self.pipeline.compute(observation)
        state = self.builder.build(observation, bundle)
        start = perf_counter()
        with torch.inference_mode():
            _, action, *_ = self.model.get_action(torch.as_tensor(state, dtype=torch.float32,
                                                   device=self.device).unsqueeze(0), deterministic=True)
        self.inference_seconds = perf_counter()-start
        action_np = action[0].detach().cpu().numpy()
        if self.ablation == "no_access_price":
            action_np = action_np.copy(); action_np[:3] = 0.0
        elif self.ablation == "no_multipath":
            action_np = action_np.copy(); action_np[3:6] = 1.0
        routes = self.decoder.decode(observation, action_np)
        self.builder.commit_routes(routes)
        self.last_diagnostics = dict(self.decoder.last_diagnostics)
        return routes

