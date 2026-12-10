"""Minimal realtime-only residual traffic-splitting controller."""
from __future__ import annotations

import heapq
import math
from pathlib import Path
import numpy as np


class RealtimeSplitDecoder:
    """Keep QoS Current routes and alter only each Realtime flow's path split."""

    def __init__(self, max_alternate_share: float = 0.75, *,
                 alternate_bottleneck: str = "access"):
        from packet_backend.learning.direct_control import DirectControlDecoder
        self.path_helper = DirectControlDecoder(dynamic_scheduler=False)
        self.max_alternate_share = float(np.clip(max_alternate_share, 0.0, 1.0))
        if alternate_bottleneck not in ("access", "pressure"):
            raise ValueError("alternate_bottleneck must be 'access' or 'pressure'")
        self.alternate_bottleneck = alternate_bottleneck
        self.base_policy = None
        self.flow_splits: dict[int, float] | None = None
        self.scheduler_weights = None
        self.last_diagnostics: dict = {}

    def reset(self):
        self.flow_splits = None
        self.last_diagnostics = {}
        if self.base_policy is not None:
            self.base_policy.reset()

    def candidate_paths(self, obs: dict, routes: dict, flow: dict):
        """Return the exact QoS Current primary and loop-free alternate paths used by splitting."""
        from packet_backend.predictive import tree

        fid, src, dst = int(flow["id"]), int(flow["src"]), int(flow["dst"])
        primary = self.path_helper._tree_path(routes, 1, src, dst)
        if not primary or len(primary) < 2:
            return None, None, None, None
        links_by_pair = {frozenset((int(e["a"]), int(e["b"]))): e for e in obs["links"]}
        primary_edges = [links_by_pair[frozenset((u, v))]["id"]
                         for u, v in zip(primary[:-1], primary[1:])]
        edges_by_id = {int(e["id"]): e for e in obs["links"]}
        queues = {(int(q["link_id"]), int(q["direction"])): q for q in obs["queues"]}

        def pressure(edge_id):
            edge = edges_by_id[edge_id]
            delay = float(edge.get("applied_delay_s", edge["delay_s"]))
            capacity = max(float(edge["capacity_bps"]), 1.0)
            direction = 0 if (int(edge["a"]), int(edge["b"])) in set(zip(primary[:-1], primary[1:])) else 1
            row = queues.get((edge_id, direction), {})
            classes = row.get("classes", {})
            competing = float(classes.get("CONTROL", {}).get("bytes", 0))
            realtime = float(classes.get("REALTIME", {}).get("bytes", 0))
            return delay + 8.0*(competing+realtime)/capacity

        ground = set(int(n) for n in obs.get("non_transit_nodes", []))
        if self.alternate_bottleneck == "pressure":
            # Experimental path candidate: divert around the currently most
            # congested primary edge, even when that edge is not the terminal
            # ground-access edge. Default behavior remains the V2 access mode.
            bottleneck = max(primary_edges, key=pressure)
        else:
            bottleneck = (primary_edges[0] if src in ground else
                          primary_edges[-1] if dst in ground else
                          max(primary_edges, key=pressure))
        alt = self.path_helper._path(obs, src, dst, bottleneck, cls=1)
        if alt is None or alt[0] == primary:
            return primary, None, bottleneck, None

        def alt_cost(edge, direction, _u, _v):
            if int(edge["id"]) == bottleneck:
                return None
            capacity = max(float(edge["capacity_bps"]), 1.0)
            row = queues.get((int(edge["id"]), int(direction)), {})
            queued = float(row.get("bytes", 0))
            return float(edge.get("applied_delay_s", edge["delay_s"])) + 8.0*queued/capacity

        alt_tree = tree(obs["nodes"], dst, obs["links"], alt_cost,
                        obs.get("non_transit_nodes", ()))
        alt_routes = {(1, node, destination): nxt for (node, destination), nxt in alt_tree.items()
                      if destination == dst}
        alt_path = self.path_helper._tree_path(alt_routes, 1, src, dst)
        if not alt_path or alt_path == primary:
            return primary, None, bottleneck, None
        return primary, alt_path, bottleneck, alt_tree

    def decode(self, obs: dict, action) -> dict:
        from packet_backend.predictive import PredictivePolicy, tree
        from packet_backend.prediction import settings

        raw = np.asarray(action, dtype=np.float32).reshape(-1)
        if raw.size != 1:
            raise ValueError("Realtime residual policy takes exactly one action")
        alternate_share = float(np.clip(raw[0], 0.0, self.max_alternate_share))
        if self.base_policy is None:
            self.base_policy = PredictivePolicy("qos_current", settings(obs.get("prediction", {})))
        routes = self.base_policy(obs)
        if alternate_share <= 0.0:
            # Exact baseline path: no per-flow table and no SPLITS command.
            self.flow_splits = None
            self.last_diagnostics = {
                "latent_action": float(raw[0]),
                "applied_realtime_alternate_share": 0.0,
                "realtime_primary_share": 1.0,
                "realtime_flow_primary_shares": {},
                "scheduler_update_command_sent": False,
            }
            return routes
        self.flow_splits = {}
        active = [f for f in obs.get("active_flows", [])
                  if f.get("protocol") == "udp" and int(f.get("class_id", -1)) == 1]
        for flow in active:
            fid, src, dst = int(flow["id"]), int(flow["src"]), int(flow["dst"])
            primary, alt_path, bottleneck, alt_tree = self.candidate_paths(obs, routes, flow)
            if primary is None:
                continue
            if alt_tree is None:
                self.flow_splits[fid] = 1.0
                continue

            p0_share = 1.0-alternate_share
            self.flow_splits[fid] = p0_share
            primary_code, alternate_code = 3+2*fid, 4+2*fid
            for (cls, node, destination), nxt in list(routes.items()):
                if cls == 1 and destination == dst:
                    routes[primary_code, node, destination] = nxt

            for (node, destination), nxt in alt_tree.items():
                if destination == dst:
                    routes[alternate_code, node, destination] = nxt

        # Deliberately no SCHEDULER command: scheduler_weights remains None, so
        # EngineSession preserves the scenario's original hybrid EDF-DRR mode.
        self.last_diagnostics = {
            "latent_action": float(raw[0]),
            "applied_realtime_alternate_share": alternate_share,
            "realtime_primary_share": 1.0-alternate_share,
            "realtime_flow_primary_shares": dict(self.flow_splits),
            "scheduler_update_command_sent": False,
        }
        return routes


class RealtimeSplitRLPolicy:
    """Small frozen MLP that predicts only the Realtime alternate-path share."""

    name = "realtime_split_rl"

    def __init__(self, checkpoint, prediction_config, orbital=None, device="cpu"):
        import torch
        from packet_backend.learning.feature_pipeline import CausalFeaturePipeline
        from packet_backend.learning.graph_encoder import GraphFeatureBuilder
        from packet_backend.learning.ground_access_v2 import GroundAccessFeatureBuilder
        from packet_backend.learning.graph_models import CompactActorCritic

        self.checkpoint_path = Path(checkpoint)
        payload = torch.load(checkpoint, map_location=device, weights_only=True)
        self.device = torch.device(device)
        self.model = CompactActorCritic(
            state_dim=int(payload.get("state_dim", 51)), action_dim=1,
            hidden_dim=int(payload.get("hidden_dim", 32)),
            init_std=float(payload.get("init_std", .22))).to(self.device)
        self.model.load_state_dict(payload["model"])
        self.model.eval().requires_grad_(False)
        self.pipeline = CausalFeaturePipeline(prediction_config, orbital,
                                              use_queue_forecast=True, use_orbital_forecast=True)
        self.builder = GroundAccessFeatureBuilder(GraphFeatureBuilder(
            orbital_horizon_s=float(prediction_config.get("orbital_horizon_s", .5))))
        self.decoder = RealtimeSplitDecoder(
            max_alternate_share=float(payload.get("max_alternate_share", .75)))
        self.inference_seconds = 0.0

    @property
    def flow_splits(self):
        return self.decoder.flow_splits

    @property
    def scheduler_weights(self):
        return None

    @property
    def last_diagnostics(self):
        return self.decoder.last_diagnostics

    def reset(self):
        self.pipeline.reset(self.pipeline.orbital)
        self.builder.reset()
        self.decoder.reset()

    def __call__(self, observation):
        import time
        import torch
        bundle = self.pipeline.compute(observation)
        state = self.builder.build(observation, bundle)
        start = time.perf_counter()
        with torch.inference_mode():
            _, action, *_ = self.model.get_action(
                torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0),
                deterministic=True)
        self.inference_seconds = time.perf_counter()-start
        routes = self.decoder.decode(observation, action[0].detach().cpu().numpy())
        self.builder.commit_routes(routes)
        return routes
