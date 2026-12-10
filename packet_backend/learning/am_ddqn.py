"""Discrete Double-DQN control of the Realtime alternate-path share only."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from packet_backend.learning.feature_pipeline import CausalFeaturePipeline
from packet_backend.learning.features import GraphFeatureBuilder
from packet_backend.learning.access_features import GroundAccessFeatureBuilder, COMPACT_ACCESS_FEAT_DIM
from packet_backend.learning.multipath import AMDDNNPathDecoder, LoopFreePathTools


ACTION_SHARES = (0.0, 0.25, 0.50, 0.75)
ACTION_HOLD_S = 0.20
CANDIDATE_FEATURE_DIM = 22
DQN_V2_STATE_DIM = COMPACT_ACCESS_FEAT_DIM + CANDIDATE_FEATURE_DIM
TEMPORAL_FEATURE_DIM = 7
DQN_V2_TEMPORAL_STATE_DIM = DQN_V2_STATE_DIM + TEMPORAL_FEATURE_DIM


class AMDDNNQNetwork(nn.Module):
    """Small MLP that estimates returns for four direct traffic-split actions."""

    def __init__(self, state_dim: int = COMPACT_ACCESS_FEAT_DIM, hidden_dim: int = 64,
                 num_actions: int = len(ACTION_SHARES)):
        super().__init__()
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_actions = int(num_actions)
        self.net = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim), nn.LayerNorm(self.hidden_dim), nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim), nn.LayerNorm(self.hidden_dim), nn.SiLU(),
            nn.Linear(self.hidden_dim, self.num_actions),
        )
        # Equal initial values make the tie-break action exactly 0% (QoS Current parity).
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class AMDDNNFeatureNormalizer:
    """Welford feature normalization; bounded raw features keep the cold start stable."""

    def __init__(self, dim: int):
        self.count = 0
        self.mean = np.zeros(int(dim), dtype=np.float64)
        self.m2 = np.zeros(int(dim), dtype=np.float64)

    def update(self, state):
        x = np.asarray(state, dtype=np.float64).reshape(self.mean.shape)
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (x - self.mean)

    def transform(self, state):
        x = np.asarray(state, dtype=np.float32).reshape(self.mean.shape)
        if self.count < 2:
            return np.clip(x, -5.0, 5.0)
        variance = self.m2 / max(self.count - 1, 1)
        scale = np.sqrt(np.maximum(variance, 0.04))
        return np.clip((x - self.mean.astype(np.float32)) / scale.astype(np.float32), -5.0, 5.0)

    def state_dict(self):
        return {"count": self.count, "mean": self.mean.tolist(), "m2": self.m2.tolist()}

    def load_state_dict(self, data):
        self.count = int(data.get("count", 0))
        self.mean = np.asarray(data.get("mean", np.zeros_like(self.mean)), dtype=np.float64)
        self.m2 = np.asarray(data.get("m2", np.zeros_like(self.m2)), dtype=np.float64)


class AMDDNNCandidateStateBuilder:
    """Append per-flow primary/alternate path congestion, capacity, demand and slack."""

    def __init__(self, *, temporal_features: bool = False):
        from packet_backend.learning.multipath import LoopFreePathTools
        self.path_decoder = AMDDNNPathDecoder()
        self.path_helper = LoopFreePathTools()
        self.base_policy = None
        self.prev_time = None
        self.prev_arrived = {}
        self.temporal_features = bool(temporal_features)
        self.prev_candidate = None
        self.offered_load_ema = 0.0
        self.sustained_overload_s = 0.0

    def reset(self):
        self.prev_time = None
        self.prev_arrived = {}
        self.prev_candidate = None
        self.offered_load_ema = 0.0
        self.sustained_overload_s = 0.0
        if self.base_policy is not None:
            self.base_policy.reset()
        self.path_decoder.reset()

    def augment(self, observation: dict, compact_access_state) -> np.ndarray:
        from packet_backend.learning.access_features import _edge_metrics
        from packet_backend.predictive import PredictivePolicy
        from packet_backend.prediction import settings

        if self.base_policy is None:
            self.base_policy = PredictivePolicy("qos_current", settings({}))
        now = float(observation["time_s"])
        queues = {(int(q["link_id"]), int(q["direction"])): q.get("classes", {})
                  for q in observation.get("queues", [])}
        arrived = {key: tuple(float(row.get(name, {}).get("arrived_bytes", 0))
                              for name in ("CONTROL", "REALTIME", "BULK"))
                   for key, row in queues.items()}
        dt = now - self.prev_time if self.prev_time is not None and now > self.prev_time else 0.0
        arrival_rates = {key: tuple(max(0.0, current[i] - self.prev_arrived.get(key, current)[i]) * 8.0 / dt
                                    if dt else 0.0 for i in range(3))
                         for key, current in arrived.items()}
        directed = _edge_metrics(observation, arrival_rates)
        routes = self.base_policy(observation)
        ground = set(int(n) for n in observation.get("non_transit_nodes", []))
        active = [f for f in observation.get("active_flows", [])
                  if f.get("protocol") == "udp" and int(f.get("class_id", -1)) == 1]
        metric_rows = []
        for flow in active:
            primary, alternate, _, _ = self.path_decoder.candidate_paths(observation, routes, flow)
            if not primary:
                continue
            demand = max(0.0, float(flow.get("rate_bps", 0.0)))

            def summarize(path):
                if not path:
                    return None
                items = [directed[(u, v)] for u, v in zip(path[:-1], path[1:])
                         if (u, v) in directed]
                if not items:
                    return None
                deadline = max(float(flow.get("deadline_s") or .1), .001)
                queue_delay = [float(x["queue_delay"][1]) for x in items]
                prop = [float(x["propagation"]) for x in items]
                access_q = [float(x["queue_delay"][1]) for x in items if x["ground"]]
                residual = [float(x["residual"][1]) / max(float(x["capacity"]), 1.0) for x in items]
                load = [(sum(float(v) for v in x["arrival"]) + demand) / max(float(x["capacity"]), 1.0)
                        for x in items]
                congestion = [sum(float(q.get(name, {}).get("bytes", 0))
                                  for name in ("CONTROL", "REALTIME")) * 8.0 /
                              max(float(x["capacity"]), 1.0)
                              for x in items for q in (queues.get((x["edge"]["id"], x["direction"]), {}),)]
                path_delay = sum(a+b for a, b in zip(prop, queue_delay))
                return {
                    "delay": min(4.0, path_delay/deadline),
                    "slack": float(np.clip((deadline-path_delay)/deadline, -4.0, 4.0)),
                    "access": min(4.0, sum(access_q)/deadline),
                    "residual": float(np.clip(min(residual), 0.0, 1.0)),
                    "load": min(4.0, float(np.mean(load))),
                    "bottleneck": min(4.0, max(congestion, default=0.0)/deadline),
                    "hops": min(1.0, len(items)/10.0),
                    "edges": {int(x["edge"]["id"]) for x in items},
                }

            p = summarize(primary)
            a = summarize(alternate)
            if p is None:
                continue
            metric_rows.append((p, a, demand))

        def avg(values, fallback=0.0):
            return float(np.mean(values)) if values else fallback

        p_rows = [x[0] for x in metric_rows]
        a_rows = [x[1] for x in metric_rows if x[1] is not None]
        overlap = [len(p["edges"] & a["edges"])/max(1, len(p["edges"] | a["edges"]))
                   for p, a, _ in metric_rows if a is not None]
        demand_total = sum(x[2] for x in metric_rows)
        candidate = np.asarray([
            avg([x["delay"] for x in p_rows]), max([x["delay"] for x in p_rows], default=0.0),
            avg([x["delay"] for x in a_rows]), max([x["delay"] for x in a_rows], default=0.0),
            avg([x["slack"] for x in p_rows]), min([x["slack"] for x in p_rows], default=1.0),
            avg([x["slack"] for x in a_rows]), min([x["slack"] for x in a_rows], default=1.0),
            avg([x["access"] for x in p_rows]), avg([x["access"] for x in a_rows]),
            avg([x["residual"] for x in p_rows]), avg([x["residual"] for x in a_rows]),
            avg([x["load"] for x in p_rows]), avg([x["load"] for x in a_rows]),
            avg([x["bottleneck"] for x in p_rows]), avg([x["bottleneck"] for x in a_rows]),
            avg([x["hops"] for x in p_rows]), avg([x["hops"] for x in a_rows]),
            avg(overlap), min(1.0, len(active)/10.0), min(4.0, demand_total/10_000_000.0),
            len(a_rows)/max(len(metric_rows), 1),
        ], dtype=np.float32)
        temporal = np.zeros(TEMPORAL_FEATURE_DIM, dtype=np.float32)
        if self.temporal_features:
            interval = max(dt, ACTION_HOLD_S)
            previous = self.prev_candidate if self.prev_candidate is not None else candidate
            temporal[0] = np.clip((candidate[0]-previous[0]) / interval * ACTION_HOLD_S, -4.0, 4.0)
            temporal[1] = np.clip((candidate[2]-previous[2]) / interval * ACTION_HOLD_S, -4.0, 4.0)
            temporal[2] = np.clip((candidate[8]-previous[8]) / interval * ACTION_HOLD_S, -4.0, 4.0)
            temporal[3] = np.clip((candidate[9]-previous[9]) / interval * ACTION_HOLD_S, -4.0, 4.0)
            instantaneous_load = float(max(candidate[12], candidate[13]))
            alpha = 1.0-np.exp(-interval/1.5)
            self.offered_load_ema += alpha*(instantaneous_load-self.offered_load_ema)
            if self.offered_load_ema > 1.0:
                self.sustained_overload_s = min(5.0, self.sustained_overload_s+interval)
            else:
                self.sustained_overload_s = max(0.0, self.sustained_overload_s-interval*.5)
            temporal[4] = float(np.clip(self.offered_load_ema, 0.0, 4.0))
            temporal[5] = self.sustained_overload_s/5.0
            # Positive means the alternate path has better predicted deadline slack.
            temporal[6] = float(np.clip(candidate[6]-candidate[4], -4.0, 4.0))
            self.prev_candidate = candidate.copy()
            candidate = np.concatenate([candidate, temporal])
        self.prev_time, self.prev_arrived = now, arrived
        result = np.concatenate([np.asarray(compact_access_state, dtype=np.float32), candidate])
        expected_dim = DQN_V2_TEMPORAL_STATE_DIM if self.temporal_features else DQN_V2_STATE_DIM
        if result.shape != (expected_dim,) or not np.isfinite(result).all():
            raise ValueError(f"Invalid candidate-aware DQN state: {result.shape}")
        return result


class AMDDNNPolicy:
    """Use DQN only to select a split; update route trees on every simulator STATE."""

    name = "am_ddqn"

    def __init__(self, checkpoint: Path | str, prediction_config: dict, *,
                 decision_interval_s: float = ACTION_HOLD_S, orbital=None, device="cpu"):
        self.checkpoint_path = Path(checkpoint)
        self.device = torch.device(device)
        payload = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        architecture = payload.get("architecture")
        if architecture not in ("realtime_split_double_dqn_v1", "realtime_split_double_dqn_v2",
                                "realtime_split_double_dqn_v2_temporal",
                                "realtime_split_double_dqn_v2_2"):
            raise ValueError(f"Unsupported Realtime split checkpoint: {self.checkpoint_path}")
        shares = tuple(float(x) for x in payload.get("action_shares", ()))
        if (not shares or len(set(shares)) != len(shares) or
                any(not 0.0 <= x <= .75 for x in shares)):
            raise ValueError("Checkpoint has an invalid direct split action set")
        if architecture != "realtime_split_double_dqn_v2_2" and shares != ACTION_SHARES:
            raise ValueError("Legacy checkpoint action set does not match its frozen schema")
        if len(payload["model"]["net.6.weight"]) != len(shares):
            raise ValueError("Q output head dimension does not match checkpoint action set")
        self.action_shares = shares
        self.decision_interval_s = float(decision_interval_s)
        if self.decision_interval_s <= 0:
            raise ValueError("decision_interval_s must be positive")
        self.model = AMDDNNQNetwork(payload["state_dim"], payload["hidden_dim"], len(shares)).to(self.device)
        self.model.load_state_dict(payload["model"])
        self.model.eval().requires_grad_(False)
        self.pipeline = CausalFeaturePipeline(prediction_config, orbital,
                                              use_queue_forecast=True, use_orbital_forecast=True)
        self.builder = GroundAccessFeatureBuilder(GraphFeatureBuilder(
            orbital_horizon_s=float(prediction_config.get("orbital_horizon_s", .5))))
        self.decoder = AMDDNNPathDecoder(max_alternate_share=max(shares))
        feature_schema = payload.get("state_feature_schema")
        self.candidate_state_builder = (AMDDNNCandidateStateBuilder(
            temporal_features=(feature_schema == "compact_access_candidate_paths_temporal_v2_1"))
            if feature_schema in ("compact_access_candidate_paths_v2",
                                  "compact_access_candidate_paths_temporal_v2_1") else None)
        self.normalizer = AMDDNNFeatureNormalizer(payload["state_dim"])
        if payload.get("state_normalizer"):
            self.normalizer.load_state_dict(payload["state_normalizer"])
        self.action_index = 0
        self.next_action_time = float("-inf")
        self.q_values = np.zeros(len(shares), dtype=np.float32)
        self.inference_seconds = 0.0
        self.last_diagnostics: dict = {}

    @property
    def flow_splits(self):
        return self.decoder.flow_splits

    @property
    def scheduler_weights(self):
        return None

    def reset(self):
        self.pipeline.reset(self.pipeline.orbital)
        self.builder.reset()
        self.decoder.reset()
        if self.candidate_state_builder is not None:
            self.candidate_state_builder.reset()
        self.action_index = 0
        self.next_action_time = float("-inf")
        self.last_diagnostics = {}

    def __call__(self, observation: dict):
        state_bundle = self.pipeline.compute(observation)
        state = self.builder.build(observation, state_bundle)
        if self.candidate_state_builder is not None:
            state = self.candidate_state_builder.augment(observation, state)
        state = self.normalizer.transform(state)
        now = float(observation["time_s"])
        decision_made = now + 1e-9 >= self.next_action_time
        started = perf_counter()
        with torch.inference_mode():
            self.q_values = self.model(torch.as_tensor(state, dtype=torch.float32,
                device=self.device).unsqueeze(0))[0].cpu().numpy()
        self.inference_seconds = perf_counter() - started
        if decision_made:
            self.action_index = int(np.argmax(self.q_values))
            self.next_action_time = now + self.decision_interval_s
        share = self.action_shares[self.action_index]
        routes = self.decoder.decode(observation, [share])
        self.builder.commit_routes(routes)
        self.last_diagnostics = {
            "action_index": self.action_index,
            "action_share": share,
            "q_values": self.q_values.tolist(),
            "action_decision_made": decision_made,
            "next_action_time_s": self.next_action_time,
            "route_update_time_s": now,
            "scheduler_update_command_sent": False,
            "realtime_flow_primary_shares": self.decoder.last_diagnostics.get(
                "realtime_flow_primary_shares", {}),
            "realtime_flow_alternate_paths": self.decoder.last_diagnostics.get(
                "realtime_flow_alternate_paths", {}),
            "primary_share": 1.0-share,
            "available_action_shares": list(self.action_shares),
            "q_values_by_share": {str(x): float(q) for x, q in zip(self.action_shares, self.q_values)},
            "parameter_count": sum(p.numel() for p in self.model.parameters()),
            "scheduler_update_command_sent": False,
        }
        return routes
