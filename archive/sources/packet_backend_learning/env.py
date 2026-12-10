"""Gym-compatible synchronous environment wrapping the authoritative ns-3 LEO6 packet engine."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple
import numpy as np

from packet_backend.build import build_engine
from packet_backend.controller import congestion_routes, validate_demand_reachability, validate_routes
from packet_backend.engine_session import EngineSession
from packet_backend.learning.constraints import ConstraintConfig, compute_packet_costs
from packet_backend.learning.encoder import GraphObservationEncoder, NeuroSymbolicTreeDecoder
from packet_backend.learning.feature_pipeline import CausalFeaturePipeline
from packet_backend.learning.graph_encoder import (
    DEFAULT_FACTOR_BASELINES,
    GraphFeatureBuilder,
    NeuroSymbolicFactorDecoder,
    map_latent_to_factors,
)
from packet_backend.learning.ground_access_v2 import (
    GroundAccessFeatureBuilder,
    GroundAccessRoutingDecoder,
    map_access_latent_to_factors,
)
from packet_backend.learning.expert_selector import build_policy_committee
from packet_backend.learning.direct_control import DirectControlDecoder
from packet_backend.learning.rewards import RewardConfig, compute_packet_reward
from packet_backend.prediction import OrbitalForecaster, settings as prediction_settings
from packet_backend.scenario import prepare


class SatelliteRoutingEnv:
    """Synchronous RL training environment interacting with ns-3 via strict LEO6 EngineSession."""

    def __init__(
        self,
        scenario_path: Path | str | dict,
        output_dir: Path | str,
        *,
        timeout_s: float = 120.0,
        obs_mode: str = "compact",
        use_queue_forecast: bool = True,
        use_orbital_forecast: bool = True,
        reward_config: RewardConfig | None = None,
        constraint_config: ConstraintConfig | None = None,
        factor_baselines: np.ndarray | None = None,
        max_steps: int | None = None,
        strict_routes: bool = True,
        preserve_legacy_udp_byte_feature: bool = False,
        scheduler_residual: bool = False,
        path_share_logits: bool = False,
        qos_current_primary: bool = False,
        binary: Path | None = None,
    ):
        self.scenario_source = scenario_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_s = float(timeout_s)
        self.obs_mode = obs_mode  # "compact", "graph", or "flat"
        self.use_queue_forecast = bool(use_queue_forecast)
        self.use_orbital_forecast = bool(use_orbital_forecast)
        self.reward_config = reward_config or RewardConfig()
        self.constraint_config = constraint_config or ConstraintConfig()
        self.factor_baselines = (
            DEFAULT_FACTOR_BASELINES.copy()
            if factor_baselines is None
            else np.asarray(factor_baselines, dtype=np.float32).reshape(3, 6)
        )
        self.max_steps = max_steps
        self.strict_routes = bool(strict_routes)
        self.preserve_legacy_udp_byte_feature = bool(preserve_legacy_udp_byte_feature)
        self.scheduler_residual = bool(scheduler_residual)
        self.path_share_logits = bool(path_share_logits)
        self.qos_current_primary = bool(qos_current_primary)

        self.binary = Path(binary) if binary is not None else build_engine()
        self.session: EngineSession | None = None
        self.plan: dict | None = None
        self.orbital: OrbitalForecaster | None = None
        self.pipeline: CausalFeaturePipeline | None = None

        self.flat_encoder = GraphObservationEncoder()
        self.flat_decoder = NeuroSymbolicTreeDecoder()
        self.graph_builder: GraphFeatureBuilder | None = None
        self.factor_decoder: NeuroSymbolicFactorDecoder | None = None
        self.access_builder: GroundAccessFeatureBuilder | None = None
        self.expert_router = None
        self.direct_decoder = None
        self.realtime_split_decoder = None

        self.last_observation: dict | None = None
        self.last_forecast_bundle: dict | None = None
        self.last_graph_data: dict | None = None
        self.last_routes: dict | None = None
        self.current_step = 0

    def _load_scenario_dict(self) -> dict:
        if isinstance(self.scenario_source, dict):
            return json.loads(json.dumps(self.scenario_source))
        return json.loads(Path(self.scenario_source).read_text())

    def _encode_state(self, obs: dict, forecast_bundle: dict, graph_data: dict | None) -> Any:
        if self.obs_mode == "flat":
            return self.flat_encoder.encode(obs, forecast_bundle["orbital_forecasts"])
        assert graph_data is not None
        if self.obs_mode == "compact":
            return graph_data["compact_vec"]
        if self.obs_mode in ("compact_access", "compact_expert_v3", "direct_control", "realtime_split"):
            return graph_data["compact_access_vec"]
        if self.obs_mode == "graph":
            return graph_data
        raise ValueError(f"Unknown obs_mode: {self.obs_mode}")

    def reset(self, seed: int | None = None, scenario_override: dict | None = None) -> Tuple[Any, Dict[str, Any]]:
        self.close()
        self.current_step = 0
        self.last_observation = None
        self.last_forecast_bundle = None
        self.last_graph_data = None
        self.last_routes = None

        raw_scenario = json.loads(json.dumps(scenario_override)) if scenario_override is not None else self._load_scenario_dict()
        if seed is not None:
            raw_scenario["seed"] = int(seed)
        if not raw_scenario.get("qos"):
            raw_scenario["qos"] = {}
        if "prediction" not in raw_scenario:
            raw_scenario["prediction"] = {}

        self.plan = prepare(raw_scenario, self.output_dir, class_routing=True, telemetry_v2=True)
        pred_cfg = self.plan.get("prediction") or prediction_settings(raw_scenario.get("prediction"))

        # Reset forecasters cleanly (including explicit topology -> orbital = None)
        self.orbital = None
        if self.plan["topology_source"] == "skyfield_sgp4" and self.use_orbital_forecast:
            from constellation.omm import get_satellite_data

            source = self.plan["source_scenario"]
            self.orbital = OrbitalForecaster(
                get_satellite_data(csv_file=self.output_dir / "constellation.csv"),
                source["epoch"],
                source["links"],
                source["ground_stations"],
                pred_cfg,
                orbital_start_s=source.get("orbital_start_s", 0),
                topology_step_s=source["step_s"],
            )

        self.pipeline = CausalFeaturePipeline(
            pred_cfg,
            self.orbital,
            use_queue_forecast=self.use_queue_forecast,
            use_orbital_forecast=self.use_orbital_forecast,
        )
        orb_h = float(pred_cfg.get("orbital_horizon_s", 0.5))
        self.flat_decoder.reset()
        self.graph_builder = GraphFeatureBuilder(
            orbital_horizon_s=orb_h,
            preserve_legacy_udp_byte_feature=self.preserve_legacy_udp_byte_feature)
        if self.obs_mode in ("compact_access", "compact_expert_v3", "direct_control", "realtime_split"):
            self.access_builder = GroundAccessFeatureBuilder(self.graph_builder)
            if self.obs_mode == "compact_expert_v3":
                self.expert_router = build_policy_committee(self.plan["prediction"], self.orbital)
                self.factor_decoder = None
            elif self.obs_mode == "direct_control":
                self.expert_router = None
                self.direct_decoder = DirectControlDecoder(
                    scheduler_residual=self.scheduler_residual,
                    path_share_logits=self.path_share_logits,
                    qos_current_primary=self.qos_current_primary)
                self.factor_decoder = None
            elif self.obs_mode == "realtime_split":
                from packet_backend.learning.realtime_split import RealtimeSplitDecoder
                self.realtime_split_decoder = RealtimeSplitDecoder()
                self.direct_decoder = None
                self.factor_decoder = None
            else:
                self.expert_router = None
                self.direct_decoder = None
                self.factor_decoder = GroundAccessRoutingDecoder()
        else:
            self.expert_router = None
            self.access_builder = None
            self.factor_decoder = NeuroSymbolicFactorDecoder(orbital_horizon_s=orb_h, baselines=self.factor_baselines)

        self.session = EngineSession(self.binary, self.plan, self.output_dir, timeout_s=self.timeout_s)
        self.session.start()

        kind, obs = self.session.read_observation()
        if kind != "STATE" or obs is None:
            raise RuntimeError(f"Expected initial STATE observation, got {kind}")

        bundle = self.pipeline.compute(obs)
        graph_data = self.graph_builder.build(obs, bundle) if self.obs_mode in ("compact", "compact_access", "compact_expert_v3", "direct_control", "realtime_split", "graph") else None
        if self.obs_mode in ("compact_access", "compact_expert_v3", "direct_control", "realtime_split") and self.access_builder is not None and graph_data is not None:
            graph_data["compact_access_vec"] = self.access_builder.build(obs, bundle)

        self.last_observation = obs
        self.last_forecast_bundle = bundle
        self.last_graph_data = graph_data

        state = self._encode_state(obs, bundle, graph_data)
        return state, {"observation": obs, "time_s": obs["time_s"]}

    def step(self, action: np.ndarray) -> Tuple[Any, float, Dict[str, float], bool, bool, Dict[str, Any]]:
        if self.session is None or self.last_observation is None or self.plan is None:
            raise RuntimeError("Environment must be reset() before step()")

        self.current_step += 1
        obs = self.last_observation
        bundle = self.last_forecast_bundle
        assert bundle is not None

        fallback_triggered = False
        fallback_reason = None
        factors_used = None

        try:
            if self.obs_mode == "direct_control":
                assert self.direct_decoder is not None
                routes = self.direct_decoder.decode(obs, action)
            elif self.obs_mode == "realtime_split":
                assert self.realtime_split_decoder is not None
                routes = self.realtime_split_decoder.decode(obs, action)
            elif self.obs_mode == "compact_expert_v3":
                assert self.expert_router is not None
                routes = self.expert_router.decode(obs, np.asarray(action, dtype=np.float32).reshape(3))
            elif self.obs_mode == "flat":
                num_edges = len(obs["links"])
                arr = np.asarray(action, dtype=np.float32).reshape(-1)
                potentials = arr[: num_edges * 3].reshape((num_edges, 3))
                routes = self.flat_decoder.decode(obs, potentials, bundle["orbital_forecasts"])
            else:
                u_tanh = np.asarray(action, dtype=np.float32).reshape(18)
                factors_used = (map_access_latent_to_factors(u_tanh) if self.obs_mode == "compact_access"
                                else map_latent_to_factors(u_tanh, baselines=self.factor_baselines))
                assert self.factor_decoder is not None and self.last_graph_data is not None
                if self.obs_mode == "compact_access":
                    routes = self.factor_decoder.decode(obs, factors_used)
                else:
                    routes = self.factor_decoder.decode(obs, factors_used, bundle,
                                                         self.last_graph_data["recent_loss_by_dir"])
            validate_routes(routes, obs, require_demands=False)
            reach_info = validate_demand_reachability(routes, obs)
            if reach_info["omitted_reachable"] and self.strict_routes:
                raise ValueError(f"Omitted reachable demands: {reach_info['omitted_reachable'][:3]}")
        except Exception as exc:
            if self.strict_routes:
                raise
            fallback_triggered = True
            fallback_reason = str(exc)
            base = congestion_routes(obs)
            routes = {(c, s, d): nxt for c in range(3) for (s, d), nxt in base.items()}
            if self.obs_mode == "flat":
                self.flat_decoder.previous_routes = dict(routes)
            elif self.factor_decoder is not None:
                if hasattr(self.factor_decoder, "commit_routes"):
                    self.factor_decoder.commit_routes(routes)
                else:
                    self.factor_decoder.previous_routes = dict(routes)

        if self.graph_builder is not None:
            self.graph_builder.commit_routes(routes)

        direct = getattr(self, "direct_decoder", None)
        resource_control = direct if direct is not None else self.realtime_split_decoder
        self.session.send_routes(routes, getattr(resource_control, "flow_splits", None),
                                 getattr(resource_control, "scheduler_weights", None))

        kind, next_obs = self.session.read_observation()
        if kind == "DONE":
            raise RuntimeError("Engine emitted DONE without TERMINAL block in LEO6 mode")

        assert next_obs is not None
        dt = max(float(next_obs["time_s"]) - float(obs["time_s"]), 1e-9)

        reward, reward_terms = compute_packet_reward(
            obs, next_obs, self.last_routes, routes, dt, self.reward_config
        )
        costs = compute_packet_costs(obs, next_obs, self.plan, dt, self.constraint_config)

        self.last_routes = routes

        if kind == "TERMINAL":
            # Consume final DONE and verify clean exit
            done_kind, _ = self.session.read_observation()
            if done_kind != "DONE":
                raise RuntimeError(f"Expected DONE after TERMINAL, got {done_kind}")
            self.close()

            # Build terminal state encoding for logging/shape consistency (terminal bootstrap is 0)
            term_bundle = self.pipeline.compute(next_obs) if self.pipeline else {"orbital_forecasts": {}}
            term_graph = (
                self.graph_builder.build(next_obs, term_bundle)
                if (self.graph_builder and self.obs_mode in ("compact", "compact_access", "compact_expert_v3", "direct_control", "realtime_split", "graph"))
                else None
            )
            if term_graph is not None and self.obs_mode in ("compact_access", "compact_expert_v3", "direct_control", "realtime_split") and self.access_builder is not None:
                term_graph["compact_access_vec"] = self.access_builder.build(next_obs, term_bundle)
            term_state = self._encode_state(next_obs, term_bundle, term_graph)
            resource_control = self.direct_decoder if self.direct_decoder is not None else self.realtime_split_decoder
            info = {
                "observation": next_obs,
                "time_s": next_obs["time_s"],
                "dt": dt,
                "terminal_interval": True,
                "fallback_triggered": fallback_triggered,
                "fallback_reason": fallback_reason,
                "reward_terms": reward_terms,
                "factors": None if factors_used is None else factors_used.tolist(),
                "direct_action": getattr(resource_control, "last_diagnostics", None),
                "flow_telemetry": next_obs.get("flow_telemetry", {}),
            }
            return term_state, reward, costs, True, False, info

        # Regular STATE transition
        next_bundle = self.pipeline.compute(next_obs)
        next_graph = (
            self.graph_builder.build(next_obs, next_bundle)
            if (self.graph_builder and self.obs_mode in ("compact", "compact_access", "compact_expert_v3", "direct_control", "realtime_split", "graph"))
            else None
        )
        if next_graph is not None and self.obs_mode in ("compact_access", "compact_expert_v3", "direct_control", "realtime_split") and self.access_builder is not None:
            next_graph["compact_access_vec"] = self.access_builder.build(next_obs, next_bundle)
        self.last_observation = next_obs
        self.last_forecast_bundle = next_bundle
        self.last_graph_data = next_graph

        next_state = self._encode_state(next_obs, next_bundle, next_graph)
        truncated = bool(self.max_steps is not None and self.current_step >= self.max_steps)
        if truncated:
            self.close()

        resource_control = self.direct_decoder if self.direct_decoder is not None else self.realtime_split_decoder
        info = {
            "observation": next_obs,
            "time_s": next_obs["time_s"],
            "dt": dt,
            "terminal_interval": False,
            "fallback_triggered": fallback_triggered,
            "fallback_reason": fallback_reason,
            "reward_terms": reward_terms,
            "factors": None if factors_used is None else factors_used.tolist(),
            "direct_action": getattr(resource_control, "last_diagnostics", None),
            "flow_telemetry": next_obs.get("flow_telemetry", {}),
        }
        return next_state, reward, costs, False, truncated, info

    def close(self) -> None:
        if self.session is not None:
            self.session.close()
            self.session = None
