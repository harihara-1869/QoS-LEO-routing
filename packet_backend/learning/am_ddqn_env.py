"""Minimal synchronous ns-3 environment used by the AM-DDQN training pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from packet_backend.build import build_engine
from packet_backend.controller import validate_demand_reachability, validate_routes
from packet_backend.engine_session import EngineProtocolError, EngineSession
from packet_backend.learning.access_features import GroundAccessFeatureBuilder
from packet_backend.learning.feature_pipeline import CausalFeaturePipeline
from packet_backend.learning.features import GraphFeatureBuilder
from packet_backend.learning.multipath import AMDDNNPathDecoder
from packet_backend.prediction import OrbitalForecaster, settings as prediction_settings
from packet_backend.scenario import prepare


class AMDDNNEnvironment:
    """Step the real ns-3 packet engine and expose causal compact access features."""

    def __init__(self, scenario_path, output_dir, *, timeout_s=120.0, max_steps=None, binary=None):
        self.scenario_source = scenario_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_s = float(timeout_s)
        self.max_steps = max_steps
        self.binary = Path(binary) if binary is not None else build_engine()
        self.session = None
        self.plan = None
        self.orbital = None
        self.pipeline = None
        self.graph_builder = None
        self.access_builder = None
        self.decoder = None
        self.observation = None
        self.current_step = 0

    def _source(self):
        if isinstance(self.scenario_source, dict):
            return json.loads(json.dumps(self.scenario_source))
        return json.loads(Path(self.scenario_source).read_text())

    def _encode(self, observation):
        bundle = self.pipeline.compute(observation)
        graph = self.graph_builder.build(observation, bundle)
        return self.access_builder.build(observation, bundle), bundle

    def reset(self, seed=None, scenario_override=None):
        self.close()
        self.current_step = 0
        scenario = json.loads(json.dumps(scenario_override)) if scenario_override is not None else self._source()
        if seed is not None:
            scenario["seed"] = int(seed)
        scenario.setdefault("qos", {})
        scenario.setdefault("prediction", {})
        self.plan = prepare(scenario, self.output_dir, class_routing=True, telemetry_v2=True)
        pred = self.plan.get("prediction") or prediction_settings(scenario.get("prediction"))
        self.orbital = None
        if self.plan["topology_source"] == "skyfield_sgp4":
            from constellation.omm import get_satellite_data
            source = self.plan["source_scenario"]
            self.orbital = OrbitalForecaster(
                get_satellite_data(csv_file=self.output_dir / "constellation.csv"),
                source["epoch"], source["links"], source["ground_stations"], pred,
                orbital_start_s=source.get("orbital_start_s", 0),
                topology_step_s=source["step_s"],
            )
        self.pipeline = CausalFeaturePipeline(
            pred, self.orbital, use_queue_forecast=True, use_orbital_forecast=True)
        horizon = float(pred.get("orbital_horizon_s", .5))
        self.graph_builder = GraphFeatureBuilder(orbital_horizon_s=horizon)
        self.access_builder = GroundAccessFeatureBuilder(self.graph_builder)
        self.decoder = AMDDNNPathDecoder()
        self.session = EngineSession(self.binary, self.plan, self.output_dir, timeout_s=self.timeout_s)
        self.session.start()
        kind, obs = self.session.read_observation()
        if kind != "STATE" or obs is None:
            raise EngineProtocolError(f"AM-DDQN expected initial STATE, got {kind}")
        state, _ = self._encode(obs)
        self.observation = obs
        return state, {"observation": obs, "time_s": obs["time_s"]}

    def step(self, action):
        if self.session is None or self.observation is None or self.plan is None:
            raise RuntimeError("AM-DDQN environment must be reset before step()")
        self.current_step += 1
        obs = self.observation
        routes = self.decoder.decode(obs, np.asarray(action, dtype=np.float32))
        validate_routes(routes, obs, require_demands=True)
        reachable = validate_demand_reachability(routes, obs)
        if reachable["omitted_reachable"]:
            raise ValueError(f"AM-DDQN omitted reachable demands: {reachable['omitted_reachable'][:3]}")
        self.graph_builder.commit_routes(routes)
        self.session.send_routes(routes, self.decoder.flow_splits, None)
        kind, next_obs = self.session.read_observation()
        if kind == "DONE" or next_obs is None:
            raise EngineProtocolError("AM-DDQN received DONE without terminal telemetry")
        dt = max(float(next_obs["time_s"]) - float(obs["time_s"]), 1e-9)
        if kind == "TERMINAL":
            done_kind, _ = self.session.read_observation()
            if done_kind != "DONE":
                raise EngineProtocolError(f"Expected DONE after TERMINAL, got {done_kind}")
            self.close()
            state, _ = self._encode(next_obs)
            return state, 0.0, {}, True, False, {
                "observation": next_obs, "time_s": next_obs["time_s"], "dt": dt,
                "terminal_interval": True, "direct_action": self.decoder.last_diagnostics,
                "flow_telemetry": next_obs.get("flow_telemetry", {}),
            }
        state, _ = self._encode(next_obs)
        self.observation = next_obs
        truncated = bool(self.max_steps is not None and self.current_step >= self.max_steps)
        if truncated:
            self.close()
        return state, 0.0, {}, False, truncated, {
            "observation": next_obs, "time_s": next_obs["time_s"], "dt": dt,
            "terminal_interval": False, "direct_action": self.decoder.last_diagnostics,
            "flow_telemetry": next_obs.get("flow_telemetry", {}),
        }

    def close(self):
        if self.session is not None:
            self.session.close()
            self.session = None
        self.observation = None
