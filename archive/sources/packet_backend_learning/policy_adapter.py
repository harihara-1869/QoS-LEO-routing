"""Policy adapter exposing trained v1 and v2 learned models through the standard controller interface."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
import numpy as np

from packet_backend.controller import congestion_routes, selected_checkpoint, validate_routes
from packet_backend.learning.encoder import GraphObservationEncoder, NeuroSymbolicTreeDecoder
from packet_backend.learning.feature_pipeline import CausalFeaturePipeline
from packet_backend.learning.graph_encoder import (
    COMPACT_FEAT_DIM,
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
from packet_backend.learning.expert_selector import ExpertRoutingCommittee
from packet_backend.learning.registry import CheckpointRegistry

try:
    import torch
    from packet_backend.learning.models import NeuroSymbolicActorCritic
    from packet_backend.learning.graph_models import (
        CompactActorCritic,
        CompactExpertCategoricalActorCritic,
        CorrectedMLPActorCritic,
        GNNActorCritic,
        collate_graph_batch,
    )
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class LearnedPolicy:
    """Callable policy wrapper for offline-trained frozen NS-CRPO v1/v2 models."""

    def __init__(
        self,
        checkpoint_path: Path | str,
        prediction_config: dict | None = None,
        orbital_forecaster=None,
        device: str = "cpu",
        strict: bool = True,
        name: str | None = None,
        compact_only: bool = False,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.prediction_config = prediction_config or {}
        self.orbital = orbital_forecaster
        self.device = device
        self.strict = strict
        self.name = name or f"learned.nscrpo.{self.checkpoint_path.stem}"
        self.last_diagnostics = {}
        self.fallback_count = 0
        self.access_builder = None
        self.expert_router = None

        self.manifest = CheckpointRegistry.verify_manifest(self.checkpoint_path)
        self.schema_version = self.manifest.get("schema_version", "leo_rl_v1")

        compact_types = {"compact": COMPACT_FEAT_DIM, "compact_access_v2": 51,
                         "compact_expert_v3": 51, "compact_expert_v4": 51}
        selected_type = self.manifest.get("model_type", "compact")
        if compact_only and (
            self.schema_version != "leo_rl_v2"
            or selected_type not in compact_types
            or self.manifest.get("state_dim") != compact_types.get(selected_type)
            or self.manifest.get("weights_mode") != "frozen"
        ):
            raise ValueError(f"Expected a frozen Compact NS-CRPO v2 checkpoint: {checkpoint_path}")

        if not HAS_TORCH:
            raise ImportError("PyTorch is required to run LearnedPolicy inference.")

        state_dict = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)

        if self.schema_version == "leo_rl_v1":
            state_dim = self.manifest["state_dim"]
            num_edges = self.manifest["num_edges"]
            self.model_type = "legacy_v1"
            self.encoder = GraphObservationEncoder()
            self.decoder = NeuroSymbolicTreeDecoder()
            self.model = NeuroSymbolicActorCritic(state_dim=state_dim, num_edges=num_edges).to(self.device)
            self.model.load_state_dict(state_dict)
            self.model.eval().requires_grad_(False)
            self.pipeline = None
            self.graph_builder = None
            self.factor_decoder = None
            self.baselines = None
        else:
            self.model_type = self.manifest.get("model_type", "compact")
            hidden_dim = int(self.manifest.get("hidden_dim", 128))
            use_q = bool(self.manifest.get("use_queue_forecast", True))
            use_o = bool(self.manifest.get("use_orbital_forecast", True))
            raw_base = self.manifest.get("factor_baselines")
            self.baselines = (
                DEFAULT_FACTOR_BASELINES.copy()
                if raw_base is None
                else np.asarray(raw_base, dtype=np.float32).reshape(3, 6)
            )
            orb_h = float(self.prediction_config.get("orbital_horizon_s", 0.5))
            self.pipeline = CausalFeaturePipeline(
                self.prediction_config,
                self.orbital,
                use_queue_forecast=use_q,
                use_orbital_forecast=use_o,
            )
            # Frozen V1–V6 checkpoint state preprocessing stays compatible
            # with the features those checkpoints were trained on.
            self.graph_builder = GraphFeatureBuilder(
                orbital_horizon_s=orb_h, preserve_legacy_udp_byte_feature=True)
            self.expert_router = None
            if self.model_type in ("compact_access_v2", "compact_expert_v3", "compact_expert_v4"):
                self.access_builder = GroundAccessFeatureBuilder(self.graph_builder)
                if self.model_type in ("compact_expert_v3", "compact_expert_v4"):
                    linear_checkpoint = selected_checkpoint("linear_q")
                    self.expert_router = ExpertRoutingCommittee(self.prediction_config, self.orbital,
                                                                 linear_checkpoint)
                    self.factor_decoder = None
                else:
                    self.factor_decoder = GroundAccessRoutingDecoder()
            else:
                self.factor_decoder = NeuroSymbolicFactorDecoder(orbital_horizon_s=orb_h, baselines=self.baselines)
            self.encoder = GraphObservationEncoder()
            self.decoder = NeuroSymbolicTreeDecoder()

            if self.model_type == "compact_expert_v4":
                self.model = CompactExpertCategoricalActorCritic(
                    state_dim=int(self.manifest["state_dim"]), hidden_dim=hidden_dim).to(self.device)
            elif self.model_type in ("compact", "compact_access_v2", "compact_expert_v3"):
                action_dim = 3 if self.model_type == "compact_expert_v3" else 18
                self.model = CompactActorCritic(
                    state_dim=int(self.manifest["state_dim"]),
                    action_dim=action_dim,
                    hidden_dim=hidden_dim,
                ).to(self.device)
            elif self.model_type == "gnn":
                self.model = GNNActorCritic(hidden_dim=hidden_dim).to(self.device)
            elif self.model_type == "corrected_mlp":
                self.model = CorrectedMLPActorCritic(
                    state_dim=int(self.manifest["state_dim"]),
                    num_edges=int(self.manifest["num_edges"]),
                    hidden_dim=hidden_dim,
                ).to(self.device)
            else:
                raise ValueError(f"Unknown model_type in manifest: {self.model_type}")

            self.model.load_state_dict(state_dict)
            self.model.eval().requires_grad_(False)

    def reset(self) -> None:
        self.decoder.reset()
        if self.pipeline is not None:
            self.pipeline.reset(self.orbital)
        if self.graph_builder is not None:
            self.graph_builder.reset()
        if self.factor_decoder is not None:
            self.factor_decoder.reset()
        if self.expert_router is not None:
            self.expert_router.reset()
        if self.access_builder is not None:
            self.access_builder.reset()
        self.last_diagnostics.clear()
        self.fallback_count = 0

    def __call__(self, observation: dict) -> dict[tuple[int, int, int], int]:
        try:
            if self.schema_version == "leo_rl_v2" and "flow_telemetry" not in observation:
                raise ValueError("V2 NS-CRPO requires LEO6 flow telemetry")
            if self.schema_version == "leo_rl_v1":
                orbital_forecasts = {}
                if self.orbital:
                    raw_forecasts = self.orbital.predict(observation)
                    orbital_forecasts = {f["link_id"]: f for f in raw_forecasts}
                flat_state = self.encoder.encode(observation, orbital_forecasts)
                state_tensor = torch.from_numpy(flat_state).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    action, _, v_primal, c_ctrl, c_rt = self.model.get_action(state_tensor, deterministic=True)
                    potentials_flat = action.squeeze(0).cpu().numpy()
                    num_edges = len(observation["links"])
                    potentials = potentials_flat[: num_edges * 3].reshape((num_edges, 3))
                routes = self.decoder.decode(observation, potentials, orbital_forecasts)
                self.last_diagnostics = {
                    "v_primal": float(v_primal.item()),
                    "cost_control_est": float(c_ctrl.item()),
                    "cost_realtime_est": float(c_rt.item()),
                    "model_hash": self.manifest["weight_hash"][:12],
                    "fallback_triggered": False,
                }
                validate_routes(routes, observation)
                return routes

            # v2 causal pipeline
            assert self.pipeline is not None and self.graph_builder is not None
            bundle = self.pipeline.compute(observation)
            if self.model_type == "corrected_mlp":
                flat_state = self.encoder.encode(observation, bundle["orbital_forecasts"])
                state_t = torch.from_numpy(flat_state).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    _, action, _, vp, vc, vr, vb = self.model.get_action(state_t, deterministic=True)
                    potentials_flat = action.squeeze(0).cpu().numpy()
                    num_edges = len(observation["links"])
                    potentials = potentials_flat[: num_edges * 3].reshape((num_edges, 3))
                routes = self.decoder.decode(observation, potentials, bundle["orbital_forecasts"])
            else:
                g = self.graph_builder.build(observation, bundle)
                if self.model_type == "gnn":
                    inp = collate_graph_batch([g], device=self.device)
                else:
                    compact_state = (self.access_builder.build(observation, bundle)
                                     if self.model_type in ("compact_access_v2", "compact_expert_v3", "compact_expert_v4") and self.access_builder is not None
                                     else g["compact_vec"])
                    inp = torch.from_numpy(compact_state).unsqueeze(0).to(self.device)
                inference_start = perf_counter()
                with torch.inference_mode():
                    _, u, _, vp, vc, vr, vb = self.model.get_action(inp, deterministic=True)
                    u_np = u.squeeze(0).cpu().numpy()
                self.inference_seconds = perf_counter() - inference_start
                if not np.isfinite(u_np).all():
                    raise ValueError("Non-finite model action")
                if self.model_type in ("compact_expert_v3", "compact_expert_v4"):
                    assert self.expert_router is not None
                    routes = self.expert_router.decode(observation, u_np)
                    factors = None
                elif self.model_type == "compact_access_v2":
                    assert self.factor_decoder is not None
                    factors = map_access_latent_to_factors(u_np)
                    routes = self.factor_decoder.decode(observation, factors)
                else:
                    assert self.factor_decoder is not None
                    factors = map_latent_to_factors(u_np, baselines=self.baselines)
                    routes = self.factor_decoder.decode(observation, factors, bundle, g["recent_loss_by_dir"])
                self.graph_builder.commit_routes(routes)

            validate_routes(routes, observation)
            self.last_diagnostics = {
                "v_primal": float(vp.item()),
                "cost_control_est": float(vc.item()),
                "cost_realtime_est": float(vr.item()),
                "cost_bulk_est": float(vb.item()),
                "model_hash": self.manifest["weight_hash"][:12],
                "model_type": self.model_type,
                **({"routing_factors": factors.tolist()} if factors is not None and self.model_type != "corrected_mlp" else {}),
                **(self.expert_router.last_diagnostics if self.expert_router is not None else {}),
                "fallback_triggered": False,
            }
            return routes

        except Exception as exc:
            if self.strict:
                raise RuntimeError(f"NS-CRPO inference failed: {exc}") from exc
            self.fallback_count += 1
            fallback_routes = congestion_routes(observation)
            expanded = {(c, s, d): nxt for c in range(3) for (s, d), nxt in fallback_routes.items()}
            self.last_diagnostics = {
                "fallback_triggered": True,
                "fallback_reason": str(exc),
                "fallback_count": self.fallback_count,
            }
            return expanded
