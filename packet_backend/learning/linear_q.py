"""Trained Linear Q-learning routing policy."""
import json
from pathlib import Path
import numpy as np

from packet_backend.learning.features import COMPACT_FEAT_DIM, GraphFeatureBuilder, NeuroSymbolicFactorDecoder


# Seven calibrated valid routing factor presets (3 classes x 6 factors:
# [prop_w, curr_q_w, pred_q_w, orbital_risk_s, recent_loss_s, switch_s])
LINEAR_Q_PRESETS = np.array([
    # 0: propagation-focused
    [[1.0, 0.1, 0.0, 0.01, 0.01, 0.002]] * 3,
    # 1: light queue-aware
    [[1.0, 0.5, 0.25, 0.02, 0.02, 0.005]] * 3,
    # 2: balanced predictive
    [[1.0, 1.0, 0.5, 0.03, 0.05, 0.005]] * 3,
    # 3: aggressive queue avoidance for BULK, fast path for CONTROL/RT
    [
        [1.2, 0.5, 0.2, 0.03, 0.05, 0.005],
        [1.0, 1.0, 0.5, 0.04, 0.08, 0.005],
        [0.8, 2.5, 1.5, 0.03, 0.10, 0.005],
    ],
    # 4: loss-averse
    [[1.0, 1.0, 0.5, 0.04, 0.25, 0.005]] * 3,
    # 5: low-churn / high-hysteresis
    [[1.0, 1.0, 0.5, 0.03, 0.05, 0.025]] * 3,
    # 6: orbital-proactive
    [[1.0, 1.0, 0.5, 0.12, 0.05, 0.005]] * 3,
], dtype=np.float32)


class LinearQPolicy:
    """Genuine semi-gradient Linear Q-learning over 7 valid routing factor presets.

    Q_theta(s, a) = theta_a^T [s, 1], with epsilon-greedy exploration during training,
    deterministic argmax during evaluation, and TD(0) semi-gradient updates.
    """

    def __init__(
        self,
        state_dim: int = COMPACT_FEAT_DIM,
        num_actions: int = len(LINEAR_Q_PRESETS),
        lr: float = 0.01,
        gamma: float = 0.99,
        epsilon: float = 0.2,
        seed: int = 42,
        weight_file: Path | str | None = None,
        orbital_forecaster=None,
        prediction_config: dict | None = None,
    ):
        self.name = "packet_backend.learning.linear_q"
        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        # Weights shape: (num_actions, state_dim + 1)
        self.weights = np.zeros((self.num_actions, self.state_dim + 1), dtype=np.float32)
        self.orbital = orbital_forecaster
        self.prediction_config = prediction_config or {}
        self.feature_builder = GraphFeatureBuilder(
            orbital_horizon_s=float(self.prediction_config.get("orbital_horizon_s", 0.5)),
            preserve_legacy_udp_byte_feature=True,
        )
        self.decoder = NeuroSymbolicFactorDecoder(
            orbital_horizon_s=float(self.prediction_config.get("orbital_horizon_s", 0.5))
        )
        self.last_diagnostics = {}
        self.checkpoint_path = Path(weight_file) if weight_file is not None else None
        if self.checkpoint_path is not None:
            self.load(self.checkpoint_path)
            if prediction_config is not None and (
                self.state_dim != COMPACT_FEAT_DIM or self.num_actions != len(LINEAR_Q_PRESETS)
            ):
                raise ValueError(f"Incompatible Linear Q routing checkpoint: {self.checkpoint_path}")
            self.weights.setflags(write=False)

    def reset(self) -> None:
        self.feature_builder.reset()
        self.decoder.reset()
        self.last_diagnostics.clear()
        if hasattr(self, "_pipeline"):
            self._pipeline.reset()

    def q_values(self, state: np.ndarray) -> np.ndarray:
        s = np.asarray(state, dtype=np.float32).reshape(self.state_dim)
        feat = np.concatenate([s, np.array([1.0], dtype=np.float32)])
        return self.weights @ feat

    def select_action(self, state: np.ndarray, deterministic: bool = True, valid_mask: np.ndarray | None = None) -> int:
        q = self.q_values(state).copy()
        if valid_mask is not None:
            valid = np.asarray(valid_mask, dtype=bool)
            q[~valid] = -np.inf
        else:
            valid = np.ones(self.num_actions, dtype=bool)

        if not deterministic and self.rng.random() < self.epsilon:
            choices = np.flatnonzero(valid)
            return int(self.rng.choice(choices))
        return int(np.argmax(q))

    def td_update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
        next_valid_mask: np.ndarray | None = None,
    ) -> float:
        s = np.asarray(state, dtype=np.float32).reshape(self.state_dim)
        feat = np.concatenate([s, np.array([1.0], dtype=np.float32)])
        q_sa = float(np.dot(self.weights[action], feat))
        if terminated:
            target = float(reward)
        else:
            q_next = self.q_values(next_state).copy()
            if next_valid_mask is not None:
                q_next[~np.asarray(next_valid_mask, dtype=bool)] = -np.inf
            target = float(reward) + self.gamma * float(np.max(q_next))
        td_error = target - q_sa
        # Semi-gradient step with bounded norm update
        step = np.clip(self.lr * td_error * feat, -1.0, 1.0)
        self.weights[action] += step
        return float(td_error)

    def __call__(self, observation: dict) -> dict[tuple[int, int, int], int]:
        from packet_backend.learning.feature_pipeline import CausalFeaturePipeline
        if not hasattr(self, "_pipeline") or self._pipeline is None:
            self._pipeline = CausalFeaturePipeline(self.prediction_config, self.orbital)
        bundle = self._pipeline.compute(observation)
        g = self.feature_builder.build(observation, bundle)
        from time import perf_counter
        start = perf_counter()
        action = self.select_action(g["compact_vec"], deterministic=True)
        self.inference_seconds = perf_counter() - start
        factors = LINEAR_Q_PRESETS[action]
        routes = self.decoder.decode(observation, factors, bundle, g["recent_loss_by_dir"])
        self.feature_builder.commit_routes(routes)
        self.last_diagnostics = {"preset_action": action, "fallback_triggered": False}
        return routes

    def save(self, path: Path | str, *, weights_mode: str = "frozen") -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "state_dim": self.state_dim,
            "num_actions": self.num_actions,
            "lr": self.lr,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "seed": self.seed,
            "weights_mode": weights_mode,
            "weights": self.weights.tolist(),
        }
        encoded = json.dumps(payload, indent=2)
        path.write_text(encoded)
        return path

    def load(self, path: Path | str) -> None:
        data = json.loads(Path(path).read_text())
        state_dim, actions = data.get("state_dim"), data.get("num_actions")
        weights = np.asarray(data["weights"], dtype=np.float32)
        if (data.get("weights_mode") != "frozen"
                or not isinstance(state_dim, int) or state_dim <= 0
                or not isinstance(actions, int) or actions <= 0
                or weights.shape != (actions, state_dim + 1)
                or not np.isfinite(weights).all()):
            raise ValueError(f"Incompatible Linear Q checkpoint: {path}")
        self.state_dim = state_dim
        self.num_actions = actions
        self.weights = weights

