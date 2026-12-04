"""Causal feature pipeline: computes and caches queue + orbital forecasts once per timestamp."""
from __future__ import annotations

from typing import Any, Dict

from packet_backend.prediction import OrbitalForecaster, QueueForecaster, settings as prediction_settings, unknown_links


class CausalFeaturePipeline:
    """Computes queue and orbital forecasts at most once per observation timestamp.

    Guarantees:
      - Repeated calls at the exact same observation['time_s'] are idempotent (cached).
      - Reset clears all forecaster state and caches between episodes.
      - Supports independent toggles `use_queue_forecast` and `use_orbital_forecast`
        for current-state-only ablations (when disabled, both features AND decoder
        predictions see unknown/disabled forecasts).
    """

    def __init__(
        self,
        prediction_config: dict | None = None,
        orbital_forecaster: OrbitalForecaster | None = None,
        *,
        use_queue_forecast: bool = True,
        use_orbital_forecast: bool = True,
    ):
        self.config = prediction_settings(prediction_config)
        self.orbital = orbital_forecaster if use_orbital_forecast else None
        self.use_queue_forecast = bool(use_queue_forecast)
        self.use_orbital_forecast = bool(use_orbital_forecast)
        self.queue_forecaster = QueueForecaster(self.config) if self.use_queue_forecast else None
        self._cached_time_s: float | None = None
        self._cached_bundle: Dict[str, Any] | None = None

    def reset(self, orbital_forecaster: OrbitalForecaster | None = None) -> None:
        if orbital_forecaster is not None:
            self.orbital = orbital_forecaster if self.use_orbital_forecast else None
        self.queue_forecaster = QueueForecaster(self.config) if self.use_queue_forecast else None
        self._cached_time_s = None
        self._cached_bundle = None

    def compute(self, observation: dict) -> Dict[str, Any]:
        now = float(observation["time_s"])
        if self._cached_time_s is not None and abs(now - self._cached_time_s) <= 1e-12 and self._cached_bundle is not None:
            return self._cached_bundle

        queue_forecasts: dict[tuple[int, int], dict] = {}
        if self.queue_forecaster is not None and observation.get("qos"):
            raw_q = self.queue_forecaster.predict(observation)
            queue_forecasts = {(q["link_id"], q["direction"]): q for q in raw_q}

        orbital_forecasts: dict[int, dict] = {}
        if self.use_orbital_forecast and self.orbital is not None:
            raw_o = self.orbital.predict(observation)
            orbital_forecasts = {f["link_id"]: f for f in raw_o}
        else:
            raw_o = unknown_links(observation)
            orbital_forecasts = {f["link_id"]: f for f in raw_o}

        bundle = {
            "time_s": now,
            "queue_forecasts": queue_forecasts,
            "orbital_forecasts": orbital_forecasts,
            "use_queue_forecast": self.use_queue_forecast,
            "use_orbital_forecast": self.use_orbital_forecast and self.orbital is not None,
        }
        self._cached_time_s = now
        self._cached_bundle = bundle
        return bundle
