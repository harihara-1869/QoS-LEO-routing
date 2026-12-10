"""Checkpoint registry and manifest verification for learned policies (v1 and v2)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict


SCHEMA_VERSION = "leo_rl_v1"
SUPPORTED_SCHEMAS = ("leo_rl_v1", "leo_rl_v2")


def compute_file_hash(path: Path | str) -> str:
    path = Path(path)
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


class CheckpointRegistry:
    """Manages versioned, hashed checkpoints and validates compatibility."""

    @staticmethod
    def create_manifest(
        checkpoint_path: Path | str,
        architecture: str,
        state_dim: int,
        num_edges: int,
        scenario_compatibility: list[str] | None = None,
        hyperparameters: Dict[str, Any] | None = None,
        weights_mode: str = "frozen",
        *,
        schema_version: str = SCHEMA_VERSION,
        model_type: str | None = None,
        hidden_dim: int = 256,
        use_queue_forecast: bool = True,
        use_orbital_forecast: bool = True,
        factor_baselines: list | None = None,
    ) -> Dict[str, Any]:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
        if schema_version not in SUPPORTED_SCHEMAS:
            raise ValueError(f"Unsupported schema_version: {schema_version}")

        weight_hash = compute_file_hash(checkpoint_path)

        manifest: Dict[str, Any] = {
            "schema_version": schema_version,
            "architecture": architecture,
            "weight_hash": weight_hash,
            "weight_file": checkpoint_path.name,
            "weights_mode": weights_mode,
            "state_dim": state_dim,
            "num_edges": num_edges,
            "encoder_version": "v2_causal_graph" if schema_version == "leo_rl_v2" else "v1_compact_graph",
            "action_space": ("classwise_categorical_causal_experts_v4" if model_type == "compact_expert_v4"
                             else "classwise_causal_expert_bins_v3" if model_type == "compact_expert_v3"
                             else "neuro_symbolic_18factors_v2" if schema_version == "leo_rl_v2"
                             else "neuro_symbolic_potential_v1"),
            "scenario_compatibility": scenario_compatibility or ["walker_200_satellites", "phase5"],
            "hyperparameters": hyperparameters or {},
        }
        if schema_version == "leo_rl_v2":
            manifest.update(
                model_type=model_type or "compact",
                hidden_dim=int(hidden_dim),
                use_queue_forecast=bool(use_queue_forecast),
                use_orbital_forecast=bool(use_orbital_forecast),
                factor_baselines=factor_baselines,
            )

        manifest_path = checkpoint_path.parent / f"{checkpoint_path.stem}.manifest.json"
        tmp = manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2))
        tmp.replace(manifest_path)
        return manifest

    @staticmethod
    def verify_manifest(checkpoint_path: Path | str, scenario_tag: str | None = None) -> Dict[str, Any]:
        checkpoint_path = Path(checkpoint_path)
        manifest_path = checkpoint_path.parent / f"{checkpoint_path.stem}.manifest.json"

        if not manifest_path.exists():
            raise ValueError(f"Missing manifest for checkpoint: {checkpoint_path}")

        manifest = json.loads(manifest_path.read_text())
        if manifest.get("schema_version") not in SUPPORTED_SCHEMAS:
            raise ValueError(f"Incompatible checkpoint schema: {manifest.get('schema_version')}")

        current_hash = compute_file_hash(checkpoint_path)
        if current_hash != manifest.get("weight_hash"):
            raise ValueError(
                f"Checkpoint integrity check failed! Expected {manifest.get('weight_hash')}, got {current_hash}"
            )

        if manifest.get("weights_mode") != "frozen":
            raise ValueError(
                f"Invalid weights mode for evaluation: {manifest.get('weights_mode')}. Must be 'frozen'."
            )

        if scenario_tag:
            compat = manifest.get("scenario_compatibility", [])
            if compat and not any(tag in scenario_tag for tag in compat):
                raise ValueError(f"Checkpoint is not compatible with scenario {scenario_tag}. Allowed: {compat}")

        return manifest
