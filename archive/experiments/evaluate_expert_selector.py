"""Evaluate a frozen V3 compact expert selector on train or validation scenarios."""
import argparse
import json
from pathlib import Path
import numpy as np
import yaml
import torch

from packet_backend.learning.constraints import ConstraintConfig
from packet_backend.learning.rewards import RewardConfig
from packet_backend.learning.ppo_lagrangian import PPOConfig, PPOLagrangianTrainerV2
from experiments.train_rl import _build_model, _select_device, evaluate_frozen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", choices=("train", "val"), default="val")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    model, obs_mode, _ = _build_model(cfg["model_type"], int(cfg["hidden_dim"]),
                                     float(cfg.get("init_std", 0.15)),
                                     expert_init_prob=float(cfg.get("expert_init_prob", 0.9)))
    device = _select_device(cfg.get("device", "cpu"))
    trainer = PPOLagrangianTrainerV2(model, obs_mode=obs_mode,
                                     config=PPOConfig(**cfg.get("ppo", {})), device=device)
    model.load_state_dict(torch.load(a.checkpoint, map_location=device, weights_only=True))
    manifest = json.loads(a.manifest.read_text())
    entries = manifest["splits"][a.split]
    scenarios = []
    for entry in entries:
        scenario = json.loads(Path(entry["path"]).read_text())
        scenario["_v2_id"], scenario["_v2_family"] = entry["id"], entry["family"]
        scenarios.append(scenario)
    cons = ConstraintConfig(target_ctrl_miss=float(cfg["ppo"]["target_ctrl_miss"]),
                            target_rt_miss=float(cfg["ppo"]["target_rt_miss"]),
                            normalization=cfg.get("constraint_normalization", "fixed_reference"))
    a.output.mkdir(parents=True, exist_ok=True)
    stats = evaluate_frozen(trainer, scenarios, a.output, obs_mode=obs_mode,
                            use_queue_forecast=cfg.get("use_queue_forecast", True),
                            use_orbital_forecast=cfg.get("use_orbital_forecast", True),
                            reward_cfg=RewardConfig(**cfg.get("reward", {})), constraint_cfg=cons,
                            seed_base=None)
    stats.update(split=a.split, checkpoint=str(a.checkpoint),
                 checkpoint_sha256=__import__("hashlib").sha256(a.checkpoint.read_bytes()).hexdigest())
    (a.output / "evaluation.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    print(json.dumps({k: stats[k] for k in ("val_ctrl_on_time_pct", "val_rt_on_time_pct", "val_pdr_pct",
                                            "val_bulk_kbps", "val_pareto_score")}, indent=2))


if __name__ == "__main__":
    main()
