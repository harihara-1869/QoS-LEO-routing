# Research archive

This folder preserves the superseded work moved out of the active AM-DDQN project surface. Files were moved, not deleted. Paths under `archive/runs/` retain their original run-directory names and full packet-level artifacts; `archive/evaluations/` contains the historical matched confirmation benchmark used to build the active AM-DDQN comparison tables. Use the raw source outputs there to audit consolidated metrics.

## Contents

- `runs/realtime_split_dqn_v22/`: the protected V2.2 staged training, resumable states, histories and checkpoint-preservation package. The deployed copy is separately hash-verified under `models/am_ddqn/`.
- `evaluations/final_realtime_split_dqn/confirmation/`: five confirmation scenarios × conventional, trained/fixed split and historical candidate runs. The selected AM-DDQN source checkpoint is identified by SHA-256 in `results/AM-DDQN/checkpoint_verification.json`.
- `runs/compact_access_v2/`, `runs/nscrpo_finalization/`, `runs/v2_pilot/`, and archived `configs/`: compact NS-CRPO V1/V2 studies and their pilots.
- `runs/v2_final/`, `runs/v3_pilot/` through `runs/v6_rt_gate_dqn_seed42/`: heuristic-selection and related experimental policy studies.
- `runs/realtime_split_dqn_seed62/`, `_extension/`, `realtime_split_dqn_v2/`, `realtime_split_dqn_v23/`, `realtime_split_rl_seed61/`, `realtime_split_headroom/`: earlier or unsuccessful splitting/RL experiments. These are not selectable production policies.
- `runs/v7_*`, `runs/v7_direct_*`, `runs/v7_scheduler_*`: multi-action direct-control and scheduler investigations; no variant replaces the selected model.
- Remaining `runs/` entries preserve comparison, smoke, diagnostics, caches, and prior research outputs by their original folder name.
- `sources/packet_backend_learning/`: superseded PPO-Lagrangian, NS-CRPO, direct-control, heuristic-selector, and older split decoders. Shared active features, AM-DDQN, forwarding tools and trained Linear Q remain outside the archive.
- `experiments/`: obsolete experiment scripts, evaluation runners, plotters and prompts. Production scripts are in the root `experiments/` package.
- `configs/`, `scenarios/`, `tests/`, `results/`, and `documentation/`: old configurations, scenario sets, model-specific tests, results and research notes.


## Active project files

The production model is `models/am_ddqn/checkpoint.pt`; the policy registry includes only `am_ddqn` and trained `linear_q`. Conventional policies remain available from `packet_backend/controller.py`. The untrained Compact NS-CRPO entry and older experimental policies are not in the API/UI policy list or controller registry.

To rebuild summary tables from the archived benchmark, run `python experiments/build_am_ddqn_results.py` from the repository root. To render active figures, run `python experiments/plot_am_ddqn_results.py`. The archived packet logs are intentionally excluded from Docker build context; they remain available in the workspace for audit and full historical reprocessing.

