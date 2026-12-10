# Repository Consolidation and Validation

## Consolidation

The active project surface now contains the AM-DDQN inference and training modules, trained Linear Q inference, ns-3 backend, conventional routing policies, dashboard, current scenario fixtures, tests, and current documentation. Superseded experiments and legacy research materials were moved under `archive/`; the archive index documents their locations. No checkpoint or historical evaluation was deleted.

Generated Python `__pycache__` directories were removed. The empty legacy `configs/` directory was removed. The large AM-DDQN overload integration smoke output was moved from `runs/smoke/` to `archive/validation/am_ddqn_overload_smoke/` (about 69.5 MB), retaining all source outputs for audit. Live `runs/` retains the ns-3 build cache and dashboard data store.

The production AM-DDQN checkpoint, resumable training state, feature normalizer, architecture, configuration and diagnostics remain under `models/am_ddqn/`; the trained Linear Q checkpoint remains under `models/linear_q/`. Protected historical runs and raw comparative evaluation remain under `archive/`. The held-out confirmation limitation is described in the technical report; no new training or confirmation evaluation was done during consolidation.

## Validation record

- Production Docker image, frontend production bundle and pinned ns-3.44 integration build succeeded.
- Active Python test discovery: 110 tests, with one calibration test skipped because raw LENS trace inputs are not included in the container. Three dashboard API tests were separately rerun in a test container with the development-only `httpx` dependency and passed.
- Frontend Vitest suite: 7 tests passed; TypeScript/Vite production build succeeded.
- A five-second AM-DDQN overload scenario ran on ns-3.44 with the selected checkpoint. Telemetry showed neural Q-values and actions, installed primary/alternate route variants, observed alternate-path packets, and zero scheduler-mode update commands; `hybrid_edf_drr` remained active.
- Checkpoint copies and the protected model package were SHA-256 checked against the historical V2.2 source.

See [README.md](README.md) for launch and reproduction commands, [results/AM-DDQN/RESULTS.md](results/AM-DDQN/RESULTS.md) for comparative metrics, and [archive/README.md](archive/README.md) for the preservation index.
