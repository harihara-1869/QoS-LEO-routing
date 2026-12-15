# APOGEE — Predictive QoS Routing for LEO Networks

APOGEE is a local research simulator and Mission Control web app for studying routing in moving low Earth orbit satellite networks. Design a constellation and ground stations, configure mixed traffic, launch a packet simulation, inspect live metrics, and replay or compare saved runs from one browser application.

The system combines Skyfield/SGP4 orbital geometry, a compiled **ns-3 packet engine**, Python routing policies, and a React/Three.js dashboard. The packet engine owns forwarding, queues, transport and simulated time. The browser displays its observations; it does not simulate network outcomes.

**Current state:** the packet engine (`LEO4`/`LEO5`/`LEO5E`/`LEO6`), QoS scheduler (DRR + hybrid EDF/DRR modes), predictive heuristics, Mission Control dashboard, LENS empirical ground-access calibration (Phase 6 `v1.1.0`), the Neuro-Symbolic Constrained RL pipeline (`NS-CRPO`, Phase 5), and the merged RL-training policies (adaptive multipath `AM-DDQN` and trained `linear_q`) are implemented. Multi-seed evaluation, large-scale tests and ablations are summarized in [RESULTS.md](RESULTS.md); see [docs/REMAINING_WORK.md](docs/REMAINING_WORK.md) for the maintained checklist.

## Research

The research question is whether **short-horizon link-availability forecasts, queue forecasts, class-specific service safeguards, and learned routing** improve routing during congestion and handovers without sacrificing Bulk service.

The current implementation provides:

- **Control, Realtime and Bulk** traffic, weighted byte deficit round robin, reserved class queue slots and explicit service targets, plus optional `hybrid_edf_drr`/`packet_edf_drr` deadline-aware schedulers.
- Ten routing policies: six non-learned heuristics (`propagation`, `congestion`, `qos_current`, `lifetime`, `queue_forecast`, `predictive`) plus `simpler_rl`, frozen-weight PPO-Lagrangian `ns_crpo`, trained `linear_q`, and frozen Double-DQN adaptive multipath `am_ddqn`.
- Model-based orbital prediction (`OrbitalForecaster`) and an EWMA queue forecast (`QueueForecaster`) that refresh causally during execution without reading future schedules.
- Matched scenarios, seeds, manifests and result hashes; deadline success, delivered-packet latency, goodput, fairness, service gaps, route churn and forecast-error measurements.
- Finite terminal/beam budgets, acquisition outages, attachment hysteresis/dwell, configurable gateway transit, Vallado SGP4 vector checks, and an empirical LENS ground-access calibration profile (`calibrations/lens_victoria_seattle_v1.json`).
- Exact per-packet deadline/out-of-order accounting in `LEO6` telemetry, per-flow multipath route variants, and strict engine protocol sessions (`EngineSession`).

Link rates and terminal parameters in the stress fixtures are experimental assumptions; `lens_victoria_seattle_v1` calibrates only aggregate endpoint access delay, jitter, and directional loss on a `10×20` Walker proxy rather than internal operator routing. The recorded handover case improves Realtime outcomes under predictive routing, while the 50 ms Control target remains mostly infeasible. Increased total delivery alone does not establish QoS success or a general policy advantage.

The candidate contribution is the evaluated combination of forecasts, service safeguards, and loop-free learned routing (`NS-CRPO`, `SimplerRL`, and the merged AM-DDQN multipath controller). Using PPO, DQN, ns-3 or queue-aware routing alone is not a novelty claim. Learned policies train offline and use **frozen weights for evaluation**; continuous online learning is outside the current scope.

## Merged RL-training functionality (`RL_training` → `main`)

The integration preserves main's LENS `v1.1.0` calibration and NS-CRPO/SimplerRL pipeline while adding the RL-training branch's active learned controller and engine extensions:

- **AM-DDQN** (`models/am_ddqn/checkpoint.pt`, 9,925 parameters, SHA-256 verified): selects a Realtime alternate-path share (0/25/50/75%) while Control/Bulk keep the QoS Current tree. Frozen checkpoint, normalizer, architecture and resumable state live under `models/am_ddqn/`; the hash registry is `models/policy_registry.json`.
- **Trained Linear Q-learning** baseline (`models/linear_q/checkpoint.json`): selects among seven calibrated routing-factor presets using compact causal graph features.
- **LEO5E/LEO6 engine protocol**: deadline-aware scheduler modes, flow route variants/multipath splits, terminal per-flow telemetry, `INJECT` runtime messages, and the shared strict `EngineSession`. Legacy `LEO4`/`LEO5` plans and main's `NS-CRPO`/`SimplerRL` policies continue to work unchanged.
- **Causal feature pipeline** for compact access/path features (`packet_backend/learning/features.py`, `access_features.py`, `multipath.py`, `feature_pipeline.py`), plus scenario splits (`scenarios/v2_splits/`) and training/evaluation CLIs (`experiments/train_am_ddqn.py`, `generate_scenarios.py`, `build_am_ddqn_results.py`, `plot_am_ddqn_results.py`).
- **Dashboard/CLI support** for learned checkpoints, runtime message injection and learned-routing diagnostics, alongside calibration discovery.
- Historical confirmation summaries are in [results/AM-DDQN/RESULTS.md](results/AM-DDQN/RESULTS.md). The RL branch's large raw evaluation archive is intentionally not copied into `main`.

For full technical details, see the [AM-DDQN report](AM_DDQN_TRAINING_AND_EVALUATION.md), [LENS calibration report](docs/research/CALIBRATION_REPORT.md), [current fidelity/results](docs/research/FIDELITY.md), [research scope](docs/research/RESEARCH_SCOPE.md), and [merged results](RESULTS.md).

## Setup

Run all commands from the repository root.

### Recommended: Docker

Install Docker with Compose, then run:

```bash
docker compose up --build
```

Open **http://localhost:8080**. Installations with the standalone launcher can use `docker-compose up --build`.

The first build needs internet access. Once built, `docker compose up --no-build` starts with local assets and bundled recorded runs. Stop with Ctrl+C or `docker compose down`; history persists under `runs/dashboard/` through the host `runs/` mount.

- `LEO_DASHBOARD_PORT` changes the local port; `LEO_RUNS_DIR` changes the run directory mount.
- `LEO_NS_CRPO_CHECKPOINT` / `LEO_LINEAR_Q_CHECKPOINT` optionally override learned checkpoints.
- Only `127.0.0.1` is published by default. The app is intended for a single local user.
- The pinned packet engine runs in Linux x86_64 containers. Apple Silicon requires emulation. Linux container execution is verified; Windows/macOS host walkthroughs are still assigned work.
- Keep the mounted run directory writable. Linux users can set the container UID/GID with a Compose override to retain host ownership of generated files.

The same image supports command-line experiments without opening a second web service:

```bash
docker compose run --rm --no-deps mission-control python -m experiments.run --scenario scenarios/phase5/normal.json --policy predictive --output runs/example
```

### Native development: Linux x86_64

Use Python 3.12, a C++20-capable `g++`, and Node.js 24. Keep ns-3 in a separate environment from the orbital/API dependencies:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements/dev.txt
.venv/bin/pip install -r requirements/learning.txt
python3.12 -m venv .venv-ns3
.venv-ns3/bin/pip install -r requirements/ns3.txt
npm ci --prefix web
npm run build --prefix web
.venv/bin/python -m dashboard
```

Open **http://127.0.0.1:8000**. For hot reload, run `npm run dev --prefix web` in another terminal and use the Vite URL. `LEO_NS3_PYTHON` can select another pinned ns-3 environment. The first packet run compiles the adapter into `runs/build/`; set `LEO_BUILD_DIR` to redirect that cache when `runs/` is read-only.

Requirements are separated by purpose: `requirements/base.txt` for orbital dependencies, `ns3.txt` for the engine, `dashboard.txt` for the app, `learning.txt` for PyTorch/RL, `evaluation.txt` for plotting, and `dev.txt` for development/API tests. The old OpenGL and route-feasibility workflows are retired.

## Working with the simulator

1. **Design:** open Constellation Studio, choose a preset, edit orbital parameters, stations, links and traffic, then generate a preview. Preview uses the backend orbital model and has no packet-performance metrics.
2. **Run:** launch with any registered policy (heuristics or frozen learned checkpoints). The job freezes its configuration; additional jobs queue. Engine pause/resume acts at a control boundary. Pause view/Catch up affects presentation only.
3. **Inspect:** follow simulation time separately from wall time. UDP generated = delivered + dropped + in-flight. Latency describes delivered packets; deadline success includes resolved failures and censors not-yet-due outcomes. TCP contributes application bytes to goodput, not UDP datagram counts.
4. **Revisit:** open the Run Library, import existing packet-run artifacts or bundles, replay, seek to events, bookmark a cursor, compare matched runs, and export results. Two real matched runs are bundled for offline demonstrations.

Closing the browser leaves the worker running. Reopening reconnects; shutting down the app interrupts unfinished work and retains its recorded artifacts. Run only one API/supervisor against a run-data directory at a time.

For CLI experiments:

```bash
.venv/bin/python -m experiments.run --scenario scenarios/phase5/normal.json --policy predictive --calibration lens_victoria_seattle_v1 --output runs/normal-predictive
.venv/bin/python -m experiments.run --scenario scenarios/v2_splits/val/val_004_overload.json --policy am_ddqn --output runs/am_ddqn-overload
.venv/bin/python -m experiments.run --scenario scenarios/v2_splits/val/val_004_overload.json --policy linear_q --output runs/linear_q-overload
.venv/bin/python -m experiments.compare_baselines --case all --output runs/baselines
.venv/bin/python -m experiments.compare_predictive --scenario scenarios/phase5/normal.json --policies propagation congestion qos_current predictive --output runs/comparison
.venv/bin/python -m experiments.train_rl --scenario scenarios/phase5/normal.json --episodes 40 --output-dir runs/learning_nscrpo
.venv/bin/python -m experiments.compare_all --scenario scenarios/phase5/normal.json --output runs/full_comparison
.venv/bin/python -m experiments.calibrate
.venv/bin/python -m experiments.fidelity --quick
```

Each packet run writes the source/prepared scenario, packet results, raw events, controller history, status and a provenance manifest. Dashboard runs also record viewer telemetry and replay data. `runs/` is generated and gitignored; archived evidence under `docs/evidence/`, trained checkpoints under `results/` and `models/`, frozen calibrations under `calibrations/`, and the bounded LENS subset under `data/measurements/lens/` are retained. Historical hashes identify their original source paths/revisions and are not rewritten by cleanup.

See the [packet contract](docs/architecture/PACKET_BACKEND.md), [QoS definitions](docs/architecture/QOS.md), [predictive routing](docs/architecture/PREDICTIVE_ROUTING.md), [LENS calibration report](docs/research/CALIBRATION_REPORT.md), [AM-DDQN report](AM_DDQN_TRAINING_AND_EVALUATION.md), and [dashboard guide](docs/dashboard/GUIDE.md).

## Phase-wise progress

| Phase | State | Reference |
| --- | --- | --- |
| 1 — Foundation and engine selection | Completed foundation; useful geometry retained, original viewer/headless workflow retired | [Foundation history](docs/archive/PHASE1_FOUNDATION.md), [engine decision](docs/archive/PACKET_ENGINE_DECISION.md) |
| 2 — Packet/network behavior | Implemented: ns-3 forwarding, bounded queues, failures, runtime routing and controlled TCP cases | [Packet contract](docs/architecture/PACKET_BACKEND.md), [validation record](docs/archive/PHASE2_VALIDATION.md) |
| 3 — QoS and conventional baselines | Implemented: class scheduling/workloads and matched comparisons | [QoS contract/evidence](docs/architecture/QOS.md) |
| 4 — Predictive routing | Implemented: orbital/queue forecasts, class routing, safeguards and forecast scoring | [Predictive routing](docs/architecture/PREDICTIVE_ROUTING.md), [fidelity refinement](docs/research/FIDELITY.md) |
| 4.5 — Mission Control | Frontend, indexed replay, calibration launch support, learned-policy selection, runtime messages and local integration implemented | [Dashboard guide](docs/dashboard/GUIDE.md), [release checklist](docs/REMAINING_WORK.md#dashboard-release-gate) |
| 5 — Learned controller | Implemented: `NS-CRPO` PPO-Lagrangian, `SimplerRL`, merged `AM-DDQN` multipath and trained `linear_q`; see [results](RESULTS.md) | [AM-DDQN report](AM_DDQN_TRAINING_AND_EVALUATION.md), [learning handoff](docs/research/LEARNING_HANDOFF.md) |
| 6 — Measurement calibration | Implemented (`v1.1.0` LENS Victoria→Seattle IRTT trace, chronological splits, `LEO5` channel model, robust tail/loss calibration, `w1–w5` benchmark) | [Calibration report](docs/research/CALIBRATION_REPORT.md), [research scope](docs/research/RESEARCH_SCOPE.md) |
| 7 — Research evaluation | Multi-seed matched comparisons, large-scale topology tests and ablations recorded in [RESULTS.md](RESULTS.md) | [Results](RESULTS.md), [research/evaluation ownership](docs/REMAINING_WORK.md#person_4--calibration-and-research-evaluation) |
| 8 — Research demonstration/submission | App replay, presentation and technical handoff docs exist; final calibrated/learned result package remains | [Remaining work](docs/REMAINING_WORK.md), [mentor walkthrough](docs/dashboard/GUIDE.md#mentor-walkthrough-35-minutes) |

## Remaining work

The maintained checklist, dependencies and acceptance evidence are in **[docs/REMAINING_WORK.md](docs/REMAINING_WORK.md)**.

## Repository layout

```text
constellation/   OMM inputs, topology, terminals and physical snapshots
packet_backend/  Compiled ns-3 engine (LEO4/LEO5/LEO5E/LEO6), routing/forecasting, scheduling, calibration, and learning/ (NS-CRPO, SimplerRL, AM-DDQN, Linear Q)
experiments/     CLI runners, baseline/all comparisons, RL training, LENS ingestion/calibration and result builders
calibrations/    Frozen SHA-256 verified calibration profiles (lens_victoria_seattle_v1.json)
data/            Bounded public measurement trace and chronological splits (LENS IRTT)
models/          Hash-verified frozen checkpoints (AM-DDQN, Linear Q) and policy registry
results/         Trained NS-CRPO checkpoints, manifests, training curves, and AM-DDQN summaries/figures
dashboard/       Local API, worker supervision, telemetry and persistent history
web/             Browser application, local assets and frontend tests
scenarios/       Controlled regression fixtures, congested orbital cases and v2 train/val/test splits
tests/           Packet, geometry, fidelity, prediction, calibration, learning, protocol and API tests
tools/           Acceptance-evidence recording utilities
requirements/    Pinned dependencies by runtime responsibility (base, ns3, dashboard, learning, evaluation, dev)
docs/            Documentation index, roadmap, contracts, research reports, archive and evidence
runs/            Generated experiments, build cache and dashboard history (ignored)
```

## Verification

```bash
.venv/bin/python -m unittest discover -s tests -v
npm test --prefix web
npm run build --prefix web
```

Browser tests require the app to be running and an installed Chromium:

```bash
npm exec --prefix web -- playwright install chromium
LEO_TEST_URL=http://127.0.0.1:8080 npm run test:browser --prefix web
LEO_TEST_URL=http://127.0.0.1:8080 npm run test:compatibility --prefix web
LEO_TEST_URL=http://127.0.0.1:8080 npm run test:live --prefix web
```

Live tests create test runs; use an isolated run directory for verification. `PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH` optionally selects an existing browser. See the [docs index](docs/README.md) for the current contracts, known limits, historical validation and evidence provenance.

## License and attribution

See [LICENSE](LICENSE). Third-party engine/library licenses still apply. Bundled textures, fonts and icons have [asset notices](web/public/assets/ATTRIBUTION.md). The bounded LENS measurement subset under `data/measurements/lens/` is licensed under CC BY-SA 4.0 (LENS repository scripts GPL-3.0); see [data/measurements/lens/manifest.json](data/measurements/lens/manifest.json).
