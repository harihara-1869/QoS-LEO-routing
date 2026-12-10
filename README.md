# QoS-LEO Routing Simulator — AM-DDQN

Research simulator for QoS-aware routing in a dynamic LEO satellite network. The project is centered on the preserved, trained **AM-DDQN** checkpoint: a compact Double-DQN that selects a direct Realtime alternate-path traffic share. The simulator uses ns-3 for packet forwarding, queues, drops, timing and delivery. Control/Bulk routing remains on QoS Current and the `hybrid_edf_drr` scheduler is unchanged.

## Final model and results

- Checkpoint: [`models/am_ddqn/checkpoint.pt`](models/am_ddqn/checkpoint.pt), 9,925 parameters; SHA-256 recorded in `models/am_ddqn/checkpoint_manifest.json`.
- Full resumable training state, normalizer, configuration, diagnostics and architecture: `models/am_ddqn/`.
- Trained Linear Q baseline: `models/linear_q/checkpoint.json`.
- Historical comparison: [`results/AM-DDQN/RESULTS.md`](results/AM-DDQN/RESULTS.md), [`results/AM-DDQN/aggregate_metrics.csv`](results/AM-DDQN/aggregate_metrics.csv) and [`results/AM-DDQN/scenario_metrics.csv`](results/AM-DDQN/scenario_metrics.csv).
- The historical five-scenario confirmation gives 77.55% pooled Realtime compliance. This is +8.08 percentage points over QoS Current and only +0.60 points over fixed 40% multipath. It is a retrospective result, not independent confirmation. See the technical report for all class counts and limitations.

## Repository layout

```text
packet_backend/             ns-3 engine, routing controller, active AM-DDQN and Linear Q modules
models/                     protected production checkpoints and hash-verified policy registry
scenarios/v2_splits/        active AM-DDQN train/validation/test scenario manifest
scenarios/phase2, phase3/   simulator regression fixtures
scenarios/phase5/           dashboard example scenarios
experiments/                active simulator entry point, training/evaluation and figure scripts
results/AM-DDQN/            consolidated metrics, figures and calibration audit
runs/build/                 ns-3 compiled engine cache
runs/dashboard/             live dashboard run store
web/                        React frontend
archive/                    preserved superseded models, scripts, scenarios, logs and reports
```

The archive is not part of the Docker build context. Historical raw runs are preserved there, not deleted. `archive/README.md` indexes them. The old untrained model and superseded experimental policies are excluded from runtime registries and UI selectors.

## Setup on Windows

Requirements: Windows 10/11, Docker Desktop with Linux containers, Git, and a C++20 compiler for native ns-3 builds. Docker is the simplest route; the image installs the pinned ns-3/Python/frontend dependencies.

### Docker (recommended)

From PowerShell at the repository root:

```powershell
docker compose build
docker compose up -d
Start-Process "http://localhost:8080"
docker compose logs -f mission-control
# Stop with Ctrl+C if attached, or run:
docker compose down
```

The default dashboard is `http://localhost:8080`. The dashboard runs simulations in isolated child processes and records live data under `runs/dashboard`. For a different port:

```powershell
$env:LEO_DASHBOARD_PORT = "8090"
docker compose up --build -d
```

The policy selector includes six conventional policies plus trained Linear Q and AM-DDQN. Choose a scenario, policy and run controls in Mission Control. Historical results are separate, read-only CSV/JSON and are not injected into live UI telemetry.

### Native Python and ns-3

Install Python 3.11+ and a C++20 compiler. Install the dashboard and simulator dependencies into separate environments because the ns-3 Python wheel has a pinned ABI:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements\dashboard.txt
python -m pip install -r requirements\evaluation.txt
python -m pip install -r requirements\learning.txt

py -3.11 -m venv .venv-ns3
.\.venv-ns3\Scripts\Activate.ps1
python -m pip install -r requirements
s3.txt
deactivate
$env:LEO_NS3_PYTHON = (Resolve-Path .venv-ns3\Scripts\python.exe).Path
$env:PATH = "$PWD\.venv\Scripts;$env:PATH"
python -m uvicorn dashboard.server:app --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080`. `packet_backend.build` compiles the engine into `runs/build` and reuses it when inputs are unchanged.

### Frontend development

```powershell
cd web
npm ci
npm run dev
```

The Docker image builds and serves the production frontend. During local development, run the API on port 8000 and configure the frontend proxy in `web/vite.config.ts` as needed.

## Evaluate and reproduce

Run a single scenario/policy comparison using the actual ns-3 engine:

```powershell
python -m experiments.run --scenario scenarios/v2_splits/val/val_004_overload.json --policy am_ddqn --output runs/manual/am_ddqn_overload
python -m experiments.run --scenario scenarios/v2_splits/val/val_004_overload.json --policy qos_current --output runs/manual/qos_current_overload
python -m experiments.run --scenario scenarios/v2_splits/val/val_004_overload.json --policy linear_q --output runs/manual/linear_q_overload
```

Registered policy IDs: `propagation`, `congestion`, `qos_current`, `lifetime`, `queue_forecast`, `predictive`, `linear_q`, `am_ddqn`. Outputs must use a fresh directory. Model checkpoints are hash-checked by `models/policy_registry.json`.

The archived historical confirmation is summarized in the active results directory. Rebuild its metrics from preserved raw packet-level artifacts and regenerate figures:

```powershell
python experiments/build_am_ddqn_results.py
python experiments/plot_am_ddqn_results.py
```

Figures are written as PNG and PDF to `results/AM-DDQN/figures/`. They are generated from actual histories and evaluation outputs; where no gradient loss was recorded, no loss curve is drawn.

## Training reproduction

No training was run during consolidation. For exact V2.2 procedure, dependencies, reward and architecture, see [`AM_DDQN_TRAINING_AND_EVALUATION.md`](AM_DDQN_TRAINING_AND_EVALUATION.md). A resumable state is preserved, but training is not required for inference. If reproducing training, use a new output path and the preserved stage-2,000 checkpoint. The trained Linear Q checkpoint and inference policy remain active; its historical trainer is preserved at `archive/experiments/train_linear_q.py`.

## Documentation

- [`AM_DDQN_TRAINING_AND_EVALUATION.md`](AM_DDQN_TRAINING_AND_EVALUATION.md) — architecture, features, reward, training, baselines and limitations.
- [`results/AM-DDQN/RESULTS.md`](results/AM-DDQN/RESULTS.md) — scenario-wise and aggregate comparative evaluation, with source metric files and figures.
- [`results/AM-DDQN/CALIBRATION_AUDIT.md`](results/AM-DDQN/CALIBRATION_AUDIT.md) — hash verification and held-out LENS calibration analysis.
- [`docs/architecture/PACKET_BACKEND.md`](docs/architecture/PACKET_BACKEND.md) and `docs/architecture/QOS.md` — simulator and QoS implementation.
- [`archive/README.md`](archive/README.md) — index of preserved experiments and their original purpose.
- [`docs/dashboard/GUIDE.md`](docs/dashboard/GUIDE.md) — dashboard operations.
- [`FINALIZATION_REPORT.md`](FINALIZATION_REPORT.md) — consolidation, preservation and validation record.

## Validation and environment notes

The selected AM-DDQN checkpoint and its 68-file protected package manifest were verified by SHA-256. The deployed copy matches the historical step-2,000 checkpoint. The Docker Compose image built successfully, including the React/TypeScript production build and pinned ns-3.44/PyTorch stack. The frontend returned HTTP 200 and the capabilities API advertised AM-DDQN and trained Linear Q as available.

The full active Python suite ran in Docker: 110 tests, all passing except one skipped calibration test because the raw LENS trace subset is intentionally excluded from the image. Three dashboard API tests that skipped for the runtime image's absent dev-only `httpx` dependency were rerun in a temporary test container and passed. The frontend Vitest suite passed all 7 tests. A 5-second overload ns-3 simulation completed using the production AM-DDQN checkpoint; the run recorded neural Q-values/actions, actual primary/alternate packet route variants, and the unchanged `hybrid_edf_drr` scheduler. The selected action's zero-share path parity and fixed decoder route loop checks also passed against a stored simulator observation.

The deployment validation container was stopped after checks. To launch it for use, run `docker compose up -d` and open `http://localhost:8080`.
