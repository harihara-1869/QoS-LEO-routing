# Mission Control dashboard guide

Mission Control provides a local UI for launching actual ns-3 simulations, watching live satellite/link/route state, inspecting QoS telemetry and replaying saved runs. Live values come from the worker's simulator observations and packet event outputs. Historical AM-DDQN comparison tables are standalone read-only artifacts and are not injected into live frames.

## Policies

The selector contains six conventional policies (Propagation, Congestion, QoS Current, Lifetime, Queue Forecast, Predictive), the trained Linear Q-learning baseline and the frozen AM-DDQN model. The API reports whether the checkpoint is available. Learned checkpoint locations are resolved and SHA-256 checked using `models/policy_registry.json`; `LEO_AM_DDQN_CHECKPOINT` and `LEO_LINEAR_Q_CHECKPOINT` can override the defaults.

AM-DDQN directly chooses a Realtime alternate-path share from 0%, 25%, 40%, 50%, or 75%. The mission view exposes the live action/share and model inference/controller timing when the selected policy publishes diagnostics. Realtime primary and alternate routes are drawn separately. The model keeps the scenario's hybrid EDF-DRR scheduler and leaves Control/Bulk routing on QoS Current.

## Live and replay data

- The constellation view renders positions and available links from the backend geometry and topology observations. A flat map is used if WebGL is unavailable.
- Installed route trees, including AM-DDQN's alternate Realtime route, originate from the policy decision applied to the current observation.
- Queue charts show simulator-reported bytes/packets by link/direction and QoS class. Link changes create handover events.
- Class metrics distinguish generated, delivered, dropped and in-flight UDP packets; deadline outcomes and delays; TCP/application goodput; and simulation time from wall time.
- Replays read the recorded frames and packet-event artifacts. Comparison aligns simulations by simulation time or relative episode and displays source-configuration differences.

## Launch

Recommended on Windows from the project root:

```powershell
docker compose build
docker compose up -d
Start-Process "http://localhost:8080"
docker compose logs -f mission-control
```

Stop with `docker compose down`. See the root README for native dependency setup, development mode and direct `experiments.run` commands.

## Calibration profiles

Calibration profiles shown by the UI apply only the stored observable overrides. Their validity scope and measured errors are described in `results/AM-DDQN/CALIBRATION_AUDIT.md`; selecting a profile is not a claim that internal ISL, gateway or scheduler behavior was empirically validated.

## Verification record

The repository's old design/verification notes are preserved in the archive. In the current consolidation environment, Docker Desktop's Linux engine pipe was unavailable, and the host interpreter lacked Skyfield, PyTorch and ns-3. The active Python files compiled, metrics-accounting unit tests passed, and historical artifact/hash and figure-generation checks passed. Full API-to-ns-3 and frontend-build integration remains unverified here; run Docker build/launch on a host with Docker Desktop and package retrieval available.
