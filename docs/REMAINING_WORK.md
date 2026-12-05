# Remaining work — four-contributor ownership

Updated 5 December 2026. This is the maintained roadmap and acceptance checklist. The root [README](../README.md#phase-wise-progress) records phase progress; [handoff.md](../handoff.md) and [rl_handoff.md](../rl_handoff.md) document the current implementation, and [docs/README.md](README.md) indexes all active references.

**harihara1869 has finished their implementation contribution.** All remaining work below belongs to `person_1`, `person_2`, `person_3` or `person_4`, by complete area.

The existing foundation, packet engine (`LEO4`/`LEO5`), QoS scheduler, predictive heuristics, Mission Control app, Phase 6 LENS calibration (`v1.1.0`), and Phase 5 `NS-CRPO` learning pipeline are implemented. Remaining work focuses on RL stability/ablation fixes, dashboard learned-policy wiring, release/performance gates, and multi-seed statistical evaluation for the paper.

## Ownership and boundaries

| Owner | Complete area | Main locations / deliverable |
| --- | --- | --- |
| `person_1` | Learning environment and learned routing | `packet_backend/learning/`, `experiments/train_rl.py`, `experiments/compare_all.py`, `results/learning_nscrpo/` |
| `person_2` | Frontend and scientific demonstration | `web/`, scenario/run/replay UX, policy/checkpoint views, meaningful diagnostics and mentor presentation |
| `person_3` | Backend/runtime, storage and deployment | `dashboard/`, worker/control bridge, indexed artifacts, durable job/API contracts and local packaging |
| `person_4` | Calibration and research evaluation | `experiments/` (`calibrate.py`, `lens_loader.py`, `split_dataset.py`, `compare_all.py`), `calibrations/`, `data/measurements/lens/`, statistical evaluation and paper draft |

Preserve one packet engine, one policy interface and documented metric semantics. Coordinate cross-area schemas directly; no work is routed back to harihara1869.

## person_1 — learning environment and learned routing

Scope: Phase 5 (`NS-CRPO` and `SimplerRL`) and the policy/checkpoint portions of the final demonstration. **Core implementation is merged** (`packet_backend/learning/`, `experiments/train_rl.py`, `experiments/compare_all.py`, `results/learning_nscrpo/`); see [rl_handoff.md](../rl_handoff.md) for the exact architecture and code audit.

- [x] Implement reset/step/termination around the authoritative packet engine (`SatelliteRoutingEnv`), with seeded episodes and bounded observations.
- [x] Define versioned observation encoding (`GraphObservationEncoder`, `16,100`-dim) and loop-free action decoding (`NeuroSymbolicTreeDecoder`, reverse Dijkstra + orbital-drain barrier).
- [x] Preserve the causal boundary and invalid-action filtering (`validate_routes()`), plus documented heuristic fallback (`LearnedPolicy(strict=False)`).
- [x] Implement reproducible offline PPO-Lagrangian training (`PPOLagrangianTrainer`, `NeuroSymbolicActorCritic`) and a simpler RL reference (`SimplerRLPolicy`), saving manifests and training history (`results/learning_nscrpo/`).
- [x] Register callable hashed checkpoints (`CheckpointRegistry`, schema `leo_rl_v1`, `weights_mode == "frozen"`), wired into `packet_backend/controller.py::resolve_policy` and `experiments/compare_all.py`.
- [ ] **Fix RL environment/encoder audit items** (see [rl_handoff.md §8](../rl_handoff.md#8-code-audit-subtle-bugs--actionable-items-for-your-teammate)): stable `edge['id']` indexing across handovers, per-destination `(c, src, dst)` hysteresis keys, removing/replacing always-zero `flow['rate']`, and accounting for the final `[4.95, 5.00)` s step.
- [ ] **Add missing RL ablations & training loop for `SimplerRLPolicy`**: train/evaluate a current-state-only PPO variant (`orbital=None`), optionally feed `QueueForecaster`, and check multi-seed training convergence beyond 40 episodes.
- [ ] **Wire learned checkpoints into CLI & dashboard** with `person_3`/`person_2`: expose `simpler_rl` and `ns_crpo` in `experiments/run.py --policy` and `dashboard/server.py` (`capabilities()` / `create_run()`).

**Done when:** the encoder/env audit fixes and causality tests pass; independent training seeds and current-state-only ablations are reproducible; `experiments/compare_all.py` runs end-to-end and checkpoints launch from both CLI and dashboard. A learned policy need not beat the heuristic to constitute an honest completed experiment.

Read [rl_handoff.md](../rl_handoff.md), [learning handoff](research/LEARNING_HANDOFF.md), [predictive routing](architecture/PREDICTIVE_ROUTING.md), and [fidelity limits](research/FIDELITY.md).

## person_2 — dashboard frontend and demonstration

Scope: remaining frontend work in Phase 4.5 and final mentor-facing views in Phase 8. Own the frontend implementation and user-facing behavior; `person_3` supplies storage/runtime APIs.

- [ ] Extend scientific inspection from topology events to congestion, deadline failures, route changes, predicted lifetime and routing/fallback explanations. Identify forecasts, installed routes and actual packet paths separately; never fill missing historical layers with invented data.
- [ ] Integrate indexed replay windows/events from `person_3`, including loading/error/reconnect states, synchronized globe/charts/inspector, persisted annotations and navigation to a named event.
- [ ] Expand history filtering for scenario, seed, class, date and policy/checkpoint. Surface scenario/model/policy compatibility differences in comparison; keep whole-episode summaries distinct from cursor metrics.
- [ ] Add checkpoint selection and learned-policy status through the capability registry when `person_1` supplies a real adapter. Add training progress/rewards and evaluation views only when real job data exists; no fake PPO switch or training charts.
- [ ] Make measured traces, calibrated simulations and recorded demos visibly distinguishable. Show fixed versus updating weights and calibration/checkpoint IDs in final result views.
- [ ] Measure rendering FPS on the actual demo computer at the refined 200-satellite scenario. Implement adaptive quality, route/congestion isolation and camera focus/follow where needed; verify reduced motion, keyboard/focus behavior, contrast and projector readability.
- [ ] Finish a 3–5 minute guided presentation covering design, a live run, a handover/congestion inspection, replay, matched comparison and an unfavorable result. Integrate final research bundles from `person_4`.

**Done when:** the mentor workflow is reproducible from one browser, loading/partial/error states remain honest, the primary demo view sustains the agreed rendering budget (target at least 30 fps on the actual demo machine), and browser/accessibility/visual evidence is recorded. Final learned/calibrated views consume genuine artifacts.

Read [dashboard guide](dashboard/GUIDE.md), [design/acceptance specification](dashboard/DESIGN.md), and [metric definitions](architecture/QOS.md).

## person_3 — backend, persistence and deployment

Scope: remaining platform work in Phase 4.5 and the runtime/storage integration required by Phases 5/8. Own backend features and deployment, not just platform testing.

- [x] Replace whole-file replay reads with byte-offset/chunk indexes (`replay-index.json`, `frame_index`, `center_s` windowing in `dashboard/server.py`) and preserve queued jobs across restarts.
- [x] Store `calibration` / `calibration_sha256` and reserve `checkpoint` / `encoder_version` / `source_version` fields in `POST /api/v1/runs` and `GET /api/v1/capabilities`.
- [ ] Complete `person_1` learned-policy & checkpoint manifest checks in `dashboard/server.py` (`capabilities()` / `create_run()`), plus training-job lifecycle/stream endpoints if UI training is exposed.
- [ ] Strengthen durable queue/lifecycle transitions and requested/applied/rejected command acknowledgements. Test pause/cancel races, preparation/finalization cancellation, worker failure, application restart, browser disconnection and queue fairness.
- [ ] Bound telemetry collection and delivery independently of simulation/control cadence. Coalesce replaceable snapshots for slow clients, persist important events, and make stream sequence gaps/reconnect behavior explicit.
- [ ] Persist labels/bookmarks/comparison settings outside immutable scientific results. Maintain stable import identity, artifact-root validation, portable exports and supported packet-schema adapters.
- [ ] Benchmark controller/telemetry overhead, wall time, replay query latency and peak memory against headless **packet-engine** execution. Set explicit budgets and scale/resource limits from measurements.
- [ ] Complete long-run crash/reconnect/cancellation soak tests and verify no owned Python/ns-3 process remains after cancellation/shutdown.
- [ ] Finish Docker-host walkthroughs on Windows/macOS and Apple Silicon where available, writable-volume/ownership guidance, offline restart, dependency/license documentation and operational troubleshooting.

**Done when:** indexed replay and durable lifecycle behavior have failure/restart evidence; metrics reconcile with authoritative output; overhead/resource budgets are documented; learned-policy/checkpoint validation is wired into the API; and one-command installation, offline restart and persisted history are verified on each supported platform.

Read [packet contract](architecture/PACKET_BACKEND.md), [dashboard design](dashboard/DESIGN.md), and [cleanup/migration record](archive/REPOSITORY_CLEANUP.md).

## person_4 — calibration and research evaluation

Scope: Phase 6, the complete Phase 7 experiment/analysis system, and the scientific report/bundles for Phase 8.

- [x] Acquire a bounded public measurement subset (`data/measurements/lens/victoria_sttlwax1_20260115_10m_irtt.csv`, 60,000 LENS IRTT probes) with provenance (`manifest.json`), nanosecond timestamp parsing, and `-1` directional loss preservation (`experiments/fetch_lens.py`, `experiments/lens_loader.py`).
- [x] Define chronological 60/20/20 splits (`experiments/split_dataset.py` -> `calibration.csv`, `validation.csv`, `test.csv`, `splits.json`) before fitting.
- [x] Implement fitting and held-out validation (`experiments/calibrate.py`, `LEO5` ns-3 channel extension) and export frozen SHA-256 verified calibration `calibrations/lens_victoria_seattle_v1.json` with [CALIBRATION_REPORT.md](research/CALIBRATION_REPORT.md).
- [x] **Calibration `v1.1.0` follow-up** ([CALIBRATION_REPORT.md §7](research/CALIBRATION_REPORT.md#7-independent-review-findings-v100-and-v110-resolution)): per-UDL loss calibration with matched denominators (the `/ 2.0` divisor is removed), `p99`/`mean`/`min` RTT in `validation_passed`, three-seed held-out ensembles, robust block-wise tail targets, and a `w1–w5` benchmark (5/5 windows pass; `w4` is the tightest at `8.001 ms` p99 error).
- [ ] Complete the full-text literature comparison: forecasts/horizons, classes/targets, action feasibility, safeguards, simulator fidelity and train/test separation. Record exact source revisions and narrow the contribution accordingly.
- [ ] Build resumable multi-seed experiment automation around `experiments/compare_all.py` with run inventories, failure/retry accounting, and matched scenario/calibration/policy versions.
- [ ] Evaluate all six heuristic policies plus `person_1`'s `simpler_rl`, current-state-only learned ablation, and forecast-enabled `ns_crpo` across normal/burst/overload, handovers, synthetic failures, LENS-calibrated runs, and held-out seeds.
- [ ] Run ablations removing topology prediction, queue forecasting, QoS safeguards and route-change penalties; study timestep convergence, forecast uncertainty, target feasibility and capacity/demand sensitivity.
- [ ] Report uncertainty intervals and favorable/unfavorable cases for delivery, p95/p99 survivor delay, deadline success, goodput, fairness, backlogged service gaps, route churn and forecast error, plus training/inference cost and memory scaling.
- [ ] Freeze the final evaluation manifest and publish reproducible tables/plots and the final paper draft (building on [handoff.md](../handoff.md) and [rl_handoff.md](../rl_handoff.md)).

**Done when:** a traceable dataset/split/frozen-calibration pipeline (`v1.1.0`) and multi-seed evaluation outputs exist; every paper claim has reproducible matched evidence and uncertainty; measurement/synthetic sources are distinct; and the final report includes unfavorable outcomes honestly.

Read [CALIBRATION_REPORT.md](research/CALIBRATION_REPORT.md), [research scope](research/RESEARCH_SCOPE.md), [fidelity results](research/FIDELITY.md), and [handoff.md](../handoff.md).

## Dashboard release gate

`person_2` owns the frontend evidence and `person_3` owns the backend/runtime evidence.

- [ ] One-command setup, engine readiness, offline restart and persistent history are verified after the final platform changes.
- [ ] Studio → real launch → visible pre-completion metrics → acknowledged engine pause/resume → view pause/catch-up → cancel/reconnect/restart → replay/export/compare pass against the packaged app.
- [ ] Exact counters/final summaries, ECEF geometry, historical missing fields and matched-condition warnings pass correctness checks. Viewer collection leaves deterministic packet outcomes unchanged and reveals no extra future information to policies.
- [ ] Indexed replay, bounded telemetry and resource/overhead budgets pass the chosen 200-satellite demonstration workload; actual demo-machine rendering meets the agreed budget.
- [ ] Failure/partial/command states, keyboard/reduced-motion/WebGL fallback and learned policy/checkpoint integration have test evidence. The offline guided walkthrough includes an unfavorable QoS outcome.

Existing implementation has evidence for much of the functional path; unchecked boxes are final release acceptance, not a claim that all these features are absent.

## Dependencies and delivery order

1. **In parallel now:** `person_1` addresses the RL encoder/env audit items, adds the current-state-only PPO ablation, and wires checkpoint validation into `dashboard/` & `experiments/run.py`; `person_2` completes frontend diagnostics/performance and checkpoint views; `person_3` hardens runtime/deployment and API policy wiring; `person_4` executes `v1.1.0` calibration and multi-seed `compare_all.py` evaluation.
2. **Before final paper tables:** freeze `v1.1.0` calibration, RL checkpoints (after encoder fixes), targets, metrics, and held-out scenarios. Retrain affected learned models if the environment/encoder changes, then run identical frozen conditions across all policies.
3. **Final delivery:** `person_4` supplies research tables, plots, and paper draft; `person_1` supplies frozen checkpoints; `person_3` supplies reproducible bundles/runtime; `person_2` delivers the integrated demonstration.

Keep scale manageable rather than dropping accounting correctness, strong baselines, the learned comparisons, uncertainty or honest limitations. Update this checklist when work is accepted; avoid separate competing ownership lists.
