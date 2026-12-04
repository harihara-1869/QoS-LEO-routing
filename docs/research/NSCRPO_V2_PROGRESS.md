# NS-CRPO v2 Progress Log

**Branch:** `RL_training` (HEAD at start: `cd5f0f9`)  
**Environment:** Windows 11 host + Linux x86_64 Docker container (`qos-leo-routing-dev`, built from `qos-leo-routing-mission-control`):
- Python `3.12.3` (GCC 13.3.0)
- PyTorch `2.5.1+cpu` (CUDA: `False`, 8 CPU cores, `x86_64`)
- `ns3==3.44.post0`, `g++ 13.3.0` (C++20)

---

## Phase 1: Baseline & Feasibility Gate (COMPLETED)

### 1.1 Full Baseline Test Suite
Command:
```bash
docker run --rm -v "c:/Users/soura/Desktop/QoS-LEO-routing:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/pytest tests -v
```
- **Exit code:** `0`
- **Result:** `109 passed, 1 skipped` (`28 subtests passed` in `165.16s`).
- **Skipped test:** `tests/test_qos_audit.py::QosAuditUnitTests::test_ns_crpo_checkpoint_smoke_test` (skipped because `results/learning_nscrpo/sim_scratch/prepared.json` is not committed in repo). All 3 `DashboardApiTests` passed.

### 1.2 Baseline Reproduction (`experiments.compare_all` on `scenarios/phase5/normal.json`, seed 7)
Command:
```bash
docker run --rm -v "c:/Users/soura/Desktop/QoS-LEO-routing:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.compare_all --scenario scenarios/phase5/normal.json --checkpoint results/learning_nscrpo/best_model.pt --output runs/v2_baseline/normal
```
- **Exit code:** `0`
- **Legacy checkpoint:** `results/learning_nscrpo/best_model.pt` (SHA-256 `89367ed88619f05801ac5b8c6e5bbf8279bd8bda118a4b8813125d9363f6c208`, `4,331,803` params)
- **Archived output:** `runs/v2_baseline/normal/comparison_summary.json`

| Policy | Delivered | Dropped | Ctrl On-Time (Gen %) | RT On-Time (Gen %) | Bulk Goodput (kbps) | Route Churn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `propagation` | 4146 | 2079 | 0.3% | 1.7% | 3125.8 | 4 |
| `congestion` | 5644 | 581 | 0.4% | 48.0% | 5416.3 | 413 |
| `qos_current` | 5569 | 656 | 0.6% | 56.9% | 5224.3 | 402 |
| `lifetime` | 5561 | 664 | 0.2% | 56.8% | 5241.6 | 403 |
| `queue_forecast` | 5602 | 623 | 0.3% | 56.3% | 5264.6 | 401 |
| `predictive` | 5597 | 628 | 0.3% | 56.3% | 5251.2 | 401 |
| `simpler_rl` | 5534 | 691 | 0.6% | 73.7% | 5097.6 | 355 |
| `ns_crpo` (legacy) | 5908 | 317 | 0.4% | 60.6% | 5794.6 | 379 |

### 1.3 Legacy Decoder vs Actor Ablation (`runs/v2_baseline/decoder_ablation/summary.json`)
Command:
```bash
docker run --rm -e PYTHONPATH=/workspace -v "c:/Users/soura/Desktop/QoS-LEO-routing:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python runs/v2_baseline/decoder_ablation.py
```
- `zero_potential_with_orbital`: Delivered `5586`, Dropped `639`, Churn `345`, Ctrl `0.67%`, RT `68.02%`, Bulk `5178.24 kbps`
- `zero_potential_no_orbital`: Delivered `5586`, Dropped `639`, Churn `350`, Ctrl `1.08%`, RT `66.74%`, Bulk `5203.20 kbps`
- `zero_potential_no_switching`: Delivered `5623`, Dropped `602`, Churn `374`, Ctrl `0.72%`, RT `61.30%`, Bulk `5245.44 kbps`
- `legacy_actor_no_orbital`: Delivered `5922`, Dropped `303`, Churn `390`, Ctrl `0.61%`, RT `55.65%`, Bulk `5827.20 kbps`

**Diagnosis:** Zero-potential decoder already achieves `68.02%` RT vs legacy `ns_crpo` `60.6%` RT (`+7.4%` RT), while legacy `ns_crpo` achieves higher Bulk (`5794.6` vs `5178.2 kbps`). This confirms the legacy actor's link-service reward (`delta_served_bulk`) pushed Bulk throughput at the expense of RT deadlines, while the decoder itself was responsible for most of the baseline structure.

### 1.4 Static Zero-Queue Lower Bounds & Feasibility (`runs/v2_baseline/feasibility/feasibility.json`)
Command:
```bash
docker run --rm -e PYTHONPATH=/workspace -v "c:/Users/soura/Desktop/QoS-LEO-routing:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python runs/v2_baseline/audit_script.py
```
- **Flow 1 (`CONTROL`, `GS_INDIA -> GS_AUSTRALIA`, 128 B payload / 158 B wire, 0.5 Mbps payload, 50 ms deadline):**
  - Static zero-queue shortest-path delay: `min = 46.43 ms`, `mean = 53.33 ms`, `max = 58.09 ms` (7–8 hops; `min_prop = 44.53 ms`, `min_ser = 1.90 ms`).
  - **Infeasibility finding:** 50 ms Control deadline is physically infeasible for most of the episode even at zero queue.
- **Flow 2 (`REALTIME`, `GS_INDIA -> GS_USA`, 800 B payload / 830 B wire, 1.5 Mbps payload, 100 ms deadline):**
  - Static zero-queue shortest-path delay: `min = 63.38 ms`, `mean = 63.38 ms`, `max = 63.38 ms` (10 hops; `min_prop = 51.43 ms`, `min_ser = 11.95 ms`).
  - **Feasibility finding:** Leaves `~36.6 ms` queuing/handover margin; 100 ms RT target is feasible with queue-aware/handover-aware routing.
- **Access Cut Capacity (`GS_INDIA` outbound):**
  - Offered payload = `4.000 Mbps` (`0.5 + 1.5 + 2.0`), offered wire = `4.2234 Mbps` vs `4.000 Mbps` max (`2 × 2.0 Mbps`). `GS_INDIA` outbound is oversubscribed by `5.6%` on-wire.

---

## Phase 2: P0 Simulator & Protocol Correctness (COMPLETED)

- **`packet_backend/engine.cc` (`LEO6` backward-compatible protocol):**
  - Preserved `LEO4` and `LEO5` identically for all legacy callers.
  - Added `LEO6` with exact nanosecond deadline accounting (`ExpireUdp`, `deadlineResolved`, `expiredInFlight` — each urgent packet resolved at most once; late delivery or post-expiry drop never double-charges; unresolved not-due packets remain censored at horizon).
  - Emits `LINKS` (active status, nominal vs applied delay), `FLOWS` (17 monotonic/conserving columns), and `TERMINAL` block at `duration_s` before `DONE` (with `events.flush(); udp.flush(); tcp.flush();`).
  - Added `Bind` return code checks and `O(log M)` `activeAdj` route-install lookup in `Update`.
- **`packet_backend/qos_queue.h`:** Recorded `rejected[c]` if `DoEnqueue` fails.
- **`packet_backend/build.py`:** Added ABI/Python/machine tag to build cache hash, `--check-reno` self-check, and atomic `os.replace` promotion.
- **`packet_backend/engine_session.py`:** Context-managed `EngineSession` with strict `STATE`/`TERMINAL`/`DONE` parsing, exact snapshot timestamp matching, monotonic counter checks, and clean subprocess reaping.
- **`packet_backend/controller.py`:** Added `validate_demand_reachability` and `require_demands` option on `validate_routes`; added `linear_heuristic` and `linear_q:<path>` to `resolve_policy`.
- **`packet_backend/prediction.py`:** Fixed `QueueForecaster` repeated-timestamp reset bug.
- **Verification:** `pytest tests/test_engine_protocol.py -v` -> **6 passed in 3.95s** (exit code 0).

---

## Phase 3: P0/P1 RL Formulation & Architectures (COMPLETED)

- **`packet_backend/learning/feature_pipeline.py`:** `CausalFeaturePipeline` computes and caches queue + orbital forecasts once per timestamp, resets cleanly, and toggles `use_queue_forecast` / `use_orbital_forecast` consistently across encoder and decoder.
- **`packet_backend/learning/rewards.py`:** `compute_packet_reward` uses unique destination deliveries (`on_time` Control/RT, UDP+TCP Bulk bytes), drops/expiries, route churn, and utilization (`shaped` and `pure_bulk` modes).
- **`packet_backend/learning/constraints.py`:** `compute_packet_costs` computes additive CMDP cost residuals and Bulk minimum-service shortfalls from `LEO6` `flow_telemetry`.
- **`packet_backend/learning/action_distributions.py`:** `LatentTanhGaussian` (exact latent `Normal.log_prob(z)` with deterministic `tanh(z)`) and `MaskedCategorical`.
- **`packet_backend/learning/graph_encoder.py`:** `GraphFeatureBuilder` (12 node, 32 edge, 10 flow, 32 compact causal features) and `NeuroSymbolicFactorDecoder` (18 bounded factors initialized to calibrated heuristic at `u=0`, `(c, src, dst)` immutable hysteresis, bounded orbital risk). Fixed `(c, src, dst)` hysteresis in `packet_backend/learning/encoder.py` as well.
- **`packet_backend/learning/graph_models.py`:** Implemented Stage A (`CorrectedMLPActorCritic`), Stage B (`CompactActorCritic`), and Stage C (`GNNActorCritic` 3-layer edge-aware MPNN with demand-conditioned pooling and joint backbone gradients).
- **`packet_backend/learning/simpler_rl.py`:** Preserved `SimplerRLPolicy` unchanged and added genuine `LinearQPolicy` (`linear_q`) with 7 valid presets, epsilon-greedy exploration, and TD(0) semi-gradient updates.
- **`packet_backend/learning/rollout_buffer.py` & `ppo_lagrangian.py`:** `RolloutBufferV2` with per-`(worker, episode)` GAE, truncation bootstrapping, variable `dt` discounting (`gamma_t = gamma_ref^(dt/ref_dt)`), combined Lagrangian advantage before normalization, KL early stopping, aggregate dual updates, and full `resume_state.pt` save/load.
- **`packet_backend/learning/env.py`, `registry.py`, `policy_adapter.py`:** Refactored `SatelliteRoutingEnv` around `LEO6` `EngineSession` with real terminal-interval feedback; added `leo_rl_v2` manifest and inference support.
- **Verification (Gate A):** `pytest tests/test_rl_v2.py -v` -> **6 passed in 9.64s** (exit code 0).

---

## Phase 4: P2 Training System, Splits & Pilot Experiments (COMPLETED)

- **`packet_backend/learning/vector_env.py`:** `VectorRoutingEnv` with precompiled binary and isolated worker directories.
- **`configs/nscrpo_{compact,gnn,unconstrained}.yaml`:** Central YAML training configs.
- **`experiments/generate_scenarios.py`:** Generated `scenarios/v2_splits/manifest.json` (`train=10, val=5, test=5`) with disjoint orbital start windows and seed ranges (verified zero duplicate hashes).
- **`experiments/train_rl.py`, `experiments/train_linear_q.py`, `experiments/evaluate_rl.py`:** Implemented resumable training, genuine `linear_q` training, and multi-seed bootstrap CI evaluation.

### Pilot Experiments & Resume Verification (CPU Docker)
1. **Compact NS-CRPO v2 Pilot (`runs/v2_pilot/compact_seed42`):**
   - `1000` steps (`Upd 1–4`): `Rew +0.949 -> +0.456`, `KL 0.0059–0.0134`, `val_rew 164.46`, `val_rt_miss 0.0`.
   - `--resume` from `1000` to `1256` steps (`Upd 5`): resumed cleanly from `resume_state.pt` (`Rew +0.854`, `KL 0.0070`, `val_rew 164.46`, `val_rt_miss 0.0`).
   - `best_pareto.pt` SHA-256: `5f38199a0b985ce0ac66ef2276604104826bc2385adadfecf55e024fdc4bb742` (`CompactActorCritic`, `leo_rl_v2`).
2. **GNN NS-CRPO v2 Pilot (`runs/v2_pilot/gnn_seed42`):**
   - `512` steps (`Upd 1–2`): `Rew +0.941 -> +0.312`, `KL 0.0067–0.0150`, `val_rew 158.65`, `val_rt_miss 0.0`.
   - `last_model.pt` SHA-256: `77d1d03c71f498b61da0d08374186c6b94ae13747b7a16b5f765dcdda55553bc` (`GNNActorCritic`, `leo_rl_v2`).
3. **Genuine `LinearQPolicy` Pilot (`runs/v2_pilot/linear_q_seed42`):**
   - `3` episodes (`Ep 1: 62.966`, `Ep 2: 57.536`, `Ep 3: 68.657`), saved `linear_q.json`.

### Pilot Matched Evaluation (`scenarios/phase5/normal.json`, seed 7, `runs/v2_pilot/eval_normal/eval_summary.json`)
| Policy | Delivered | Dropped | Ctrl On-Time (Gen %) | RT On-Time (Gen %) | Bulk Goodput (kbps) | Route Churn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `predictive` | 5597 | 628 | 0.31% | 56.29% | 5251.20 | 401 |
| `simpler_rl` (legacy) | 5534 | 691 | 0.61% | 73.67% | 5097.60 | 355 |
| `linear_q` (3-ep pilot) | 5679 | 546 | 0.67% | 72.81% | 5362.56 | 346 |
| `ns_crpo` v2 `compact` (1,256-step pilot) | 5658 | 567 | 0.72% | **76.87%** | **5314.56** | 359 |

### Full-Scale Training & Evaluation Commands
- **Continue compact training (50k steps, 4 workers, resumable):**
  `docker run --rm -e PYTHONPATH=/workspace -v "c:/Users/soura/Desktop/QoS-LEO-routing:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.train_rl --config configs/nscrpo_compact.yaml --scenario-manifest scenarios/v2_splits/manifest.json --seed 42 --total-steps 50000 --workers 4 --output-dir runs/v2_pilot/compact_seed42 --resume`
- **Train GNN (50k steps, 4 workers):**
  `docker run --rm -e PYTHONPATH=/workspace -v "c:/Users/soura/Desktop/QoS-LEO-routing:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.train_rl --config configs/nscrpo_gnn.yaml --scenario-manifest scenarios/v2_splits/manifest.json --seed 42 --total-steps 50000 --workers 4 --output-dir runs/v2/gnn_seed42`
- **Ablations (unconstrained, no-orbital, no-queue-forecast):**
  Add `--no-constraints`, `--no-orbital`, or `--no-queue-forecast` to `experiments.train_rl`.
- **Multi-seed held-out test evaluation with 95% bootstrap CI:**
  `docker run --rm -e PYTHONPATH=/workspace -v "c:/Users/soura/Desktop/QoS-LEO-routing:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.evaluate_rl --policies propagation congestion qos_current predictive simpler_rl linear_q:runs/v2_pilot/linear_q_seed42/linear_q.json ns_crpo:runs/v2_pilot/compact_seed42/best_pareto.pt --manifest scenarios/v2_splits/manifest.json --split test --output runs/v2/final_test`

---

## Remaining Work / Open Items
- Full 50k–500k transition training across >=3 independent seeds and full held-out `test` split evaluation were not run to completion here due to CPU-only simulation throughput (~45 s per 200-satellite episode in Docker). The complete resumable pipeline is verified and ready to continue with the commands above.
- `test_ns_crpo_checkpoint_smoke_test` in `tests/test_qos_audit.py` remains skipped when `results/learning_nscrpo/sim_scratch/prepared.json` is absent.
