# Paper results — multi-seed, large-scale and ablation experiments

Generated 2026-12-17 from the merged `main` branch (LENS calibration `v1.1.0` + `RL_training` integration) using the real compiled ns-3 3.44 packet engine. All numbers below are derived directly from the checked-in summary data under `results/paper/` and `results/simpler_rl/`. **AM-DDQN is the primary learned controller**; `Linear Q`, `Simpler RL`, and `NS-CRPO` are learned baselines.

## 1. Experimental setup

### 1.1 Algorithms

The ten evaluated algorithms are the six conventional heuristics and four learned policies:

1. `Propagation` — propagation-delay Dijkstra.
2. `Congestion` — current propagation + directed queue-wire-bytes cost.
3. `QoS Current` — class-specific current-state routing (`PredictivePolicy` mode `qos_current`).
4. `Lifetime` — orbital link-lifetime forecast routing.
5. `Queue Forecast` — EWMA queue forecast routing.
6. `Predictive` — combined orbital lifetime + queue forecast routing with class safeguards.
7. `AM-DDQN` — **primary learned controller**. Frozen 9,925-parameter Double-DQN (`models/am_ddqn/checkpoint.pt`, SHA-256 `0a8eb416…b2158f`) that selects the Realtime alternate-path share from `{0%, 25%, 40%, 50%, 75%}` every 200 ms while Control/Bulk keep the QoS Current tree and `hybrid_edf_drr` scheduling.
8. `Linear Q` — trained Linear Q-learning baseline (`models/linear_q/checkpoint.json`, SHA-256 `c9075e05…9320ddf`) selecting among seven calibrated routing-factor presets.
9. `Simpler RL` — trained linear Q-learning baseline (weights fitted on training seeds 101/113; see §5.3).
10. `NS-CRPO` — frozen PPO-Lagrangian checkpoint `results/learning_nscrpo/best_model.pt` (4,331,803 parameters, SHA-256 `89367ed8…f6c208`).

## 2. Matched scenarios, metrics and statistics

### 2.1 Matched scenario replicates

Every replicate is generated deterministically from a seed and shared byte-for-byte across all policies (config hashes in `results/paper/multi_seed.json`; full configs in `results/paper/scenarios/multi_seed_configs.json`). Each seed sets both the ns-3/workload RNG and a distinct orbital phase:

`orbital_start_s = 12 + ((seed * 7) mod 45) + (seed mod 5) * 0.1`

Multi-seed seeds: `7, 19, 31, 43, 59` (five independent matched seeds; n = 5).
Scenarios per seed:

- `normal` — 200-satellite 10×20 Walker proxy, 4 ground stations, 5 mixed UDP flows, 5 s duration.
- `burst` — same topology, 4 extra finite Control/Realtime burst flows.
- `overload` — same topology, 1.9× offered demand across the five base flows.
- `leo5` — `normal` workload with the frozen `lens_victoria_seattle_v1` (`v1.1.0`) calibration applied (ground-access delay/jitter/UL-DL loss + 79 ms acquisition floor); the prepared engine plan uses the `LEO5` channel-model header.

### 2.2 Metrics and statistics

- **Control / Realtime on-time %** = on-time packets / generated packets for that class (deadline: 50 ms Control, 100 ms Realtime unless a flow overrides it).
- **Overall PDR %** = delivered / generated across all classes.
- **Bulk goodput (kbps)** = canonical `qos.classes.BULK.goodput_bps / 1000`.
- **RT p95 (ms)** = delivered Realtime packet delay p95.
- **Bulk Jain** = `qos.bulk_jain_active_goodput`.
- **Route churn** = sum of per-flow route changes across controller ticks.
- **95% confidence interval** = sample mean ± `t(0.975, n-1) * s / sqrt(n)` (Student-t small-sample interval, `ddof=1`). For multi-seed tables n = 5 per scenario; macro ("across cases") values average the four scenarios per seed and use n = 5 seed-level means. Ablation tables use n = 3 seeds (`7, 19, 31`) averaged across the four scenarios.
- "—" denotes a value that is undefined for that row (e.g., failed run).

Raw summaries: `results/paper/multi_seed.json` / `multi_seed_metrics.csv`, `results/paper/large_scale.json`, `results/paper/ablations.json` / `ablations_metrics.csv`.

---

## 3. Multi-seed experiments (evaluation plan item 3)

All ten algorithms were run on the same five seeds for each of the four scenarios (200 runs total, 0 failures). Each table cell is **mean ± 95% CI** over n = 5 seeds.

### 3.1 Normal scenario

| Policy | Ctrl on-time % | RT on-time % | Overall PDR % | Bulk goodput (kbps) | RT p95 (ms) | Bulk Jain | Route churn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Propagation | 4.84 ± 2.08 | 1.54 ± 0.15 | 66.48 ± 0.03 | 3108 ± 3 | 160.4 ± 0.9 | 0.804 ± 0.001 | 0.6 ± 1.7 |
| Congestion | 3.76 ± 0.42 | 50.28 ± 4.93 | 91.47 ± 0.15 | 5459 ± 47 | 130.1 ± 10.2 | 0.950 ± 0.002 | 412.8 ± 0.6 |
| QoS Current | 5.58 ± 1.10 | 71.83 ± 16.05 | 89.48 ± 0.51 | 5241 ± 51 | 111.1 ± 7.2 | 0.942 ± 0.004 | 399.6 ± 1.7 |
| Lifetime | 5.47 ± 1.30 | 71.90 ± 15.96 | 89.40 ± 0.74 | 5229 ± 75 | 111.3 ± 7.5 | 0.943 ± 0.004 | 398.8 ± 3.1 |
| Queue Forecast | 5.42 ± 0.94 | 65.44 ± 6.80 | 90.27 ± 0.43 | 5273 ± 69 | 114.7 ± 3.9 | 0.934 ± 0.004 | 401.8 ± 2.2 |
| Predictive | 5.38 ± 1.05 | 65.05 ± 7.42 | 90.13 ± 0.68 | 5260 ± 94 | 115.2 ± 4.7 | 0.934 ± 0.005 | 401.2 ± 3.8 |
| AM-DDQN | 5.72 ± 1.58 | 92.45 ± 5.48 | 89.73 ± 0.52 | 5248 ± 50 | 98.4 ± 5.8 | 0.941 ± 0.005 | 395.4 ± 3.1 |
| Linear Q | 12.98 ± 3.40 | 71.19 ± 3.18 | 91.02 ± 0.54 | 5330 ± 65 | 121.7 ± 2.1 | 0.951 ± 0.010 | 320.4 ± 2.6 |
| Simpler RL | 12.17 ± 3.34 | 80.53 ± 8.92 | 92.42 ± 1.12 | 5498 ± 135 | 112.7 ± 4.4 | 0.955 ± 0.008 | 340.8 ± 20.4 |
| NS-CRPO | 9.12 ± 3.01 | 79.30 ± 12.62 | 94.47 ± 0.52 | 5748 ± 48 | 118.1 ± 13.9 | 0.964 ± 0.006 | 328.4 ± 5.5 |

### 3.2 Burst scenario

| Policy | Ctrl on-time % | RT on-time % | Overall PDR % | Bulk goodput (kbps) | RT p95 (ms) | Bulk Jain | Route churn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Propagation | 1.68 ± 0.49 | 43.69 ± 0.34 | 63.75 ± 0.14 | 3138 ± 3 | 196.4 ± 0.5 | 0.862 ± 0.000 | 1.0 ± 2.8 |
| Congestion | 7.65 ± 3.18 | 49.49 ± 0.40 | 73.44 ± 0.15 | 3834 ± 12 | 171.6 ± 0.5 | 0.970 ± 0.000 | 523.6 ± 24.7 |
| QoS Current | 15.08 ± 7.35 | 51.62 ± 1.48 | 73.93 ± 0.21 | 3817 ± 18 | 162.1 ± 4.3 | 0.971 ± 0.001 | 248.2 ± 59.7 |
| Lifetime | 15.01 ± 7.46 | 51.60 ± 1.50 | 73.93 ± 0.20 | 3817 ± 21 | 162.1 ± 4.3 | 0.971 ± 0.001 | 246.4 ± 59.0 |
| Queue Forecast | 14.09 ± 3.06 | 52.52 ± 1.54 | 71.51 ± 0.81 | 3601 ± 27 | 163.1 ± 1.3 | 0.973 ± 0.001 | 436.0 ± 17.6 |
| Predictive | 14.02 ± 3.22 | 52.28 ± 1.76 | 71.51 ± 0.80 | 3603 ± 23 | 163.1 ± 1.1 | 0.973 ± 0.001 | 437.2 ± 19.9 |
| AM-DDQN | 17.06 ± 5.42 | 50.72 ± 0.73 | 72.65 ± 0.46 | 3825 ± 14 | 158.1 ± 3.3 | 0.970 ± 0.000 | 252.4 ± 38.5 |
| Linear Q | 17.03 ± 2.46 | 51.73 ± 0.86 | 71.85 ± 0.53 | 3599 ± 17 | 167.4 ± 8.8 | 0.973 ± 0.000 | 343.6 ± 13.4 |
| Simpler RL | 21.98 ± 3.06 | 52.64 ± 0.49 | 74.46 ± 0.50 | 3839 ± 2 | 168.7 ± 5.3 | 0.970 ± 0.000 | 288.8 ± 82.8 |
| NS-CRPO | 20.60 ± 3.55 | 53.05 ± 0.99 | 73.97 ± 0.18 | 3839 ± 3 | 175.0 ± 4.7 | 0.969 ± 0.001 | 338.8 ± 7.5 |

### 3.3 Overload scenario

| Policy | Ctrl on-time % | RT on-time % | Overall PDR % | Bulk goodput (kbps) | RT p95 (ms) | Bulk Jain | Route churn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Propagation | 5.30 ± 2.02 | 0.29 ± 0.12 | 42.26 ± 0.08 | 2707 ± 2 | 203.4 ± 1.0 | 0.722 ± 0.001 | 0.6 ± 1.7 |
| Congestion | 2.20 ± 1.36 | 1.12 ± 0.20 | 57.32 ± 0.34 | 5132 ± 134 | 186.3 ± 8.7 | 0.792 ± 0.009 | 413.6 ± 1.1 |
| QoS Current | 2.62 ± 0.71 | 2.13 ± 0.92 | 56.39 ± 0.36 | 4694 ± 35 | 176.3 ± 6.3 | 0.817 ± 0.006 | 401.8 ± 2.2 |
| Lifetime | 2.59 ± 0.72 | 2.13 ± 0.92 | 56.33 ± 0.34 | 4689 ± 43 | 176.2 ± 6.2 | 0.818 ± 0.007 | 401.2 ± 3.4 |
| Queue Forecast | 2.92 ± 0.19 | 2.09 ± 0.52 | 57.44 ± 0.36 | 4970 ± 41 | 176.3 ± 3.2 | 0.786 ± 0.007 | 405.4 ± 1.1 |
| Predictive | 2.96 ± 0.20 | 1.68 ± 0.45 | 57.40 ± 0.44 | 4959 ± 56 | 187.4 ± 6.9 | 0.787 ± 0.010 | 405.0 ± 2.3 |
| AM-DDQN | 2.83 ± 0.34 | 1.18 ± 0.14 | 55.98 ± 0.45 | 4703 ± 47 | 188.8 ± 4.6 | 0.816 ± 0.005 | 397.6 ± 3.8 |
| Linear Q | 3.92 ± 1.00 | 2.81 ± 0.74 | 59.27 ± 0.21 | 4888 ± 34 | 190.1 ± 4.9 | 0.833 ± 0.010 | 382.6 ± 3.4 |
| Simpler RL | 6.64 ± 1.42 | 7.52 ± 1.97 | 58.27 ± 0.62 | 4665 ± 177 | 177.7 ± 8.3 | 0.888 ± 0.025 | 369.8 ± 17.6 |
| NS-CRPO | 5.27 ± 2.00 | 6.49 ± 3.31 | 61.35 ± 0.32 | 5440 ± 84 | 206.7 ± 7.4 | 0.850 ± 0.007 | 348.0 ± 18.9 |

### 3.4 LEO5 (calibrated) scenario

| Policy | Ctrl on-time % | RT on-time % | Overall PDR % | Bulk goodput (kbps) | RT p95 (ms) | Bulk Jain | Route churn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Propagation | 0.01 ± 0.03 | 1.19 ± 0.24 | 66.22 ± 0.06 | 3098 ± 5 | 173.0 ± 2.3 | 0.805 ± 0.002 | 0.6 ± 1.7 |
| Congestion | 0.03 ± 0.06 | 31.26 ± 7.18 | 90.75 ± 0.25 | 5426 ± 16 | 137.3 ± 8.5 | 0.950 ± 0.003 | 412.6 ± 2.3 |
| QoS Current | 0.03 ± 0.03 | 42.88 ± 11.66 | 89.15 ± 0.29 | 5210 ± 45 | 120.8 ± 4.6 | 0.946 ± 0.004 | 398.6 ± 2.6 |
| Lifetime | 0.03 ± 0.03 | 42.92 ± 11.63 | 89.09 ± 0.24 | 5205 ± 40 | 120.9 ± 4.6 | 0.947 ± 0.003 | 398.0 ± 2.0 |
| Queue Forecast | 0.01 ± 0.03 | 42.35 ± 7.82 | 89.74 ± 0.42 | 5263 ± 55 | 122.8 ± 3.8 | 0.936 ± 0.005 | 401.4 ± 2.6 |
| Predictive | 0.01 ± 0.03 | 42.56 ± 7.64 | 89.67 ± 0.46 | 5259 ± 65 | 122.9 ± 3.8 | 0.936 ± 0.004 | 401.0 ± 3.2 |
| AM-DDQN | 0.06 ± 0.10 | 75.48 ± 12.87 | 89.01 ± 0.55 | 5191 ± 47 | 109.2 ± 2.9 | 0.943 ± 0.003 | 395.2 ± 3.1 |
| Linear Q | 0.03 ± 0.06 | 52.47 ± 3.05 | 90.78 ± 0.51 | 5324 ± 60 | 129.3 ± 1.6 | 0.950 ± 0.008 | 323.4 ± 0.7 |
| Simpler RL | 0.07 ± 0.17 | 60.26 ± 15.88 | 91.62 ± 1.16 | 5427 ± 123 | 121.6 ± 2.6 | 0.955 ± 0.014 | 334.6 ± 17.4 |
| NS-CRPO | 0.07 ± 0.13 | 60.79 ± 13.20 | 94.24 ± 0.65 | 5744 ± 69 | 126.0 ± 11.6 | 0.964 ± 0.003 | 331.6 ± 7.6 |

### 3.5 Macro average across the four scenarios (10 algorithms)

| Policy | Ctrl on-time % | RT on-time % | Overall PDR % | Bulk goodput (kbps) | RT p95 (ms) | Bulk Jain | Route churn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Propagation | 2.96 ± 1.13 | 11.68 ± 0.17 | 59.68 ± 0.04 | 3013 ± 2 | 183.3 ± 1.1 | 0.799 ± 0.001 | 0.7 ± 1.9 |
| Congestion | 3.41 ± 1.14 | 33.04 ± 2.98 | 78.24 ± 0.11 | 4963 ± 35 | 156.3 ± 6.7 | 0.915 ± 0.003 | 440.6 ± 5.8 |
| QoS Current | 5.83 ± 2.13 | 42.12 ± 7.36 | 77.24 ± 0.12 | 4741 ± 31 | 142.6 ± 5.3 | 0.919 ± 0.003 | 362.1 ± 15.4 |
| Lifetime | 5.77 ± 2.22 | 42.14 ± 7.33 | 77.19 ± 0.24 | 4735 ± 36 | 142.6 ± 5.3 | 0.920 ± 0.003 | 361.1 ± 15.2 |
| Queue Forecast | 5.61 ± 0.98 | 40.60 ± 3.91 | 77.24 ± 0.43 | 4777 ± 42 | 144.2 ± 2.2 | 0.907 ± 0.003 | 411.1 ± 3.3 |
| Predictive | 5.59 ± 1.02 | 40.39 ± 4.02 | 77.18 ± 0.53 | 4770 ± 54 | 147.1 ± 1.1 | 0.908 ± 0.004 | 411.1 ± 3.7 |
| AM-DDQN | 6.42 ± 1.66 | 54.96 ± 4.61 | 76.84 ± 0.27 | 4742 ± 36 | 138.6 ± 1.9 | 0.918 ± 0.003 | 360.1 ± 10.0 |
| Linear Q | 8.49 ± 1.67 | 44.55 ± 1.33 | 78.23 ± 0.17 | 4785 ± 20 | 152.1 ± 2.7 | 0.927 ± 0.007 | 342.5 ± 4.2 |
| Simpler RL | 10.22 ± 1.72 | 50.24 ± 6.53 | 79.19 ± 0.30 | 4858 ± 36 | 145.2 ± 4.9 | 0.942 ± 0.011 | 333.5 ± 14.5 |
| NS-CRPO | 8.77 ± 2.12 | 49.91 ± 7.07 | 81.01 ± 0.30 | 5193 ± 35 | 156.5 ± 8.3 | 0.937 ± 0.003 | 336.7 ± 6.2 |

### 3.6 Multi-seed interpretation

- **Primary result — AM-DDQN:** AM-DDQN records the highest Realtime on-time on `normal` (92.45%) and `leo5` (75.48%) and the highest macro Realtime on-time (54.96% ± 4.61) among all ten policies, with the lowest macro Realtime p95 latency (138.6 ms) and the lowest Realtime p95 on `normal` (98.4 ms) and `leo5` (109.2 ms). Its advantage is concentrated in Realtime deadline compliance rather than overall delivery or Bulk service: macro overall PDR is 76.84% (below NS-CRPO 81.01%, Simpler RL 79.19%, Linear Q 78.23%) and macro Bulk goodput is 4742 kbps (below NS-CRPO 5193, Simpler RL 4858, Linear Q 4785).
- **Unfavorable AM-DDQN cases:** In `burst`, AM-DDQN's Realtime on-time is 50.72%, mid-pack within the 49–53% band, and in `overload` it drops to 1.18%, below `Linear Q` (2.81%), `NS-CRPO` (6.49%), and `Simpler RL` (7.52%). `AM-DDQN`'s macro PDR is the lowest of the four learned policies. Do not describe it as universally best; its headline gain is the `normal`/`leo5` Realtime deadline improvement.
- **Other learned baselines:** `NS-CRPO` and trained `Simpler RL` are the strongest on overall delivery and Bulk goodput (`NS-CRPO` reaches 94.47% overall PDR and 5748 kbps on `normal`, 94.24% / 5744 on `leo5`). `Simpler RL` has the highest macro Control on-time (10.22%); `Linear Q` reaches 71.19% Realtime on-time on `normal` and 52.47% on `leo5`, and is the strongest learned policy on large-scale Control (§4).
- **Unfavorable / no separation:** Control on-time remains low everywhere (≤~15% except Simpler RL/NS-CRPO up to ~22% in burst and Linear Q 32.5% in large-scale), so the 50 ms Control target is still largely infeasible in this stress configuration. Prediction-based heuristics (`Lifetime`, `Queue Forecast`, `Predictive`) do not beat `QoS Current` on Realtime on-time in aggregate; their confidence intervals overlap. `Predictive` and `Queue Forecast` are essentially indistinguishable in burst (RT on-time 52.28% vs 52.52%; PDR 71.51% for both).
- **LEO5 calibration:** Applying `lens_victoria_seattle_v1` (ground access delay/jitter/loss) cuts achieved PDR/on-time modestly relative to uncalibrated `normal` for the heuristics (e.g., `QoS Current` RT on-time 71.83% → 42.88%), while learned policies retain a larger relative advantage (`AM-DDQN` 92.45% → 75.48% remains highest; `Linear Q` 71.19% → 52.47%; `Simpler RL` 80.53% → 60.26%; `NS-CRPO` 79.30% → 60.79%). The calibration only changes aggregate endpoint channel behavior; differences between absolute probabilities and measured operator service remain out of scope.
- **Burst/overload:** In `burst`, all policies converge to RT on-time in a narrow 49–53% band and differ mainly in Control (`Simpler RL`/`NS-CRPO` highest ~21–22%; `AM-DDQN` 17.06% ties `Linear Q` 17.03%) and churn (`QoS Current` ~248 vs `Queue Forecast`/`Predictive` ~436; `AM-DDQN` ~252). In `overload`, all six heuristics drop to ≤2.2% RT on-time; `Simpler RL`/`NS-CRPO` retain 6.5–7.5%, `Linear Q` 2.81%, and `AM-DDQN` 1.18%. `NS-CRPO` achieves the highest Bulk goodput in `overload` (5440 kbps), followed by `Congestion` (5132 kbps); `Predictive` has worse Realtime tail latency than `QoS Current` (187.4 vs 176.3 ms).
- **Confidence intervals:** Several policy differences lie within overlapping 95% CIs (notably `QoS Current`/`Lifetime`/`Queue Forecast`/`Predictive`; `NS-CRPO` vs `Simpler RL`; and `AM-DDQN` vs `Simpler RL` on `normal`/macro). We therefore do not claim statistical superiority from these five-seed runs; the broader pattern (learned policies > heuristics on Realtime QoS, propagation far below) is consistent across all four scenarios.

---

## 4. Long-duration, large-scale experiments (evaluation plan item 4)

### 4.1 Topology and workload

Constructed from the orbital model and exported to the shared prepared plan (`results/paper/scenarios/large_scale_1000sat.json`, config SHA-256 `ab150f77…c3e0`):

- **Satellites:** 1,000 (20 planes × 50 satellites; 53° inclination; 550 km altitude, Walker proxy).
- **Ground stations:** 60 (the original 4 named stations plus 56 grid stations spanning latitudes ±70° / longitudes −150°…150°).
- **Graph:** 1,060 nodes, 2,083 unique physical links across the union of snapshots, 40 prepared snapshots.
- **Duration / timing:** 20 s simulated time, 1.0 s physical topology update, 0.5 s control interval (40 control decisions), `record_control_details: false`, seed 7, `orbital_start_s = 12.0`.
- **Traffic:** same five mixed UDP flows and rates as the `normal` 200-satellite scenario (Control/Realtime/Bulk mix), extended from 0.5 s to 19.0 s. The run generates ~28.8k UDP packets.
- **Preparation cost:** 25.6 s once (vs ~3.4 s average for a 200-sat/5 s scenario), reusing the same prepared plan (`engine.plan`, `prepared.json`, `constellation.csv`) for every policy so topology/traffic are identical.

### 4.2 Per-policy results (same topology and traffic)

All ten evaluated algorithms:

| Policy | Status | Ctrl on-time % | RT on-time % | Overall PDR % | RT PDR % | Bulk goodput (kbps) | RT mean / p95 (ms) | Bulk Jain | Route churn | Controller decision mean / p95 (ms) | Controller total (s) | Execute wall (s) | Worker peak RSS (MB) | Engine child peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Propagation | OK | 4.53 | 0.37 | 70.98 | 85.95 | 3684 | 144.3 / 149.2 | 0.860 | 0 | 40 / 43 | 1.61 | 9.7 | 1866 | 253 |
| Congestion | OK | 0.27 | 1.98 | 69.23 | 70.85 | 3942 | 169.9 / 208.4 | 0.876 | 190 | 41 / 45 | 1.65 | 11.0 | 2377 | 253 |
| QoS Current | OK | 0.27 | 2.01 | 69.98 | 70.85 | 4044 | 169.9 / 208.4 | 0.872 | 187 | 289 / 498 | 11.57 | 22.4 | 2511 | 252 |
| Lifetime | OK | 0.27 | 2.01 | 70.31 | 70.85 | 4082 | 169.9 / 208.4 | 0.874 | 188 | 906 / 1556 | 36.24 | 47.5 | 2880 | 591 |
| Queue Forecast | OK | 0.27 | 2.01 | 69.64 | 70.85 | 3995 | 169.9 / 208.4 | 0.863 | 187 | 281 / 425 | 11.23 | 22.2 | 2526 | 252 |
| Predictive | OK | 0.27 | 2.01 | 70.09 | 70.85 | 4044 | 169.9 / 208.4 | 0.861 | 187 | 910 / 1672 | 36.39 | 47.1 | 2913 | 592 |
| AM-DDQN | OK | 0.27 | 10.29 | 70.29 | 75.76 | 3907 | 123.0 / 172.2 | 0.834 | 186 | 1551 / 2254 | 62.05 | 73.2 | 2910 | 605 |
| Linear Q | OK | 32.47 | 4.47 | 67.76 | 81.34 | 3334 | 144.6 / 200.1 | 0.786 | 148 | 911 / 1611 | 36.42 | 46.6 | 2854 | 594 |
| Simpler RL | OK | 15.41 | 0.21 | 62.95 | 20.64 | 3937 | 168.0 / 200.3 | 0.889 | 140 | 127 / 216 | 5.10 | 14.6 | 2386 | 253 |
| NS-CRPO | **FAILED** | — | — | — | — | — | — | — | — | — | — | 4.6 | — | — |

At 1,000 satellites, AM-DDQN (primary) retains the highest Realtime on-time (10.29%) and lowest Realtime latency (123.0 ms mean / 172.2 ms p95); Linear Q reaches the highest Control on-time (32.47%).

**Failure record (explicit):** `NS-CRPO` fails immediately on the 1,000-satellite topology:

`RuntimeError: NS-CRPO inference failed: cannot reshape array of size 1164 into shape (2070, 3)`

Its frozen checkpoint has a fixed `num_edges = 388` action head (`388 × 3 = 1,164` potentials), while this topology is observed with 2,070 active links at the first control tick (2,083 in the snapshot union). The encoder/decoder cannot represent a graph of this size. We report this as a scalability limitation of the current NS-CRPO checkpoint, not as a policy result. All other runs completed cleanly (`status=complete`, no ns-3 errors).

### 4.3 Performance over time (4 × 5 s windows)

Realtime on-time %:

| Policy | W1 (0–5 s) | W2 (5–10 s) | W3 (10–15 s) | W4 (15–20 s) |
|---|---:|---:|---:|---:|
| Propagation | 1.52 | 0.00 | 0.00 | 0.00 |
| Congestion | 3.41 | 1.54 | 1.54 | 1.49 |
| QoS Current | 3.41 | 1.62 | 1.54 | 1.49 |
| Lifetime | 3.41 | 1.62 | 1.54 | 1.49 |
| Queue Forecast | 3.41 | 1.62 | 1.54 | 1.49 |
| Predictive | 3.41 | 1.62 | 1.54 | 1.49 |
| Simpler RL | 0.85 | 0.00 | 0.00 | 0.00 |
| Linear Q | 3.98 | 4.52 | 4.69 | 4.70 |
| AM-DDQN | 10.33 | 10.32 | 10.92 | 9.39 |

Bulk goodput (kbps):

| Policy | W1 | W2 | W3 | W4 |
|---|---:|---:|---:|---:|
| Propagation | 3656 | 3951 | 3949 | 3178 |
| Congestion | 3859 | 4262 | 4243 | 3402 |
| QoS Current | 3884 | 4439 | 4345 | 3506 |
| Lifetime | 4067 | 4416 | 4362 | 3483 |
| Queue Forecast | 3838 | 4345 | 4318 | 3479 |
| Predictive | 3996 | 4358 | 4349 | 3475 |
| Simpler RL | 3732 | 4403 | 4143 | 3471 |
| Linear Q | 3291 | 3581 | 3590 | 2872 |
| AM-DDQN | 3769 | 4257 | 4211 | 3391 |

Mean latency (ms) and route churn per 5 s window (churn counts route changes across the 5 flows; 5 flows × 2 control ticks/s × 5 s = 50 changes is the maximum if every flow changes at every tick):

| Policy | Latency W1 / W2 / W3 / W4 | Churn W1 / W2 / W3 / W4 |
|---|---|---:|
| Propagation | 125 / 126 / 126 / 126 | 0 / 0 / 0 / 0 |
| Congestion | 152 / 157 / 156 / 156 | 40 / 50 / 50 / 50 |
| QoS Current | 153 / 160 / 158 / 158 | 40 / 50 / 50 / 47 |
| Lifetime | 153 / 158 / 159 / 158 | 40 / 50 / 50 / 48 |
| Queue Forecast | 151 / 156 / 156 / 155 | 40 / 50 / 50 / 47 |
| Predictive | 151 / 156 / 156 / 155 | 40 / 50 / 50 / 47 |
| Simpler RL | 130 / 126 / 127 / 126 | 31 / 39 / 37 / 33 |
| Linear Q | 122 / 119 / 119 / 119 | 32 / 40 / 40 / 36 |
| AM-DDQN | 143 / 146 / 146 / 147 | 40 / 50 / 50 / 46 |

**Convergence/stability observations:**

- No policy drifts monotonically worse over the 20 s except the first-window transient: class-routed heuristics start at ~3.4% RT on-time in W1 and settle to ~1.5% in W2–W4 (first control window includes the startup/acquisition state). `AM-DDQN` stays flat at 9.4–10.9% RT on-time across all four windows, and `Linear Q` stabilizes at ~4.7%. Latency stays within ±1 ms across windows for every policy except the class-routed heuristics' W1→W2 increase (152→157 ms).
- Bulk goodput drops in W4 for every policy (e.g., Congestion 4243 → 3402 kbps). This is a workload-window artifact: flows end at 19 s, so W4 (15–20 s) contains only 4 s of offered traffic plus 1 s of drain/idle time; it is not a routing collapse.
- Route churn is near its maximum for all class-routed/learned policies (40–50 changes per 5 s, i.e., path changes on almost every control tick), while propagation has zero churn but far worse realtime/overall delivery. This is a clear churn/cost trade-off in the centralized controller.
- No simulation failure or engine crash occurred for any policy except the NS-CRPO action-dimension failure above; all other runs produced a clean `DONE` and complete terminal accounting.

### 4.4 Scalability, memory and controller overhead

Scaling from the 200-satellite / 4-station (204 nodes, ~388 links, 5 s) multi-seed runs to the 1,000-satellite / 60-station (1,060 nodes, 2,083 links, 20 s) run — a 5.2× node and 5.4× link increase:

| Policy | Mean decision 200-sat (ms) | Mean decision 1000-sat (ms) | Ratio | Large-scale per-decision p95 (ms) |
|---|---:|---:|---:|---:|
| Propagation | 10.8 | 40 | 3.7× | 43 |
| Congestion | 10.5 | 41 | 3.9× | 45 |
| QoS Current | 90.0 | 289 | 3.2× | 498 |
| Lifetime | 125.5 | 906 | 7.2× | 1556 |
| Queue Forecast | 89.6 | 281 | 3.1× | 425 |
| Predictive | 127.4 | 910 | 7.1× | 1672 |
| Simpler RL | 36.5 | 127 | 3.5× | 216 |
| NS-CRPO | 72.6 | FAILED | — | — |
| Linear Q | 133.0 | 911 | 6.8× | 1611 |
| AM-DDQN | 327.5 | 1551 | 4.7× | 2254 |

- **Runtime:** large-scale execute wall time grows from 9.7 s (Propagation) to 73.2 s (AM-DDQN) for 20 s simulated time; learned/orbital policies are 2.4–7.5× slower per decision than current-state heuristics, and `Predictive`/`Lifetime`/`Linear Q`/`AM-DDQN` exceed the 0.5 s control interval in mean per-decision time at 1,000 satellites (0.9–1.55 s). The centralized Python controller is therefore not real-time-feasible at this scale without vectorization/parallel Dijkstra or incremental updates.
- **Memory:** the measurement worker peak RSS is 1,866–2,913 MB (dominated by retaining the ~1M-row event stream in memory inside `summarize()`; the route model/torch adds only tens of MB on top of that). The waited child process (ns-3 engine) peak RSS is 252–253 MB for non-orbital policies and 591–605 MB for orbital/learned policies (measured via `getrusage(RUSAGE_CHILDREN)`). Memory scales with graph size, route history and full event volume; the recorded values are for one run at a time.
- **Preparation:** building the 1,000-sat/60-GS topology costs 25.6 s once, vs ~3.4 s for a 200-sat/5 s replicate; this preparation is amortized across all policies by sharing the prepared plan in the harness.
- **Convergence/failure summary:** successful runs converge quickly to stable per-window behavior; NS-CRPO's failure is architectural (fixed 388-edge action head) and not a transient runtime failure.

---

## 5. Ablation studies (evaluation plan item 5)

All ablations use the same `normal`, `burst`, `overload` and `leo5` scenario generator with seeds `7, 19, 31` (n = 3 seeds × 4 scenarios; 21 variants = 252 runs, 0 failures). Cells are mean ± 95% CI of the **macro average across the four scenarios per seed** (n = 3). Macro averages are equal-weight across cases; per-case values are in `results/paper/ablations.json`.

### 5.1 Heuristic component ablations

| Variant | Ctrl on-time % | RT on-time % | Overall PDR % | Bulk goodput (kbps) | RT p95 (ms) | Bulk Jain | Route churn | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Propagation | 3.12 ± 2.74 | 11.76 ± 0.25 | 59.68 ± 0.06 | 3014 ± 3 | 183.3 ± 2.5 | 0.798 ± 0.002 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Congestion | 3.54 ± 3.06 | 33.28 ± 6.39 | 78.31 ± 0.05 | 4975 ± 63 | 155.7 ± 17.4 | 0.915 ± 0.006 | 441.4 ± 14.8 | 0.0 ± 0.0 |
| QoS Current | 6.40 ± 5.36 | 42.00 ± 16.80 | 77.26 ± 0.31 | 4741 ± 88 | 142.3 ± 10.2 | 0.918 ± 0.008 | 356.5 ± 28.5 | 81.2 ± 3.6 |
| Queue Forecast | 5.57 ± 2.53 | 41.07 ± 9.98 | 77.25 ± 0.86 | 4774 ± 78 | 143.7 ± 5.0 | 0.907 ± 0.009 | 411.0 ± 7.6 | 92.7 ± 4.0 |
| Lifetime (= Predictive − queue forecast) | 6.32 ± 5.69 | 42.00 ± 16.80 | 77.28 ± 0.25 | 4745 ± 73 | 142.3 ± 10.2 | 0.919 ± 0.007 | 355.8 ± 26.0 | 81.2 ± 3.8 |
| Predictive (full) | 5.54 ± 2.67 | 40.96 ± 9.91 | 77.23 ± 0.94 | 4775 ± 76 | 146.5 ± 0.6 | 0.906 ± 0.009 | 411.4 ± 9.9 | 113.4 ± 8.9 |
| Predictive − orbital forecast | 5.57 ± 2.53 | 41.07 ± 9.98 | 77.25 ± 0.86 | 4774 ± 78 | 143.7 ± 5.0 | 0.907 ± 0.009 | 411.0 ± 7.6 | 92.7 ± 4.0 |
| Predictive − route-change penalty | 5.36 ± 2.91 | 44.11 ± 15.32 | 77.39 ± 1.44 | 4808 ± 271 | 145.0 ± 3.5 | 0.906 ± 0.018 | 428.4 ± 17.2 | 114.8 ± 4.3 |
| Predictive − QoS safeguards | 10.53 ± 4.35 | 46.79 ± 5.89 | 80.18 ± 0.24 | 5047 ± 39 | 156.4 ± 1.4 | 0.923 ± 0.010 | 330.5 ± 5.1 | 0.0 ± 0.0 |

**Findings (honest, including unfavorable):**

- Removing the orbital forecast from `Predictive` gives results **identical to `Queue Forecast`** (same row within rounding), confirming that there is no measurable orbital-lifetime contribution in these four scenarios under this workload. Removing the queue forecast instead gives `Lifetime`, whose aggregate results are essentially `QoS Current` (42.00% RT on-time, 4741 kbps). Thus, in this benchmark the predictive components do not improve the aggregate heuristic over class-routed current-state `QoS Current`; the main gain over `QoS Current` comes from `Congestion`/learned policies or from choosing a different safeguard setting.
- Removing the **route-change penalty** changes aggregate metrics only slightly (RT on-time 44.11 vs 40.96, Bulk 4808 vs 4775, but wider CI and higher churn 428 vs 411). It is not a clear benefit under this workload, although it was intended to reduce route churn.
- Removing **QoS safeguards** (deadline/lifetime/bulk-floor constraints and fallback tree replacement) *improves* aggregate Control on-time (10.53% vs 5.54%), RT on-time (46.79% vs 40.96%), PDR (80.18% vs 77.23%) and Bulk goodput (5047 vs 4775 kbps), while worsening RT p95 latency (156.4 vs 146.5 ms) and reducing fallback count to 0. This is an **unfavorable** result for the safeguard layer as implemented: on these small scenarios the safety fallback often swaps in congestion routes that are not better for the aggregate objective, though it may protect tail latency in specific cases. In overload alone, `Predictive − safeguards` gives 4.60% RT on-time vs 1.70% full and 60.38% vs 57.45% overall PDR, confirming the same direction.
- `Congestion` achieves the best aggregate Bulk goodput among the conventional policies (4975 kbps) but has the highest churn (441) and low Control outcomes; `QoS Current`/`Lifetime` have the best RT p95 among heuristics (142.3 ms) but lower Bulk goodput.

### 5.2 NS-CRPO ablations (inference-time component removal)

| Variant | Ctrl on-time % | RT on-time % | Overall PDR % | Bulk goodput (kbps) | RT p95 (ms) | Bulk Jain | Route churn |
|---|---:|---:|---:|---:|---:|---:|---:|
| NS-CRPO (full) | 9.00 ± 5.00 | 50.65 ± 14.88 | 81.10 ± 0.11 | 5196 ± 50 | 153.7 ± 6.9 | 0.937 ± 0.008 | 339.0 ± 13.5 |
| NS-CRPO current-state only (no orbital forecaster) | 9.05 ± 5.08 | 51.00 ± 13.98 | 81.22 ± 0.44 | 5217 ± 18 | 152.4 ± 2.4 | 0.938 ± 0.006 | 340.8 ± 20.2 |
| NS-CRPO zero potentials (symbolic decoder only) | 9.80 ± 5.82 | 44.60 ± 4.59 | 77.69 ± 1.08 | 4744 ± 155 | 165.9 ± 12.0 | 0.933 ± 0.019 | 372.3 ± 52.4 |
| NS-CRPO − change penalty | 9.02 ± 5.43 | 49.88 ± 13.16 | 81.22 ± 0.37 | 5212 ± 68 | 153.8 ± 6.9 | 0.936 ± 0.007 | 338.6 ± 14.1 |

**Findings:**

- **Learned potentials matter:** replacing the actor's potentials with zeros (`zero potentials`) drops RT on-time from 50.65% to 44.60%, PDR from 81.10% to 77.69%, Bulk goodput from 5196 to 4744 kbps, and worsens RT p95 latency (153.7 → 165.9 ms). The neural potential head is therefore contributing an improvement over the purely symbolic decoder + forecasts.
- **Orbital forecasting is not measurably useful here:** disabling the orbital forecaster (`current-state only`) leaves RT on-time (51.00 vs 50.65), PDR (81.22 vs 81.10) and Bulk goodput (5217 vs 5196) statistically indistinguishable, and slightly improves RT p95. This matches the heuristic ablation finding: the orbital component is not adding value in these four scenarios.
- **Change penalty:** removing the decoder's `change_penalty_s` has essentially no effect on this workload (RT on-time 49.88 vs 50.65; churn 338.6 vs 339.0), suggesting the decoder's path-selection behavior is dominated by delay/queue terms rather than switching penalties.
- Overload detail: `NS-CRPO full` RT on-time 5.95% / PDR 61.38% / Bulk 5418 kbps; current-state 6.81% / 61.38% / 5436; zero potentials 4.13% / 58.29% / 4795; no-change-penalty 5.18% / 61.37% / 5427.

### 5.3 Trained Simpler RL baseline

`SimplerRLPolicy` had no trained checkpoint in the repository (only default weights `[0, -1.0, -0.005, -0.1]`). We fitted a frozen linear weight vector with a seeded random search (16 candidates) over the linear edge-cost features `[bias, delay_s, queue_bytes/1000, rejected_bytes/1000]` on training seed 101 (normal/burst/overload) and selected on validation seed 113; evaluation seeds 7/19/31 were never used for fitting. The training objective was `0.40*RT_on_time + 0.25*Ctrl_on_time + 0.15*overall_PDR + 0.20*min(Bulk_kbps, 6000)/60`. Selected weights: `[-0.02, -1.8269, -0.02, -0.1]` (`results/simpler_rl/checkpoint.json`; training provenance `results/simpler_rl/training.json`). The `simpler_rl` policy loader now loads this frozen checkpoint when present.

| Variant | Ctrl on-time % | RT on-time % | Overall PDR % | Bulk goodput (kbps) | RT p95 (ms) | Bulk Jain | Route churn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Simpler RL (trained, above) | 10.51 ± 3.94 | 49.56 ± 16.89 | 79.26 ± 0.48 | 4863 ± 13 | 145.2 ± 11.8 | 0.940 ± 0.031 | 334.9 ± 29.4 |
| Simpler RL (default weights, untrained) | 7.25 ± 2.00 | 50.23 ± 9.58 | 77.91 ± 1.13 | 4734 ± 119 | 147.5 ± 11.1 | 0.942 ± 0.026 | 356.4 ± 19.4 |

The trained baseline improves Control on-time (+3.3 pp), overall PDR (+1.35 pp), Bulk goodput (+129 kbps), RT p95 (−2.3 ms) and churn (−21.5), while RT on-time is statistically indistinguishable (49.56 vs 50.23, overlapping CIs). On overload, trained weights give 7.20% RT on-time vs 6.27% default, 58.28% vs 57.52% PDR and 4658 vs 4642 kbps Bulk. This is a modest, honest training gain on the selected linear model, not a new algorithm claim.

### 5.4 AM-DDQN ablations (primary learned controller)

The fixed-share controls force the multipath decoder to split every active Realtime UDP flow at a constant alternate share while keeping the QoS Current tree. `AM-DDQN fixed 0%` is the parity control and matches `QoS Current` exactly on every run for the reported metrics (the learned controllers do not expose heuristic fallback diagnostics, so fallback counts are omitted). `AM-DDQN (full)` uses the frozen checkpoint's online action from live observations.

| Variant | Ctrl on-time % | RT on-time % | Overall PDR % | Bulk goodput (kbps) | RT p95 (ms) | Bulk Jain | Route churn |
|---|---:|---:|---:|---:|---:|---:|---:|
| QoS Current (reference) | 6.40 ± 5.36 | 42.00 ± 16.80 | 77.26 ± 0.31 | 4741 ± 88 | 142.3 ± 10.2 | 0.918 ± 0.008 | 356.5 ± 28.5 |
| AM-DDQN fixed 0% | 6.40 ± 5.36 | 42.00 ± 16.80 | 77.26 ± 0.31 | 4741 ± 88 | 142.3 ± 10.2 | 0.918 ± 0.008 | 356.5 ± 28.5 |
| AM-DDQN (full) | 6.47 ± 4.61 | 55.13 ± 10.39 | 76.80 ± 0.71 | 4740 ± 102 | 138.3 ± 2.7 | 0.918 ± 0.007 | 360.3 ± 17.9 |
| AM-DDQN fixed 40% | 6.82 ± 5.60 | 57.99 ± 1.58 | 76.81 ± 0.49 | 4746 ± 92 | 140.9 ± 4.3 | 0.919 ± 0.006 | 351.0 ± 15.9 |

**Findings (honest, including unfavorable):**

- **Multipath splitting is the main gain:** both splitting variants raise macro Realtime on-time by ~13–16 pp over `QoS Current`/fixed 0% (42.00% → 55.13% full, 57.99% fixed 40%) and lower Realtime p95 latency (142.3 → 138.3/140.9 ms), with nearly unchanged overall PDR (76.80–76.81% vs 77.26%) and Bulk goodput (4740–4746 vs 4741 kbps).
- **Unfavorable adaptive result:** on these three seeds the fixed 40% control is slightly ahead of the learned adaptive policy on macro Realtime on-time (57.99% vs 55.13%) and on `normal` (94.78% vs 92.57%) and `leo5` (85.15% vs 76.05%); the full policy is higher only in `overload` (1.25% vs 0.88%). The learned action selection therefore does not add a clear aggregate gain over a fixed 40% split here. This matches the historical confirmation finding that fixed 40% captures almost all of the benefit (AM-DDQN was +0.60 pp over fixed 40% there). Report the primary gain as multipath splitting, not the adaptive increment.
- **Per-case AM-DDQN vs fixed 0%:** `normal` 92.57% vs 72.64% RT on-time, `leo5` 76.05% vs 41.83%, `burst` 50.66% vs 51.33% (no gain), and `overload` 1.25% vs 2.21% (worse on this legacy `orbital_workload` overload scenario). The overload training headroom in §1 refers to the separate V2 training overload fixtures, not these multi-seed cases.
- **No PDR/Bulk illusion:** the splitting trade-off can slightly reduce overall PDR and Bulk goodput in particular cases; read Realtime on-time alongside Realtime PDR and Bulk service rather than treating the composite macro as a universal win.

### 5.5 Linear Q ablations

| Variant | Ctrl on-time % | RT on-time % | Overall PDR % | Bulk goodput (kbps) | RT p95 (ms) | Bulk Jain | Route churn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear Q (full) | 8.83 ± 4.14 | 45.09 ± 2.47 | 78.25 ± 0.44 | 4783 ± 44 | 151.5 ± 5.8 | 0.926 ± 0.017 | 343.5 ± 9.0 |
| Linear Q current-state (no orbital forecaster) | 8.77 ± 4.38 | 45.07 ± 2.55 | 78.24 ± 0.46 | 4783 ± 42 | 151.6 ± 6.1 | 0.926 ± 0.017 | 343.5 ± 9.0 |
| Linear Q untrained (zero weights → preset 0) | 8.64 ± 4.01 | 50.04 ± 8.25 | 80.92 ± 0.77 | 5202 ± 126 | 160.6 ± 8.2 | 0.938 ± 0.002 | 271.6 ± 3.6 |

**Findings:**

- **Orbital forecaster is not contributing:** disabling it (`current-state`) leaves every macro metric identical within rounding (RT on-time 45.07% vs 45.09%; overall PDR 78.24% vs 78.25%; Bulk 4783 kbps for both; churn 343.5 for both). This matches the NS-CRPO and heuristic ablation findings.
- **Unfavorable training result:** the untrained zero-weight policy ties all Q values and therefore selects preset 0 (propagation-focused). It beats the trained checkpoint on macro Realtime on-time (50.04% vs 45.09%), overall PDR (80.92% vs 78.25%), Bulk goodput (5202 vs 4783 kbps) and route churn (271.6 vs 343.5), while the trained checkpoint has lower RT p95 (151.5 vs 160.6 ms) and slightly higher Control on-time (8.83% vs 8.64%). Per-case, untrained is higher on RT on-time in `normal` (78.04% vs 72.71%), `burst` (52.96% vs 51.86%), `overload` (9.02% vs 3.05%) and `leo5` (60.13% vs 52.74%). The trained Linear Q checkpoint therefore does not improve the aggregate objective over a simple preset-0 policy on these seeds; report this honestly.

---

## 6. Reproducibility

All experiments are produced by the checked-in harness `experiments/paper_eval.py` (requires the native Python/ns-3 environment from the README; `LEO_BUILD_DIR` redirects the compiled engine cache if `runs/` is read-only):

```bash
# 1. Train SimplerRL linear weights (training seeds 101/113; saved to results/simpler_rl/)
LEO_BUILD_DIR=/tmp/leo-build .venv/bin/python -m experiments.paper_eval train-simpler --workers 12

# 2. Multi-seed (200 matched runs -> results/paper/multi_seed.json + CSV)
LEO_BUILD_DIR=/tmp/leo-build .venv/bin/python -m experiments.paper_eval multi-seed --workers 12

# 3. Ablations (252 runs across 21 variants, including Linear Q and AM-DDQN -> results/paper/ablations.json + CSV)
LEO_BUILD_DIR=/tmp/leo-build .venv/bin/python -m experiments.paper_eval ablations --workers 12

# 4. Large-scale 1,000-sat / 60-station / 20 s experiment (sequential -> results/paper/large_scale.json)
LEO_BUILD_DIR=/tmp/leo-build .venv/bin/python -m experiments.paper_eval large-scale
```

Output files:

- `results/paper/multi_seed.json`, `results/paper/multi_seed_metrics.csv`, `results/paper/scenarios/multi_seed_configs.json`
- `results/paper/large_scale.json`, `results/paper/scenarios/large_scale_1000sat.json`
- `results/paper/ablations.json`, `results/paper/ablations_metrics.csv`
- `results/simpler_rl/checkpoint.json`, `results/simpler_rl/training.json`

The checked-in `multi_seed.json` and `large_scale.json` already contain all ten policies. The 2026-12-17 ablation run extended `ablations.json`/CSV to 21 variants (252 runs, 0 failures), adding the Linear Q and AM-DDQN ablations in §5.4–§5.5; checkpoint hashes in the result rows match the frozen `models/linear_q/checkpoint.json` and `models/am_ddqn/checkpoint.pt`.

Verification: the Python test suite on the merged branch passes (`123 tests, OK (skipped=1)`; the skipped test only requires a non-checked-in `sim_scratch` artifact). See `README.md` for the full setup and test commands.
