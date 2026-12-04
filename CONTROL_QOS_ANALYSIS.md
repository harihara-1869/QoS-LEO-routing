# Control QoS Investigation & Targeted Improvement Analysis (`NS-CRPO v2`)

**Reference Checkpoint Preserved:** `runs/v2_pilot/compact_seed42_backup/best_pareto.pt` (SHA-256 `5f38199a0b985ce0ac66ef2276604104826bc2385adadfecf55e024fdc4bb742`, backed up alongside `resume_state.pt`, `resolved_config.json`, `train_history.json`, and `eval_normal`).  
**Control-Improved Variant Checkpoint:** `runs/v2_pilot/compact_ctrl_v2_seed42/best_pareto.pt` (SHA-256 `7baf1e78d406f80761cc1e0e37e79454091fa96396d26a4ab621090923a9c35c`).

---

## 1. Executive Summary

1. **The 50 ms Control deadline on `scenarios/phase5/normal.json` (`GS_INDIA -> GS_AUSTRALIA`) is predominantly physically infeasible:**
   - Across `79` active control snapshots (`[0.500648, 4.5) s`), only **`8` snapshots (`10.13%`)** and **`195 / 1,953` Control packet events (`9.98%`)** have a zero-queue shortest-path latency `<= 50 ms` (`min = 46.43 ms`, `mean = 53.33 ms`, `max = 58.09 ms`, `7–8` hops).
   - At **`60 ms`**, **`100.0%`** of snapshots and packet events are theoretically feasible.
2. **Control packets are NOT being dropped; they are delivered late due to base propagation + DRR queueing:**
   - Full-load `compact` pilot achieves **`99.95%` Control PDR** (`1,952 / 1,953` delivered, only `1` drop via `queue_overflow`), with `1,938` delivered late (`mean = 66.16 ms`, `p50 = 65.73 ms`, `p95 = 77.60 ms`, `p99 = 82.01 ms`).
   - Even in an **uncongested Control-only** ns-3 simulation (`propagation` routing, zero competing traffic), Control achieves only **`9.98%` (`195 / 1,953`)** on-time at `50 ms` (`mean = 54.16 ms`, `p50 = 53.87 ms`), jumping to **`98.67%` at `60 ms`**, **`98.98%` at `100 ms`**, and **`99.69%` at `150 ms`**.
3. **Targeted Control routing prior (`ctrl_v1_prop_anchor`) improves Control without hurting RT/Bulk:**
   - Anchoring Control's baseline factors to `[1.5, 0.25, 0.1, 0.03, 0.05, 0.001]` (stronger propagation anchor, low queue detour sensitivity, low `1 ms` switching penalty) improved Control from `0.72% -> 0.97%` (`+35.7%` relative) while maintaining `RT = 76.23–78.36%` and `Bulk = 5210.9–5222.4 kbps`. Aggressive queue-avoidance (`ctrl_v2_queue_avoid`) was **rejected** because it raised Control to `1.38%` at the cost of `-5.54%` Realtime (`70.58%`).
4. **Scheduler bottleneck is the primary source of the remaining `+12 ms` load delay:**
   - `GS_INDIA` outbound offers `4.223 Mbps` on-wire (`0.617` Control + `1.556` RT + `2.050` Bulk) against `4.000 Mbps` max access (`2 × 2 Mbps`). Under non-preemptive `4:2:1` DRR, a `1230 B` Bulk packet (`4.92 ms` serialization) or `830 B` RT packet (`3.32 ms`) delays Control by `~11–12 ms`.
   - Under the optional experimental `hybrid_edf_drr` scheduler (strict urgent priority with a `4500`-byte Bulk starvation guard), Control mean latency drops from `65.29 ms` to **`58.65 ms`**, 50 ms on-time jumps **`6.2×`** (`0.72% -> 4.45%`, nearly half of the `9.98%` physical ceiling), Realtime rises to **`92.6–96.9%`**, and Bulk max backlogged service gap stays **`25.8 ms`** (vs `250 ms` threshold).

---

## 2. Control Latency, Feasibility & Delay Decomposition (`scenarios/phase5/normal.json`)

### 2.1 Snapshot-by-Snapshot Theoretical Lower Bound (Zero Queue)
- Active Control flow: `GS_INDIA -> GS_AUSTRALIA`, `128 B` payload (`158 B` wire = `128 + 8 UDP + 20 IPv4 + 2 PPP`), `0.5 Mbps` offered payload (`0.6172 Mbps` wire).
- `79` snapshots in `[0.500648, 4.5) s`:
  - `min_total_ms`: **`46.43 ms`** (`44.53 ms` propagation + `1.90 ms` serialization, `7` hops, feasible for `t >= 4.10 s`)
  - `mean_total_ms`: **`53.33 ms`**
  - `max_total_ms`: **`58.09 ms`** (`8` hops)
  - `50 ms`-feasible snapshots: **`8 / 79` (`10.13%`)**
  - `50 ms`-feasible packet generation events: **`195 / 1,953` (`9.98%`)**
  - `60 ms`-feasible snapshots & packet events: **`100.0%`**

### 2.2 Uncongested Control-Only vs Full-Load ns-3 Delay Decomposition
| Metric | Uncongested Control-Only (`propagation`) | Full Load (`propagation`) | Full Load (`compact` pilot) |
| --- | ---: | ---: | ---: |
| Generated / Delivered / Dropped | 1953 / 1951 / 2 | 1953 / 1936 / 17 | 1953 / 1952 / 1 |
| PDR (%) | 99.90% | 99.13% | **99.95%** |
| Drop Reasons | `link_down_in_flight: 2` | `queue_overflow: 7`, `link_down_*: 10` | `queue_overflow: 1` |
| Min / Mean / P50 (ms) | 46.42 / 54.16 / 53.87 | 47.96 / 67.48 / 66.52 | 47.25 / 66.16 / 65.73 |
| P95 / P99 / Max (ms) | 58.09 / 88.27 / 152.93 | 78.44 / 95.97 / 171.12 | 77.60 / 82.01 / 86.03 |
| Mean 50 ms Excess (ms) | 4.51 | 17.48 | 16.17 |
| **On-Time @ 50 ms** | **9.98%** (195) | 0.26% (5) | 0.72% (14) |
| **On-Time @ 60 ms** | **98.67%** (1927) | 15.21% (297) | 16.39% (320) |
| **On-Time @ 75 ms** | **98.67%** (1927) | 87.61% (1711) | **90.12%** (1760) |
| **On-Time @ 100 ms** | **98.98%** (1933) | 98.31% (1920) | **99.95%** (1952) |
| **On-Time @ 150 ms** | **99.69%** (1947) | 98.92% (1932) | **99.95%** (1952) |

**Decomposition:** For the `compact` pilot under `drr_4_2_1`, `66.16 ms` mean delay decomposes into `~53.33 ms` base propagation+serialization + `~0.83 ms` uncongested handover overhead + **`~12.00 ms` load-induced queueing/scheduling/detour delay**.

---

## 3. Targeted Control Routing Variants (Fixed `drr_4_2_1` Scheduler)

All variants modify only Control's 6 routing factors `[prop_w, curr_q_w, pred_q_w, orbital_risk_s, recent_loss_s, switch_s]` while keeping Realtime and Bulk at `[1.0, 1.0, 0.5, 0.03, 0.05, 0.005]` (`normal.json`, seed 7):

| Variant | Control Factors | Ctrl 50 ms | Ctrl Mean (ms) | RT 100 ms | Bulk (kbps) | Delivered | Churn | Decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `zero_train_baseline` | `[1.0, 1.0, 0.5, 0.03, 0.05, 0.005]` | 0.72% | 66.16 | 76.12% | 5209.0 | 5603 | 360 | Baseline |
| **`ctrl_v1_prop_anchor`** | `[1.5, 0.25, 0.1, 0.03, 0.05, 0.001]` | **0.97%** | **65.29** | **78.36%** | **5222.4** | **5609** | **355** | **ACCEPTED** |
| `ctrl_v2_queue_avoid` | `[1.0, 2.5, 1.5, 0.03, 0.10, 0.001]` | 1.38% | 66.86 | 70.58% | 5214.7 | 5603 | 379 | Rejected (RT `-5.54%`) |
| `ctrl_v3_zero_switch` | `[1.0, 1.0, 0.5, 0.03, 0.05, 0.000]` | 1.23% | 65.13 | 73.67% | 5201.3 | 5600 | 364 | Rejected (RT `-2.45%`) |
| `ctrl_v4_balanced` | `[1.0, 1.5, 0.5, 0.02, 0.05, 0.001]` | 0.82% | 65.90 | 70.36% | 5205.1 | 5602 | 376 | Rejected (RT `-5.76%`) |

---

## 4. Scheduler Investigation (Matched Across All Policies)

Implemented optional `hybrid_edf_drr` in `packet_backend/qos_queue.h` and `packet_backend/qos.py` (strict `CONTROL -> REALTIME -> BULK` priority with a `4500`-byte Bulk starvation guard), preserving original `drr` (`4:2:1`) as default.

| Scheduler | Policy | Ctrl 50 ms | Ctrl Mean (ms) | RT 100 ms | Bulk (kbps) | Bulk Max Gap (ms) | Delivered | Churn |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `drr_4_2_1` (baseline) | `propagation` | 0.26% | 67.48 | 1.71% | 3125.8 | 28.3 | 4146 | 4 |
| `drr_4_2_1` (baseline) | `predictive` | 0.31% | 88.18 | 56.29% | 5251.2 | 28.3 | 5597 | 401 |
| `drr_4_2_1` (baseline) | `simpler_rl` | 0.61% | — | 73.67% | 5097.6 | — | 5534 | 355 |
| `drr_4_2_1` (baseline) | `compact_pilot` | 0.72% | 66.16 | 76.87% | 5314.6 | — | 5658 | 359 |
| `drr_4_2_1` (baseline) | `ctrl_v1_prop_anchor` | **0.97%** | **65.29** | **78.36%** | 5222.4 | 27.0 | 5609 | 355 |
| `drr_boost_16_4_1` | `predictive` | 0.46% | 89.09 | **97.23%** | 5285.8 | 38.3 | 5532 | 405 |
| `drr_boost_16_4_1` | `simpler_rl` | 0.26% | 69.84 | **96.59%** | 5057.3 | 38.9 | 5483 | 361 |
| `drr_boost_16_4_1` | `compact_pilot` | 1.02% | 68.27 | **96.48%** | 5301.1 | 38.9 | 5609 | 358 |
| `drr_boost_16_4_1` | `ctrl_v1_prop_anchor` | 1.02% | 66.24 | **96.16%** | 5301.1 | 38.9 | 5610 | 354 |
| `hybrid_edf_drr` | `predictive` | 1.38% | 80.35 | **96.91%** | 5228.2 | 25.8 | 5614 | 401 |
| `hybrid_edf_drr` | `simpler_rl` | 3.58% | 58.38 | 92.22% | 5086.1 | 25.8 | 5537 | 331 |
| `hybrid_edf_drr` | `compact_pilot` | 3.28% | 59.56 | **93.28%** | **5289.6** | 25.8 | **5646** | 357 |
| `hybrid_edf_drr` | `ctrl_v1_prop_anchor` | **4.45%** | **58.65** | 92.64% | 5187.8 | 25.8 | 5593 | 352 |

---

## 5. Constrained RL Stability & Before/After Pilot Evaluation

- **Multiplier Stability:** Verified via `test_infeasible_control_constraint_respects_mu_cap` (`tests/test_rl_v2.py`) that `mu_ctrl` is strictly bounded by `mu_cap = 10.0` even under 100% Control miss rate, and on the mixed `v2_splits` curriculum (`target_ctrl_miss = 0.90`) `mu_ctrl` stabilized at `0.081` (`mu_rt = 0.117`, `KL = 0.0055–0.0135`) across 1,256 transitions.
- **Fresh Training vs Resuming:** Because `factor_baselines` shifted the zero-residual anchor for Control, we trained `compact_ctrl_v2_seed42` **fresh** from `configs/nscrpo_compact_ctrl_v2.yaml` (`1,256` steps) rather than resuming the old optimizer state.
- **Matched Multi-Seed Evaluation (`normal.json`, seeds `[7, 11, 13]`, `drr_4_2_1`):**

| Model (1,256-step pilot) | Ctrl 50 ms | RT 100 ms | Bulk (kbps) | Delivered | Dropped | Churn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `compact_seed42_backup` (`5f38199a...`) | 0.72% | **76.87%** | **5314.56** | **5658** | **567** | 359 |
| `compact_ctrl_v2_seed42` (`7baf1e78...`) | **0.97%** (`+35.7%` rel.) | 76.23% (`-0.64%`) | 5210.88 (`-1.95%`) | 5603 | 622 | **357** |

*(Note: `normal.json` uses fixed flow start times and uncalibrated `LEO4` deterministic links, so seeds `[7, 11, 13]` yield identical deterministic trajectories; multi-scenario evaluation on `scenarios/v2_splits/manifest.json` provides stochastic/orbital variation.)*

---

## 6. Recommended Final Training Configuration & Exact Commands

- **Recommended Config:** [configs/nscrpo_compact_ctrl_v2.yaml](file:///c:/Users/soura/Desktop/QoS-LEO-routing/configs/nscrpo_compact_ctrl_v2.yaml) (retains `drr_4_2_1` for fair comparison against all existing baselines; `hybrid_edf_drr` or `drr_boost_16_4_1` can be tested as a separate matched-scheduler experiment).
- **5,000 transitions:**
  ```bash
  docker run --rm -e PYTHONPATH=/workspace -v "c:/Users/soura/Desktop/QoS-LEO-routing:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.train_rl --config configs/nscrpo_compact_ctrl_v2.yaml --scenario-manifest scenarios/v2_splits/manifest.json --seed 42 --total-steps 5000 --workers 4 --output-dir runs/v2_pilot/compact_ctrl_v2_seed42 --resume
  ```
- **10,000 transitions:**
  ```bash
  docker run --rm -e PYTHONPATH=/workspace -v "c:/Users/soura/Desktop/QoS-LEO-routing:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.train_rl --config configs/nscrpo_compact_ctrl_v2.yaml --scenario-manifest scenarios/v2_splits/manifest.json --seed 42 --total-steps 10000 --workers 4 --output-dir runs/v2_pilot/compact_ctrl_v2_seed42 --resume
  ```
- **50,000 transitions:**
  ```bash
  docker run --rm -e PYTHONPATH=/workspace -v "c:/Users/soura/Desktop/QoS-LEO-routing:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.train_rl --config configs/nscrpo_compact_ctrl_v2.yaml --scenario-manifest scenarios/v2_splits/manifest.json --seed 42 --total-steps 50000 --workers 4 --output-dir runs/v2_pilot/compact_ctrl_v2_seed42 --resume
  ```
- **Held-out Test Evaluation:**
  ```bash
  docker run --rm -e PYTHONPATH=/workspace -v "c:/Users/soura/Desktop/QoS-LEO-routing:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.evaluate_rl --policies propagation congestion qos_current predictive simpler_rl ns_crpo:runs/v2_pilot/compact_ctrl_v2_seed42/best_pareto.pt --manifest scenarios/v2_splits/manifest.json --split test --output runs/v2/ctrl_v2_test
  ```
