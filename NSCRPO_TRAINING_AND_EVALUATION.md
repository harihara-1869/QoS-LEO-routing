# NS-CRPO v2: Training, Architecture, and Evaluation Guide

**Authoritative System Reference for `QoS-LEO-routing` (`NS-CRPO v2`)**  
**Finalized Configuration:** `75 ms` Control deadline, `100 ms` Realtime deadline, `hybrid_edf_drr` scheduler (with `drr` `4:2:1` preserved as baseline), `LEO6` ns-3.44 packet engine.

---

## 1. Model Architecture and Methodology

`QoS-LEO-routing` separates **neural policy parameterization** (continuous routing factor selection) from **symbolic graph decoding** (loop-free reverse Dijkstra trees) and **authoritative packet simulation** (compiled C++20 `ns-3.44` engine).

### 1.1 Routing Policies & Baselines

1. **Conventional Heuristics (6 modes in `packet_backend/controller.py` & `predictive.py`):**
   - `propagation`: Shortest-path Dijkstra on current link propagation delay.
   - `congestion`: Current propagation delay + directed queued wire bytes $\times 8 / \text{capacity}$.
   - `qos_current`: Class-aware current queue delay + switching penalty (`5 ms`), no forecasts.
   - `lifetime`: `qos_current` + `OrbitalForecaster` link availability/lifetime barrier.
   - `queue_forecast`: `qos_current` + `QueueForecaster` EWMA backlog prediction.
   - `predictive`: Combined `QueueForecaster` + `OrbitalForecaster` + service safeguards + switching penalty.
2. **Legacy `SimplerRLPolicy` (`simpler_rl` / `linear_heuristic` in `packet_backend/learning/simpler_rl.py`):**
   - Deterministic linear heuristic with fixed weights $w = [0.0, -1.0, -0.005, -0.1]$ over per-edge features $[1, d_{\text{prop}}, q_{\text{bytes}}/1000, \text{rejected}_{\text{bytes}}/1000]$. Preserved unchanged for historical benchmarking.
3. **Genuine `LinearQPolicy` (`linear_q` in `packet_backend/learning/simpler_rl.py`):**
   - Semi-gradient TD(0) linear Q-learning over **7 calibrated valid routing presets** (`LINEAR_Q_PRESETS`, each a $3 \times 6$ factor matrix).
   - State-action value: $Q_\theta(s, a) = \theta_a^\top [s, 1]$ where $s \in \mathbb{R}^{32}$ is the causal compact graph state (`GraphFeatureBuilder`).
   - Trains with $\epsilon$-greedy exploration ($\epsilon: 0.30 \to 0.05$) and TD target $y = r + \gamma (1 - \text{terminated}) \max_{a'} Q_\theta(s', a')$; evaluates deterministically via $\arg\max_a Q_\theta(s, a)$.
4. **Stage A — `CorrectedMLPActorCritic` (`ns_crpo_corrected_mlp` in `graph_models.py`):**
   - Preserves the legacy $16,100$-dim flat observation (`GraphObservationEncoder`) and $388 \times 3$ edge-potential action space (`NeuroSymbolicTreeDecoder`), but replaces the broken clipped-Normal log-prob with `LatentTanhGaussian`, fixes $(c, \text{src}, \text{dst})$ hysteresis, and removes `features.detach()` so critic gradients flow through the shared backbone.
5. **Stage B — `CompactActorCritic` (`ns_crpo_compact` in `graph_models.py`, Recommended Primary Model):**
   - **Input:** Causal global summary vector $s \in \mathbb{R}^{32}$ (`compact_vec` from `GraphFeatureBuilder`).
   - **Backbone:** 2-layer MLP (`32 -> 128 -> 128`) with `LayerNorm` and `SiLU`.
   - **Actor Head:** Linear(`128 -> 18`) initialized near zero (`gain=1e-3`, zero bias) + learnable `actor_log_std` ($\mathbb{R}^{18}$, initialized at $\ln(0.15)$). At $z = 0$, $\tanh(z) = 0$ reproduces the exact calibrated baseline routing factors.
   - **Critic Heads:** 4 independent 2-layer heads (`128 -> 64 -> 1`) for $V_{\text{primal}}(s)$, $V_{\text{ctrl}}(s)$, $V_{\text{rt}}(s)$, and $V_{\text{bulk}}(s)$.
6. **Stage C — `GNNActorCritic` (`ns_crpo_gnn` in `graph_models.py`):**
   - **Input:** Variable-size directed graph $(x \in \mathbb{R}^{N \times 12}, \text{edge\_index} \in \mathbb{Z}^{2 \times E_{\text{dir}}}, \text{edge\_attr} \in \mathbb{R}^{E_{\text{dir}} \times 32}, \text{flow\_index} \in \mathbb{Z}^{2 \times F}, \text{flow\_attr} \in \mathbb{R}^{F \times 10}, \text{compact\_vec} \in \mathbb{R}^{32})$.
   - **Backbone:** 3-layer `EdgeAwareMPNNLayer` (pure PyTorch `index_add_` over incoming and outgoing directed edges, `LayerNorm`, `SiLU`, residual connections) with hidden size `64`, followed by demand-conditioned flow pooling (`[h_src, h_dst, flow_attr] -> 64`), node mean/max pooling, concatenation with `compact_vec` (`64*3 + 32 = 224 -> 128`), and the same 18-dim `LatentTanhGaussian` actor and 4 critic heads.

### 1.2 Causal State Representation (`packet_backend/learning/graph_encoder.py`)

All features are strictly causal (no future topology snapshots, future flow rates, or future packet outcomes):
- **Node features ($F_{\text{node}} = 12$):** ground-station indicator, normalized in/out degree, per-class aggregate queue KB (C/R/B), per-class local active demand counts, mean outgoing capacity, handover flag, active flag.
- **Directed edge features ($F_{\text{edge}} = 32$):** nominal & applied propagation delay, capacity, ground-link indicator, active flag, per-class queue byte utilization (C/R/B), per-class packet occupancy (C/R/B), per-class recent arrival rate, service rate, rejection rate (computed over actual $\Delta t$), per-class predicted queue utilization & overflow pressure, orbital lifetime lower/upper bounds, censoring & model-known masks, predicted delay, and previous-route usage fraction.
- **Flow features ($F_{\text{flow}} = 10$):** class one-hot (3), normalized payload size, deadline, has-deadline mask, is-TCP mask, causal offered rate, causal delivered rate, recent miss ratio.
- **Compact summary ($F_{\text{compact}} = 32$):** mean/max per-class queue utilization, mean/max predicted queue utilization, mean/max recent loss rates, active flow counts, recent miss rates, min/mean orbital lifetime, active/ground link counts, handover indicator, and normalized DRR weights.

### 1.3 Action Space & Symbolic Tree Decoder (`NeuroSymbolicFactorDecoder`)

The policy outputs an 18-dimensional latent vector $z \in \mathbb{R}^{18}$, mapped via $u = \tanh(z) \in (-1, 1)^{18}$ to $3 \times 6$ bounded positive routing factors (one 6-tuple per class $c \in \{\text{CONTROL}, \text{REALTIME}, \text{BULK}\}$):
$$f_{c,j} = b_{c,j} + \begin{cases} u_{c,j}(h_j - b_{c,j}), & u_{c,j} \ge 0 \\ u_{c,j}(b_{c,j} - l_j), & u_{c,j} < 0 \end{cases}$$
where the 6 factors per class are:
1. `prop_weight` $\in [0.5, 2.0]$ (propagation delay multiplier)
2. `curr_queue_weight` $\in [0.0, 5.0]$ (current DRR queueing delay multiplier)
3. `pred_queue_weight` $\in [0.0, 5.0]$ (predicted queueing delay multiplier)
4. `orbital_risk_weight` $\in [0.0, 0.25]\text{ s}$ (bounded linear risk $\cdot \max(0, 1 - \text{lt}/H_{\text{orb}})$ for uncensored links)
5. `recent_loss_weight` $\in [0.0, 0.50]\text{ s}$ (penalty proportional to recent directional rejection rate)
6. `switch_weight` $\in [0.0, 0.05]\text{ s}$ (hysteresis penalty keyed immutably by `(c, src, dst)`)

**Control-Improved Factor Baselines (`b`):**
- `CONTROL`: `[1.5, 0.25, 0.1, 0.03, 0.05, 0.001]` — anchors shortest propagation path, avoids unnecessary detours, and uses a low `1 ms` switching penalty.
- `REALTIME`: `[1.0, 1.0, 0.5, 0.03, 0.05, 0.005]`
- `BULK`: `[1.0, 1.0, 0.5, 0.03, 0.05, 0.005]`

For each class $c$ and destination $d$, `NeuroSymbolicFactorDecoder` runs reverse Dijkstra over currently active links (enforcing `non_transit_nodes`), guaranteeing cycle-free per-destination forwarding trees.

### 1.4 Forecasting & Scheduling

- **Queue Forecasting (`QueueForecaster` in `prediction.py`):** EWMA of observed arrival and service rates over actual $\Delta t$ (idempotent on repeated timestamps, resets on link down/up), predicting $\hat{Q}_c = \text{clip}(Q_c + (A_c - S_c) H_q, 0, B_c)$.
- **Orbital Forecasting (`OrbitalForecaster` in `prediction.py`):** Replays public SGP4/Skyfield geometry on the physical update grid without reading future snapshots or traffic schedules.
- **Scheduling (`ClassQueue` in `qos_queue.h`):**
  - `drr` (original baseline): Work-conserving byte DRR with weights `4:2:1`, `1500 B` base quantum, and reserved per-class queue slots (`13/13/14` for `queue_packets=40`).
  - `hybrid_edf_drr` (selected final scheduler): Serves `CONTROL` (0) $\to$ `REALTIME` (1) $\to$ `BULK` (2) strictly by urgency, **except** when `BULK` is non-empty and `bulkUrgentBytes >= 4500 B` (`3 * quantum`), at which point 1 Bulk packet is served and the counter resets, preventing Bulk starvation.

---

## 2. Reinforcement Learning Methodology

### 2.1 Environment Lifecycle (`SatelliteRoutingEnv` + `LEO6` `EngineSession`)

1. `reset(seed)` prepares the scenario (`LEO6`), compiles/reuses the atomic `leo-ns3` binary, starts `EngineSession`, reads the initial `STATE` block, and computes cached forecasts (`CausalFeaturePipeline`).
2. At each control tick ($50\text{ ms}$), the policy maps observations to 18 factors $\to$ loop-free routes $\to$ `validate_routes` $\to$ `ROUTES` written to `ns-3` stdin.
3. `ns-3` executes until the next control tick or horizon (`5.0 s`), emitting `STATE` or `TERMINAL` (final interval $[4.95, 5.00)\text{ s}$ before `DONE`). Every urgent packet's deadline outcome is resolved **at most once** in nanosecond integer time via `ExpireUdp` / `ReceiveUdp` / `Finish`.

### 2.2 Reward & CMDP Formulation (`rewards.py`, `constraints.py`)

- **Packet-Outcome Reward:**
  $$r_t = w_C S_C + w_R S_R + w_B G_B - w_L L - w_H H - w_U U$$
  with $w_C = 4.0, w_R = 3.0, w_B = 1.0, w_L = 2.0, w_H = 0.1, w_U = 0.05$, where $S_C, S_R$ are unique destination on-time deliveries normalized by reference packet counts (`50`, `20`), $G_B$ is unique destination Bulk payload bytes (UDP + TCP) normalized by `250,000 B`, $L$ is dropped + $0.5\times$ expired packets normalized by `50`, $H$ is fraction of changed next-hops, and $U$ is mean queue occupancy ratio.
- **Additive CMDP Cost Residuals:**
  For class $k \in \{C, R\}$, let $v_t^{(k)} = \Delta\text{late} + \Delta\text{deadline\_dropped} + \Delta\text{deadline\_expired}$ and $n_t^{(k)} = \Delta\text{on\_time} + v_t^{(k)}$. The per-step cost residual is:
  $$c_t^{(k)} = \frac{v_t^{(k)} - \epsilon_k n_t^{(k)}}{N_{\text{ref}}^{(k)}}$$
  with $\epsilon_C = 0.05$ (`75 ms` target), $\epsilon_R = 0.05$ (`100 ms` target), plus Bulk active-flow shortfall $c_t^{(B)}$ (exempting completed TCP).

### 2.3 PPO-Lagrangian Optimization (`ppo_lagrangian.py`, `rollout_buffer.py`)

- **Per-Episode/Worker GAE:** Computed strictly within `(worker_id, episode_id)` segments with variable-$\Delta t$ discounting $\gamma_t = \gamma_{\text{ref}}^{\Delta t / \Delta t_{\text{ref}}}$, zero bootstrap on `terminated=True`, and `next_value` bootstrap on `truncated=True` or rollout boundary.
- **Effective Advantage:** Combined **before** normalization:
  $$\hat{A}_t^{\text{eff}} = \hat{A}_t^{\text{primal}} - \mu_C \hat{A}_t^{(C)} - \mu_R \hat{A}_t^{(R)} - \mu_B \hat{A}_t^{(B)}$$
- **Dual Update:** Aggregate over the rollout (skipped if $\sum n_t^{(k)} = 0$):
  $$\mu_k \leftarrow \text{clip}\!\left(\mu_k + \eta_\mu \left(\frac{\sum v_t^{(k)}}{\sum n_t^{(k)}} - \epsilon_k\right),\; 0,\; \mu_{\text{cap}}\right)$$
- **Exact Latent Log-Prob:** Stores latent $z_t$ and evaluates $\log \pi_\theta(z_t \mid s_t)$ on the unbounded Gaussian, ensuring exact PPO ratio $= 1.0$ before updates and finite gradients everywhere.
- **Final Hyperparameters (`configs/nscrpo_compact_final.yaml`):**
  `actor_lr=1e-4`, `critic_lr=3e-4`, `dual_lr=0.02`, `gamma=0.99` (per `50 ms`), `gae_lambda=0.95`, `clip_eps=0.15`, `ppo_epochs=4`, `minibatch_size=128`, `rollout_steps=512`, `entropy_coef=0.005`, `target_kl=0.015` (early stop at `1.5 * target_kl`), `init_mu=0.1`, `mu_cap=10.0`, `patience=15`.

---

## 3. Complete Training Pipeline & Checkpoint Selection

1. **Leakage-Free Scenario Splits (`experiments/generate_scenarios.py`):**
   - `scenarios/v2_splits/manifest.json` (`train=10, val=5, test=5`) uses disjoint orbital start offsets (`[0, 40) s` train, `[100, 140) s` val, `[200, 240) s` test) and disjoint seed ranges (`1000+`, `5000+`, `9000+`), verified by SHA-256 hash uniqueness.
   - Covers 5 workload families (`low_feasible`, `nominal`, `burst`, `handover`, `overload`) under `75 ms` Control, `100 ms` Realtime, and `hybrid_edf_drr`.
2. **Parallel Rollout Collection (`VectorRoutingEnv`):**
   - Precompiles `leo-ns3` once, then runs isolated worker subprocesses (`worker_0`, `worker_1`, ...).
3. **Validation & Best Model Selection (`experiments/train_rl.py`):**
   - Every `eval_every_updates=2` (`1,024` transitions), freezes weights (`model.eval()`, `deterministic=True`) and evaluates on `val` scenarios.
   - Saves numbered checkpoints (`checkpoints/step_XXXXXX.pt` + manifest), `last_model.pt`, `resume_state.pt` (model, optimizer, duals, counters, Python/NumPy/Torch RNG states), `best_feasible.pt`, and `best_pareto.pt`.
   - **Pareto Selection Criterion:**
     $$S_{\text{pareto}} = 0.40 \cdot \text{Ctrl}_{75\text{ms}} + 0.40 \cdot \text{RT}_{100\text{ms}} + 0.10 \cdot \min\!\left(\frac{\text{Bulk}_{\text{kbps}}}{5500}, 1.5\right) + 0.10 \cdot \text{PDR} - 0.50 \cdot \mathbb{I}[\text{Ctrl}_{75\text{ms}} < 0.85 \lor \text{RT}_{100\text{ms}} < 0.85]$$
   - **Deployment Rule:** Always deploy `best_pareto.pt` (or `best_feasible.pt`), not necessarily `last_model.pt` at 50,000 transitions. Keep `test` split untouched until final evaluation.

---

## 4. Evaluation Methodology (`experiments/evaluate_rl.py`)

- **Packet Delivery Ratio (PDR):** $\text{delivered} / \text{generated}$.
- **Control On-Time @ 75 ms / Realtime On-Time @ 100 ms:** $\text{on\_time} / \text{generated}$ (lower bound) and $\text{on\_time} / \text{resolved}$ (where $\text{resolved} = \text{on\_time} + \text{late} + \text{dropped} + \text{overdue}$; unresolved not-due packets at horizon are censored).
- **Mean & Percentile Latency (P50, P95, P99):** Computed over delivered UDP packets (must be read alongside PDR/drops).
- **Bulk Destination Goodput:** $(\text{delivered\_payload\_bytes} \times 8) / T_{\text{horizon}}$ in kbps.
- **Route Churn:** Total per-flow complete-path changes across control snapshots (excluding initial install).
- **Starvation & Fairness:** Max backlogged Bulk service gap (`< 250 ms` target) and Jain's fairness index $(\sum x_i)^2 / (n \sum x_i^2)$ over active-window Bulk goodput.
- **Training Stability:** Mean step reward, `approx_kl`, `clip_frac`, `entropy`, `grad_norm`, $\mu_C$, $\mu_R$, and `val_pareto_score`.

---

## 5. Model Performance (Measured Pilot Results)

### 5.1 Matched Evaluation on `scenarios/phase5/normal.json` (`75 ms` Control, `100 ms` RT, `hybrid_edf_drr`, seed 7)

| Policy | Ctrl @ 75 ms | Ctrl PDR | Ctrl Mean (ms) | RT @ 100 ms | Bulk (kbps) | Bulk Max Gap | Delivered | Dropped | Churn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `propagation` | 98.57% | 99.80% | 58.94 | 1.71% | 3072.0 | 25.8 ms | 4169 | 2056 | 4 |
| `predictive` | 98.72% | 100.00% | 58.72 | **95.95%** | **5612.2** | 25.8 ms | **5814** | **411** | 303 |
| `simpler_rl` (legacy) | 98.57% | 99.85% | 58.38 | 92.22% | 5086.1 | 25.8 ms | 5537 | 688 | 331 |
| `compact_final_1024` (pilot) | **100.00%** | **100.00%** | **58.65** | 92.75% | 5184.0 | 25.8 ms | 5591 | 634 | 353 |

- **Checkpoint:** `runs/v2_pilot/compact_final_seed42/best_pareto.pt` (SHA-256 `9c39fdb556a62c334732d73ef3d402756b77d733c1e959551af80147b84d6932`).
- **Scheduler vs RL Attribution:** Switching from `drr_4_2_1` to `hybrid_edf_drr` + `75 ms` deadline accounts for the jump from `0.72% -> 98.6%` Control and `~76% -> 92.7–96.0%` Realtime across heuristics. The `1,024`-step `compact_final` pilot already reaches **`100.00%` Control on-time** and **`100.00%` Control PDR** (`+1.28%` over `predictive`, `+1.43%` over `simpler_rl`), while **full-scale 50,000-transition training is pending** to optimize RT (`92.75% -> 95%+`) and Bulk (`5184 -> 5300+ kbps`).
- **Historical Legacy Baseline (`50 ms` Control, `drr_4_2_1`):** Preserved in `runs/v2_baseline/normal/` (`legacy_ns_crpo`: Ctrl `0.4%`, RT `60.6%`, Bulk `5794.6 kbps`; `compact_seed42_backup`: Ctrl `0.72%`, RT `76.87%`, Bulk `5314.56 kbps`).

---

## 6. Execution Guide (PowerShell Copy-Paste Commands)

### 6.1 Hardware & Worker Recommendation
- **Your Hardware:** Intel Core i5 11th Gen, 8 GB RAM, CPU-only (`qos-leo-routing-dev` image).
- **Recommended Settings:** `--workers 2` and `--device cpu`. Each ns-3 worker runs a 200-satellite simulation (~200–400 MB RAM + Skyfield/Torch overhead); `2` workers safely stay within 8 GB RAM while doubling throughput (~25–30 s per 100-step rollout batch). Avoid `--workers 4` on 8 GB RAM to prevent Docker OOM/swapping.

### 6.2 Step-by-Step Training Commands (PowerShell)

1. **Train Compact NS-CRPO v2 to 5,000 transitions (fresh start):**
```powershell
docker run --rm -e PYTHONPATH=/workspace -v "${PWD}:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.train_rl --config configs/nscrpo_compact_final.yaml --scenario-manifest scenarios/v2_splits/manifest.json --seed 42 --total-steps 5000 --workers 2 --device cpu --output-dir runs/v2_final/compact_seed42
```

2. **Continue Compact training to 10,000 transitions (resumable):**
```powershell
docker run --rm -e PYTHONPATH=/workspace -v "${PWD}:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.train_rl --config configs/nscrpo_compact_final.yaml --scenario-manifest scenarios/v2_splits/manifest.json --seed 42 --total-steps 10000 --workers 2 --device cpu --output-dir runs/v2_final/compact_seed42 --resume
```

3. **Continue Compact training to 50,000 transitions (resumable):**
```powershell
docker run --rm -e PYTHONPATH=/workspace -v "${PWD}:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.train_rl --config configs/nscrpo_compact_final.yaml --scenario-manifest scenarios/v2_splits/manifest.json --seed 42 --total-steps 50000 --workers 2 --device cpu --output-dir runs/v2_final/compact_seed42 --resume
```
*(If interrupted at any point, re-run the exact same command with `--resume` to continue from `resume_state.pt`.)*

4. **Train GNN NS-CRPO v2 (50,000 transitions, resumable):**
```powershell
docker run --rm -e PYTHONPATH=/workspace -v "${PWD}:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.train_rl --config configs/nscrpo_gnn_final.yaml --scenario-manifest scenarios/v2_splits/manifest.json --seed 42 --total-steps 50000 --workers 2 --device cpu --output-dir runs/v2_final/gnn_seed42
```

5. **Train Genuine Linear Q-Learning Baseline (500 episodes = 50,000 transitions):**
```powershell
docker run --rm -e PYTHONPATH=/workspace -v "${PWD}:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.train_linear_q --scenario scenarios/phase5/normal.json --episodes 500 --seed 42 --output-dir runs/v2_final/linear_q_seed42
```

### 6.3 Monitoring & Troubleshooting
- **Monitor:** Watch `[TrainRL]` stdout for `val_ctrl`, `val_rt`, `pareto`, `approx_kl`, `mu_C`, `mu_R`, or inspect `runs/v2_final/compact_seed42/train_history.json`.
- **Deterioration Signs:** `approx_kl > 0.03` repeatedly, `val_rt` dropping below `85%`, or `mu_R` saturating at `10.0`. Because `best_pareto.pt` is preserved automatically, any late-training degradation does not overwrite your best validated model.

### 6.4 Final Held-Out Evaluation & Deployment
1. **Evaluate all policies on the untouched `test` split (generates `eval_summary.json` & `eval_raw.csv` with 95% bootstrap CIs):**
```powershell
docker run --rm -e PYTHONPATH=/workspace -v "${PWD}:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.evaluate_rl --policies propagation congestion qos_current predictive simpler_rl linear_q:runs/v2_final/linear_q_seed42/linear_q.json ns_crpo:runs/v2_final/compact_seed42/best_pareto.pt ns_crpo:runs/v2_final/gnn_seed42/best_pareto.pt --manifest scenarios/v2_splits/manifest.json --split test --output runs/v2_final/test_eval
```
2. **Deploy the best validated checkpoint in a single simulation:**
```powershell
docker run --rm -e PYTHONPATH=/workspace -v "${PWD}:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.compare_all --scenario scenarios/phase5/normal.json --checkpoint runs/v2_final/compact_seed42/best_pareto.pt --output runs/v2_final/deploy_check
```
