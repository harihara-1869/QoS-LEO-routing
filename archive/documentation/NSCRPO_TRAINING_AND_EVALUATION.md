# NS-CRPO Training and Evaluation: V1-V5 Experiments

For the current checkpoint selection, benchmark and deployment procedure, see the [final evaluation guide](docs/research/FINAL_EVALUATION.md).

**Historical V1 method and experiment log; Section 8 is the latest authoritative status.**  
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
2. **Genuine `LinearQPolicy` (`linear_q` in `packet_backend/learning/linear_q.py`):**
   - Semi-gradient TD(0) linear Q-learning over **7 calibrated valid routing presets** (`LINEAR_Q_PRESETS`, each a $3 \times 6$ factor matrix).
   - State-action value: $Q_\theta(s, a) = \theta_a^\top [s, 1]$ where $s \in \mathbb{R}^{32}$ is the causal compact graph state (`GraphFeatureBuilder`).
   - Trains with $\epsilon$-greedy exploration ($\epsilon: 0.30 \to 0.05$) and TD target $y = r + \gamma (1 - \text{terminated}) \max_{a'} Q_\theta(s', a')$; evaluates deterministically via $\arg\max_a Q_\theta(s, a)$.
4. **Stage A — `CorrectedMLPActorCritic` (`ns_crpo_corrected_mlp` in `graph_models.py`):**
   - Preserves the legacy $16,100$-dim flat observation (`GraphObservationEncoder`) and $388 \times 3$ edge-potential action space (`NeuroSymbolicTreeDecoder`), but replaces the broken clipped-Normal log-prob with `LatentTanhGaussian`, fixes $(c, \text{src}, \text{dst})$ hysteresis, and removes `features.detach()` so critic gradients flow through the shared backbone.
5. **Stage B — `CompactActorCritic` (`ns_crpo_compact` in `graph_models.py`, V1 model):**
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

## 5. Historical V1-era Model Performance (different earlier evaluation)

These results belong to the earlier `phase5/normal.json` experiment and do not establish the current model's
standing. Use Section 8 and the matched five-scenario validation report for current comparisons. There is
no currently accepted final trained model.

### 5.1 Matched Evaluation on `scenarios/phase5/normal.json` (`75 ms` Control, `100 ms` RT, `hybrid_edf_drr`, seed 7)

| Policy | Ctrl @ 75 ms | Ctrl PDR | Ctrl Mean (ms) | RT @ 100 ms | Bulk (kbps) | Bulk Max Gap | Delivered | Dropped | Churn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `propagation` | 98.57% | 99.80% | 58.94 | 1.71% | 3072.0 | 25.8 ms | 4169 | 2056 | 4 |
| `predictive` | 98.72% | 100.00% | 58.72 | **95.95%** | **5612.2** | 25.8 ms | **5814** | **411** | 303 |
| `compact_final_1024` (pilot) | **100.00%** | **100.00%** | **58.65** | 92.75% | 5184.0 | 25.8 ms | 5591 | 634 | 353 |

- **Checkpoint:** `runs/v2_pilot/compact_final_seed42/best_pareto.pt` (SHA-256 `9c39fdb556a62c334732d73ef3d402756b77d733c1e959551af80147b84d6932`).
- **Historical Legacy Baseline (`50 ms` Control, `drr_4_2_1`):** Preserved in `runs/v2_baseline/normal/` (`legacy_ns_crpo`: Ctrl `0.4%`, RT `60.6%`, Bulk `5794.6 kbps`; `compact_seed42_backup`: Ctrl `0.72%`, RT `76.87%`, Bulk `5314.56 kbps`).

---

## 6. Historical V1 Execution Guide (PowerShell Copy-Paste Commands)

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

5. **Train Genuine Linear Q-Learning Baseline (500 episodes = 50,000 transitions):**
```powershell
docker run --rm -e PYTHONPATH=/workspace -v "${PWD}:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.train_linear_q --scenario scenarios/phase5/normal.json --episodes 500 --seed 42 --output-dir runs/v2_final/linear_q_seed42
```

### 6.3 Monitoring & Troubleshooting
- **Monitor:** Watch `[TrainRL]` stdout for `val_ctrl`, `val_rt`, `pareto`, `approx_kl`, `mu_C`, `mu_R`, or inspect `runs/v2_final/compact_seed42/train_history.json`.
- **Deterioration Signs:** `approx_kl > 0.03` repeatedly, `val_rt` dropping below `85%`, or `mu_R` saturating at `10.0`. Because `best_pareto.pt` is preserved automatically, any late-training degradation does not overwrite your best validated model.

### 6.4 Historical Held-Out Evaluation & Deployment (test split has since been inspected)
1. **Evaluate all policies on the untouched `test` split (generates `eval_summary.json` & `eval_raw.csv` with 95% bootstrap CIs):**
```powershell
  python -m experiments.evaluate_rl --split test --output runs/final_evaluation
```
2. **Deploy the best validated checkpoint in a single simulation:**
```powershell
python -m experiments.run --scenario scenarios/phase5/normal.json --policy ns_crpo --output runs/deploy_check
```

---

## 7. Compact NS-CRPO V2 Ground-Access Pilot (Completed, Underperforming)

V1 source, checkpoints, and evaluation artifacts remain the historical reference. V2 uses a separate
`compact_access_v2` model identifier and a new output directory. The completed Linear Q checkpoint and
implementation are unchanged. The untrained Compact initialization policy is excluded from the main
comparative table; its V1 initialization ablation remains separately saved at
`runs/scenario_policy_comparison_20261205/scenario_comparison_initialization_ablation.json`.

### 7.1 Changes and limitations

- **State and model:** the V1 32-value causal compact summary is retained and extended to 51 values. The
  19 added values are six class-specific uplink/downlink ground queue-delay ratios, three class ground
  queue backlogs, three residual-capacity ratios, three competing-class demand ratios, and minimum/mean
  Control and Realtime deadline slack. The actor and four critic heads still use the existing lightweight
  `CompactActorCritic` MLP; this is not a GNN.
- **Symbolic decoder:** the experimental decoder estimates directional queue delay and residual service,
  considers class demand and deadline slack, accounts for access edges, reserves directed capacity as
  class/destination trees are selected, and rejects cyclic paths through reverse-Dijkstra loop-free trees.
  A calibrated causal QoS Current queue route is included as a candidate after the first prototype was
  found to overestimate contention. This does not alter link capacity, scheduler, deadlines, or forwarding.
- **Reward:** V2 adds exact counter-based deadline violation penalties and a normalized *predicted packet
  tardiness* term. The engine currently reports late packet counts but not each datagram's excess delay, so
  tardiness is explicitly a causal route/queue snapshot proxy, not a measured packet-level excess-delay
  value. Existing delivery, Bulk-byte reward, loss, route-churn, utilization, and per-flow Bulk minimum
  service terms remain. V1 reward defaults for the added terms remain zero.
- **Constraints and scales:** V1 fixed-reference residuals remain the default. V2 can use a per-resolved
  miss-rate residual (miss fraction minus target), avoiding a fixed packet-count scale that can shrink each
  step's cost signal relative to rewards. Control and Realtime dual learning rates and initial multipliers
  are separately configured. PPO logs reward/cost advantage standard deviations, multiplier-weighted cost
  scales, effective advantage scale, and dual deltas so the reward-to-constraint balance is inspectable.
- **Why the earlier 20k run moved little:** the training history did not report the raw reward-versus-cost
  GAE scales, preventing retrospective numeric attribution. The implemented audit shows the relevant
  failure modes: fixed-reference costs are divided by 50 Control or 20 Realtime packets per step while
  reward also contains similarly normalized positive terms; one shared small dual learning rate and the
  same initial multiplier can leave constraint pressure weak or class-imbalanced; and then the combined
  reward/cost advantage is normalized to unit variance, obscuring the raw scales. V2 exposes these scales
  and uses per-resolved residuals with independent Control/Realtime dual tuning. The new pilot diagnostics
  will determine whether this was the dominant cause; this is a targeted hypothesis, not a claimed
  retrospective proof.

### 7.2 No-training symbolic benchmark gate

`experiments/benchmark_ground_access_v2.py` ran the decoder on all ten training and five validation
scenarios. Baseline comparisons use identity-matched existing packet results. No held-out test scenario was
read or used. Full per-scenario metrics and generated/delivered/drop counts are in
`runs/compact_access_v2/decoder_benchmark/benchmark_report.md` and the sibling scenario JSON files.

| Split/family | Ground-access V2 C / RT | QoS Current C / RT | Predictive C / RT |
|---|---:|---:|---:|
| Train burst (2 cases) | 71.83% / 56.81% | 71.58% / 54.96% | 67.24% / 56.97% |
| Validation burst (1 case) | 67.31% / 56.77% | 67.31% / 62.82% | 65.38% / 54.42% |
| Train overload (2 cases) | 100.00% / 22.51% | 100.00% / 30.18% | 100.00% / 33.34% |
| Validation overload (1 case) | 100.00% / 20.20% | 100.00% / 33.00% | 100.00% / 32.80% |

The corrected decoder is competitive on burst Control compliance and exceeds the references on the single
validation burst Realtime result only versus Predictive, not QoS Current. **It does not pass the overload
Realtime gate:** on validation overload it achieved 20.20% versus 33.00% QoS Current and 32.80% Predictive.
It also had lower PDR (72.00% versus 72.42% and 73.29%) and Bulk goodput (5,228 versus 5,539 and
5,794 kbps); mean/P95 latency were 124.9/252.2 ms versus 123.5/280.2 and 126.4/279.4 ms. Thus the
decoder is not a general improvement and the pilot remains experimental; do not interpret its config as
evidence the target has been reached.

The initial overload diagnostic run, before adding the calibrated QoS Current candidate, recorded 1,201
delivered Realtime packets with mean latency 105.33 ms, P95 114.06 ms, and 9.96 hops. At most observation
ticks, its estimated aggregate path delay exceeded 100 ms (76/79 Realtime flow observations predicted a
violation). It exposed queue model miscalibration and detour decisions, so the QoS Current candidate was
added; the final benchmark results above still show overload underperformance. Per-link queue delay,
propagation, scheduler contention, and route selection cannot be uniquely apportioned to each late packet
from the current engine trace; queue counters are directional/class aggregated, not per packet.

### 7.3 Pilot setup and evaluation split

The pilot config is `configs/nscrpo_compact_access_v2_pilot.yaml`: 5,000 transitions, two workers, the
existing hybrid EDF-DRR scheduler and deadlines, five validation episodes per evaluation point across all
five scenarios, per-scenario C/RT compliance, class counts, PDR, Bulk goodput, mean/P95 latency, and route
churn. Checkpoints, resume state, per-update PPO diagnostics, and validation history go under a fresh
`runs/v2_pilot/compact_access_v2_seed42/` directory. The run completed, but its selected policy did not
improve on QoS Current and is not an accepted final model.

The existing V1 test split has already been inspected and is not an untouched confirmation set. V2 tuning
and the decoder benchmark use train/validation only. A five-case new-seed confirmation manifest is reserved
at `scenarios/v2_final_confirmation/manifest.json`; keep it unused until V2 tuning and pilot-based selection
are complete. Its new seeds are for final confirmation, not hyperparameter selection.

### 7.4 PowerShell command for the 5,000-transition pilot

Run from the repository root. This uses the existing project container image and a new output directory:

```powershell
Set-Location C:\Users\soura\Desktop\QoS-LEO-routing
docker run --rm -e PYTHONPATH=/workspace -v "${PWD}:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.train_rl --config configs/nscrpo_compact_access_v2_pilot.yaml --scenario-manifest scenarios/v2_splits/manifest.json --seed 42 --total-steps 5000 --workers 2 --eval-every 5 --eval-episodes 5 --device cpu --output-dir runs/v2_pilot/compact_access_v2_seed42
```

To resume an interrupted run, append `--resume` to the same command. The V2 guard requires a
`resume_state.pt` in that output directory and rejects a fresh run over nonempty V2 output. No V1
checkpoint path is used.


## 8. Finalization Experiments and Current Status (2026-12-06)

This section supersedes earlier recommendations to use the V1 compact model as the primary learner or the V2 ground-access decoder as an improved policy. The requested finalization experiment was attempted with three lightweight expert-selection RL pilots after V2's symbolic overload result failed its benchmark gate. None produced a learned policy that improves on its initialization; **there is currently no accepted high-performance final NS-CRPO model**. Do not describe the pilot checkpoints as a successful RL contribution.

### 8.1 Implemented candidates

- **V2 ground-access symbolic decoder:** retains causal queue, residual service, demand and deadline-slack scoring, shares capacity estimates between class trees and uses reverse-Dijkstra trees for loop-free forwarding. The validation overload Realtime compliance is 20.20%, versus QoS Current 33.00% and Predictive 32.80%; this candidate failed the gate.
- **V3 continuous expert selector:** 51-value causal compact state and 3 bounded actions selecting among seven existing routing experts for Control, Realtime and Bulk. The lightweight shared MLP remained in place. Pilot: 5,000 transitions, seed 42.
- **V4 categorical expert selector:** exact 7-way categorical PPO distributions for each of the three classes, with categorical log probability and entropy. It was initialized with 90% probability on QoS Current. Pilot: 5,000 transitions, seed 42.
- **V5 tuned categorical selector:** same action and state design, initialized with 60% QoS Current probability; actor learning rate 0.0005; Realtime dual learning rate 0.50; initial Realtime multiplier 1.5; deadline violation penalty 2.0. Pilot: 5,000 transitions, seed 43.

All policies choose one of the existing causal routing experts per class, then pass the composed trees through route validation. No GNN is used by V2?V5. The simulator topology, capacities, traffic, deadlines, scheduler and split definitions remain fixed. Initialization ablations stay outside the main policy comparison.

### 8.2 Results and learning diagnosis

The matched report at `runs/nscrpo_finalization/matched_validation_comparison.md` compares eight conventional/V1 policies, the V2 symbolic decoder and V3–V5 over the five fixed validation scenario seeds. The V3, V4 and V5 checkpoints exactly match QoS Current in every scenario. Frozen replay logs show that each selects QoS Current for all three classes at every validation decision. Their pooled validation metrics are therefore QoS Current's: 91.75% Control on-time, 71.18% Realtime on-time, 86.40% UDP PDR and **4,826.50 kbps** mean Bulk goodput. V5's optimization moved further than V3/V4 (approximate KL around 0.002–0.006 and rising Realtime multiplier), but deterministic action selection still did not leave the initialized expert. This is no measurable improvement attributable to learned decisions.

On validation burst (`val_002`), QoS Current/V3–V5 reach 67.31% Control and 62.82% Realtime; the V2 decoder reaches 67.31%/56.77%. On validation overload (`val_004`), QoS Current/V3–V5 reach 100%/33.00%; Predictive reaches 100%/32.80%; Linear Q 100%/24.00%; V1 100%/19.07%; V2 100%/20.20%. V2's lower mean latency (124.86 ms) and P95 (252.21 ms) than QoS Current (123.53/280.20 ms) do not compensate for worse deadline compliance, PDR (72.00% vs 72.42%) and corrected Bulk goodput (5,228 vs 5,539 kbps).

The expert-menu validation replay provides no policy-level opening on the hardest overload validation case: its best observed Realtime compliance among the menu policies is the QoS Current result of 33%. This is an empirical candidate-set diagnostic, not a physically achievable upper bound; it does not prove no richer policy could improve it. The prior burst feasibility analysis establishes that simultaneous 98% Control and Realtime compliance is impossible in at least one validation burst case. Ground queueing remains the dominant measured component of late Realtime latency: 65.85 ms of 134.13 ms average late-packet latency (49.1%), compared with 0.28 ms (0.21%) for ISL queueing. Existing traces do not identify per-packet scheduler waiting or route-decision counterfactuals, so the remaining delay must not be assigned to those causes without further instrumentation.

The previous 20,000-transition V1 history did not record reward-versus-cost GAE scales, preventing a numeric retrospective attribution of weak learning. The current code logs reward/cost advantage standard deviations, multiplier-weighted scales and dual deltas. In the selector pilots, the meaningful diagnostics are optimizer KL and frozen deterministic expert counts: V3/V4 remained near initialization; V5 had larger parameter movement but still selected QoS Current exclusively. Longer training of these same pilots is not justified by the observed improvement evidence. A richer action set with flow/destination-specific access assignments and validated joint capacity allocation is needed before further RL training.

### 8.3 Checkpoints, history and reproducibility

- V2 pilot: `runs/v2_pilot/compact_access_v2_seed42/`.
- V3 pilot: `runs/v3_pilot/compact_expert_selector_seed42/`.
- V4 pilot: `runs/v4_pilot/compact_categorical_experts_seed42/`.
- V5 tuned pilot: `runs/v5_pilot/categorical_tuned_seed43/`.
- Main comparison: `runs/nscrpo_finalization/matched_validation_comparison.md` and `.json`.
- Figures: `runs/nscrpo_finalization/figures/` (each generated PNG is 300 DPI; paired vector PDFs are provided).
- Evaluation generator: `python -m experiments.finalize_nscrpo_evaluation`; plot generator: `python -m experiments.plot_nscrpo_final`.
- V5 deterministic integration smoke test: run `experiments.run` with `--policy ns_crpo --checkpoint runs/v5_pilot/categorical_tuned_seed43/best_pareto.pt`; output is in that run's `deploy_smoke` directory. It successfully loads and produces loop-valid routes, while reproducing QoS Current overload behavior.

Example CPU pilot commands (these reproduce the completed experiments in new output directories; they are research pilots, not recommendations to deploy):

```powershell
docker run --rm -e PYTHONPATH=/workspace -v "${PWD}:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.train_rl --config configs/nscrpo_compact_expert_v3_pilot.yaml --scenario-manifest scenarios/v2_splits/manifest.json --seed 42 --total-steps 5000 --workers 2 --device cpu --output-dir runs/v3_pilot/compact_expert_selector_seed42

docker run --rm -e PYTHONPATH=/workspace -v "${PWD}:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.train_rl --config configs/nscrpo_compact_expert_v4_pilot.yaml --scenario-manifest scenarios/v2_splits/manifest.json --seed 42 --total-steps 5000 --workers 2 --device cpu --output-dir runs/v4_pilot/compact_categorical_experts_seed42

docker run --rm -e PYTHONPATH=/workspace -v "${PWD}:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.train_rl --config configs/nscrpo_compact_expert_v4_tuned_pilot.yaml --scenario-manifest scenarios/v2_splits/manifest.json --seed 43 --total-steps 5000 --workers 2 --device cpu --output-dir runs/v5_pilot/categorical_tuned_seed43
```

To replay V5 on validation overload through ns-3, from the repository root:

```powershell
docker run --rm -e PYTHONPATH=/workspace -v "${PWD}:/workspace" -w /workspace qos-leo-routing-dev /opt/leo-venv/bin/python -m experiments.run --scenario scenarios/v2_splits/val/val_004_overload.json --policy ns_crpo --checkpoint runs/v5_pilot/categorical_tuned_seed43/best_pareto.pt --output runs/v5_pilot/categorical_tuned_seed43/reproduced_overload
```

The previous V1 test split has already been inspected, so it is not an untouched final confirmation set. No V2–V5 tuning used it. The reserved new-seed manifest at `scenarios/v2_final_confirmation/manifest.json` has not been evaluated and remains available for a single frozen confirmation after a future candidate passes validation. No multiple training seeds were available for V3/V4; the tuned V5 run has one seed, so all trained-candidate claims are single-seed and descriptive.

## 9. Direct network-control research (V7)

V7 replaces policy/expert selection with a compact actor that emits direct network-control decisions. The implementation has no GNN. Its 51-value state retains the lightweight MLP and adds causal uplink/downlink queue delay, per-class backlog and residual capacity, class competition, and deadline slack. The 9 continuous actions are three class-specific ground-access congestion prices, three class-specific path-0 traffic shares, and three class-specific scheduler urgency/service weights. The routing layer builds destination trees from observed class queues, measured offered load, residual link capacity and competing arrivals; an alternate loop-free tree is built around a congested primary edge, and ns-3 selects a path per datagram using a deterministic weighted accumulator. The engine exposes the scheduler weights at each controller tick and applies weighted deadline-slack EDF to Control/Realtime heads, with the existing Bulk service guard.

The mechanism-only test showed a real but scenario-specific overload opportunity. On `train_009_overload`, splitting Realtime 50/50 raised its on-time rate from 30.60% to 49.20%; Control changed from 100.00% to 98.91%, PDR from 71.14% to 69.15%, and Bulk goodput from 5,256.96 to 5,210.88 kbps. On `val_004_overload`, Realtime changed from 33.00% to 50.07%, Control from 100.00% to 98.94%, PDR from 72.42% to 70.26%, and Bulk goodput from 5,539.20 to 5,400.96 kbps. The same fixed split degraded burst scenarios, so deployment must be state-conditioned. The tested weighted-slack scheduler alone did not pass the mechanism gate: an 8:1:1 weight setting on validation overload reduced Control to 68.44% and PDR to 64.20%, despite 48.27% Realtime compliance. The optimistic fractional access-cut relaxation in `runs/symbolic_v2/physical_bounds.json` gives the validation burst an individual upper bound of 100% Control and 99.55% Realtime but only a 77.54% joint common-rate upper bound; the overload cut upper bounds both individually at 100%. This is an optimistic physical relaxation, not a learned-policy ceiling. The measured split runs establish headroom and a tradeoff; they do not establish RL superiority.

The initial 6-action PPO calibration run (`runs/v7_direct_control_ppo_seed47`) is preserved for diagnostic analysis and is not an accepted candidate. Its first update showed reward-advantage standard deviation 25.73 against only 0.26 multiplier-weighted Realtime cost advantage, and later updates remained strongly reward-dominated. The initial 9-action run with a 2% Realtime miss target (`runs/v7_direct_access_ppo_seed48`) was stopped at 800 transitions after its miss-rate diagnostics showed that this target was below the measured feasible region. The seed-49 run was stopped at 2,000 transitions after the Compact state encoder was found to double-count UDP payload bytes in its delivered-rate feature. The seed-50 run was stopped at 3,400 transitions after review found the Realtime slack feature using Control queue delay. Both are diagnostic only. The corrected matched validation QoS Current aggregate misses 20.0% of resolved Realtime packets, so the full seed-51 training uses 20% Realtime and 2% Control resolved-miss targets. The PPO trainer has an opt-in, V7-only per-component GAE normalization option; defaults preserve V1–V6 behavior. The seed-51 run normalizes reward and each cost advantage before applying their independently configured dual multipliers, records raw and policy-scale advantage diagnostics, and saves periodic checkpoints. UDP Bulk reward, constraint, and Compact-state counters use the UDP payload byte counter once; TCP Bulk uses the stream counter. The legacy generic receive-byte counter is never added to UDP bytes.

All V7 training and tuning uses `scenarios/v2_splits/train/` and the five fixed validation scenarios only. **The current manifest's Control deadline is 75 ms (`deadline_s: 0.075`), while Realtime is 100 ms.** This conflicts with the 50 ms Control deadline stated in the V7 objective. The workload files were not edited, and the comparison will be reported at their existing 75 ms configuration; 50 ms results cannot be claimed from this run. The old V1 test split was historically inspected and is not used for V7 selection. `scenarios/v2_final_confirmation/manifest.json` remains untouched.

The corrected matched validation report at `runs/nscrpo_finalization/matched_validation_comparison.md` is the source for baseline comparison. It recalculates UDP Bulk goodput from payload bytes and records that historical PPO rewards, Compact-state delivery-rate features, and selection scores that consumed both UDP and generic receive counters were contaminated. Original weights/checkpoints and old raw results are retained. Frozen V1–V6 inference adapters explicitly retain their legacy state feature for compatibility; all new training and V7 inference use unique UDP payload bytes. The correction applies to new rewards, new states, and current comparison metrics, not retroactively to model parameters.

V7 checkpoint and evaluation status, including per-scenario class counts, route churn, latency, scheduler ablations and generated figures, is recorded with the run artifacts under `runs/v7_direct_access_ppo_seed51/`. The reserved confirmation split must only be opened once a frozen checkpoint is selected.

### 8.4 Direct-control PPO result and action redesign

The first direct-control training run is preserved at `runs/v7_direct_access_ppo_seed51/`. It trained 5,000 transitions, then selected among five snapshots using only the five validation scenarios. Step 4,000 was selected (Control 82.09%, Realtime 67.75%, PDR 80.43%, macro Bulk goodput 4,461 kbps). It is not a successful model: matched QoS Current is 91.75% / 71.18% / 86.40% / 4,826.5 kbps. Its overload row is 76.31% Control and 36.27% Realtime, versus 100% / 33.00% for QoS Current; burst is 62.15% / 52.97%, versus 67.31% / 62.82%.

The component ablation identified a correctable allocation error. The learned scheduler selected approximately 9:2:1 (Control:Realtime:Bulk) rather than the simulator's 4:2:1 baseline. In validation overload, disabling only the scheduler action while retaining the learned route and multipath actions changed compliance from 76.31% / 36.27% to 97.54% / 48.47%, with 69.24% PDR and 5,193.6 kbps Bulk. Disabling multipath instead restored Control to 96.96% but reduced Realtime to 2.93%. Thus route splitting has measurable Realtime headroom, while the unconstrained scheduler action incorrectly starved Control/Realtime allocation. Removing the access-price action barely changed pooled scores (82.09/67.75 to 82.13/66.89), so attachment-price learning did not demonstrate a separate contribution. Detailed full, `no_access_price`, `no_multipath`, and `no_dynamic_scheduler` results are under the seed-51 run directory.

The seed-52 redesign run exposed a second defect and was stopped at 3,000 transitions, with its logs/checkpoints retained. Control and Bulk shares were initialized at latent action 2, but the old decoder hard-clipped shares to 1. The actor's small Gaussian exploration therefore could not alter those two splits. The corrected mapping uses a sigmoid of each path-share logit; legacy checkpoint decoding retains its original map. New checkpoints are tagged `path_share_action_schema: sigmoid_logits_v1` alongside `scheduler_action_schema: bounded_421_residual_v1`. Tests now explicitly cover smooth, unsaturated share outputs and legacy mapping compatibility.

The next fresh run uses `runs/v7_direct_access_ppo_seed53_sigmoid_shares/`, starts Control and Bulk at share logits 1.5 (about 82% on the primary path), Realtime at 0 (50/50), and scheduler residuals at zero (4:2:1). It uses the existing training split, corrected UDP byte features, component-normalized PPO-Lagrangian objective, and periodic checkpoint/advantage/action diagnostics. Its validation results and selection will be appended after training and validation finish. No held-out confirmation scenarios have been opened.

### 8.5 Verification and interpretation

The targeted regression set completed with 17 passed and 1 skipped. Docker runtime smoke tests confirmed finite categorical log probabilities and entropy, correct checkpoint loading, deterministic per-class action decoding and loop-valid route output. V3/V5 were exercised through the real ns-3 experiment entry point. These checks verify implementation/integration only; they do not satisfy performance acceptance. V1 checkpoints and the completed Linear Q model were not overwritten. `Untrained NS-CRPO` is absent from the main table; initialization comparisons remain in `runs/scenario_policy_comparison_20261205/scenario_comparison_initialization_ablation.json`.

## 10. Realtime alternate-path Double-DQN pilot

The focused follow-up experiment controls only the Realtime alternate-path packet share, with discrete actions 0%, 25%, 50% and 75%. QoS Current remains the routing foundation; Control and Bulk routes are unchanged, route refresh remains 50 ms, action hold is 200 ms, and the original `hybrid_edf_drr` scheduler receives no update commands. The compact MLP is candidate-path-aware (73 inputs, 64/64 hidden units, four Q values); it uses causal queue/load/capacity/slack and packet outcome features. Training uses actual ns-3 interactions, balanced episodes over all ten train scenarios, replay, a target network and persisted RNG/replay/optimizer state.

The first attempt found an n-step replay defect: non-overlapping 3-step returns discarded two of every three actions. That attempt was interrupted and preserved; corrected overlapping returns now retain one transition per decision. The corrected 500-decision pilot has 500 replay entries and 371 gradient updates. The best checkpoint is `runs/realtime_split_dqn_v2/stage_0500_corrected/checkpoint_step_000500.pt`. Its five-scenario validation has 92.10% pooled Control on time, 74.54% Realtime on time, 85.73% PDR and 4,818.82 kbps macro Bulk goodput. QoS Current parity at initialization is 91.75% / 71.18% / 86.40% / 4,826.50 kbps. Overload Realtime compliance increases from 33.00% to 48.73%, but the burst row falls from 62.82% to 59.69%, and PDR decreases.

The original V2 run continued beyond 1,000 decisions. The 1,000-step validation (74.30% pooled Realtime) was not treated as convergence evidence. A temporal-feature continuation then ran through 1,500, 2,500, 3,500 and 5,000 decisions using the ten training scenarios, with five-scenario validation at each gate. Step 1,500 achieved the continuation high of 75.40% pooled / 81.11% macro-scenario Realtime, 91.79% Control, 85.73% PDR and 4,830.72 kbps macro Bulk. At 2,500 and 3,500 results were identical to reported precision; at 5,000 Realtime fell to 74.56% while PDR/Bulk edged upward to 85.76% / 4,837.25 kbps. Burst peaked at 61.70% and overload at 49.80%, still below fixed 50% split overload performance of 50.07%. The protected `runs/realtime_split_dqn_v2/best_model_so_far_500/` snapshot remains the designated best-so-far artifact from the original V2 comparison; it was not overwritten or promoted to final acceptance. Step 1,500 is a separate trade-off candidate, not a dominating replacement.

The all-five validation fixed-ratio sweep and same-seed comparisons show some adaptive scenario selection (the 5,000-step model used about 25% in low/nominal, 42% in burst, 35% in handover and 47% in overload), but burst over-splitting persists. The pooled Realtime gain over QoS Current is accompanied by lower PDR and Control; broad superiority is not established. The training recipe reached 4,871 gradient updates and filled the 4,000-entry replay, but validation plateaued between 2,500 and 3,500. The planned 5,000-decision horizon is complete; more training with unchanged settings is not justified by the measured trend. This does not constitute final model acceptance.

All continuation runs retained the `hybrid_edf_drr` scheduler without update commands and used no test/confirmation scenarios. A new untouched confirmation set is still needed because V1 previously used the former test data. Per-scenario outcomes, class counts, aggregate comparison, temporal features, fixed sweeps, diagnostics and artifact links are in `runs/realtime_split_dqn_v2/FINAL_REPORT.md`. The confirmation manifest at `scenarios/v2_final_confirmation/manifest.json` was not evaluated.


## 11. Direct Realtime-split Double-DQN V2.2 extension

The targeted V2.2 experiment retained Double DQN and the genuine ns-3 action/replay/target-network pipeline. A controlled training-scenario sweep demonstrated that a 40% Realtime alternate-path share improved overload on-time compliance from 29.75% to 58.71% on train_004 and from 30.60% to 58.53% on train_009; the tested 50% action achieved 49.30% and 49.20%. Fixed 40% did not improve burst compliance and slightly reduced ten-scenario macro PDR and Bulk goodput, so it was added as one action choice for a state-conditioned policy rather than adopted as a universal split.

The five-action set is 0%, 25%, 40%, 50%, and 75%. The temporal 80-feature state and 80-64-64 MLP were retained; only the Q output head expanded to five values. Initialization interpolated the new 40% head between the old 25% and 50% heads. All 1,500 replay transitions were preserved, action indexes remapped by share, and replay rewards relabelled with a +0.20 Realtime delivered/generated PDR term. The optimizer state reset only for the changed output-head shape. Checkpoint migration was checked against ordered action-history logs; the initialized model exactly reproduced the protected step-1,500 validation outcomes.

Per-flow splitting was screened by all six nontrivial 0/50% assignments across the three Realtime flows in both training burst workloads. No assignment gave a better joint on-time/PDR result than QoS Current. Overload scenarios contain one Realtime flow each. A second path-candidate mode diverting around the highest-pressure primary edge underperformed the existing ground-access detour. These action dimensions were therefore deferred. No independent Control/Bulk route action had measured benefit.

The trained step-2,000 model selected the learned 40% action in overload and generally selected 25% in other validation scenarios. Five-scenario validation achieved 77.94% pooled and 82.46% macro Realtime on-time, 59.27% overload, 59.01% burst, 91.79% pooled Control, 85.86% overall PDR, 87.16% Realtime PDR and 4,793.47 kbps macro Bulk. Step 2,250 and 2,500 validation matched those results. One bounded 500-decision continuation to step 3,000 then decayed exploration to 0.08; all five validation rows remained identical. It did not improve the Pareto frontier, so the unchanged recipe stopped at 3,000. Step 2,000 remains the protected Pareto candidate, not final acceptance. Protected step-500 and step-1,500 packages remain intact.

The step-3,000 validation originally reported only four action-count/Q-value columns even though its checkpoint had five outputs. This was a diagnostics truncation in `experiments/evaluate_realtime_split_dqn.py`, not a policy/action-selection defect. The evaluator now reports the full checkpoint action dimension, and the isolated audit rerun in `runs/realtime_split_dqn_v22/validation_step_3000_audit/` confirms that validation selected only 25% in low, nominal, burst and handover, and selected 25%/40% in overload; 50% and 75% were never selected. The five-scenario aggregate and class counts match the prior step-3,000 evaluation. The protected 500-, 1,500- and 2,000-decision candidate packages were not overwritten. No confirmation scenarios were evaluated.

All five validation scenarios were used only for selection; the confirmation split remains unopened. The old V1 test data was historically inspected, so final selection requires a new untouched confirmation set. Full implementation details, all scenario metrics, fixed-ratio comparisons, existing-policy comparisons and artifacts are in runs/realtime_split_dqn_v22/FINAL_REPORT.md.
# Final direct-control Double-DQN candidate (2026-12)

The final trained candidate developed from the protected Realtime-splitting Double-DQN line is packaged at `runs/final_realtime_split_dqn/`. It is a genuinely trained direct-control agent: at 200 ms decision intervals, its Q-network selects a 0% or 40% alternate-path share for Realtime traffic using causal queue, traffic, deadline and recent outcome features collected from live ns-3 interactions. Topology and route-tree updates continue at 50 ms. The MLP remains compact (80-64-64 with a two-action head); Control and Bulk route decisions and the original `hybrid_edf_drr` scheduler are preserved. No scheduler update commands are sent.

The selected checkpoint is global decision 3,500, after 500 further Double-DQN decisions from the 3,000-decision initialization. It used balanced training-scenario replay, five-step returns, a target network, epsilon decay from 0.55 to 0.08, and a conservative Q-prior regularizer of 2.0 toward the training-only initialization candidate. Validation had no gradients and the confirmation split was not read until after checkpoint selection. Protected V1, V2, and V2.2 artifacts remain unchanged. The final package includes `checkpoint.pt`, model weights, complete resumable state, feature normalizer, architecture and configuration, and complete histories/diagnostics.

### Final candidate formulation

At decision time (t), the normalized 80-dimensional candidate-aware temporal observation (s_t) contains current compact access/path features and recent queue, offered-load, deadline-slack and packet-outcome trends. The action (a_t) selects a Realtime alternate-path share (r(a_t)in\{0,0.4\}), held for 0.2 seconds. Control and Bulk keep the QoS Current primary routes. The policy is (a_t=\arg\max_a Q_\theta(s_t,a)).

For unique packet outcomes measured during one action interval, the scalar reward is

\[
r_t=\frac{N_{RT,on}-.75N_{RT,late}-1.5N_{RT,drop}}{\max(N_{RT,gen},1)}
+ .6\frac{N_{RT,delivered}}{\max(N_{RT,gen},1)}
-1.25\frac{N_{C,late}+N_{C,drop}}{\max(N_{C,gen},1)}
+ .12\min\left(\frac{B_{delivered}}{\max(B_{target},50{,}000)},1.25\right)
-.15\frac{N_{B,drop}}{\max(N_{B,gen},1)}
-.20\frac{N_{all,drop}}{\max(N_{all,gen},1)}
-.05\frac{N_{RT,expired}}{\max(N_{RT,gen},1)}.
\]

The 5-step Double-DQN target is

\[
y_t=\sum_{i=0}^{4}\gamma^i r_{t+i}+\gamma^5 Q_{\bar\theta}\left(s_{t+5},\arg\max_a Q_\theta(s_{t+5},a)\right),\qquad \gamma=.98,
\]

with terminal bootstrapping masked at episode end. Training uses a replay buffer balanced by scenario, batch size 64, warmup 128, target synchronization every 100 gradient updates, Adam learning rate (10^{-4}), and a 5-step return. The Q-prior regularizer constrains initialization toward the training-only expert-initialized candidate while still updating from live transitions and rewards; it is a training stabilizer, not the inference policy. The trainer records action/Q histories, packet-outcome reward terms, epsilon, replay size, losses and complete optimizer/replay state.

## Final candidate results and confirmation limitation

On the five fixed validation scenarios the selected candidate scored 91.75% Control on-time, 79.45% pooled / 84.26% macro Realtime on-time, 86.35% overall PDR, 89.49% Realtime PDR and 4,811.14 kbps macro Bulk goodput. QoS Current's matched validation Bulk goodput was 4,826.50 kbps, so the candidate did not clear the requested Bulk-goodput bar on validation. The candidate was chosen before opening the separate confirmation set.

On the untouched five-scenario confirmation set it scored 92.41% pooled Control on-time, 67.94% pooled / 72.96% macro Realtime on-time, 78.50% pooled Realtime PDR, 88.06% macro overall PDR, and 4,780.03 kbps macro Bulk goodput. This does not establish overall superiority. In the confirmation nominal case, Realtime on-time fell to 46.74%, versus 96.80% for QoS Current. In burst, the learned policy selected the no-split behavior and matched QoS Current at 60.58%. In overload it scored 57.60%, slightly below protected V2.2 at 58.53%. The model is frozen as the best validation-selected candidate, and the confirmation data were not used for retuning or selection.

Full per-scenario/per-policy packet counts, drops, deadline results, latency, PDR, goodput and churn are in `runs/final_realtime_split_dqn/final_results/confirmation_scenario_metrics.csv` and `confirmation_policy_aggregates.csv`. The full narrative is `runs/final_realtime_split_dqn/final_results/FINAL_REPORT.md`. Figures are supplied as PNG and PDF under `runs/final_realtime_split_dqn/figures/`.

## Reproduce final evaluation and report generation

From the repository root in the project Docker environment:

```powershell
python -m experiments.final_realtime_split_confirmation --output runs/final_realtime_split_dqn/confirmation
python -m experiments.finalize_realtime_split_report
powershell -NoProfile -ExecutionPolicy Bypass -File experiments/render_final_figures.ps1
```

The confirmation runner verifies each scenario against the manifest’s canonical-JSON SHA-256 before running, resumes only missing runs, and never changes the reserved scenarios. Its output is post-selection confirmation, not tuning data. `experiments.run --policy realtime_split_dqn` loads the selected checkpoint through the normal application policy resolver.

