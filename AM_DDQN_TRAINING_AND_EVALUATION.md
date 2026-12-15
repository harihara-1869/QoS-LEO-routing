# AM-DDQN Training and Evaluation

> **Note on the merged tree:** the large raw historical outputs referenced below under `archive/` (raw confirmation runs, resumable training stages and legacy scripts) are retained on the `RL_training` branch rather than copied into `main`. The active checkpoints (`models/`), scenario splits (`scenarios/v2_splits/`) and consolidated summaries (`results/AM-DDQN/`) are included.

## 1. Research objective and scope

The full scenario-wise evaluation, pooled and macro aggregates, and plots are available in [results/AM-DDQN/RESULTS.md](results/AM-DDQN/RESULTS.md).

Low-Earth-orbit (LEO) paths change as satellites move, links appear/disappear, and ground attachments hand over. Multiple service classes share finite ground-access and inter-satellite capacity. Shortest-path policies cannot react to queueing; queue-aware policies still need to distribute delay-sensitive demand across viable paths. AM-DDQN (Adaptive Multipath Double Deep Q-Network) is the selected historical Double-DQN V2.2 model. It learns only a Realtime alternate-path share. QoS Current remains its routing foundation, Control and Bulk routing are unchanged, and the network's hybrid EDF-DRR scheduler is preserved. The contribution is the packet-level integration of learned adaptive splitting with deterministic, loop-free path generation in a dynamic LEO ns-3 model. Double DQN and multipath routing are not claimed as novel algorithms.

No new model, training run, physical network change, or new benchmark was performed during this consolidation. The confirmation results are historical and were inspected previously; selection from them is retrospective, not an independent generalization test.

## 2. Physical network and simulation

The V2 training scenarios use a 10-plane by 20-satellite Walker proxy at 550 km altitude and 53-degree inclination, with ground stations in Delhi, San Francisco, Sao Paulo, and Sydney. The scenario files and their manifest hashes are authoritative for each orbital start, seed, traffic-flow start/stop time, packet size, and offered rate. The training topology uses 2 Mbps ground links, 10 Mbps ISLs, two ground links/beams per station, four ISL terminals per satellite, a 100 ms topology snapshot interval, and 50 ms route-control interval. Ground transit is disallowed. Queue capacity is configured as 40 packets with 9,000-byte MTU and TTL 32 in this workload suite. Forwarding, queuing, delivery, drops, timestamps, and packet deadlines are simulated in ns-3 3.44.

Control and Realtime are UDP classes; Bulk includes UDP and finite TCP traffic. The V2 split workload manifest specifies a 75 ms Control deadline and 100 ms Realtime deadline, plus a 20 kbps Bulk minimum target. The scheduler is hybrid_edf_drr. These values are taken from the actual V2 scenario configuration; other historical experiments may have used different settings and are not merged into these results.

The training split contains 10 seeded scenarios; validation contains five scenarios; the split test contains five. The historical confirmation comparison uses five distinct confirmation cases, named confirm_000 through confirm_004: low-feasible, nominal, burst, handover, and overload. Each confirmation run lasts five seconds and records 100 route-control snapshots. No V2.2 training gradient update used validation, test, or confirmation data. The five-case confirmation outputs were already examined in prior project work, so they cannot now be described as untouched.

## 3. Model and feature schema

The frozen policy has 9,925 parameters. Its MLP is Linear(80,64), LayerNorm(64), SiLU, Linear(64,64), LayerNorm(64), SiLU, Linear(64,5). The online Q network selects actions at inference; the target Q network is used only during training. The five output values correspond to alternate-path fractions 0%, 25%, 40%, 50%, and 75%. The primary gets the remaining fraction. One selection is held for 200 ms; topology-derived route trees refresh every 50 ms.

The 80 input values comprise:

- 32 compact causal graph features from GraphFeatureBuilder: current topology/link, queue, demand and compact routing summaries.
- 19 access/QoS values: six normalized ground uplink/downlink queue-delay estimates across the three classes; three class-specific access backlog summaries; three residual-capacity ratios; three competing-class offered-load ratios; and four predicted deadline-slack summaries (minimum and mean for Control and Realtime).
- 22 path-candidate values: primary and alternate predicted delay, delay maxima, slack means/minima, access queue ratios, residual capacities, normalized load, bottleneck pressure, hop counts, edge overlap, active Realtime flow fraction, aggregate demand, and alternate availability.
- Seven temporal values: primary and alternate delay trends, ground uplink/downlink queue trends, exponentially smoothed offered load, sustained overload duration, and relative primary/alternate slack.

The feature schema identifier is compact_access_candidate_paths_temporal_v2_1. Ground queueing is estimated from the observed class queue and causal arrival history; future traffic schedules are not read. Candidate paths are recomputed from available links and the current QoS Current tree. The Welford normalizer statistics used by the selected checkpoint are preserved in the inference payload and as models/am_ddqn/feature_normalizer.json.

## 4. Action execution, forwarding, and safeguards

On each route tick, causal features are normalized and passed through the frozen online network. At a 200 ms decision boundary the argmax Q output chooses the next discrete share. The decoder calculates the current QoS Current primary route for each active UDP Realtime flow and a loop-free alternate tree that avoids the selected primary bottleneck. It installs separate primary and alternate route-variant entries for that flow and passes the flow split mapping through the existing simulator forwarding interface. If no alternate exists, that flow remains on its primary. At 0% alternate share, the decoder returns the baseline tree and sends no split table, providing exact QoS Current parity. Routing trees continue refreshing at 50 ms independent of the action hold. The decoder does not send a SCHEDULER update; the configured hybrid EDF-DRR remains active.

The simulator validates route endpoints and forwarding loops before installing each tree. The production UI receives the current action, Q values, split share, candidate alternate path, inference time, and controller decision time from live simulator telemetry. Historical benchmark tables are stored separately from live run telemetry.

## 5. Double-DQN training and reward

The training algorithm uses n-step Double DQN. For an n-step return, the online network selects the next action and the target network evaluates it:

`y = R_n` for a terminal transition; otherwise `y = R_n + gamma^n * Q_target(s', argmax_a Q_online(s',a))`.

The selected V2.2 training configuration is: gamma 0.98; five-step returns; scenario-balanced replay capacity 4,000; batch 64; warmup 128 transitions; Adam learning rate 1e-4; Smooth L1 TD loss; target sync every 100 gradient updates; gradient norm clipped at 5; epsilon-greedy from 0.55 to 0.08 over 1,500 decisions after schedule origin 1,500. Checkpoints include online and target parameters, optimizer, replay buffer, feature normalizer, RNG states and counters to resume training. Validation uses no gradient updates.

For each 200 ms action interval, let G be generated packets; O on-time; L late; D dropped; V delivered; B delivered Bulk payload bytes; T_B offered Bulk target payload bytes; and E_R expired Realtime packets. The implemented reward is:

`R = (O_R - 0.75 L_R - 1.5 D_R)/max(G_R,1) + 0.2 V_R/max(G_R,1)`

`    - 1.25(L_C + D_C)/max(G_C,1)`

`    + 0.12 min(B/max(T_B,50,000 bytes),1.25)`

`    - 0.15 D_B/max(G_B,1) - 0.20 D_all/max(G_all,1) - 0.05 E_R/max(G_R,1)`.

This directly scores Realtime on-time delivery, late arrivals, drops and PDR; protects Control from late/drop outcomes; rewards demand-normalized Bulk delivered payload; and penalizes Bulk and all-class drops. A DQN Lagrangian dual is not used: the Control safeguard is a term in the scalar reward.

## 6. Selected checkpoint and reproducibility

The production checkpoint is `models/am_ddqn/checkpoint.pt`. It is the protected V2.2 checkpoint at stage_2000, cumulative step 2,000, SHA-256 `0a8eb416e896152d951414446ba388ff8c528c371f65075e0945e97bd5b2158f`. It matches the payload in the protected best_model_so_far_2000 package. The package was copied and verified against its file manifest before archiving. The separate resumable state, weights-only file, feature normalizer, architecture, configuration, diagnostics and generated manifest are beside it. The trained Linear Q baseline is preserved at models/linear_q/checkpoint.json and is unchanged.

The final continuation ran 250 additional decisions from step 1,750 to step 2,000 over 10 training scenarios (80 cumulative episodes; final stage diagnostics record 1,871 gradient steps and 1,000 simulator control steps). That continuation reports 251.97 seconds. It resumed from stage_1750/checkpoint_step_001750.pt. Earlier temporal training starts from the 1,500-decision initialization. All original run directories and source checkpoints are retained under archive/runs/realtime_split_dqn_v22. Histories only contain logged continuation episodes; the project did not record a complete per-gradient loss history, so this report and the figures do not fabricate one.

A reproduction command is provided for completeness. It is not run during cleanup; the output path must be new:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements\dashboard.txt -r requirements\evaluation.txt -r requirements\learning.txt
$env:LEO_NS3_PYTHON = (Resolve-Path .venv-ns3\Scripts\python.exe).Path
python -m experiments.train_am_ddqn `
  --manifest scenarios/v2_splits/manifest.json `
  --target-decisions 2000 `
  --output runs/reproduction/am_ddqn_2000 `
  --resume-checkpoint archive/runs/realtime_split_dqn_v22/stage_1750/checkpoint_step_001750.pt `
  --temporal-features --realtime-drop-penalty 1.5 --realtime-pdr-bonus 0.2 `
  --action-shares 0 0.25 0.4 0.5 0.75 --seed 63
```

## 7. Baselines and matched evaluation

The comparison includes Propagation, Congestion, QoS Current, Lifetime, Queue Forecast, Predictive, trained Linear Q, fixed 0% split, fixed 40% split, and AM-DDQN. The untrained initialization and unsuccessful experimental variants are excluded. Fixed 0% is the exact QoS Current parity control; fixed 40% is the deterministic multipath control used to isolate the additional learned effect. The raw historical confirmation outputs are archived under archive/evaluations/final_realtime_split_dqn/confirmation. Consolidated files are results/AM-DDQN/scenario_metrics.csv and results/AM-DDQN/aggregate_metrics.csv.

All compared outputs use the same five scenarios, seeds, scheduler, deadlines and physical configuration within this historical benchmark. Bulk goodput is taken once from canonical `qos.classes.BULK.goodput_bps`; no duplicate flow totals are summed. Pooled percentages are calculated from summed packet counts. Macro values are equal-weight means over the five scenario results. Macro P95/P99 are means of scenario percentiles, not pooled packet quantiles. Flow route churn is summed over flows within each run. Inference time measures only the recorded neural forward call; decision time includes feature/path selection work.

Historical headline result: AM-DDQN attained 91.97% pooled Control on-time, 77.55% pooled Realtime on-time, 82.18% macro Realtime on-time, 86.90% pooled Realtime PDR, 88.86% macro overall PDR, 4,750.85 kbps macro Bulk goodput, 165.75 ms macro overall P95 latency and 1,011 route changes over five runs. Against QoS Current, pooled Realtime compliance improves by 8.08 percentage points (11.63% relative); against Linear Q, by 11.78 points (17.91% relative). Against fixed 40% multipath, the additional learned gain is only 0.60 points (0.78% relative). AM-DDQN's pooled Realtime PDR is 0.22 points below fixed 40%, and its macro Bulk goodput is 3.84 kbps lower. This is a useful but marginal learned advantage on this known confirmation suite, not universal superiority or statistical significance.

The CSV contains complete per-scenario, per-class generated/delivered/dropped/late/on-time counts, PDR, goodput, latency, route churn, parameter count and timing. Burst and overload must be read individually; averaging can conceal their trade-offs. The historical confirmation set was already examined. It cannot support a fresh untouched-test claim, so the final result is retrospective and needs future independent confirmation.

## 8. Figures

Fresh PNG and PDF figures generated from checked-in results and training histories are in `results/AM-DDQN/figures`. The training curve plots only logged continuation episodes. There is no synthetic gradient-loss curve. Action frequencies shown refer to logged training choices and are not presented as packet-share measurements. The figure generator is `experiments/plot_am_ddqn_results.py`.

## 9. Calibration audit and limitations

See the separate `results/AM-DDQN/CALIBRATION_AUDIT.md`. The LENS split file hashes match the calibration artifact. On held-out test, RTT median/mean absolute errors are 1.73/1.87 ms; P95 error is 3.72 ms, P99 error 12.49 ms, and simulated loss underestimates empirical test loss by 0.35 percentage points. The fit is an endpoint RTT/jitter/loss approximation for one Victoria-to-Seattle trace. It does not validate internal ISL queuing, gateway choice, beam scheduling, or burst congestion. The stored `validation_passed` flag omits P99 and mean-error gates.

Other limitations include one selected training seed, five confirmation scenarios already examined, a global five-level split action, 200 ms decision holding, candidate paths built from current topology/queues, scalar reward trade-offs, and lack of independent confidence intervals. The physical feasibility bound means a single high compliance target may not be attainable jointly in every scenario. Future study may add more diverse seeds and orbits, parallel CPU ns-3 rollouts, recurrent state, distributional/risk-sensitive Q-learning, per-flow action sets, gateway controls or scheduler decisions only with matched deterministic controls, broader measurement calibration, independent confirmation, ablations, confidence intervals and target-device latency. GPU acceleration mainly helps batched network optimization; one ns-3 simulation remains CPU-bound. These are proposals, not implemented features or measured gains.

## 10. Commands and operation

Evaluate AM-DDQN or any registered policy on a stored scenario:

```powershell
python -m experiments.run --scenario scenarios/v2_splits/val/val_004_overload.json --policy am_ddqn --output runs/manual/am_ddqn_overload
python -m experiments.run --scenario scenarios/v2_splits/val/val_004_overload.json --policy linear_q --output runs/manual/linear_q_overload
python experiments/build_am_ddqn_results.py
python experiments/plot_am_ddqn_results.py
```

The main README contains Docker and Windows launch steps. Environment-specific integration results, including any unavailable Docker/ns-3 runtime, are recorded in the consolidation report.
