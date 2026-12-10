# Final Realtime Split Double-DQN Evaluation

## Frozen model and method

The selected artifact is the genuinely trained Double-DQN checkpoint at 3,500 global decisions (500 additional decisions beyond the 3,000-decision warm start): 500 actual ns-3 action decisions, 3,371 gradient updates, and 1,194 replay transitions. Its candidate-aware temporal MLP has an 80-64-64 hidden structure and a two-action head, selecting 0% or 40% Realtime alternate-path splitting. Control/Bulk routing and the `hybrid_edf_drr` scheduler were unchanged. Validation on the five fixed scenarios selected the checkpoint before the confirmation split was opened.

The checkpoint, resumable training state, model weights, feature normalizer, configuration, architecture and diagnostics are under `runs/final_realtime_split_dqn/`. The full confirmation table includes all six conventional routing heuristics, Linear Q, V1 NS-CRPO, protected V2.2, fixed 0%, fixed 40%, and the selected agent. Untrained and failed experimental models are excluded.

## Validation selection metrics

Validation: Control 91.75%, Realtime 79.45% pooled / 84.26% macro, overall PDR 86.35%, Bulk macro 4811.14 kbps. Realtime PDR was 89.49%.

## Untouched confirmation results

The confirmation split was evaluated only after checkpoint selection; its outcomes were not used for tuning. Macro values below average the five scenario-level percentages (macro PDR and goodput likewise average scenario values). Pooled deadline compliance and PDR use packet counts.

| Policy | Control on-time pooled | Realtime on-time pooled | Realtime PDR pooled | Overall PDR macro | Bulk kbps macro | Mean latency ms macro | P95 ms macro | Route churn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| final_realtime_split_dqn | 92.41% | 67.94% | 78.50% | 88.06% | 4780.03 | 88.77 | 158.74 | 978 |
| double_dqn_v2_2 | 91.97% | 77.55% | 86.90% | 88.86% | 4750.85 | 90.02 | 165.75 | 1011 |
| qos_current | 92.41% | 69.47% | 87.98% | 89.34% | 4764.67 | 90.41 | 164.43 | 1015 |
| predictive | 90.83% | 68.87% | 86.97% | 89.23% | 4781.57 | 92.69 | 178.86 | 1321 |
| linear_q | 91.84% | 65.77% | 89.66% | 88.02% | 4531.97 | 92.70 | 194.64 | 1223 |
| fixed_split_40 | 91.98% | 76.95% | 87.12% | 88.93% | 4754.69 | 90.37 | 167.01 | 1027 |
| fixed_split_0 | 92.41% | 69.47% | 87.98% | 89.34% | 4764.67 | 90.41 | 164.43 | 1015 |
| ns_crpo_v1 | 92.04% | 62.86% | 89.01% | 87.98% | 4555.01 | 93.11 | 191.41 | 1419 |
| propagation | 91.65% | 38.13% | 59.82% | 73.21% | 3154.18 | 99.74 | 255.70 | 0 |
| congestion | 50.88% | 56.59% | 89.98% | 88.16% | 4641.79 | 100.66 | 182.98 | 1910 |
| lifetime | 92.41% | 69.47% | 87.98% | 89.34% | 4764.67 | 90.41 | 164.43 | 1015 |
| queue_forecast | 90.83% | 67.94% | 88.32% | 89.27% | 4765.06 | 92.71 | 184.03 | 1320 |

## Selected-model scenario results

| Scenario | Control on-time | Realtime on-time | RT gen / delivered / dropped / late | PDR | Bulk kbps | Mean / P95 ms | Churn |
|---|---:|---:|---:|---:|---:|---:|---:|
| confirm_000 (low_feasible) | 100.00% | 100.00% | 469 / 469 / 0 / 0 | 100.00% | 3200.64 | 62.43 / 76.69 | 2 |
| confirm_001 (nominal) | 100.00% | 46.74% | 937 / 455 / 482 / 17 | 88.51% | 5952.00 | 100.00 / 181.13 | 270 |
| confirm_002 (burst) | 69.93% | 60.58% | 893 / 649 / 244 / 108 | 81.25% | 3840.00 | 68.06 / 99.34 | 109 |
| confirm_003 (handover) | 100.00% | 99.88% | 843 / 843 / 0 / 1 | 99.75% | 5733.12 | 92.28 / 142.12 | 275 |
| confirm_004 (overload) | 100.00% | 57.60% | 1500 / 1228 / 272 / 364 | 70.78% | 5174.40 | 121.09 / 294.43 | 322 |

## Generalization and remaining limitations

The final agent does not demonstrate overall superiority on the untouched confirmation set. Its pooled Realtime on-time compliance is 67.94% versus 69.47% for QoS Current and 77.55% for protected V2.2. The largest regression is confirm_001 nominal: the agent scores 46.74% Realtime on time while QoS Current scores 96.80%. It matches QoS Current in burst (60.58%) and is slightly below V2.2 in overload (57.60% vs 58.53%).

Validation Bulk goodput was 4811.14 kbps versus 4,826.50 kbps for QoS Current, so the candidate did not beat that baseline on the selection split. Confirmation macro Bulk was 4780.03 kbps versus 4764.67 kbps for QoS Current, a small increase that does not offset its Realtime and PDR regressions.

Across confirmation, selected-agent pooled Control is 92.41%, pooled Realtime is 67.94%, Realtime PDR is 78.50%, macro overall PDR is 88.06%, and macro Bulk goodput is 4780.03 kbps. It misses several requested QoS targets. Pooled versus macro results differ materially because high-volume scenarios contribute more packets to pooled values.

The checkpoint remains frozen as the validation-selected final candidate because confirmation was strictly post-selection and was not used to change weights, configuration, or checkpoint choice. The holdout exposes an action-selection generalization failure; therefore this run does not establish confirmed superiority over existing policies, and deployment claims should not exceed the evidence.

## Reproducibility and artifacts

- Raw per-scenario/per-policy simulator outputs: `runs/final_realtime_split_dqn/confirmation/<scenario>/<policy>/results.json`.
- Machine-readable scenario and aggregate tables: `runs/final_realtime_split_dqn/final_results/`.
- Figures (PNG and PDF): `runs/final_realtime_split_dqn/figures/`.
- Confirmation runner: `experiments/final_realtime_split_confirmation.py`.
- All scenario hashes matched the reserved manifest's canonical-JSON hashes before execution; scheduler update commands were not sent.
