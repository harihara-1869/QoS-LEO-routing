# AM-DDQN historical results

These are the previously recorded five-scenario confirmation results, reaggregated from preserved raw ns-3 outputs and the existing scenario comparison export. This set has been seen during prior model selection and is not an untouched independent test.

## Matched aggregate comparison

Pooled rates use packet-count totals. Macro rates and latency summaries are equal-weight averages across the five scenarios. Overall P95 is the existing scenario export summary. Goodput uses the canonical per-class payload count exactly once. Route churn is the sum of flow route changes across the five simulations.

| Policy | Control on-time pooled / macro | Realtime on-time pooled / macro | RT PDR pooled | Overall PDR pooled / macro | Bulk goodput macro (kbps) | Overall mean / P95 macro (ms) | Route churn total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Propagation | 91.65% / 93.39% | 38.13% / 50.21% | 59.82% | 67.61% / 73.21% | 3154.18 | 99.74 / 255.70 | 0 |
| Congestion | 50.88% / 57.06% | 56.59% / 67.91% | 89.98% | 84.44% / 88.16% | 4641.79 | 100.66 / 182.98 | 1910 |
| QoS Current | 92.41% / 93.99% | 69.47% / 77.67% | 87.98% | 85.95% / 89.34% | 4764.67 | 90.41 / 164.43 | 1015 |
| Lifetime | 92.41% / 93.99% | 69.47% / 77.67% | 87.98% | 85.95% / 89.34% | 4764.67 | 90.41 / 164.43 | 1015 |
| Queue Forecast | 90.83% / 92.73% | 67.94% / 76.29% | 88.32% | 86.14% / 89.27% | 4765.06 | 92.71 / 184.03 | 1320 |
| Predictive | 90.83% / 92.73% | 68.87% / 76.86% | 86.97% | 86.08% / 89.23% | 4781.57 | 92.69 / 178.86 | 1321 |
| Linear Q-learning | 91.84% / 93.53% | 65.77% / 74.82% | 89.66% | 84.44% / 88.02% | 4531.97 | 92.70 / 194.64 | 1223 |
| Fixed 0% split | 92.41% / 93.99% | 69.47% / 77.67% | 87.98% | 85.95% / 89.34% | 4764.67 | 90.41 / 164.43 | 1015 |
| Fixed 40% split | 91.98% / 93.64% | 76.95% / 81.64% | 87.12% | 85.58% / 88.93% | 4754.69 | 90.37 / 167.01 | 1027 |
| AM-DDQN | 91.97% / 93.64% | 77.55% / 82.18% | 86.90% | 85.51% / 88.86% | 4750.85 | 90.02 / 165.75 | 1011 |

## Scenario-wise QoS and class delivery

The complete packet-count and class-latency matrix is in [`scenario_metrics.csv`](scenario_metrics.csv): each row includes generated/delivered/drop/late/on-time counts and PDR for Control, Realtime and Bulk; per-class mean/P95/P99 latency; bulk goodput; overall PDR/latency; route churn; parameter count; and inference/controller time. The compact tables below make cross-policy burst and overload differences easy to inspect.

### Low feasible (`confirm_000`)

| Policy | C on-time | RT on-time | RT PDR | Overall PDR | Bulk kbps | RT mean / P95 ms | Churn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Propagation | 100.00% | 100.00% | 100.00% | 98.97% | 3139.20 | 68.62 / 71.39 | 0 |
| Congestion | 100.00% | 100.00% | 100.00% | 100.00% | 3200.64 | 68.33 / 72.11 | 168 |
| QoS Current | 100.00% | 100.00% | 100.00% | 100.00% | 3200.64 | 62.61 / 63.64 | 2 |
| Lifetime | 100.00% | 100.00% | 100.00% | 100.00% | 3200.64 | 62.61 / 63.64 | 2 |
| Queue Forecast | 100.00% | 100.00% | 100.00% | 100.00% | 3200.64 | 63.57 / 66.81 | 74 |
| Predictive | 100.00% | 100.00% | 100.00% | 100.00% | 3200.64 | 63.57 / 66.81 | 74 |
| Linear Q-learning | 100.00% | 100.00% | 100.00% | 100.00% | 3200.64 | 62.60 / 63.64 | 3 |
| Fixed 0% split | 100.00% | 100.00% | 100.00% | 100.00% | 3200.64 | 62.61 / 63.64 | 2 |
| Fixed 40% split | 100.00% | 98.51% | 98.51% | 99.78% | 3200.64 | 64.22 / 68.85 | 9 |
| AM-DDQN | 100.00% | 98.51% | 98.51% | 99.78% | 3200.64 | 65.19 / 69.10 | 8 |

### Nominal (`confirm_001`)

| Policy | C on-time | RT on-time | RT PDR | Overall PDR | Bulk kbps | RT mean / P95 ms | Churn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Propagation | 100.00% | 1.49% | 64.03% | 66.68% | 3066.24 | 146.31 / 153.81 | 0 |
| Congestion | 45.65% | 82.18% | 100.00% | 92.49% | 5502.72 | 87.97 / 115.09 | 413 |
| QoS Current | 100.00% | 96.80% | 100.00% | 94.89% | 5788.80 | 76.56 / 92.88 | 304 |
| Lifetime | 100.00% | 96.80% | 100.00% | 94.89% | 5788.80 | 76.56 / 92.88 | 304 |
| Queue Forecast | 100.00% | 97.44% | 100.00% | 94.04% | 5687.04 | 76.68 / 91.35 | 294 |
| Predictive | 100.00% | 97.44% | 100.00% | 94.04% | 5687.04 | 76.68 / 91.35 | 294 |
| Linear Q-learning | 100.00% | 95.84% | 100.00% | 90.50% | 5264.64 | 78.61 / 98.34 | 303 |
| Fixed 0% split | 100.00% | 96.80% | 100.00% | 94.89% | 5788.80 | 76.56 / 92.88 | 304 |
| Fixed 40% split | 100.00% | 94.98% | 98.61% | 94.95% | 5821.44 | 74.37 / 94.03 | 309 |
| AM-DDQN | 100.00% | 96.48% | 98.40% | 94.81% | 5808.00 | 73.11 / 86.32 | 308 |

### Burst (`confirm_002`)

| Policy | C on-time | RT on-time | RT PDR | Overall PDR | Bulk kbps | RT mean / P95 ms | Churn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Propagation | 66.93% | 49.27% | 55.99% | 70.13% | 3096.96 | 89.74 / 372.62 | 0 |
| Congestion | 55.97% | 53.08% | 68.31% | 80.20% | 3838.08 | 90.25 / 176.60 | 505 |
| QoS Current | 69.93% | 60.58% | 72.68% | 81.25% | 3840.00 | 86.99 / 146.54 | 109 |
| Lifetime | 69.93% | 60.58% | 72.68% | 81.25% | 3840.00 | 86.99 / 146.54 | 109 |
| Queue Forecast | 63.67% | 54.54% | 70.66% | 79.62% | 3619.20 | 89.89 / 180.65 | 368 |
| Predictive | 63.67% | 54.54% | 70.66% | 79.62% | 3619.20 | 89.89 / 180.65 | 368 |
| Linear Q-learning | 67.65% | 54.54% | 70.77% | 80.27% | 3636.48 | 89.32 / 183.70 | 311 |
| Fixed 0% split | 69.93% | 60.58% | 72.68% | 81.25% | 3840.00 | 86.99 / 146.54 | 109 |
| Fixed 40% split | 68.22% | 58.12% | 67.97% | 79.67% | 3840.00 | 76.39 / 114.66 | 90 |
| AM-DDQN | 68.18% | 58.90% | 66.85% | 79.48% | 3840.00 | 74.44 / 114.35 | 81 |

### Handover (`confirm_003`)

| Policy | C on-time | RT on-time | RT PDR | Overall PDR | Bulk kbps | RT mean / P95 ms | Churn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Propagation | 100.00% | 100.00% | 100.00% | 80.57% | 3671.04 | 70.30 / 72.52 | 0 |
| Congestion | 47.04% | 99.05% | 100.00% | 100.00% | 5760.00 | 85.30 / 94.04 | 411 |
| QoS Current | 100.00% | 99.88% | 100.00% | 99.75% | 5733.12 | 71.69 / 81.45 | 275 |
| Lifetime | 100.00% | 99.88% | 100.00% | 99.75% | 5733.12 | 71.69 / 81.45 | 275 |
| Queue Forecast | 100.00% | 100.00% | 100.00% | 100.00% | 5760.00 | 72.16 / 80.73 | 260 |
| Predictive | 100.00% | 100.00% | 100.00% | 100.00% | 5760.00 | 72.16 / 80.73 | 260 |
| Linear Q-learning | 100.00% | 100.00% | 100.00% | 100.00% | 5760.00 | 72.15 / 81.23 | 279 |
| Fixed 0% split | 100.00% | 99.88% | 100.00% | 99.75% | 5733.12 | 71.69 / 81.45 | 275 |
| Fixed 40% split | 100.00% | 98.58% | 98.58% | 99.50% | 5729.28 | 72.87 / 80.16 | 297 |
| AM-DDQN | 100.00% | 98.46% | 98.46% | 99.48% | 5729.28 | 71.49 / 79.03 | 292 |

### Overload (`confirm_004`)

| Policy | C on-time | RT on-time | RT PDR | Overall PDR | Bulk kbps | RT mean / P95 ms | Churn |
|---|---:|---:|---:|---:|---:|---:|---:|
| Propagation | 100.00% | 0.27% | 24.33% | 49.68% | 2797.44 | 205.22 / 216.71 | 0 |
| Congestion | 36.65% | 5.27% | 87.87% | 68.13% | 4907.52 | 127.18 / 147.86 | 413 |
| QoS Current | 100.00% | 31.07% | 79.07% | 70.81% | 5260.80 | 129.48 / 226.00 | 325 |
| Lifetime | 100.00% | 31.07% | 79.07% | 70.81% | 5260.80 | 129.48 / 226.00 | 325 |
| Queue Forecast | 100.00% | 29.47% | 81.33% | 72.71% | 5558.40 | 127.85 / 222.47 | 324 |
| Predictive | 100.00% | 32.33% | 77.13% | 72.51% | 5640.96 | 128.57 / 224.69 | 325 |
| Linear Q-learning | 100.00% | 23.73% | 85.40% | 69.35% | 4798.08 | 129.79 / 225.70 | 327 |
| Fixed 0% split | 100.00% | 31.07% | 79.07% | 70.81% | 5260.80 | 129.48 / 226.00 | 325 |
| Fixed 40% split | 100.00% | 58.00% | 81.33% | 70.74% | 5182.08 | 123.33 / 230.96 | 322 |
| AM-DDQN | 100.00% | 58.53% | 81.53% | 70.74% | 5176.32 | 123.76 / 231.35 | 322 |

## AM-DDQN vs matched controls

Against QoS Current, AM-DDQN raises pooled Realtime compliance by 8.08 percentage points (11.63% relative). Against trained Linear Q, it raises the metric by 11.78 points (17.91% relative). Against fixed 40% splitting, the learned policy adds only 0.60 points (0.78% relative), while Realtime PDR is 0.22 points lower and Bulk goodput is 3.84 kbps lower. The gain is therefore primarily attributable to multipath splitting, with a small observed adaptive-policy increment on this known confirmation set. No significance or untouched generalization claim is made.

For all statistical definitions and artifacts, see [`AM_DDQN_TRAINING_AND_EVALUATION.md`](../../AM_DDQN_TRAINING_AND_EVALUATION.md).
