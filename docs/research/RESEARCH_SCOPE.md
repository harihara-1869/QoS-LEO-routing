# Working research gap matrix

Initial screen: 23 October 2026. These entries describe official abstracts/repository documentation, not an exhaustive full-paper review or an established novelty claim. The heuristic prototype is now implemented; revisit full texts and released code before finalizing novelty claims or the learned-controller evaluation.

| Reference | Established overlap from source | Question for our evaluation |
| --- | --- | --- |
| [Hypatia, IMC 2020](https://github.com/snkas/hypatia) | Time-indexed satellite network generation and packet-level ns-3 evaluation. | Reuse/reference the simulation methodology; this engine is not our contribution. |
| [Queue-Aware and Resilient Routing, 2026](https://arxiv.org/abs/2605.04448) | Distributed MA-DRL with queue dynamics, background traffic and resilience; comparison with SARSA/Dijkstra. | Does short-horizon link lifetime plus queue forecasting improve on a strong predictive heuristic under the same packet model? Queue-aware RL alone is not new. |
| [QoS- and Physics-Aware Routing, 2025](https://arxiv.org/abs/2512.20835) | Geometry, optical feasibility masking, congestion indicators and DRL next hops. | Distinguish practical class deadlines/fairness and forecast ablations from existing feasible-action masking. |
| [Joint Geometric and QoS-Aware Routing, 2026](https://arxiv.org/abs/2610.01631) | Optical outage/range constraints, masked DQN and geometry filtering. | Our simple range model cannot claim equivalent optical fidelity; compare constraints and clarify the intended scope. |

Candidate contribution remains the controlled combination of forecasts, service safeguards, loop-free constrained RL (`NS-CRPO`), and measured comparisons. PPO by itself, shortest-path imitation and queue-aware costs do not establish novelty. Both the predictive heuristic suite and the `NS-CRPO` prototype are now implemented; pending work is full-text literature comparison, RL encoder/ablation refinement, calibration `v1.1.0`, and multi-seed `compare_all.py` evaluation before claiming a research gap.

## Measurement calibration status (LENS)

A bounded empirical LENS subset (`victoria -> sttlwax1`, 2026-01-15, first 60,000 IRTT probes at 10 ms / 60 B, CC BY-SA 4.0) has been acquired, parsed with nanosecond timestamp precision and `-1` directional loss preservation (`experiments/fetch_lens.py`, `experiments/lens_loader.py`), split strictly chronologically (`experiments/split_dataset.py`), and fitted against the `ns-3` (`LEO5`) engine (`experiments/calibrate.py`).

See [CALIBRATION_REPORT.md](CALIBRATION_REPORT.md) and [calibrations/lens_victoria_seattle_v1.json](../../calibrations/lens_victoria_seattle_v1.json) for provenance, hashes, fitted parameters, held-out errors, the `w1–w5` benchmark, and documented `v1.1.0` limits. Endpoint calibration fits only aggregate UDL access delay, jitter, and directional loss on a synthetic `10×20` Walker proxy; it does not infer internal operator ISL queues or routing.
