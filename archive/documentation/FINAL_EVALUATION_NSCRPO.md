# Final evaluation and frozen deployment

The benchmark uses six heuristics and two trained policies. The policy IDs are `propagation`, `congestion`, `qos_current`, `lifetime`, `queue_forecast`, `predictive`, `linear_q` and `ns_crpo`. Each of the 80 simulations uses the scenario's recorded seed, 75 ms Control and 100 ms Realtime deadlines, hybrid EDF-DRR, and the original constellation and demands. ns-3 3.44 performs forwarding, queueing and packet delivery. Python receives LEO6 observations and installs per-class destination trees each control tick, including on link changes.

## Windows PowerShell and Docker

Run these commands at the repository root with Docker Desktop running. The two completed runs must be present under `runs/v2_final/compact_seed42` and `runs/v2_final/linear_q_seed42`. These commands only read those training artifacts.

```powershell
$Mount = "type=bind,source=$($PWD.Path),target=/workspace"
docker build -t qos-leo-routing-final .
$Runtime = @('--rm', '--mount', $Mount, '-w', '/workspace', '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1')
docker run @Runtime qos-leo-routing-final python -m experiments.select_checkpoints --workers 4
docker run @Runtime qos-leo-routing-final python -m experiments.evaluate_rl --split val --workers 4
docker run @Runtime qos-leo-routing-final python -m experiments.evaluate_rl --split test --workers 4
docker run @Runtime qos-leo-routing-final python -m experiments.evaluate_rl --split both --analyze-only
docker run @Runtime qos-leo-routing-final python -m experiments.plot_final_evaluation
docker run @Runtime qos-leo-routing-final python -m unittest -v tests.test_final_evaluation tests.test_engine_protocol tests.test_rl_v2
```

Install the headless plotting dependencies with `python -m pip install -r requirements/evaluation.txt` if generating figures outside the image. Running `evaluate_rl --split both` covers both sets of simulations in one command. Rerunning uses successful cases with matching scenario, engine, checkpoint and source identities. Failed simulations are recorded and retried on the next execution. Use one benchmark process per output directory.

Checkpoint selection uses only validation. It ranks feasible candidates first, then uses the original weighted QoS score. Shortfalls from 95% are reported separately by class. The Compact training history used two validation scenarios with reassigned seeds. The final selector reruns its candidate weights on the manifest's five validation scenarios. The Linear Q-learning run saved full-split validation with the manifest seeds, so the selector reuses matching historical results. It runs fresh validation for candidates lacking an equivalent historical record. The selector verifies checkpoint types and hashes, deduplicates identical weights, and produces `checkpoint_selection.json`. Dashboard and CLI load the selected checkpoint once per run.

## Outputs and denominators

Results are under `runs/final_evaluation`.

- `eval_raw.csv` and `scenario_results.csv` contain each policy, split, scenario, seed, run status and metrics.
- `aggregate_comparison.csv`, `paired_comparison.csv` and `eval_summary.json` contain split-specific statistics and paired Compact NS-CRPO differences.
- `simulations/` contains actual ns-3 UDP packet records and path traces, engine logs, computed route history, routing times and run provenance.
- `figures/` contains 300 DPI PNG and vector PDF exports.

On-time and violation rates use LEO6-resolved urgent UDP datagrams. A second on-time rate uses all generated urgent datagrams so censoring is visible. PDR and drops use generated UDP datagrams. Bulk goodput uses delivered Bulk payload bytes once (UDP payload bytes for UDP flows, TCP stream bytes for TCP flows) divided by simulated duration. Latency and observed hop count use delivered UDP packets. Jain fairness uses individual offered Bulk flow goodputs over each flow's active window. The service gap is measured while a directed device queue has Bulk data waiting. Churn counts changes to computed per-flow paths, including disconnects. Individual packet paths come from ns-3 receive events and may differ from the computed path at send time.

**Historical metric correction (2026-12-06):** the original saved `eval_raw.csv`, aggregate tables and held-out-results section were produced before the UDP byte correction. In those artifacts the generic flow `received` byte counter was added to `udp_delivered_bytes`, counting each delivered UDP Bulk payload twice. The displayed Bulk goodput and any weighted score derived from that goodput are invalid as written. The corrected validation-only V1/V2/V3–V6 report is `runs/nscrpo_finalization/matched_validation_comparison.md`; it recomputes goodput from delivered payload bytes. The old simulation outputs remain preserved as historical artifacts. The earlier V1 test split was inspected before this correction and was not revisited for V7 training or selection; the reserved new-seed confirmation split remains untouched.

Macro estimates weight scenarios equally. Pooled ratios combine the underlying counts or byte and time totals. Pooled latency quantiles use packet observations. The 95% percentile intervals resample whole scenarios. Paired intervals resample matched scenario/seed differences. Treat the intervals as descriptive with five scenario pairs per split and one completed training seed per policy. Timings depend on host load, especially when runs execute concurrently. Historical training diagnostics are plotted only where the training runs recorded them.

## Standalone deployment

```powershell
docker run @Runtime qos-leo-routing-final python -m experiments.run --scenario scenarios/v2_splits/test/test_003_handover.json --policy ns_crpo --output runs/standalone_compact
docker run @Runtime qos-leo-routing-final python -m experiments.run --scenario scenarios/v2_splits/test/test_003_handover.json --policy ns_crpo --output runs/message_compact --message SAT-00-00 SAT-00-02 CONTROL
```

Supply `--checkpoint runs/v2_final/compact_seed42/checkpoints/step_020000.pt` for explicit checkpoint diagnostics before validation selection is available. The default uses the validation selection. Routing and inference errors fail the simulation with an explicit error. Inspect `status.json`, `engine.stderr`, `results.json`, and `routing_timing.json` in the output directory.

## Dashboard

```powershell
docker compose up --build
```

Open Mission Control at [localhost port 8080](http://localhost:8080). Choose **Compact NS-CRPO** from the routing-policy selector. The UI shows the registered checkpoint before launch. Choose **Send a UDP message with this run** to set its source, destination and class. To transmit during an active simulation, use **Send message** in Mission view. A paused simulation takes queued messages at the next control tick after it resumes. Both forms accept satellites and ground stations in the scenario.

Mission view shows active topology, installed route previews, checkpoint and decision timings. The completed message result shows the actual trace, computed path at send, computed path changes during transmission, latency and deadline outcome. The API accepts runtime messages at `POST /api/v1/runs/{run_id}/messages` with `source`, `destination`, and `traffic_class`. A queued request that misses the final control tick is reported as unsent.

For an explicit deployment override, set `$env:LEO_NS_CRPO_CHECKPOINT` or `$env:LEO_LINEAR_Q_CHECKPOINT` to a path inside the container's `/workspace/runs` mount before starting Compose.

## Recorded verification

Selection considered 20 distinct checkpoints per trained policy. None met both 95% validation targets. The selected checkpoints ranked highest by the weighted QoS score within their respective runs.

| Policy | Transition | Control on time | Realtime on time | Control shortfall | Realtime shortfall | Weighted QoS score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact NS-CRPO | 16,264 | 91.85% | 63.74% | 3.15 pp | 31.26 pp | 0.35535 |
| Linear Q-learning | 15,400 | 91.89% | 65.88% | 3.11 pp | 29.12 pp | 0.36475 |

The Docker integration suite passed 21 tests, including feature parity, frozen inference, class route installation, multi-hop delivery and a topology change. The frontend production build and seven frontend tests passed. A separate live Dashboard API check queued a Control message while paused and resumed the selected Compact NS-CRPO run. ns-3 delivered the message from SAT-00-00 through SAT-00-01 to SAT-00-02 in 14.93 ms. Its 75 ms deadline was met. The recorded evidence is in `runs/final_evaluation/integration_tests.txt` and `runs/final_evaluation/dashboard_api_check.json`.

In the matched low-load validation scenario, all eight policies used seed 5000 and the same LEO6 plan inputs. Compact NS-CRPO and propagation both delivered 3,081 matching datagrams, identified by flow and creation timestamp. Their observed forwarding paths differed for 1,351 of those datagrams. The longest Compact NS-CRPO path traversed 15 hops. See `runs/final_evaluation/packet_forwarding_audit.json`.

## Held-out results

All 80 benchmark simulations completed. The table pools packet outcomes across the five held-out scenarios. Rates use the denominators described above.

| Policy | Control on time | Realtime on time | UDP delivery | Bulk goodput (kb/s) | Weighted QoS score |
| --- | ---: | ---: | ---: | ---: | ---: |
| `propagation` | 91.64% | 20.46% | 65.99% | 6,078.0 | 0.12492 |
| `congestion` | 53.48% | 56.06% | 83.31% | 9,027.8 | 0.17149 |
| `qos_current` | 92.51% | 68.68% | 85.62% | 9,461.8 | 0.38038 |
| `lifetime` | 92.51% | 68.68% | 85.62% | 9,461.8 | 0.38038 |
| `queue_forecast` | 92.66% | 67.11% | 85.72% | 9,446.4 | 0.37480 |
| Joint predictive | 92.66% | 70.11% | 85.64% | 9,494.0 | 0.38670 |
| Linear Q-learning | 93.14% | 67.50% | 83.22% | 8,868.1 | 0.37576 |
| Compact NS-CRPO | 92.79% | 62.89% | 82.59% | 8,659.2 | 0.35533 |

Joint predictive routing had the highest pooled weighted score. The matched Compact NS-CRPO minus Linear Q-learning score difference averaged ?0.01261, with a descriptive 95% bootstrap interval of [?0.03730, 0.00124] across five pairs.

The five rerun validation scenarios reproduced both selected checkpoint scores. The standalone message check also delivered a Control datagram over two hops in 24.58 ms using the selected Compact checkpoint.
# Final trained Double-DQN candidate and post-selection confirmation

The selected trained candidate is preserved at `runs/final_realtime_split_dqn/`. It adds 500 actual ns-3 Double-DQN decisions to the 3,000-decision initialization, selects direct Realtime alternate-path split actions `{0%, 40%}`, and retains the compact temporal MLP. All original baselines, scheduler behavior and protected model artifacts are preserved.

The checkpoint was selected on the five fixed validation scenarios before the reserved confirmation data were evaluated. It achieved 91.75% Control, 79.45% pooled / 84.26% macro Realtime on-time compliance, 86.35% overall PDR, 89.49% Realtime PDR and 4,811.14 kbps macro Bulk goodput.

The post-selection confirmation failed to establish generalization superiority: pooled Realtime on-time was 67.94% for the candidate, versus 69.47% for QoS Current and 77.55% for protected V2.2. The candidate's nominal confirmation Realtime result was 46.74%, versus 96.80% for QoS Current. Its burst result matched QoS Current at 60.58%, and overload was 57.60% versus 58.53% for V2.2. The confirmation was not used to retune or change checkpoint selection. The candidate remains the frozen validation-selected artifact, with this generalization limitation stated explicitly.

See [the final scenario-wise report](../../runs/final_realtime_split_dqn/final_results/FINAL_REPORT.md), [confirmation CSV](../../runs/final_realtime_split_dqn/final_results/confirmation_scenario_metrics.csv), [policy aggregate CSV](../../runs/final_realtime_split_dqn/final_results/confirmation_policy_aggregates.csv), and figures in `runs/final_realtime_split_dqn/figures/`.
