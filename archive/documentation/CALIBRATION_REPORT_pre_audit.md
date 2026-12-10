# LENS Measurement Calibration & Held-Out Validation Report

- **Artifact:** [calibrations/lens_victoria_seattle_v1.json](../../calibrations/lens_victoria_seattle_v1.json)
- **Manifest:** [data/measurements/lens/manifest.json](../../data/measurements/lens/manifest.json)
- **Chronological Splits:** [data/measurements/lens/splits.json](../../data/measurements/lens/splits.json)

## 1. Measurement Trace Provenance

- **Dataset:** LENS (*LENS: A LEO Satellite Network Measurement Dataset*, Zhao & Pan, ACM MMSys 2024; `https://github.com/clarkzjw/LENS`)
- **Archive URL:** `https://lens-starlink.jinwei.me/victoria/irtt/2026/01/2026-01-15/irtt-sttlwax1-10ms-1h-2026-01-15-00-00-00.json.gz`
- **Raw Archive SHA-256:** `e5593e829a346d6b95723b65f16af68cb369ade9ae45e17ab796edb7bc64d2b5`
- **Path & Dish:** `victoria` (Victoria, BC, `48.4284, -123.3656`, Starlink `rev3_proto2`, Standard tier) → `sttlwax1` (Seattle PoP, `47.6062, -122.3321`)
- **Collection Settings:** IRTT over IPv6, 10 ms probe interval (`10,000,000 ns`), 60-byte payload, nanosecond wall-clock timestamps
- **Bounded Subset Extracted:** First `60,000` contiguous probes (`600.93 s`, SHA-256 `bb7dcc9ad0724d367142453a1a28cb0983d1f459ddca49e71d4716957d6ee42e`)
- **License:** CC BY-SA 4.0 (dataset files), GPL-3.0 (LENS repository scripts)

## 2. Chronological Splits (No Shuffling)

| Split | Probes | Span (s) | Min RTT (ms) | Median RTT (ms) | p95 RTT (ms) | p99 RTT (ms) | Loss (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `calibration.csv` (60%) | 36,000 | 0.00 – 360.59 | 13.944 | 24.171 | 42.340 | 66.363 | 0.3361 |
| `validation.csv` (20%) | 12,000 | 360.60 – 480.74 | 14.798 | 23.591 | 38.117 | 54.840 | 0.1750 |
| `test.csv` (20%) | 12,000 | 480.75 – 600.93 | 15.455 | 22.326 | 39.523 | 49.819 | 0.5167 |

## 3. Fitted Observable Parameters

Fitted strictly on `calibration.csv` by executing the compiled ns-3 engine on a matched Victoria ↔ Seattle 60-byte, 10 ms probe scenario (`10×20` Walker shell at 550 km, 53°):

| Parameter | Fitted Value | Physical Meaning |
| --- | ---: | --- |
| `ground_access_delay_s` | `0.001112 s` | Per-UDL aggregate terrestrial/access floor (~4.45 ms per 4-UDL round-trip) |
| `ground_jitter_median_s` | `0.001967 s` | Per-UDL log-normal access jitter median |
| `ground_jitter_sigma` | `0.9` | Per-UDL log-normal jitter shape (`ground_jitter_step_s = 0.02 s`) |
| `ground_uplink_loss_rate` | `0.000431` | Per-UDL uplink channel loss probability |
| `ground_downlink_loss_rate` | `0.001250` | Per-UDL downlink channel loss probability |
| `ground_acquisition_s` | `0.079 s` | Reacquisition outage upper bound observed at 10 ms IRTT resolution |

## 4. Closed-Loop ns-3 Validation & Held-Out Test Errors

### Validation Split (`validation.csv`, 120 s unseen window)
| Metric | Empirical | Uncalibrated ns-3 | Calibrated ns-3 | Error (Uncal → Cal) |
| --- | ---: | ---: | ---: | ---: |
| Min RTT (ms) | 14.798 | 8.399 | 14.296 | 6.399 → **0.502** |
| Median RTT (ms) | 23.591 | 8.418 | 22.039 | 15.173 → **1.552** |
| p95 RTT (ms) | 38.117 | 8.498 | 42.296 | 29.619 → **4.179** |
| p99 RTT (ms) | 54.840 | 8.511 | 57.839 | 46.329 → **2.999** |
| Mean RTT (ms) | 25.341 | 8.429 | 24.853 | 16.912 → **0.488** |
| Loss Rate (%) | 0.175 | 0.000 | 0.4508 | 0.175 → **0.276** |

### Final Held-Out Test Split (`test.csv`, untouched until final check)
| Metric | Empirical | Uncalibrated ns-3 | Calibrated ns-3 | Error (Uncal → Cal) |
| --- | ---: | ---: | ---: | ---: |
| Min RTT (ms) | 15.455 | 10.340 | 15.638 | 5.115 → **0.183** |
| Median RTT (ms) | 22.326 | 10.356 | 24.056 | 11.970 → **1.730** |
| p95 RTT (ms) | 39.523 | 10.458 | 43.238 | 29.065 → **3.715** |
| p99 RTT (ms) | 49.819 | 10.472 | 62.305 | 39.347 → **12.486** |
| Mean RTT (ms) | 24.803 | 10.375 | 26.677 | 14.428 → **1.874** |
| Loss Rate (%) | 0.517 | 0.000 | 0.164 | 0.517 → **0.353** |

## 5. Uncertainty & Architectural Limitations

1. **Endpoint Observability:** Only aggregate Victoria ↔ Seattle endpoint RTT, access jitter, and UDL directional loss are fitted. Internal satellite ISL queues, proprietary beam scheduling, and Starlink gateway routing cannot be inferred from endpoint RTT alone.
2. **Tail Variance (`p99`):** Natural Starlink pass transitions caused `p99` RTT to vary across 2-minute windows (`66.36 ms` in calibration, `54.84 ms` in validation, `49.82 ms` in test), leaving a `12.49 ms` `p99` gap on the held-out `test.csv` window.
3. **Orbital Proxy & Weather Scope:** Uses a `10×20` 550 km Walker shell proxy rather than historical Starlink TLE ephemerides, and reflects clear-sky winter conditions at Victoria on `2026-01-15 00:00 UTC`.

## 6. Independent Review Findings & Known Gaps (v1.0.0)

An independent verification confirmed bit-exact provenance, CSV statistics, and deterministic ns-3 reproduction, and identified the following substantive calibration limits in `v1.0.0` (kept documented before any parameter re-fit):

1. **Stationarity & Baseline Comparison Across the Full Hour (`w0–w5`):**
   Checking all six 10-minute blocks of `irtt-sttlwax1-10ms-1h-2026-01-15-00-00-00.json.gz`:
   | Block | Probes | Min RTT (ms) | Median RTT (ms) | p95 RTT (ms) | p99 RTT (ms) | Loss (%) |
   | --- | ---: | ---: | ---: | ---: | ---: | ---: |
   | `w0` (extracted subset) | 60,000 | 13.944 | 23.767 | 40.951 | 60.636 | 0.3400 |
   | `w1` (unseen) | 60,000 | 13.894 | 25.704 | 45.003 | 58.395 | 0.4083 |
   | `w2` (unseen) | 60,000 | 14.275 | 24.711 | 42.052 | 54.702 | 0.2450 |
   | `w3` (unseen) | 60,000 | 13.917 | 24.028 | 40.605 | 53.826 | 0.4433 |
   | `w4` (unseen) | 60,000 | 13.834 | 23.296 | 40.197 | 53.364 | 0.2767 |
   | `w5` (unseen) | 59,304 | 13.799 | 24.750 | 40.549 | 53.264 | 0.3474 |

   Because median RTT is nearly stationary (`23.3–25.7 ms`) across the hour, matching `calibration.csv`'s central tendency (`24.171 ms`) yields similar median error to a constant fit-split baseline (`1.73 ms` vs `1.84 ms` on `test.csv`).

2. **Systematic `p99` Over-Prediction (Overfit to Transient Tail):**
   `calibration.csv` contains an elevated tail (`p99 = 66.363 ms`), whereas `validation.csv` (`54.840 ms`), `test.csv` (`49.819 ms`), and `w2–w5` (`53.264–54.702 ms`) sit roughly `8–16 ms` lower. Because the simulator fits `p99` on `calibration.csv` (`66.338 ms` fitted), its single-realization tail (`~57.8–62.3 ms` `p99`) is systematically biased high by ~`8–12 ms` across held-out windows.

3. **Loss Fitting, Direction Semantics & Single-Seed Variance:**
   - [experiments/calibrate.py](../../experiments/calibrate.py) divides empirical `uplink_loss_rate_pct` and `downlink_loss_rate_pct` by `2.0` under the assumption of two uplink + two downlink UDL crossings per RTT pair, while `simulate_probe_metrics` reports forward-leg (`GS_VICTORIA → Sat → GS_SEATTLE`) vs return-leg loss under `uplink_loss_rate_pct` / `downlink_loss_rate_pct` and evaluates `lost_pairs / 2440` against empirical `lost_probes / 12000`.
   - At `~0.34%` expected loss over `2,440` simulated pairs (~8.2 expected drops), single-seed binomial variance is large (`11` drops = `0.4508%` in validation vs `4` drops = `0.1639%` in test), and `test.csv` exhibits a non-stationary downlink loss burst (`0.4917%` vs `0.2500%` in `calibration.csv`).

4. **Permissive `validation_passed` Gate:**
   The `validation_passed` gate in `calibrations/lens_victoria_seattle_v1.json` checks only `median_rtt_error_ms <= 3.0`, `p95_rtt_error_ms <= 6.0`, and `loss_rate_error_pct <= 0.5`; it excludes `p99`, `mean`, and `min` RTT errors, so a `12.486 ms` `p99` miss in `test_report` still passes the check.

5. **Single-Event Outage Floor & Synthetic Geometry Offset:**
   `ground_acquisition_s = 0.079 s` is taken from a single `79 ms` loss burst (`max_outage_duration_s`) rather than a handover distribution, and `ground_access_delay_s = 0.001112 s/UDL` absorbs both terrestrial/access latency and the mismatch between the `10×20` Walker shell (`8.4–10.3 ms` uncalibrated RTT) and real Starlink dish-to-PoP minimum RTT (`13.8–15.5 ms`).

6. **Recommended Next Revision (`v1.1.0`):**
   - Remove the `/ 2.0` loss divisor or calibrate per-leg loss explicitly against directional `true_up` / `true_down` semantics with matched denominators.
   - Include `p99` and `mean` RTT in `validation_passed`, evaluate multi-seed ensembles over longer probe windows, and benchmark against the untouched 50 minutes (`w1–w5`) rather than only adjacent 2-minute slices.

