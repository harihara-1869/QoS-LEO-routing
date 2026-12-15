# LENS Calibration Audit — AM-DDQN Project

**Audit date:** 2026-12-10  
**Artifact:** [`calibrations/lens_victoria_seattle_v1.json`](../../calibrations/lens_victoria_seattle_v1.json)  
**Measurement manifest:** [`data/measurements/lens/manifest.json`](../../data/measurements/lens/manifest.json)

## Scope and finding

The calibration is defensible as an endpoint RTT/jitter/loss approximation for the specific Victoria, BC ↔ Seattle PoP trace and the stated synthetic 10 × 20, 550 km, 53° Walker-shell probe. Its held-out median and mean RTT errors are small. It is not an empirical calibration of internal ISL queues, gateway selection, beam scheduling, or congestion behavior, and its tail and loss results are materially less reliable. Therefore it supports contextual ground-access latency modeling; it does not validate real-world absolute QoS under the project’s burst/overload workloads.

## Provenance checks

SHA-256 recomputed directly from the split CSV files matches the calibration artifact:

| Split | Samples | Computed SHA-256 | Artifact SHA-256 | Result |
| --- | ---: | --- | --- | --- |
| Calibration | 36,000 | `80a9eec0ffa107afc83565511ab1c6d9c8117f5f4449a92201a7943b2845a538` | same | Match |
| Validation | 12,000 | `92c455cbfb65f62db32355df5487a4a9770bac01a938d3159d62e861f58655a4` | same | Match |
| Test | 12,000 | `16a3ce27690a6d1a429bea4cab10278a461235acfbf4f76233169d7080fa5a9a` | same | Match |

The calibration file’s embedded digest is `ce993037ad645763af9221108a78dffdf271125d16d1d69275356dc84508159e`. The trace is the public LENS Victoria-to-Seattle 10 ms IRTT trace collected 2026-01-15. The partition is chronological; validation and test are separate 120 s windows.

## Held-out metric audit

Errors below are absolute differences between calibrated ns-3 probe output and empirical measurements.

| Metric | Validation empirical | Validation simulation | Abs. error | Test empirical | Test simulation | Abs. error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Median RTT (ms) | 23.591 | 22.039 | 1.552 | 22.326 | 24.056 | 1.730 |
| P95 RTT (ms) | 38.117 | 42.296 | 4.179 | 39.523 | 43.238 | 3.715 |
| P99 RTT (ms) | 54.840 | 57.839 | 2.999 | 49.819 | 62.305 | 12.486 |
| Mean RTT (ms) | 25.341 | 24.853 | 0.488 | 24.803 | 26.677 | 1.874 |
| Packet loss (%) | 0.1750 | 0.4508 | 0.2758 | 0.5167 | 0.1639 | 0.3528 |

### Interpretation

- **Central tendency:** Test median RTT is high by 1.730 ms (about 7.7% of the empirical median); mean is high by 1.874 ms (about 7.6%). The validation median error is 1.552 ms and mean error 0.488 ms. This is reasonable agreement for this probe setup, not proof of a calibrated internal network.
- **Upper tail:** Test P95 is high by 3.715 ms; P99 is high by 12.486 ms (about 25.1%). A single fit window had P99 66.363 ms, while validation/test empirical P99 were 54.840/49.819 ms. The fitted upper tail is therefore too heavy for the held-out test window.
- **Loss:** Validation simulated loss is 0.4508% vs 0.1750% empirical (over by 0.2758 percentage points). Test simulated loss is 0.1639% vs 0.5167% empirical (under by 0.3528 points). At only 2,440 simulated probe pairs, these estimates have substantial binomial variability; direction-wise simulated loss is not a stable estimate of real link loss.
- **Gate limitation:** `validation_passed` is true, but the stored gate checks median error ≤3 ms, P95 error ≤6 ms, and loss error ≤0.5 points. It omits P99 and mean errors. The held-out P99 miss passes by construction. Treat the flag as a narrow threshold result, not an overall calibration certification.

## What was fitted and what remains unvalidated

The fitted overrides are per-access-link delay 1.112 ms, median jitter 1.967 ms with lognormal shape σ=0.9, 20 ms jitter update interval, uplink loss 0.0431%, downlink loss 0.125%, and a 79 ms ground reacquisition bound. These were inferred from one aggregate endpoint trace and a model with two ground-link crossings in each RTT direction. A previous audit found that the fitting code halves observed directional losses based on assumed crossings, while the simulation’s directional loss labels refer to forward and return legs; the parameter-to-observation semantics should be revisited before interpreting each rate as a per-link physical probability.

This trace does **not** validate proprietary Starlink ISL behavior, gateway assignment, beam contention, satellite queue service, congestion-dependent performance, rain fade, or other locations/seasons. The 10 × 20 Walker geometry is a proxy, and the 79 ms acquisition interval comes from a single observed outage event rather than an outage distribution. LEO routing benchmark metrics are simulator results under the configured model, not measured Starlink results.

## Audit conclusion

Use the calibration to anchor approximate clear-sky ground-access RTT scale and jitter for this trace. Do not use it to claim accurate P99/loss prediction or physical validation of overload routing. A future calibration revision should use per-leg matched denominators and directional semantics, multiple random seeds and longer windows, include P99 and mean in acceptance gates, and evaluate against independent locations and times. This audit is based on already stored calibration/validation/test artifacts; it did not rerun calibration or change any network parameter.
