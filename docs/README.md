# Documentation index

Start with the [project README](../README.md) for setup, policy selection, Docker and evaluation commands.

| Topic | Read this |
| --- | --- |
| Packet lifecycle (`LEO4`/`LEO5`/`LEO5E`/`LEO6`), controller interface, scenario/results | [architecture/PACKET_BACKEND.md](architecture/PACKET_BACKEND.md) |
| Class scheduling, targets, deadlines, fairness and baseline comparisons | [architecture/QOS.md](architecture/QOS.md) |
| Heuristic predictors, class routing, safeguards and forecast scoring | [architecture/PREDICTIVE_ROUTING.md](architecture/PREDICTIVE_ROUTING.md) |
| Using Mission Control, native development and mentor walkthrough | [dashboard/GUIDE.md](dashboard/GUIDE.md) |
| Dashboard architecture, contracts and release acceptance specification | [dashboard/DESIGN.md](dashboard/DESIGN.md) |
| AM-DDQN architecture, features, reward, training and historical results | [../AM_DDQN_TRAINING_AND_EVALUATION.md](../AM_DDQN_TRAINING_AND_EVALUATION.md) |
| AM-DDQN historical confirmation tables and figures | [../results/AM-DDQN/RESULTS.md](../results/AM-DDQN/RESULTS.md) |
| AM-DDQN calibration hash/held-out audit | [../results/AM-DDQN/CALIBRATION_AUDIT.md](../results/AM-DDQN/CALIBRATION_AUDIT.md) |
| Merged research results (multi-seed, large-scale, ablations) | [../RESULTS.md](../RESULTS.md) |
| Current physical assumptions, terminal/timing refinement and measured cases | [research/FIDELITY.md](research/FIDELITY.md) |
| LENS measurement calibration, held-out validation, and `v1.1.0` results/limits | [research/CALIBRATION_REPORT.md](research/CALIBRATION_REPORT.md) |
| Research positioning & literature gap screen | [research/RESEARCH_SCOPE.md](research/RESEARCH_SCOPE.md) |
| Phase 5 scientific constraints & NS-CRPO / SimplerRL handoff summary | [research/LEARNING_HANDOFF.md](research/LEARNING_HANDOFF.md) |
| Remaining-work roadmap and ownership | [REMAINING_WORK.md](REMAINING_WORK.md) |

The fidelity document supersedes older physical assumptions and Phase 1–4 numerical benchmarks. Historical phase documents in [archive/](archive/README.md) do not assign new work. The `RL_training` branch retains the large raw historical evaluation archive; the merged tree keeps only the active checkpoints, scenarios and consolidated summaries.

## Historical validation and provenance

[archive/README.md](archive/README.md) indexes the early engine decision, phase validation, earlier learning-environment notes and repository migration record. These are historical context, with their scope and dates preserved.

[evidence/README.md](evidence/README.md) explains the retained transcripts, source/result hashes and platform records. Raw evidence is intentionally left unchanged: an old source filename in a manifest is provenance, not a current import or runnable instruction. Saved experiments under `runs/` are generated local artifacts; they are not the checked-in documentation source.
