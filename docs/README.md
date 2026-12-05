# Documentation

Start with the [project README](../README.md) for setup and overview, [handoff.md](../handoff.md) for the consolidated technical & paper-draft reference, and [REMAINING_WORK.md](REMAINING_WORK.md) for the maintained checklist and contributor ownership.

## Current contracts, research, and guides

| Topic | Read this |
| --- | --- |
| Full system & paper-draft technical reference | [../handoff.md](../handoff.md) |
| Neuro-Symbolic Constrained RL (`NS-CRPO`) & `SimplerRL` deep dive | [../rl_handoff.md](../rl_handoff.md) |
| Packet lifecycle (`LEO4`/`LEO5`), controller interface, scenario/results | [architecture/PACKET_BACKEND.md](architecture/PACKET_BACKEND.md) |
| Class scheduling, targets, deadlines, fairness and baseline comparisons | [architecture/QOS.md](architecture/QOS.md) |
| Heuristic predictors, class routing, safeguards and forecast scoring | [architecture/PREDICTIVE_ROUTING.md](architecture/PREDICTIVE_ROUTING.md) |
| Using Mission Control, native development and mentor walkthrough | [dashboard/GUIDE.md](dashboard/GUIDE.md) |
| Dashboard architecture, contracts and release acceptance specification | [dashboard/DESIGN.md](dashboard/DESIGN.md) |
| Current physical assumptions, terminal/timing refinement and measured cases | [research/FIDELITY.md](research/FIDELITY.md) |
| LENS measurement calibration, held-out validation, and `v1.1.0` results/limits | [research/CALIBRATION_REPORT.md](research/CALIBRATION_REPORT.md) |
| Research positioning & literature gap screen | [research/RESEARCH_SCOPE.md](research/RESEARCH_SCOPE.md) |
| Phase 5 scientific constraints & RL handoff summary | [research/LEARNING_HANDOFF.md](research/LEARNING_HANDOFF.md) |

The fidelity document supersedes older physical assumptions and Phase 1–4 numerical benchmarks; [handoff.md](../handoff.md) and [rl_handoff.md](../rl_handoff.md) are the canonical cross-system and RL references. Historical phase documents in [archive/](archive/README.md) do not assign new work.

## Historical validation and provenance

[archive/README.md](archive/README.md) indexes the early engine decision, phase validation, earlier learning-environment notes and repository migration record. These are historical context, with their scope and dates preserved.

[evidence/README.md](evidence/README.md) explains the retained transcripts, source/result hashes and platform records. Raw evidence is intentionally left unchanged: an old source filename in a manifest is provenance, not a current import or runnable instruction. Saved experiments under `runs/` are generated local artifacts; they are not the checked-in documentation source.
