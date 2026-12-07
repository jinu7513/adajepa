> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Predictor friendliness beyond linear probing

**Read first:** [S7/C7 report](S7_C7_PREDICTOR_FRIENDLINESS.md). It answers three questions: whether S7's red probe failure is coordinate transfer, which relations survive, and whether a fresh predictor can exploit the frozen representation.

**New result:** S7 red block-position error falls from 80.51 px with the unchanged default readout to 28.53 px with a red-calibrated readout on disjoint trajectories. This is an oracle diagnostic, not zero-shot deployment. C7 alignment hurts, and some S7 relative readouts fail. Previously queued S7 OFF also completed: default 90%, red 74%.

| Need | File |
|---|---|
| Compact report to hand to GPT | [S7_C7_PREDICTOR_FRIENDLINESS.md](S7_C7_PREDICTOR_FRIENDLINESS.md) |
| Existing versus missing analyses | [AUDIT_INVENTORY.md](AUDIT_INVENTORY.md) |
| Predeclared calibration protocol | [PROTOCOL.md](PROTOCOL.md) |
| Units, splits, uncertainty, counterexamples | [TECHNICAL_APPENDIX.md](TECHNICAL_APPENDIX.md) |
| Smallest next experiment, not launched | [FRESH_PREDICTOR_DESIGN_ONLY.md](FRESH_PREDICTOR_DESIGN_ONLY.md) |
| New calibration and alignment errors | `calibration_summary.csv`, `correspondence_summary.csv` |
| New within-color distance rankings | `query_distance_summary.csv` |
| Reaggregated reachable/contact candidate results | `candidate_strata_summary.csv`, `paired_candidate_contrasts.csv` |
| New agent displacement and split physical diagnostics | `agent_delta_errors.csv`, `selected_physical_components.csv`, `decoded_candidate_responses.csv` |
| Scope limitation of broad action candidates | `candidate_bank_scope.csv` |
| Completed S7 ON/OFF paired task outcomes | `completed_s7_adaptation_outcomes.csv`, `supporting_evidence_manifest.json` |
| Input identities, exact split IDs and CV | `calibration_manifest.json`, `cached_diagnostics_manifest.json`, `checkpoint_verification.json` |
| New figures, PNG and PDF | [Readout calibration](figures/red_calibration_readouts.png), [alignment and relations](figures/alignment_and_relations.png) |

New Python sources and eight targeted verification tests are included. Private feature caches, fitted map arrays, datasets, weights and raw logs are excluded. Existing data are linked from the main report rather than copied into a second plot suite. `SHA256SUMS` authenticates this additive evidence snapshot; old reports retain their original cutoff dates.
