> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Paper B frozen-predictor mechanism analysis

**Lower latent error and worse decoded physical error are explained here by reduced cancellation of decoder error—not increased readout-weighted predictor error.** All six paired red comparisons contradict the proposed rank2readout-sensitive error-allocation mechanism. This is conditional on the decoder, not a planning conclusion.

Read [REPORT.md](REPORT.md), then [METHODS.md](METHODS.md). For the next research discussion use [GPT_HANDOFF.md](GPT_HANDOFF.md).

- [Per-fit provenance](provenance.csv), [full metrics and motion strata](results.csv), [paired contrasts](paired_contrasts.csv)
- [Head/tail](head_tail.csv), [per-PC](per_pc.csv), [readout-sensitive directions](sensitive_directions.csv)
- [Oracle sensitivity](oracle_results.csv), [planning bridge](bridge_summary.csv), [per-action responses](per_action_response.csv)
- [Primary protocol](PROTOCOL.md), [oracle protocol](ORACLE_PROTOCOL.md), [CPU pilot](cpu_pilot.json), [precision differences](precision_parity.csv)
- [Main mechanism figure](figures/cross_term_decomposition.png), [PDF](figures/cross_term_decomposition.pdf)

Seven figure pairs in `figures/`: per-PC error, head/tail energy, latent/weighted/physical error, exact cross-term decomposition, original action/planning bridge, oracle sensitivity, and paired cross-color geometry. All are generated from public CSVs by the linked reproduction script. Raw feature/prediction caches and checkpoints are private prerequisites, not included in Git.
