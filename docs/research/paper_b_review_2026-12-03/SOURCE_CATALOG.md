> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Source catalog and historical evidence

This index covers 389 pre-existing tracked public research/handoff artifacts. Exact files, sizes and SHA-256 identities are in [artifact_inventory.csv](artifact_inventory.csv). Inclusion is not a validity endorsement; retain dates, cohort definitions and [invalidations](../../handoff/KNOWN_ISSUES.md). Raw weights, datasets and private arrays are not part of this publication.

The chapters synthesize the current Paper B evidence. This catalog also preserves access to earlier implementation, original factorial and Paper A context without merging those protocols into the new results.

## docs/handoff

- [ARTIFACTS.md: Artifact map and preservation priorities](../../handoff/ARTIFACTS.md)
- [CONTEXT_INDEX.md: Minimal context map for the next session](../../handoff/CONTEXT_INDEX.md)
- [KNOWN_ISSUES.md: Frozen-predictor decoder-cancellation finding — December2,2026](../../handoff/KNOWN_ISSUES.md)
- [MIGRATION.md: Server migration and recovery](../../handoff/MIGRATION.md)
- [PAPER_B_NEW_CHAT_HANDOFF.md: Paper B — authoritative handoff for a new research session](../../handoff/PAPER_B_NEW_CHAT_HANDOFF.md)
- [START_HERE.md: Latest continuation note — December2 authorized training](../../handoff/START_HERE.md)
- [STATE.md: Frozen-predictor mechanism completed — December2,2026,19:04EST](../../handoff/STATE.md)

## docs/research

- [CONTRIBUTIONS.md: Contribution and implementation map](../CONTRIBUTIONS.md)
- [EXPERIMENTS.md: Experiment protocol](../EXPERIMENTS.md)
- [FINDINGS.md: Latest consolidated findings — December2](../FINDINGS.md)
- [OVERVIEW.md: Research overview](../OVERVIEW.md)
- [REPORT_2026-12-02.md: Research report and GPT handoff: appearance robustness and useful latent information](../REPORT_2026-12-02.md)

## docs/research/color_wasserstein_2026-12-02

- [README.md: Color Wasserstein follow-up](../color_wasserstein_2026-12-02/README.md)
- [REPORT.md: Cross-color Wasserstein distance in the existing PCA representation](../color_wasserstein_2026-12-02/REPORT.md)

## docs/research/domain_randomization_2026-12-02

- [README.md: Domain randomization and predictor-usable representation structure](../domain_randomization_2026-12-02/README.md)

## docs/research/head_tail_tradeoff_2026-12-02

- [GPT_HANDOFF.md: Short research handoff: head versus tail](../head_tail_tradeoff_2026-12-02/GPT_HANDOFF.md)
- [PROTOCOL.md: Head/tail trade-off protocol, declared before new computation](../head_tail_tradeoff_2026-12-02/PROTOCOL.md)
- [README.md: Head/tail evidence and figure index](../head_tail_tradeoff_2026-12-02/README.md)
- [REPORT.md: Head and tail: complementary content, transfer, and decision weights](../head_tail_tradeoff_2026-12-02/REPORT.md)

## docs/research/long_training_2026-12-02

- [README.md: Authorized Medium and frozen-predictor training](../long_training_2026-12-02/README.md)
- [REPORT.md: Authorized long-training queue](../long_training_2026-12-02/REPORT.md)
- [S7_OOD_COMPLETED.md: D7 / S7 / C7 — matched SNP and real L deployment](../long_training_2026-12-02/S7_OOD_COMPLETED.md)
- [TRAINING_PROTOCOL.md: Authorized long-training queue — December 2,2026](../long_training_2026-12-02/TRAINING_PROTOCOL.md)

## docs/research/mechanism_analysis_2026-12-02

- [AUDIT.md: Audit before computation](../mechanism_analysis_2026-12-02/AUDIT.md)
- [GPT_HANDOFF.md: AdaJEPA mechanistic analysis handoff](../mechanism_analysis_2026-12-02/GPT_HANDOFF.md)
- [HYPOTHESES.md: Hypotheses and competing explanations](../mechanism_analysis_2026-12-02/HYPOTHESES.md)
- [HYPOTHESIS_REVISION_AND_ENCODER_PREDICTOR_STUDY.md: Revising the hypothesis and separating encoder from predictor effects](../mechanism_analysis_2026-12-02/HYPOTHESIS_REVISION_AND_ENCODER_PREDICTOR_STUDY.md)
- [MECHANISM_REPORT.md: Mechanistic analysis of AdaJEPA latent dynamics](../mechanism_analysis_2026-12-02/MECHANISM_REPORT.md)
- [NEXT_DECISIVE_EXPERIMENTS.md: Next decisive experiments, ranked after the results](../mechanism_analysis_2026-12-02/NEXT_DECISIVE_EXPERIMENTS.md)
- [README.md: Mechanistic analysis: results, hypothesis revision and figures](../mechanism_analysis_2026-12-02/README.md)

## docs/research/paper_b_frozen_predictor_mechanism_2026-12-02

- [GPT_HANDOFF.md: Next research discussion: decoder cancellation, not increased sensitive error](../paper_b_frozen_predictor_mechanism_2026-12-02/GPT_HANDOFF.md)
- [METHODS.md: Methods and reproducibility](../paper_b_frozen_predictor_mechanism_2026-12-02/METHODS.md)
- [NEXT_EXPERIMENT.md: Smallest discriminating follow-up — specified, not executed](../paper_b_frozen_predictor_mechanism_2026-12-02/NEXT_EXPERIMENT.md)
- [ORACLE_PROTOCOL.md: Follow-up oracle protocol](../paper_b_frozen_predictor_mechanism_2026-12-02/ORACLE_PROTOCOL.md)
- [PROTOCOL.md: Prospective mechanism analysis protocol](../paper_b_frozen_predictor_mechanism_2026-12-02/PROTOCOL.md)
- [README.md: Paper B frozen-predictor mechanism analysis](../paper_b_frozen_predictor_mechanism_2026-12-02/README.md)
- [REPORT.md: Why lower latent loss can worsen decoded physical prediction](../paper_b_frozen_predictor_mechanism_2026-12-02/REPORT.md)

## docs/research/paper_b_predictor_compatible

- [EPOCH_GEOMETRY_LOGGING.md: Epoch checkpoints and training geometry](../paper_b_predictor_compatible/EPOCH_GEOMETRY_LOGGING.md)
- [EXPERIMENT_MATRIX.md: Evidence and experiment matrix](../paper_b_predictor_compatible/EXPERIMENT_MATRIX.md)
- [FIGURE_PLAN.md: Figure-to-claim map](../paper_b_predictor_compatible/FIGURE_PLAN.md)
- [MEDIUM_AUDIT_AND_RESULTS.md: Medium audit and evaluation readiness](../paper_b_predictor_compatible/MEDIUM_AUDIT_AND_RESULTS.md)
- [NEXT_DECISIVE_CHECKS.md: Next decisive checks](../paper_b_predictor_compatible/NEXT_DECISIVE_CHECKS.md)
- [PAPER_B_SYNTHESIS.md: Beyond latent invariance: predictor-compatible representations](../paper_b_predictor_compatible/PAPER_B_SYNTHESIS.md)
- [README.md: Paper B continuation](../paper_b_predictor_compatible/README.md)
- [RESEARCH_CHARTER.md: Paper B research charter](../paper_b_predictor_compatible/RESEARCH_CHARTER.md)
- [S6_PROTOCOL.md: Bounded S6 protocol](../paper_b_predictor_compatible/S6_PROTOCOL.md)
- [S6_RESULTS.md: S6 results](../paper_b_predictor_compatible/S6_RESULTS.md)
- [SEED_REPLICATION_PROTOCOL.md: Joint training replication — approval required](../paper_b_predictor_compatible/SEED_REPLICATION_PROTOCOL.md)
- [STATUS.md: Medium red diagnostic complete — December 3, 2026, 22:44 EST](../paper_b_predictor_compatible/STATUS.md)

## docs/research/paper_b_predictor_compatible/medium_red_validation

- [REPORT.md: Medium epoch-20 paired default/red validation](../paper_b_predictor_compatible/medium_red_validation/REPORT.md)

## docs/research/paper_b_predictor_compatible/pooled_readout

- [PROTOCOL.md: TRAIN-color readout protocol](../paper_b_predictor_compatible/pooled_readout/PROTOCOL.md)
- [REPORT.md: TRAIN-color readouts: completed CPU follow-up](../paper_b_predictor_compatible/pooled_readout/REPORT.md)

## docs/research/predictor_friendliness_2026-12-02

- [AUDIT_INVENTORY.md: Inventory before computation — predictor friendliness beyond linear probing](../predictor_friendliness_2026-12-02/AUDIT_INVENTORY.md)
- [FRESH_PREDICTOR_DESIGN_ONLY.md: Matched frozen-encoder predictor study — design only](../predictor_friendliness_2026-12-02/FRESH_PREDICTOR_DESIGN_ONLY.md)
- [PROTOCOL.md: Protocol declared before new computation](../predictor_friendliness_2026-12-02/PROTOCOL.md)
- [README.md: Predictor friendliness beyond linear probing](../predictor_friendliness_2026-12-02/README.md)
- [S7_C7_PREDICTOR_FRIENDLINESS.md: Predictor-friendly representations beyond linear probing](../predictor_friendliness_2026-12-02/S7_C7_PREDICTOR_FRIENDLINESS.md)
- [TECHNICAL_APPENDIX.md: Protocol, uncertainty and evidence details](../predictor_friendliness_2026-12-02/TECHNICAL_APPENDIX.md)

## docs/research/research_status_2026-12-02

- [GPT_HANDOFF.md: Research handoff: current evidence and next questions](../research_status_2026-12-02/GPT_HANDOFF.md)
- [README.md: Consolidated research progress — December 2, 2026](../research_status_2026-12-02/README.md)
- [REPORT.md: Research progress: appearance robustness and predictor-usable latent structure](../research_status_2026-12-02/REPORT.md)
- [queue_REPORT.md: Authorized long-training queue](../research_status_2026-12-02/queue_REPORT.md)

## docs/research/s7_top_axes_ood_2026-12-02

- [GPT_HANDOFF.md: Short handoff: S7 top axes under noise and shape shift](../s7_top_axes_ood_2026-12-02/GPT_HANDOFF.md)
- [PROTOCOL.md: S7 leading-axis transfer across default, red, SNP and real L](../s7_top_axes_ood_2026-12-02/PROTOCOL.md)
- [README.md: S7 top axes across five conditions](../s7_top_axes_ood_2026-12-02/README.md)
- [REPORT.md: S7 leading-axis transfer: default, red, salt-and-pepper and real L](../s7_top_axes_ood_2026-12-02/REPORT.md)

## docs/research/subspace_geometry_followup_2026-12-02

- [AUDIT_UPDATE.md: Audit update before computation — December 2, 2026](../subspace_geometry_followup_2026-12-02/AUDIT_UPDATE.md)
- [GPT_HANDOFF.md: GPT continuation: residual concentration is real, its usefulness is conditional](../subspace_geometry_followup_2026-12-02/GPT_HANDOFF.md)
- [HYPOTHESES.md: Competing explanations, declared before new computations](../subspace_geometry_followup_2026-12-02/HYPOTHESES.md)
- [README.md: Residual geometry and useful action directions — December 2, 2026](../subspace_geometry_followup_2026-12-02/README.md)
- [SUBSPACE_MECHANISM_REPORT.md: What residual training changes, and whether the changed directions matter](../subspace_geometry_followup_2026-12-02/SUBSPACE_MECHANISM_REPORT.md)
