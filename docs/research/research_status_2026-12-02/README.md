> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

**Latest comprehensive synthesis (December 5):** [14-chapter report with all subsequent analyses, deployment repetitions and research-direction decisions](../paper_b_review_2026-12-05/README.md). Use this for the current narrative; older reports retain their original evidence and scope.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Consolidated research progress — December 2, 2026

Read [the full report](REPORT.md), or give [GPT_HANDOFF.md](GPT_HANDOFF.md) to another assistant. Exact capture times and completion identities are in `snapshot_manifest.json`; operational scheduling was updated separately after the measurement cut.

|Question|Read / inspect|
|---|---|
|What is the research about, and what is supported?|Report introduction and section8|
|All16 plus S0/S7 deployment results?|[Overview figure](figures/deployment_overview.png), `cem_on_overview.csv`, `deployment_cells.csv`|
|Does residual really interact positively with inverse?|[Interaction plot](figures/residual_inverse_interaction.png), `residual_inverse_interactions.csv`|
|What does adaptation contribute?|Report section4, `paired_deployment_contrasts.csv`|
|What happened in encoder/predictor separation?|[Learning curves](figures/frozen_predictor_learning.png), `frozen_predictor_completed.csv`, `frozen_predictor_learning_curves.csv`|
|What is the head/tail evidence?|[Dedicated head/tail report](../head_tail_tradeoff_2026-12-02/README.md)|
|Did concurrent deployment work?|Report section7, GPU samples/summaries and `resource_guard_correction.json`|
|What is still running?|`queue_REPORT.md` snapshot; live `${ANALYSIS_ROOT}/long_training_20261202/REPORT.md`|

PNG and PDF plots are provided. `deployment_task_outcomes.csv` preserves matched task IDs; missing outcomes are not zero. `completion_identities.json` records source identities. Public files exclude weights, private latents, datasets and raw training logs.

`build_snapshot.py` expects the restored private workspace and native result-resolver modules, with NumPy/pandas/Matplotlib installed. It collects and validates completed results; it does not launch training/evaluation. Queue and evaluator source updates live under the repository's `scripts/` paths. Historical source versions in `operations/` document the resource-guard correction and should not be launched.
