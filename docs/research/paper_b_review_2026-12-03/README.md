> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

**Latest comprehensive synthesis (December 5):** [14-chapter report with all subsequent analyses, deployment repetitions and research-direction decisions](../paper_b_review_2026-12-05/README.md). Use this for the current narrative; older reports retain their original evidence and scope.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Paper B research review — December 3, 2026

**Four-color update:** [Default/blue/green plus held-out red, with all six paired comparisons](../four_color_pca_2026-12-04/README.md).

**Question:** Which representation structures permit accurate action-conditioned prediction and useful planning when appearance changes the latent representation?

This is a navigable review of the available AdaJEPA extension results, not a new method claim. It brings the existing public evidence together with the latest completed frozen-predictor analysis, TRAIN-color readouts, Medium training captures and Medium held-out red prediction diagnostic. Historical reports and invalidation records are preserved. The operational capture is recorded in [operational_snapshot.json](operational_snapshot.json); subsequent jobs may advance.

**New paired visualization (December4):** [D7/S7/C7 3D PCA, default/red matched-state links and individual views](../paired_pca_2026-12-04/README.md).

**Deployment extension (December4):** [Five evaluation seeds of existing joint models](../pusht_deployment_seeds_2026-12-04/README.md), with queued/completed status clearly separated; no retraining.

**TRAIN-color comparison (December4):** [D7/S7/C7 default/blue/green PCA and matched-state distances](../train_color_pca_2026-12-04/README.md).

## Start here

| File | What it answers |
|---|---|
| [01 — Research question and experimental map](01_question_and_protocols.md) | What are D/S/C, the component bits, the four evidence levels and the independent sampling units? |
| [02 — All-model deployment and adaptation](02_deployment_and_adaptation.md) | What actually worked in closed-loop PushT, including negative controls and all 18 models? |
| [03 — Representation distributions and useful subspaces](03_geometry_and_information.md) | What do variance, W2, energy capture and overlap measure, and where do they fail? |
| [04 — Physical/action readouts and appearance transfer](04_readouts_and_transfer.md) | Why does S7's red probe fail, what do top PCs lose, and what do oracle versus TRAIN-only fits show? |
| [05 — Predictors, actions and fixed-bank decisions](05_prediction_and_decisions.md) | Are actions mapped correctly, do selected candidates help, and are projection experiments independent? |
| [06 — Controlled frozen-predictor mechanism](06_frozen_predictor_mechanism.md) | Why can lower latent and readout-weighted error coexist with worse decoded physics? |
| [07 — Medium training and held-out red evaluation](07_medium_results.md) | What is complete at epoch20, what happened on red, and what remains unknown? |
| [08 — Evidence quality, reproducibility and operations](08_evidence_and_operations.md) | What was audited, what is still running, which old results are invalid, and how are the plots rebuilt? |
| [09 — Conclusions and decisions for the next stage](09_research_decisions.md) | Which claims survive, which fail, and which experiments would distinguish the remaining hypotheses? |
| [Source catalog](SOURCE_CATALOG.md) | Links to every existing research report and derived artifact in the public inventory; old snapshots remain dated evidence. |

## Findings that matter most

1. D0 remains the primary baseline. In PushT CEM adaptive ON, D0/D7/S7/C7 red success is 10/4/76/84%. Same-window color diversity supports substantial robustness in model7, while S0 is a negative control against treating color diversity alone as sufficient.
2. S7's original default-trained red block-position probe is poor (80.51 px), yet useful planning remains even with online adaptation OFF (74%). Red-calibrated recovery is a diagnostic oracle; TRAIN-color-only mixed/pooled readouts are a separate zero-red-fitting result.
3. Leading variance PCs are not uniformly sufficient. S7 top16 helps red position transfer but hurts default/noise/L position readout; full features improve the action probe in all five conditions.
4. Frozen C6/C7 × Direct/Residual × three predictor initializations are all complete. On red, Residual reduces latent **and readout-weighted** error, but loses favorable cancellation with decoder transfer error, increasing decoded physical error. This supersedes the earlier conjecture that weighted error must increase.
5. Medium is a real limitation to broad generalization: all three completed models have red prediction/copy ratios above one. S7 is lower than D0/D7 but is still 3.68. Medium planning is unmeasured.

Six newly generated figures appear in the chapters, with PNG and SVG versions and a public-data plotting script. Prior specialist figures are linked where they supply greater detail. Exact machine-readable metrics remain next to their original studies; the [inventory](artifact_inventory.csv) records paths, sizes and hashes. Checkpoints, datasets, private latent arrays and raw logs remain outside Git.

This package adds documentation, figures and a live status export. It launches no training, simulator evaluation, model adaptation or GPU work.
