# Paper B: predictor-compatible visual world models

[December 15 reviewer follow-up](docs/research/mechanisms_2026-12-15/README.md) · [Matched deployment, interactions and pairing sweep](docs/research/overnight_2026-12-15/README.md)

**December 15, 2026** · [PushT deployment across three training seeds, action-conditioned appearance dynamics and frozen D7 results](docs/research/pusht_2026-12-15/README.md)

Research extension of [AdaJEPA](https://github.com/agentic-learning-ai-lab/adajepa) by jinu7513. Upstream method and infrastructure remain credited to their authors.

**December7 meeting brief:** [Why residual-only fails and auxiliary losses help](docs/research/residual_collapse_recovery_2026-12-07/README.md), with matched metrics and figures.

**December7 update:** [Released Medium checkpoint recipe and matched D0/D7/S7/C7 retraining](docs/research/medium_release_recipe_2026-12-07/README.md).

**Current review: December 6, 2026.** [Read the rebuilt report](docs/research/paper_b_review_2026-12-06/README.md) · [Execution status](docs/research/CURRENT_STATUS.md) · [Checkpoint preservation and recovery](docs/research/preservation_2026-12-06/README.md).

> **Server preservation is in progress.** Large artifacts are uploaded as [GitHub Release assets](https://github.com/jinu7513/adajepa/releases/tag/paper-b-preservation-2026-12-06), not Git blobs. A release existing does not mean every checkpoint has been uploaded. Use its latest manifest and the preservation status to determine coverage. Raw training data is excluded by request; recovery sources are documented.

**New queued analysis:** [Five-step fresh-predictor evaluation](docs/research/fresh_open_loop_5step_design_2026-12-06/EXECUTION.md), S7/C7 × Direct/Residual ×3 predictor initializations × Default/Red. CPU gates passed; separate bounded job waits for the existing fresh study. No rollout-performance results yet.

**December7 results:** [PointMaze deployment completed:30 conditions,1,500 outcomes](docs/research/medium_deployment_results_2026-12-07/README.md). S7 achieves60% Default and56% SNP5, but0/50 Red in this adaptation-ON evaluation. Five of eight added PushT joint fits are complete; the final three are running. Fresh-predictor studies remain pending.

## Research question

When does accurate action-conditioned prediction in latent space translate into reliable goal-conditioned decisions under appearance shifts?

Keep four levels separate: representation distribution; task/action information; predictor compatibility; planning utility. The hypothesis concerns accessible useful information and transition structure, not universally low dimension, high variance, or leading-PC importance. D0 remains the main baseline.

## Completed deployment evidence

Original joint seed0 models, epoch5, CEM adaptation ON; mean over five evaluation seeds with50 tasks per cell. Default/red40 cells plus SNP1/SNP5/L60 cells are complete:100 cells/5,000 outcomes. These are not independent encoder-training seeds.

|Model|Default|Red|SNP1|SNP5|Real L|
|---|---:|---:|---:|---:|---:|
|D0|65.2%|4.4%|60.0%|56.4%|51.2%|
|D7|84.8%|12.0%|79.6%|76.0%|72.4%|
|S7|87.2%|66.8%|77.6%|70.4%|74.8%|
|C7|87.2%|74.8%|82.0%|78.4%|70.0%|

[Per-seed evidence and limits](docs/research/paper_b_review_2026-12-06/02_DEPLOYMENT.md). L changes physical shape/task distribution; seeds can reuse task segments. S7's Red robustness is substantial but not universal superiority.

## Current findings

- **Geometry:** S7 Red/default radius is1.219 in PCA3D but1.022 in full384D. Pair-distance Spearman0.896 coexists with coordinate reorganization; simple uniform widening is inadequate. [Full384 report and figures](docs/research/full384_color_geometry_2026-12-06/RESULTS.md).
- **Information and prediction:** physical readout transfer, action-response correspondence, magnitude and latent loss are distinct. Red calibration is an oracle diagnostic; top16 is not universally useful. [Synthesis](docs/research/paper_b_review_2026-12-06/03_REPRESENTATION_AND_PREDICTION.md).
- **Planning:** decoded physical anchor repair and native latent response repair answer different questions. Reference choice and proprio matter. [Anchor/response review](docs/research/paper_b_review_2026-12-06/04_ANCHOR_RESPONSE_AND_PLANNING.md).

## Training and queue snapshot

|Work|Status at December6 audit|
|---|---|
|Medium training|All six epoch20 models complete|
|Additional PushT joint fits|D0/D7 seed1 complete; S7/C7 seed1 and D0 seed2 running; remaining three seed2 fits queued|
|Legacy frozen C6/C7 predictors|12/12 complete; three predictor initializations, not encoder seeds|
|Medium deployment|30 cells queued; failed startup repaired, no complete deployment result|
|Matched S7/C7 fresh study|36 fits and24 OFF deployment cells queued;16-hour ceiling|
|Visual-oracle S7 pilot|4 reduced-search cells/32 episodes queued;8-hour ceiling|
|S6|Prepared, unexecuted, not automatically queued|

[Audited details](docs/research/paper_b_review_2026-12-06/05_EXECUTION.md). Static Markdown is not a live scheduler.

## Continue or restore

1. Read the [current handoff](docs/handoff/PAPER_B_NEW_CHAT_HANDOFF.md).
2. Use [checkpoint/archive coverage and restoration instructions](docs/research/preservation_2026-12-06/README.md).
3. Rebuild environments and raw data from the recorded sources, validate checkpoint hashes and target identities, and inspect existing queue state before resuming anything.
4. Consult the [report catalog](docs/research/paper_b_review_2026-12-06/document_catalog.csv) for specific historical cohorts. Older reports are preserved, not silently relabeled as new results.

[Earlier repository overview](README_HISTORICAL_2026-12-06.md) · [December5 detailed review](docs/research/paper_b_review_2026-12-05/README.md) · [Research decisions](docs/research/paper_b_review_2026-12-06/06_DECISIONS.md).
