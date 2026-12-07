> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Default-color T, real L and SNP5: D7/S7/C7 PCA

Completed December 4, 2026. Requested default-color subset, using existing PushT joint seed0 / epoch5 caches only. No new training, inference, queue registration or deployment.

![Three-condition overview](default_T_L_SNP5_3d.png)

[Pairwise panels](condition_pairs_3d.png) · [Overview PDF](default_T_L_SNP5_3d.pdf) · [Pairwise PDF](condition_pairs_3d.pdf) · [Methods and interpretation](REPORT.md) · [Metrics](metrics.csv) · [Projected points](projected_points.csv) · [Provenance](manifest.json) · [Reproduction script](build.py).

Gray = clean T; purple = real L; orange = T with SNP5. Conditions share one TRAIN-fitted coordinate system within each model. Coordinates are not aligned between models.

SNP5 stays close to clean T in these first three PCs. Real L has a larger distribution shift, but also changes physical states and dynamics. Neither visual overlap nor separation establishes predictor compatibility or planning utility. The three PCs explain only41.0%/17.0%/21.2% of pooled TRAIN variance for D7/S7/C7.

Follow-up: [Observed versus predicted temporal deltas under matched actions](../paired_delta_2026-12-04/README.md), including default/red/SNP5/L.
