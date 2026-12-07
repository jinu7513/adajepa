> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Matched observations/actions: temporal delta geometry and prediction

Completed December4,2026. Existing PushT joint D7/S7/C7 seed0, epoch5;270 windows/15 trajectories per condition. Cache-only CPU analysis; no new inference, training or deployment.

![Full-space prediction agreement](prediction_agreement.png)

[Detailed results](RESULTS.md) · [Methods and limitations](METHODS.md) · [3D delta PCA](delta_pca_3d.png) · [3D PDF](delta_pca_3d.pdf) · [Metrics](prediction_agreement.csv) · [Appearance comparison](appearance_delta_agreement.csv) · [Trajectory-level results](per_trajectory_prediction.csv) · [Provenance](manifest.json) · [Reproduce](build.py).

**Two distinct questions:** Does a matched physical transition have the same latent delta after an appearance change? Does the predictor correctly predict the delta in that appearance? S7 red is a useful example: default-to-red observed-delta cosine0.718, but red predicted-to-observed cosine0.880. C7 retains both strongly; D7 loses both on red. This is descriptive evidence for separating invariance from prediction accuracy, not proof of an equivariant mechanism or planner superiority.

These are temporal deltas under recorded actions, not action-isolated effects obtained by subtracting a zero/alternative-action outcome. The predictor uses three-frame history and proprioception in addition to visual input and actions. Model latent bases differ: raw D7/S7/C7 vectors are not directly compared by coordinate.
