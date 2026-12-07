> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Protocol and results

## Scope and provenance

D7, S7 and C7 are existing PushT joint models, training seed0, epoch5. D7 trains on default appearance; S7 and C7 train on default/blue/green. All plotted conditions use default object color (#778899). SNP5 corrupts the rendered T image. L uses an actual L-shaped object and a new physical replay, not a recolored or relabeled T image.

The frozen feature banks contain270 validation windows from15 trajectories per model/condition. These are not the128 windows/21 trajectories used in the earlier color plots and are not the50 closed-loop deployment tasks. Cache paths and hashes are recorded in manifest.json. Existing robust-suite completion markers for D7/C7 identify checkpoints a8a03a25472b996037e38430618d8417712e8d57e11b6f8e4afa0464bc184e73 and7e9fde8b7ace58bab03acbf9e5fbec690ee0d9bf2e9229173e1eb94743bf2c77; S7 extraction provenance is in ../s7_top_axes_ood_2026-12-02/extraction_manifest.json.

## Coordinate system and checks

Use exactly the PCA fitting rule from the four-color comparison: concatenate256 TRAIN states per default/blue/green, center once, perform SVD, and set each axis sign from its largest absolute loading. No L, SNP5, red or validation state participates in fitting or axis selection. No whitening or separate condition centering. D7's diagnostic basis includes TRAIN-trajectory counterfactual colors; this does not imply D7 was trained on them.

Divide all coordinates and distances by the model's full384D TRAIN/default centered RMS radius. Use equal spatial aspect ratio and common bounds across conditions within a model. Axes and normalizers differ across models; comparing model-specific normalized distances is descriptive, not a shared semantic metric.

Checks pass: all features finite270x384;15 unique trajectory IDs; episode, transition, actions and physical states identical across models within each condition. T/SNP5 states/actions/window IDs match exactly. T/L action schedules and window IDs match, but physical states differ. Therefore no T/L paired-state invariance distance is reported. The script reproduces these assertions with CPU BLAS limited to2threads.

## Quantitative companion to the PCA

Empirical distribution Wasserstein-2 (optimal equal-weight assignment), divided by the same full TRAIN/default radius in both dimensionalities:

|Model|T–L W2,3D|T–L W2,384D|T–SNP5 W2,3D|T–SNP5 W2,384D|
|---|---:|---:|---:|---:|
|D7|0.245|1.111|0.040|0.176|
|S7|0.317|1.077|0.078|0.245|
|C7|0.288|1.128|0.045|0.138|

SNP5 same-state RMS displacement in full384D: D7 0.176, S7 0.245, C7 0.138. These values coincide with W2 to displayed precision for this cache; W2 generally permits state rematching and is not a paired-state measure. This is one cached deterministic noise realization, not a sweep over noise seeds. No confidence intervals or statistical model rankings are claimed.

T–L full-space distribution shifts are numerically similar across these model-specific scales, despite different3D pictures. They combine shape, physical-state visitation and dynamics differences; they do not isolate appearance sensitivity. The first three PCs explain41.041%,16.952%,21.165% of pooled TRAIN variance for D7,S7,C7. Visual proximity can hide displacement outside those axes; explained variance is not useful-information fraction.

## Four levels of interpretation

1. **Representation distribution:** measured here through PCA, centroid displacement, empirical W2 and SNP5 paired-state displacement.
2. **Task/action information:** not newly measured. Overlapping point clouds do not establish preserved physical readout or action information.
3. **Predictor compatibility:** not tested here. These are encoded observed states, not predictor endpoints or action-conditioned errors.
4. **Planning utility:** no new rollout. Existing full-model results remain separate evidence; no top3 planner was deployed. D0 remains the main baseline for performance claims, though this requested visualization focuses on D7/S7/C7.

## Completion and open work

Completed: default-color cache verification, two sets of3D figures (PNG/PDF), metric and point tables, reproducible script and provenance. Other-color L/SNP5 extraction is outside this requested subset and was not run. Whether a model's geometric displacement predicts useful planning remains unresolved.
