# 03. Representation geometry does not identify useful information by itself

## Distribution shift and physical correspondence

The empirical quadratic W2 study uses identical validation windows, one TRAIN-color-fitted PCA coordinate system per model, and exact assignment between equal-size empirical distributions. It is neither a Gaussian/FID approximation nor a sum of one-dimensional Wasserstein distances. The paired RMS control instead preserves the known correspondence between the same physical states.

| Model | Full red/default state W2 | Centered W2 | Paired RMS |
|---|---:|---:|---:|
| D0 | 0.874 | 0.595 | 0.876 |
| S0 | 6.015 | 0.834 | 6.015 |
| C0 | 0.352 | 0.301 | 0.352 |
| D7 | 1.110 | 0.781 | 1.112 |
| S7 | 0.957 | 0.836 | 0.957 |
| C7 | 0.183 | 0.169 | 0.183 |

These use each model's TRAIN/default radius as normalizer. C7 is much more appearance-invariant on this sample than S7. Yet S7 retains substantial red planning performance, so small full-state distribution shift cannot be a necessary explanation of every successful model here. Conversely, a permutation of physical-state identities can give W2=0 while paired error remains large; a distribution metric alone cannot certify correct action/state correspondence.

S0's full W2 squared is 98.1% mean-shift contribution, versus 14.3% for C7. Removing color means is a diagnostic, not a zero-shot deployed correction. S0 and S7 have nearly identical centered W2 despite radically different probe/control behavior. Three-dimensional plots retain only 16.9% of S7 pooled-color state variance and 21.2% for C7; visually overlapping clouds need not establish full-dimensional invariance.

![Distribution distance across dimensions — original study](../color_wasserstein_2026-12-02/figures/color_w2_dimension.png)

## Concentration, span overlap and per-action fidelity

The action-bank study centers endpoints across the candidate actions at each physical start. This removes a start's common offset and asks where the *action-relative* responses lie. State PCs come from TRAIN/default; actual/predicted effect bases use grouped default-start fits. Red does not select the basis or rank.

| Model | State effective rank | Actual action-response capture in top16 state PCs | Actual/predicted effect-span overlap | Red H3 response cosine |
|---|---:|---:|---:|---:|
| C4 | 67.41 | .388 | .755 | .665 |
| C5 | 23.43 | .841 | .870 | .631 |
| C6 | 93.47 | .227 | .645 | .512 |
| C7 | 27.75 | .649 | .799 | .807 |
| D6 | 71.33 | .277 | .677 | .164 |
| D7 | 27.43 | .564 | .833 | .295 |
| S0 | 1.42 | .871 | .400 | −.047 |
| C0 | 13.97 | .783 | .687 | .645 |
| S7 | 14.86 | .553 | .850 | .731 |

Residual counterparts concentrate more actual response energy into leading state PCs across the three same-loss pairs. But C4→C5 and D6→D7 also worsen response error and fixed-bank decisions. S7 has higher span overlap than C7 (.850 versus .799) but lower per-action cosine (.731 versus .807). Two predictors can use the same span yet attach the wrong vector, amplitude or sign to an action.

S0 is particularly important: a small effective rank and high top16 capture coexist with weak useful prediction. Its large normalized response error also has a small denominator. Entropy effective rank is a descriptive covariance statistic with sample-rank limits, not a population intrinsic dimension or an optimization target validated by these results.

## Useful tails and distinctions between energies

C7 top16 contains 77.35% of TRAIN/default state variance but only 64.90% of realized red candidate-response energy. Its remaining directions are not automatically nuisance. Full red block-position readout is 15.33 px versus 47.01 px at top16. S7's top16 contains 94.81% of default state variance, yet full action readout remains better. State variance fraction, uncentered transition capture, counterfactual response capture and native goal-cost fraction are separate quantities.

Sources and detailed uncertainty: [W2 report](../color_wasserstein_2026-12-02/REPORT.md), [subspace mechanism report](../subspace_geometry_followup_2026-12-02/SUBSPACE_MECHANISM_REPORT.md), [head/tail report](../head_tail_tradeoff_2026-12-02/REPORT.md). None establishes a globally invertible appearance transform or causal mediation of control by rank.

## December4 four-color comparison

PushT joint-training seed0, epoch5, D7/S7/C7. Red is added to the previous three-color plot **without changing the PCA fit**. One centered PCA per model uses768 TRAIN states:256 each default/blue/green. No red fitting, per-color centering, whitening or coordinate alignment is used. All1152 previously published default/blue/green point coordinates remain unchanged to numerical tolerance.

![Four colors in the same PCA](../four_color_pca_2026-12-04/four_colors_3d.png)

Gray circles=default, blue triangles=blue, green squares=green, red diamonds=red. Evaluation contains128 exactly matched physical-state windows from21 trajectories per color/model. D7 trained only on default; S7/C7 trained on default/blue/green. Red is held out for all models. These are encoded states, not predicted endpoints.

## All six color-pair distances

Each entry below is **3D PCA / full384D paired-state RMS**, divided by the same full-dimensional TRAIN/default radius within a model. Smaller means less appearance-dependent displacement of the same physical state; it does not automatically mean better task information or planning. This paired measure preserves known correspondence, unlike optimally rematched W2.

| Model | Default–blue | Default–green | Default–red | Blue–green | Blue–red | Green–red |
|---|---:|---:|---:|---:|---:|---:|
| D7 | 1.027 / 1.409 | 0.824 / 1.198 | 0.514 / 1.112 | 0.444 / 0.708 | 0.628 / 1.056 | 0.482 / 0.942 |
| S7 | 0.198 / 1.234 | 0.157 / 1.234 | 0.191 / 0.957 | 0.130 / 1.220 | 0.176 / 0.989 | 0.147 / 0.575 |
| C7 | 0.004 / 0.011 | 0.004 / 0.010 | 0.069 / 0.183 | 0.004 / 0.010 | 0.069 / 0.183 | 0.069 / 0.182 |

![Full color-pair distance table](../four_color_pca_2026-12-04/paired_distance_table.png)

C7 remains much more closely matched across colors than D7/S7 on these states. However, its red displacement (~.183 full-dimensional units) is visibly larger than its default/blue/green displacement (~.010–.011): red is not equally invariant. S7's projected overlap hides substantial full-space differences, including for its training colors. Green–red happens to have the smallest full-space color-pair displacement for S7 among these six pairs; that observation alone does not explain transfer or identify useful directions.

The three PCs retain41.04%/16.95%/21.17% of TRAIN pooled-color variance for D7/S7/C7. Most S7 variance lies outside this plot. Model-specific PC axes are independent coordinate systems, not semantically aligned axes between models. Axis limits may expand to include red; the actual projected coordinates and normalizer do not change. Red comparisons do not select a rank, checkpoint or hyperparameter.

## Same-state correspondences to red

Rows are default–red, blue–red and green–red; columns D7/S7/C7. Gray lines connect all128 actual same-state pairs in each panel. All panels of one model share the same axis limits and equal spatial axis scale.

![Matched pairs to held-out red](../four_color_pca_2026-12-04/red_correspondences_3d.png)

## Downloads and checks

- PDFs: [four-color overview](../four_color_pca_2026-12-04/four_colors_3d.pdf), [distance table](../four_color_pca_2026-12-04/paired_distance_table.pdf), [red correspondences](../four_color_pca_2026-12-04/red_correspondences_3d.pdf)
- [Metrics CSV](../four_color_pca_2026-12-04/metrics.csv), [projected points](../four_color_pca_2026-12-04/projected_points.csv), [source/protocol manifest](../four_color_pca_2026-12-04/manifest.json), [validation](../four_color_pca_2026-12-04/validation.json), [reproduction script](../four_color_pca_2026-12-04/build.py)
- Earlier views: [three TRAIN colors](../train_color_pca_2026-12-04/README.md), [default/red](../paired_pca_2026-12-04/README.md)

All36 empirical W2 checks agree with the historical public all-color table; exact state/window pairing and W2≤paired RMS are verified. Earlier three-color coordinates are independently compared. This is a cached-data visualization, not a new independent experiment, training run or deployment; no GPU work or queue change occurs.

Default-color shape/noise follow-up: [T / real L / SNP5 for D7/S7/C7](../default_shape_noise_pca_2026-12-04/README.md). Uses the same TRAIN PCA axes with a different270-window replay cohort.

## Default-color shape/noise comparison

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
