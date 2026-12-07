> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# 03. Representation geometry does not identify useful information by itself

## Distribution shift and physical correspondence

The empirical quadratic W2 study uses identical validation windows, one TRAIN-color-fitted PCA coordinate system per model, and exact assignment between equal-size empirical distributions. It is neither a Gaussian/FID approximation nor a sum of one-dimensional Wasserstein distances. The paired RMS control instead preserves the known correspondence between the same physical states.

| Model | Full W2 | Centered W2 | Paired RMS | Default success, seed100 | Red success, seed100 | Red success, 5-seed mean |
|---|---:|---:|---:|---:|---:|---:|
|D0|0.874|0.595|0.876|70%|10%|4.4%|
|D7|1.110|0.781|1.112|90%|4%|12.0%|
|S0|6.015|0.834|6.015|18%|22%|Unavailable|
|S7|0.957|0.836|0.957|94%|76%|66.8%|
|C0|0.352|0.301|0.352|70%|46%|Unavailable|
|C5|0.300|0.262|0.300|64%|58%|Unavailable|
|C6|0.544|0.505|0.544|70%|36%|Unavailable|
|C7|0.183|0.169|0.183|90%|84%|74.8%|

These use each model's TRAIN/default radius as normalizer. C7 is much more appearance-invariant on this sample than S7. Yet S7 retains substantial red planning performance, so small full-state distribution shift cannot be a necessary explanation of every successful model here. Conversely, a permutation of physical-state identities can give W2=0 while paired error remains large; a distribution metric alone cannot certify correct action/state correspondence.

S0's full W2 squared is 98.1% mean-shift contribution, versus 14.3% for C7. Removing color means is a diagnostic, not a zero-shot deployed correction. S0 and S7 have nearly identical centered W2 despite radically different probe/control behavior. Three-dimensional plots retain only 16.9% of S7 pooled-color state variance and 21.2% for C7; visually overlapping clouds need not establish full-dimensional invariance.

![Distribution distance across dimensions — original study](../color_wasserstein_2026-12-02/figures/color_w2_dimension.png)

## Concentration, span overlap and per-action fidelity

The action-bank study centers endpoints across the candidate actions at each physical start. This removes a start's common offset and asks where the *action-relative* responses lie. State PCs come from TRAIN/default; actual/predicted effect bases use grouped default-start fits. Red does not select the basis or rank.

| Model | State effective rank | Actual action-response capture in top16 state PCs | Actual/predicted effect-span overlap | Red H3 response cosine | Red deployment, seed100 |
|---|---:|---:|---:|---:|---:|
| C4 | 67.41 | .388 | .755 | .665 | 40% |
| C5 | 23.43 | .841 | .870 | .631 | 58% |
| C6 | 93.47 | .227 | .645 | .512 | 36% |
| C7 | 27.75 | .649 | .799 | .807 | 84% |
| D6 | 71.33 | .277 | .677 | .164 | 10% |
| D7 | 27.43 | .564 | .833 | .295 | 4% |
| S0 | 1.42 | .871 | .400 | −.047 | 22% |
| C0 | 13.97 | .783 | .687 | .645 | 46% |
| S7 | 14.86 | .553 | .850 | .731 | 76% |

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

|Model|T–L W2,3D|T–L W2,384D|L success, seed100|T–SNP5 W2,3D|T–SNP5 W2,384D|SNP5 success, seed100|
|---|---:|---:|---:|---:|---:|---:|
|D7|0.245|1.111|78%|0.040|0.176|76%|
|S7|0.317|1.077|78%|0.078|0.245|68%|
|C7|0.288|1.128|74%|0.045|0.138|74%|

SNP5 same-state RMS displacement in full384D: D7 0.176, S7 0.245, C7 0.138. These values coincide with W2 to displayed precision for this cache; W2 generally permits state rematching and is not a paired-state measure. This is one cached deterministic noise realization, not a sweep over noise seeds. No confidence intervals or statistical model rankings are claimed.

T–L full-space distribution shifts are numerically similar across these model-specific scales, despite different3D pictures. They combine shape, physical-state visitation and dynamics differences; they do not isolate appearance sensitivity. The first three PCs explain41.041%,16.952%,21.165% of pooled TRAIN variance for D7,S7,C7. Visual proximity can hide displacement outside those axes; explained variance is not useful-information fraction.

## Four levels of interpretation

1. **Representation distribution:** measured here through PCA, centroid displacement, empirical W2 and SNP5 paired-state displacement.
2. **Task/action information:** not newly measured. Overlapping point clouds do not establish preserved physical readout or action information.
3. **Predictor compatibility:** not tested here. These are encoded observed states, not predictor endpoints or action-conditioned errors.
4. **Planning utility:** no new rollout. Existing full-model results remain separate evidence; no top3 planner was deployed. D0 remains the main baseline for performance claims, though this requested visualization focuses on D7/S7/C7.

## Completion and open work

Completed: default-color cache verification, two sets of3D figures (PNG/PDF), metric and point tables, reproducible script and provenance. Other-color L/SNP5 extraction is outside this requested subset and was not run. Whether a model's geometric displacement predicts useful planning remains unresolved.

## Geometry alongside the outcome we actually want

The outcome of interest is **closed-loop task success**. Geometry should be evaluated as a possible explanatory measurement, not treated as the outcome. The tables above now pair each geometric measurement with actual CEM predictor-adaptive ON deployment success for the same model and condition. W2 includes all eight models available in the source, rather than selecting only favorable examples. The five-seed column is limited to D0/D7/S7/C7; missing repetitions for S0/C0/C5/C6 are not filled by seed100.

![W2 versus actual deployment](figures/04_geometry_vs_deployment.png)

Geometry uses frozen seed0/epoch5 encoders,128 windows/21 trajectories for red and270 windows/15 trajectories for SNP5/L. Deployment uses50 tasks per evaluation cell and online predictor adaptation. These are **model-level joins, not per-task correlations**: geometry windows are not matched to deployment trajectories. No conclusion that a particular task fails because its W2 is large follows. Different conditions are not pooled into one correlation, and default-versus-default W2=0 is not introduced as an artificial data point.

### Descriptive correlations, including sensitivities

Spearman measures rank association; Pearson measures linear association on these model-specific normalized distances. Negative W2/success correlation means smaller displacement accompanies higher success in this small model set. This is not a significance test, causal effect or validated predictor of a new encoder. Five evaluation seeds reduce one source of outcome variability but do not turn four geometry values into20 independent observations. No model/metric/threshold is selected by these red correlations.

|Comparison|Metric|Models|Spearman|Pearson|
|---|---|---:|---:|---:|
|red_seed100_all8|w2|8|-0.667|-0.368|
|red_shift_seed100_all8|w2|8|-0.180|0.305|
|red_seed100_without_S0_sensitivity|w2|7|-0.643|-0.590|
|red_5seed_mean_four_models|w2|4|-0.400|-0.638|
|red_seed100_all8|centered_w2|8|-0.429|-0.494|
|red_seed100_all8|paired_rms|8|-0.667|-0.368|
|red_H3_geometry_nine_models|actual_in_state|9|0.233|0.265|
|red_H3_geometry_nine_models|overlap_actual_pred|9|0.483|0.430|
|red_H3_geometry_nine_models|response_cosine|9|0.867|0.823|

Across eight models, full W2 versus red absolute success has Spearman−0.667, but versus red-minus-default success change it is−0.180. Baseline competence therefore matters: a model can preserve a low success rate and still be a poor planner. In the separate nine-model bank, H3 action-response cosine versus red success has Spearman+0.867. This makes action fidelity a candidate explanatory measurement, not an established superior predictor: the model subsets and diagnostic cohorts differ, so these coefficients cannot be compared as a controlled metric contest.

All computed coefficients, including red-minus-default success changes and three-model SNP5/L descriptions, are retained in geometry_deployment_correlations.csv. Three-model coefficients are especially unstable and are not used to rank hypotheses. S0 sensitivity is reported alongside the full set, not substituted to obtain a preferred result.

![Action-response geometry versus success](figures/05_response_geometry_vs_deployment.png)

### What the paired view actually shows

- **C7:** small red W2 and high red success are compatible with an invariance-based account for this model.
- **S7 versus D7:** red W2 is0.957 versus1.110, yet seed100 success is76% versus4% and five-seed means66.8% versus12.0%. W2 alone does not explain that large behavioral separation.
- **S0 versus S7:** centered W2 is almost identical (0.834/0.836), while seed100 red success is22%/76%. Centering is not a universal solution, and low-dimensional/low-rank summaries do not identify useful information.
- **SNP5:** S7 has the largest measured W2(0.245) and lowest success of the three(68%), whereas D7/C7 have0.176/0.138 and76%/74%. This supports checking a possible association, but the D7/C7 ordering is not monotonic and there are only three model points. The new OOD repetitions are still a separate ongoing study.
- **Real L:** normalized full-space W2 values are similar (1.111/1.077/1.128 for D7/S7/C7), with success78%/78%/74%. This combines geometry/dynamics and state-visitation shifts; it is not a clean visual-invariance test.

The useful next question is **which measurements explain success differences beyond baseline competence and training condition?** Candidate variables include task-relevant readout quality, action-response fidelity, goal-cost ranking, proprio contribution and adaptation. Across-model association cannot separate them. The new joint-training seeds can provide additional trained representations; future analysis should preserve pairing by seed/model and use prespecified metrics rather than select the best-looking correlation after red inspection. A task-level explanation additionally needs geometry and outcome measurements on matched deployment states/tasks.

### Data and validation

[Red joined table](geometry_deployment_red.csv), [shape/noise joined table](geometry_deployment_shape_noise.csv), [action-geometry joined table](geometry_deployment_action.csv), [all descriptive correlations](geometry_deployment_correlations.csv), [reproduction script](build_geometry_deployment.py). Sources are recorded with hashes in geometry_deployment_sources.json. Joins require unique model/condition/planner/adaptation keys and verified completion markers. Original geometry/deployment measurements remain unchanged; no new model inference, training or deployment was run for this addition.

## H3 follow-up: magnitude, variance and common-location error

[New cache-only analysis and two figures](../h3_magnitude_variance_2026-12-05/RESULTS.md) separates response direction, per-action magnitude error, candidate variance/covariance and common centroid error. On red, D7 amplitude/variance ratios are2.110/4.671; S7 1.045/1.099; C7 1.027/1.060. C6 also has approximately correct scale (0.955/0.921) but lower cosine0.512 and seed100 success36%. Increasing predicted spread is not supported: TRAIN-normalized predicted variance has Spearman−0.050 with success across9 fixed models.

Variance is invariant to a common translation, and covariance can remain identical after action permutation. The new report therefore includes exact magnitude/direction and centroid/response error decompositions, goal-relative cost terms, default references and counterexamples. These are descriptive associations using15-start visual banks and separate50-task deployment cohorts, not causal or independent-training-seed evidence. D0 remains the performance baseline but has no audited H3 bank in this comparison.

## December6 rank-origin analysis

[Three new chapters and figures](../rank_origins_2026-12-06/README.md) analyze113 Medium epoch caches, local/pooled fixed-history PushT action covariance, paired appearance components and matched physical probes. Medium C7 rank increases7.99→23.08 while prediction improves; its0/7 contrast is objective-confounded. PushT C6→C7 color-averaged rank falls93.51→27.76 while red block readout/action fidelity improve. D6→D7 is an adverse red contrast. This does not support universal low-rank causality or pure color-nuisance removal. No new training, inference or deployment was run.
