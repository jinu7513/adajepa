> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Protocol, uncertainty and evidence details

This appendix accompanies [the compact report](S7_C7_PREDICTOR_FRIENDLINESS.md). Numeric data and new figures are additive. All old reports and checkpoints remain unchanged. The initial protocol and done/missing audit were written before computation; see `PROTOCOL.md` and `AUDIT_INVENTORY.md`.

## Cohorts, identities and split discipline

A1/A2 use S7/C7 cached P2 features: 256 TRAIN/default windows and 128 paired validation/default-red windows from 21 physical trajectories. The encoder state is at window start +10, observed next state at +15. State-array labels were checked against cached block XY/angle. TRAIN and validation episode numbers have separate namespaces; equal numeric IDs across splits do not mean equal trajectories. No raw feature vectors, weights or private logs are published.

Outer grouped cross-fitting uses seed 20261240: three held-out sets of 7 trajectories; each fit uses the other 14. Their calibration/test window counts are 86/42, 88/40 and 82/46. Every validation state is tested once. Inner three-fold CV uses only each calibration fold, seed 20261241 + outer-fold index. Complete TRAIN pairs, calibration/test pairs, trajectory IDs and inner validation IDs are in `calibration_manifest.json`. The same partitions are used for S7/C7 and all alignment controls.

These are trajectory-held-out calibration tests, **not a previously untouched research dataset**. The validation cohort has informed earlier analyses. Three outer folds share calibration data; the inference caveat below matters.

The candidate study uses the original 15 independent validation starts and physical banks, separate from the 128-state probe cohort. Each horizon has 32 action candidates per start. H1 uses all32; H3's primary ranking pool excludes the known exact-goal candidate (31 remain). Candidate-centered response diagnostics use all32 and are labelled separately. H1 has 7 reachable and 8 unreachable starts; H3 has 15 reachable starts. Candidate counts, state-pair counts and repeated seeds are not independent sample sizes.

Only cached corrected exact-pose states are used; source and bank hashes were verified against the prior audited subspace manifest. Invalid color-counterfactual-v1, stale-pose-v3 and legacy rendering results are excluded. The historical `20261201_v1/s7_off` **deployment directory name** is not a reference to invalid counterfactual-v1 rendering: these are actual closed-loop default/red rollouts with completion identities.

## Readouts, alignment and units

Ridge fitting centers input and target, divides input by one scalar feature RMS, and uses an unpenalized intercept. No axis-wise whitening. The objective is summed squared error plus alpha times squared coefficient norm. Candidate alpha grid: 0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000. Grouped CV uses normalized target-coordinate squared error, with training-fold scales, selecting separately for block XY, sin/cos angle and agent XY. Folds receive equal weight. Selected alphas and all CV scores are stored; test labels never select hyperparameters.

The original TRAIN/default probes retain their published P2 alpha; reconstructing them is not a new hyperparameter search. Their default and red physical errors match published P2 values to less than 0.002 px tolerance (`reused_probe_parity.csv`). All original alphas in these full-feature fits are 1. Calibration/default→default and calibration/default→red use the same calibration physical states and sample count as calibration/red→red. These controls show the cost of a much smaller fitting set.

- **Position RMSE (px):** sqrt(mean squared Euclidean XY error), not mean Euclidean distance or per-coordinate RMSE.
- **Sincos error:** Euclidean error in [sin(theta), cos(theta)]; angle MAE in degrees is also provided. These are different quantities.
- **Probe normalized MSE:** total squared error divided by the total squared error of a constant TRAIN-mean target predictor on the same test states. One is the constant baseline, not perfect prediction.
- **Prediction/copy:** prediction squared error divided by copying current visual latent z as the next latent, using the same model/color/windows. A value below one beats copying; denominator scale and target information can differ across encoders.
- **Candidate response:** subtract each start's mean over candidate endpoints from predicted and actual visual embeddings, then compare. This removes a start-level offset, not necessarily appearance-dependent geometry.

Alignment maps red→default **within each encoder**, fitted only to paired calibration states:

1. Translation: subtract calibration red mean, add default mean.
2. Orthogonal Procrustes plus translation: unconstrained orthogonal map (reflections allowed), no scale fit. Full dimension is 384, cross-covariance rank only 78–84. Null-space completion is underidentified; independent-state generalization is measured, not assumed.
3. Affine ridge: same scalar input normalization and grouped calibration-only CV; objective for alpha selection is paired default-embedding error with a single output RMS. No physical test labels enter this map.

Paired correspondence is sqrt(mean ||aligned red − default||²) divided by the radius sqrt(sum TRAIN/default coordinate variances). The normalizer is fixed within each encoder, not a shared semantic scale. It is paired error, not Wasserstein distance. Raw / translation / orthogonal / affine values are S7 0.957 / 0.865 / 0.367 / 0.252 and C7 0.183 / 0.174 / 0.306 / 0.283.

Within each test fold, query distance rankings compare latent Euclidean distances with physical agent XY, block XY, wrapped angle and their threshold-normalized combined distance. All neighbors from the query's own trajectory are excluded. Aggregate query Spearman values and fold ranges are stored in `query_distance_summary.csv`; do not count individual state pairs as independent. Translation and orthogonal maps preserve red within-color distances algebraically, so unchanged rankings under these maps are a numerical check, not extra evidence of physics. Affine maps can change rankings.

## Uncertainty

A1/A2 use 10,000 paired resamples of the 21 validation trajectories, seed 20261245. Windows within a sampled trajectory stay together; the aggregate RMSE is window-weighted. These intervals are **conditional on fitted maps/readouts**. They omit map/CV refitting, shared-calibration dependence across outer folds, and encoder-training uncertainty. They are descriptive uncertainty for the cached cohort, not a fully nested population test.

New candidate contrasts use 10,000 paired resamples of the same independent starts, seed 20261243. H1 reachable/unreachable and contact strata use their own start counts. Phase sample sizes are contact 6, free 5 and near 4. Candidate results are descriptive with one trained encoder per model; phases are starting-state categories, not randomized interventions on contact. Existing within-model pathway contrasts are reused from `projection_paired_contrasts.csv` instead of recomputed.

The new completed ON/OFF summary uses 10,000 paired task resamples, seed 20261246, with 50 matching task IDs and the same checkpoint/target hash, horizon, seed and replan limit. No claim of ON/OFF equivalence follows from a wide interval containing zero.

## Reachability and contact controls

Reaggregation of existing full-native red top-five physical regret; lower is better. Native selection remains visual MSE + proprio MSE. Physical regret is selected mean physical cost minus the best achievable mean cost of five candidates in the same pool.

| Horizon / stratum | Starts | D7 | S7 | C7 |
|---|---:|---:|---:|---:|
| H1 all | 15 | 5.935 | 8.455 | 8.852 |
| H1 reachable | 7 | 1.862 | 1.298 | 1.322 |
| H1 unreachable | 8 | 9.498 | 14.717 | 15.441 |
| H3 all = reachable | 15 | 3.757 | 0.389 | 0.405 |
| H3 starting contact | 6 | 3.440 | 0.351 | 0.387 |
| H3 starting free | 5 | 6.356 | 0.534 | 0.560 |
| H3 starting near | 4 | 0.982 | 0.266 | 0.239 |

H1 overall D7 regret is numerically lower than S7/C7, while reachable H1 and H3 reverse that ordering. Regret remains relative to a possibly unsuccessful bank optimum on unreachable starts. It is not a success probability. Small contact strata do not establish a contact-specific mechanism. Full means/intervals and start IDs are in `candidate_strata_summary.csv` and paired S7−C7 intervals in `paired_candidate_contrasts.csv`.

Existing S7 H3 red visual-only minus full-native regret is +0.219, paired interval [0.026, 0.554]; proprio-only minus full is +0.229, interval [−0.091, 0.603]. Thus the native mixture improves over visual-only on this sample, while its advantage over proprio-only is uncertain. On reachable H1 S7, proprio-only regret is 0.277 versus native 1.298. These sensitivity controls cannot remove training-time coadaptation or establish independent causal pathway contributions.

## Agent, block and rotation: separate measurements

A3 existing full observed-Δz default-trained probes are reused from the head/tail study. In red, S7 block-displacement RMSE is 20.39 px and rotation normalized MSE is 17.00; observed-delta action normalized MSE is 0.328 (C7 0.258; D7 0.445). Relatively successful action decoding does not imply accurate physical displacement decoding. No decoding from predicted latents is used as evidence that action is independently accessible: the predictor receives action.

The missing **agent-displacement** probe was fit on the same 256 TRAIN/default windows with train-only three-fold trajectory CV, seed 20261244, then evaluated on the same 128 paired validation states. New agent XY displacement RMSE:

| Model | Default px | Red px | Red MSE / TRAIN-mean constant |
|---|---:|---:|---:|
| D7 | 4.52 | 30.27 | 0.380 |
| S7 | 4.72 | 18.24 | 0.138 |
| C7 | 5.23 | 8.72 | 0.032 |

This is a default-trained linear readout of **observed** changes, not physical prediction by the world model. Agent CV, selected alpha and TRAIN/validation window IDs are stored in `cached_diagnostics_manifest.json`.

We additionally split the physical costs of **the same native-selected candidates**, changing no candidate ranking. Agent/block translation costs are squared pixel errors /400; rotation cost is squared wrapped-angle error /(pi/9)². H3 red mean selected costs:

| Model | Agent translation | Block translation | Block rotation |
|---|---:|---:|---:|
| D7 | 3.052 | 1.034 | 0.391 |
| S7 | 0.734 | 0.285 | 0.089 |
| C7 | 0.728 | 0.294 | 0.103 |

These are component costs, not component regrets or simulator reward. S7's native-selected endpoints are useful for block and rotation as well as agent motion; this still does not identify which input pathway caused selection. See `selected_physical_components.csv` for every start/phase/pathway.

### Auxiliary decoded candidate responses: a failed transfer diagnostic

We reconstructed the original 256-state TRAIN/default endpoint ridge readout and applied it to both cached encoded-real endpoints and predicted endpoints. Visual coordinates were unscaled from native MSE coordinates by sqrt(384). Centering decoded physical endpoints across all32 actions gives an auxiliary response error. It is important to include encoded-real endpoints: otherwise decoder failure could be misattributed to the predictor.

| Red H3 pooled response RMSE | D7 encoded / predicted | S7 encoded / predicted | C7 encoded / predicted |
|---|---:|---:|---:|
| Agent XY, px | 328.46 / 174.87 | 346.76 / 242.00 | 333.35 / 226.29 |
| Block XY, px | 25.55 / 60.56 | 45.50 / 53.71 | 22.58 / 34.14 |
| Block angle sincos | 0.240 / 0.379 | 0.447 / 0.590 | 0.175 / 0.251 |

Here pooled RMSE is the square root of mean per-start MSE (all starts have 32 candidates), not the mean of per-start RMSE. These poor errors **do not establish absent physical information**. Even encoded-real endpoints fail this limited default-trained readout. A scope audit shows 203/480 H3 candidate endpoints (42.3%) put agent XY outside the nominal [0,512] image bounds; ranges are x [−401.23,981.97], y [−355.65,1060.26]. Out-of-frame agent information need not be recoverable from visual features. This is a property of the reused broad candidate bank, not a new renderer bug or reason to silently filter the published bank. Default→red and trajectory-distribution shift also affect block/rotation readouts. Predicted errors lower than encoded-real errors for agent motion do not imply “better than truth” physics; the decoder and candidate distribution limit that comparison.

`decoded_candidate_responses.csv` records per-start actual response energy and normalized error; `candidate_bank_scope.csv` records bounds/counts. No bank filtering, new simulation or claims of physical sufficiency are made from this auxiliary decoder. Existing latent action-response fidelity and real selected physical outcomes remain different, complementary diagnostics.

## Reproduction and verification

`calibration_manifest.json` and `cached_diagnostics_manifest.json` record input data/cache hashes, checkpoint/config identities, code hashes, complete window/trajectory indices and CV. `supporting_evidence_manifest.json` hashes reused CSVs, bank inputs, deployment logs/markers and implementation dependencies. `checkpoint_verification.json` confirms all three checkpoint SHA256 values by rereading the files. `SHA256SUMS` covers the new public deliverables.

New code is retained verbatim for audit. It expects the original analysis-directory layout and private caches listed in the manifests; the GitHub report directory alone is **not** a complete executable dataset. After migration, restore private data using the handoff's path mapping. In the original workspace, run with the project Python environment (numpy, scipy, pandas, torch, matplotlib), two CPU threads, in this order:

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python reports/predictor_friendliness_20261202/calibration_analysis.py
python reports/predictor_friendliness_20261202/cached_diagnostics.py
python reports/predictor_friendliness_20261202/summarize_calibration.py
python reports/predictor_friendliness_20261202/export_supporting_evidence.py
python reports/predictor_friendliness_20261202/test_diagnostics.py
```

The diagnostic computations take seconds on the available CPU after loading caches. This is not a runtime estimate for the proposed fresh-predictor study. Eight focused checks pass: known orthogonal recovery, underdetermined rank disclosure, ridge-grid parity, rigid distance invariance, wrapped angles, nested trajectory separation, original probe parity and native selection parity. Recomputed native regret matches the old value within 3.1e−6. Both new plots were visually inspected; the readout panels use identical axes. No GPU inference, encoder update, new loss or original report rewrite was performed.
