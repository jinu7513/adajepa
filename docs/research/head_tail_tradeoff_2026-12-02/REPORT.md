> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Head and tail: complementary content, transfer, and decision weights

December 2, 2026. Frozen checkpoint/cache analysis; no new training or deployment was launched for this report. Existing authorized GPU jobs continued.

## What the new evidence supports

C7 needs information beyond its leading variance PCs for accurate physical readout. At a split of 16/368 axes, the head explains **77.35% of train/default state variance**, yet red block-position readout error is **47.01px from the head, 69.96px from the tail, and 15.33px from the full representation**. Observed block-motion and action readouts also improve when both parts are available. This is evidence for complementary linearly accessible content under this protocol, not proof of a special nonlinear interaction or of the predictor's causal reliance on every tail axis.

However, there is **no established best head/tail ratio**. Optimizing a split and score weight on default fit starts did not reliably improve C7 or S7 on held-out starts. S7 additionally shows that useful default information can fail to transfer through the same linear readout under red. The defensible research question is therefore about **task content, transfer stability, and predictor fidelity jointly**, rather than maximizing tail energy or enforcing a fixed dimensional split.

D=default-only appearance; S=same random input/target color per window; C=different random input/target colors. Bits: residual1, inverse2, SIGReg4. All source encoders are one training seed at epoch5. These observations do not replace the D7→S7 domain-randomization comparison or establish that cross-color pairing is necessary.

## 1. Three different meanings of a ratio

For a train-fitted orthogonal basis U, split at k:

- **Dimension ratio:** k head axes and 384−k tail axes. k16 means 4.17% versus 95.83% of coordinates.
- **Energy ratio:** the fraction of state variance, realized transition energy, or goal-cost energy carried by each part. These are different quantities. A head with few dimensions can contain most energy.
- **Decision coefficient:** the weights applied to projected goal errors. This does not directly specify either dimensional or energy ratio.

Let H=||U_k^T(p−g)||²/384 and T=(||p−g||²−||U_k^T(p−g)||²)/384. We evaluate the visual score `2α H + 2(1−α) T`; α=.5 exactly recovers full visual MSE. α=0 is tail-only, α=1 is head-only. Proprio cost is unchanged when included.

The calibrated score is `gain × [αH+(1−α)T] + proprio`, with `gain=(mean_fit H+mean_fit T)/(α mean_fit H+(1−α) mean_fit T)`, using default fit starts only. This matches the **mean** visual contribution to the native mean on the fit set; it does not match its variance, per-start distribution, or held-out mean. A separate uniform visual-gain control is therefore also reported.

For example, C7 fold2 selected α=.125 in a predicted-effect basis at k32, yet the head supplies **90.7% of the fit weighted visual cost**. Calling that an “87.5% tail representation” would be wrong. See `selected_weight_interpretation.csv`.

## 2. What information is in each part?

Seven complete feature-cache models: C5/C6/C7/D7/S0/C0/S7. Train256 physical windows, validation128 windows from21 trajectories. Fit state PCA on default training data. Refit PCA inside each of three train-trajectory folds for ridge selection. Use a common full-feature RMS across head/tail/full within each fit, with no per-axis whitening. Choose ridge separately for each target from 1e−4 through1000, using TRAIN CV only. Fit readouts on default; evaluate the identical readout on default and red. A full orthogonal completion ensures that “tail” includes all 384−k coordinates, including the training nullspace.

State readouts predict blockXY and sin/cos angle. Transition readouts use **observed temporal next−current latents**, not predictor outputs, to decode block displacement, wrapped rotation, or normalized10D actions. Action readout here is neither the trained inverse head nor proof that the predictor uses action. The physical-delta cohort also includes stationary windows; contact-specific claims are not made.

### Red, split at16

|Model|Block position head / tail / full, px|Observed block displacement head / tail / full, px|Action NMSE head / tail / full|
|---|---:|---:|---:|
|C6|48.97 /58.15 /29.56|12.73 /12.84 /11.72|.853 /.679 /.349|
|C7|47.01 /69.96 /15.33|12.57 /12.88 /7.37|.469 /.507 /.258|
|D7|64.02 /83.39 /38.92|11.84 /15.00 /11.10|.632 /.832 /.445|
|S7|57.72 /87.00 /80.51|15.04 /15.85 /20.39|.623 /.609 /.328|

Position/displacement values are Euclidean RMSE; action NMSE is MSE divided by error from predicting the train-mean action. Below1 beats that constant baseline. The action denominator is common to all bands of a matched model/color/target comparison.

C7 full-minus-head16 normalized MSE differences have conditional trajectory-bootstrap intervals: block position **−.295 [−.411,−.198]**, displacement **−.560 [−.864,−.333]**, action **−.211 [−.338,−.116]**. In contrast, wrapped block rotation shows essentially no difference, **−.00016 [−.413,.797]**. These are 5,000 paired21-trajectory bootstrap draws with probes fixed; they omit probe-fit/encoder uncertainty and multiple-testing corrections.

![Head/tail readouts](figures/head_tail_information.png)

### C7 does not have one natural cutoff for every target

|Available axes|Train/default state variance|Red block position RMSE, px|Red block displacement RMSE, px|Red action NMSE|
|---|---:|---:|---:|---:|
|Top16|77.35%|47.01|12.57|.469|
|Top32|97.92%|19.00|8.22|.263|
|Top64|99.69%|17.70|7.56|.206|
|Top128|99.97%|15.48|7.23|.258|
|Full384|100%|15.33|7.37|.258|

These validation curves describe where information is accessible to this finite-sample ridge probe. They do not select a deployable compression rank. Top64 beating full on action can reflect regularization/generalization and is not evidence that discarding all other axes will improve the world model. Even the apparently tiny variance after32 is not automatically irrelevant.

### S7: content and transfer are different

S7's full block readout is **10.68px on default but80.51px on red**. Head16 is24.19→57.72px. The same full readout is valuable on default and fragile on red. Yet S7's full action readout on red is better than either band alone, and its previously measured red planning remains useful. Thus a failed default-trained physical probe does not establish that physical information vanished, or that all tail information is noise. Appearance-dependent coordinate relationships, finite-sample conditioning, and readout transfer are candidate explanations, not established causes.

![Default-to-red readout transfer](figures/default_red_transfer.png)

## 3. Is tail information predicted accurately?

Using the corrected15-start H3 candidate bank, center actual and predicted endpoint latents across32 candidate actions within each start. Split those action-relative responses in train/default state PCA. The table uses **ratios of summed energies across starts**, not averages of individual ratios. It is separate from temporal-window probes and the31-candidate decision analysis below.

|Model|Actual response energy in head16 / tail|Prediction error / actual energy, head / tail|Color-induced response deformation / actual red energy, head / tail|
|---|---:|---:|---:|
|C6|22.67% /77.33%|.587 /1.000|.342 /.742|
|C7|64.90% /35.10%|.328 /.659|.054 /.095|
|D7|56.39% /43.61%|3.325 /4.094|2.508 /2.049|
|S7|55.30% /44.70%|.525 /.715|.444 /.702|

C7's tail carries about35% of realized candidate-response energy and is less accurately predicted than its head, but its normalized error remains lower than D7's. D7 is inaccurate in **both** bands; reallocating a scalar weight cannot be assumed to repair its representation/prediction mismatch. Relative color deformation is larger in S7 than C7 in both bands, while S7 can still make useful choices.

The color quantity removes each start's candidate-mean shift: it measures appearance interaction with the action-relative response, **not total color displacement**. Read it alongside the earlier Wasserstein report, which includes mean offsets. Likewise, an energy ratio is not a fraction of causally useful information.

![Band response fidelity](figures/band_response_fidelity.png)

## 4. Does changing the split or weight improve decisions?

Nine frozen checkpoints: C4/C5/C6/C7/D6/D7/S0/C0/S7. D0 has no matched endpoint cache in this bundle and is not silently substituted. Search three bases (train/default state PCA, actual-effect PCA, predicted-effect PCA), k4/8/16/32/64/128, and α0/.125/.25/.375/.5/.625/.75/.875/1. Effect bases are fitted on10 default starts in each outer fold; evaluate5 held-out starts, for three folds. State PCA instead uses the separate256 training states, so basis comparisons do not hold fitting-data budget equal.

Select basis/k/α on **default H3 top5 physical-proxy regret** of10 fit starts. The physical proxy is `||agentXY−goal_agentXY||²/400 + ||blockXY−goal_blockXY||²/400 + (wrapped_angle_error/(π/9))²`; it is a derived evaluation proxy, not the native training loss. Regret subtracts the physical top5 oracle mean within the same bank. The exact-goal-generating candidate0 is excluded, leaving31 candidates and15/15 feasible starts. Tied scores receive uniform expected elite membership. Transfer the chosen configuration to paired red and to H1 (32 candidates; only7/15 feasible). No red score selects a configuration.

Primary calibrated+proprio results, standard empirical fit minimizer:

|Model|Default native → selected|Red native → selected|Red selected−native, conditional95% interval|Red selected uniform-gain control|
|---|---:|---:|---:|---:|
|C7|.265→.440|.405→.430|+.025 [−.022,+.083]|.405|
|S7|.273→.293|.389→.474|+.085 [−.028,+.215]|.308|
|D7|.265→.289|3.757→3.877|+.121 [−.263,+.591]|3.764|

Lower is better. These are **fixed-bank decision metrics, not deployment success rates**. There is no consistent benefit from the searched split/weight policy. C7 actually worsens on held-out default starts: +.176 [.031,.368], illustrating selection overfit with only10 fit starts. A one-SE improvement guard weakens several changes but does not establish a gain: red C7 .410, S7 .424, D7 3.875. The guard is a heuristic, not a significance or multiple-comparison correction.

Selections are unstable. C7's three folds choose predicted-effect k8 α1, actual-effect k8 α.375, and predicted-effect k32 α.125. S7 chooses state k16 in all folds, but α.125,.125,1. That is insufficient to recommend one head/tail weight. The uniform-gain comparison also shows why a favorable curve must be checked against changing the balance between vision and proprio alone.

![Held-out policy changes](figures/heldout_policy_selection.png)

![Weight sweep](figures/cost_weight_sweep.png)

The sweep is descriptive. Choosing the best red cell after viewing this figure would use the evaluation domain for tuning. Bootstrap intervals use10,000 paired-start draws **conditional on the three fitted policies**. Outer-fold predictions share training starts, so these intervals do not capture model-selection/basis uncertainty. All trajectories have already been examined in earlier studies; these are held-out parameter-selection folds, not a newly untouched research test set.

## 5. How to refine the hypothesis and choose the next experiment

A supported formulation is: **low-variance directions can carry complementary task information, but their contribution depends on whether that information remains interpretable under appearance shift and is predicted faithfully.** C7 supports complementary content and transfer; S7 and D7 prevent the stronger claim that every useful model must have an invariant tail or one common spectrum shape. The broader hypothesis of compact, predictor-usable organization remains open.

Before changing the training loss, prioritize:

1. **Distinguish transfer failure from absent content.** Keep a fixed default PCA and compare a default-only readout with one trained on all three TRAIN colors, grouping paired physical windows in CV. Red stays held out. If S7's tail becomes useful, a default-only decoder was an important bottleneck. This follow-up has not been run here.
2. **Measure conditional content by physical regime.** Separate block translation, rotation, approach and contact using audited labels. Evaluate what the tail adds after the head on independent trajectories; the current full-versus-band probes are an initial linear diagnostic, not a general conditional-information estimator. Do not assume the tail specializes in contact from its low variance.
3. **Test predictor use with controlled training.** Use the already running frozen-encoder×fresh-predictor experiment to separate encoder content from predictor fit. If later testing head/tail predictor branches, preserve encoder targets, total capacity, training budget and visual/proprio scale; select rank and loss weights using TRAIN validation. The present scalar metric sweep changes the goal score, not learned dynamics.
4. **Validate a small preselected set in closed-loop planning.** First require repeatable improvements on new starts and additional encoder seeds. Current results do not justify launching a large head/tail planner search or choosing a universal16/368,32/352, or70:30 rule.

A useful future split may follow physical predictability and transfer stability rather than state-variance order alone. That remains a method proposal. This report does not optimize such a learned subspace and does not claim a new state of the art.

## Audit and reproducibility

- Source protocol: `PROTOCOL.md`, written before this computation. Nine-model decision analysis completed in about87CPU seconds; seven-model probes in about6seconds (cached features; preprocessing/plotting/documentation excluded).
- Existing endpoint/bank SHA256 identities and PCA source manifest checked before reuse. Native score parity max error is recorded in `manifest.json` and is below1e−5. The earlier corrected live-color physics replay audit is reused by exact cache identity; no new simulator replay was needed.
- Six focused tests pass: native anchor/calibration, held-out-loss exclusion from selection, tied elites, complete head+tail energy decomposition, dual/primal ridge parity, and uniform-gain indexing. `validation.json` records the run.
- `physical_action_probes.csv` contains910 rows; `probe_per_trajectory.csv.gz` supports uncertainty reconstruction without publishing latent vectors. `probe_paired_contrasts.csv` has840 contrasts. `grid_summary.csv.gz` has17,496 fixed-configuration rows. Derived per-start data and full band signals are published compressed where large.
- Frozen feature extraction, endpoint inference and the original PCA bases are private artifacts. Source scripts preserve original workspace paths for provenance. Restore the documented analysis layout and those matching private artifacts before recomputation; the public repository alone does not contain weights/data/latent caches. Scripts import the included `metrics.py` fallback or the matching earlier analysis module.
- All new computations are CPU-only. No live training source, queue lock, or GPU allocation was changed.
