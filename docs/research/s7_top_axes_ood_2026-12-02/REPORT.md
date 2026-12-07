> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# S7 leading-axis transfer: default, red, salt-and-pepper and real L

December 2, 2026, America/New_York. Frozen S7 epoch 5, one encoder-training seed. New CPU inference and fixed readout analysis; no encoder/predictor training, adaptation or planner deployment was launched.

**Result:** keeping the leading 16 default-state PCs helps S7's default-trained **block-position probe on red**, but hurts that probe on default, SNP1, SNP5 and real L. This is a domain- and target-dependent transfer effect, not a general advantage of discarding the tail. Lower projected latent prediction error also does not guarantee more accurate physical readout.

## 1. What did the earlier “top axes helped red” result measure?

The earlier [head/tail analysis](../head_tail_tradeoff_2026-12-02/REPORT.md) measured linear readouts, fixed-bank goal scores and latent errors separately. In its 128-window / 21-trajectory validation cohort, S7 block-position error was:

| Original cohort, reused | Top16 RMSE | Full384 RMSE |
|---|---:|---:|
| Default | 24.19 px | **10.68 px** |
| Red | **57.72 px** | 80.51 px |

The **same full representation that transfers poorly to red is substantially more useful on default**. This did not establish that a top16 closed-loop planner had higher success. The original numbers and all rank curves are preserved in `reused_original_probe_curves.csv`, explicitly labelled as reused data.

Top16 contains **94.81% of S7's TRAIN/default state variance**. Removing the remaining 5.19% is not automatically harmless. State variance fraction is different from transition energy, information content or goal-cost weight.

## 2. New matched comparison across five conditions

We kept the original PCA, TRAIN/default fitting data and target-specific ridge choices unchanged. New frozen inference uses the audited replay bank: **270 windows from 15 independent trajectories per condition**. Default, red, SNP1 and SNP5 share exactly the same T physical states, actions and labels. L uses an actual L-shaped object's replay and its own physical labels. It changes geometry and dynamics, not just pixels.

This replay cohort differs from the original 128-window probe cohort; consequently the absolute default/red numbers differ. They are not revised estimates of the old table. They are a second diagnostic on previously studied replay trajectories, not an untouched research test set.

Primary endpoint: block XY Euclidean RMSE; lower is better.

| Condition | Top16 | Full384 | Top16 − full, paired conditional 95% interval |
|---|---:|---:|---:|
| Default | 26.27 px | **10.33 px** | +15.94 [+9.75, +22.30] |
| Red | **60.43 px** | 75.83 px | −15.40 [−24.39, −5.42] |
| SNP1 | 27.10 px | **16.27 px** | +10.83 [+3.68, +18.22] |
| SNP5 | 29.50 px | **19.95 px** | +9.55 [+1.80, +18.27] |
| Real L | 58.29 px | **29.88 px** | +28.41 [+12.84, +45.17] |

The red-only direction of the top16 advantage persists on this replay cohort. Default/SNP/L prefer full features for this state readout. This is consistent with useful information outside the leading axes and a color-dependent readout-transfer problem; it does not identify every tail axis as useful or prove color information is localized exclusively in the tail.

![Primary block-position comparison and paired contrasts](figures/primary_block_readout.png)

## 3. More axes do not improve every condition monotonically

All ranks below were fixed in the protocol; these curves are descriptive, not an OOD-tuned rank recommendation. Each readout retains its original TRAIN-only CV alpha.

| Available axes | Default | Red | SNP1 | SNP5 | Real L |
|---|---:|---:|---:|---:|---:|
| Top4 | 58.45 | 71.72 | 58.98 | 59.51 | 106.03 |
| Top8 | 37.39 | 66.09 | 37.23 | 38.96 | 68.81 |
| Top16 | 26.27 | 60.43 | 27.10 | 29.50 | 58.29 |
| Top32 | 17.24 | 56.29 | 18.62 | 21.30 | 41.69 |
| Top64 | 12.73 | 85.21 | 19.58 | 27.38 | 33.22 |
| Top128 | 10.45 | 72.89 | 16.25 | 20.18 | 29.66 |
| Full384 | 10.33 | 75.83 | 16.27 | 19.95 | 29.88 |

Values are block-position RMSE in pixels. Top128 approaches full on default/noise/L, while top16 removes too much useful state-readout capacity. Red is nonmonotonic: including more axes can worsen the default-trained decoder's transfer. The empirical red minimum at top32 is **not** a validated optimal rank. Limited fitting data, regularization and appearance-dependent coordinates all affect these curves.

The previous [red-calibration follow-up](../predictor_friendliness_2026-12-02/S7_C7_PREDICTOR_FRIENDLINESS.md) showed that a red-trained linear readout can recover substantial S7 block-position accuracy. Taken together, the results support a distinction between **physical information being present** and **a default-trained readout continuing to interpret it correctly**. Its oracle numbers use another cohort and are not mixed into this table.

## 4. Movement, rotation and action give different answers

The following readouts use **observed** next−current visual latents. Action reconstruction here is a linear probe, not S7's trained inverse head. No predicted-latent action decoding is used to claim independent action information.

| Condition | Block displacement RMSE, top16 / full | Action MSE / TRAIN-mean constant, top16 / full |
|---|---:|---:|
| Default | 9.50 / **7.02** px | 0.425 / **0.238** |
| Red | **14.31** / 21.68 px | 0.661 / **0.379** |
| SNP1 | 10.10 / **9.21** px | 0.446 / **0.270** |
| SNP5 | **10.56** / 11.21 px | 0.453 / **0.306** |
| Real L | 10.89 / **9.59** px | 0.449 / **0.255** |

Full features help action readout in **all five conditions**, including red. SNP5's small observed-motion advantage for top16 is uncertain: top16−full is −0.65 px, interval [−1.82, +0.42]. The analogous intervals for SNP1 and L also cross zero. The default and red displacement differences are clearer on this cohort. Bold entries indicate numerical order, not significance tests.

Rotation gives another caution. Observed-Δz rotation MSE divided by a TRAIN-mean constant is top16/full **0.905/15.441 on red**, **0.837/1.601 on SNP5**, and **1.072/3.335 on L**. Removing axes can prevent a large transfer error while still offering little or no improvement over a constant. A large relative gain does not imply accurate rotation encoding. Full values and rank curves include sin/cos orientation and raw wrapped-increment targets separately.

Applying the same observed-delta-trained readouts to **predicted** deltas gives block-displacement top16/full errors of default 9.45/6.52 px, red 13.09/17.13 px, SNP1 9.81/6.94 px, SNP5 10.32/7.56 px and L 10.42/8.76 px. These are auxiliary decoded prediction errors, confounded by physical-readout transfer. Predicted deltas yielding smaller error than observed deltas can reflect smoothing/shrinkage; they do not imply a predictor knows more physics than the actual encoder target.

![Rank curves for state, observed motion, action and decoded prediction](figures/rank_transfer_curves.png)

## 5. Lower latent error does not imply a more useful representation

We project the original frozen predictor's output and target for measurement; we do **not** train a compressed predictor or replace its rollout dynamics. For each band, prediction/copy is prediction squared error divided by the squared error of copying the current latent, in that same band.

| Condition | Prediction/copy, top16 | Prediction/copy, full | Actual transition energy retained by top16 |
|---|---:|---:|---:|
| Default | 0.022 | 0.032 | 88.05% |
| Red | 0.145 | 0.186 | 58.60% |
| SNP1 | 0.074 | 0.096 | 86.01% |
| SNP5 | 0.133 | 0.168 | 83.83% |
| Real L | 0.134 | 0.161 | 82.84% |

Top16 has a smaller normalized latent error in every condition, yet worse block-position readout in four conditions and worse action readout in all five. These ratios have different projected targets/denominators, so they are not equal-difficulty prediction tasks. The omitted transitions may include both useful signal and nuisance sensitivity. **“Easy for the current predictor” and “sufficient for physical readout/control” must be evaluated separately.**

The fraction of state squared distance from the TRAIN/default mean lying in top16 is 94.87% on default, 93.51% on SNP1, 90.58% on SNP5, 90.89% on L, but only 44.34% on red. This quantity includes mean shift; it is not centered validation variance or information fraction. Red also puts much more realized transition energy outside top16 than the other conditions. This describes a different geometric perturbation, not proof that tail features are inherently harmful.

![Projected prediction error, retained transitions and rotation controls](figures/prediction_and_retained_information.png)

## 6. Contact and the meaning of the L result

The main position-readout direction is the same within contact and noncontact subsets. For real L, top16/full position RMSE is 54.85/31.50 px during contact and 58.99/29.52 px without contact. For red, top16 helps in both subsets: 59.79/77.44 and 61.51/73.02 px. These are descriptive subsets, not randomized contact interventions.

T conditions contain 170 contact and 150 moving windows out of270; real L contains only47 contact and41 moving windows. Contact in L occurs in11 of15 trajectories. The same initial task/action sequence does not produce the same motion distribution after the shape change. Therefore cross-condition error magnitudes cannot isolate appearance robustness, and a small L motion error can partly reflect less movement. `head16_full_strata.csv` supplies all contact/noncontact and moving/nearly-stationary counts and errors.

## 7. Planning evidence: reuse it without mixing protocols

The existing frozen H3 bank has15 starts and31 candidates per start after excluding the exact-goal candidate. The following values are **reused goal-cost sensitivity results**, not new deployments. Top-k projects only the visual scoring term and preserves the native proprio term and visual normalization; this also changes the effective visual/proprio balance.

| Existing H3 top-five physical regret ↓ | Default | Red |
|---|---:|---:|
| Full native | 0.273 | 0.389 |
| Top16 visual + native proprio | 0.293 | 0.437 |
| Top64 visual + native proprio | 0.273 | 0.365 |

Top16 does not improve this planning proxy. Top64 has a small numerical red gain, but its paired difference from full is −0.024 with interval [−0.123, +0.062]; that does not establish a repeatable gain. No matched top-k SNP/L candidate banks or top-k closed-loop runs were produced in this follow-up. Do not transfer a probe benefit into a deployment-success claim.

Existing **full-model** CEM adaptive-ON success, checked against completion identities and task logs:

| Condition | Success | Top-k closed-loop result |
|---|---:|---|
| Default | 47/50 (94%) | Not measured |
| Red | 38/50 (76%) | Not measured |
| SNP1 | 41/50 (82%) | Not measured |
| SNP5 | 34/50 (68%) | Not measured |
| Real L | 39/50 (78%) | Not measured |

These full-model success rates remain useful context, but they come from50 planning tasks rather than the270 replay windows. Prior S7 adaptive-OFF default/red results are in the predictor-friendliness report. No new GPU job was needed for the present analysis.

## 8. Implication for the hypothesis

The evidence does not refute the broader idea of finding a useful, predictor-compatible set of directions. It **does** argue against defining that set simply as the leading16 variance PCs or expecting a single cutoff to improve all shifts. Low-variance directions can help default/noise/shape readouts and action information, while the default-trained physical decoder's use of additional directions can be fragile under red.

A precise next question is which directions remain **both task-informative and interpretable under a shift**, rather than which directions merely have high variance or low latent error. The existing red-calibration evidence, full-feature action readouts and the new five-condition comparison are complementary constraints. A learned or selected subspace would need TRAIN-only selection, matched capacity/regularization, new evaluation data and separate native-metric control tests before any robustness claim.

## Audit and reproducibility

- Original S7 checkpoint SHA256: `9f0608af861b76b874d0be12ef898ec67eaa0631f358e7791195b5daa2ae0449`; checked before and after inference. Source/config/replay/cache hashes and all evaluation trajectory/transition IDs are in `extraction_manifest.json`.
- PCA and readouts reuse256 TRAIN/default windows from the original study. TRAIN and validation IDs belong to separate dataset-split namespaces. Exact TRAIN pairs and original128 validation pairs are in `analysis_manifest.json`.
- Original target-specific alphas were reused from grouped TRAIN-CV (seed20261228, grid1e−4 through1000). PCA was refitted inside that earlier CV; no new OOD fitting or rank selection. Full-feature scalar RMS is shared across head/tail/full; no per-axis whitening. Full/tail include the orthogonal complement and training nullspace;256 observations cannot identify384 nonzero-variance PCs.
- All130 original S7 condition/target/band readouts reproduce to less than1e−5 px/radian/unit tolerance. No raw latent vectors are published. L replay source hashes match the audited robustness suite; exact-pose rendering reindexes shapes without stepping physics.
- SNP1/5 use the deployment implementation, with .01/.05 density for **each** salt and pepper draw. Overlapping random pixel draws mean those are not exact final corrupted-pixel fractions. Fixed diagnostic episode seeds are used; only one noise realization per trajectory/condition is tested.
- Intervals use10,000 paired resamples of15 physical trajectories, seed20261247. Windows remain within trajectories. Intervals condition on the frozen encoder/PCA/probes, omit training and hyperparameter uncertainty and multiplicity adjustments, and do not replicate encoder training. All primary top16 contrasts were specified before the new extraction.
- New output:455 readout cells, full/top/tail rank sweeps, paired contrasts, per-trajectory error sums, stratified diagnostics,65 band-energy cells and three figure pairs. Six validation tests pass. Plot-data selections are checked for complete rank coverage; figures were visually inspected.
- CPU extraction took about70seconds, analysis about6seconds; plotting/audit/documentation excluded. Active GPU training and existing queues were untouched. Existing reports/checkpoints were preserved.
- Scripts expect restored private caches and the original analysis/live-project layout. GitHub contains derived evidence and source, not weights/datasets. Reproduction order: `extract.py`, `analyze.py`, `summarize.py`, `reuse_deployments.py`, `test_analysis.py`; use the project environment, CPU thread limits2 and the live project on PYTHONPATH. Extraction refuses existing unverified caches rather than overwriting them.
