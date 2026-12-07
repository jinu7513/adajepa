> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Predictor-friendly representations beyond linear probing

December 2, 2026 (America/New_York). D7→S7 is the domain-randomization comparison; S7→C7 tests additional cross-color pairing. All three include residual prediction, inverse learning and SIGReg. This follow-up uses existing seed-0, epoch-5 checkpoints and corrected cached observations. **No new GPU job or world-model training was launched.**

**Main finding:** S7's failed default→red block-position probe substantially reflects readout transfer failure. A separately calibrated red linear readout recovers useful block position on disjoint trajectories. This supports an appearance-dependent coordinate explanation, but does not yet establish that a fresh predictor learns S7's representation easily.

Read this file first. Open [technical details](TECHNICAL_APPENDIX.md) for exact units, protocols and counterexamples; [inventory](AUDIT_INVENTORY.md) distinguishes reused results from new computation. Existing reports and checkpoints are preserved.

## 1. Does the bad red probe mean S7 has lost physical information?

**Not by itself.** The new diagnostic fits on 14 red calibration trajectories and tests on 7 different trajectories, repeated across three outer folds. All 128 cached validation states receive an out-of-fold prediction; the independent unit is 21 physical trajectories. Red fitting is an **oracle diagnostic, not zero-shot robustness or a deployed correction**.

Block XY Euclidean RMSE, pixels; lower is better:

| Readout / alignment protocol | S7 | C7 | Evidence |
|---|---:|---:|---|
| Original TRAIN/default → test/default | 10.68 | 9.43 | Reused, parity checked |
| Original TRAIN/default → test/red | 80.51 | 15.33 | Reused, parity checked |
| Calibration/default → test/default | 22.44 | 29.08 | New matched-size control |
| Calibration/default → test/red | 81.58 | 33.56 | New matched-size control |
| Calibration/red → test/red | **28.53** | 34.86 | New red oracle |
| Original default probe + red→default translation | 85.08 | 14.17 | New alignment |
| Original default probe + orthogonal map and translation | **35.19** | 28.71 | New alignment |
| Original default probe + regularized affine map | **26.58** | 26.23 | New alignment |

S7 red-oracle improvement over the original default→red probe is **−51.98 px**, conditional paired 95% interval **[−65.60, −38.19]**. The oracle's 28.53 px is still worse numerically than its matched-size default control's 22.44 px. The original readout used 256 TRAIN/default states; calibration fits have only 82–88 states. This size difference is why the matched controls matter.

Translation alone does not repair S7. Orthogonal/affine maps improve held-out correspondence and physical readout, consistent with more than a constant color offset. However, the 384-dimensional maps have calibration cross-covariance ranks only 78–84; their global action outside that span is underidentified.

**Counterexample:** C7 already transfers well, and orthogonal/affine fitting worsens its probe from 15.33 to 28.71/26.23 px. Limited-sample calibration can damage a useful representation. Neither this result nor the S7/C7 oracle comparison establishes a universal alignment method or S7 superiority.

![Red calibration and independent-trajectory readouts](figures/red_calibration_readouts.png)

## 2. Do useful relations survive when absolute probe transfer fails?

**Some do, but not all.** The following table consolidates prior validated measurements rather than presenting them as new experiments. Each column is a distinct encoder coordinate system; normalized latent errors are within-model diagnostics, not common physical error units.

| Existing red measurement | D7 | S7 | C7 |
|---|---:|---:|---:|
| Default-trained absolute block XY probe, RMSE px | 38.92 | **80.51** | 15.33 |
| Correct-action prediction / copy error | 4.382 | **0.172** | 0.058 |
| Shuffled-action prediction / copy error | 6.106 | 1.609 | 1.641 |
| H3 candidate-relative visual response cosine ↑ | 0.295 | **0.731** | 0.807 |
| H3 response squared error / actual-response energy ↓ | 4.438 | 0.628 | 0.456 |
| H3 native top-five physical regret ↓ | 3.757 | **0.389** | 0.405 |
| H3 visual-only top-five physical regret ↓ | 3.757 | 0.608 | 0.358 |
| H3 proprio-only top-five physical regret ↓ | 16.080 | 0.618 | 1.487 |
| Default-trained observed-Δz block-displacement RMSE px | 11.10 | **20.39** | 7.37 |
| Default-trained observed-Δz rotation MSE / constant ↓ | 1.829 | **17.004** | 0.954 |
| CEM adaptive-ON closed-loop success, 50 tasks | 4% | **76%** | 84% |

Sources: [P2 conditional action](../mechanism_analysis_2026-12-02/P2_conditional_action.csv), [P2 physical probes](../mechanism_analysis_2026-12-02/P2_topk_physical.csv), [observed-delta probes](../head_tail_tradeoff_2026-12-02/physical_action_probes.csv), [subspace study](../subspace_geometry_followup_2026-12-02/SUBSPACE_MECHANISM_REPORT.md), [deployment snapshot](../research_status_2026-12-02/README.md). H3 regrets exclude the exact-goal candidate and use 15 independent starts, all reachable; these are not closed-loop success rates.

The paired S7−C7 H3 native regret difference is −0.016, with interval **[−0.242, 0.184]**. This does not establish superiority or equivalence. S7's default→red absolute probe is much worse even though its original predictor still uses action and selects useful candidates. Conversely, S7's transferred **block-displacement and rotation probes fail too**: the evidence does not support the broad claim that all relative physical coordinates transfer.

New within-color distance rankings offer a narrower positive result: S7 block-distance Spearman is 0.561 on default and 0.466 on red; combined physical-distance ranking is 0.639 and 0.601. Rotation is weaker, 0.255→0.161. These are correlations of a chosen Euclidean metric, not proof of complete physical information. Orthogonal alignment preserves distances by construction.

**Another counterexample:** on the 7 reachable H1 red starts, S7 proprio-only regret is 0.277 versus native 1.298. H3 native selection is better numerically than either single pathway, but its advantage over proprio-only has a paired interval crossing zero. Thus proprioception remains a plausible contributor; the results cannot be attributed entirely to visual geometry. Reachability, contact phases, decoded agent/block effects and all relevant caveats are in the appendix.

![Paired correspondence and within-color physical distance rankings](figures/alignment_and_relations.png)

## 3. Is S7 intrinsically easier for a new predictor, or does its original system compensate?

**Still unresolved.** Existing predictors were trained jointly with their own encoders. No trained predictor is swapped between unrelated latent coordinates here.

A useful read-only update arrived from the previously authorized queue during this analysis: S7 **CEM adaptive OFF** completed **45/50 default (90%) and 37/50 red (74%)**, compared with ON 47/50 (94%) and 38/50 (76%). Red ON−OFF is +2 percentage points, paired-task bootstrap interval **[−8, +12]**. Online adaptation is therefore not required for substantial S7 red success in this run; this does not establish no adaptation effect. Original predictor coadaptation, proprioception, native goal weighting and repeated MPC feedback remain possible explanations. [Completion identities, source hashes and paired contrasts](supporting_evidence_manifest.json); [task outcomes](completed_s7_adaptation_outcomes.csv). These jobs were not launched by this follow-up.

| Question | Supported now | Still missing / not established |
|---|---|---|
| Is physical block position recoverable in S7 red? | A red-calibrated linear readout generalizes to disjoint trajectories; simple default probe failure is insufficient evidence of loss | Full information preservation, global invertibility, nonlinear-decoder performance |
| Is a constant color offset enough? | No recovery from translation alone; richer maps help S7 | A uniquely identified global coordinate transform |
| Do relative structures help? | Partial within-color distance ordering, action-sensitive original prediction and useful native candidate selection | Universal transfer of block/rotation readouts; causal visual mechanism |
| Is online adaptation necessary here? | Substantial S7 red success remains with adaptation OFF | Equal ON/OFF population performance; removal of MPC/proprio/coadaptation explanations |
| Is the frozen S7 encoder predictor-friendly? | Compatible with the existing predictor's results | A controlled fresh-predictor comparison |

**Single smallest discriminating next experiment:** freeze S7 and C7 visual encoders and fit one matched residual-predictor architecture with a common frozen action/proprio interface, identical physical batches and an identical **same-window** color schedule. Use three paired predictor-initialization seeds if approved; these are not encoder-training replications. Compare sample efficiency, within-model copy-normalized error, action effects and native fixed-bank regret. The [design](FRESH_PREDICTOR_DESIGN_ONLY.md) is complete, but **no new fit is queued or launched**.

The defensible paper framing is that **poor transfer of one absolute physical readout can coexist with useful action-conditioned control**. The new calibration experiment supports a coordinate-transfer explanation for part of S7's probe failure. The stronger claim—that this geometry is intrinsically easy for a fresh predictor—remains a testable hypothesis. Nothing here establishes that smaller rank is always better, that leading PCs suffice, or that cross-color pairing is necessary.
