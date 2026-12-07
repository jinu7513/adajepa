> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# 13. Reassessing the research direction

## Proposed central claim to investigate

**Accurate action-conditioned latent prediction is insufficient by itself for reliable goal-conditioned decisions; transfer depends on how task-relevant responses and goal-relative calibration are represented and used.**

This is a research question supported by counterexamples, not a completed general theorem. Paper B should make the failure conditions measurable rather than introduce “predictor-friendly” as a synonym for low prediction loss. At minimum, distinguish (1) action-relative latent fidelity, (2) task-relevant physical response fidelity, and (3) preservation of candidate cost differences against a goal. These supplement, rather than replace, the four evidence levels in chapter01.

## Evidence-to-claim matrix

|Claim|Supporting evidence|Counterexample / limit|Current judgment|
|---|---|---|---|
|Color diversity helps robust control|D7→S7 red success improves, including repeated evaluation seeds|S0 weak; SNP5 S7 lower than D7/C7 at seed100|Supported for the model7 recipe, not universal|
|Near-invariant coordinates are required|C7 is comparatively invariant and performs well|S7 has large color shifts with useful red control|Not a sufficient account of all successful models|
|Leading variance axes contain useful information|Some response energy concentrates; S7 top16 helps red position|Full action probes win in all five conditions; tails help C7 physics|Universal top-PC sufficiency rejected|
|S7 only predicts history dynamics|Temporal prediction alone permits that explanation|Fixed-history response changes track corresponding actions and beat shuffle/zero response|Action-independent explanation inadequate on audited bank|
|Correct latent response implies correct block physics|Action-relative cosine is high|Readout transfer error, false no-contact block responses, agent contribution|Not established|
|Better physical response RMSE improves ranking|Plausible operational hypothesis|S7 red mixed readout lowers response RMSE while combined regret worsens|Not generally true on the tested bank|
|S7 failures are primarily anchor errors|Strong red H1 block-position oracle-anchor benefit|L response repair gives larger mean benefit; combined/H3 differ|Condition-, objective- and readout-dependent|
|Residual lowers loss by harming decoder-sensitive directions|Earlier conjecture|All six frozen red pairs lower weighted discrepancy; cancellation changes|Contradicted for the tested decoder|
|PushT mechanism generalizes to PointMaze|Same broad architecture family|Medium red Q exceeds copy and no deployment result exists|Open; cross-environment claim premature|

## Recommended next sequence

**First, complete the already registered SNP1/SNP5/L repetitions.** This resolves the immediate empirical question about condition-specific deployment ordering. Report per-seed results, paired task overlap and descriptive averages. Do not choose a new model or rank by the best red seed. This work improves performance reliability, not encoder-training replication or mechanism identification.

**Second, prioritize a common decision-interface diagnostic using existing joint checkpoints.** The current strongest gap is between action-response accuracy and reliable goal-conditioned choices. A useful design would keep physical starts/candidates fixed, vary independently specified reachable goals, and compare actual-latent readout, predicted-latent readout and native visual/proprio/full scoring. Include alternative reference actions: the true anchor in H3 equals the goal, an unusually favorable oracle construction. Predefine goal distribution and readout selection using TRAIN/default, then evaluate red/noise/L without tuning. New simulator/inference budget is not automatically authorized by this recommendation.

**Third, separate decoder transfer from predictor limitations before training new predictors.** Evaluate readout support and regularization at matched budgets with independent validation; report decoder-on-actual endpoints, predictor-induced discrepancy and signed cross term. A stronger decoder helping actual but not predicted responses suggests a different bottleneck from one helping both. Improvement in decoded RMSE without improvement in cost differences would refute a simple physical-accuracy explanation. Red calibration can be a diagnostic upper reference, never a zero-shot method selection tool.

**Fourth, evaluate the already trained C7 fresh predictors through a matched bank or deployment interface.** This directly tests whether the Direct/Residual cancellation phenomenon changes action selection. Frozen C6/C7 training is complete; new S7 training is not required to ask the C7 question. However, preserve common action/proprio interfaces and original versus fresh model identity. Do not borrow original-joint bank numbers for fresh predictors. Scope/budget should be made concrete before launch.

**Fifth, use S6 and Medium for distinct questions.** S6 is a bounded matched residual control in same-window training and remains authorized but unexecuted; it does not replace the frozen-predictor factorial. Medium should first establish valid matched deployment outcomes and physical/proprio controls before being used to support a cross-environment robustness claim. S0 training completion is not a red evaluation. Finish C0/C7 and assess the fixed final checkpoints without red epoch selection.

**Independent encoder seeds become necessary for a broad comparative claim.** The current repetitions address evaluation variability; the12 fresh fits address predictor initialization variability. Neither identifies how robust the learned encoder structure is to joint-training randomness. Additional joint seeds remain a separate budget decision.

## What would change our interpretation?

- If SNP5 ordering reverses or varies strongly across seeds, describe the earlier gap as cohort-sensitive rather than an inherent S7 weakness.
- If physical readout improves on both actual/predicted endpoints but goal rankings do not, test cost geometry and objective weighting rather than claiming information recovery solved planning.
- If alternative anchors/goals erase red anchor dominance, treat the original result as bank/goal geometry dependence.
- If accurate action-relative block response predicts native regret within independent starts/goals, the compatibility-to-decision bridge strengthens; a correlation across three model averages alone is insufficient.
- If fresh Direct and Residual reverse deployment ordering relative to decoded physical RMSE, decoder cancellation is a diagnostic explanation rather than a planner-quality criterion.
- If Medium planning succeeds despite poor visual prediction, visual/proprio pathway controls are required; if it fails, the diagnosis still must separate observation transfer, dynamics and objective mismatch.

## Paper structure and contribution boundary

A defensible paper could have: (1) controlled appearance-training and deployment evidence; (2) four-level dissociations showing why invariance/rank/loss are incomplete; (3) fixed-history action-response evidence; (4) physical readout/cancellation and anchor-response decision diagnostics; (5) conditions that break the explanation and remaining generalization tests. The contribution would be a mechanistic analysis framework with audited evidence, not a new training algorithm unless a later intervention demonstrably improves decisions.

No new loss, latent split, residual removal or PCA truncation is justified solely by these diagnostics. The next design should be selected by the causal uncertainty it resolves and an explicit contrary-result criterion, not by which model currently has the most attractive plot.
