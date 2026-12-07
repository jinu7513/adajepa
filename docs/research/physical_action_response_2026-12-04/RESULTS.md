> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Physical action-relative response: results

## Main finding and boundary

The existing S7 red action-relative latent fidelity does **not** directly establish accurate block physical prediction. Default-trained readout has substantial error even on actual candidate endpoint latents. A matched-state, matched-row-budget TRAIN-color readout reduces block-response error, but this does not yield lower action-ranking regret on this bank. Predictor/readout error cancellation is material. No new model, simulator run or deployment was performed.

All results use existing joint seed0 epoch5, H1 (five simulator controls),15 VAL starts x32 candidates, default/red. Responses subtract recorded candidate0; all31 other actions are included. Root-mean start MSE is reported as RMSE (not mean start RMSE). Models have separate fixed TRAIN-only full384D readouts; no red fitting or selection. Default256 and mixed256 use the identical256 physical states; mixed256 assigns86 default,85 blue,85 green rows. These are diagnostic probes, not fresh world-model predictors.

## Red physical response readout

Each cell is actual-latent readout RMSE / predicted-latent readout RMSE. Smaller is better, but actual-latent error is not a lower bound.

|Model|Readout|Agent XY (px)|Block XY (px)|Block angle (deg)|
|---|---|---:|---:|---:|
|D7|default256|88.13 / 48.56|16.57 / 33.19|16.03 / 17.87|
|D7|mixed256|101.08 / 65.50|32.37 / 43.44|24.63 / 19.74|
|S7|default256|97.70 / 66.33|47.10 / 41.54|31.26 / 28.63|
|S7|mixed256|99.78 / 58.97|24.10 / 19.13|10.41 / 10.94|
|C7|default256|75.55 / 52.34|15.34 / 18.01|7.25 / 9.63|
|C7|mixed256|75.56 / 52.35|15.35 / 18.00|7.44 / 9.69|

Reference true response RMS is118.92px agent,24.49px blockXY,12.30deg block angle, common across models/colors. Thus agent movement supplies large physical variation, but physical units and latent sensitivity differ; this does not quantify how much of latent cosine comes from the agent. Agent readout errors are substantial even for actual latents, so no clean agent-versus-block attribution of latent fidelity is established.

S7 default appearance, default256 probe: actual/predicted block response RMSE12.80/17.27px, angle6.90/9.60deg. Under red the same probe gives47.10/41.54px and31.26/28.63deg. This exposes a major readout transfer limitation, not proof that red block information is absent. Mixed TRAIN colors improve S7 red block readout; D7's mixed readout instead worsens, and C7 changes little. No universal color-pooling benefit is claimed.

## Decomposition: separate readout and predictor-induced error

For XY or sin/cos response, let b=decode(actual response)-true physical response and e=decode(predicted response)-decode(actual response). Then totalMSE=E||b||²+E||e||²+2E[b·e]. Readouts are applied to endpoint latents before subtraction. Linear XY/sin/cos maps give exact decomposition. Wrapped angle RMSE is separate and is not assigned this Euclidean decomposition.

S7 red blockXY, units px²:

|Readout|Actual-latent readout MSE|Predictor-induced MSE|Signed cross term|Total MSE|
|---|---:|---:|---:|---:|
|default256|2218.36|1110.52|-1603.04|1725.84|
|mixed256|580.82|905.72|-1120.54|366.00|

Predicted-latent physical RMSE being smaller than actual-latent readout RMSE reflects cancellation, not a superior ground-truth target or proof that the predictor repairs physical state. AllXY/sin-cos decompositions are verified numerically. The predictor is unchanged between readouts; changes in decoded errors are diagnostic sensitivity to the coordinate-to-physics map.

## Contact regimes

Precontact is fixed before branching:6 contact starts and9 noncontact starts. It is the primary stratification. Future-contact strata classify each candidate/reference pair according to whether either branch makes contact during the forecast; these are outcome-defined descriptive subsets, not causal groups.

S7 red blockXY:

|Readout|Stratum|Starts|Pairs|Actual-latent RMSE|Predicted-latent RMSE|True response RMS|
|---|---|---:|---:|---:|---:|---:|
|default256|precontact|6|186|50.93|40.49|24.03|
|default256|pre_noncontact|9|279|44.36|42.23|24.79|
|default256|pair_future_contact|15|289|58.84|57.54|41.63|
|default256|pair_no_future_contact|7|176|35.42|33.44|0.00|
|mixed256|precontact|6|186|22.81|17.40|24.03|
|mixed256|pre_noncontact|9|279|24.92|20.20|24.79|
|mixed256|pair_future_contact|15|289|32.92|33.16|41.63|
|mixed256|pair_no_future_contact|7|176|17.64|11.57|0.00|

In no-future-contact pairs, true block-relative motion is zero on this bank, yet decoded predictions can imply block motion. This may reflect readout crosstalk from agent motion and/or predictor error; actual-latent readout errors confirm that the readout itself contributes. Normalized block response error is undefined when true energy is zero; no zero denominator is interpreted as good accuracy. Pair strata weight starts equally despite unequal candidate counts; do not recombine their means by pair counts.

## Does better decoded response yield better action ranking?

Diagnostic rescoring compares decoded actual/predicted physical endpoints with the **true physical goal**. This is privileged-goal, fixed-bank analysis, not a deployed policy or goal-image-only planner. Top5 regret is the selected five candidates' mean true cost minus the oracle five's mean true cost. Ties get uniform inclusion;0 is optimal within this bank. BlockXY cost divides squared pixel distance by400; block pose adds squared wrapped-angle/(pi/9)^2. Combined adds agentXY cost. The historical goal is15 controls ahead while candidate horizon is5; only7/15 starts have any successful candidate. This limits deployment interpretations.

S7 red top5 regret:

|Readout|Ranking source|Agent|Block XY|Block pose|Combined|
|---|---|---:|---:|---:|---:|
|default256|decoded_actual|5.075|1.470|1.607|9.666|
|default256|decoded_predicted|14.890|2.233|3.035|16.140|
|mixed256|decoded_actual|11.200|1.333|1.474|7.882|
|mixed256|decoded_predicted|19.510|2.935|3.447|25.156|

S7 red predicted block response RMSE improves41.54→19.13px with mixed256, but blockXY top5 regret is2.233→2.935 and block-pose regret3.035→3.447. Numerical increases are not automatically significant. Paired15-start bootstrap contrasts (mixed minus default) are below; MSE and regret are different quantities.

|Measurement|Target|Mean difference|95% conditional interval|
|---|---|---:|---|
|total_mse|block_xy|-1359.841|[-1749.870, -997.896]|
|top5_regret|block_xy|0.702|[-0.709, 2.129]|
|top5_regret|block_pose|0.412|[-1.106, 1.825]|
|top5_regret|combined|9.016|[0.248, 19.845]|

Action-relative error cancels common offsets, whereas absolute goal-cost ranking may remain sensitive to those offsets. Direction, response magnitude, absolute physical calibration, goal geometry and candidate reachability can all matter. These results do not isolate one causal explanation for ranking behavior.

## Native visual/proprio pathways kept separate

The original native costs are reused, with numeric parity checked against cached native_P. Readout changes do not change native scores. No new planner was run. For S7 red:

|Native ranking score|Agent regret|Block-pose regret|Combined regret|
|---|---:|---:|---:|
|native_visual|9.126|1.822|9.938|
|native_proprio|6.891|2.381|8.262|
|native_full|7.645|1.819|8.455|

These H1 numbers must not be mixed with the earlier H3 goal-excluded regret values. The visual-only score changes only scoring, not the proprioception available to the native predictor.

## Error–regret association

error_regret_association.csv reports Spearman correlations across15 starts separately for each model/color/readout, with readout error, predictor-induced error and total response error linked to decoded and native ranking. These are exploratory descriptive associations; no causal mediation or population significance is claimed. S7 red blockXY total-error versus decoded blockXY regret correlations are−0.195(default256) and−0.068(mixed256): there is no simple monotonic relationship in this small bank. Native full ranking yields0.293 and0.421 respectively, showing dependence on the decision rule. Do not pool models/colors as independent observations or select a favorable correlation.

## Limits and completion

Completed: matched TRAIN probe fits, agent/block/angle response readouts, signed decomposition, precontact and future-contact strata, diagnostic/native ranking, paired uncertainty, descriptive error–regret linkage, plots and reproducible artifacts. Four numerical checks cover cancellation, tie-uniform ranking, angular wrapping and common-offset invariance. Cached native cost parity and every response decomposition passed.

The256-state full384D linear probes are underdetermined without regularization; fixed alpha1 is a diagnostic choice, not an optimal or exhaustive information test. Mixed256 is one fixed color assignment. No red calibration or hyperparameter selection is used. Candidate endpoint distribution can differ from TRAIN source states. No new encoder seeds, fresh predictors, SNP5/L, H3 extension or closed-loop deployment. D0 is absent from the audited bank and remains the main performance baseline elsewhere. Existing checkpoints, gates and invalidated records remain preserved.

The supported conclusion is that S7's action-sensitive latent predictions coexist with readout-dependent physical response fidelity; better decoded relative response alone did not ensure better goal-conditioned candidate selection. Accurate block dynamics and planning compatibility are not yet established by latent cosine.
