> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

**December6 partial-modality follow-up:** [Repair visual endpoints while retaining predicted proprio cost, and vice versa](../native_anchor_response_2026-12-06/MODALITY_CONTROLS.md). S7 red H1 full native regret: A0.10637, visual-anchor B0.10623, visual-response C0.00491 (reference0). C7 shows the same qualitative contrast. Partial D is not a full latent oracle. All reference controls, full cost-gap errors and D physical sanity checks are recorded; no new inference/deployment.

**December6 native-latent follow-up:** [Visual/proprio/full A/B/C/D with all reference actions](../native_anchor_response_2026-12-06/RESULTS.md). S7 red H1 visual native top1 regret is A0.1052, B0.1043, C0.0017 (reference0); reference averaging gives B0.1066/C0.0650. Thus the decoded block-position anchor finding does not generalize to native visual cost. H3 reference sensitivity and adverse oracle repairs are retained. Cache-only original-joint analysis, not fresh-predictor deployment.

# 08. Absolute anchors, relative responses and goal-conditioned decisions

## Why accurate relative responses can still rank actions incorrectly

Let true endpoints be x_i=x0+r_i and predicted decoded endpoints be p_i=p0+q_i. For squared Euclidean goal cost J_i=||x0+r_i-g||²,

`J_i-J_j = 2 (x0-g)^T (r_i-r_j) + ||r_i||² - ||r_j||²`.

The first term depends on the FUTURE reference endpoint relative to the goal. Perfect response differences do not remove anchor error. For example, in one dimension let true anchor0, two responses0 and1, goal2. True costs are4 and1, so the second action wins. If predicted anchor is3 but responses are perfect, costs become1 and4, reversing the ranking. This is an explanatory example, not an experimental data point.

|Arm|Endpoint scored|Question|
|---|---|---|
|A|p0+q_i|How does the original decoded predictor rank?|
|B|x0+q_i|What changes if only the reference future endpoint is corrected?|
|C|p0+r_i|What changes if only the action-relative physical responses are corrected?|
|D|x0+r_i|What is optimal within this physical candidate bank?|

All four use the true physical goal. B/C/D additionally use simulator outcomes. D uses actual simulator physical coordinates, not a physical readout of actual images. Zero regret for D is a within-bank identity; it says nothing about whether any candidate succeeds. B and C do not identify a deployable intervention, nor isolate predictor from decoder error.

Linear XY algebra does not globally apply to wrapped angles. Angle differences are wrapped and recomposed; pose/combined factorial identities are calculated numerically. Repair gains can interact and should not be reported as independent percentages of explained failure.

## Main conclusion

The anchor explanation is supported for S7 red H1 block-position ranking in this fixed bank: replacing the decoded reference endpoint with its true endpoint nearly removes top5 regret, whereas replacing relative responses alone leaves substantial regret. Combined agent+block cost also depends on response error and a large interaction. This does not license a universal anchor-dominance claim or a deployable correction.

Every B/C/D cell uses simulator truth. A also uses the true physical goal for diagnostic rescoring. Native joint predictor inputs retain proprioception/history/action; measured endpoints come from visual-latent physical readout. Fresh predictors and closed-loop deployment are not tested. Default256/mixed256 readouts, TRAIN data, regularization and assignments are unchanged from the previous study. Red is never used to fit or select them.

## S7 red H1: four-cell top5 regret

A=full predicted; B=oracle anchor; C=oracle response; D=oracle both. Lower is better; D is the oracle within this fixed32-candidate bank, not a success rate.

|Readout|Objective|A|B|C|D|
|---|---|---:|---:|---:|---:|
|default256|agent|14.890|7.645|3.179|0.000|
|default256|block_xy|2.233|0.100|1.948|0.000|
|default256|block_pose|3.035|0.130|1.991|0.000|
|default256|combined|16.140|8.885|2.498|0.000|
|mixed256|agent|19.510|2.715|6.749|0.000|
|mixed256|block_xy|2.935|0.084|2.642|0.000|
|mixed256|block_pose|3.447|0.044|2.778|0.000|
|mixed256|combined|25.156|4.627|9.829|0.000|

For mixed256 blockXY, anchor repair reduces regret2.935→0.084, while response repair gives2.642. Anchor gain2.851 has a positive paired interval; response gain is much smaller and its interval includes0. For default256 blockXY, anchor repair is also much more effective than response repair. The results support an anchor/goal-calibration bottleneck for this objective and reference, rather than merely insufficient response RMSE.

## Paired gains and interaction

Gain(anchor)=A−B; gain(response)=A−C. Regret interaction I=A−B−C+D. The joint gain A−D equals the sum of individual gains minus I. A positive I means individual gains overlap; gains are not independent shares of error. Intervals bootstrap the same15 starts10000 times with fixed readouts/bank, not encoder seeds or probe-fitting uncertainty.

S7 red H1 mixed256:

|Objective|Contrast|Mean|95% paired interval|
|---|---|---:|---|
|block_xy|anchor_gain_A_minus_B|2.851|[1.125, 4.929]|
|block_xy|response_gain_A_minus_C|0.293|[-0.955, 1.552]|
|block_xy|interaction_A_B_C_D|0.209|[-1.039, 1.477]|
|combined|anchor_gain_A_minus_B|20.529|[10.751, 32.107]|
|combined|response_gain_A_minus_C|15.327|[8.212, 22.832]|
|combined|interaction_A_B_C_D|10.700|[2.770, 19.095]|

## Preserve the adverse combined-cost result

The prior mixed-minus-default H1 combined top5 regret difference **+9.016[0.248,19.845]** is retained. It is adverse, exploratory and conditional, unlike the block-position/pose differences whose intervals include0. It must not be summarized as all ranking differences being inconclusive.

The factorial localizes this discrepancy:

|Cell|Mixed minus default combined top5 regret|95% paired interval|
|---|---:|---|
|A|9.016|[0.248, 19.845]|
|B|-4.258|[-8.407, -0.916]|
|C|7.331|[1.629, 13.960]|
|D|0.000|[0.000, 0.000]|

With true anchors(B), mixed256 is better than default256 on combined top5 regret; with true responses(C), mixed256 remains worse. This supports an unfavorable anchor/calibration contribution to the mixed-readout A result, conditional on the tested hybrid combinations. However both individual repairs improve mixed256 combined ranking and their regret interaction is large; no unique causal percentage is assigned.

S7 H1 red reference-endpoint RMS errors: agent44.98→56.99px, block69.11→58.21px for default→mixed. Thus block anchor *norm* actually falls while block ranking does not improve; direction relative to the goal and interaction with responses matter, not only anchor RMSE. Combined top1 regret also differs from top5: A is32.037→20.744. Preserve this counterpoint rather than claiming every combined decision metric worsens.

## Goal-relative pairwise ranking inversion

For the A-selected versus true-best candidate, average over ties rather than choose favorable indices. The true cost gap is nonnegative; predicted gap is nonpositive by selection. Exactly:

predicted gap − true gap = anchor contribution(C−D) + response contribution(B−D) + interaction(A−B−C+D).

For Euclidean XY costs, the anchor term is2(anchor error)·(r_i−r_j)/400 and the interaction is2(anchor error)·(response-error_i−response-error_j)/400. Numerical checks match these expressions. Wrapped-angle costs use the exact numerical factorial identity, not a globally Euclidean angle derivation.

S7 red H1 mean selected-pair gaps/contributions,15 starts:

|Readout|Objective|True gap|Predicted gap|Anchor term|Response term|Interaction|
|---|---|---:|---:|---:|---:|---:|
|default256|block_xy|5.511|-9.711|-3.085|2.411|-14.548|
|default256|combined|32.037|-12.520|-19.227|-27.801|2.472|
|mixed256|block_xy|7.004|-6.898|-8.623|-3.766|-1.514|
|mixed256|combined|20.744|-9.808|-21.333|-11.942|2.723|

For mixed256 blockXY, a true positive gap7.004 is scored as−6.898; anchor, response and interaction terms all push it downward. These selected-pair contributions concern one decision contrast, not the same quantity as top5 repair gains. All-start/pair records and all-strict-pair inversion rates are provided. Centered cost RMSE removes candidate-independent cost offsets and is available alongside absolute cost RMSE.

## No-contact false block response: a negative result for a simple explanation

H1 has176 eligible candidate/reference pairs in7 starts where neither branch contacts the block and true block-relativeXY is zero. For S7 red mixed256, false decoded block-response RMS is11.57px. Mean per-start58.7% point toward the true goal, and50.6% appear to reduce blockXY cost relative to the *predicted* reference endpoint. These are different notions because the predicted anchor can be displaced.

We neutralize only false blockXY responses in these verified no-contact pairs, preserving predicted anchor,agent and angle. This uses outcome knowledge and is another oracle diagnostic. Selection/regret are still evaluated over the full candidate pool, not just the eligible subset. Table averages only the7 eligible starts:

|Readout|Objective|A top5 regret|Neutralized top5 regret|Neutralized−A|95% interval|
|---|---|---:|---:|---:|---|
|default256|block_xy|2.832|4.074|1.242|[0.000, 2.963]|
|default256|combined|20.380|25.909|5.529|[0.382, 14.418]|
|mixed256|block_xy|4.698|6.137|1.439|[-0.002, 4.280]|
|mixed256|combined|28.620|28.647|0.028|[-0.856, 0.939]|

Removing false block movement does not consistently improve ranking; for mixed blockXY its mean regret increases4.698→6.137. This contradicts a simple claim that these false responses are the dominant cause of the observed regret. They may interact with anchor error and competing candidate errors; neutralization does not identify their origin (readout agent leakage versus predictor error). With physically tied no-contact block endpoints, selecting a different tied candidate is not itself an error. For mixed H1 blockXY, top1 selection mass on noncontact non-reference candidates changes0.143→0.000, demonstrating selection sensitivity without establishing benefit.

## H3 extension: same starts, different horizon and candidate sequences

All90 H3 model/color caches and15 physical banks are present and hashed. H1/H3 share exact initial full simulator states, history states/past actions and goals. Only2/32 action prefixes match between horizons for each start; this is not the same32 sequences simply rolled longer. H1 has7/15 reachable starts, H3 has15/15 even after excluding candidate0. Report horizons separately, not as an independent-bank replication or an isolated horizon causal effect.

Candidate0 is exactly the goal in H3. Primary ranking excludes it (31 candidates), but the reference anchor remains x0=goal. Thus oracle anchor is exceptionally privileged and the goal-relative term vanishes at the true anchor. Secondary all32 tables are supplied; do not advertise the presence of the exact-goal candidate as planner performance.

S7 red H3,31 ranked candidates:

|Readout|Objective|A|B|C|D|
|---|---|---:|---:|---:|---:|
|default256|block_xy|4.149|0.283|1.581|-0.000|
|default256|block_pose|6.178|0.434|2.779|-0.000|
|default256|combined|31.985|0.355|2.171|0.000|
|mixed256|block_xy|2.568|0.152|1.225|-0.000|
|mixed256|block_pose|2.860|0.260|1.452|-0.000|
|mixed256|combined|2.095|0.176|2.018|0.000|

Mixed256 combined A improves strongly at H3, contrasting with its H1 top5 deterioration. Different action sequences, reachability and reference-goal geometry prevent attributing this reversal solely to horizon length. H3 no-contact negative control has only1 eligible start/22 pairs: retain it as a case study, with no uncertainty/generalization claim. Since x0 equals the goal, a true-goal direction from the anchor is undefined there and is recorded as missing rather than zero.

## D7/C7 comparison retained

Red H1 blockXY top5 regret, same default256 probe protocol:

|Model|A|B|C|D|
|---|---:|---:|---:|---:|
|D7|1.896|0.175|0.502|0.000|
|S7|2.233|0.100|1.948|0.000|
|C7|1.572|0.388|0.224|0.000|

Full default/red, both readouts, both horizons, all objectives and top1/top5 are in the CSVs. D0 is absent from this audited bank and remains the main baseline for performance elsewhere. No claim of general superiority or independent-training-seed robustness follows.

## Verification and scope

Four synthetic checks passed: perfect responses can rank incorrectly with a shifted anchor; factorial pair identity; oracle-both/tie handling; circular-angle recomposition. All180 endpoint caches and30 physical banks match historical hashes. The exact previous H1 scoring computation reproduces prior regrets, and A-selected top1/top5 tie weights are unchanged. This analysis computes true costs in float64, whereas previous physical costs used float32: maximum resulting regret difference is8.72e−6; historical numbers remain preserved. XY pairwise algebra residual is7.04e−13; D regret is zero to3.56e−15. Tiny negative oracle roundoff is not interpreted as improvement beyond oracle.

Completed: factorial cells, paired gains/interactions, goal-cost errors and selected-pair/all-pair inversion diagnostics, no-contact neutralization, audited H3 extension, plots/code/data/provenance. No GPU work, new model learning or deployment. Oracle repairs identify conditional mechanisms in a fixed bank, not operational policies. Readout fitting uncertainty, independent encoder seeds, goal generalization and alternative-reference sensitivity remain unmeasured.
