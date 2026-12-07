> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# 09. SNP5 and real L: testing whether the explanation generalizes

## Main finding

S7 predicts action-relative visual responses in both SNP5 and real L, but the physical decision bottleneck is condition- and objective-dependent. In S7's L block-position diagnostic, oracle response is much more effective numerically than oracle anchor, unlike the earlier red block-position result. It is incorrect to label S7 universally as an anchor-only failure. D7 and C7 also show substantial action-relative latent fidelity here; latent scores do not determine physical ranking.

New data:15 matched source episodes x32 candidate actions per condition, H1=five simulator controls. SNP5 reuses T physical outcomes with controlled common noise masks. L uses a new exact-prefix simulator replay and its own15-control physical goal. Existing joint seed0/epoch5 encoders/predictors, no new training or deployment.90 new model/condition/start endpoint caches,30 condition banks; original data preserved. CPU2threads only. Read PROTOCOL.md before comparing these conditions to prior noise or deployment results.

## Action-relative latent response

Reference is recorded action0. Full384D visual output; each statistic averages15 starts equally. Cosine1/amplitude1/NSE0 are ideal; zero action-relative output has NSE1. Input retains native proprioception and observed history.

|Model|Condition|Cosine|Predicted/actual RMS|Response NSE|
|---|---|---:|---:|---:|
|D7|snp5|0.889|0.849|0.224|
|D7|L|0.852|0.815|0.290|
|S7|snp5|0.840|0.851|0.297|
|S7|L|0.854|0.793|0.316|
|C7|snp5|0.883|0.861|0.235|
|C7|L|0.858|0.794|0.316|

All six cells have action-relative NSE below1. Under candidate-centered action-shuffle controls, correct correspondence also beats all999 shuffles (Monte Carlo resolution0.001); exact shuffled expectations and measured errors are in action_shuffle.csv. This is conditional on the fixed model/bank/noise realization, not independent encoder-seed inference. L visual response includes agent motion and shape-specific dynamics; accurate block-only dynamics do not follow from latent cosine.

## Oracle anchor/response factorial: block-position top5 regret

A=predicted anchor and response; B=true anchor, predicted response; C=predicted anchor, true response; D=true both. All cells use the true physical goal for diagnostic scoring. B/C/D additionally use simulator outcomes. None is a deployed planner result. Regret is selected-five mean true cost minus oracle-five mean true cost among32 candidates; XY squared distance/400. D is zero by construction and does not imply goal reachability.

Primary default-only256-state readout:

|Model|Condition|A|B: oracle anchor|C: oracle response|D|
|---|---|---:|---:|---:|---:|
|D7|snp5|0.533|0.044|0.318|0.000|
|D7|L|3.326|2.187|0.370|0.000|
|S7|snp5|1.886|0.114|0.381|0.000|
|S7|L|2.586|1.846|0.140|0.000|
|C7|snp5|1.513|0.415|0.058|0.000|
|C7|L|2.474|1.647|0.050|0.000|

S7 SNP5 benefits from both repairs (A1.886→B0.114/C0.381); B is numerically lower, but comparing both gains and their paired uncertainty is necessary. L changes the picture: A2.586→B1.846/C0.140. D7 and C7 L also improve more numerically with response repair. Do not conclude that the native predictor alone is responsible: physical endpoints are decoded through a T-trained readout, so response errors include predictor and readout contributions.

For context, previously published S7 red/default256 blockXY A/B/C was2.233/0.100/1.948; default appearance was0.588/0.585/0.060. New L does not share T physical histories/goals, so these are condition-specific diagnoses rather than a causal shape-only contrast.

S7 default256 paired repair gains (A−B/A−C; positive is improvement):

|Condition|Contrast|Mean|95% start-bootstrap interval|
|---|---|---:|---|
|snp5|anchor_gain_A_B|1.772|[0.356, 3.600]|
|snp5|response_gain_A_C|1.505|[0.312, 3.078]|
|snp5|interaction_A_B_C_D|1.392|[0.184, 2.982]|
|L|anchor_gain_A_B|0.740|[-0.248, 2.005]|
|L|response_gain_A_C|2.446|[0.054, 6.041]|
|L|interaction_A_B_C_D|0.600|[-0.378, 1.891]|

Direct B−C contrasts are included for every model/condition/objective/readout, not just favorable cases. Interaction=A−B−C+D; individual repair gains need not sum to the joint gain. Intervals are exploratory, conditional on15 starts and fixed readouts; no multiplicity or encoder-seed generalization is claimed.

## Matched-budget mixed-TRAIN-color readout sensitivity

Same256 physical states, one fixed default/blue/green color per state, same full384D ridgealpha1. No red/SNP5/L fitting or selection.

|Model|Condition|Block A|Block B|Block C|Combined A|Combined B|Combined C|
|---|---|---:|---:|---:|---:|---:|---:|
|D7|snp5|1.640|0.454|0.780|8.475|5.848|1.906|
|D7|L|3.026|1.806|0.728|16.709|4.891|7.548|
|S7|snp5|3.780|0.133|1.242|10.358|4.271|0.870|
|S7|L|2.213|1.850|0.079|3.661|2.686|0.317|
|C7|snp5|1.513|0.415|0.055|3.882|2.731|0.386|
|C7|L|2.054|1.645|0.050|7.690|2.551|1.338|

Mixed-color fitting is not universally beneficial. S7 SNP5 block A is1.886→3.780 and combined A7.398→10.358. S7 L block A2.586→2.213 and combined4.225→3.661 change more modestly; the oracle-response advantage remains. D7 mixed L combined A4.378→16.709 is an adverse result retained in the tables. Treat these as readout sensitivities, not changed world models or newly trained policies.

## Combined objective differs from block-only diagnosis

Combined adds agentXY/400 to blockXY/400 and wrapped block-angle error/(pi/9)^2. Primary default256:

|Model|Condition|A|B|C|D|
|---|---|---:|---:|---:|---:|
|D7|snp5|7.793|3.427|0.299|0.000|
|D7|L|4.378|3.170|0.789|0.000|
|S7|snp5|7.398|4.707|0.466|0.000|
|S7|L|4.225|2.292|0.263|0.000|
|C7|snp5|3.882|2.731|0.386|0.000|
|C7|L|7.607|2.551|1.345|0.000|

For S7 SNP5, combined A7.398→C0.466 is much lower than B4.707, despite B being numerically best for blockXY. This repeats the warning that the limiting error depends on the task cost. Both block-pose and agent-only tables, top1/top5, cost-pair inversion terms and native visual/proprio/full scores are supplied separately.

## What is and is not established

Completed: original-joint SNP5/L extraction, exact-history/action controls, action-relative and shuffled correspondence checks, physical readout/decomposition/contact strata, A/B/C/D and pairwise ranking diagnostics, no-contact neutralization, native score separation, conditional uncertainty and provenance.

Not established: deployment improvement, accurate task dynamics from latent cosine alone, predictor-versus-readout causal attribution, universal anchor dominance, robustness across noise patterns/training seeds, fresh predictor behavior or H3 performance in these conditions. D0 remains the main performance baseline outside this requested three-model bank. No new joint/fresh-predictor training or GPU work was performed.

## Direct repair comparison uncertainty

For default256 block-position regret, all six paired B-minus-C 95% bootstrap intervals include zero. S7 L B-minus-C is 1.707 [-0.238, 5.272]; S7 SNP5 is -0.267 [-0.756, 0.034]. Therefore response-versus-anchor superiority is a point-estimate pattern, not a resolved statistical ordering. A-minus-C improvement and B-minus-C superiority are different contrasts. Full contrasts are in readout_and_repair_contrasts.csv.

## Physical and contact detail for the extension

All physical response errors are relative to recorded action0. Root-mean start MSE is used for RMSE;15 starts contribute equally. Actual-latent readout errors diagnose limitations before prediction; predicted-latent errors contain both readout and predictor effects. A smaller predicted error can arise through signed cancellation and is not proof of better-than-truth prediction.

## Primary default256 readout

Each cell is actual-latent / predicted-latent response RMSE.

|Model|Condition|Agent XY (px)|Block XY (px)|Block angle (degrees)|
|---|---|---:|---:|---:|
|D7|snp5|92.41 / 44.15|14.91 / 16.57|7.22 / 10.46|
|D7|L|78.37 / 38.24|23.95 / 22.97|8.97 / 10.46|
|S7|snp5|97.34 / 64.11|14.64 / 19.02|8.15 / 10.37|
|S7|L|85.58 / 56.48|19.53 / 22.59|15.83 / 10.49|
|C7|snp5|92.94 / 52.36|12.48 / 18.32|5.73 / 8.23|
|C7|L|77.11 / 46.45|22.86 / 21.96|11.68 / 10.23|

S7 L actual-latent angle readout error exceeds predicted-latent angle error. Do not attribute all decoded physical error to predictor failure; angle is reconstructed through sin/cos readout plus atan2, and its circular RMSE does not have a simple linear signed decomposition. Exact additive readout/predictor/cross-term decomposition is retained for XY and sin/cos targets in physical_response_per_start.csv. All1422 such identities passed.

## Bank and contact audit

|Condition|Starts|Reachable within32 candidates|Precontact starts|No-contact candidate/reference pairs|History state identical to T|
|---|---:|---:|---:|---:|---:|
|snp5|15|7|6|176|15|
|L|15|8|1|301|2|

SNP5 preserves the exact T physical history/endpoints/goal. L replays the full prefix under L physics, so13 of15 histories differ from T and the goal/visitation/contact structure changes. Same episode/origin/actions does not mean same physical state across shapes. H1 goal is15 controls ahead, candidate horizon5. Reachability is a bank property, not a measured policy success rate. Precontact L has only1 start: confidence intervals are intentionally missing for single-start strata, and no group generalization is made.

## No-contact false movement

Eligible pairs have no future contact in either candidate or reference, and true block-relativeXY is verified zero. Neutralize predicted blockXY response only, holding predicted anchor,agent and angle fixed. This uses true contact/outcome knowledge and is an oracle diagnostic. Summaries are conditional on eligible starts, not all15. Within a physically tied no-contact set, altered ranking alone is not physical regret.

S7, default256:

|Condition|Objective|Eligible starts|Pairs|False block RMS (px)|A top5 regret|Neutralized top5 regret|
|---|---|---:|---:|---:|---:|---:|
|snp5|block_xy|7|176|9.45|3.668|4.571|
|snp5|combined|7|176|9.45|10.873|11.178|
|L|block_xy|12|301|11.15|2.575|2.590|
|L|combined|12|301|11.15|4.544|4.544|

All models/readouts and paired neutralization intervals are in no_contact_summary.csv. No single origin of false motion is established: actual-latent readout crosstalk and predictor-induced error can both contribute. Interpret correction gains with the retained anchor and other candidate errors, rather than assume zeroing false movement must help.

## Native scores: separate from physical readout rescoring

These reuse the frozen joint predictor's encoded goal and weighted visual/proprio paths. A visual-only score removes proprio from scoring, not from predictor inputs. No new CEM or closed-loop deployment is run.

S7, mean top5 physical regret:

|Condition|Scoring method|Agent objective|Block pose objective|Combined objective|
|---|---|---:|---:|---:|
|snp5|native_visual|7.872|1.755|8.618|
|snp5|native_proprio|7.051|2.383|8.424|
|snp5|native_full|7.958|1.770|8.718|
|L|native_visual|6.011|2.400|7.853|
|L|native_proprio|3.893|2.083|5.417|
|L|native_full|4.226|2.281|5.949|

Native scores use rendered/encoded goals (noisy in SNP5, L-shaped in L); physical oracle factorial scores instead use true physical goal coordinates. These are different decision rules and must not be merged into one planning result. Full D7/S7/C7 native results are in native_ranking_summary.csv.

## What this changes about the S7 explanation

The red block-position result motivated anchor dominance as a hypothesis. SNP5 improves under either repair; L improves far more in mean under response repair. The direct B-minus-C intervals nevertheless include zero. The justified update is conditionality, not replacing one universal story with another. Default-only and mixed readouts, block-only and combined objectives, short-horizon and H3 banks produce materially different diagnostics.

Full visual action fidelity and task-specific response fidelity need not agree. An accurate agent response can contribute to latent cosine; an imperfect T-trained decoder can obscure L physical information. The present experiments separate several observables but do not uniquely assign the residual failure to encoder, predictor, decoder or planner.

![Cross-condition S7 repair means](figures/03_s7_oracle_repairs.png)

This plot intentionally uses one default-only decoder protocol and one block-position objective. It does not pool cohorts or establish significance of the repair ordering. See the paired intervals above.
