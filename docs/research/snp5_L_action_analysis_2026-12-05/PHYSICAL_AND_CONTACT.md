> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# Physical readout, contact and native decisions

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
