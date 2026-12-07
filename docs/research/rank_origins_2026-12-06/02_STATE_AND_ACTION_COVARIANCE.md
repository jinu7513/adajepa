> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# 02. State covariance is not action covariance

For history s and candidate i, let y_si be the actual H3 visual endpoint. Center **within each history**: b_si=y_si−mean_i y_si. Then define Sigma_a=mean_s mean_i b_si b_si^T. Predicted endpoints are centered independently with the identical candidate identities. This is equivalent to centering any reference-action-relative response within the candidate set; the reference cancels.

There are two different action-rank summaries: (1) effective rank of the pooled within-history covariance, and (2) mean of each history's local effective rank. They need not agree. Two histories with one response axis each can have pooled rank2 if their axes differ. Local rank is at most31 with32 candidates. Across15 histories the pooled covariance can have rank up to384. Treating mean local rank as a universal latent dimensionality would be incorrect.

For the same480 endpoint samples, the population covariance satisfies exactly:

`Sigma_endpoint = Sigma_action_within_history + Sigma_between_history_means`.

Both terms are computed, and all36 actual/predicted model-color identities pass numerically. Between-history variation can concentrate energy and lower covariance-entropy rank, so adding it need not raise effective rank. This concerns effective rank, not ordinary matrix rank.

The historical TRAIN/default state rank uses a separate256-state cohort. It is retained for continuity, while endpoint state rank gives a matched-candidate-cohort comparison. Neither should be compared to local32-candidate rank without the sample and conditioning distinction.

|Model|TRAIN state rank|Red endpoint state rank|Red pooled actual action rank|Red mean local actual rank|Red pooled predicted action rank|Response cosine|Response NSE|Red success seed100|
|---|---|---|---|---|---|---|---|---|
|D6|71.326|21.862|40.169|5.332|37.032|0.164|3.603|10%|
|D7|27.429|11.063|17.303|4.414|17.708|0.295|4.438|4%|
|S0|1.416|1.178|1.120|2.047|1.638|-0.047|626.595|22%|
|S7|14.860|15.024|16.994|4.127|16.538|0.731|0.628|76%|
|C0|13.970|9.332|17.043|3.983|16.094|0.645|0.891|46%|
|C4|67.411|29.354|39.265|5.064|33.009|0.665|0.668|40%|
|C5|23.429|15.021|16.860|4.088|15.033|0.631|0.878|58%|
|C6|93.472|41.555|56.773|6.716|52.597|0.512|0.925|36%|
|C7|27.754|19.353|21.613|4.304|20.243|0.807|0.456|84%|

![Three rank definitions](state_action_rank.png)

C6→C7 reduces both historical state rank (93.47→27.75) and pooled red action rank (56.77→21.61), while action fidelity improves (cosine0.512→0.807; NSE0.925→0.456). This is a measured relationship in this pair, not a mathematical guarantee from lower state rank. Actual response energy remains substantial rather than vanishing.

D6→D7 is an adverse contrast: state and pooled action ranks also decline, but red response NSE worsens3.603→4.438 and seed100 deployment falls10%→4%, despite cosine increasing0.164→0.295. Rank reduction and directional improvement are insufficient for calibrated action modeling or planning. The earlier amplitude analysis identifies inflated D7 response scale.

C6→C7 is the residual toggle with inverse/SIGReg weights retained; D6→D7 supplies the corresponding default-only contrast. Both are single joint-training seed0 at epoch5, conditional on common pretraining. Historical C7 Hydra metadata contains a10-epoch budget, while the compared checkpoint and fixed execution protocol are epoch5; this is preserved rather than silently rewritten. No independent training-seed causal estimate is available.

The success column is existing native visual+proprio CEM ON, seed100,50 tasks. It is not a new deployment, not a mean across five evaluation seeds, and not a result on these15 diagnostic starts. D0 remains the principal performance baseline but lacks an audited candidate bank here. Full default/red rows are in pusht_state_action_rank.csv; all nine audited models remain visible, including collapsed/weak cases.
