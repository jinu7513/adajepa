> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Audit update before computation — December 2, 2026

Public worktree HEAD: ac96a64eabaed51f98ecdf4141f23338362229b9 (newer than the handoff reference fb3e1c7). Live source remains separately hashed. Read the current AGENTS/context route, STATE/KNOWN_ISSUES/START_HERE, prior dated report and mechanistic report/design; the researcher clarified that useful directions need not equal leading variance PCs, and smaller rank is not assumed better.

## Reuse inventory

|Measurement|Valid existing artifact|Missing extension|
|---|---|---|
|P1 native costs, endpoints, copy and no-action|`../mechanism_analysis_20261202_v1/cache`, seven models; `p3_candidates/cache`, C4/D6|Reuse full weighted384visual+10proprio arrays; no model rollout needed|
|Shared physical H1/H3 banks|`factorial16/transition_geometry_followup/20261201_v2/full_h{1,3}/bank`, live-shape-color-v2|Check hashes, distinct15trajectories, exact-goal candidate, full replay/render checks|
|Train/default state PCA inputs|P2_manifest feature sources: S0/C0/C5/C6/C7/D7/S7,256 common train windows|C4/D6 missing this particular cohort. Extract only their256 train/default encoder states on CPU, with identical plans; checkpoints present. Do not mix864-window replay PCA into this comparison|
|Physical/action probes|P2_topk_physical/action; corrected robustness-suite curves for C4/C5,C6/C7,D6/D7|Reuse with original cohorts/probe tuning explicitly labelled; no synthetic missing agent probe|
|Original spectra/R(k)/choices|P3a_Rk, spectra, matched_pair_metrics, candidate_quality|Join rather than remeasure|
|Actual/predicted action-effect subspaces|Per-start arrays present|Fit candidate-centered covariances, equal start weight;3-fold grouped cross-fit on default starts, transfer to paired red|
|3A visual error/cost top-tail|Not yet done|CPU projections, native visual normalization, fixed proprio, tie-aware elites|
|3B one-step increment edit|Not yet done|H1 cached endpoints/current states suffice; no GPU inference or weight update needed|
|H3 intervened rollout/closed-loop|Not run|Deferred, not authorized. H3 cost projection is metric sensitivity only|

At audit, S7 epoch5/CEM default94% and red76% are verified from prior completed markers. S7 GD is still on GPU0; new SNP5/L/SNP1 CEM-ON queue is running on GPU2 (SNP5 first). Medium preparation remains READY with training_started=false. GPU1 is reserved by unrelated queues; use CPU for this task. Recheck completion at report time.

## New protocol

Nine models: C4,C5,C6,C7,D6,D7,S0,C0,S7. All use384D visual coordinates; stored P1 visual vectors are divided bysqrt384 and will be unscaled. Cache nv=384 verifies a single pooled/global visual vector, so this matches native visual cost. Proprio10D is kept separate, with its exact native contribution. No action channel is included in visual PCA or planning cost.

State PCA: identical256 TRAIN/default windows. Actual and predicted effect PCA: same15 validation starts×32candidates; split starts into3folds (10fit,5test), fit default-only response bases and evaluate held-out default/red. Full-bank candidate means define responses; ranking uses H3 goal-excluded31 as PRIMARY and32 as calibration. Bases therefore estimate the original32-proposal distribution; this is disclosed rather than silently changing it. Red never enters basis fitting. Effective rank and gaps refer to fit spectra. If requested k exceeds numerical rank, report valid dimension and undefined equal-k overlap rather than inventing null axes.

3A: top/tail error and visual goal-cost terms recompose to native384D MSE; add unchanged native proprio separately. This changes the scored metric, not model output.3B: H1 only, edit predicted visual increment p-z for every architecture; preserve full dimensionality, proprio and goal. Random orthogonal controls use a fixed seed list; energy-matched random controls are explicitly rescaled and report exact/unsupported matching. H3 autoregressive editing is deferred. No new checkpoints, training, banks, MPC or inverse/Jacobian fitting.

All uncertainty is exploratory, unadjusted, grouped by the15 independent starts. Cross-fit bases overlap between folds; a bootstrap conditional on fitted bases does not capture basis-estimation uncertainty. Existing physical probes have other cohorts and are not merged as a learning curve. Cost proxies are derived threshold-normalized physical scores, not a native scalar reward.

## Completion addendum

The CPU extraction and cached analysis completed.17 numerical/render/replay tests passed.540 cached endpoints,30 physical banks and all9 checkpoint identities were checked.3A decompositions and3B H1 edits are complete; no H3 intervened rollouts or new training/deployment. H1 unscaled projection rankings are mathematically identical to corresponding3A metric rankings, verified16,740 rows: do not double-count this evidence. S0/S7 lack the864-window auxiliary intervention physical-readout cache, so those optional cells stay unavailable. Existing P2 readouts remain separate. S7 SNP5 finished34/50 at13:20EST; L continues and SNP1 is queued in the separately authorized worker.
