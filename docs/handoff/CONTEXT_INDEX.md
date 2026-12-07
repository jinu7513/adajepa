**December6 authoritative refresh and preservation:** [Rebuilt review](../research/paper_b_review_2026-12-06/README.md). All six Medium fits and100 original-joint deployment cells are complete. D0/D7 seed1 joint fits are complete; three other fits run. Medium/fresh/oracle deployments are queued, not complete. Large-file preservation is explicitly user-authorized via GitHub Releases; never commit weight blobs into Git or copy credentials. Recheck the preservation ledger and live queue before claiming completion.

**December6 full384D geometry audit:** [Widening versus coordinate reorganization](../research/full384_color_geometry_2026-12-06/RESULTS.md). S7 Red/default radius1.219 in PCA3D but1.022 in384D; full pair-distance Spearman0.896. Translation+scale explains38.3% out of fold, Red-oracle orthogonal+scale88.7%. TRAIN-only canonicalization transfers partially; no mapped deployment or causal success claim.128 matched windows/21 trajectories; cache-only, six tests passed.

**Latest comprehensive synthesis (December 5):** [14-chapter report with all subsequent analyses, deployment repetitions and research-direction decisions](../research/paper_b_review_2026-12-05/README.md). Use this for the current narrative; older reports retain their original evidence and scope.

> **Status reconciled December 5, 2026:** [Current results and execution status](../research/CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Minimal context map for the next session

**Starting a fresh session:** read [Paper B new-chat handoff](PAPER_B_NEW_CHAT_HANDOFF.md). It consolidates the current hypothesis, exact result/cohort distinctions, runtime paths, implemented versus proposed work, and approval boundaries. Historical directions below remain evidence, not a request to restart old work.

Read `AGENTS.md`, then the current direction below. Follow **one relevant route**, rather than loading all historical reports or numeric files. Read `KNOWN_ISSUES.md` before interpreting or recomputing old measurements; check live artifacts for status questions.

## Current intent — updated after the mechanistic report

- Lead with **domain randomization / color diversity**, using D7→S7 as the primary comparison. S7→C7 tests the incremental effect of cross-color source/target pairing. Same-window is a scientifically interesting candidate because appearance information can remain predictable; it is not yet proven superior.
- The hypothesis is **not** “smaller rank is always better” or “top16 variance PCs are enough.” It concerns a useful, potentially compact structure that organizes information so the predictor can exploit it. Top-variance PCs need not be the useful directions. The broader hypothesis remains open.
- Compare D7/S7/C7 for appearance-dependent state geometry, physical/action information, and prediction quality. PCA is descriptive; high rank or invariance alone is insufficient.
- The user authorizes measured lightweight evaluation concurrency as well as long training. CEM showed high load; use exclusive priority S7 OFF execution, not blind co-location. Registered budgets: Medium D/S/C0,7 seed0 ×20epochs; frozen C6/C7×Direct/Residual,3predictor initialization seeds ×10,000updates. Inspect the live queue before restarting; older "unlaunched" notes are historical.

## Paper B continuation

See [verified Paper B status](../research/paper_b_predictor_compatible/STATUS.md), [charter](../research/paper_b_predictor_compatible/RESEARCH_CHARTER.md), and [next checks](../research/paper_b_predictor_compatible/NEXT_DECISIVE_CHECKS.md). S6 is bounded and ready but unlaunched (the earlier GPU-blocked attempt is historical); Medium D0/D7/S7/S0 are complete and C0/C7 are running at the December5 audit; new joint seed sweeps require explicit approval.

## Latest frozen-predictor mechanism

[New short handoff](../research/paper_b_frozen_predictor_mechanism_2026-12-02/GPT_HANDOFF.md): lower latent loss with worse physical readout is explained by decoder-error cancellation, while weighted predictor error actually falls. Oracle sensitivity and original-predictor action/planning bridge completed; fresh-predictor candidate bank remains missing. Read this before attributing the contradiction to error increasing in physically sensitive directions.

## Read only what answers the task

|Task|Start here|Open more only if needed|
|---|---|---|
|Compare S7 top PCs under default/red/SNP/L|[S7 top-axis short handoff](../research/s7_top_axes_ood_2026-12-02/GPT_HANDOFF.md)|[Report and figures](../research/s7_top_axes_ood_2026-12-02/REPORT.md): top16 helps red block probe but harms default/noise/L; distinguish probe, projected error, candidate score and deployment|
|Explain poor S7 red physical probe despite useful control|[Predictor-friendliness report](../research/predictor_friendliness_2026-12-02/S7_C7_PREDICTOR_FRIENDLINESS.md)|[Technical appendix](../research/predictor_friendliness_2026-12-02/TECHNICAL_APPENDIX.md): new red calibration/alignment, completed S7 OFF controls; fresh S7/C7 predictor design only, no new fit authorized|
|Understand all current results / draft a paper|[Consolidated GPT handoff](../research/research_status_2026-12-02/GPT_HANDOFF.md)|[Current status](../research/CURRENT_STATUS.md): deployment, interactions, adaptive controls, frozen-predictor results and scheduling|
|Analyze head/tail information or choose a split|[Head/tail short handoff](../research/head_tail_tradeoff_2026-12-02/GPT_HANDOFF.md)|[Report/figures](../research/head_tail_tradeoff_2026-12-02/README.md); dimension, energy and score coefficient are different ratios|
|Check current training / GPU use|[Authorized queue protocol](../research/long_training_2026-12-02/README.md)|`${ANALYSIS_ROOT}/long_training_20261202/REPORT.md` and `dashboard.json` are live; GitHub is a snapshot|
|Compare color distributions /3D PCA|[Wasserstein report](../research/color_wasserstein_2026-12-02/REPORT.md)|`distances.csv`, `all_color_pairs.csv`; preserve paired-state controls and normalizers|
|Understand the current scientific question|[Domain randomization and useful directions](../research/domain_randomization_2026-12-02/README.md)|Its PCA figures / `directional_prediction.csv`|
|Understand encoder versus predictor separation|[Four-cell design](../research/mechanism_analysis_2026-12-02/HYPOTHESIS_REVISION_AND_ENCODER_PREDICTOR_STUDY.md)|[Budget/design details](../research/mechanism_analysis_2026-12-02/NEXT_DECISIVE_EXPERIMENTS.md)|
|Understand the latest residual/subspace result|[New short handoff](../research/subspace_geometry_followup_2026-12-02/GPT_HANDOFF.md)|[Report + figures](../research/subspace_geometry_followup_2026-12-02/README.md);3A/3B H1 ranking equivalence is essential|
|Understand completed mechanistic evidence|[Short GPT handoff](../research/mechanism_analysis_2026-12-02/GPT_HANDOFF.md), with its interpretation-clarification note|Relevant section of [full report](../research/mechanism_analysis_2026-12-02/MECHANISM_REPORT.md)|
|Find one graph or numeric claim|[Figure/data index](../research/mechanism_analysis_2026-12-02/README.md)|Filter the named CSV/JSON by model/color/horizon; do not dump the whole file|
|Check S7 SNP/L evaluation|`same_window_ood_20261202/status.json` and `report.md` under FACTORIAL_ROOT|`scripts/same_window_ood.py`; SNP5→L→SNP1, GPU2, launched13:10EST; all3complete: SNP1 41/50,SNP5 34/50,L39/50|
|Check status / continue on another server|[STATE.md](STATE.md) latest section|Live completion markers/checkpoint hashes; [MIGRATION.md](MIGRATION.md) only for migration|
|Check model bits and budgets|[EXPERIMENTS.md](../research/EXPERIMENTS.md)|Exact relevant config / checkpoint manifest|
|Audit an old measurement|[KNOWN_ISSUES.md](KNOWN_ISSUES.md)|Only the source script and artifact named there|

## Retrieval rules that save context

- Latest user direction takes precedence over earlier narrative. Old dated evidence stays useful; old interpretations may be qualified by the current direction above.
- Search filenames with `rg --files`; use `rg -n` and bounded line reads for code. Parse JSON and print only selected keys/rows.
- Start with one summary and one relevant evidence file. Avoid concatenating README, all reports, STATE history, every manifest and all logs.
- `P1_paired_CI.json` and full per-start CSVs are large. Filter `model`, `color`, `horizon`, `pool`, `method` and metric before displaying anything.
- Do not load binary caches, weights or full paper text merely to answer a status/documentation question. Reuse validated cached evidence before inference.
- Preserve protocol distinctions:15 P1 starts;128 P2 windows from21 trajectories; historical replay readouts use another cohort. Task/predictor seeds are not encoder-training seeds.
- Keep a short progress note with objective, verified source paths, completed steps and next action; avoid repeatedly restating the full research history.

## Essential model map

D=default-only, S=same random input/target color per window, C=different input/target training colors. S/C train on default/blue/green; red is held out. Bits: residual1, observed-delta inverse2, SIGReg4. D7/S7/C7 share all three components and source initialization. Do not claim S7 beats C7 from the current76% versus84% red result, or that their uncertain difference proves equivalence. Exact evaluation cut and limitations are linked with the results.
