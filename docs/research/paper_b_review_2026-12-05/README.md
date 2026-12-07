> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

**New December5 authorization:** [D0/D7/S7/C7 joint-training seeds0/1/2](../pusht_joint_training_seeds_2026-12-05/README.md): seed0 reused,8 new five-epoch fits registered for seeds1/2. This explicitly supersedes the earlier unapproved status for these specific runs; no extra seeds or deployment sweep are implied.

# Paper B — comprehensive research review, December 5, 2026

**Start here for the current research synthesis.** This report rebuilds the narrative from the original question through the December4/5 additions. It is not merely an addendum to December2. English chapters preserve detailed tables, methods, adverse results and uncertainty; original reports remain source evidence.

**Question: When does accurate action-conditioned prediction in latent space translate into reliable goal-conditioned decisions under appearance shifts?**

|Chapter|Purpose|
|---|---|
|[00 — Executive synthesis](00_EXECUTIVE_SYNTHESIS.md)|What the evidence now supports and why the research direction changed|
|[01 — Question, notation and protocols](01_QUESTION_AND_PROTOCOLS.md)|D/S/C, model bits, four evidence levels, seeds/cohorts and experiment types|
|[02 — Deployment and adaptation](02_DEPLOYMENT_AND_ADAPTATION.md)|All18 model seed100 results, completed40-cell repetition, ON/OFF controls and SNP/L extension|
|[03 — Geometry, PCA and distributions](03_GEOMETRY_PCA_AND_DISTRIBUTIONS.md)|Four colors, default/red pairing, T/SNP5/L, W2, effective rank, head/tail and overlap|
|[04 — Information and readout transfer](04_INFORMATION_AND_READOUT_TRANSFER.md)|S7 red oracle, full/top16, TRAIN-only mixed/pooled fits and physical decoder structure|
|[05 — Temporal deltas](05_TEMPORAL_DELTAS.md)|What changes under appearance, what the predictor follows, RMS/cosine/error distinctions|
|[06 — Action-relative prediction](06_ACTION_RELATIVE_PREDICTION.md)|Fixed history, counterfactual actions, zero-response and shuffle controls|
|[07 — Physical responses/contact](07_PHYSICAL_RESPONSES_AND_CONTACT.md)|Agent/block separation, readout/predictor cancellation, false motion and ranking|
|[08 — Anchor/response decisions](08_ANCHOR_RESPONSE_AND_DECISIONS.md)|Derivation, A/B/C/D, pairwise inversions, negative controls, H1/H3 limits|
|[09 — SNP5 and real L](09_SNP5_AND_REAL_L.md)|D7/S7/C7 extension, condition-dependent repair effects and native pathways|
|[10 — Frozen encoders/fresh predictors](10_FROZEN_ENCODER_FRESH_PREDICTORS.md)|12 completed fits and why lower loss can worsen decoded physical error|
|[11 — PointMaze Medium](11_POINTMAZE_MEDIUM.md)|Completed/running training, held-out red failure and missing deployment evidence|
|[12 — Status and reproducibility](12_STATUS_VALIDITY_AND_REPRODUCIBILITY.md)|Completed/running/prepared separation, invalidations, confidence units and provenance|
|[13 — Direction and decisions](13_RESEARCH_DIRECTION_AND_DECISIONS.md)|Claim matrix, ranked next questions, falsifiers and contribution boundary|
|[Sources](SOURCE_CATALOG.md)|Primary reports, methods, machine-readable measurements and plot provenance|

## Current empirical overview

![Five-seed closed-loop results](figures/01_five_seed_deployment.png)

![Four conditions of action-relative prediction](figures/02_action_response.png)

![S7 repair patterns change by condition](figures/03_s7_oracle_repairs.png)

For SNP5/L, all six direct B-minus-C block-position bootstrap intervals include zero; the repair plot shows means, not statistically resolved superiority. L histories/goals differ from T.

These figures intentionally show different evidence levels. Deployment is repeated closed-loop evaluation; action response is visual latent prediction at fixed history; oracle repairs are privileged fixed-bank physical rescoring. They cannot be read as one common performance scale.

## Status at report capture

Default/red repetitions:40/40 complete. OOD extension:12 seed100 cells reused plus48 registered new cells; see operational_snapshot.json for exact progress at capture. Medium D0/D7/S7/S0 training complete, C0/C7 running. S6 unexecuted; Medium research deployment unavailable. New OOD work continues independently of this documentation task.

For a quick research decision, read00→02→06→08→09→13. For a full technical review, read all chapters. Current execution status is also maintained in [CURRENT_STATUS.md](../CURRENT_STATUS.md). Do not infer unreported completion from elapsed time.

**Geometry linked to actual deployment:** [Chapter03](03_GEOMETRY_PCA_AND_DISTRIBUTIONS.md) now places actual success rates beside W2/rank/response metrics, with two new scatter figures and descriptive correlations. Single-seed and five-seed outcomes are separate.

**Magnitude and variance added:** [H3 follow-up](../h3_magnitude_variance_2026-12-05/RESULTS.md) tests scale calibration, candidate spread, centroid error and success associations, including C6 and C4/C5 counterexamples.

**December6:** [Effective-rank origins](../rank_origins_2026-12-06/README.md): epoch trajectories, state/action covariance and physical information, including counterexamples to a universal rank-reduction story.
