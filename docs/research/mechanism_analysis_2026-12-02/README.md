> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Mechanistic analysis: results, hypothesis revision and figures

**December 2, 2026, 12:51 EST evidence cut.** Frozen analysis is complete; the proposed fresh-predictor study has not run. This is a curated public copy of the versioned local analysis bundle.

- [Full Results/Discussion report](MECHANISM_REPORT.md)
- [Hypothesis revision and detailed encoder × predictor experiment](HYPOTHESIS_REVISION_AND_ENCODER_PREDICTOR_STUDY.md)
- [Compact GPT handoff](GPT_HANDOFF.md)
- [Ranked next experiments and approval requirements](NEXT_DECISIVE_EXPERIMENTS.md)
- [Audit](AUDIT.md), [hypotheses/falsification map](HYPOTHESES.md), [public provenance](PUBLIC_PROVENANCE.json)

## What changed the interpretation?

C7 preserves transferable physical information under red and has favorable H3 candidate quality, but **neither low rank, top16 coverage, residual alone nor broad rank correlation explains all results**. C7 is not consistently better at H1. C4→C5 and D6→D7 can improve geometry measures while worsening choice. S7's red adaptive-ON deployment is38/50 versus C7's42/50; the paired8pp difference has95%CI[−2,+20], so necessity of cross-window pairing remains unconfirmed.

The strongest revision is to distinguish representation content, conditional prediction and physical decision quality. The new hypothesis is exploratory; a proposed frozen-encoder2×2 would test whether C7 features help a newly trained predictor independently of residual parameterization.

## Figure 1 — Prediction versus realized cost, H1

![H1 native-cost ladder](figures/P1_ladder_h1.png)

[Vector PDF](figures/P1_ladder_h1.pdf). H1 is5 simulator controls. P uses predicted endpoints; E encodes realized endpoints. Both use native stage0 visual+proprio cost. Upper panels show within-start Spearman with physical proxy; lower panels show top5 regret. Error bars bootstrap15 independent starts, not480 branches. Only7/15 starts have a successful candidate at this horizon. C7 does not uniformly dominate this comparison.

## Figure 2 — Prediction versus realized cost, H3

![H3 native-cost ladder](figures/P1_ladder_h3.png)

[Vector PDF](figures/P1_ladder_h3.pdf). H3 is15 simulator controls. The all32 pool includes an exact goal candidate; E can recognize it. Do not treat full-bank zero best-candidate E regret as independent proof of a good representation. Exact-goal-excluded results are retained in the tables. Broad Spearman is misleading for S0 because proprio can carry the ranking while visual-only decisions remain poor.

## Figures 3–4 — Oracle repairs

![H1 oracle repairs](figures/P1_oracle_h1.png)

![H3 oracle repairs](figures/P1_oracle_h3.png)

P is unmodified prediction; C substitutes the true candidate mean; R substitutes true candidate-relative responses; E is the realized latent. All use the same native goal metric. These true-future repairs cannot be deployed. C7 H1 benefits from response repair; this does not generalize to H3. D7's H3 response-repair mean is dominated by large adverse cases, with wide uncertainty. Reducing an MSE component is not guaranteed to improve physical decisions.

## Figure 5 — Center and action-relative response error

![Center/response decomposition](figures/P1_center_response.png)

Components are divided by summed observed candidate-response energy in each model/condition. The y-axis is logarithmic. This is not a cross-model raw-MSE comparison or a fraction of global state variance. See the raw decomposition table for absolute energy, normalization denominators and valid cosine counts.

## Figure 6 — Physical information versus PCA dimension

![Top-k physical readouts](figures/P2_topk_physical.png)

[Vector PDF](figures/P2_topk_physical.pdf). Train/default PCA, refit inside3-fold training-trajectory CV; no red fitting or per-PC whitening. The plotted error is relative to a train-constant baseline. Full means all384 native visual dimensions. Data are128 paired validation windows from21 trajectories. C7's full red block readout is much better than its top16 readout. S0's extreme red errors are unbounded linear extrapolation, not literal deployed block errors or proof of no nonlinear information.

## Figure 7 — Action content in observed changes

![Top-k action readouts](figures/P2_topk_action.png)

Readouts use observed latent changes, projected on state PCs, to predict normalized action chunks. This is neither the trained inverse MLP nor a direct measure of causal physical accuracy. S0's high transition coverage does not provide a useful action readout. Correct/shuffled/zero-action predictor interventions are separately reported below.

## Figure 8 — Appearance versus state-index variance

![Balanced paired-color variance partition](figures/P2_variance_partition.png)

Balanced default/red paired observations permit an orthogonal color-mean, state-index-mean and color×state-interaction decomposition. S0's color-mean fraction is96.20%; C7's is0.12%. “State-index” includes all state-correlated visual content, not exclusively physics. Interaction is not automatically noise, and no independent measurement-noise term is identifiable from unreplicated renders.

## Figure 9 — Variance concentration alongside physical readout error

![Variance versus physical content](figures/P2_variance_vs_content.png)

[Vector PDF](figures/P2_variance_vs_content.pdf). Left: train/default variance explained. Right: held-out red block-position Euclidean RMSE in pixels. Concentrating variance is not sufficient for good readout, and a good readout is not sufficient for planning. In particular C7 top16/full red block RMSE is47.01/15.33px; C0 is26.56/25.25px. The different ordering at top16 versus full cautions against choosing a favorable k after inspecting outcomes.

## Numeric evidence and reproducibility

|Analysis|Machine-readable artifacts|
|---|---|
|Native decision ladder|[Per-start costs/choices](P1_cost_ladder.csv), [paired intervals](P1_paired_CI.json)|
|Oracle/decomposition|[Repairs](P1_oracle_repair.csv), [errors/energies](P1_error_decomposition.csv)|
|Changed-metric sensitivities|[Detailed rows](P1_auxiliary_metric_sensitivity.csv), [summary](P1_auxiliary_metric_summary.json)|
|Constant-cost tie artifact|[Tie-aware controls](P1_tied_controls.json)|
|Physical/action content|[Variance partition](P2_feature_content.csv), [physical probes](P2_topk_physical.csv), [action probes](P2_topk_action.csv), [uncertainty](P2_uncertainty.json)|
|Action interventions|[Correct/shuffled/zero](P2_conditional_action.csv), [cross-appearance effects](P2_cross_appearance_effect.csv), [intervals](P2_cross_appearance_CI.json)|
|Contact|[Bank counts](P2_contact_bank_counts.csv), [start-phase regret](P2_start_phase_regret.json), [separate historical physical readouts](P2_reused_contact_probes.csv)|
|Same-loss residual pairs|[Geometry/readout metrics](P3a_matched_pair_metrics.csv), [R(k)](P3a_Rk.csv), [spectra](P3a_spectra.json), [CKA](P3a_CKA.csv), [candidate quality](P3a_candidate_quality.json)|
|Saved snapshots|[Training metrics](P5_training_snapshot_metrics.csv), [color/action](P5_color_and_action.csv), [subspace drift](P5_subspace_drift.json)|
|Deployment and tests|[Paired S7/C7 evidence](latest_deployment_evidence.json), [artifact validation](artifact_validation.json)|
|Identity and code|[Public provenance](PUBLIC_PROVENANCE.json), [file checksums](files.sha256), [analysis source copies](scripts/)|

Eighteen unique deterministic tests passed; six local tests were rerun after the numerical-tie scoring correction. Additional validation reproduces cached reset/replay state, contact and pixels exactly, checks300 cost comparisons against prior inference, and checks12,960 reported candidate selections including supplemental C4/D6 rows.

**Cohorts are not interchangeable.** P1 uses15 independent starts×32 correlated candidates. New P2 uses128 windows/21 validation trajectories with grouped3-foldCV. Historical P3 readouts use270 windows/15 validation trajectories and fixed-alpha ridge. P5 uses the existing held-out-training-trajectory tuning protocol. Confidence intervals are exploratory/unadjusted and do not measure encoder-training seed uncertainty.

Scripts are exact source copies for audit, not a standalone installed package. They retain server-specific imports and original directory expectations. Reconstruct the original analysis folder, restore the valid bank/checkpoints/reused caches named in `PUBLIC_PROVENANCE.json`, and copy the scripts to that analysis root before reproduction. Do not run `p1.py` or `p2.py` assuming Git contains their data; they can trigger frozen inference when caches are absent. No fresh-predictor training launcher is included.

All nine PNG figures and all four available vector PDFs are included, with per-start tables, confidence intervals and analysis code. Checkpoints, image/latent caches, private raw logs, recovery archives and credentials remain outside Git. The original local evidence bundle is unchanged; public document links/provenance are adapted for this repository. Earlier dated reports remain historical records, not current status.
