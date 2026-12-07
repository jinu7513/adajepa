> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# Source catalog and measurement provenance

Chapters reproduce or synthesize existing evidence with explicit cohort boundaries; this report does not claim independent replication. Same numeric values can recur as a narrative summary without being new experiments.

|Study|Primary entrypoints|
|---|---|
|action_relative_response_2026-12-04|[README.md](../action_relative_response_2026-12-04/README.md) · [RESULTS.md](../action_relative_response_2026-12-04/RESULTS.md)|
|anchor_response_factorial_2026-12-04|[README.md](../anchor_response_factorial_2026-12-04/README.md) · [RESULTS.md](../anchor_response_factorial_2026-12-04/RESULTS.md)|
|color_wasserstein_2026-12-02|[README.md](../color_wasserstein_2026-12-02/README.md) · [REPORT.md](../color_wasserstein_2026-12-02/REPORT.md)|
|default_shape_noise_pca_2026-12-04|[README.md](../default_shape_noise_pca_2026-12-04/README.md) · [REPORT.md](../default_shape_noise_pca_2026-12-04/REPORT.md)|
|domain_randomization_2026-12-02|[README.md](../domain_randomization_2026-12-02/README.md)|
|four_color_pca_2026-12-04|[README.md](../four_color_pca_2026-12-04/README.md)|
|head_tail_tradeoff_2026-12-02|[README.md](../head_tail_tradeoff_2026-12-02/README.md) · [REPORT.md](../head_tail_tradeoff_2026-12-02/REPORT.md)|
|long_training_2026-12-02|[README.md](../long_training_2026-12-02/README.md) · [REPORT.md](../long_training_2026-12-02/REPORT.md)|
|mechanism_analysis_2026-12-02|[README.md](../mechanism_analysis_2026-12-02/README.md)|
|paired_delta_2026-12-04|[README.md](../paired_delta_2026-12-04/README.md) · [RESULTS.md](../paired_delta_2026-12-04/RESULTS.md)|
|paired_pca_2026-12-04|[README.md](../paired_pca_2026-12-04/README.md)|
|paper_b_frozen_predictor_mechanism_2026-12-02|[README.md](../paper_b_frozen_predictor_mechanism_2026-12-02/README.md) · [REPORT.md](../paper_b_frozen_predictor_mechanism_2026-12-02/REPORT.md)|
|paper_b_predictor_compatible|[README.md](../paper_b_predictor_compatible/README.md)|
|paper_b_review_2026-12-03|[README.md](../paper_b_review_2026-12-03/README.md)|
|physical_action_response_2026-12-04|[README.md](../physical_action_response_2026-12-04/README.md) · [RESULTS.md](../physical_action_response_2026-12-04/RESULTS.md)|
|predictor_friendliness_2026-12-02|[README.md](../predictor_friendliness_2026-12-02/README.md)|
|pusht_deployment_seeds_2026-12-04|[README.md](../pusht_deployment_seeds_2026-12-04/README.md) · [RESULTS.md](../pusht_deployment_seeds_2026-12-04/RESULTS.md)|
|pusht_ood_deployment_seeds_2026-12-05|[README.md](../pusht_ood_deployment_seeds_2026-12-05/README.md) · [RESULTS.md](../pusht_ood_deployment_seeds_2026-12-05/RESULTS.md)|
|research_status_2026-12-02|[README.md](../research_status_2026-12-02/README.md) · [REPORT.md](../research_status_2026-12-02/REPORT.md)|
|s7_top_axes_ood_2026-12-02|[README.md](../s7_top_axes_ood_2026-12-02/README.md) · [REPORT.md](../s7_top_axes_ood_2026-12-02/REPORT.md)|
|snp5_L_action_analysis_2026-12-05|[README.md](../snp5_L_action_analysis_2026-12-05/README.md) · [RESULTS.md](../snp5_L_action_analysis_2026-12-05/RESULTS.md)|
|status_audit_2026-12-05|[README.md](../status_audit_2026-12-05/README.md)|
|subspace_geometry_followup_2026-12-02|[README.md](../subspace_geometry_followup_2026-12-02/README.md)|
|train_color_pca_2026-12-04|[README.md](../train_color_pca_2026-12-04/README.md)|

## Figure provenance

New figure01 reads the40 verified deployment cells, showing all five evaluation-seed rates and descriptive means. New figure02 reads published action-response summary CSVs for default/red and SNP5/L. New figure03 uses the published S7 default256 H1 block-position A/B/C estimates across conditions; it is a descriptive visualization with no pooled inference. PNG/PDF files and build_figures.py are included. Existing specialist figures embedded in chapters link to original artifacts and methods.

source_inventory.csv hashes the text/CSV inputs used by this review. operational_snapshot.json captures execution state. Historical snapshot dates remain part of source filenames; their presence in references does not mean this December5 report omits later work.

## Geometry–deployment companion

Figures04/05 and build_geometry_deployment.py join source geometry with completed CEM-ON success by model/condition. geometry_deployment_sources.json pins their inputs; four joined/correlation CSVs expose all rows, including baseline-adjusted success changes and S0 sensitivity. This is an aggregate association across existing models, not matched task-level inference or new deployment.

## December5 H3 magnitude/variance extension

[Report](../h3_magnitude_variance_2026-12-05/RESULTS.md) · [Per-start measurements](../h3_magnitude_variance_2026-12-05/per_start.csv) · [Default/red deployment join](../h3_magnitude_variance_2026-12-05/deployment_joined.csv) · [Provenance](../h3_magnitude_variance_2026-12-05/manifest.json). Reuses270 audited endpoint caches; no new model execution. Includes two PNG/PDF figures and four synthetic checks.

## December6 rank-origin analysis

[Three new chapters and figures](../rank_origins_2026-12-06/README.md) analyze113 Medium epoch caches, local/pooled fixed-history PushT action covariance, paired appearance components and matched physical probes. Medium C7 rank increases7.99→23.08 while prediction improves; its0/7 contrast is objective-confounded. PushT C6→C7 color-averaged rank falls93.51→27.76 while red block readout/action fidelity improve. D6→D7 is an adverse red contrast. This does not support universal low-rank causality or pure color-nuisance removal. No new training, inference or deployment was run.
