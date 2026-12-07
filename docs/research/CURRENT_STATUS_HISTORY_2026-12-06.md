> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](CURRENT_STATUS.md) and its rebuilt report.

**December6 authorized oracle pilot:** [S7 Default/Red visual-oracle MPC](oracle_visual_pilot_2026-12-06/README.md) implemented and registered:4 cells ×8 tasks, adaptation OFF, reduced CEM32 candidates/2 iterations, original25-control horizon. CPU replay/configuration and actual checkpoint/replan smoke checks passed; no complete deployment outcomes yet. One exclusive job capped at8 hours/8GiB; existing queue priorities and training preserved. B/C are candidate diagnostics only.

**December6 execution repair:** [Hydra entrypoint fix and preserved failed pilot](deployment_config_repair_2026-12-06/README.md). Medium D0/default failed before rollout; absolute original config paths now pass all54 real entrypoint configuration checks. Existing15 tests pass. Failed pilot is requeued pending an exclusive GPU; other jobs and active training are preserved. Fresh deployment received the same preventive fix. No new deployment result.

**December6 full384D geometry audit:** [Widening versus coordinate reorganization](full384_color_geometry_2026-12-06/RESULTS.md). S7 Red/default radius1.219 in PCA3D but1.022 in384D; full pair-distance Spearman0.896. Translation+scale explains38.3% out of fold, Red-oracle orthogonal+scale88.7%. TRAIN-only canonicalization transfers partially; no mapped deployment or causal success claim.128 matched windows/21 trajectories; cache-only, six tests passed.

**December6 native-latent follow-up:** [Visual/proprio/full A/B/C/D with all reference actions](native_anchor_response_2026-12-06/RESULTS.md). S7 red H1 visual native top1 regret is A0.1052, B0.1043, C0.0017 (reference0); reference averaging gives B0.1066/C0.0650. Thus the decoded block-position anchor finding does not generalize to native visual cost. H3 reference sensitivity and adverse oracle repairs are retained. Cache-only original-joint analysis, not fresh-predictor deployment.

**December 6 approved and registered:** [Matched S7/C7 fresh predictor + data efficiency](matched_fresh_predictor_design_2026-12-06/EXECUTION.md):36 fits,24 adaptation-OFF cells (1200 tasks),16 exclusive GPU-hour/40GiB ceiling. New explicit user approval supersedes earlier budget-pending instructions for this scope only. Six CPU tests passed; execution is queued behind existing work, not completed training/deployment.

**December 6 matched fresh-predictor preparation:** [S7/C7 protocol and CPU compatibility audit](matched_fresh_predictor_design_2026-12-06/README.md). All12 legacy snapshots passed native prediction/interface checks; four tiny synthetic CPU CEM checks passed. Proposed same-color main comparison:12 fits, or36 with nested data budgets;24 adaptation-OFF deployment cells. No new training/deployment is queued; explicit compute-budget selection remains pending. Existing cross-color C6/C7 results remain separate controls.

**December6 completed cache analysis:** [Rank origins](rank_origins_2026-12-06/README.md):113 Medium epoch snapshots plus PushT state/action covariance and matched physical probes. Rank can increase as prediction improves; C6→C7 rank reduction persists after TRAIN-color averaging. No new inference/training/deployment. Residual-only epoch onset and independent-seed causality remain unresolved.

**December 6 Medium OOD extension:** [SNP1/SNP5 and one held-out maze](medium_ood_deployment_2026-12-06/README.md) registered as18 additional50-task cells. With default/red:30 cells/1500 outcomes. Existing training is preserved; these are queued evaluations, not completed success rates. SNP keeps the default targets; the alternate maze has its own connected start/goal bank.

**December 6 Medium update:** All six epoch20 training checkpoints are complete and payload-validated. [Default/red deployment is now registered](medium_deployment_2026-12-06/README.md):12 cells ×50 tasks, seed100, original Medium encoder+predictor adaptation and visual-only cost. GPU0/1/2 currently train PushT seed1 D7/S7/C7. Medium deployment is queued, not completed; the D0/default technical pilot gates the other11 cells. This supersedes older C0/C7-running and unregistered-deployment descriptions.

**December 5 H3 magnitude/variance follow-up:** [Cache-only results and figures](h3_magnitude_variance_2026-12-05/RESULTS.md). D7 red response scale is inflated; S7/C7 are close to actual scale, but C6 shows calibration alone is insufficient. Predicted variance has little model-level association with success; common centroid bias and action correspondence are separate. All270 caches verified; no new inference/training/deployment.

**New December5 authorization:** [D0/D7/S7/C7 joint-training seeds0/1/2](pusht_joint_training_seeds_2026-12-05/README.md): seed0 reused,8 new five-epoch fits registered for seeds1/2. This explicitly supersedes the earlier unapproved status for these specific runs; no extra seeds or deployment sweep are implied.

**Latest comprehensive synthesis (December 5):** [14-chapter report with all subsequent analyses, deployment repetitions and research-direction decisions](paper_b_review_2026-12-05/README.md). Use this for the current narrative; older reports retain their original evidence and scope.

# Current research results and execution status

Verified December 5, 2026 (America/New_York). This dated audit supersedes operational claims in older reports; it does not replace their numerical cohorts or erase invalidated measurements. [Audit evidence](status_audit_2026-12-05/live_audit.json) and [document inventory](status_audit_2026-12-05/document_inventory.json).

## Completed

|Study|Verified result / scope|Detailed evidence|
|---|---|---|
|PushT S7 joint model|Seed0 epoch5 training complete; seed100 CEM ON default94%, red76%; CEM OFF90%/74%; SNP1 82%, SNP5 68%, real L78%|[S7 controls](predictor_friendliness_2026-12-02/README.md), [OOD](long_training_2026-12-02/S7_OOD_COMPLETED.md)|
|Five deployment seeds|D0/D7/S7/C7 × default/red × seeds100–104: **40/40 complete**, 2,000 outcomes including400 reused|[All seed-specific outcomes](pusht_deployment_seeds_2026-12-04/RESULTS.md)|
|Frozen predictors|C6/C7 × Direct/Residual ×3 initialization seeds: **12/12 complete**, 10,000 updates each; not encoder-training repetitions|[Mechanism and cancellation](paper_b_frozen_predictor_mechanism_2026-12-02/REPORT.md)|
|Medium training|D0/D7/S7/**S0** complete epoch20, final checkpoints present and hashed in this audit|[Live verification](status_audit_2026-12-05/live_audit.json)|
|Medium held-out red diagnosis|D0/D7/S7 completed paired latent evaluation; red prediction/copy24.12/56.93/3.68, all worse than copy. S0 has not been added to this paired evaluation|[Paired report](paper_b_predictor_compatible/medium_red_validation/REPORT.md)|
|Readout and geometry|TRAIN-color readouts, full/top16, color/shape/noise PCA, Wasserstein and temporal deltas complete for their documented cohorts|[Readouts](paper_b_predictor_compatible/pooled_readout/REPORT.md), [PCA](four_color_pca_2026-12-04/README.md), [shape/noise](default_shape_noise_pca_2026-12-04/README.md), [deltas](paired_delta_2026-12-04/RESULTS.md)|
|Action-relative and physical diagnostics|Default/red joint H1, anchor/response factorial, H3 with documented bank differences, plus D7/S7/C7 SNP5/real-L H1 complete|[Action responses](action_relative_response_2026-12-04/RESULTS.md), [physical](physical_action_response_2026-12-04/RESULTS.md), [factorial](anchor_response_factorial_2026-12-04/RESULTS.md), [SNP5/L](snp5_L_action_analysis_2026-12-05/RESULTS.md)|

## Running, prepared and unresolved

- **Newly registered December5:** [SNP1/SNP5/L five-seed deployment extension](pusht_ood_deployment_seeds_2026-12-05/README.md):4 existing joint models ×3 conditions ×5 evaluation seeds =60 cells,12 reused and48 new. This is separate from the completed40 default/red cells. No retraining.

- **Running:** Medium C0 on GPU0 and C7 on GPU1, verified live processes and queue status. GPU2 worker is waiting; instantaneous idle status is not an instruction to launch work. No job was changed by this documentation audit.
- **Prepared, not executed:** bounded S6 five-epoch control and default/red CEM. No S6 epoch5 checkpoint; last admission attempt was blocked. No automatic S6 waiting daemon. Do not describe the old three-GPU blockage as today's resource state.
- **Not completed:** Medium closed-loop research evaluation; matched S7/C7 fresh-predictor study and fresh C7 predictor deployment; additional independent joint-training seeds. Existing C6/C7 fresh-predictor training is complete and is a different study.
- **Open scientific questions:** predictor versus readout attribution, reliable goal-conditioned decisions, independent training/noise realizations, and H3 SNP5/L replication. Prepared proposals are not executed results.

## Interpretation that remains current

D0 is the main performance baseline. S7 retains useful red planning despite poor default-trained physical readout; red calibration is an oracle diagnostic. Full representations outperform top16 in action probes across all five conditions; top16's red-position advantage is not universal. Low latent loss, effect-subspace overlap, physical readout accuracy and planning success are distinct metrics.

S7 predicts action-relative latent changes in red/SNP5/L. Red block-ranking diagnostics benefit from oracle anchor; in L, oracle response gives the larger mean benefit for all three models. Direct repair-comparison intervals still include zero. Thus S7 is not universally an anchor-only failure. Physical oracle rescoring uses privileged simulator information and is not deployment. L replays change physical histories/goals; SNP5 fixes a shared noise realization across candidates.

The current question is: **When does accurate action-conditioned prediction in latent space translate into reliable goal-conditioned decisions under appearance shifts?** Keep representation distribution, task/action information, predictor compatibility and planning utility separate.

## Reading guide

Use this page for status, the linked result reports for measurements, and the [December3 review](paper_b_review_2026-12-03/README.md) for the earlier detailed synthesis. Older dated reports retain historical evidence; status annotations identify superseded execution claims. Check live artifacts again before scheduling. No checkpoint, gate, invalidation ledger or protocol was overwritten.
