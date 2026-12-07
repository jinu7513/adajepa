> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Inventory before computation — predictor friendliness beyond linear probing

Starting public HEAD:7e22841d7b2088108c9bceb0b17d964179c4044e. Existing reports/checkpoints remain unchanged. New work below is CPU-only and uses validated frozen caches. No new GPU job, world-model objective, architecture or predictor training is authorized by this follow-up.

|Request|Status before this follow-up|Source / planned action|
|---|---|---|
|A1 Default→Default and Default→Red absolute linear probes|Existing, reuse|P2_topk_physical.csv full384; reproduce fixed-alpha fit only to apply the existing readout to aligned states; verify published baseline parity|
|A1 Red→Red oracle readout|Requires red calibration; cached features available|S7/C7 existing128 paired validation states from21trajectories;3outer folds14calibration/7test trajectories; nested trajectory CV for ridge. Add matched default-calibration readout to control smaller fitting cohort|
|A2 Translation / orthogonal+translation / affine alignment|Missing; cached recomputation with explicit red calibration|Same outer split, paired default/red calibration only; no held-out fit. Fit red→default within each encoder, never across encoders. Affine ridge tuned only inside calibration|
|A2 Paired-state error and unchanged-default-probe on aligned red|Missing; cached recomputation|128 out-of-fold states;21trajectory conditional bootstrap, source identities and CV recorded|
|A2 Pairwise physical distance preservation|Missing matched protocol; cached recomputation|Within each held-out fold, compare latent distance rankings to agent/block/angle distances. Orthogonal+translation preserves Euclidean latent distances by construction; no independent evidence from this identity|
|A3 Observed-delta block displacement/rotation and action probes|Existing, reuse|head_tail_tradeoff physical_action_probes.csv full384; P2_topk_action.csv. No claim based on predicted-delta action decoding|
|A3 Agent displacement / physical-action-effect decoding matched acrossS7/C7/D7|Partly missing|Use existing physical state arrays and feature/endpoint caches; CPU-only matched default readout if needed. Distinguish this new diagnostic from reused block probes|
|A3/B1 Action-response direction, amplitude and contact phases|Existing, reuse|subspace_energy_overlap.csv k16, geometry_phase_summary.csv, cross_color_response.csv; physical_bank_signal.csv and corrected bank contact labels|
|A3/B1 Goal ordering, native/vision/proprio elite regret H1/H3|Existing, reuse|projection_candidate_quality.csv stage3A full_native/full_visual/proprio controls; no repeated inference or duplicate plots|
|B1 Reachable/unreachable start summaries; block translation versus rotation costs|Missing summary / component split, caches available|Aggregate existing per-start scores by audited feasibility; split selected physical cost using original candidate banks, preserve native selection.15independent starts; paired-start bootstrap|
|B1 Correct/shuffled-action and copy errors by color|Existing, reuse|P2_conditional_action.csv; do not compare raw errors across encoders or confuse window and candidate denominators|
|B2 S7/C7 frozen encoders × matched fresh residual predictor|Design only; DO NOT LAUNCH|Existing approved C6/C7×Direct/Residual jobs are a different question and continue untouched. No new S7 predictor fit is added|
|Closed-loop ON/OFF controls|Existing or already running; read-only reuse|Prior report + live verified completion markers. Fixed-bank results are not deployment success|

Red calibration is post-hoc diagnostic, never zero-shot robustness. Original21validation trajectories are reused, not a fresh untouched research cohort. Training/default256windows remain a separate split. Record split namespaces because numeric episode IDs are local to each data split.
