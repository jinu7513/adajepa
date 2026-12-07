> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Short research handoff: head versus tail

Read REPORT.md only for the question you need; figures/data are indexed in README.md. Current hypothesis is task-useful, predictor-compatible structure, not “low rank always wins.” Domain randomization is the primary comparison: D7→S7; S7→C7 adds cross-color pairing.

New completed CPU analysis:

- C7 head16 has77.35% default training-state variance. Under red, block position head/tail/full readout47.01/69.96/15.33px, observed block displacement12.57/12.88/7.37px, action NMSE.469/.507/.258. Complementary linearly readable information; no causal predictor-use claim. Rotation does not show the same clear benefit.
- S7 full/default block readout10.68px becomes80.51px on red, versus head16 24.19→57.72px. Full action readout still beats either band on red. Transfer failure is target-dependent and does not prove information is absent. S7's useful historical red planning is not contradicted by a failed default-trained linear probe.
- C7 candidate-centered red H3 action-effect energy: head16 64.9%, tail35.1%. Pooled normalized response error.328/.659; color-relative deformation.054/.095. D7 errors are large in both bands; S7 has appreciable deformation in both. Keep these separate from temporal-window probes and from averages of per-start ratios in older reports.
- Search state/actual-effect/predicted-effect bases ×k4…128 ×9head weights. Default-only10fit/5held-out starts,3folds; H3 exact-goal-excluded31candidates. Mean-energy-calibrated vision plus unchanged proprio. C7 red native→selected regret.405→.430; S7.389→.474; D7 3.757→3.877. No reliable improvement; C7 default gets worse. Fold choices vary widely. Uniform visual-gain control included.
- α is a coefficient, not dimension or realized-energy fraction. C7 one fold α.125 still puts90.7% of weighted visual fit cost in the head. Do not recommend a universal ratio from this sweep.
- Six numerical tests pass; cache identities checked; all plots and derived evidence published. No new GPU jobs or planner deployments for this analysis. Existing Medium and encoder×predictor training continues under its previous authorization.

Protocols: probes7models256train/128val windows from21valtrajectories; candidate analysis9models15starts. D0 candidate cache and C4/D6 complete common probe caches are absent. Red never selects readout parameters or metric policies. Conditional bootstrap intervals omit fitting/selection uncertainty; only one encoder-training seed and already examined cohorts.

Best next diagnostic: keep the same PCA basis and compare default-only versus pooled TRAIN-color readouts before concluding S7 tail lacks information. Then contact/motion-conditioned content and controlled predictor fitting. Neither this pooled-color follow-up nor a new branchwise training method was run here.
