> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Next research discussion: decoder cancellation, not increased sensitive error

December2,2026,19:04EST audit. Active branch research/paper-b-predictor-compatible; entry HEAD5cfad57 includes the independently added epoch-preservation monitor. This analysis preserves that work. Read REPORT.md and METHODS.md; all numeric provenance is in the adjacent CSV/JSON files.

**Question answered conditionally:** why does Residual reduce latent error yet worsen decoded physical XY? In all six paired red fresh-predictor comparisons, ||We||² ALSO decreases. Physical MSE increases because Direct's error more strongly cancels the fixed default-trained decoder's error on actual red endpoints. Exact identity: physicalMSE = decoderMSE + weightedMSE + cross term. The proposed “Residual increases readout-sensitive error” explanation is contradicted for this decoder, not established.

Mean red MSE terms across predictor initializations:
- C6 weighted519.19→267.70px², cross−713.01→−140.22px², physical441.59→762.90px²; mean per-seed RMSE21.00→27.62px.
- C7 weighted144.45→63.18px², cross−191.81→−50.96px², physical142.31→201.88px²; RMSE11.93→14.21px.
- All six weighted-error paired intervals below zero; C7init2physical-MSE interval crosses zero. These are conditional trajectory intervals, not encoder-seed generalization.
- Smaller independent-trajectory red-oracle decoders reverse physical ranking in all six pairs. Mean predicted RMSE C6Direct/Residual39.44/38.20px, C7 20.49/19.09px. Diagnostic oracle, NOT zero-shot; calibration size/distribution differs from8192TRAIN decoder, and actual decoded targets are themselves poor. Rank reversal supports decoder dependence, not planner superiority.

Completed: 12fit provenance/checkpoint-state audit; all24default/red endpoint reconstructions on CPU (39.7s,2threads, approved900s cap); full/head/tail/per-PC decomposition; rank2XYreadout SVD and physical cross terms; motion strata and teacher-forced slots; disjoint calibration controls; original-joint-predictor matched action/cost bridge;27reusedCEMreference cells;13focused tests;7PNG/PDFfigure pairs. Numerical precision: CPUfp32differs≤0.213%from originalCUDAbf16metrics. No historical result is replaced.

The original-joint-model H3bank still shows D7predicted/realizednative regret3.757/.381, S7 .389/.101, C7 .405/.140;15starts,31goal-excluded actions. S0native/proprio performance and poor visual-only score prevent a purely visual claim. C4→C5 and D6→D7 adverse pairs retained. These are NOT fresh-predictor banks. D0 is retained as deployment/readout baseline; audited candidate cache lacks D0.

**Unresolved/blocked:** fresh predictors have no matched candidate bank under their common frozen input modules; no fresh-predictor deployment; no dense contact-time latent rollout; no calibrated nonlinear physical metric; no global appearance-equivariant transform. S7 information recovery, low W2, span overlap, action mapping and planning are separate levels. Existing pooled TRAIN-color readouts are completed separately and must not be mixed with the8192/1024cohort.

**Single next decisive experiment:** matched H1counterfactual action bank for the already trained12fits, using common shared proprio/action modules and independent true physical outcomes. See NEXT_EXPERIMENT.md. No new training needed; input extraction and any encoder inference require an explicit resource estimate/approval before execution. This directly tests whether the decoder-dependent physical ordering predicts actual action quality.

Operations preserved: MediumD0/D7/S7running onGPU1/0/2, C7/S0/C0queued; no fixed checkpoints at19:04EST. S6 remains prepared, no daemon, no launch. Added joint seeds and S7/C7fresh fits remain unlaunched. No queue mutation, checkpoint overwrite, GPU computation, deployment or email occurred. Exact current state in operational_snapshot.json; re-audit rather than trusting this snapshot.
