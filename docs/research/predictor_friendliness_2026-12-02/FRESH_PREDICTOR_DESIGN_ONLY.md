> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Matched frozen-encoder predictor study — design only

**Not launched, not queued.** This follow-up explicitly requires approval before any new predictor training or GPU job. The previously authorized C6/C7 × Direct/Residual queue is a separate study and continues unchanged.

## Minimum useful comparison

Two fixed visual encoders (S7 and C7 epoch 5) × one fresh residual-predictor architecture. No encoder updates, new objective, regularizer, inverse-head training or architecture search. D7 is a later extension, not part of the minimum comparison. Use the checkpoint hashes in `checkpoint_verification.json`.

For each paired initialization seed, instantiate exactly the same predictor weights for both encoders. Feed the same physical trajectory/window indices, augmentation draws, color assignments, minibatch order and optimizer schedule. Freeze one common reference action embedding and proprio path for both arms; record its identity/hash. Both visual latent spaces have the same dimension, but different coordinate systems: identical initialization controls the starting distribution, not identical semantic functions. Do not interchange original trained predictor weights.

**Use a shared same-window color schedule for both fresh predictors:** default/blue/green support, with matching input and target color per window; red is held out. This asks how learnable the two frozen encoders are under the same predictable appearance process. Random independent target colors could penalize S7 for retaining color information and confound the question with forced target invariance. The existing C7 fresh-predictor fits under the earlier cross-color schedule therefore cannot serve as an otherwise matched C7 arm for a new S7 same-window fit. This choice concerns fresh predictor training; it does not alter the original encoder-training histories.

## Proposed fixed budget and evaluation

- Reuse the existing frozen-study physical indices: 8,192 TRAIN windows and 1,024 validation windows, with trajectory-separated splits; verify IDs and hashes before extraction. Render identical corrected exact-pose default/blue/green schedules for both encoders. The new S7/shared-schedule cache is not assumed to exist.
- Use the existing approved study's residual-predictor architecture and optimizer configuration verbatim, frozen into a new manifest before fitting. Same batch size, learning-rate schedule and 10,000 updates per fit. Log at updates 0, 100, 500, 1,000, 2,000, 5,000 and 10,000. All checkpoints remain separate from original world models.
- Proposed predictor initialization seeds 0/1/2, paired between encoders: six fits if approved. A one-seed pair is only a pilot. Repeated predictor seeds test optimization variance, not encoder-training variance. No budget has been added by writing this document.
- Red is evaluation-only. No selection of training hyperparameters, checkpoints or model family by red performance. Predeclare final-update and learning-curve summaries, with default validation diagnostics for failures.

## Primary diagnostics and interpretation

1. **Sample efficiency:** prediction/copy curves at matched updates. Compute numerator and denominator on the identical held-out windows within each encoder/color. The scale of one encoder's error is not a common physical scale; compare the whole diagnostic set rather than declaring an encoder best from this ratio alone.
2. **Action use and response fidelity:** correct versus fixed shuffled-action errors; observed versus predicted candidate-centered visual effects, cosine, squared error normalized by actual response energy, and amplitude. Exclude near-zero response directions by the previously audited rule. Report agent and block translation/rotation separately through fixed readouts and the bank's physical states; label decoder-transfer limitations explicitly.
3. **Decision quality:** native visual-MSE + proprio-MSE top-five physical regret on the same existing starts/goals/actions, with H1 all32 and H3 goal-excluded31 pools and the original tie rule. Keep native weights fixed. Visual-only/proprio-only are sensitivity controls, not a redefined main planner.

A single default-trained physical decoder must not be the only cross-color criterion: the current follow-up shows why it can fail even when red information is recoverable. Red-calibrated readouts, if reused, stay diagnostic oracles and must not select checkpoints or influence training. Report the same candidate-bank off-image limitation documented in the technical appendix.

Predeclare start/trajectory-cluster paired uncertainty conditional on each frozen encoder; keep predictor-seed dispersion separate. Do not pool 15 starts × 3 seeds as 45 independent encoder replications. No new closed-loop deployment is required for this minimum study.

| Outcome | Interpretation |
|---|---|
| Fresh S7 predictors reliably learn useful action effects and decisions despite poor default→red absolute probe | Supports learnability of S7's appearance-dependent representation |
| Original S7 predictor works, but matched fresh fits repeatedly fail | Supports coadaptation / optimization compatibility as an explanation; not proof that information is absent |
| Low latent error but poor physical action effects or decisions | Predictability alone is insufficient; check shortcut targets and metric weighting |
| Proprio-only explains most selection quality while visual response fidelity fails | Weakens attribution to visual latent geometry |

This experiment isolates a **conditional encoder effect under one shared predictor, interface and training distribution**. It cannot establish architecture-independent intrinsic quality or the causal contribution of residual/inverse losses to encoder learning.
