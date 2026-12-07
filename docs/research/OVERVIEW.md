> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Research overview

**Current evidence:** [Consolidated progress report](research_status_2026-12-02/README.md), including completed S7 evaluations; all12 frozen-encoder×fresh-predictor fits and all40 deployment-seed cells are now complete (see current-status link above). The research is a mechanistic investigation; no new superior training objective is established.

The model learns from images/actions, predicts future states in a latent space,
and uses those predictions to plan. The study separates three questions:

1. Does the representation retain movement and interaction information?
2. Can the predictor estimate how actions change that representation?
3. Does the planning cost select actions that work in the simulator?

This is an exploratory study with controlled ablations and measurement audits,
not a completed proof of a single mechanism.

## Experimental design

| Factor | Off | On |
|---|---|---|
| Appearance training | D:default only | C:different input/target training colors |
| Residual prediction | Direct next-observation latent | Current observation latent plus predicted update |
| Inverse action | No inverse loss | Reconstruct five normalized2D controls from observed visual-latent difference |
| SIGReg | No SIGReg term | Representation regularization |

Bits are residual=1,inverse=2,SIGReg=4. Model7 has all three; model5 has
residual+SIGReg; model6 has inverse+SIGReg. D/C yields16 combinations.
S0/S7 add same-window random-color controls at matched training-color support.
Training colors are default/blue/green; red is held out. C pairs appearances
of the same physical window, not unrelated trajectories.

## Mechanistic hypothesis

Residual prediction learns a state update. Inverse learning encourages observed
visual changes to retain action information. The combination may make changes
more useful to the forward predictor even when inverse-head accuracy itself
does not improve. Encoder and predictor co-adapt, so existing ablations do not
identify a unique causal mechanism.

The inverse branch uses real, same-color observed visual latents, not predictor
outputs or action embeddings. Its gradients update the encoder and inverse head.
The residual skip includes observation latents, not action outputs.

## Next environment

Point Maze Medium extends the study beyond object pushing. Priority is visual
robustness: corruption/occlusion and separately interpreted layout shifts.
D0/D7/C0/C7 test a bundled component effect; adding C5/D5 would be needed to
isolate inverse loss on top of residual prediction.
