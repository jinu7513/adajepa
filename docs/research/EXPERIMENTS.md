> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Experiment protocol

## Model numbering

|Index|Residual|Inverse|SIGReg|
|---:|:---:|:---:|:---:|
|0|No|No|No|
|1|Yes|No|No|
|2|No|Yes|No|
|3|Yes|Yes|No|
|4|No|No|Yes|
|5|Yes|No|Yes|
|6|No|Yes|Yes|
|7|Yes|Yes|Yes|

D=default-only. C=cross-window different-color input/target. S=same-window
random color. All training colors are default/blue/green; red is held out.

## PushT training

Seed0, common released initialization. Executed budget5 epochs, checkpoints3/5,
fixed deployment epoch5. The original manifest says10 epochs; the later
`execution_protocol.json` is authoritative for the five-epoch execution budget.
Frameskip5,history3,prediction1,batch32. Encoder LR1e-5; predictor/action LR5e-4.
Inverse weight0.1 and SIGReg weight0.01 when enabled. Original gate outcomes are
retained even for user-requested evaluation of rejected checkpoints.

## Deployment

50 paired tasks/environment,seed100,horizon25 low-level controls,execute5,
maximum20 replans. CEM200 candidates×10 iterations,top30. GD100 Adam steps,LR0.1.
The planners are not compute-matched.

Main-matrix ON freezes the visual encoder and updates predictor last block+norm:
one Adam step at5e-4 per replan,recent5 feedback. OFF sets steps0/LR0. Weights
reset per task and paired episode RNG is enabled. Success uses the repository's
combined agent/block position criterion and wrapped block-angle criterion.

SNP1/SNP5 sample salt and pepper separately at0.01/0.05 with replacement;
not exact total changed-pixel fractions. Corruption seed20261126. Real L changes
geometry, physics, and replay-generated goals. Tasks are paired within each
environment; T/L do not have identical difficulty.

## Frozen diagnostics

48 default-T train trajectories/864 windows;15 validation trajectories/270 windows
per condition. Conditions:default,red,SNP1,SNP5,real L. PCA/ridge fit train/default
only. Both centered/uncentered and singular-value/covariance entropy ranks are
reported. Absolute energy matters: collapsed features can have misleading rank.
R(k) projects raw deltas on centered state-PCA axes. No top-PC planning is implied.

Physical errors decode latents through fitted readouts, not direct coordinate
outputs. Adjacent windows are correlated; bootstrap by trajectory/task.
The trained inverse-head audit does not refit its MLP. Observed deltas are its
training-domain input; predicted-delta decoding is secondary and already receives
action through the predictor.

## Medium

4,000 released trajectories×100 steps,state4D/action2D. Split3,600/400 by episode,
seed20261201. Train-only normalization. Train colors default/blue/green; red
renders validation-only. No physics stepping during paired rendering.
D0/D7/C0/C7 use matched seed0 initialization from scratch, not PushT weights.
Twenty epochs with checkpoints5/10/15/20 is proposed, not executed.
Proprio includes x,y,vx,vy; interpretation of visual corruption must acknowledge it.
Priority is corruption/occlusion and layout changes; mass/damping is deferred.
