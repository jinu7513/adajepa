# 01 — Research question and design

**When does accurate action-conditioned prediction in latent space translate into reliable goal-conditioned decisions under appearance shifts?** The central representation question is whether preserved task information is organized so a predictor can learn and use it. Lower dimension, greater spread, leading PCs and appearance invariance are not sufficient definitions of a useful representation.

|Level|Primary evidence|What it does not establish|
|---|---|---|
|Representation distribution|Paired-state geometry, covariance, effective rank, Wasserstein distance|Information availability, action correspondence or success|
|Task/action information|Matched physical probes, transfer and oracle calibration, observed action effects|Predictor use of those features or closed-loop utility|
|Predictor compatibility|Copy-normalized visual error Q, action-relative error R, direction/amplitude and fresh learning curves|A shared physical accuracy scale across encoders|
|Planning utility|Native candidate ordering, physical diagnostic regret, closed-loop outcomes|A unique mechanism or representation-only causal effect|

D0 remains the main performance baseline. D7→S7 changes TRAIN color coverage; S7→C7 adds cross-window color pairing. D/S/C identify default-only, same-window random TRAIN color, and cross-window TRAIN color. Bits1/2/4 identify residual/inverse/SIGReg. S7/C7 use default/blue/green in training; Red is held out from model/epoch/rank/hyperparameter selection.

Keep three kinds of repetition separate: evaluation seeds100–104 vary deployment sampling; legacy frozen predictors use three predictor initializations on the same encoder; new joint seeds1/2 retrain encoder/predictor conditional on the same released pretrained initialization. None substitutes for the other.

Likewise, full-input visual+proprio prediction is not a visual-only model. Visual readout and visual endpoint diagnostics do not remove proprioception from the predictor. The proposed V+A/P+A/full-input controls are designed but not registered; the approved fresh study remains full-input.

Cohorts remain separate:128 paired windows/21 trajectories for full384 geometry,270 temporal windows for other probes,15-start32-candidate banks for action diagnostics,1024 validation windows in the legacy frozen study, and the actual deployment task sets. Linking findings is mechanistic reasoning, not merging these into one independent sample.
