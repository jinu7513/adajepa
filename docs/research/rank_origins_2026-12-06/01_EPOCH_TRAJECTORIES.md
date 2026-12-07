> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# 01. Epoch trajectories: first test the premise

The new evidence contradicts a universal story that residual prediction progressively reduces state rank as loss falls. Medium C7 starts below C0 at epoch1, crosses above it at epoch3, and continues increasing its effective rank while same-color prediction error decreases. Medium D7 also increases over its available epochs; S7 increases from epoch3 onward.

These are six scratch-trained seed0 models, not the pretrained-initialized PushT models. Crucially, 0→7 changes residual prediction, inverse loss and SIGReg together. The trajectories establish what happened under those complete recipes, not which component caused it.

|Model|First available epoch|First state rank|Epoch20 state rank|First prediction/copy|Epoch20 prediction/copy|
|---|---|---|---|---|---|
|D0|4|10.537|10.216|0.0316|0.0149|
|D7|3|12.507|21.613|0.0734|0.0117|
|S0|1|13.646|12.872|0.1286|0.0285|
|S7|3|4.265|10.204|0.2867|0.0294|
|C0|1|14.789|12.884|0.2974|0.0563|
|C7|1|7.995|23.084|0.1419|0.0114|

![Epoch rank and prediction](epoch_rank_loss.png)

For C0/C7, both have all20 epochs. C0/C7 state ranks are14.79/7.99 at epoch1,14.35/12.01 at epoch2,13.93/14.26 at epoch3, and12.88/23.08 at epoch20. Thus the ordering reverses. There is no epoch0 cache and no sub-epoch measurement: a difference already present after epoch1 does not prove that it precedes learning or prediction-loss reduction.

D0 begins at epoch4; D7/S7 at epoch3; S0/C0/C7 at epoch1. Earlier missing snapshots are not interpolated.113 completed cache pairs contain the same256 TRAIN physical windows in all models, colors and epochs. The plots use default; CSVs preserve default/blue/green. Snapshot counts are observations along training, not independent training repetitions.

Prediction/copy uses the same fixed same-color diagnostic task at every epoch. C training itself uses cross-color targets; do not equate this curve with its optimization loss. Encoder targets evolve during training, so declining raw latent MSE is not a common physical accuracy scale. Even a ratio to copy-current cannot identify a causal event or a universal loss threshold for rank change.

Covariance-entropy rank is exp(−sum p log p), with p given by normalized covariance eigenvalues. It measures energy concentration rather than literal deletion of coordinates. The historical epoch metric uses centered sample covariance; new decompositions use population covariance. Scalar covariance normalization does not change effective rank.256 observations limit centered state rank to255.

The measured temporal-transition rank is also exported, but it mixes changing states, histories and actions. It is not the fixed-history action covariance requested in this study. That comparison uses the PushT candidate banks in Chapter02.

PushT D6/D7 and C6/C7 have epoch3/5 checkpoints, but this turn does not infer unmeasured early trajectories from them or run new checkpoint inference. Their matched final-epoch cached results are analyzed separately. The available evidence does not locate the onset of residual-only rank differences in PushT. Frozen-encoder fresh-predictor runs cannot explain encoder rank changes because the encoder is fixed.
