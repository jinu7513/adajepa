> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# 05. Temporal change: what was actually predicted?

## Does the predictor track the observed delta?

Full384D; each row is270 windows from15 trajectories. Cosine1 and magnitude ratio1 are ideal; normalized error0 is ideal and1 equals copy-current.

|Model|Condition|Direction cosine|Predicted/observed RMS|Error/copy|
|---|---|---:|---:|---:|
|D7|default|0.981|0.980|0.027|
|D7|redBlock|0.331|2.175|4.208|
|D7|snp5|0.924|1.001|0.090|
|D7|L|0.909|0.903|0.167|
|S7|default|0.980|0.985|0.032|
|S7|redBlock|0.880|0.864|0.186|
|S7|snp5|0.878|1.016|0.168|
|S7|L|0.912|0.886|0.161|
|C7|default|0.981|0.979|0.031|
|C7|redBlock|0.953|0.979|0.066|
|C7|snp5|0.934|0.989|0.089|
|C7|L|0.903|0.896|0.170|

Default prediction agrees closely for all three models. Red separates them: D7 direction agreement drops to0.331 and predicts2.175x the observed RMS magnitude, with error4.208x copy-current. S7 red direction agreement is0.880 and C7 is0.953. S7 underestimates red magnitude on this aggregate (0.864x); C7 is near1 (0.979x). These are encoder-local latent comparisons, not physical-readout errors.

SNP5 prediction cosine is0.924/0.878/0.934 for D7/S7/C7. L all-window cosine is0.909/0.912/0.903; these small differences are descriptive and L has different state visitation. On the moving-only L subset (41 windows), cosine is0.868/0.884/0.862 and error/copy0.228/0.213/0.194. Thus cosine and amplitude-sensitive error need not rank models the same way.

## Does the same physical transition retain its delta across appearance?

Reference is default, paired on physical state, physical transition and action.

|Model|Appearance|Delta type|Direction cosine vs default|RMS/default RMS|Relative MSE vs default|
|---|---|---|---:|---:|---:|
|D7|redBlock|observed_delta|0.517|0.597|0.723|
|D7|redBlock|predicted_delta|0.400|1.324|1.609|
|D7|snp5|observed_delta|0.944|1.063|0.078|
|D7|snp5|predicted_delta|0.985|1.085|0.033|
|S7|redBlock|observed_delta|0.718|1.186|0.694|
|S7|redBlock|predicted_delta|0.731|1.040|0.579|
|S7|snp5|observed_delta|0.899|1.070|0.142|
|S7|snp5|predicted_delta|0.983|1.103|0.043|
|C7|redBlock|observed_delta|0.968|1.030|0.054|
|C7|redBlock|predicted_delta|0.985|1.030|0.028|
|C7|snp5|observed_delta|0.946|1.030|0.071|
|C7|snp5|predicted_delta|0.990|1.041|0.019|

S7 red **observed** delta changes direction relative to default (cosine0.718), while its predictor tracks the red observed delta more closely (0.880). Therefore exact default/red delta invariance is not necessary for fairly accurate latent prediction in this bank. This supports distinguishing the two questions; it does not establish a global transform, action equivariance, or preserved task information. C7 observed red/default cosine0.968 shows much stronger delta consistency here.

For SNP5, predicted delta is closer to the default predicted delta than observed delta is to the default observed delta in all three models. This is consistent with reduced sensitivity of predictions to image corruption, but does not by itself demonstrate denoising: predicted deltas subtract a corrupted source encoding, and no clean-target or alternative-action causal test is performed.

No T/L invariance number is supplied because the physical transitions differ.

## Delta PCA coverage

|Model|First3 PCs: centered TRAIN observed-delta variance|
|---|---:|
|D7|30.4%|
|S7|26.1%|
|C7|29.9%|

![Observed and predicted delta PCA](../paired_delta_2026-12-04/delta_pca_3d.png)

Completed: cache verification, all/moving prediction agreement, paired appearance-delta comparison, per-trajectory summaries,3D PCA and full-space figure. No new predictor fitting, action sweep or planning evaluation.

## What the comparison resolves

S7 red/default observed-delta cosine0.718 asks whether the same transition retains the same latent direction across colors. S7 predicted/observed-red cosine0.880 asks whether its predictor follows the new red direction. Both can be true: the representation changes while prediction adapts to its coordinates. Neither implies that action inputs caused the successful prediction, because history can predict some temporal motion. Chapter06 addresses that distinct question by holding history fixed and varying future action.

RMS and cosine must be interpreted jointly. High cosine with wrong amplitude still yields large squared error; a tiny true response makes normalized errors unstable. The source directory retains absolute RMS, per-trajectory summaries and moving-only subsets. L is not a matched-state appearance perturbation and has no T/L delta-invariance claim.
