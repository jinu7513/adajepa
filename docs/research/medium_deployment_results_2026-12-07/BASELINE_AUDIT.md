# Medium D0 is not yet an AdaJEPA reproduction baseline

The user correctly challenged the discrepancy between the paper's83.3% default CEM adaptation-ON result and our D0 result of16% (8/50). This is a substantial unresolved baseline discrepancy. Passing runtime checks is not evidence of reproducing the paper. [Local configuration/metric audit](baseline_audit.json).

## Confirmed facts

The executed D0 configuration sets `training.initial_checkpoint=null`, `training.straighten=false`, batch32,20epochs, direct prediction, stop-gradient targets and a SmallResNetGeM384D encoder. It uses the custom `medium_color` loader with3600 TRAIN and400 VAL episodes, TRAIN-only normalization and rendered image caches. It is an internal factorial control trained from scratch, not a run of the paper's released Medium checkpoint.

[The AdaJEPA paper](https://arxiv.org/html/2606.32026v1) Appendix A.3 explicitly states that Medium dynamics experiments directly use a pretrained ResNet-global checkpoint from Temporal Straightening. Section4.1 describes curvature regularization; our executed loss disables it. Table3 lists batch64, whereas this run used32. The exact curvature coefficient, batch configuration and architecture of the released pretrained artifact have **not** been independently verified here; paper-level descriptions must not be substituted for that artifact's actual config. No claim is made that any single mismatch explains the performance gap.

D0 optimization did run: its logged encoder gradient norm is nonzero, and validation visual loss fell from0.0184768 at epoch1 to0.00810558 at epoch20. This rules out a simple claim that no encoder optimization occurred; it does not establish adequate physical information, convergence or planning quality. The existing TRAIN geometry cache also contains nonzero state variance, so complete constant-output collapse is not established. Low latent loss or low rank alone cannot diagnose success or failure.

The saved deployment configuration uses CEM200 candidates,10 iterations,25-control horizon,20 replans and one observed start frame. Predictor/encoder last-layer adaptation is ON with the previously documented learning rates. These settings passing technical gates does not certify equivalence of checkpoint, preprocessing, initial-history treatment, target sampling or task difficulty to the paper.

## Correct interpretation

The observed30-cell success table remains a valid record of the executed protocol. The labels D0/D7/S7/C7 refer to our factorial family. D0 must not be presented as a verified original AdaJEPA reproduction or the paper's84% frozen baseline. Internal comparisons under a shared recipe and paper-baseline reproduction are separate claims.

The prior statement that no implementation problem was found referred to software/interface tests and pinned-file consistency, not research-protocol equivalence. It was insufficient to reassure the user about this baseline. Attribution of low success to representation geometry should remain provisional until this discrepancy is resolved.

## Discriminating controls, not yet run

1. Obtain and audit the actual released Medium checkpoint/config and native data normalization.
2. Evaluate that checkpoint in the unchanged evaluator on the same target bank, with its own correct preprocessing. Compare adaptation OFF/ON.
3. Evaluate our fixed D0 checkpoint OFF/ON on those matched targets. Strong released performance with weak D0 points toward training/model differences; failure of both requires evaluator/preprocessing/task audit. A drop confined to ON motivates adaptation diagnosis.
4. Only then specify any retraining changes. Do not choose epochs or hyperparameters using Red.

This audit changed no runtime source, checkpoint, dataset or queue. No additional GPU evaluation or retraining was launched. Preserve all current results and active jobs.
