# Medium D0 is not yet an AdaJEPA reproduction baseline

The user correctly challenged the discrepancy between the paper's83.3% default CEM adaptation-ON result and our D0 result of16% (8/50). This is a substantial unresolved baseline discrepancy. Passing runtime checks is not evidence of reproducing the paper. [Local configuration/metric audit](baseline_audit.json).

## Confirmed facts

The executed D0 configuration sets `training.initial_checkpoint=null`, `training.straighten=false`, batch32,20epochs, direct prediction, stop-gradient targets and a SmallResNetGeM384D encoder. It uses the custom `medium_color` loader with3600 TRAIN and400 VAL episodes, TRAIN-only normalization and rendered image caches. It is an internal factorial control trained from scratch, not a run of the paper's released Medium checkpoint.

[The AdaJEPA paper](https://arxiv.org/html/2606.32026v1) Appendix A.3 explicitly states that Medium dynamics experiments directly use a pretrained ResNet-global checkpoint from Temporal Straightening. Section4.1 describes curvature regularization; our executed loss disables it. Table3 lists batch64, whereas this run used32. The subsequent [released-artifact audit](../medium_release_recipe_2026-12-07/README.md) verified SmallResNet,cos1e-1,batch32,20epochs and encoder LR5e-4 directly from the archive and optimizer. These artifact settings supersede paper-level guesses. No claim is made that any single mismatch explains the performance gap.

D0 optimization did run: its logged encoder gradient norm is nonzero, and validation visual loss fell from0.0184768 at epoch1 to0.00810558 at epoch20. This rules out a simple claim that no encoder optimization occurred; it does not establish adequate physical information, convergence or planning quality. The existing TRAIN geometry cache also contains nonzero state variance, so complete constant-output collapse is not established. Low latent loss or low rank alone cannot diagnose success or failure.

The saved deployment configuration uses CEM200 candidates,10 iterations,25-control horizon,20 replans and one observed start frame. Predictor/encoder last-layer adaptation is ON with the previously documented learning rates. These settings passing technical gates does not certify equivalence of checkpoint, preprocessing, initial-history treatment, target sampling or task difficulty to the paper.

## Correct interpretation

The observed30-cell success table remains a valid record of the executed protocol. The labels D0/D7/S7/C7 refer to our factorial family. D0 must not be presented as a verified original AdaJEPA reproduction or the paper's84% frozen baseline. Internal comparisons under a shared recipe and paper-baseline reproduction are separate claims.

The prior statement that no implementation problem was found referred to software/interface tests and pinned-file consistency, not research-protocol equivalence. It was insufficient to reassure the user about this baseline. Attribution of low success to representation geometry should remain provisional until this discrepancy is resolved.

## Discriminating controls and subsequent authorization

1. **Complete:** actual released Medium checkpoint/config and native normalization audit; see the linked release-recipe report.
2. Evaluate that checkpoint in the unchanged evaluator on the same target bank, with its own correct preprocessing. Compare adaptation OFF/ON.
3. Evaluate our fixed D0 checkpoint OFF/ON on those matched targets. Strong released performance with weak D0 points toward training/model differences; failure of both requires evaluator/preprocessing/task audit. A drop confined to ON motivates adaptation diagnosis.
4. **Now authorized:** four fresh release-recipe-matched D0/D7/S7/C7 fits, seed0,20epochs. No Red-based selection. The released-checkpoint evaluation remains a separate unrun diagnostic.

This initial audit changed no runtime source, checkpoint, dataset or queue. The later explicitly authorized retraining is tracked separately in the release-recipe report. Preserve all current results and active jobs.

## Follow-up: source pretraining recipe

The source paper, Temporal Straightening for Latent Planning, explicitly reports4,000 Medium trajectories of100 steps and20epochs (Appendix A.2). Its Table3 reports batch32, history3, frameskip5, global ResNet/projector learning rate1e-6, predictor and action/proprio learning rates5e-4. Thus our20epochs/batch32 do not establish a smaller epoch budget or different batch size. The earlier reference to AdaJEPA Table3 batch64 must not be treated as the actual source checkpoint's pretraining batch size.

Our executed D0 encoder learning rate is1e-5, ten times the source paper's stated global-ResNet rate. The official repository recommends `scratch_resnet` with `cos1e-2` for straightened Medium global features; `scratch_resnet_gem` is documented for PushT. Our Medium uses the latter architecture and disables straightening. These are concrete recipe discrepancies; the now-inspected released artifact instead uses encoder LR5e-4 andcos1e-1. Paper/README settings must not be attributed to that artifact. The cause of the success gap remains unresolved.

Here “pretrained” means trained before AdaJEPA online adaptation, not an established extra large-scale pretraining phase. Exact checkpoint optimizer-update count and wall-clock training time have not been verified. No new compute was launched.

Sources: [source paper A.2/B.2](https://arxiv.org/html/2603.12231v3), [official training recipes](https://github.com/agentic-learning-ai-lab/temporal-straightening#training).
