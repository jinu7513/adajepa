> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# PushT independent joint-training seed repetitions

Explicitly authorized December5,2026. The user confirmed **three total training seeds per model: reuse seed0, add seed1 and seed2**. Models D0,D7,S7,C7;8 new fits,5epochs each,40 new training epochs. Existing seed0 checkpoints/results are preserved.

## Meaning of the replication

Each run jointly trains the encoder and predictor from the SAME released pretrained AdaJEPA checkpoint used by seed0. It is not frozen-encoder predictor fitting, evaluation-seed repetition, or independent pretraining from scratch. Training seed changes shuffling, color schedules, stochastic training and the inverse-head initialization where present. The fixed pretrained initialization and dataset remain conditioning factors. Compare final epoch5 across seeds; do not select seed,rank or epoch using red outcomes.

|Model|Appearance|Forward|Inverse weight|SIGReg weight|Training seeds|
|---|---|---|---:|---:|---|
|D0|Default only|Direct|0|0|0 reused;1/2 new|
|D7|Default only|Residual|0.1|0.01|0 reused;1/2 new|
|S7|Same TRAIN color within each window|Residual|0.1|0.01|0 reused;1/2 new|
|C7|Different TRAIN source/target colors|Residual|0.1|0.01|0 reused;1/2 new|

TRAIN colors are default/blue/green for S/C,red held out. Existing5epoch recipe,frameskip5,history3,prediction1,batch32,encoder LR1e-5,predictor/action LR5e-4. Both train_encoder and train_predictor are true,gradient_mode joint. Save epochs3/5 and retain original TRAIN-color gate diagnostics. Gate failure is reported,not counted as zero deployment or discarded seed.

## Queue and scope

Eight jobs are registered in the existing queue under pusht_joint_training_seeds_jobs.json, priorities200–207, after previously registered deployment priorities. Existing Medium and SNP/L jobs are not interrupted, duplicated or restarted. A job acquires the queue's exclusive GPU reservation; the runner validates parent/GPU identity. No new deployment sweep is added by this training request. Seed0 deployment repetitions are still a separate study.

A complete.json is written only after successful training, full epoch3/5 checkpoint validation, positive optimizer updates and original gate diagnostic execution. training_complete.json separately preserves completed training if the diagnostic process fails. Partial outputs are retained,not silently restarted. Checks include immutable runner/source/dataset/checkpoint hashes before and after work and sufficient free storage. The output tree is isolated under joint_training_seeds_20261205/seed{1,2}/{model}.

## Preflight and comparability

Six focused tests passed: model/seed scope, configuration preservation, train-only commands, exclusive admission, idempotent eight-job registration and malformed/partial checkpoint rejection. Eight CPU Hydra configs resolved and were compared with saved seed0 configs. Differences are training/color seed,run identity/runtime bookkeeping; C7 additionally has a historical saved10epoch budget and checkpoint list while the actual compared checkpoint is5. The historical execution_protocol.json fixed5; the current trainer has no LR schedule depending on total epoch budget. New repetitions explicitly stop at5.

Current source hashes are pinned, but historical and current code are not claimed bitwise identical. The common released checkpoint is hashed, as are state/action/split metadata. This is replication under the current audited implementation with matched recorded hyperparameters. No GPU pilot was run alongside occupied GPUs; first training execution remains pending at registration.

An unregistered preparation-only v0 was preserved privately before fixing the checkpoint-deserialization import path and fixed-epoch gate metadata. It contains no training checkpoints and was never queued. Only the final protocol is registered.

## Files

- [Immutable protocol, seed0 identities and eight model rows](protocol.json)
- [Config comparison and tests](preflight.json)
- [Registration snapshot](registration.json)
- [Runner](../../../scripts/pusht_joint_training_seeds.py)
- [Tests](../../../tests/test_pusht_joint_training_seeds.py)

Running/queued/completed status must be checked live under the shared queue jobs directory. Registration is not completion. This study addresses joint-training variability conditional on shared pretraining; five evaluation seeds and three predictor initializations from earlier studies do not substitute for it.
