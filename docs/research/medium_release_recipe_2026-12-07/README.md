# Medium release-recipe retraining: D0 / D7 / S7 / C7

The December7 user request authorizes four new **PointMaze Medium** fits, matching D0 to the released AdaJEPA pretrained configuration and matching the common training conditions of D7/S7/C7 to that baseline. This is a new version, not an overwrite of the existing Medium factorial or the running PushT seed study. Scope: seed0,20 total epochs per model. There is no new deployment sweep in this authorization.

## Released artifact overrides paper-level guesses

The official Medium archive `mediummaze_dynamics_shift.zip` was downloaded and its actual `hydra.yaml` and epoch20 payload inspected. [Unmodified released configuration](RELEASED_HYDRA.yaml), [payload audit](released_payload_audit.json), [checksums and source ID](release_provenance.json).

| Setting | Previous Medium factorial | Released artifact / new common recipe |
|---|---|---|
| Encoder | SmallResNetGeM, GroupNorm | SmallResNet, BatchNorm,384D global token |
| Encoder LR | 1e-5 | **5e-4**, also verified in saved optimizer |
| Straightening | disabled | **cos1e-1** |
| Decoder | disabled | VQVAE, trained from epoch1; detached latent input |
| Batch / epochs |32 /20|32 /20|
| History / prediction / frameskip |3 /1 /5|3 /1 /5|
| Predictor |ViT|ViT,6 layers,16 heads,2048 MLP,dropout0.1|
| Predictor & action/proprio LR |5e-4|5e-4|
| Decoder LR |not used|3e-4|
| Normalization |TRAIN3600 episodes|all4000 source episodes, matching native PointMazeDataset|
| Episode split |NumPy seed20261201|native loader convention: Torch seed42,3600/400|
| Encoder training mode |eval mode (GroupNorm)|train mode (BatchNorm)|

**Correction:** the source paper's1e-6 global-ResNet LR and README'scos1e-2 are not the settings of this released artifact. Its serialized encoder optimizer confirms5e-4; its actual config specifiescos1e-1. The checkpoint is epoch20 and its ten BatchNorm counters each read182,280. These counters count training-mode forwards, not an independently established optimizer-update count or wall time.

## Controlled four-model comparison

All four models retain the released straightening term and decoder. D7/S7/C7 mean the usual three research additions **on top of this restored common recipe**, not the previous no-straightening runs.

| New model | Source/target colors | Predictor | Observed inverse weight | SIGReg weight |
|---|---|---|---:|---:|
| D0-v2 |default/default|Direct|0|0|
| D7-v2 |default/default|Residual|0.1|0.01|
| S7-v2 |same random TRAIN color|Residual|0.1|0.01|
| C7-v2 |cross-window TRAIN-color pairing|Residual|0.1|0.01|

TRAIN colors are default,blue,green. Red is excluded from training, validation selection and hyperparameter choice. All models start from scratch at seed0; the downloaded checkpoint is provenance, not initialization. Batch32 and20epochs imply9,113 training batches per epoch with291,600 windows,182,260 optimizer updates if uninterrupted and no batches are skipped. This is a protocol expectation, not a completed result.

## BatchNorm and implementation controls

An isolated copy of the runtime is used; existing experiments' source and pinned inputs are unchanged. Default and same-color data omit `visual_target`, avoiding a duplicate same-image encoder pass. Auxiliary inverse/SIGReg losses reuse the source latent from the primary forward rather than re-encoding observations. C7 target passes use training batch statistics without updating running buffers a second time. Thus additional losses/target encoding do not create extra BatchNorm running-stat updates. This explicit extension is necessary because the previous factorial encoder used GroupNorm.

The isolated trainer also treats20epochs as a total resume budget. Intermediate checkpoints every2,000updates and fixed epochs5/10/15/20 are retained for recovery. These serialization changes do not change training loss or select checkpoints with Red. Source snapshots, configs, data statistics and runner are hashed before registration and checked at execution.

## Limits of “same as original”

This is **released-recipe-matched retraining**, not a claim of bitwise reproduction or restored paper success. The archive does not provide its exact episode IDs, rendered-image hashes, environment versions or training RNG history. We use the native loader's split convention and existing exact-state MuJoCo2.1 render cache. Physical-input/normalization parity can be tested; equality with unavailable original training images cannot. Existing corrected trajectory-subset indexing is retained rather than reproducing possible historical loader bugs.

All-source normalization intentionally follows the native loader. It is distinct from the previous TRAIN-only analysis protocol and must be disclosed. New validation IDs differ from the older split; the old partial Red cache must not be treated as covering the new validation set. Matching this recipe alone does not establish why old D0 achieved8/50 or guarantee the paper's success rate. Released-checkpoint deployment in the same evaluator remains a useful separate, unrun control.

## Execution and recovery

Private preparation: `/home/jinwoo/adajepa-point-maze/preparation/original_medium_recipe_20261207`.

Production output: `/home/jinwoo/adajepa-point-maze/outputs/release_recipe_v2_20261207/{D0,D7,S7,C7}`.

The four jobs use the existing exclusive GPU queue at priorities13000–13003, below existing fresh/oracle/open-loop priorities, without preemption. Each job has a72-hour execution ceiling,20-epoch cap and requires a validated epoch20 checkpoint plus a completion marker. A ceiling is not a runtime estimate. GPU batch32 memory/throughput remains to be measured after admission; CPU batch2 tests do not establish it. OOM or other failures remain failures, with logs/checkpoints preserved; batch size or architecture will not be silently changed.

Existing GPU0/1/2 jobs are PushT D7/C7/S7 seed2. No production retraining has completed. The new jobs may overlap other queued jobs on separately free GPUs, while each GPU remains exclusive. Current worker liveness and JSON state must be checked before interpreting this snapshot.

The user's server-access window ends approximately December10,20:10 New York time. Completion of all four20-epoch fits before that deadline is **not established**. The five-hour preservation service includes the PointMaze root; new fixed checkpoints are eligible for subsequent snapshots. Eligibility is not proof of remote upload: check the published asset manifest before decommissioning the server. Do not infer that an unfinished job will continue after server access ends.

## Reviewable implementation

- [D0 config](configs/D0.yaml), [D7](configs/D7.yaml), [S7](configs/S7.yaml), [C7](configs/C7.yaml).
- [Preparation/queue runner](../../../scripts/medium_release_retraining.py), [dataset and BatchNorm controls](../../../scripts/medium_reproduction_support.py).
- [Isolated runtime diff](runtime_changes.patch); existing runtime remains unchanged.
- [Actual CPU entrypoint smoke driver](../../../scripts/smoke_medium_release_retraining.py) and [contract validator](../../../scripts/validate_medium_release_retraining.py).

Resume/recovery must use the preserved v2 runtime, its native all-source normalization and explicit data-cache reconstruction. Do not substitute the older GeM factorial configs. Never manually invoke the production runner beside an existing GPU job; it requires the shared queue's exclusive admission. Re-registering an existing manifest is rejected to avoid duplicate fits.

## Verified registration snapshot

**Implemented, CPU-validated and registered; production training is pending.** [Queue manifest](registered_jobs.json) and [live registration audit](registration_audit.json). All three resident workers were alive and running the existing PushT seed2 fits when registration was verified. All four new job IDs were pending. No active training was interrupted.

[Validation record](validation.json): all four real CPU training/validation/checkpoint smoke runs passed, with one optimizer update each; released architecture/state-dict shapes and learning rates matched. D0 forward outputs and losses exactly matched the untouched native implementation on identical tensors. Native normalization and physical-input parity, disjoint native-seed split, available TRAIN-color caches, target BatchNorm gradients/statistics, equal BatchNorm update counts across models, and total-budget resume logic passed. **224 inputs are pinned** in the [execution manifest](pinned_files.json). CPU tests used batch2 and do not certify full GPU batch32 memory, throughput or scientific convergence.
