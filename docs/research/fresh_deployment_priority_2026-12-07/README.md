# Fresh-predictor deployment priority at completed-epoch boundaries

**December7 user instruction:** prioritize deployment, but only yield training after its current epoch finishes. The user then explicitly chose **the already trained C6/C7 fresh predictors first**. This scheduling authorization supersedes the earlier no-preemption rule only for a validated completed-epoch yield; it does not authorize discarding an in-progress epoch or restarting all workers.

## Registered priority

1. **Legacy frozen C6/C7 × fresh Direct/Residual × predictor seeds0/1/2**, Default/Red, adaptation OFF.12 existing predictor snapshots;24 cells×50tasks=1,200 tasks. No new training. Matched CEM200 candidates/10 iterations,25-control horizon, existing seed100 physical targets. Common frozen action/proprio modules are preserved. Seed0's eight cells run first. This is the legacy **cross-color** predictor-training protocol, separate from the registered matched same-color study. Execution cap16 exclusive GPU-hours/40GiB; incomplete cells remain incomplete if a guard fires.
2. **Existing matched S7/C7 study:** same36 fits,24 OFF cells and16-hour/40GiB limit. Only execution order changes: each predictor seed's four full8192 fits are checked for common initialization and batch schedule, then its eight deployments run immediately. The24 smaller-data fits follow the three full-data/deployment blocks. Original source/protocol hashes are preserved; the separate [execution-order override](matched_order_override.json) is authoritative for scheduling. Final completion still requires all36 fits and24 cells; early deployment does not falsely complete the study.
3. Existing joint-training continuation, five-step analysis and new Medium recipe jobs remain registered. The original five-step dependency on the whole matched study is unchanged. No extra encoder seed or unrelated deployment sweep is added.

Queue priorities are−2000 for legacy deployment and−1000 for the matched study. Existing workers dynamically read these manifests; they were not restarted. [Legacy job](legacy_registered_jobs.json), [matched job](matched_registered_jobs.json).

## Current verified state

At registration, GPU0/1/2 still ran PushT D7/C7/S7 seed2, each inside epoch3. The first completed epoch3 checkpoint among them will make **one GPU** available for priority work; the other two training jobs continue. The monitor is alive in tmux `paper_b_deployment_epoch_boundary`, state `waiting_for_completed_epoch_checkpoint`. **No trainer has yet been paused and no new deployment outcome exists.** [Live snapshot](registration_audit.json).

The remaining training portion of these epochs was roughly2.5–3hours in the initial audit; validation/checkpoint writing adds time. This is not a deployment start guarantee. If a GPU becomes free naturally and admits the priority job first, the monitor does not interrupt another trainer.

## Boundary and resume safety

The monitor waits for the fixed epoch checkpoint and `model_latest.pth` to reference the same atomically saved inode. It validates the exact trainer PID/start identity and freezes that process briefly while checking the saved epoch, optimizer progress, encoder/predictor/interface modules, optimizer states and RNG state. Partial-batch checkpoints are rejected. Only after validation does it retain a hard link to the completed checkpoint and terminate that verified training process so the existing queue can release its GPU lease.

The completed epoch is retained. Any tiny amount of unsaved work launched after the save event is discarded; no completed-epoch work is lost. A separate crash-recovery guard resumes the same stopped trainer if the coordinator unexpectedly disappears before release. The GPU is never claimed by bypassing existing locks or by co-locating a heavy evaluation with training.

The original training wrapper's nonzero exit is archived as an **intentional user-requested yield**, not a scientific training failure. The same job ID is requeued with a resume adapter, same output and original protocol. Total training remains5epochs; optimizer/RNG state is restored. Resume work may use another free GPU once higher-priority jobs are admitted; it need not leave hardware idle until every deployment finishes. Original epoch5 completion/gate checks still apply. If validation or resume checks fail, artifacts are preserved for inspection rather than silently starting from scratch.

## Validation and limitations

- 12 packaged legacy checkpoints preserve audited predictor identities and common frozen interface state hashes.
- 24 actual Hydra entrypoint configurations resolved on CPU with adaptation0 and CEM200; no rollout was performed during preparation.
- Existing completed epoch2 checkpoints for all three trainers contain optimizer and Python/NumPy/Torch/CUDA RNG state; all three real resume configs resolve to total5epochs and joint training. Original resume-loop logic maps saved epoch3 to epochs4/5 only.
- Five synthetic boundary/identity/state/order tests passed. [Tests](tests.txt), [legacy validation](legacy_validation.json), [resume validation](resume_validation.json).

The future pause/resume transition and actual GPU deployment have not yet executed. Configuration tests do not establish success rates or end-to-end runtime. Budget ceilings remain enforced; prioritizing deployment may leave lower-priority data-efficiency work incomplete before the existing cap or server deadline. This is reported as partial work, not completion.

## Reproduction and operations

[Legacy runner](../../../scripts/legacy_fresh_deployment_priority.py) · [epoch-boundary coordinator/resume adapter](../../../scripts/epoch_boundary_deployment_priority.py) · [matched-order wrapper](../../../scripts/matched_fresh_deployment_first.py) · [boundary request](epoch_boundary_request.json) · [legacy protocol/source hashes](legacy_protocol.json).

Private roots are `FACTORIAL_ROOT/legacy_fresh_deployment_20261207` and `FACTORIAL_ROOT/deployment_priority_20261207`. Monitor `status.json`, `pause_event.json`, `resume_execution.json` and the original queue status. Do not duplicate the watcher or manually launch the GPU runner outside exclusive queue admission. Existing checkpoint/result/gate/backup files and scientific source code remain intact. The five-hour preservation service continues unchanged.
