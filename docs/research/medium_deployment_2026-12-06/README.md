> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

**December6 configuration repair:** [Entry-point fix, validation and queue recovery](../deployment_config_repair_2026-12-06/README.md). Original failed pilot retained; retry awaits an exclusive GPU. Scientific settings unchanged.

**December 6 extension:** [One held-out Medium maze plus SNP1/SNP5](../medium_ood_deployment_2026-12-06/README.md) adds18 queued cells/900 outcomes on the same six epoch20 models. Original default/red stays unchanged;30 total cells/1500 outcomes. No deployment result yet.

# PointMaze Medium: bounded closed-loop deployment

Authorized and registered December 6, 2026. **Prepared and queued, not a completed deployment result.** All six scratch-trained seed0 models (D0/D7/S7/C7/S0/C0) have validated epoch20 checkpoints. Twelve cells evaluate default/red with50 hard tasks each, evaluation seed100:600 total outcomes. No new training, extra evaluation seeds, noise or layout sweep.

## Execution and queue

GPU0/1/2 were running PushT D7/S7/C7 seed1 at registration. They are not interrupted. The existing persistent workers dynamically discover the new registry, `medium_deployment_jobs.json`. Priorities180–191 put these evaluations before unstarted PushT seed2 jobs (200–207), without changing existing job records or reservations.

D0/default is the first full50-task technical pilot. Remaining11 cells depend on its successful technical completion, regardless of success rate. Failure preserves logs and blocks downstream cells for inspection; it is not recorded as zero success and is not automatically retried. This is not a one-task scientific pilot or a success-based model filter. There is no reliable wall-time estimate until the first evaluation runs.

The runner requires the queue's parent PID, assigned GPU and exclusive admission. Source, model/config, dataset metadata/normalization and expected targets are hashed before and after execution. A completion marker requires50 terminal outcomes, final summary agreement, matched targets/renders and a finite saved physical trajectory replay. Checkpoints and prior results are preserved. Each cell is isolated under `/home/jinwoo/adajepa-point-maze/eval_outputs/paper_b_deployment_20261206/{model}/{color}`.

## Fixed evaluation protocol

- Epoch20 for every model; no red checkpoint selection. Seed100 yields task seeds100*n+1 for n=0,...,49.
- Existing Medium hard-goal sampler: connected free cells separated by at least3 cell units before position jitter; original velocity sampling. All50 start/goal states are fixed before GPU execution and shared across colors/models. Connectivity does not establish reachability within the control budget.
- Existing CEM settings:200 candidates,top30,10 iterations,horizon25 simulator controls,execute5,max20 replans. Maximum executed budget100 controls. Model frameskip is resolved from each stored configuration.
- Original AdaJEPA ON adaptation:one Adam update per replan, predictor learning rate5e-4,encoder head learning rate1e-5,recent5 replay,last layers only. The existing planner resets weights across tasks. This differs from PushT predictor-only adaptation.
- Native Medium objective uses alpha0, mode all,base2: **visual goal cost only**, with no direct proprio goal-cost term. The predictor still receives full position/velocity proprioception. Success therefore does not isolate visual state inference.
- Success is actual XY distance<0.5; goal velocity does not enter this success criterion. Native planning logs, terminal outcomes, rendered goals and final physical trajectory replay are retained. The saved trajectory is the native evaluator's replay of executed actions, not a new oracle-scored action selection.
- Red changes the particle color in the same Medium layout. No physics/layout override. The dataset remains the original3600/400 trajectory split with TRAIN-only normalization.

## Preflight and fixes

Six checkpoint payloads have epoch20 and positive optimizer updates. Twelve Hydra configurations resolve. One CPU simulator rendered200 start/goal images:50 tasks ×2 endpoints ×2 colors. Rendered physical state/proprio equals requested state, colors differ, and all26 sampler cells are connected/free. Runtime checks compare all generated targets and image hashes with this preflight before planning starts.

The historical unvalidated template passed an absolute parent checkpoint directory. The actual loader treats an absolute `ckpt_base_path` as the model directory itself, so commands now point to `outputs/epochs20/{model}`. No scientific planner setting was tuned. Four targeted tests cover corrected model paths, complete versus partial outcomes, immutable records and pilot-gated queue registration.

No end-to-end GPU evaluation has run yet. The first cell is deliberately the integration check; successful CPU preflight alone is not deployment evidence. Historical template files remain unchanged as provenance.

## Artifacts

[Protocol and source/checkpoint hashes](protocol.json) · [Resolved configurations](resolved_configs.json) · [CPU preflight](preflight.json) · [Registration snapshot](registration.json) · [Runner](../../../scripts/medium_deployment.py) · [Tests](../../../tests/test_medium_deployment.py).

Read actual completion markers and queue status before describing progress. Do not infer results from registration or elapsed time.
