> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

**December6 configuration repair:** [Entry-point fix, validation and queue recovery](../deployment_config_repair_2026-12-06/README.md). Original failed pilot retained; retry awaits an exclusive GPU. Scientific settings unchanged.

# Medium deployment: one held-out maze and salt-and-pepper observations

December6 user request: add one maze-layout change and SNP. Scope is **SNP1, SNP5, and the existing MEDIUM_MAZE_EVAL layout** for D0/D7/S7/C7/S0/C0 epoch20, training seed0, evaluation seed100,50 tasks each. This adds18 cells/900 outcomes to the original12 default/red cells/600 outcomes. No blue/green sweep, training, additional seeds or second layout is added.

**Status: CPU-preflight verified and registered; GPU deployment not yet executed at registration.** Existing PushT training continues. This report is an execution protocol, not a success-rate result.

![Original and held-out maze structures](maze_layouts.png)

## Conditions and comparison units

|Condition|Maze and targets|Visual observations|Physical/proprio input|
|---|---|---|---|
|SNP1|Original Medium, exact same50 starts/goals as default/red|Salt-and-pepper density0.01|Unchanged|
|SNP5|Original Medium, exact same50 starts/goals as default/red|Salt-and-pepper density0.05|Unchanged|
|medium_eval|One predefined alternate8×8 maze, its own valid50-start/goal bank|Default particle color, clean images|Same state/action definition; different walls and valid trajectories|

MEDIUM_MAZE_EVAL is selected from the existing environment source before evaluating model performance. No layout is selected by red success. New-layout goals are sampled with the original distant-cell/velocity rule after replacing the free-cell list with that layout's free cells. All pairs have a graph path; their graph-distance distribution is retained privately in targets.json, with its hash in the public protocol. Connectivity does not prove reachability within100 executed controls.

The six models share identical physical targets within each condition. SNP tasks are also paired with original default/red. The alternate maze changes the goal cohort as well as walls; default-versus-alternate success differences do not isolate a pure layout effect at identical physical tasks. One alternate layout does not establish broad navigation generalization.

## Noise implementation

The existing image_corruption.py samples salt and pepper locations separately, with replacement, using density0.01 or0.05 for each. These are not exact1%/5% total changed-pixel fractions. All RGB channels at a selected pixel become white or black; only visual observations change.

The original hard-goal preparation path does not corrupt its initial/goal images. The isolated extension explicitly corrupts both once after verifying their clean rendered hashes. Each task and endpoint has a fixed reproducible seed derived from20261206 and the original task seed. Feedback observations use the existing evaluator's seeded per-call corruption, so successive observations receive varying, reproducible noise. This also reaches the adaptation replay buffer. No live planner/environment code is edited and no image is intentionally double-corrupted.

This is one fixed corruption-seed protocol, not replication across independent corruption seeds. Noise timing and traversal can diverge after policies choose different trajectories or terminate.

## Preserved planner and execution

The existing six final checkpoints, CEM budget, adaptation and success rule are unchanged:200 candidates,top30,10 CEM iterations,horizon25 controls,execute5,max20 replans; encoder-head and predictor online adaptation; XY distance<0.5. The native objective remains visual-only alpha0, while the model receives full x/y/vx/vy proprio. Success is therefore not evidence of visual-only state estimation.

An isolated extension imports the pinned original deployment runner for exclusive queue admission, checkpoint/source validation,50-terminal-outcome checks and physical replay retention. Original default/red files and jobs are unchanged. Eighteen new jobs use priorities192.00–192.17, after the original evaluation cells and before unstarted joint seed2 fits. No running job is preempted.

All new cells depend on the original D0/default technical pilot. The D0 cell of each new condition additionally gates the other five models in that condition. Gates require technical completion regardless of measured success, not favorable performance. Failure preserves partial evidence and blocks dependent cells for inspection. These are full50-task first cells, not extra pilot tasks.

## Validation and limitations

CPU preflight renders300 endpoints, checks exact physical-state/proprio preservation, deterministic corruption, exact pairing to original default targets for both SNP levels, new-layout path connectivity, and18 resolved Hydra configurations including exact maze-string escaping. Five targeted tests cover disconnected goals, deterministic visual-only corruption, condition-specific arguments exact Hydra maze-delimiter preservation, and idempotent gated registration.

GPU integration remains untested until the first cells execute; no success percentage is available yet. Fixed inputs and code are hashed before/after every cell. Complete markers require original terminal/final-summary consistency, runtime target/image verification and finite saved physical replay. Missing/failed cells are not zero success.

[Immutable protocol](protocol.json) · [Resolved configs](resolved_configs.json) · [Preflight](preflight.json) · [Registration](registration.json) · [Extension runner](../../../scripts/medium_ood_deployment.py) · [Tests](../../../tests/test_medium_ood_deployment.py) · [Original default/red protocol](../medium_deployment_2026-12-06/README.md).
