> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../research/CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../research/CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Artifact map and preservation priorities

## Public Git repository

Contains source, configurations, tests, English documentation, a static sanitized
evidence snapshot, and a small results figure. It does **not** contain trained
weights or the full research data. Cloning GitHub alone cannot resume the experiments.

## Private recovery archives

Two uncompressed tar archives were prepared on the original server:

|File|Approximate size|Contents|
|---|---:|---|
|`research_recovery_core.tar`|14.9GB decimal|Original source snapshots, factorial outputs/checkpoints, S partial checkpoints, initialization, evaluation targets, Medium raw states and smoke artifacts|
|`pusht_training_data.tar`|13.5GB decimal|PushT train/validation assets, including paired appearance renders|

Each has a `.sha256` checksum and `.files.json` inventory. These are **local
archives**, not an off-server backup until copied elsewhere. Refresh after active
jobs finish. Live logs form a time-spanning snapshot; atomic checkpoint saves
preserve an individual checkpoint, not a globally paused experiment.

## Core archive layout

|Archive path|Purpose|
|---|---|
|`artifacts/factorial16/`|All original16 checkpoints, selection/gates, manifests, evaluation outcomes, diagnostics and queues|
|`source/pusht/`|Exact old PushT source snapshot, including uncommitted research code|
|`source/medium/`|Exact old isolated Medium source and preparation/smoke artifacts|
|`initialization/`|Released initialization checkpoint/configuration|
|`datasets/pushobj_eval/`|Evaluation task assets|
|`datasets/point_maze_medium_states/`|Small released Medium state/action source, sufficient to regenerate paired images|

Credentials, `.git`, W&B directories, caches, and the large regenerable Medium
image bank are excluded. The separate training-data archive extracts to
`datasets/pusht_noise/`.

## Important experiment paths (relative to factorial16)

- `{D0..D7,C0..C7}/checkpoints/model_5.pth`: primary finished checkpoints.
- `same_window_controls/{S0,S7}/checkpoints/model_latest.pth`: partial training
  recovery. Inspect stored epoch/partial_batch/optimizer_steps before resuming.
- `execution_protocol.json`: five-epoch budget override.
- `deployment_all16/`: original default/red aggregate.
- `robustness_suite_20261201/`: expanded noise/L results and corrected diagnostics.
- `transition_geometry_followup/20261201_v2/`: corrected v4 counterfactual/readout evidence.
- `planner_adaptive_multiseed_20261201/`: registered expanded matrix and deferred seed1 runs.
- `c7_encoder_adaptation_20261201/`: queued adaptation-location controls.

If storage is severely limited, preserve core before regenerable images. Retaining
the PushT training-data archive avoids dependence on external downloads and
preserves the exact training data hashes.
