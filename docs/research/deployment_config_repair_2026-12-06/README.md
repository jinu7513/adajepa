> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# Deployment entrypoint repair — December 6, 2026

The first Medium D0/default deployment failed before rollout with `Primary config module 'conf' not found`. This was an execution/configuration failure, not a zero-success evaluation. The user explicitly requested repair.

## Cause and correction

The wrappers import the Hydra-decorated `plan.main` from another Python module. Hydra then interprets its relative `config_path="conf"` as an importable configuration package; the existing configuration directory is not such a package. Prior preflight used `initialize_config_dir`, which did not exercise this entrypoint and therefore missed the failure.

All three wrappers now pass `--config-path` with the absolute **original runtime's conf directory** before the existing arguments. This covers Medium default/red, Medium SNP1/SNP5/held-out maze, and the queued matched fresh-predictor deployment. Neither live training source nor model, target, horizon, cost, adaptation, sample count or seed settings changed.

## Validation

- Real Hydra-decorated wrapper entrypoints passed CPU-only `--cfg job --resolve` checks for all **12 + 18 + 24 = 54** prepared configurations. Each resolved configuration exactly equals its original saved configuration. CUDA was hidden and no rollout or training ran.
- All **15** existing targeted Medium, OOD and matched-fresh tests passed.
- The reproducible integration check is [check_deployment_hydra_entrypoints.py](../../../tests/check_deployment_hydra_entrypoints.py). Run it in the corresponding installed runtime with `CUDA_VISIBLE_DEVICES=''` and one runner stem: `medium_deployment`, `medium_ood_deployment` or `matched_fresh_predictor`. It requires the prepared private artifacts.
- Private runner/protocol revisions are explicit in [repair.json](repair.json). Full pinned-input validation passed for all three installed private runners after the revision. Old runners, protocols and failed pilot output are archived privately under `repair_history/hydra_config_path_repair_20261206`.

## Queue recovery and limits

The original failed D0/default execution directory, queue status and queue log were retained. Only that failed job was returned to `pending`, under its existing job lock, with the same job ID and unchanged registry/dependencies. Other Medium jobs still wait for technical completion of this pilot. No worker was restarted, no active training was stopped and no duplicate job was registered. Fresh training has not started; its pending runner received the same preventive fix.

At repair time all three GPUs still trained PushT (D0 seed2, S7 seed1, C7 seed1). The existing queue will retry the pilot when an exclusive GPU becomes available. It will not preempt these jobs. The first actual rollout remains the integration gate: passing configuration checks does not establish end-to-end deployment success or rule out later runtime errors. No new success-rate result is reported here.
