> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# PushT joint models: five deployment seeds, no retraining

The researcher clarified that "multiple seeds" means **deployment/evaluation seeds of existing joint models**, not new encoder training or new fresh-predictor fits. This protocol covers D0/D7/S7/C7, fixed joint-training seed0, epoch5, default/red, CEM with predictor-only online adaptation ON. It retains the original readout/planning distinction: these are closed-loop evaluations, not probes or candidate-bank rescoring.

## Fixed scope

| Item | Value |
|---|---|
| Joint models | D0, D7, S7, C7 |
| Checkpoint | Existing immutable epoch5; no retraining, gate changes or red checkpoint selection |
| Evaluation seeds | 100,101,102,103,104 |
| Conditions | Default and redBlock (red T-shaped block) |
| Tasks | 50 per seed/model/condition |
| Total cells | 40; eight completed seed100 cells reused,32 newly queued cells |
| Total evaluation episodes | 2000 including400 reused;1600 new |
| CEM | 200 candidates, top30,10 optimization steps, horizon25, execute5, at most20 replans |
| Adaptation | Predictor last block+norm, one Adam step at5e−4, recent5; encoder frozen; reset model per task |
| Native objective | Staged, alpha1,base2; original visual/proprio weighting |

This is the existing joint-model comparison, **not deployment of the six fresh C7 predictors**. Those remain a separate unregistered study. Additional joint-training seeds and S6 are not added by this request. No SNP/L/GD/OFF expansion is implied.

## What the evaluation seed changes

The existing target bank contains1000 physical segments. Native `prepare_targets_from_segments` uses `random.Random(seed).sample(segments,50)`; therefore a seed changes selected task segments and their ordering. Native per-task simulation/planner RNG is `seed * sample_idx + 1`. The planner resets Torch/NumPy RNG and adaptive weights per episode. The same seed has the same tasks and RNG policy across all four models and both colors.

The five seeds select230 distinct bank segments from217 source episodes across250 evaluation instances. Overlap is retained and explicitly exported in `task_schedule.csv`;250 runs are **not250 independent physical trajectories**. Initial RNG1 is shared by sample0 across seeds, but the selected physical task generally differs. Do not describe this as five encoder-training seeds or isolate it as only CEM-noise replication: task sampling and planner RNG both change.

Report all five seed-specific rates, their mean and descriptive spread. Any paired task uncertainty should preserve model/color pairing and cluster repeated segments/windows by source episode; do not use naive250-independent-task or five-independent-model intervals. Seed100 was already observed before this extension; this is a robustness follow-up, not a wholly untouched benchmark.

## Reuse and validation

Eight seed100 results are reused only after checking saved Hydra settings, checkpoint/target hashes, original selection records, contiguous per-task replans,50 terminal outcomes, and agreement with final success summaries. All eight saved physical initial/goal arrays have identical hashes. D0's original gate record is preserved, including its failure; the established fixed-epoch evaluation exception remains explicit.

Before and after every new cell, the runner rechecks checkpoint, training config, selection record, target-bank and planning/model/environment source hashes. New outputs use an isolated folder. Every cell must have50 terminal outcomes: successful termination or step20 failure, plus a matching final success-rate log. Actual physical initial/goal arrays are compared under a per-seed lock across completed models/colors. A mismatch or partial/failed result is retained for inspection and is not automatically retried or counted as zero.

Eight focused tests cover terminal validation, malformed/interrupted outcomes, immutable protocol protection, native seed schedules and overlap, evaluation-only command scope, queue admission, and idempotent32-cell registration. Two representative Hydra commands are resolved on CPU without simulator/model inference. Actual CEM execution waits for exclusive GPU admission; no new-seed cell had completed at registration; all 32 new cells have now completed and passed terminal-outcome verification.

## Queue behavior

The32 jobs are registered in the existing non-preempting shared queue as `pusht_evaluation_seeds_jobs.json`. Existing Medium training is preserved. A worker can pick an evaluation after its current GPU job releases the reservation; all Medium runs need not finish simultaneously. Existing legacy GPU1 evaluation workers remain active and may compete for that GPU's reservation, so exact start order is not guaranteed. No workers are killed or restarted.

The runner requires the queue-owned GPU assignment and verifies its parent worker/status identity. It does not reacquire the queue's exclusive lock. Completion markers identify the protocol/checkpoint/target hashes and outcome count. The queue does not automatically retry failed jobs. Preparation, registration and execution are separate operations; a prepared file is never labeled as an evaluated result.

## Files and reproduction

- [Registered protocol and input hashes](protocol.json)
- [Task identities and RNG mapping](task_schedule.csv)
- [Registration snapshot](registration.json)
- [Completed result table](RESULTS.md); a dated snapshot, not a live dashboard
- [CPU preflight](preflight.json)
- [Runner](../../../scripts/pusht_deployment_seeds.py) and [tests](../../../tests/test_pusht_deployment_seeds.py)

Live root: `/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16/joint_deployment_seeds_20261204/`. Its `REPORT.md` and `results.json` update after completed cells; queue job statuses distinguish pending/running/failed work. Source snapshots and original outputs remain unchanged. The private runner is an immutable copy of the published script; source drift fails closed.

Commands from the Paper B worktree, using the existing PushT Python environment:

```bash
python scripts/pusht_deployment_seeds.py prepare
python scripts/pusht_deployment_seeds.py register
python scripts/pusht_deployment_seeds.py report
python -m unittest discover -s tests -p test_pusht_deployment_seeds.py -v
```

`run --cell ...` is invoked only by the registered queue, not manually alongside an occupied GPU. `prepare`/`register` are idempotent only when the pinned protocol is unchanged; do not edit a registered runner or overwrite partial output to bypass validation.
