> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# SNP1, SNP5 and real-L deployment across five evaluation seeds

Registered December 5, 2026 on explicit user request. Existing joint D0/D7/S7/C7, training seed0, epoch5. Evaluation seeds100–104,50 tasks/cell, CEM predictor-only online adaptation ON. **60 total cells;12 audited seed100 cells reused;48 new cells registered** in the existing non-preempting shared queue. No new model training, no change to existing Medium jobs, S6 or fresh-predictor deployment.

[Current result snapshot](RESULTS.md), [immutable protocol](protocol.json), [CPU preflight](preflight.json), [task schedule](task_schedule.csv), [runner](../../../scripts/pusht_ood_deployment_seeds.py), [tests](../../../tests/test_pusht_ood_deployment_seeds.py).

## Purpose and interpretation

Seed100 SNP5 success is D7 76%, C7 74%, S7 68%, D0 64%. This extension tests whether that ordering persists across evaluation cohorts/RNG. It does not select checkpoints/hyperparameters or train five independent encoders. Native CEM planning remains separate from fixed-bank oracle rescoring and visual action-response metrics.

Red S7 success across the earlier five evaluation seeds ranges58–78%, mean66.8%; C7 ranges68–84%, mean74.8%. S7 remains much higher on average than D7/D0 in red, but is not universally superior or stable across all shifts. Compare condition-specific descriptive means and paired task outcomes rather than infer one scalar representation quality.

## Matched protocol

The existing CEM budget is retained:200 candidates,top30,10 iterations,horizon25,execute5,max20 replans. Predictor last block/norm adaptation:one Adam step,lr0.0005,recent5; encoder frozen. Original selection/gate records retained, including D0's fixed-epoch exception.

SNP1/SNP5 use default object color and historical corruption_seed20261126, with0.01/0.05 salt and pepper sampling separately; these are not exact total changed-pixel fractions. Evaluation seeds change task selection/order and native simulation/planner RNG. This is not a separate sweep of independent corruption_seed values.

Real L uses the established L_segments.pkl, with real L geometry/physics and L-generated goals. Its segment episode/offset order matches the T bank and each selected segment is marked L. It does not reuse T physical goals; cross-shape comparisons are not appearance-only controls. Initial/goal physical arrays must match across models within each condition/seed.

Five seeds cover250 evaluation instances/model/condition but only230 unique segment indices from217 source episodes. Keep overlap and cluster source episodes for task uncertainty; no independence claim for250 runs or five trained models. The task schedule's episode/offset identity applies to T and L, while physical outcomes differ.

## Validation and execution

All12 reused cells passed checkpoint/target/selection hashes, saved Hydra settings, contiguous50 terminal outcomes, final success summary and within-condition physical-target agreement. Eight targeted tests passed, including interrupted-output rejection, immutable registration, queue admission and corruption/shape command routing. Three CPU Hydra resolution checks passed for SNP1/SNP5/L.

The queue reads the new pusht_ood_evaluation_seeds_jobs.json registry. Each new cell requires an exclusive queue-owned GPU assignment; existing workers are not restarted. Checkpoint/config/environment/planning sources and both target banks are pinned, checked before/after every evaluation. Partial failures remain visible and are not counted as zero or automatically retried. No changes to the existing default/red runner or registry.

Live root: /home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16/joint_ood_deployment_seeds_20261205/. REPORT.md/results.json refresh after completed cells; the GitHub result table is a dated snapshot. Registered is not completed.

First execution verified: GPU2 started D0/SNP1/seed101. See [registration snapshot](registration.json). This is running, not a completed new result.
