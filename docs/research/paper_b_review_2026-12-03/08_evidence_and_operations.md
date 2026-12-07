> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# 08. Evidence quality, reproducibility and operational status

## What this review actually verified

The review starts from the current research branch rather than resetting to a historical handoff commit. It reads the existing specialist evidence, exports current operational state, rebuilds graphs from numeric files, and publishes a connected report set. No experiment is restarted merely because an old Markdown snapshot says pending.

- All147 completion markers referenced by the prior consolidated deployment registry exist; their current hashes are exported. Two S7 OFF completion markers and their associated source hashes are also checked, giving149 published unique completed cells in the current registry.
- Medium D0/D7/S7 completed20epoch statuses and available fixed-cohort geometry records are exported. Final checkpoint hashes were verified in the immediately preceding red evaluation. The review adds no new inference.
- All12 frozen-predictor jobs are complete in the live queue. Their detailed weight/schedule/decoder identity verification belongs to the preceding mechanism study and is linked rather than falsely claimed as newly rerun.
- The six new figures are generated from public numeric tables. Expected row counts and exact condition/target/band matching are asserted by the plotting script. Source hashes and report links are retained in the inventory.

Marker existence/hash export is not a fresh replay of every historical trajectory or an independent reproduction of every metric. Old tests and audits remain evidence from their original date. Latest red metric recomputation and the new review's link/plot checks are separately recorded.

## Operational categories at the captured time

| Category | Work |
|---|---|
| Completed | Published PushT deployments and diagnostics; S7 OFF;12 frozen predictors and mechanism analysis; TRAIN-color readouts; Medium D0/D7/S7 epoch20; paired Medium red latent diagnostic |
| Running / reserved | Medium C0/C7/S0 training; existing queue workers and epoch-geometry monitoring |
| Prepared / waiting | Bounded PushT S6 seed0 fiveepoch + default/red CEM control; no S6 automatic waiting daemon registered; C7 encoder-adaptation worker waiting on reservation |
| Template / design only | Medium CEM template; matched S7/C7 fresh-predictor study; extra joint-training seeds |
| Unresolved scientific questions | Fresh-predictor action bank, intrinsic S7 learnability, visual versus proprio contributions, Medium planning, independent encoder-seed replication |

Instantaneous0% utilization is not an idle GPU when a training process and reservation hold it. The [operational snapshot](operational_snapshot.json) records process/job state and GPU memory/utilization at a timestamp; it is not a live dashboard. Existing queue/lock ownership was respected. The user requested a report and publication, not additional training or expansion of the evaluation budget.

## Historical invalidations and changing interpretations

Counterfactual color-v1 and pose-render-v3 remain invalid; use corrected v4 or later audited suites. Exact records remain in [KNOWN_ISSUES](../../handoff/KNOWN_ISSUES.md). Original gates and failed/interrupted evaluation records are not removed. Do not count an interrupted resource trial as a completed deployment.

Some early reports still state that only five frozen fits completed, S7 OFF was running, or Medium had only mutable latest checkpoints. Those statements describe their capture dates and are superseded by this review's specific updates. An older proposed explanation that Residual increases decoder-sensitive error is superseded by the exact weighted-error/cross-term analysis. Historical numeric evidence is preserved; outdated interpretation is not repeated as a current conclusion.

## Rebuild and inspect

Run `python docs/research/paper_b_review_2026-12-03/build_figures.py` in an environment with NumPy and Matplotlib. The script reads only published CSV/JSON files and emits PNG/SVG. It starts no training or simulation. [medium_epoch_metrics.csv](medium_epoch_metrics.csv) is the fixed capture used by the curve figure, so future live epochs cannot silently change this published plot.

The [source catalog](SOURCE_CATALOG.md) links the specialist reports. [artifact_inventory.csv](artifact_inventory.csv) enumerates the pre-existing public research/handoff artifacts with SHA-256, size and role. Inclusion in the catalog is not a validity endorsement: consult protocol, date and invalidation records. Reused tables/figures are not counted as independent experiments.

Public files include derived metrics, provenance, scripts and graphs. Raw weights, datasets, private endpoint arrays, archives and credentials are excluded. Many inference scripts require the private artifacts named in their manifests; figure reproduction does not. No email or external message was sent.
