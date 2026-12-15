# PushT appearance robustness · December 15, 2026

## Closed-loop deployment

[Training-seed summary](joint_deployment_20261214/summary.csv) · [Validated cells](joint_deployment_20261214/cells.csv) · [Task outcomes](joint_deployment_20261214/outcomes.csv) · [Snapshot progress](joint_deployment_20261214/progress.json)

Each cell uses evaluation seed 100 and 50 matched tasks. We reuse 20 training-seed-0 cells and add up to 40 cells for training seeds 1 and 2. Blank entries are pending. Means and sample standard deviations require all three training seeds. All models use epoch 5. D0 missed its original selection gate on all three seeds and was evaluated without retraining.

| Model | Default success (%) | Red success (%) | Red by training seed 0 / 1 / 2 (%) |
|---|---:|---:|---|
| D0 | 66.0 ± 3.5 | 6.7 ± 3.1 | 10 / 4 / 6 |
| D7 | 90.0 ± 2.0 | 8.0 ± 4.0 | 4 / 12 / 8 |
| S7 | 87.3 ± 6.1 | 77.3 ± 2.3 | 76 / 76 / 80 |
| C7 | 84.7 ± 6.1 | 78.7 ± 6.1 | 84 / 72 / 80 |

S7 and C7 outperform D7 on Red for every training seed. Their ordering changes across seeds. A single evaluation seed limits generalization across task draws. The [earlier multi-evaluation-seed table](deployment_D7_S7_C7_20261214.csv) uses training seed 0 only.

## Mechanism evidence

The [32-candidate analysis](../action_offset_2026-12-14/README.md) centers each response within its physical history. S7 tracks action-dependent Red offsets with one-step NSE 0.431 versus 1.179 for D7. C7 has much less actual centered energy (0.0168 versus 0.1957 for S7, in squared TRAIN radius units). Its NSE of 1.248 has a small denominator. These observations support separate prediction and suppression hypotheses. They do not establish a causal effect of pairing on planning.

- [Joint offset tracking](../offset_dynamics_2026-12-14/README.md) and [objective comparisons](../objective_appearance_dynamics_2026-12-14/README.md)
- [Frozen D7 gain analysis](../frozen_gain_2026-12-14/README.md), [fresh learning curves](fresh_training_curves_20261214.csv) and [candidate ranking decomposition](../candidate_decomposition_2026-12-14/README.md)
- [Fresh history intervention](../appearance_offset_2026-12-14/README.md) and [joint history intervention](../joint_offset_2026-12-14/README.md)
- [Oracle correction and equivariance](../oracle_equivariance_2026-12-14/README.md) and [similarity audit](../similarity_audit_2026-12-14/README.md)

## Reproduction

The [deployment scheduler](joint_deployment_20261214/README.md) and [28-fit training queue](joint_queue_20261214/README.md) preserve the original host layout. The queue runner originally lived beside the factorial16 training protocol. Paths and pinned hashes refer to that runtime. The [exporter](export_results.py) reads the original runtime outputs and checks terminal outcomes, physical target hashes and counts. The public tables omit local log paths. Fresh predictor initialization indices are separate from joint training seeds.

Consult the [backup ledger](../preservation_2026-12-06/status.json) and [restore instructions](../preservation_2026-12-06/RESTORE.md) for checkpoint and cache coverage. The backup and the live deployment export have independent capture times.
