> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# 02. Closed-loop deployment and online adaptation

PushT provides the completed planning evidence. The table below reports epoch5, seed0, 50 tasks per cell, CEM with predictor-only online adaptation ON. All original gate decisions remain preserved. A model's gate failure is not automatically a measured zero success; zeros in this table are actual completed evaluation outcomes.

![All 18 model deployment results](figures/01_deployment.png)

| Model | Default | Red | SNP1 | SNP5 | Real L |
|---|---:|---:|---:|---:|---:|
| D0 | 70% | 10% | 68% | 64% | 60% |
| D1 | 0% | 0% | 0% | 0% | 0% |
| D2 | 66% | 4% | 70% | 70% | 46% |
| D3 | 52% | 22% | 54% | 50% | 50% |
| D4 | 52% | 2% | 48% | 46% | 46% |
| D5 | 76% | 12% | 76% | 66% | 62% |
| D6 | 70% | 10% | 52% | 54% | 54% |
| D7 | 90% | 4% | 80% | 76% | 78% |
| C0 | 70% | 46% | 70% | 58% | 60% |
| C1 | 2% | 2% | 2% | 2% | 0% |
| C2 | 70% | 54% | 76% | 68% | 54% |
| C3 | 56% | 56% | 40% | 38% | 54% |
| C4 | 50% | 40% | 50% | 60% | 40% |
| C5 | 64% | 58% | 66% | 66% | 44% |
| C6 | 70% | 36% | 80% | 78% | 50% |
| C7 | 90% | 84% | 82% | 74% | 74% |
| S0 | 18% | 22% | Unavailable | Unavailable | Unavailable |
| S7 | 94% | 76% | 82% | 68% | 78% |

D7→S7 raises red success from 4% to 76% while default changes 90%→94%. The paired red difference is +72 percentage points, conditional 95% interval [60,84]. This supports color diversity in the full model7 recipe. S0's 18% default /22% red performance prevents extending that claim to color randomization alone. Residual-only D1/C1 also fail badly; the combination matters.

C7 is 84% on red versus S7's 76%, but the paired interval for the eight-point difference includes zero (the consolidated bootstrap export gives [−2,18]). This does not prove superiority or equivalence. Different older bootstrap runs can have slightly different discrete percentile endpoints. No independent encoder-seed replication resolves that uncertainty.

S7 GD achieves 88% default and 74% red. CEM/GD optimization budgets differ; this is not a compute-matched comparison. SNP1/SNP5 use the recorded salt-and-pepper implementation, not an assumed exact changed-pixel fraction. Real L changes object geometry and interactions and is not a pure visual shift.

## Adaptation controls

| Model / condition | OFF | Predictor ON | Interpretation |
|---|---:|---:|---|
| S7 default | 90% | 94% | Two additional successes in 50 paired tasks |
| S7 red | 74% | 76% | +2 pp, paired interval [−8,12]; substantial performance without adaptation |
| C7 default | 78% | 90% | +12 pp, interval [2,22] |
| C7 red | 80% | 84% | +4 pp, interval [−6,16] |
| C7 SNP5 | 76% | 74% | Small adverse point difference |
| C7 L | 72% | 74% | Small positive point difference |
| C5 red | 64% | 58% | Adaptation is not uniformly beneficial |
| C6 red | 24% | 36% | Positive but uncertain paired difference |
| D7 red | 8% | 4% | No rescue by adaptation |

S7's poor absolute probe cannot be explained away by saying online adaptation alone must repair it: red OFF remains 74%. Original encoder/predictor coadaptation, proprioception, native goal weighting and MPC feedback remain possible contributors. C7 encoder-only and encoder+predictor evaluations remain waiting for a GPU reservation at this review; they are not completed evidence.

## Residual × inverse interaction is conditional

On the additive success-probability scale, the red interaction is +46 pp for C without SIGReg, +30 pp for C with SIGReg, +28 pp for D without SIGReg, and **−16 pp for D with SIGReg**. The corresponding conditional intervals are [26,66], [6,56], [12,46], and [−30,−2]. C's no-SIGReg interaction is partly driven by C1 failure: C2→C3 improves only 54→56%. A positive difference-in-differences is not automatically a large practical improvement or proof of a mechanistic synergy.

The earlier consolidated registry contains 147 unique completed deployment cells, including CEM/GD and adaptation controls beyond this primary table. This review verified that all 147 source completion markers still exist and recorded their hashes. Two later S7 OFF cells are separately verified and listed in the current review registry, bringing the published completed evidence to 149 unique cells. These counts do not mean that the full planned matrix is finished; seed1 training/evaluations remain deferred.

Sources: [full historical deployment report](../research_status_2026-12-02/REPORT.md), [current marker registry](deployment_registry.csv), [paired task outcomes](../research_status_2026-12-02/deployment_task_outcomes.csv), [S7 ON/OFF outcomes](../predictor_friendliness_2026-12-02/completed_s7_adaptation_outcomes.csv). Historical reports' running/queued statements are superseded only by the specific verified updates here.
