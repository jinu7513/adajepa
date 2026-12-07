> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# 02. Closed-loop performance: current repetitions and original controls

## Five evaluation seeds: the latest completed comparison

Verified 2026-12-05T14:20:56.136058-05:00. All 40 cells have 50 terminal outcomes and matching final summaries: 8 reused + 32 new. One joint-training seed, five evaluation seeds; no retraining.

|Model|Color|100|101|102|103|104|Mean success|
|---|---|---:|---:|---:|---:|---:|---:|
|D0|default|35/50|33/50|32/50|30/50|33/50|65.2%|
|D0|redBlock|5/50|1/50|3/50|2/50|0/50|4.4%|
|D7|default|45/50|42/50|44/50|40/50|41/50|84.8%|
|D7|redBlock|2/50|7/50|5/50|10/50|6/50|12.0%|
|S7|default|47/50|44/50|45/50|37/50|45/50|87.2%|
|S7|redBlock|38/50|29/50|39/50|29/50|32/50|66.8%|
|C7|default|45/50|46/50|46/50|40/50|41/50|87.2%|
|C7|redBlock|42/50|35/50|41/50|34/50|35/50|74.8%|

The five seeds reuse 230 distinct segments from 217 source episodes across 250 evaluation instances per model/color. Means are descriptive; neither five independent trained models nor 250 independent trajectories. Seed100 was observed before extension. Preserve the original D0 gate exception.

[Verification evidence](../status_audit_2026-12-05/deployment_verified.json). Protocol and registration files remain historical immutable records.

![Five-seed deployment](figures/01_five_seed_deployment.png)

Default mean success is D0 65.2%,D7 84.8%,S7 87.2%,C7 87.2%. Red is4.4%,12.0%,66.8%,74.8%. S7 red ranges58–78%; C7 ranges68–84%. C7 has a higher descriptive red average, but do not reuse the old seed100 confidence interval as an interval for the new five-seed mean difference. Task overlap and model pairing need to be retained in any new uncertainty analysis.

The single-seed SNP5 ordering (D7 76%,C7 74%,S7 68%) motivates the running SNP/L repetition. These differences are modest relative to50-task resolution and have not yet been established across the five seeds. Do not compare a five-seed red average with one-seed SNP5 as though they had the same sampling design.

## Original seed100 factorial and adaptation evidence

The following table and intervals retain their original evaluation cohort. They are needed for component controls; they are not replaced by the repeated four-model study.

PushT provides the completed planning evidence. The table below reports epoch5, seed0, 50 tasks per cell, CEM with predictor-only online adaptation ON. All original gate decisions remain preserved. A model's gate failure is not automatically a measured zero success; zeros in this table are actual completed evaluation outcomes.

![All 18 model deployment results](../paper_b_review_2026-12-03/figures/01_deployment.png)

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

S7's poor absolute probe cannot be explained away by saying online adaptation alone must repair it: red OFF remains 74%. Original encoder/predictor coadaptation, proprioception, native goal weighting and MPC feedback remain possible contributors. The older C7 encoder-adaptation study is separate; no newly verified completion from it is added here.

## Residual × inverse interaction is conditional

On the additive success-probability scale, the red interaction is +46 pp for C without SIGReg, +30 pp for C with SIGReg, +28 pp for D without SIGReg, and **−16 pp for D with SIGReg**. The corresponding conditional intervals are [26,66], [6,56], [12,46], and [−30,−2]. C's no-SIGReg interaction is partly driven by C1 failure: C2→C3 improves only 54→56%. A positive difference-in-differences is not automatically a large practical improvement or proof of a mechanistic synergy.

The earlier consolidated registry contains 147 unique completed deployment cells, including CEM/GD and adaptation controls beyond this primary table. The December3 review verified those147 source completion markers and recorded their hashes. Two later S7 OFF cells are separately verified and listed in the December3 registry, bringing the published completed evidence to 149 unique cells. These counts do not mean that the full planned matrix is finished; seed1 training/evaluations remain deferred.

Sources: [full historical deployment report](../research_status_2026-12-02/REPORT.md), [current marker registry](../paper_b_review_2026-12-03/deployment_registry.csv), [paired task outcomes](../research_status_2026-12-02/deployment_task_outcomes.csv), [S7 ON/OFF outcomes](../predictor_friendliness_2026-12-02/completed_s7_adaptation_outcomes.csv). Historical reports' running/queued statements are superseded only by the specific verified updates here.
