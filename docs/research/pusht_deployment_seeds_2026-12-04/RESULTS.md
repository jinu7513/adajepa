> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Joint PushT deployment seeds — complete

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
