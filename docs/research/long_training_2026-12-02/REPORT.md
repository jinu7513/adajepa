> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Authorized long-training queue
Updated: 2026-12-02T13:45:58.396790-05:00

Medium: D/S/C0,7; seed0;20epochs each. Frozen2x2: C6/C7 encoders × Direct/Residual, common frozen action/proprio,3 predictor initialization seeds,10,000updates per fit. These seeds do not replicate encoder training.

|Job|State|GPU|Progress|
|---|---|---:|---|
|medium_D0|running|1|epoch 1/20 Train 1691/9113|
|medium_D7|queued|None||
|medium_S7|queued|None||
|medium_C7|queued|None||
|medium_S0|queued|None||
|medium_C0|queued|None||
|separation_cache|complete|2|C7 val redBlock 32 1024|
|separation_pilot100|complete|2|updates 100/100|
|separation_C6_direct_seed0|running|2|updates 6200/10000|
|separation_C6_residual_seed0|queued|None|updates 0/10000|
|separation_C7_direct_seed0|queued|None|updates 0/10000|
|separation_C7_residual_seed0|queued|None|updates 0/10000|
|separation_C6_direct_seed1|queued|None|updates 0/10000|
|separation_C6_residual_seed1|queued|None|updates 0/10000|
|separation_C7_direct_seed1|queued|None|updates 0/10000|
|separation_C7_residual_seed1|queued|None|updates 0/10000|
|separation_C6_direct_seed2|queued|None|updates 0/10000|
|separation_C6_residual_seed2|queued|None|updates 0/10000|
|separation_C7_direct_seed2|queued|None|updates 0/10000|
|separation_C7_residual_seed2|queued|None|updates 0/10000|

## Latest frozen-predictor measurements

|Fit|Update|Color|Prediction/copy|Shuffled/copy|Block XY RMSE px|
|---|---:|---|---:|---:|---:|
|C6_direct_seed0|5000|default|0.3726|1.0559|15.33|
|C6_direct_seed0|5000|redBlock|0.6897|1.4055|22.43|

Fixed new8192/1024-window train/validation cohort; readouts fit only on TRAIN/default. Interim updates are learning curves, not final conclusions. Old candidate-bank or deployment results are not directly comparable to these errors. Existing active evaluations are not preempted. GPU locks are released between queued jobs. Failed jobs remain failed for inspection rather than silently being counted as complete.
