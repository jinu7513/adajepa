> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# D7 / S7 / C7 — matched SNP and real L deployment

Updated: 2026-12-02T13:36:24.416307-05:00

Epoch5, CEM200 candidates/top30/10 iterations, adaptive ON (predictor last block+LN; frozen encoder),50 paired tasks, seed100, horizon25,max20 replans. SNP1/SNP5 settings apply to salt and pepper separately. L changes actual geometry and dynamics.

|Model|SNP1|SNP5|Real L|
|---|---:|---:|---:|
|D7|40/50 (80%)|38/50 (76%)|39/50 (78%)|
|S7|41/50 (82%)|34/50 (68%)|39/50 (78%)|
|C7|41/50 (82%)|37/50 (74%)|37/50 (74%)|

S7 completed: 3/3. References are reused only after checkpoint/target completion checks. One encoder training seed; these tasks are not seed replication.
