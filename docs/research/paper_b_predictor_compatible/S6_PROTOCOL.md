> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Bounded S6 protocol

Copy the actual immutable S7 row; change only id S7→S6, residual→direct and output location. Same source hash, data split hashes, seed0,5epochs, checkpoints3/5, frameskip5/history3/prediction1,batch32, encoder LR1e-5,predictor/action LR5e-4,inverse.1,SIGReg.01. Same dataset pairing function and color seed yield identical source/target colors for a fixed epoch/episode/start. Training dynamics may still affect runtime, and bitwise determinism is not promised.

Runner scripts/paper_b_s6.py imports the recorded live PushT implementation; historical S0/S7 registries are not altered. Manifest is immutable. Uses exclusive worker, shared-evaluation admission and legacy GPU reservation locks, then rejects any GPU compute PID. Source/split/checkpoint hashes are verified. Existing training resume is reused; finished checkpoints are skipped. Original selection.json remains intact. Fixed epoch5 is evaluated independent of the diagnostic gate, with the exception explicitly recorded.

Only CEM adaptiveON default/red:50 tasks,seed100,horizon25,execute5,max20replans,200candidates,10iterations,top30. Reuse tested native command. Complete markers require all50 sequential task records, terminal success or replan limit, aggregate-rate parity and stable checkpoint hash. Partial evaluations are preserved and require inspection rather than deleting logs. No GD/OFF/SNP/L expansion.

Prepare: `/home/jinwoo/.venvs/adajepa/bin/python /home/jinwoo/adajepa-paper-b/scripts/paper_b_s6.py`

Safe attempt: `/home/jinwoo/.venvs/adajepa/bin/python /home/jinwoo/adajepa-paper-b/scripts/paper_b_s6.py --run --gpu 0`

The attempt exits waiting if locked; it does not bypass active Medium jobs. GPU can be0/1/2 after inspection. Check status under FACTORIAL_ROOT/paper_b_s6_seed0/S6. Budget: one five-epoch joint fit plus two50-task CEM runs;12GiB free-space admission minimum. No source checkpoint is changed.
