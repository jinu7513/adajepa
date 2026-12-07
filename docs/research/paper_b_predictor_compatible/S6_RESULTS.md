> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# S6 results

State: ready_waiting_for_idle_gpu. No training losses, gate outcome, checkpoint or task-success values exist yet. The attempted launch was blocked by `.shared-eval-gpu0.lock`; all GPUs had active Medium reservations at that December2 attempt. On December5 GPU2 is waiting; S6 still has no checkpoint or daemon, and this documentation audit does not launch it.5 tests passed: exact S7 configuration delta/output isolation, immutable registration, same-window deterministic color coverage/epoch schedule, bounded command scope. Existing trainer checkpoint-resume code is reused; end-to-end interruption recovery remains untested for S6 until a checkpoint exists.

Required final outputs: model3/5 hashes; loss curves; original gate; default/red50-task CEM markers and paired outcomes; matched D6/S6/C6 versus D7/S7/C7 table. Failure never becomes0%.
