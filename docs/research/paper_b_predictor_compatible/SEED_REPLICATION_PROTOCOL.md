> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Joint training replication — approval required

Minimum requested design: D0/D7/S7/C7 at seeds0,1,2; originalseed0 reused, eight new five-epoch joint fits. Add D6/S6/C6 only later. Preserve source pretrained checkpoint, splits, optimizer/batch/history and fixedepoch5 selection; record initialization, physical sample order and color-schedule seed. Existing predictor seeds0/1/2 do not satisfy this.

Prepare isolated rows from each actual original manifest, replacing seed with1/2 and output with a new seed-specific directory. Reuse factorial16.train_command; same-window stays same-window. Check existing deferred seed1 registry and checkpoint files immediately before registration to avoid duplicates. No auto-launch flag is supplied in this design.

Budget request must cover eight joint fits plus16 default/red50-task CEM cells. Conservative storage reservation:12GiB per fit (96GiB total); measure actual source checkpoint/optimizer sizes before tightening. GPU hours are not yet reliably estimated from completed comparable S7 wall times; obtain log start/end intervals and exclude queue waiting before requesting approval. A fabricated hours estimate is worse than an explicit unresolved bound. All3 GPUs currently reserved, so no completion-time promise is made.

Task-bootstrap uncertainty stays separate from between-training-seed variation. Red never selects rank/checkpoint/loss. Additional noise realizations are evaluation randomness, not training replication. Approval is required by the user-supplied Paper B handoff for this eight-fit expansion.

Prepared eight exact training argument vectors in `seed_jobs_proposed.json`; generation runs no jobs. Observed config-file→epoch5 checkpoint timestamp spans: D0 15.3h,D7 22.9h,C7 23.6h,S7 22.8h. These include initialization/I/O and possible interruptions; they are rough wall-span proxies, not measured active GPU hours. Two extra seeds each imply roughly169 single-GPU-equivalent wall-hours plus16CEM cells; reserve roughly170–220 GPU-hours provisionally and validate runtime on the first approved fit. S6 can similarly take about20–30h plus evaluation.
