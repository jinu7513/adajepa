# S0 and S7 same window multicolor controls

Requested 2026-11-30. S0 uses direct prediction without inverse/SIGReg; S7 uses residual prediction, inverse weight0.1 and SIGReg weight0.01. For each physical window, choose one of default/blue/green and use it for both input and target renders. Random colors can repeat on adjacent windows. The schedule is deterministic in seed/epoch/episode/start and changes across epochs. Red is excluded from training and selection. Existing same_window_random dataset mode clones the source visual sequence into visual_target; temporal prediction still targets the next time step, not the current frame.

Copy C0/C7 settings, data splits, initialization and hashes; training seed0,5 epochs, checkpoint3/5, same batch size and optimizer settings. No new color loss, latent partition or planner change. Register a separate immutable manifest at `two_track_outputs/seed0_a5500/factorial16/same_window_controls/`; original16-condition manifest is unchanged.

S7 waits for the existing GPU0 worker reservation; S0 waits for GPU2. Each then waits for memory below1000MiB and holds that GPU reservation through training, selection diagnostic, deployment and optional probe. Commands:

- `python -m scripts.same_window_controls --id S7 --gpu 0`
- `python -m scripts.same_window_controls --id S0 --gpu 2`

Sessions: `adajepa_same_window_s7`, `adajepa_same_window_s0`. Status and logs in each run directory. Training uses existing checkpoint resume behavior. Failures are recorded; restart the same command to resume. GPU reservations prevent preemption of existing training.

Evaluate epoch5 regardless of gate, preserving gate diagnostic records, in default/redBlock with both CEM and GD,50 paired tasks/color,seed100,horizon25,max20 replans,adaptive ON. Verify source/target/checkpoint hashes and completed50 episode records. Probe uses the existing frozen-model protocol if gate passes; gate failure is explicitly marked if probe is skipped. No SNP/L or adaptive OFF jobs are added by this protocol.

Comparison table includes D0/S0/C0 and D7/S7/C7. S-D measures adding multicolor exposure under same-color temporal pairing; C-S measures different-color pairing with matching color support and training budget. Existing S/C color schedules have the same intended uniform marginals but do not match source colors window-for-window; S decodes fewer distinct videos, so training wall time may differ. One training seed is exploratory. Read representation and control results separately. The report updates as each new deployment finishes; original D/C results are reused with validated identities.

Validation:9 tests passed covering same-color pairing, all3 colors, epoch-dependent seeded schedules, both model configurations, training guard,5-epoch budget and CEM/GD evaluation budgets. No experiment outcome is inferred from these configuration tests.
