# Verified delivery ledger

See [all jobs](jobs.csv), [manifest](manifest.csv), [planned handover](handover.csv) and [live commands](README.md). This ledger describes recorded artifacts only.

### Done

- Cycle_0_default · 43/50
- Cycle_0_redBlock · 38/50
- P23_0_default · 42/50
- P23_0_redBlock · 41/50
- ancillary_0_panel
- ON_1_diagnostics
- C7-late_0_prefix
- C7-late_0_resume
- S7-late_0_prefix
- S7-late_0_resume
- C7-SG_1_fit
- ref28_0_toggle
- C7-SG_1_selection
- C7-SG_1_panel
- C7-SG_1_default · 1/50
- C7-SG_1_redBlock · 1/50
- S7_0_H195V60
- S7_0_H195V90
- C7_0_H195V60
- C7_0_H195V90
- S7_0_H015V60
- S7_0_H015V90
- C7_0_H015V60
- C7_0_H015V90
- S7-SG_1_fit
- S7-SG_1_selection
- S7-SG_1_panel
- S7-SG_1_default · 23/50
- S7-SG_1_redBlock · 21/50
- C7-late_0_fit
- C7-late_0_selection
- C7-late_0_panel
- C7-late_0_default · 2/50
- C7-late_0_redBlock · 1/50
- S7_1_H015V60
- S7_1_H195V60
- S7_1_H015V90
- S7_1_H195V90
- C7_1_H015V60
- C7_1_H195V60
- C7_1_H015V90
- C7_1_H195V90
- S7_2_H015V60
- S7_2_H195V60
- S7_2_H015V90
- S7_2_H195V90
- C7_2_H015V60
- C7_2_H195V60
- C7_2_H015V90
- C7_2_H195V90
- D7_0_H015V60
- D7_0_H195V60
- D7_0_H015V90
- D7_0_H195V90
- D7_1_H015V60
- D7_1_H195V60
- D7_1_H015V90
- D7_1_H195V90
- D7_2_H015V60
- D7_2_H195V60
- D7_2_H015V90
- D7_2_H195V90

### Active

- S7-late_0_fit

### Failed

- bank_0_panel

### Reserved

- S7-late_0_selection
- S7-late_0_panel
- S7-late_0_default
- S7-late_0_redBlock
- C4_1_default
- C4_1_redBlock
- C5_1_default
- C5_1_redBlock
- C4_2_default
- C4_2_redBlock
- C5_2_default
- C5_2_redBlock
- block2_0_check

### Handover


## Decision gates

Verified complete panels cover 29 model-seed cells. Block 2 preflight passed = True. A missing or false gate holds all four fits.

Reused historical adaptive controls, D7/S7/C7 panel cells and PointMaze checkpoints. Existing jobs on the other GPUs retain priority. No SG seed 2 or fresh predictor fits.

SG replication determines whether both F signs persist. Delayed SG requires exact continuation before assessing maintenance. C4/C5 deployment and missing Same cells determine the full factorial. P2 is estimation only and requires separate on-device engineering checks.

The failed bank_0_panel job is the archived first attempt. The separate December 28 full revalidation supersedes it for admission. See [reference audit](REFERENCE.md).

The [direct cuDNN test](device_toggle.csv) has written results.
