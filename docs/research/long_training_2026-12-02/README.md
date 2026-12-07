> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

**Later update:** [Consolidated results and scheduling audit](../research_status_2026-12-02/README.md). First four-cell predictor-seed0 comparison is complete; Medium D0/D7 are training. S7 OFF is promoted via `priority_s7_cem_off` under an exclusive queue reservation after the measured sharing trial. Snapshots below retain their original time.

# Authorized Medium and frozen-predictor training

Read [TRAINING_PROTOCOL.md](TRAINING_PROTOCOL.md) for budgets, controls, tests and continuation. [REPORT.md](REPORT.md) / `dashboard.json` are static publication snapshots; current local files update every30seconds. [S7 OOD completion](S7_OOD_COMPLETED.md) records SNP1 41/50,SNP5 34/50,L39/50.

Medium: six seed0 models D/S/C0,7 ×20epochs. Frozen study: two frozen visual encoders ×two fresh predictor types ×three predictor initialization seeds,10,000updates each. These are not encoder-seed replications. Cache extraction and100-update pilot passed; all 12 frozen fits are complete; Medium D0/D7/S7/S0 are complete and C0/C7 remain running at the December5 audit.

`source_hashes.json` records live source identity. Public queue paths have environment overrides; published and live source hashes can therefore differ in path configuration. Preserve original registration JSONs and regenerate/rebase working copies on migration. Do not rerun already active workers. The current user explicitly authorized this queue; earlier unlaunched-design notes are historical.

`readout_references.csv` gives encoded-target and copy-current physical decoding errors for each frozen encoder/color, using the exact same readout as predictor evaluation. These are reference scores, not mathematical error bounds. Compare them alongside predictor errors before attributing differences to dynamics learning.
