# Authorized Medium and frozen-predictor training

Read [TRAINING_PROTOCOL.md](TRAINING_PROTOCOL.md) for budgets, controls, tests and continuation. [REPORT.md](REPORT.md) / `dashboard.json` are static publication snapshots; current local files update every30seconds. [S7 OOD completion](S7_OOD_COMPLETED.md) records SNP1 41/50,SNP5 34/50,L39/50.

Medium: six seed0 models D/S/C0,7 ×20epochs. Frozen study: two frozen visual encoders ×two fresh predictor types ×three predictor initialization seeds,10,000updates each. These are not encoder-seed replications. Cache extraction and100-update pilot passed; long training is running/queued, not complete.

`source_hashes.json` records live source identity. Public queue paths have environment overrides; published and live source hashes can therefore differ in path configuration. Preserve original registration JSONs and regenerate/rebase working copies on migration. Do not rerun already active workers. The current user explicitly authorized this queue; earlier unlaunched-design notes are historical.

`readout_references.csv` gives encoded-target and copy-current physical decoding errors for each frozen encoder/color, using the exact same readout as predictor evaluation. These are reference scores, not mathematical error bounds. Compare them alongside predictor errors before attributing differences to dynamics learning.
