> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Medium epoch-20 paired default/red validation

This is a frozen, one-step visual-latent prediction diagnostic for D0, D7 and S7, not a closed-loop CEM evaluation. All three seed-0 training runs completed 20 epochs. Checkpoint SHA-256 identities match their existing epoch-20 geometry records and were checked again after inference. The other Medium runs C0/C7/S0 retained their GPU reservations; no training was stopped, restarted or added.

## Fixed protocol

- Use final epoch 20 for every model, without selecting epochs or hyperparameters on red.
- Sample 256 distinct validation episodes from the existing 400-episode split, one window each, with seed 20261203. Episode/start identities match across all models and colors. Train and validation episode IDs are disjoint.
- Use three history observations at frameskip 5 and predict the next observation. The predictor receives observed actions and the model's configured proprioception. Average visual tokens before computing these diagnostic errors, matching the earlier geometry sidecar convention.
- Compare default with the cached held-out `redBlock` domain, reported as red. Despite its inherited name, this changes the Medium particle site's color, not a PushT block. There are 400 red validation caches and no red training caches.
- CPU inference only, two Torch/BLAS threads, no model adaptation, optimization, rendering, or GPU allocation. The initial attempt used the nonexistent `red` cache alias and stopped before producing any result marker; correcting it to the manifest's `redBlock` changes no model or cohort choice.

The earlier epoch curves used a **TRAIN** cohort. Their default/blue/green values must not be directly paired with this new **validation** table. The default column here supplies the matched comparison.

## Metric and interpretation

`Q = mean((predicted_next - actual_next)^2) / mean((current - actual_next)^2)` is prediction MSE divided by the copy-current baseline MSE. Lower is better; below one beats copy-current on this metric. Both raw errors and target-variance normalization are provided in `results.json`, since an appearance-dependent denominator can change Q. Absolute latent MSE is not a common physical scale across independently trained encoders.

This evaluates distribution geometry and limited one-step predictor compatibility. It does not establish task/action information, accuracy for alternative actions, physical readout quality, candidate ranking, or planning utility. Ground-truth proprioception remains available. One joint training seed per model cannot establish training-seed robustness. No red calibration or oracle is used.

## Results

| Model | Default Q | Red Q | Default state effective rank | Red state effective rank |
|---|---:|---:|---:|---:|
| D0 | 0.01182 | 24.11684 | 10.52 | 15.88 |
| D7 | 0.01193 | 56.93218 | 21.54 | 19.33 |
| S7 | 0.02778 | 3.67999 | 9.94 | 8.17 |

S7 has the smallest red Q among these three checkpoints, but **all three red Q values exceed one**, including S7 at 3.68. Thus the low prediction error seen for S7 on training colors does not extend unchanged to this held-out appearance. This is compatible with a benefit from color diversity but does not establish robust red dynamics or planning. The effective-rank values are descriptive, not selected subspaces or evidence that smaller rank causes better prediction.

All six metric recomputations from saved endpoint arrays and all paired episode-identity checks passed. Inference completed in 285.2 seconds on CPU.

## Execution and artifacts

Run `scripts/medium_red_diagnostic.py` through the Medium runtime with `--project /home/jinwoo/adajepa-point-maze --output <new-directory>`. Existing per-model result markers are protected against overwrite. Private endpoint arrays and full spectra remain in `/home/jinwoo/adajepa-visual-robustness/reports/medium_red_val_20261203`; public derived metrics and provenance are in `results.json`.

Closed-loop default/red CEM remains unrun and is not registered by this diagnostic. All three GPUs are reserved by existing Medium training. The old CEM JSON is still a template, not a validated execution queue.
