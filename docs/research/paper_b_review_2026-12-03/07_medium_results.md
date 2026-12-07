> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# 07. Medium: training trajectory and held-out red prediction

Medium provides an additional environment with a different initialization and physical task. It is not a direct numerical replication of the PushT setting. The existing dataset has3600 TRAIN and400 validation episodes, with exact paired render colors and TRAIN-only normalization. Full x,y,vx,vy proprioception is available, so even future planning success would not by itself establish visual state inference.

## Verified completion and retained epochs

D0, D7 and S7 completed20 epochs; queue completion statuses have exit code0, fixed epoch20 files exist, and their SHA-256 identities match the geometry records used for the red diagnostic. Fixed5/10/15/20 checkpoints and watcher captures are retained. C0/C7/S0 are still training in the captured operational snapshot. No original training was stopped or duplicated.

The epoch watcher measures a fixed256-window TRAIN cohort under default/blue/green with CPU inference and pooled visual tokens. State effective rank is based on centered covariance; transition-energy capture has a different denominator. Captures are descriptive; early missing epochs are not reconstructed or silently interpolated as measurements.

![Medium captured training curves](figures/06_medium_training.png)

| Epoch20 TRAIN prediction/copy | Default | Blue | Green |
|---|---:|---:|---:|
| D0 | .0149 | 10.0723 | .0924 |
| D7 | .0117 | 3.7571 | .0280 |
| S7 | .0294 | .0283 | .0277 |

D0/D7 trained on default only. S7 trained on all three colors. Thus blue/green are training-supported appearances for S7 and out-of-training appearances for D models; the same evaluation column has different training-support meaning across models. These curves do not use red for epoch selection. The full captured table, including available C0/C7/S0 epochs, is in [medium_epoch_metrics.csv](medium_epoch_metrics.csv).

## New fixed epoch20 default/red validation

The final checkpoint is fixed for each model before red inspection. Sample256 distinct validation episodes with seed20261203, one window per episode, identical physical episode/start IDs across models and colors. Three history observations at frameskip5 predict the next observation. Observed actions and configured proprioception are provided. Average visual tokens before computing error, as in the existing geometry sidecar. No adaptation or probe fitting occurs.

Red caches are named `redBlock` by the inherited interface; in Medium they change the particle site's color. There are400 red validation caches and zero red TRAIN caches. An initial nonexistent `red` alias was corrected to the manifest's `redBlock`; no model/cohort choice changed. The completed CPU inference took285.2 seconds with two threads and no GPU allocation.

![Medium paired default/red diagnostic](figures/05_medium_red.png)

| Model | Default Q | Red Q | Default effective rank | Red effective rank |
|---|---:|---:|---:|---:|
| D0 | .01182 | 24.11684 | 10.52 | 15.88 |
| D7 | .01193 | 56.93218 | 21.54 | 19.33 |
| S7 | .02778 | 3.67999 | 9.94 | 8.17 |

Q is prediction MSE divided by copying the current latent as next latent. Below1 beats copy; all three red results exceed1. S7 has the smallest red ratio among the completed checkpoints, but its red prediction is still worse than copy-current. The successful TRAIN-color prediction does not extend unchanged to held-out red. A lower red rank does not rescue predictive accuracy and is not a rank recommendation.

Default here is **validation**, unlike the TRAIN table above. Ratios have appearance-dependent denominators; raw prediction/copy errors and normalization by target variance are retained in the [original results](../paper_b_predictor_compatible/medium_red_validation/results.json). Latent scales differ by encoder. Error bars are2000 episode-bootstrap draws conditional on fixed checkpoints, not training-seed uncertainty. All six array-based metric recomputations, finite/shape checks and unique paired-episode checks passed.

## What has not been measured

No Medium CEM success is available. The old evaluation JSON is a template, not a validated runner or registered queue. Its encoder+predictor adaptation differs from PushT predictor-only adaptation. Future default/red planning needs identical hard-goal states, checked feasibility, correct per-color rendering, immutable checkpoint/config/task identities, exclusive GPU admission and50 terminal outcomes. Missing success is not zero success.

There is no completed Medium physical readout, action-counterfactual bank, visual/proprio ablation or additional encoder seed in this review. PushT's S7 red success cannot be transferred to Medium as evidence. This new negative prediction result narrows the current generalization claim and motivates checking physical consequences before changing a loss or choosing red-tuned hyperparameters.
