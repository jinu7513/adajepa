> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# TRAIN-color readouts: completed CPU follow-up

December 2, 2026. Protocol was written before computation. Four frozen seed0/epoch5 encoders; 256 common TRAIN windows and 128 validation windows from 21 trajectories. D0 is the primary baseline. This is a **linear readout experiment**, not predictor training, intervention, bank rescoring or closed-loop deployment.

## Main result

S7 full-feature red position and observed-displacement readouts improve when trained on TRAIN colors, including with the same 256-row budget. The benefit is neither universal across models nor universal across physical targets. Red was never used to fit or select a readout, PCA, rank or epoch. The dataset has been examined in prior work; this is not a new untouched benchmark.

Full-feature block-position Euclidean RMSE (pixels):

|Model|Default eval: default / mixed / pooled fit|Red eval: default / mixed / pooled fit|
|---|---:|---:|
|D0|13.35 / 28.79 / 22.97|43.08 / 40.00 / 39.16|
|D7|12.06 / 25.97 / 17.99|38.14 / 70.16 / 68.59|
|S7|10.90 / 14.79 / 10.42|104.59 / 50.52 / 42.30|
|C7|9.28 / 9.40 / 12.83|15.79 / 16.14 / 18.35|

Default and mixed use 256 rows with identical physical-window coverage; mixed assigns one balanced TRAIN color per window. Pooled uses three views of the same 256 physical windows (768 rows). Mean-loss ridge and a repeated-default numerical control remove the mechanical penalty change caused by tripling rows. Mixed uses one predetermined assignment, not assignment-seed replication.

For S7 full red position, mixed minus default is −54.07 px, conditional paired trajectory-bootstrap 95% interval [−65.76, −40.29]; pooled minus default is −62.29 [−73.87, −48.31]. The same-row-count result rules out attributing the entire observed benefit merely to 3× more rows. It does not isolate a globally valid appearance transform or prove that the native predictor uses these coordinates.

Adverse full-position effects remain visible: D7 pooled minus default on red is +30.44 [26.04, 35.09] px; C7 is +2.56 [1.34, 3.80]. D0 red improves modestly (−3.91 [−6.67, −1.15]) while its default readout worsens. These intervals condition on fitted probes and omit CV/fit uncertainty, encoder-seed uncertainty and multiplicity correction.

## Targets and rank are distinct

S7 red observed block-displacement RMSE improves from 17.74 to 10.59 mixed / 10.28 pooled px. Angular displacement does not show a useful corresponding gain: coordinate RMSE is 0.17964 / 0.17957 / 0.18015 radians, close to the constant predictor (normalized MSE 0.987 / 0.986 / 0.992).

S7 observed-delta action normalized MSE (same TRAIN/default constant denominator):

|Fit|Default full / top16|Red full / top16|
|---|---:|---:|
|Default-only|0.192 / 0.393|0.472 / 0.603|
|Mixed|0.207 / 0.444|0.424 / 0.624|
|Pooled|0.188 / 0.408|0.404 / 0.608|

S7 red position full/top16 is 104.59/57.65 under default-only fitting but 42.30/55.60 under pooled fitting. Thus the rank comparison itself depends on readout training support. This is evidence against treating top variance PCs as universally sufficient, not evidence for a newly selected deployment rank. Full and top16 were specified in advance. No SNP/L analysis was added.

## Relation to previous evidence

The published S7 default-trained red position result of **80.51 px** remains intact. The new 104.59 px value uses the same 128-window cohort but a different ridge-selection procedure (three-fold grouped default-only CV, mean-loss lambda grid); it must not replace or be spliced into the old fixed-alpha P2 result. The 270-window OOD replay cohort is separate. Red-calibrated 28.53 px remains an oracle diagnostic, separate from these TRAIN-color-only fits. A dedicated regularization-sensitivity comparison with the old protocol remains useful; the magnitude of the default-only error is protocol-sensitive.

Across the four evidence levels: (1) no new distribution-distance result; (2) new accessible state/action content and transfer evidence; (3) no new action-conditioned predictor accuracy or fresh-predictor fit; (4) no new planning result. Existing S7 red planning despite poor default-trained probes, lower latent loss not implying better physical decoding, and span overlap not equaling action correspondence all remain relevant. No claim of universal pooling, low rank, or planning improvement follows.

## Reproduction and validation

Run `OPENBLAS_NUM_THREADS=2 /home/jinwoo/.venvs/adajepa/bin/python scripts/paper_b_pooled_readout.py` from the Paper B worktree. Private caches are required at the manifest paths. Runtime was about 11 seconds, CPU only. All models/colors passed exact paired index/state/action/physical-delta identity checks; no physical trajectory crossed CV folds. PCA and shared RMS are refit only on each TRAIN/default fitting fold. All regimes tune against the same held-out TRAIN/default objective; pooled-color validation is unmeasured.

`metrics.csv` includes all four evaluation colors and five targets; `hyperparameters.csv` retains every lambda CV score; `paired_contrasts.csv` retains conditional intervals; `manifest.json` records input/code/protocol hashes, folds and assignment. Private per-window errors remain outside Git. Numerical ridge agrees with independent augmented least squares, including underdetermined input; 3× default row duplication reproduces predictions. Focused S6 + readout tests: **7 passed**. No historical artifact was overwritten.
