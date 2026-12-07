> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# 04. Physical/action readouts and appearance-dependent transfer

A probe tests whether a specified fitted decoder can recover a target. Failure of a default-trained decoder on red need not mean that the representation contains no physical information. Equally, fitting a successful diagnostic decoder does not prove that the native predictor or planner uses that information.

## Original S7 mismatch and the red diagnostic oracle

The original 256-TRAIN/128-validation-window probe gives S7 block XY RMSE 10.68 px on default and 80.51 px on red; C7 gives 9.43 and 15.33 px. Those values are preserved. The red calibration study fits on 14 trajectories and tests on seven disjoint trajectories per outer fold, spanning all 21 validation trajectories.

| Readout protocol | S7 RMSE px | C7 RMSE px |
|---|---:|---:|
| Original TRAIN/default → red | 80.51 | 15.33 |
| Matched-size calibration/default → default | 22.44 | 29.08 |
| Matched-size calibration/default → red | 81.58 | 33.56 |
| Calibration/red → red | 28.53 | 34.86 |
| Original decoder + red→default translation | 85.08 | 14.17 |
| Original decoder + orthogonal map and translation | 35.19 | 28.71 |
| Original decoder + regularized affine map | 26.58 | 26.23 |

Red fitting is an **oracle diagnostic**, not zero-shot robustness. For S7, translation alone fails while richer fitted maps help, consistent with a coordinate-transfer problem beyond a mean offset. The 384D maps are underidentified outside their calibration span (cross-covariance rank78–84); they do not identify a global transform. C7 is harmed by richer alignment, so calibration is not a universally useful correction. Different training sample sizes require the matched controls above.

## S7 top16 versus full across five conditions

The later replay study keeps the original TRAIN PCA/readout choices but uses 270 windows from 15 trajectories per condition. It is a separate cohort, so its absolute numbers must not replace the original 128-window results. Default/red/SNP share physical states; real L has its own changed geometry/dynamics.

![S7 state and action probes](../paper_b_review_2026-12-03/figures/02_s7_readouts.png)

| Condition | Position top16 / full (px) | Observed-action NMSE top16 / full |
|---|---:|---:|
| Default | 26.27 / 10.33 | .425 / .238 |
| Red | 60.43 / 75.83 | .661 / .379 |
| SNP1 | 27.10 / 16.27 | .446 / .270 |
| SNP5 | 29.50 / 19.95 | .453 / .306 |
| Real L | 58.29 / 29.88 | .449 / .255 |

Top16 helps the red position readout but harms default/SNP/L position readout. **Full features help action readout in all five conditions.** Action is decoded from observed latent differences, not a predicted latent that was explicitly given the action. These are linear probes, distinct from the trained inverse head.

Red rank curves are nonmonotonic. Their empirical best rank is not a validated hyperparameter: red must not choose deployment rank. Rotation is another caution: removing axes can greatly reduce a bad transfer error while still barely beating, or failing to beat, a constant baseline. Lower projected latent error does not imply lower physical error. No top16 closed-loop deployment was performed by this study.

## TRAIN-color-only fitting: a separate test without red calibration

Default fitting uses 256 default rows; mixed fitting uses one balanced TRAIN color per physical window with the same 256 rows; pooled fitting uses three views of those same 256 windows (768 rows). Mean-loss ridge and repeated-default controls rule out the mechanical penalty change from tripling rows. Grouped TRAIN/default CV selects ridge regularization; red never enters fitting or selection.

![TRAIN-color readout regimes](../paper_b_review_2026-12-03/figures/03_pooled_readout.png)

Full red block-position RMSE, default / mixed / pooled fitting: D0 43.08/40.00/39.16; D7 38.14/70.16/68.59; S7 104.59/50.52/42.30; C7 15.79/16.14/18.35 px. S7 improves even at equal row count, while D7 and C7 can worsen. S7 observed displacement improves 17.74→10.59/10.28 px; angular displacement remains near a constant predictor. Thus the improvement is neither universal across models nor across targets.

For S7, full versus top16 red position changes from 104.59/57.65 under default-only fitting to 42.30/55.60 under pooled fitting. The apparent best rank depends on decoder training support. The new default-only 104.59 differs from the old 80.51 because the ridge-selection procedure changed; both are valid under their own protocol and must remain separately labeled.

Sources: [red calibration](../predictor_friendliness_2026-12-02/S7_C7_PREDICTOR_FRIENDLINESS.md), [five-condition report and intervals](../s7_top_axes_ood_2026-12-02/REPORT.md), [TRAIN-color report](../paper_b_predictor_compatible/pooled_readout/REPORT.md). Probe uncertainty is conditional; pooled-color validation objectives and regularization-sensitivity comparisons remain open.

## Endpoint readout used by the newer physical candidate studies

The later action-bank readout is a full384D **linear ridge map**, with intercept, to six outputs: agent x/y,block x/y,sin(theta),cos(theta). It is not an MLP. Atan2 converts the last two outputs into angle. It uses a fixed ridgealpha1 and common TRAIN/default feature RMS, rather than the earlier mean-loss CV protocol. Default256 and mixed256 share physical training states; mixed assigns86 default,85 blue,85 green images, one per state. Those fixed-budget comparisons isolate image support more cleanly than adding three times the rows.

These choices explain why absolute error numbers differ between reports. Neither80.51,104.59 nor41.54 is a replacement for the others: they respectively refer to an original state probe, a different regularization-selection protocol, and a candidate action-response readout. Always identify target, decoder fit, cohort and whether the latent is observed or predicted.

## December6 rank-origin analysis

[Three new chapters and figures](../rank_origins_2026-12-06/README.md) analyze113 Medium epoch caches, local/pooled fixed-history PushT action covariance, paired appearance components and matched physical probes. Medium C7 rank increases7.99→23.08 while prediction improves; its0/7 contrast is objective-confounded. PushT C6→C7 color-averaged rank falls93.51→27.76 while red block readout/action fidelity improve. D6→D7 is an adverse red contrast. This does not support universal low-rank causality or pure color-nuisance removal. No new training, inference or deployment was run.
