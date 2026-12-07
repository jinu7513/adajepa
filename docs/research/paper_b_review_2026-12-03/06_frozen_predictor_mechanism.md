> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# 06. Frozen encoders: why lower loss can worsen decoded physics

All12 fits are complete: C6/C7 visual encoder × Direct/Residual fresh predictor × initialization0/1/2, with10000 updates per fit. The visual encoders are frozen seed0/epoch5 models. Action/proprio encoders use the same frozen reference; within each seed, initialization, physical batches and cross-color schedules are matched. These are three **predictor initialization repeats**, not three encoder-training seeds.

Training uses8192 windows. Validation uses1024 windows from21 trajectories; the reported endpoint is the last of three teacher-forced one-step slots. H1 is five physical controls, not a three-step open-loop rollout. The original TRAIN/default endpoint ridge decoder is held fixed within each encoder. CPU replay reconstructed missing predictions in39.7 seconds and matched the original CUDA/bf16 metrics within0.213% relative discrepancy; original published values remain intact.

![Paired red fresh-predictor results](figures/04_frozen_contradiction.png)

Across all six paired red comparisons, Residual decreases visual latent error **and** the discrepancy after applying the physical readout weights. Yet decoded physical RMSE increases. The red mean per-fit RMSE is C6 Direct21.00±1.01 versus Residual27.62±.47 px, and C7 Direct11.93±.33 versus Residual14.21±.14 px. These SDs measure initialization spread only. Default behaves differently: C7 Residual improves all three measures; C6 Residual worsens aggregate latent/physical error while reducing weighted discrepancy.

## Exact error decomposition

Let `e = predicted_latent − actual_latent`, let the fixed affine decoder be `r(z)=Wz+b`, and let `d=r(actual_latent)−true_XY`. Then decoded prediction error is `We+d`, so

`physical MSE = actual-endpoint decoder MSE + readout-weighted predictor MSE + 2 mean <We,d>`.

The cross term is signed. The decoder error on actual endpoints is a reference, **not a strict lower bound** on error after decoding predictions. A biased prediction can accidentally cancel a biased decoder.

| Red mean across predictor initializations | Decoder reference | Weighted predictor error | Cross term | Physical MSE |
|---|---:|---:|---:|---:|
| C6 Direct | 635.41 | 519.19 | −713.01 | 441.59 |
| C6 Residual | 635.41 | 267.70 | −140.22 | 762.90 |
| C7 Direct | 189.67 | 144.45 | −191.81 | 142.31 |
| C7 Residual | 189.67 | 63.18 | −50.96 | 201.88 |

All terms are px². For C6, weighted discrepancy falls251.49 but the cross term rises572.80, yielding +321.31 physical MSE. For C7, −81.28+140.85=+59.57. Means of squared-error terms add exactly; the mean of RMSEs is not the square root of mean MSE.

![Signed decomposition — original detailed figure](../paper_b_frozen_predictor_mechanism_2026-12-02/figures/cross_term_decomposition.png)

## What this changes scientifically

The earlier conjecture that lower latent loss worsens physical readout by *increasing error in decoder-sensitive directions* is contradicted for this tested decoder. A rank≤2 SVD of W exactly reconstructs the weighted discrepancy and does not reveal a hidden total increase. Direct has more favorable cancellation with decoder transfer error. This is an algebraic explanation of measured outputs, not evidence that the predictor intentionally learned cancellation or that Direct represents better physical dynamics.

A separate red-oracle readout reverses the decoded ranking again. It is a diagnostic sensitivity analysis, not a deployed red adaptation method or zero-shot result. The task-sensitive decoder spans only a tiny set of possible task directions. Other physical targets, an independently generalizing readout and actual counterfactual endpoint decisions remain valuable tests.

The original-joint action/planning bridge is separate. Fresh-predictor bank rankings, closed-loop success and causal links between weighted error and decision quality are missing. Shuffled-action sensitivity alone does not fill that gap. C7's frozen encoder supports a competent new Direct predictor, but this does not answer whether a frozen S7 encoder is equally easy for a matched fresh predictor; that study remains unlaunched pending budget approval.

All paired numbers, per-PC/head-tail decompositions, oracle results, contact/movement strata, precision parity and13 focused validation tests are documented in the [mechanism report](../paper_b_frozen_predictor_mechanism_2026-12-02/REPORT.md), [methods](../paper_b_frozen_predictor_mechanism_2026-12-02/METHODS.md), and its linked machine-readable tables.
