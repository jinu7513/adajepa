> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# 03. Representation geometry does not identify useful information by itself

## Distribution shift and physical correspondence

The empirical quadratic W2 study uses identical validation windows, one TRAIN-color-fitted PCA coordinate system per model, and exact assignment between equal-size empirical distributions. It is neither a Gaussian/FID approximation nor a sum of one-dimensional Wasserstein distances. The paired RMS control instead preserves the known correspondence between the same physical states.

| Model | Full red/default state W2 | Centered W2 | Paired RMS |
|---|---:|---:|---:|
| D0 | 0.874 | 0.595 | 0.876 |
| S0 | 6.015 | 0.834 | 6.015 |
| C0 | 0.352 | 0.301 | 0.352 |
| D7 | 1.110 | 0.781 | 1.112 |
| S7 | 0.957 | 0.836 | 0.957 |
| C7 | 0.183 | 0.169 | 0.183 |

These use each model's TRAIN/default radius as normalizer. C7 is much more appearance-invariant on this sample than S7. Yet S7 retains substantial red planning performance, so small full-state distribution shift cannot be a necessary explanation of every successful model here. Conversely, a permutation of physical-state identities can give W2=0 while paired error remains large; a distribution metric alone cannot certify correct action/state correspondence.

S0's full W2 squared is 98.1% mean-shift contribution, versus 14.3% for C7. Removing color means is a diagnostic, not a zero-shot deployed correction. S0 and S7 have nearly identical centered W2 despite radically different probe/control behavior. Three-dimensional plots retain only 16.9% of S7 pooled-color state variance and 21.2% for C7; visually overlapping clouds need not establish full-dimensional invariance.

![Distribution distance across dimensions — original study](../color_wasserstein_2026-12-02/figures/color_w2_dimension.png)

## Concentration, span overlap and per-action fidelity

The action-bank study centers endpoints across the candidate actions at each physical start. This removes a start's common offset and asks where the *action-relative* responses lie. State PCs come from TRAIN/default; actual/predicted effect bases use grouped default-start fits. Red does not select the basis or rank.

| Model | State effective rank | Actual action-response capture in top16 state PCs | Actual/predicted effect-span overlap | Red H3 response cosine |
|---|---:|---:|---:|---:|
| C4 | 67.41 | .388 | .755 | .665 |
| C5 | 23.43 | .841 | .870 | .631 |
| C6 | 93.47 | .227 | .645 | .512 |
| C7 | 27.75 | .649 | .799 | .807 |
| D6 | 71.33 | .277 | .677 | .164 |
| D7 | 27.43 | .564 | .833 | .295 |
| S0 | 1.42 | .871 | .400 | −.047 |
| C0 | 13.97 | .783 | .687 | .645 |
| S7 | 14.86 | .553 | .850 | .731 |

Residual counterparts concentrate more actual response energy into leading state PCs across the three same-loss pairs. But C4→C5 and D6→D7 also worsen response error and fixed-bank decisions. S7 has higher span overlap than C7 (.850 versus .799) but lower per-action cosine (.731 versus .807). Two predictors can use the same span yet attach the wrong vector, amplitude or sign to an action.

S0 is particularly important: a small effective rank and high top16 capture coexist with weak useful prediction. Its large normalized response error also has a small denominator. Entropy effective rank is a descriptive covariance statistic with sample-rank limits, not a population intrinsic dimension or an optimization target validated by these results.

## Useful tails and distinctions between energies

C7 top16 contains 77.35% of TRAIN/default state variance but only 64.90% of realized red candidate-response energy. Its remaining directions are not automatically nuisance. Full red block-position readout is 15.33 px versus 47.01 px at top16. S7's top16 contains 94.81% of default state variance, yet full action readout remains better. State variance fraction, uncentered transition capture, counterfactual response capture and native goal-cost fraction are separate quantities.

Sources and detailed uncertainty: [W2 report](../color_wasserstein_2026-12-02/REPORT.md), [subspace mechanism report](../subspace_geometry_followup_2026-12-02/SUBSPACE_MECHANISM_REPORT.md), [head/tail report](../head_tail_tradeoff_2026-12-02/REPORT.md). None establishes a globally invertible appearance transform or causal mediation of control by rank.
