> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# 01. Research question, notation and experimental map

The hypothesis is about organizing required information so that an action-conditioned predictor can use it. It is **not** that low dimension is inherently good, that every coordinate should have larger variance, or that the leading variance PCs contain all useful physical content. A model can change its appearance-dependent coordinates without losing every useful relation, and a marginally invariant distribution can still map individual states or actions incorrectly.

## Four levels of evidence

| Level | Measurements in this project | What they do not establish |
|---|---|---|
| Representation distribution | State covariance spectrum, effective rank, empirical W2, color offsets, paired-state distances | Presence of a particular physical variable, correct action correspondence, successful control |
| Task/action-relevant information | Frozen linear state/action probes, observed-displacement probes, red calibration, TRAIN-color pooled readouts | Native predictor use of the decoded information, a globally invertible appearance transform |
| Predictor compatibility | Correct/shuffled-action error, counterfactual response fidelity, frozen-encoder predictor fitting, error decomposition | Closed-loop success, universality across predictor architectures or encoder training seeds |
| Planning utility | Fixed-bank ranking/regret and actual CEM/GD deployment, reported separately | A unique causal visual mechanism, compute-matched planner superiority |

## Model definitions

D uses default appearance during joint training. S randomly uses default/blue/green but keeps input and target color equal within a window. C uses different TRAIN colors for source and target. Red is held out. Rendering TRAIN colors for a diagnostic of a D encoder does not mean those colors trained that encoder.

The component index is a bit mask: residual prediction=1, inverse-action learning=2, SIGReg=4. Thus 0 has none; 1 residual only; 2 inverse only; 3 residual+inverse; 4 SIGReg only; 5 residual+SIGReg; 6 inverse+SIGReg; 7 all three. D0 is the baseline. D7→S7 primarily tests training appearance diversity within the full recipe; S7→C7 adds cross-color pairing. C6→C7 changes the joint-training residual configuration; the controlled frozen-encoder study later separates the fresh predictor choice from the encoder identity.

PushT primary checkpoints use training seed0 and epoch5 with pretrained initialization. Medium uses scratch training, seed0, epoch20. Physical units, latent scales, datasets and control protocols differ between environments. A raw RMSE or W2 number should not be placed on one cross-environment performance scale.

## Cohorts that must remain separate

| Study | Fitting/calibration data | Evaluation unit |
|---|---|---|
| Original P2 physical/action probes | 256 TRAIN/default windows | 128 validation windows in 21 trajectories |
| S7 five-condition replay study | Original fixed TRAIN probe/PCA choices | 270 windows / 15 trajectories per condition |
| Red oracle/alignment | 14 red calibration trajectories per outer fold | Seven disjoint held-out trajectories per fold; 21 total |
| TRAIN-color readout comparison | 256 default, 256 mixed, or 768 pooled rows from 256 physical windows | Same 128-window / 21-trajectory validation cohort; different ridge procedure from original P2 |
| Original-predictor action bank | TRAIN state PCA or grouped default-start effect bases | 15 independent starts ×32 action candidates; H3 decision pool excludes exact-goal candidate |
| Frozen C6/C7 predictors | 8192 TRAIN windows; final update10000 | 1024 windows / 21 validation trajectories; three predictor initialization repeats |
| PushT deployment | Frozen epoch5 plus specified online adaptation | 50 paired evaluation tasks per cell |
| Medium epoch sidecar | No fitting; fixed 256 TRAIN windows | Repeated descriptive measurements of the same cohort |
| Medium red diagnostic | No new fitting; fixed final epoch20 | 256 distinct validation episodes, one window each, paired default/red |

Fifty tasks are not fifty training seeds. Three fresh-predictor initializations are not three encoder-training replications. Bootstrap intervals condition on the fitted representation and often on fitted probes/bases; they do not include all model selection or training uncertainty. Details and original protocol hashes are retained in the [source catalog](../paper_b_review_2026-12-03/SOURCE_CATALOG.md).

## Updated sampling units and experiment meanings

The default/red deployment extension is4 models ×2 conditions ×5 evaluation seeds =40 cells,50 tasks each. This is2,000 runs, including400 reused seed100 runs. Five seeds sample230 distinct segment indices from217 source episodes per model/condition, so250 evaluations are not250 independent trajectories. Native evaluation seeds change task selection/order and simulation/planner RNG; encoder training seed remains0.

The separately registered SNP1/SNP5/L extension is4×3×5=60 cells,12 reused and48 new. Its fixed corruption_seed is20261126; it is not a sweep of independent corruption parameters. Candidate-bank H1 experiments use15 starts×32 actions and a5-control endpoint. Their goal is a15-control continuation. Those candidates, goals and units differ from the deployed CEM loop.

Notation: z is encoded observed visual state; predicted z is a world-model output. Temporal delta is z(t+1)-z(t). Action-relative response is z(F(s,a))-z(F(s,a0)) at the SAME history/start. Physical anchor x0 is the future endpoint under reference action a0, not the current state. Reference a0 is the recorded candidate, not necessarily no action. A readout maps a visual latent to physical coordinates; it is not the native world-model predictor.

Across models, latent axes and scales are independently learned. Compare encoder-local fidelity and explicitly normalized distances, not subtraction of D7 coordinates from S7 coordinates. Within L, candidate branches share state/history; across T and L, replayed physical states and goals can differ.
