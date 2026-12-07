> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# Research synthesis as of December 5, 2026

## The question has become more precise

The project began by asking whether appearance-robust world models need invariant or low-dimensional representations. The accumulated evidence motivates a more precise question:

**When does accurate action-conditioned prediction in latent space translate into reliable goal-conditioned decisions under appearance shifts?**

The working hypothesis is about the organization and usability of task/action-relevant information. It is not a claim that smaller dimension is better, that larger variance fixes prediction, or that top-variance PCs are the useful physical axes. We currently have a diagnostic account of several disagreements, not a proven representation design rule or a new superior learning method.

## The empirical chain

1. **Closed-loop robustness:** D7 is effective on default/noise/L but weak on red. S7 and C7 preserve substantially better red success. The completed five-evaluation-seed means are D0/D7/S7/C7 =4.4/12.0/66.8/74.8% on red. This is one trained model per configuration. S7 is neither universally best nor stable across all task sets.
2. **Distribution geometry:** C7 has much smaller matched-state color shift than S7. S7 nonetheless supports useful red planning. Therefore near-invariant visual coordinates are not the sole empirical route to useful control in this system.
3. **Information accessibility:** A default-trained physical readout fails badly on S7 red, but red-calibrated and TRAIN-color-supported readouts recover substantial position information. Failed transfer of one probe is not proof of absent information. Red calibration remains an oracle.
4. **Action-conditioned compatibility:** At fixed history/state/proprioception, S7 red predicts action-relative visual responses: cosine0.831, amplitude0.729, NSE0.345. Correct action correspondence also beats shuffling. This directly weakens an action-independent-history-only account of the measured candidate responses.
5. **Physical decisions remain harder:** Improved decoded block-response RMSE need not improve candidate ranking. Absolute future anchor, response, goal geometry, agent/angle weighting and decoder error interact. Oracle repairs diagnose these interactions, but do not deploy a correction.
6. **Boundary cases matter:** L changes the S7 anchor-versus-response pattern; no-contact neutralization does not consistently improve ranking; Medium red latent prediction is worse than copy-current for all three evaluated models. These are central constraints on the story, not peripheral exceptions.

## What changed after the December2/3 synthesis

The latest work adds four-color and shape/noise PCA with full-space distances, temporal delta comparisons, fixed-history counterfactual action correspondence, agent/block physical response decomposition, anchor/response factorials with H3 checks, and SNP5/real-L extensions. It also verifies all40 default/red deployment cells across five seeds and registers the separate60-cell SNP/L extension. Medium S0 training has completed; C0/C7 are still running at capture. S6 remains unexecuted.

A stronger statement is now justified about action-specific latent responses. A stronger general statement about accurate block dynamics or deployment causality is **not** yet justified. The report deliberately keeps those conclusions apart.

## Main result and main uncertainty

The strongest conceptual result is that **representation shift, accessible physical information, correct action response, and good decisions can separate**. The strongest controlled algebraic mechanism is decoder-error cancellation in frozen C6/C7 fresh predictors. The strongest new action evidence is fixed-history correspondence in the original joint predictors. The most immediate missing bridge is whether correctly predicted action effects preserve task-relevant goal-cost differences under a readout/planning interface that generalizes.

Do not summarize the project as “S7 is good,” “Residual is bad,” “C7 is invariant,” or “anchor fixes everything.” Each hides a counterexample. A useful next phase should identify a failure mechanism with a diagnostic whose contrary outcome would change the conclusion.

## Suggested reading order

For research direction, read chapters01,02,06,08,09,13. For the full evidence, read sequentially. Chapters03–05 explain the representation/readout background; chapter10 isolates the fresh-predictor study; chapter11 defines the Medium boundary. Chapter12 records operational status and uncertainty units. All new deployment progress is timestamped rather than silently incorporated into completed averages.
