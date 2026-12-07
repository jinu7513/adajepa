> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# 09. Supported claims, open alternatives and next-stage choices

## Claims supported at the present scope

**Appearance invariance is not the only route to useful control.** S7 has much larger red distribution shift than C7, a poor default-trained absolute position probe, and substantial red PushT planning even with adaptation OFF. This is evidence about these models and tasks, not a theorem that invariance never matters.

**Readout transfer and information availability are distinct.** Red calibration recovers much of S7 position accuracy, and mixed TRAIN-color readouts improve it without red fitting. The oracle result is not zero-shot; the TRAIN-only result depends on target/model/regularization. Neither proves a globally invertible representation map or native predictor use.

**State variance and span overlap are incomplete explanatory metrics.** Full action readouts beat top16 for S7 in five conditions; C7 needs tails for physical readout; adverse residual pairs improve capture while decisions worsen. S7/C7 span overlap and per-action fidelity order differently. The broader useful-structure hypothesis survives, but universal low rank/top-PC sufficiency does not.

**Latent loss is not physical utility.** The controlled frozen study shows a disagreement even with fixed encoder targets. More specifically, readout-weighted predictor discrepancy decreases while decoded error increases because decoder-error cancellation changes. That is a narrower, testable account than claiming an unidentified harmful direction.

**Generalization beyond PushT is unproven.** Medium S7 predicts TRAIN colors well but has red Q3.68, worse than copy. All completed Medium checkpoints fail that red baseline, and closed-loop results are absent. A cross-environment robust-world-model claim is premature.

## What remains compatible with the evidence

Appearance-dependent coordinates, original encoder/predictor coadaptation, finite-sample decoder regularization, proprioception, MPC feedback and native cost scaling can all contribute. Current data do not uniquely identify one mechanism. Better fixed-bank ranking can coexist with imperfect physical decoding, and better teacher-forced prediction can coexist with poor transfer. The relevant causal chain must be tested with matched physical interventions and common interfaces.

## Decision options and what each would resolve

| Possible next study | Main question | Required controls | Current authorization / status |
|---|---|---|---|
| Finish already running Medium C0/C7/S0 | Does cross-color pairing or the0/7 recipe change the new red failure? | Same final epoch, same paired validation cohort, no red epoch selection | Training already authorized and running; this review launches nothing |
| Matched Medium default/red closed-loop assessment | Does poor latent prediction imply poor control in this environment? | Same hard goals, validated rendering/feasibility, physical/proprio controls, explicit adaptation protocol | User requested red evaluation; current completed work is latent diagnosis. CEM still requires runner validation and available reservation |
| Counterfactual bank for the12 already trained fresh predictors | Do lower latent losses improve action mapping or native choices? | Common frozen action/proprio interface, true endpoints, goal exclusion, tied-score handling | Missing; no new training required, but new inference/simulator scope must be budgeted |
| Matched frozen S7/C7 fresh predictor | Is S7 intrinsically easy to predict, or only compatible with its original predictor? | Same architecture, batches, initialization pairs and same-window color schedule | Design only; compute budget approval required before launching |
| Bounded S6 control | Does same-window color training need residual in the full inverse+SIGReg setting? | Seed0, fixed epoch5, original gate retained, matched default/red CEM ON | Already authorized bounded scope; GPU-blocked, no automatic daemon |
| Additional joint training seeds | Do observed effects survive encoder-training randomness? | Repeat matched training protocols; retain negative outcomes | Not authorized automatically; predictor seeds do not substitute |
| Readout sensitivity / stronger pathway controls | How much is the interpretation driven by decoder support or proprio? | TRAIN-only selection, same row budget, separate oracle labels | Open analysis design; no red-tuned ranking recommendation |

The immediate scientific priority depends on the intended claim. For an explanation of action-conditioned prediction, a matched fresh-predictor action bank addresses the largest current gap. For a cross-environment robustness claim, Medium physical/planning consequences and the remaining trained model families matter more. For a strong comparative performance claim, independent encoder seeds are necessary. These are alternatives for the researcher to choose after reading, not an automatic experiment queue.

## Claims that should not appear in the paper yet

Do not claim that S7 beats C7, that red calibration is zero-shot, that top16 is an optimal rank, that effect-span overlap guarantees the correct action mapping, that lower latent error guarantees better planning, or that red Medium planning has been evaluated. Do not call three predictor initialization runs three independently learned encoders. Do not present probe fitting, bank rescoring, one-step predictor intervention and closed-loop deployment as interchangeable tests.

A defensible current framing is: **useful control under appearance change depends on how task-relevant information is organized and used, and simple invariance, rank and latent-loss summaries do not fully characterize that relationship.** The strongest new mechanistic result is decoder-error cancellation in the controlled frozen-predictor comparison; the strongest new boundary is the Medium held-out red prediction failure.
