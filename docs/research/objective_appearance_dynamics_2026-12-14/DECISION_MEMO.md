# Decision for Paper B

**Retain the conditional Red result. Defer any claim that alignment mediates the C7 advantage.** On identical physical transitions, adding residual prediction with inverse and SIGReg changed Q by −0.435 in C and +1.262 in D. The C7 advantage over S7 and D7 survived all three training seeds. The full interaction still needs independent training repeats.

## Evidence against simple explanations

**H1, state alignment — contradicted as a sufficient account.** Both C pairs improved state alignment and Red Q. D4→D5 also reduced the state gap by 0.174 but worsened Q by 0.435. The fraction explained by alignment remains unknown.

**H2, transition consistency — contradicted as a general ranking rule.** Every primary pair reduced observed discrepancy. Only C pairs improved Q. In seeds 1 and 2, S7 had larger observed discrepancy than D7 and much lower Q. Transition alignment could still help C7. A constant appearance offset cancels in observed same-color differences, yet the predictor may respond to that offset. The replay alone cannot demonstrate use of actions.

**H3, predictor compatibility — supported as a contributor, inconclusive as the primary cause.** On fixed S7 and C7 encoders, fresh residual predictors lowered Red Q while decoded Red block RMSE increased. Original C7 also differs substantially in geometry. Its advantage cannot be assigned to the predictor alone. Direct and residual forms share the expressive squared-error optimum with the same inputs and sufficient capacity. Training dynamics, gradients and joint adaptation can differ.

## One discriminating next experiment

Use the existing frozen C7 matched-study checkpoint and cached histories for a paired inference intervention. Keep the Direct and Residual predictors, controls, proprio and target transition fixed. For each Red history, subtract its paired Default-to-Red origin offset from every visual history slot. Restore the offset on the predicted endpoint. The operation preserves all observed history deltas and the true target delta exactly. Compare Q and predicted energy before and after, resampling whole trajectories. Include the zero-offset identity check. A large Q recovery would implicate sensitivity to absolute location in feature space. A persistent gap would leave history-dependent shifts and predictor mismatch viable. This is a paired oracle diagnostic using Default counterparts, with no deployable Red calibration. It has not been run.

Joint training, shared proprio inputs, the small validation sample and a single held-out color constrain interpretation. No general novelty or planning benefit follows without another visual-shift family and independent factorial repeats.
