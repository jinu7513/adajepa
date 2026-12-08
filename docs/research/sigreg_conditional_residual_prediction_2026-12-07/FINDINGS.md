# Five interpretation questions

## 1. Does residual consistently improve Default prediction with SIGReg ON?

Yes for all four observed contrasts: Q, raw endpoint MSE and target-variance-normalized error all decrease. Their paired trajectory intervals for error differences exclude zero. This is stronger than a Q-only observation, but remains conditional on these trained encoders and this physical replay distribution. The target coordinate system changes with the model.

## 2. Why do Red C and D comparisons differ?

The measured arithmetic is explicit: prediction MSE falls in all cases, but in D the copy error shrinks more proportionally. Consequently residual gains less relative to the easier persistence baseline. In C the prediction numerator shrinks more strongly than the copy denominator, improving Q and target-normalized error. The experiment does not identify the causal reason for this D/C difference: color exposure and cross-window pairing change together. No claim of coordinate invariance or physical information sufficiency follows solely from these metrics.

|Contrast|Condition|ΔQ [95% interval]|Q ratio|Prediction-MSE ratio|Copy-MSE ratio|
|---|---|---:|---:|---:|---:|
|D4→D5|default|-0.141 [-0.182, -0.109]|0.208|0.157|0.756|
|D4→D5|redBlock|0.435 [0.091, 0.759]|1.175|0.642|0.546|
|D6→D7|default|-0.155 [-0.182, -0.132]|0.146|0.110|0.754|
|D6→D7|redBlock|1.262 [0.968, 1.523]|1.429|0.749|0.525|
|C4→C5|default|-0.121 [-0.146, -0.098]|0.305|0.194|0.635|
|C4→C5|redBlock|-0.230 [-0.270, -0.194]|0.527|0.339|0.643|
|C6→C7|default|-0.192 [-0.218, -0.169]|0.138|0.071|0.512|
|C6→C7|redBlock|-0.435 [-0.496, -0.378]|0.131|0.073|0.554|


The exact multiplicative relation is Q_res/Q_dir = (P_res/P_dir)/(C_res/C_dir). The CSV includes an additive log decomposition log(Q ratio)=log(P ratio)−log(C ratio). It avoids an order-dependent assignment of percentages to numerator versus denominator. Target normalization provides an independent scale-aware diagnostic, not a universal physical accuracy metric.

## 3. Does inverse ON versus OFF change the residual effect?

Default Q ratios with inverse OFF/ON are0.208/0.146 in D and0.305/0.138 in C. On Red they are1.175/1.429 in D (larger relative deterioration with inverse ON) and0.527/0.131 in C (larger relative improvement with inverse ON). This is a conditional association. Different direct baselines and encoder geometry prevent attributing these patterns to a proven synergy mechanism. No independent-training-seed interaction test has been established.

## 4. How much is known about action-dependent changes?

Temporal endpoint fitting includes history, action and proprio inputs but cannot alone identify action use. Existing same-history32-candidate banks support a separate test for C4/C5/C6/C7/D6/D7 at H1/H3. C6→C7 improves Default/Red NSE at both horizons; C4→C5 has an adverse Red H3 case despite better temporal Q. D6→D7 improves Default fidelity but has worse Red NSE even while cosine improves. Directional alignment and amplitude/error calibration are not equivalent. D4/D5 banks are missing; no inference was launched.

## 5. Does this support “SIGReg lets residual focus on meaningful changes”?

Only a qualified hypothesis. (a) All eight SIGReg-ON models are noncollapsed by state variance/denominator checks. (b) Temporal delta prediction relative to copy improves on Default and in C on Red, with the D normalization caveats above. (c) Candidate-action correspondence has conditional improvements and explicit counterexamples. (d) Existing closed-loop success is a further, distinct outcome and can disagree. Holding SIGReg ON identifies conditional residual comparisons; it does not itself identify SIGReg's mechanism. These are original joint models, not a frozen common encoder with interchangeable predictors, and no fresh-predictor result is substituted.
