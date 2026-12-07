# 03 — Geometry does not identify useful information by itself

## Full384D revises the PCA3D interpretation

S7's first3 TRAIN PCs explain16.95% of variance. Its Red/default radius ratio is1.219 in that projection but only1.022 across384 dimensions. Full-dimensional paired-distance Spearman is0.896. Thus Red is not simply a uniformly enlarged S7 distribution. Coordinate reorganization and residual deformation coexist with substantial preservation of relative distances.

In trajectory-held-out oracle fits, translation+isotropic scale explains38.34% of Red variation, versus88.72% for an orthogonal+scale map. Red was used to fit these transformations: they are diagnostics, not zero-shot corrections, and the small calibration span does not identify a unique global384D transform. TRAIN-only ridge canonicalization transfers partially to Red; S7 residual variance ratio drops from0.9744 to0.1321 relative to the default target. C7 supplies a negative control: its already good identity mapping can be worsened by learned transformations.

![Full-dimensional geometry](../full384_color_geometry_2026-12-06/dispersion_shape.png)

## Physical access and leading PCs

S7's default-trained red-position readout is poor even though Red planning is substantial. Red calibration can read much of the position information, but is a diagnostic oracle. S7 top16 helps the Red position probe yet hurts default/SNP/L relative to the full representation. Full features outperform top16 for action probes in all five tested conditions. Top variance is not synonymous with useful information.

## Action correspondence, amplitude and prediction

S7 Red H1 action-relative response cosine0.831, amplitude0.729 and normalized error0.345 show fidelity on the fixed-history candidate bank beyond an action-independent response-error baseline1. Correct versus shuffled action correspondence strengthens this action-specific interpretation, conditional on that bank and model. It does not isolate block dynamics from agent motion.

H3 Red response cosine/amplitude are S7 0.731/1.045 and C7 0.807/1.027; D7 0.295/2.110. Magnitude calibration alone is insufficient: C6 has amplitude0.955 but lower cosine0.512. Effect-span overlap and correct action-to-vector correspondence remain different. These H3 values are not the H1 values and do not use the deployment cohort.

## Effective-rank mechanism

The113 cached Medium epoch snapshots do not support monotonic rank reduction as the explanation for better prediction. Medium C7 rank increases while error improves, reversing an early ordering. PushT C6→C7 state/action rank reduction persists after averaging TRAIN-color variation; it cannot be explained simply as removing appearance variation. D6→D7 contributes an adverse Red control.

The completed legacy C6/C7 fresh study further separates latent error from decoded physics. Residual lowers Red latent error but worsens default-trained decoded physical readout for both encoders across all three predictor initializations. Error-cancellation analysis explains part of that mismatch. This is not a fresh-predictor closed-loop result.

Evidence: [384D audit](../full384_color_geometry_2026-12-06/RESULTS.md), [top axes](../s7_top_axes_ood_2026-12-02/README.md), [H1 action responses](../action_relative_response_2026-12-04/RESULTS.md), [H3 magnitude/variance](../h3_magnitude_variance_2026-12-05/RESULTS.md), [rank origins](../rank_origins_2026-12-06/README.md), [legacy frozen mechanism](../paper_b_frozen_predictor_mechanism_2026-12-02/REPORT.md).
