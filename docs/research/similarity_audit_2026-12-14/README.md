# How coordinate changes affect PushT prediction and action response

**A small Default–Red gap was unnecessary for low Red prediction error in S7.** Across three joint S7 seeds, similarity alignment reduced the mean state gap from 0.999 to 0.310 TRAIN radii. Mean Red Q moved from 0.192 to 0.199. Frozen Residual predictors changed their endpoint predictions less under controlled perturbations, but Direct had lower baseline action-response error on both frozen encoders.

[Protocol, definitions and commands](PROTOCOL.md) · [Results by seed](per_seed.csv) · [All estimates with intervals](summary.csv) · [Validation](validation.json)

## 1. Actual appearance correction

Oracle fits use paired Red and Default origin features on four of five trajectory folds. Each prediction uses a map fitted without that episode. The same fitted map transforms all three visual history slots. Actions and proprioception remain fixed. Apply the exact inverse to the forecast and score against the unmodified Red endpoint. Lower Q is better and one is copy-current parity. Translation aligns fold centroids. Scale and proper rotation alone preserve the Red calibration center.

|Joint seed 0|Original Q|Translation|Scale|Rotation|Translation + scale|Translation + rotation|Similarity|
|---|---:|---:|---:|---:|---:|---:|---:|
|D7|4.208|2.055|2.223|4.454|1.375|1.904|1.258|
|S7|.186|.497|.185|.383|.500|.221|.219|
|C7|.0658|.0658|.0658|.0849|.0657|.0822|.0822|
|C5|.256|.167|.252|.298|.167|.194|.193|

![Matched state distance and two prediction scores](joint.png)

For D7 the fitted expansion was 1.43–1.49 across folds. Scale and translation each helped, yet similarity still scored worse than persistence. S7 scale was 0.979–0.989. C7 and C5 scales were within 1.2% of unity. In C5 translation alone helped more than similarity despite the latter's greater flexibility. [All nine joint cells and null-space control](oracle.csv).

|Joint seeds 0, 1, 2|Gap before → after|Q before → after|ΔQ [95% interval]|Action NSE before → after|
|---|---:|---:|---:|---:|
|D7|1.100 → .780|3.332 → 1.204|−2.128 [−2.539, −1.747]|1.960 → 1.103|
|S7|.999 → .310|.192 → .199|+.008 [−.010, .026]|.365 → .380|
|C7|.176 → .199|.067 → .082|+.015 [.009, .021]|.314 → .325|

S7 similarity changed Q by +.0328, −.0070 and −.0029. A claim of consistent deterioration would overstate the evidence. The within-start action NSE changes for S7 and C7 also have intervals spanning zero. D7 action NSE improved by −.857 [−1.015, −.709] but stayed above one on all three seeds. Intervals resample episodes or physical starts conditional on the observed models and fixed fitted maps.

**Train-only transfer.** A pooled Blue/Green→Default similarity fit used only TRAIN origins. Red Q after transfer averaged 1.554 for D7, .254 for S7 and .067 for C7. In D7 the gap increased to 1.601 while Q improved. In S7 the gap fell to .514 while Q worsened. This challenges a monotonic relationship between state alignment and prediction. [Transfer results](train_only.csv).

## 2. Same frozen representations, matched fresh predictors

Means over three paired predictor initializations per architecture. Each encoder has its own common fit, shared across predictors. These windows and predictors differ from the joint study.

|Encoder and predictor|Original Q|Translation|Scale|Rotation|Similarity|Action NSE original → similarity|
|---|---:|---:|---:|---:|---:|---:|
|S7 Direct|.713|1.111|.720|1.072|.394|.442 → .464|
|S7 Residual|.213|.418|.208|.330|.232|.479 → .498|
|C7 Direct|.149|.135|.149|.180|.163|.414 → .420|
|C7 Residual|.098|.095|.098|.108|.104|.474 → .475|

- Frozen S7 Direct improved only when rotation was combined with recentering among the main oracle maps. Translation plus rotation already reached .392. Adding scale gave .394. The effect cannot be assigned to scale or rotation alone. S7 Residual's Q increased by .019. The paired difference in correction effects, Residual minus Direct, was +.338 [.288, .392]. S7 Direct action NSE changed by +.021 [−.013, .053], so the large Q gain did not demonstrate more accurate action effects.
- Frozen C7 Direct improved modestly under translation. The architecture difference in similarity correction effects was −.008 [−.022, .004]. There is no clear difference in Q benefit for that correction.
- The normalized equivariance error under similarity was .11881 vs .02082 on S7 and .01328 vs .00365 on C7, Direct then Residual. The inverse-mapped prediction changes divided by observed motion energy were .697 vs .122 and .070 vs .019. Residual was less sensitive. Baseline action NSE was **higher** for Residual by .037 [.010, .066] on S7 and .060 [.034, .088] on C7. The metrics measure distinct properties. [Paired architecture contrasts](architecture.csv).

## 3. Synthetic controls

![Frozen scale curves](scaling.png)

Mean squared change of inverse-mapped forecasts divided by actual Red transition energy. Each cell shows Direct → Residual. Shift and rotation use 0.2 TRAIN radii of RMS movement in TRAIN. Values are dimensionless.

|Frozen encoder|Translation|Scale 0.8|Scale 1.2|Rotation|
|---|---:|---:|---:|---:|
|S7|.210 → .006|.461 → .080|.198 → .033|.241 → .030|
|C7|.205 → .007|.370 → .082|.163 → .039|.199 → .042|

At scale 0.8 the paired change in sensitivity was −.381 [−.446, −.326] for S7 and −.288 [−.343, −.243] for C7. Scale contraction disturbed centered action responses more than equal-strength translation. For S7 Direct, normalized centered response change was .165 under contraction versus .006 under translation. A small endpoint change also need not imply a small action error. S7 Residual Q was nearly unchanged at 0.8 (.213 → .210), while action NSE increased from .479 to .538. [All synthetic settings](synthetic.csv).

## Decision

The paired predictors support lower coordinate sensitivity for Residual under these controlled changes. The observed Red scale mismatch was tiny in S7 and C7, so the synthetic effects cannot establish scaling as the source of their architecture gap. The study does not isolate the identity skip from optimization, and three fresh initializations on one frozen encoder per regime do not establish a population-level architecture × training-regime interaction. No planning success is inferred.

**Defer general affine fitting.** The primary joint fold has 216 calibration points in 384 dimensions. Even the unconstrained completion of a proper rotation shifts C6 seed-0 similarity Q from .683 to .799. In S7 seed 0 the two completions yield .219 and .220, so the main S7 result survives this check. A full affine inverse would introduce additional unidentified directions. A useful next test is a held-out, well-conditioned subspace intervention with rank fixed on TRAIN data and identity on its orthogonal complement. No such fit was run.

## Checks and files

All 27 predictor checkpoints passed baseline checks. The original joint residual and direct modes were preserved. Frozen BF16 replay was checked against stored Q before FP32 scoring. A D7 action reference initially differed by .000382 in NSE. Re-encoding the same bank with historical cuDNN TF32 reproduced its saved endpoint features to numerical precision across D7, S7, C7, C5 and C6. This analysis retains FP32 and records the reference discrepancy. See [precision audit](precision.csv), [model inputs](prepared.json), [folds and baseline references](validation.json) and [cluster sums](episodes.csv.gz). No weights, training jobs or published reports were changed.

### Interaction check

[Matched difference of architecture contrasts](interaction.csv) computes (Residual − Direct) on S7 minus the same contrast on C7. Validation pairs, actions and physical states match across encoders. At 0.8× scaling, the interaction in normalized inverse-output change was −.093 [−.110, −.078]. At 0.2-radius rotation it was −.055 [−.065, −.046]. For equal-strength translation it was −.007 [−.014, .0001]. This comparison conditions on these two frozen representations. For the oracle similarity correction the interaction in ΔQ was +.346 [.300, .396], versus −.547 [−.652, −.459] for TRAIN-only transfer. The choice of calibration data materially changes the apparent benefit.
