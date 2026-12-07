> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# H3 magnitude, variance and common-location error

## Main result

The additional analysis does not support a “more predicted variance is better” rule. D7 red strongly inflates response magnitude, S7/C7 are close to actual scale, and C6 is also close in scale despite lower directional fidelity and deployment success. Thus amplitude calibration is relevant but insufficient. Candidate variance cannot detect a common translation; centroid error and goal-relative effects must be measured separately.

Existing joint seed0/epoch5;9 models ×default/red ×15 starts ×32 candidates; H3=15 simulator controls. No new inference, simulator branch, training or deployment. All270 endpoint caches match the earlier manifest. Original cosine/amplitude/response-error summaries reproduce within2e-6. D0 remains the performance baseline but has no audited bank here.

## Red: direction, amplitude, variance and actual deployment

|Model|Cosine|Amplitude ratio|Variance ratio|Magnitude NSE|Direction NSE|Centroid NSE|Red success, seed100|
|---|---:|---:|---:|---:|---:|---:|---:|
|D6|0.164|1.700|3.124|1.129|2.474|4.812|10%|
|D7|0.295|2.110|4.671|1.791|2.647|6.070|4%|
|S0|-0.047|12.451|625.462|615.039|11.556|30.159|22%|
|S7|0.731|1.045|1.099|0.052|0.576|0.244|76%|
|C0|0.645|1.174|1.407|0.168|0.723|0.630|46%|
|C4|0.665|0.939|0.892|0.060|0.609|0.292|40%|
|C5|0.631|1.124|1.313|0.153|0.725|0.731|58%|
|C6|0.512|0.955|0.921|0.048|0.877|0.602|36%|
|C7|0.807|1.027|1.060|0.041|0.415|0.129|84%|

Values average15 starts equally. Amplitude/variance ratios have ideal1; error terms ideal0. Because mean(ratio²) is not mean(ratio)², the two aggregate columns are not exact squares. S0 is a severe small-denominator case: its true action-response energy is tiny, so averages of per-start normalized ratios are very large. Its mean actual/predicted response RMS0.252/0.658 must not be used to reconstruct the mean ratio12.451. Raw per-start values and TRAIN-radius-normalized diagnostics are retained.

![Response error components](response_error_components.png)

## What each new measurement means

At one fixed start let p_i/y_i be predicted/actual visual endpoints, mu_p/mu_y their candidate means, a_i=p_i−mu_p, b_i=y_i−mu_y, and c=mu_p−mu_y. Full384D visual coordinates are unscaled from native cost weighting.

**Magnitude:** RMS(a)/RMS(b), where RMS is sqrt(mean squared vector norm). This is not per-coordinate pixel error. Per-action magnitude error is mean(||a_i||−||b_i||)² / mean||b_i||². Unlike a single global ratio it detects mismatched magnitudes across action IDs.

**Candidate variance:** V_p=mean||a_i||² and V_y=mean||b_i||² are covariance traces, using the population divisor32. V_p/V_y equals amplitude_ratio² at each start. These are the same aggregate scale information, not independent confirmations. Additional covariance-shape mismatch and response effective rank are exported, but distribution matching still does not establish action correspondence.

**Common-location error:** ||mu_p−mu_y||² / V_y. A common shift leaves candidate variance and response cosine unchanged. We also report centroid error divided by TRAIN/default state radius, so conclusions are not based solely on a possibly small response denominator. This is a visual centroid, not the physical reference-action anchor x0 used in previous oracle experiments.

**Exact response decomposition:**

`response NSE = magnitude NSE + direction NSE`

`direction NSE = 2 mean(||a_i||||b_i|| − a_i·b_i) / V_y`.

This direction term weights angular errors by both response magnitudes; it is not simply1 minus mean cosine. It remains defined for zero response norms.

**Exact endpoint decomposition:**

`endpoint NSE = centroid NSE + response NSE`.

The common-bias cross term vanishes because candidate-centered response errors have zero mean. This identity differs from physical-readout error cancellation, where the readout/predictor cross term need not vanish.

## Concrete contrasts that make the hypothesis less tautological

- **D7:** red cosine0.295, mean amplitude2.110 and variance4.671 show both wrong directions and inflated spread. Low success cannot be summarized as failure to produce enough latent variation.
- **S7/C7:** red scale is approximately correct (1.045/1.027). For S7, magnitude NSE0.052 versus direction NSE0.576 sums to response NSE0.628. About92% of this particular normalized response discrepancy is in the directional term. This is not92% of deployment failure or a prescription to optimize cosine.
- **C6:** amplitude0.955 and variance0.921 look well calibrated, but cosine0.512 and red success36% are lower than S7/C7. Matching global magnitude is insufficient.
- **C4/C5:** C4 has a more accurate global scale and a higher cosine than C5, yet red success40% versus58%. Even combining these summaries does not perfectly order planners.
- **Distribution versus correspondence:** permuting predicted endpoints across actions preserves their mean, variance and covariance exactly but can destroy per-action accuracy. Candidate variance alone cannot resolve the action-mapping question.

## Success associations and their limits

|Metric|Red Spearman,9 models|Leave-one-model-out range|
|---|---:|---|
|cosine|0.867|[0.810, 0.881]|
|amplitude_abs_error|-0.800|[-0.857, -0.714]|
|paired_magnitude_nse|-0.733|[-0.857, -0.619]|
|direction_nse|-0.883|[-0.905, -0.833]|
|centroid_nse|-0.800|[-0.857, -0.714]|
|predicted_candidate_variance_over_train|-0.050|[-0.262, 0.357]|
|actual_candidate_variance_over_train|0.650|[0.548, 0.857]|
|goal_centered_cost_nrmse|-0.800|[-0.857, -0.714]|

Predicted candidate variance normalized by each model’s TRAIN state variance has Spearman−0.050 with success. By contrast, deviation from correct response scale and paired response errors associate with success. This argues against blindly increasing predictor output spread on this bank. True response variance has a positive association(+0.650), but can mix encoder responsiveness, normalization and collapsed responses; it does not establish a variance-maximization objective.

The leave-one-model-out ranges are sensitivity checks, not confidence intervals. The nine models share data and initialization, and model families confound observational associations. Geometry and deployment use different tasks; the comparison is model-level. Metrics are correlated and examined exploratorily, with no multiplicity correction or causal attribution. No red hyperparameter is chosen. Default correlations are supplied alongside red, and failed/weak associations are retained.

![Scale and mean-position diagnostics versus success](magnitude_bias_success.png)

## Goal-relative consequences of common bias

The actual encoded goal g is fixed across candidates. With e_i=a_i−b_i, the centered error in squared visual goal cost decomposes exactly into:

- Anchor/centroid contribution:2 c·b_i.
- Response contribution:2(mu_y−g)·e_i + ||a_i||²−||b_i||², centered across candidates.
- Interaction:2 c·e_i.

The magnitude of c alone is not enough: its projection onto candidate differences controls ranking sensitivity. The report exports each term’s RMS divided by the actual visual-cost standard deviation. These RMS values do not add; the signed per-candidate terms do. This is encoded-goal visual cost, not physical goal cost, native full visual+proprio scoring, or closed-loop success. H3 candidate0 is the exact goal-generating branch; all32 candidates contribute to these distribution/error metrics, with no new ranking-success claim.

S7 red centroid NSE0.244 and C7 0.129 show residual common-location error even when scale is correct. This does not contradict the earlier physical-anchor result: a learned readout can magnify or rotate visual bias, and goal geometry matters. Candidate covariance alone cannot diagnose or remove that bias.

## More useful next hypothesis

Instead of “good predictions are good,” ask whether **calibrated action-specific responses plus correct goal-relative placement** explain decisions beyond appearance distribution alignment or variance. These are separable failure modes: pure gain error, common shift, and action permutation have different signatures. A next controlled test should preserve one while changing another, use matched goals/starts, and measure physical/native ranking or deployment rather than treating an error reduction as success. No such new intervention is run here.

Independent joint-training seeds can test whether these associations survive training variability. Gain interventions would need TRAIN/default calibration and held-out evaluation; red-fitted gain/centroid repairs would be oracle diagnostics. Uniform scaling also interacts with visual/proprio weighting and should not be confused with a learned dynamics improvement.

## Files and validation

summary.csv includes mean and10000-start-bootstrap intervals for all metrics; per_start.csv preserves underlying values. deployment_joined.csv and correlations.csv include both colors and all measured metrics. manifest.json pins270 cache hashes and source tables. Four synthetic checks demonstrate perfect prediction, common-translation invisibility to variance, pure gain error, and permutation-preserved covariance with wrong actions. All270 response/endpoint/goal-cost decomposition identities passed. No private endpoint arrays are published.

## Default reference and variance magnitudes

The following table retains default results and the actual/predicted candidate variance in both conditions. Variances are divided by each encoder’s TRAIN/default state variance (256 states), not by its response variance. They are dimensionless; they are not directly comparable physical displacement units. Effective ranks and all confidence intervals are in summary.csv.

|Model|Condition|Amplitude ratio|Actual variance / TRAIN|Predicted variance / TRAIN|Cosine|Success, seed100|
|---|---|---:|---:|---:|---:|---:|
|D6|default|0.920|0.428|0.358|0.720|70%|
|D6|redBlock|1.700|0.177|0.430|0.164|10%|
|D7|default|1.045|0.416|0.447|0.830|90%|
|D7|redBlock|2.110|0.132|0.520|0.295|4%|
|S0|default|1.345|0.719|0.346|-0.036|18%|
|S0|redBlock|12.451|0.004|0.023|-0.047|22%|
|S7|default|1.056|0.349|0.380|0.848|94%|
|S7|redBlock|1.045|0.404|0.433|0.731|76%|
|C0|default|0.955|0.258|0.233|0.790|70%|
|C0|redBlock|1.174|0.203|0.266|0.645|46%|
|C4|default|0.904|0.406|0.330|0.768|50%|
|C4|redBlock|0.939|0.379|0.331|0.665|40%|
|C5|default|0.991|0.367|0.358|0.899|64%|
|C5|redBlock|1.124|0.351|0.420|0.631|58%|
|C6|default|0.885|0.484|0.378|0.667|70%|
|C6|redBlock|0.955|0.437|0.399|0.512|36%|
|C7|default|1.007|0.406|0.408|0.836|90%|
|C7|redBlock|1.027|0.410|0.424|0.807|84%|

The bootstrap resamples the fifteen starts, retaining their candidate groups. Its intervals are conditional on the fixed encoder, predictor and bank; they do not measure independent training-seed uncertainty. The deployment percentages are single evaluation-seed results (50 tasks each), not the separately reported five-seed averages.
