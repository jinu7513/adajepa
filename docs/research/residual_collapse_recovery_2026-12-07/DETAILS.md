# Detailed measurements and interpretation

## Matched D controls

|Model|Color|State rank†|State variance|Transition RMS|Temporal Q‡|Success %|
|---|---|---:|---:|---:|---:|---:|
|D0|Default|10.053|392.935|6.503|0.181|70.000|
|D0|Red|8.116|219.603|5.110|4.195|10.000|
|D1|Default|154.047|1.27e-11|4.99e-06|2.85e+05|0.00e+00|
|D1|Red|153.858|1.30e-11|4.95e-06|2.90e+05|0.00e+00|
|D3|Default|7.266|0.455|0.355|0.218|52.000|
|D3|Red|6.083|0.187|0.183|3.093|22.000|
|D5|Default|20.386|332.546|7.954|0.037|76.000|
|D5|Red|15.177|174.554|5.590|2.926|12.000|
|D7|Default|21.167|331.626|8.085|0.027|90.000|
|D7|Red|13.498|157.067|4.824|4.208|4.000|

## Measurement definitions

All primary rows use frozen original joint epoch5 models, full384D visual latents, identical270 replay windows/15 trajectories per condition. TRAIN/default uses864 windows/48 trajectories and is separate. No feature standardization, PCA truncation, Red fitting or checkpoint selection occurs. Visual prediction retains the original proprioception/action inputs; it is not a visual-only-input ablation. Native planning also uses proprioception and online adaptation; success does not isolate encoder geometry.

State variance = mean squared distance to the condition's state mean; radius is its square root. Transition energy = mean squared norm of observed next-minus-current latent; transition RMS is its square root (vector RMS, not per-coordinate RMS). Per-coordinate RMS is also in the CSV. Raw prediction MSE is mean over samples and384 coordinates. Q is the ratio of summed prediction error to summed copy error, not the mean of window ratios. State rank is exp(entropy of normalized covariance eigenvalues), using float64 SVD of the stored features.

## Precision audit and historical gate corroboration

[Audit output](precision_and_gate_audit.json), [reproducible code](precision_audit.py). On identical270 Default windows, float32 versus float64 centering gives D1 rank1.109 versus154.047 and C1 rank1.101 versus155.478. C5 is stable at17.297494 under both. Numerical residuals dominate the collapsed cases; no single rank estimate is scientifically meaningful there. The old independent256-window selection diagnostics recorded per-coordinate variance2.94e-14 for D1 and3.23e-14 for C1, consistent with the new covariance traces divided by384. Their old ranks3.85/4.03 and gate rejection are retained, not overwritten.

## The collapse diagnostic

C1's Default raw state RMS norm is20.062 while its centered radius is3.467e-6; relative variance is~3e-14. D1 shows the same near-constant pattern. Their raw prediction MSEs are tiny (C1~7.29e-8,D1~1.85e-8), yet their actual temporal variation is smaller still. This illustrates why tiny raw prediction loss and high entropy rank can coexist with failed control. These scales are close to float32 relative resolution; we do not identify the residual numerical variation as task information. No universal rank threshold is imposed.

![Rank versus absolute variation](rank_trap.png)

C3 retains much smaller variance than C5 yet supports nontrivial prediction and physical readout. Do not conflate a small radius with strict collapse. Near-constant encoders can retain nonzero means or extremely small numerical differences; the report describes practical state-dependent collapse, not proof that every bit is identical.

## Action supplement: different experiment

Same15 histories×32 action candidates, H1/H3, candidate-centered endpoint responses. NSE=sum||predicted response-actual response||²/sum||actual response||². Cosine is averaged over valid per-action vectors. Input action correspondence is retained. The cache stores visual-MSE-scaled coordinates; supplemental response energy is not on the raw state-table scale. Ratios/cosines are invariant to that common scale.

C5/C7/C6/D7 candidate caches are matched against the earlier audited manifest and current epoch5 checkpoint hashes. C1/C3/D1/D3/D5 candidate banks are unavailable in this audit. Therefore candidate metrics supplement the noncollapsed models; they do not complete the primary C1→C5 causal test. H3 Default is an adverse case: C5 NSE0.246 is better than C7's0.383 despite lower deployment success. Better candidate fidelity is not a sufficient or universal predictor of full closed-loop success.

## Statistics and limits

Paired Q and transition-energy differences use2000 shared trajectory bootstrap resamples over15 validation trajectories. Rank and state variance remain descriptive. These intervals condition on each trained checkpoint; they do not estimate encoder-training-seed uncertainty. Ratios for collapsed arms have near-zero denominators and should not be promoted as strong inferential evidence even when a bootstrap interval excludes zero. No multiple-comparison corrected claim is made.

Full-feature physical block readouts reuse the864-window TRAIN/default fit. Their scale/regularization sensitivity, transfer error and linear accessibility limits remain; they do not equal predictor-native physical accuracy. Old C6/C7 state ranks93.47/27.75 came from a different cohort; this report's TRAIN ranks86.61/25.72 and validation ranks51.52/20.91 must not be spliced into that old table.
