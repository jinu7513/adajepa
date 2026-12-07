> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# Full384D audit: wider distribution or reordered geometry?

**Finding:** Reject the simple full-space uniform-widening interpretation for S7. Its Red radius grows only2.17% in384D, while pair-distance Spearman remains0.896. Translation+scale explains38.34% on held-out trajectories; oracle orthogonal+scale explains88.72%. Relative layout is substantially preserved despite a meaningful coordinate reorientation and residual deformation. TRAIN-only ridge canonicalization transfers partially to Red (residual variance ratio0.1321 versus identity0.9744), but is not an invertible transform or a deployed improvement.

Original joint seed0/epoch5 D7/S7/C7. Every state-geometry number below uses128 exactly paired validation windows from21 trajectories. Coordinates in both3D and384D use the **full384D TRAIN/default centered RMS radius** as denominator, fixed per model. PCA uses768 TRAIN rows:256 matched physical windows rendered in default/blue/green. Red never fits the PCA. No inference, training, simulation or deployment was performed.

## 1. Does Red have a larger radius?

|Model|Space|Default centered radius|Red centered radius|Red/default radius,95% trajectory interval|Centroid displacement|Paired displacement|
|---|---|---:|---:|---:|---:|---:|
|D7|3D|0.2497|0.2949|1.1809 [1.0263, 1.3510]|0.4437|0.5140|
|D7|384D|0.9865|0.6705|0.6796 [0.6389, 0.7172]|0.7895|1.1119|
|S7|3D|0.4256|0.5187|1.2189 [1.1713, 1.2634]|0.1000|0.1914|
|S7|384D|0.9691|0.9901|1.0217 [1.0106, 1.0377]|0.4645|0.9566|
|C7|3D|0.4411|0.4403|0.9981 [0.9774, 1.0196]|0.0233|0.0692|
|C7|384D|0.9875|0.9883|1.0008 [0.9982, 1.0039]|0.0691|0.1827|

S7’s full384D Red/default centered-radius ratio is **1.0217**, versus **1.2189** in the published3D projection. The first3 PCs explain only **16.95%** of pooled TRAIN variance. A matched displacement of 0.9566 TRAIN radii is not the Red cloud’s radius or its scale gain. Centroid shift and within-color dispersion must be kept separate.

![Dispersion and covariance spectra](dispersion_shape.png)

Full centroid coordinates and all384 covariance eigenvalues/proportions are exported in centroids.csv and spectra.csv. Covariance uses denominatorN, with trace=radius². Numerical ranks use a relative1e-10 threshold; estimates are sample-limited, not counts of useful physical dimensions.

## 2. Is relative layout preserved in3D and384D?

|Model|Space|Distance Spearman,95% interval|Pearson|Distance slope|Scale-only distance residual|Matched5-NN overlap|Shuffled Spearman|
|---|---|---:|---:|---:|---:|---:|---:|
|D7|3D|0.3609 [0.2741, 0.5278]|0.4159|1.0548|0.4495|0.2094|0.0062|
|D7|384D|0.4932 [0.4310, 0.6344]|0.6655|0.6687|0.1784|0.6813|0.0165|
|S7|3D|0.9202 [0.8994, 0.9433]|0.9212|1.2055|0.1480|0.6406|-0.0432|
|S7|384D|0.8958 [0.8722, 0.9308]|0.9463|1.0192|0.0691|0.8344|-0.0066|
|C7|3D|0.9796 [0.9698, 0.9857]|0.9814|0.9949|0.0807|0.7469|-0.0925|
|C7|384D|0.9666 [0.9571, 0.9784]|0.9855|1.0005|0.0259|0.8859|0.0029|

Distance correlations use8128 distinct state pairs descriptively; they are not8128 independent observations. The intervals resample21 physical trajectories500times, carrying all their states together. Repeated copies of the same original state are excluded from the bootstrap pair list. NN overlap is descriptive and excludes the query state. No color-specific standardization is applied.

![Paired inter-state distances](paired_distances.png)

The distance slope is fitted to scalar inter-state distances, whereas the isotropic coordinate map below must preserve coordinate directions. These slopes answer different questions; a rotation can preserve every distance while failing a translation-plus-scale coordinate fit.

## 3. Can translation and a single positive scale explain Red?

All maps in this section use paired Default/Red calibration and are **oracle diagnostics**. Same-sample explained fraction is descriptive. Crossvalidated predictions are evaluated on trajectories absent from calibration; five shared trajectory folds are fixed in advance. Values are1−SSE/target-centered-sum-of-squares, pooled over all out-of-fold states. Negative values are retained.

|Model|Space|Map|Same-sample explained fraction|Held-out-trajectory explained fraction|Shuffled-calibration explained fraction|Same-sample scale|
|---|---|---|---:|---:|---:|---:|
|D7|3D|translation|0.2252|0.2004|0.2004|—|
|D7|3D|isotropic|0.3095|0.2757|-0.0305|0.6570|
|D7|3D|similarity|0.3340|0.2922|-0.0868|0.6824|
|D7|3D|ridge_affine|0.3275|0.2239|-0.0484|—|
|D7|384D|translation|-0.3635|-0.4402|-0.4402|—|
|D7|384D|isotropic|0.3748|0.3423|-0.0472|0.4160|
|D7|384D|similarity|0.7139|0.4713|-0.2048|0.5742|
|D7|384D|ridge_affine|0.8996|0.6981|-0.2497|—|
|S7|3D|translation|0.9010|0.8980|0.8980|—|
|S7|3D|isotropic|0.9204|0.9150|0.0536|1.1694|
|S7|3D|similarity|0.9370|0.9302|-0.0446|1.1799|
|S7|3D|ridge_affine|0.9488|0.9341|-0.0076|—|
|S7|384D|translation|0.2866|0.2655|0.2655|—|
|S7|384D|isotropic|0.4043|0.3834|-0.0380|0.6496|
|S7|384D|similarity|0.9429|0.8872|-0.1869|0.9921|
|S7|384D|ridge_affine|0.9262|0.8250|-0.2380|—|
|C7|3D|translation|0.9781|0.9771|0.9771|—|
|C7|3D|isotropic|0.9783|0.9771|-0.0219|0.9872|
|C7|3D|similarity|0.9813|0.9795|-0.1763|0.9888|
|C7|3D|ridge_affine|0.9736|0.9583|-0.1670|—|
|C7|384D|translation|0.9707|0.9692|0.9692|—|
|C7|384D|isotropic|0.9709|0.9694|-0.0487|0.9862|
|C7|384D|similarity|0.9839|0.9290|-0.2415|0.9927|
|C7|384D|ridge_affine|0.9439|0.8086|-0.2621|—|

S7 full384D translation+isotropic-scale explains **40.43% in sample**, and **38.34% out of fold**. The fixed ridge-affine map explains **82.50% out of fold**. These numerical fits quantify the residual deformation; none is zero-shot because Red calibration examples were used.

The affine penalty is fixedlambda1 in the shared normalized coordinates. No Red tuning or model selection occurred. Full384D Procrustes has unconstrained directions outside the at-most~100-state calibration span, so its fitted rotation must not be interpreted as a uniquely recovered global appearance transform. The map may include reflections. Fold-specific scores, counts and scales are retained separately in calibration_folds.csv; their spread is not independent-training-seed uncertainty.

## 4. Does TRAIN-only canonicalization transfer to Red?

A single map is fitted on TRAIN default/blue/green features, each targeting its paired default feature. It then maps held-out-state Red→default. This defines a testable unseen-color canonicalization problem; it does not assume that a known-color transform uniquely defines Default→Red. The384D table reports residual variance ratio (lower better;1 equals target centered variation).

|Model|Input color|Identity|Translation|Isotropic|Ridge affine|
|---|---|---:|---:|---:|---:|
|D7|default|0.0000|0.2975|0.2439|0.0633|
|D7|blue|2.0389|1.2546|1.0960|0.8391|
|D7|green|1.4750|0.9561|0.8449|0.5062|
|D7|redBlock|1.2703|1.1140|0.8670|0.8415|
|S7|default|0.0000|0.0886|0.2263|0.0149|
|S7|blue|1.6217|1.4209|0.9672|0.0155|
|S7|green|1.6216|1.4169|0.9680|0.0161|
|S7|redBlock|0.9744|0.8470|0.6492|0.1321|
|C7|default|0.0000|0.0000|0.0000|0.0163|
|C7|blue|0.0001|0.0001|0.0001|0.0164|
|C7|green|0.0001|0.0001|0.0001|0.0164|
|C7|redBlock|0.0342|0.0343|0.0343|0.0463|

A contrary control is retained: C7 TRAIN-only ridge canonicalization worsens Red residual variance ratio0.03423→0.04633. Its Red-oracle held-out similarity and ridge maps also worsen error versus identity (0.07096/0.19142 versus0.03417). Flexible alignment is not universally beneficial, particularly when coordinates are already nearly aligned.

A lower Red canonicalization error establishes transfer only for this fixed estimator/cohort. Mapping toward256 centered default training targets can discard directions (target span rank≤255), so better canonicalization does not prove invertibility or information preservation. For D7, blue/green are available diagnostic colors but were not in the original encoder’s training support.

![Oracle versus TRAIN-only transformation generalization](transform_generalization.png)

## 5. Is covariance shape preserved after scale removal?

|Model|Space|Trace-normalized covariance gap|Eigenvalue-proportion L1 gap|Dominant subspace overlap|
|---|---|---:|---:|---:|
|D7|3D|0.2369|0.1469|0.3159 (k1)|
|D7|384D|0.3452|0.4272|0.1211 (k3)|
|S7|3D|0.1864|0.0474|0.4838 (k1)|
|S7|384D|0.3812|0.2112|0.2218 (k3)|
|C7|3D|0.0655|0.0446|0.9712 (k1)|
|C7|384D|0.0460|0.0396|0.9636 (k3)|

The covariance gap is the Frobenius norm after dividing each covariance by its own trace. Pure positive scaling predicts zero gap; a rotation preserves the eigenvalue proportions but can change this coordinate-oriented gap. Subspace overlap is mean squared principal-angle cosine; orientation is unstable near repeated eigenvalues. Full384D empirical covariance rank is at most127 here. See all colors, k2/k16 overlaps, spectra and anisotropy in the CSVs.

## 6. Cached temporal transitions: a separate question

The same128-window cache includes the next visual latent and the same five-control action chunks. Translation cancels in temporal differences. This is observed temporal delta, not a multi-action fixed-history bank. Each oracle transform is fitted only to current-state calibration rows and applied to held-out trajectory deltas. TRAIN maps use no Red fitting. Full384D comparison:

|Model|Procedure|Map|Temporal cosine|Relative delta error|Predicted/transformed-to-target RMS ratio|
|---|---|---|---:|---:|---:|
|D7|oracle_cv_default_to_red|identity|0.5213|2.1751|1.7389|
|D7|oracle_cv_default_to_red|isotropic|0.5213|0.7555|0.7242|
|D7|oracle_cv_default_to_red|ridge_affine|0.6219|0.5659|0.6328|
|D7|train_canonical_red_to_default|identity|0.5213|0.7194|0.5751|
|D7|train_canonical_red_to_default|isotropic|0.5213|0.7432|0.3711|
|D7|train_canonical_red_to_default|ridge_affine|0.5951|0.6423|0.5214|
|S7|oracle_cv_default_to_red|identity|0.7138|0.5211|0.8585|
|S7|oracle_cv_default_to_red|isotropic|0.7138|0.5220|0.5554|
|S7|oracle_cv_default_to_red|ridge_affine|0.8430|0.2732|0.6952|
|S7|train_canonical_red_to_default|identity|0.7138|0.7070|1.1648|
|S7|train_canonical_red_to_default|isotropic|0.7138|0.5019|0.6499|
|S7|train_canonical_red_to_default|ridge_affine|0.9326|0.2170|1.2604|
|C7|oracle_cv_default_to_red|identity|0.9693|0.0475|0.9669|
|C7|oracle_cv_default_to_red|isotropic|0.9693|0.0480|0.9532|
|C7|oracle_cv_default_to_red|ridge_affine|0.8901|0.2258|0.6929|
|C7|train_canonical_red_to_default|identity|0.9693|0.0508|1.0343|
|C7|train_canonical_red_to_default|isotropic|0.9693|0.0508|1.0342|
|C7|train_canonical_red_to_default|ridge_affine|0.9562|0.0723|0.9643|

The earlier S7 temporal-delta cosine around0.718 came from270 transitions/15 trajectories. It must not be substituted for this128-window cohort, for the3D state-distance correlation, or for H3 candidate-response fidelity.

## 7. Prediction and actual success: contextual evidence only

|Model|384D state-distance Spearman|128-window red visual Q|H3 action-response cosine|H3 response NSE (mean over starts)|Red deployment success|
|---|---:|---:|---:|---:|---:|
|D7|0.4932|4.3819|0.2952|4.4381|12.0%|
|S7|0.8958|0.1724|0.7312|0.6281|66.8%|
|C7|0.9666|0.0584|0.8072|0.4558|74.8%|

Deployment outcomes were rechecked against50 terminal outcomes per cell:15 cells/750 tasks, five evaluation seeds per model, fixed original joint encoder-training seed0. The response bank has15 starts/32 candidates/H3 and is not the128-window state-geometry cohort. These three models do not support correlation significance or a causal claim linking geometry to success. No mapped representation was deployed. D0 remains the broader performance baseline but is outside this requested three-model geometry audit.

## 8. What is and is not established?

The three distinct claims are: marginal dispersion, preservation of matched-state geometry, and predictability/usefulness under actions and goals. Radius increase alone cannot establish uniform expansion; high distance correlation alone cannot establish coordinate invariance; successful oracle affine calibration cannot establish unseen-color transfer. Use the full-dimensional radius/shape, out-of-fold residual and TRAIN-only error together. A geometry-preserving transform may still distort the native goal metric or interact with proprioceptive cost.

[Limitations and unavailable pixel checks](LIMITATIONS.md) · [Protocol](PROTOCOL.md) · [Validation](validation.json) · [Provenance](manifest.json) · [Geometry/intervals](geometry_pairs.csv) · [Fits](calibration.csv) · [TRAIN transfer](train_transfer.csv) · [GPT handoff](GPT_HANDOFF.md)

Oracle Default→Red CV and TRAIN-only Red→default canonicalization have different targets, target variances and calibration sample counts. Their explained fractions must not be compared as if they were the same test.
