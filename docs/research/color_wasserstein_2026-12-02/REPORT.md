> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Cross-color Wasserstein distance in the existing PCA representation

December2,2026. CPU-only analysis of eight existing epoch5 checkpoints; no new encoders, predictor updates or deployment were used to produce these distances.

## Main result

C7 has substantially smaller cross-color state-distribution distances than D7 or S7 on the matched validation windows. However, S7's large full-dimensional distribution shift coexists with successful red planning in the separate completed deployment. Approximate distribution invariance is therefore not a necessary explanation of all observed appearance robustness. This is compatible with investigating useful physical structure that remains usable while other coordinates vary with appearance.

|Model|Red state W2,3D|Red state W2,full384|Full centered W2|Full paired RMS|
|---|---:|---:|---:|---:|
|D0|0.650|0.874|0.595|0.876|
|S0|6.050|6.015|0.834|6.015|
|C0|0.198|0.352|0.301|0.352|
|D7|1.529|1.110|0.781|1.112|
|S7|0.439|0.957|0.836|0.957|
|C7|0.150|0.183|0.169|0.183|

Each column uses its corresponding TRAIN/default radius; therefore3D and384D values in this table have **different denominators** and need not increase with dimension. The dimension curves and all-pairs heatmaps instead use one full384D denominator across k. Raw distances and both normalizers are included in the tables. Model-specific normalization supports descriptive comparisons; it does not make independently learned representations semantically identical.

Full-state W2 exploratory95% intervals: D7 1.110[1.057,1.166], S7 .957[.916,.991], C7 .183[.163,.209]. These are paired trajectory bootstrap intervals conditional on the fixed learned representation/basis, not training-seed uncertainty or proof of population Wasserstein estimation accuracy.

Existing matched50-task CEM/adaptive-ON red deployment is D7 4%, S7 76%, C7 84%. The C7−S7 success difference remains uncertain. Despite a much larger W2 than C7, S7 can still plan effectively under the color shift. A scalar distribution distance alone does not identify the directions responsible for that behavior.

## Why the three-dimensional plot can mislead

The first3 train-pooled-color PCs explain41.0% of state variance for D7,16.9% for S7, and21.2% for C7. Most variation is outside the3D plot for S7/C7. We therefore measure k=3,16,64,128,384 in the **same fixed basis** rather than fitting separate PCA axes for each color. Separate color-specific PCA would change the coordinate system and could artificially erase the shift.

![Dimension sensitivity](figures/color_w2_dimension.png)

All six color pairs are measured for default,blue,green,red. Red never enters the PCA fit. The PCA calibration pool contains TRAIN physical windows rendered in default/blue/green for all models; D models were not themselves trained on those extra colors. This diagnostic basis fitting does not update the encoder.

![All color pairs](figures/all_color_pairs.png)

## Distribution similarity and matched-state consistency are different

For equal-size uniform empirical distributions, we compute

\[
W_2(X,Y)=\sqrt{\min_\pi\frac1N\sum_i\|x_i-y_{\pi(i)}\|^2}.
\]

The minimum-cost assignment is solved exactly using [SciPy's assignment solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html), with squared Euclidean costs. This is empirical quadratic W2, **not** the sum of independent1D Wasserstein distances, a Gaussian/FID approximation, or an entropically regularized Sinkhorn cost. The paired-state diagnostic keeps the true correspondence fixed instead of optimizing the permutation.

A representation can permute physical-state identities and retain exactly the same distribution: W2=0 while paired error is large. Our tests explicitly cover this counterexample. In the actual D7 top3 **observed-transition** comparison, W2/default transition radius=.446 but paired RMS=.826. Optimal rematching removes70.8% of squared paired discrepancy. Thus a small distribution discrepancy can hide incorrect state/action correspondence. In full384D, optimal assignments are almost the original paired matching for many models; W2 then contributes little beyond paired RMS on this finite sample.

We also separate translation from deformation:

\[
W_2^2(X,Y)=\|\bar x-\bar y\|^2+
W_2^2(X-\bar x,Y-\bar y).
\]

This identity is numerically checked. For S0,98.1% of full-state W2² is a common mean shift. For C7 it is14.3%. Removing the offset is a descriptive diagnostic, not a deployable red calibration: red means are estimated only to describe held-out distributions. S0 and S7 have similar normalized centered W2(.834/.836) despite very different action/physical information in earlier probes, another reason not to equate centered distribution distance with usefulness.

![Offset versus paired shift](figures/color_w2_offset_paired.png)

## Protocol and limits

- D0,S0,C0,D7,S7,C7,C5,C6; identical256 TRAIN windows per calibration color and128 validation windows from21 independent validation trajectories. Paired physical-state labels and window IDs are checked across colors and models.
- Native384D visual representation only; no proprio, no per-PC whitening. One centered TRAIN/default-blue-green PCA per model; validation/red never fit the basis.
- State and observed temporal transition z_next−z are separate analyses. Transition distributions use the same state-PCA axes; they are not the previous candidate-centered counterfactual effect covariance.
- State/transition distances are normalized by their corresponding TRAIN/default centered RMS radius. Raw magnitudes and projected/full denominators remain in `distances.csv`. No automatic "lower is better" information score is claimed.
-500 paired trajectory-bootstrap draws for the preregistered primary default/red3D/full comparisons; all windows of each resampled trajectory are retained, so duplicated windows remain correlated. No128-independent-sample CI. All-pairs/dimension extensions otherwise show point estimates.
- Finite-sample empirical OT in high dimensions can be dominated by sparse-support matching. No population-invariance test, p-value, causal mediation claim or multiple encoder-training-seed conclusion is reported. Dimensional sensitivity and the paired control are essential.
- Three numerical tests pass: permutation counterexample, translation/centering identity, common-rotation invariance and projection lower bound. Source-cache hashes, sample counts, seeds and script hashes are in `manifest.json`.

## Implication for the research direction

Keep both hypotheses distinct: **C7 achieves stronger appearance invariance** on these samples; **S7 may retain appearance-dependent variation while preserving predictor-usable physical structure**. The second is a hypothesis consistent with the combined observations, not something W2 proves. The now-authorized frozen C6/C7 encoder×fresh Direct/Residual predictor study measures accessibility under a common frozen action/proprio interface; its training results are separate and pending. A future task-conditioned distance should preserve physical correspondence or condition on movement/contact instead of relying only on marginal overlap.
