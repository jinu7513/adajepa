> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# Preregistered cache-only definitions: wider versus reordered color geometry

Written December6 before new metric calculation. Original joint D7/S7/C7 seed0 epoch5. Required source is the exact four_color_pca_2026-12-04 manifest:256 TRAIN physical windows per default/blue/green and128 matched validation windows from21 trajectories per default/blue/green/red. No inference, simulation, training, GPU/queue change or deployment. D7 was trained on default only; blue/green are diagnostic appearances for D7, although allowed to fit this explicitly defined diagnostic PCA/map.

## Identity, spaces and fixed scale

Verify cache SHA256, matching state/window/action/next-state arrays across appearances and models, checkpoint provenance, and the original cache-generation path. Pixels are not assumed present in a feature cache: report their availability and any provenance limit. Recompute the published pooled-TRAIN PCA with deterministic signs; compare all projected coordinates and all36 3D/full384 paired RMS, centroid shifts and W2 metrics. No Red PCA fit, whitening or per-color scale.

Use the pooled768-row TRAIN mean for coordinates, and the full384D TRAIN/default centered RMS radius for normalization in both3D and384D. Covariance uses population denominatorN, so trace=mean squared centered norm. Export centroids, spectrum/proportions, top1 share, participation ratio and entropy effective rank. Empirical384D covariance has rank at most127 on128 validation states; zero eigenvalues do not identify missing information.

## Geometry and uncertainty

All6 appearance pairs, in3D and384D: centered radius ratio, centroid displacement, matched displacement; Pearson/Spearman correlations of the8128 distinct inter-state distance pairs; positive distance slope through the origin and relative residual; nearest-neighbor identity overlap at k5, excluding self. Pairwise entries are dependent. Report percentile95% intervals from500 paired physical-trajectory bootstraps, retaining every window and all appearances together. For distance statistics, repeated copies of the same original state are excluded from the pair list; different state pairs retain cluster-multiplicity weights. Basis/normalizer stay fixed. Report one deterministic shuffled-correspondence negative control, not a permutation significance test.

Compare trace-normalized covariance Frobenius gap, sorted eigenvalue-proportion L1 gap, and principal-subspace mean squared cosine at predeclared k3/16 (full384) or k1/2 (3D). Dominant eigengap/degeneracy and rank limits qualify orientation measurements. Uniform expansion predicts identical normalized covariance, preserved distance ratios and unchanged axes; high distance correlation alone is insufficient.

## Transformation hierarchy

For each appearance pair, source→target: identity; translation; positive isotropic scale+translation; orthogonal Procrustes+positive scale+translation; ridge affine (lambda1 in normalized coordinates). No hyperparameter/rank selection on Red. Report same-sample descriptive fit and five-fold held-out-trajectory predictions, with deterministic shared episode folds (seed20261206). Full-dimensional Procrustes is underidentified outside the calibration span; regularized affine is not an invertible-coordinate certificate. Reference baseline is target centered variation. NRMSE=sqrt(mean squared residual norm); residual variance ratio=SSE/sum||target−target mean||², with explained fraction1−ratio (may be negative). Pool all out-of-fold predictions for the primary ratio; preserve each fold score and fitted scale separately. Red-fitted transformations, including crossvalidated ones, are **oracle calibration**, not zero-shot.

Repeat crossvalidated fits with fixed random row-permuted calibration targets as a negative control; all test targets remain correctly paired and disjoint by trajectory. This destroys matched calibration while retaining target marginals. Separate fold variation from trajectory bootstrap and unavailable encoder-seed variability.

## TRAIN-only generalization

Fit a single canonicalization map from pooled TRAIN(default,blue,green) features to their paired default features, using the same fixed model hierarchy except Procrustes (identity, translation, isotropic, ridge affine). Evaluate on all four held-out-state appearances, including Red→default. This is a predefined unseen-appearance canonicalization task, not an assumed unique forward Default→Red transform. Preserve identity/default controls and report whether Red improves relative to identity. A map can discard useful directions and improve alignment without preserving information. No Red fitting or selection.

## Optional cached temporal consistency and performance context

If matched current/next features and physical actions exist, measure Default/Red observed temporal delta agreement before mapping and after TRAIN canonicalization; also apply each oracle fold map's linear part to held-out Default deltas to predict Red deltas. Translation cancels. These are temporal transitions, not fixed-history candidate responses. Include cached visual Q and previously verified action-response metrics as distinct cohorts if useful; do not equate their cosines or distance correlations.

Join only verified existing five-evaluation-seed Red deployment means as context: no correlation significance or causality from three encoder models. Evaluation seeds are not encoder-training seeds. No geometry-based intervention is deployed in this task.

## Validation and outputs

Synthetic identity, uniform scale, permutation, translation, orthogonal/covariance tests; exact published coordinate/metric parity. New directory only, preserving prior outputs. Deliver RESULTS, LIMITATIONS, GPT_HANDOFF, CSVs/scripts/tests/provenance and at least two figures. Report completed versus unavailable checks, no new compute-intensive data generation.
