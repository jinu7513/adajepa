> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# D7 / S7 / C7: default, blue and green PCA comparisons

**Four-color update:** [Default/blue/green plus held-out red, with all six paired comparisons](../four_color_pca_2026-12-04/README.md).

PushT seed0, epoch5, actual encoded states. Existing frozen caches are reused; no training, inference, simulator evaluation or GPU allocation. The same128 validation windows from21 physical trajectories are rendered in each color.

![Three colors in a common PCA](three_colors_3d.png)

Gray circles=default; blue triangles=blue; green squares=green. Each model has a separate centered PCA fitted on768 TRAIN states (256 per default/blue/green), exactly the same basis protocol as the [paired red plots](../paired_pca_2026-12-04/README.md). No per-color PCA, separate centering, whitening or alignment is applied. Red does not enter the fit. Signs are fixed from TRAIN loadings only.

**Training support differs:** D7 was jointly trained on default only; blue/green are unseen training appearances for D7. S7 and C7 both trained on all three colors. S7 uses the same input/target color within a window; C7 uses different colors. Fitting this diagnostic PCA on TRAIN renders does not train or update D7 on blue/green.

## Matched-state distance comparison

Each value is the RMS distance between the same physical state's representations, divided by the model's full384D TRAIN/default centered RMS radius. The denominator is identical between3D/full measurements within a model. Lower means less appearance displacement under this metric, not necessarily better information or planning.

| Model | Top3 variance | Default–blue:3D / full384 | Default–green:3D / full384 | Blue–green:3D / full384 |
|---|---:|---:|---:|---:|
| D7 | 41.04% | 1.0275 / 1.4087 | 0.8243 / 1.1981 | 0.4437 / 0.7084 |
| S7 | 16.95% | 0.1983 / 1.2341 | 0.1572 / 1.2341 | 0.1296 / 1.2201 |
| C7 | 21.17% | 0.0045 / 0.0113 | 0.0045 / 0.0101 | 0.0036 / 0.0099 |

![Paired distances with a common full-dimensional normalizer](paired_distance_table.png)

D7 shows substantial separation involving default and both blue/green. C7's matched points nearly coincide, including in full space. S7 has small projected3D displacement but large full-space displacement: much of its appearance-related difference lies outside the leading three state PCs. This does **not** prove those discarded directions are nuisance or irrelevant. Their physical/action content and predictor use require separate measurements. It is consistent with the previously observed difference between appearance-dependent S7 coordinates and more color-aligned C7 coordinates.

The three PCs retain41.04%/16.95%/21.17% of TRAIN pooled-color variance for D7/S7/C7. Low-dimensional cloud overlap is not full-space invariance. Axes are independent per model and not semantically aligned across models. Axis limits differ between models but remain identical for all pair panels within a model, with equal spatial scaling of the three axes.

## Explicit color-to-color correspondences

Gray lines connect all128 identical physical-window pairs. Rows compare default–blue, default–green and blue–green; columns are D7/S7/C7. These connections preserve physical identity rather than matching nearest neighbors or optimally permuting points.

![All pairwise correspondences](paired_colors_3d.png)

The tables also retain exact empirical quadratic W2, which allows optimal rematching of the distributions. W2 and paired RMS answer different questions. All18 recomputed W2 measurements (three models ×three color pairs ×3D/full) agree with the prior [all-color-pair table](../color_wasserstein_2026-12-02/all_color_pairs.csv) within numerical tolerance; W2≤paired RMS was checked throughout. Physical state/window pairing is exact across all colors and models. These are descriptive fixed-cohort values; no new uncertainty interval or training-seed claim is introduced.

## Files

- [Numeric metrics](metrics.csv), including paired RMS, empirical W2 and centroid displacement
- [Projected coordinates and paired window IDs](projected_points.csv)
- [Protocol/source hashes](manifest.json), [reproduction script](build.py)
- Vector PDFs: [three-color view](three_colors_3d.pdf), [pair correspondences](paired_colors_3d.pdf), [distance table](paired_distance_table.pdf)

Rebuild with `OPENBLAS_NUM_THREADS=2 python build.py` in an environment with NumPy, SciPy and Matplotlib and access to the private caches named in the manifest. No raw384D caches or checkpoints are published. The existing multi-seed deployment queue is unaffected.
