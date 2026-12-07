> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Four-color PCA: default, blue, green and held-out red

PushT joint-training seed0, epoch5, D7/S7/C7. Red is added to the previous three-color plot **without changing the PCA fit**. One centered PCA per model uses768 TRAIN states:256 each default/blue/green. No red fitting, per-color centering, whitening or coordinate alignment is used. All1152 previously published default/blue/green point coordinates remain unchanged to numerical tolerance.

![Four colors in the same PCA](four_colors_3d.png)

Gray circles=default, blue triangles=blue, green squares=green, red diamonds=red. Evaluation contains128 exactly matched physical-state windows from21 trajectories per color/model. D7 trained only on default; S7/C7 trained on default/blue/green. Red is held out for all models. These are encoded states, not predicted endpoints.

## All six color-pair distances

Each entry below is **3D PCA / full384D paired-state RMS**, divided by the same full-dimensional TRAIN/default radius within a model. Smaller means less appearance-dependent displacement of the same physical state; it does not automatically mean better task information or planning. This paired measure preserves known correspondence, unlike optimally rematched W2.

| Model | Default–blue | Default–green | Default–red | Blue–green | Blue–red | Green–red |
|---|---:|---:|---:|---:|---:|---:|
| D7 | 1.027 / 1.409 | 0.824 / 1.198 | 0.514 / 1.112 | 0.444 / 0.708 | 0.628 / 1.056 | 0.482 / 0.942 |
| S7 | 0.198 / 1.234 | 0.157 / 1.234 | 0.191 / 0.957 | 0.130 / 1.220 | 0.176 / 0.989 | 0.147 / 0.575 |
| C7 | 0.004 / 0.011 | 0.004 / 0.010 | 0.069 / 0.183 | 0.004 / 0.010 | 0.069 / 0.183 | 0.069 / 0.182 |

![Full color-pair distance table](paired_distance_table.png)

C7 remains much more closely matched across colors than D7/S7 on these states. However, its red displacement (~.183 full-dimensional units) is visibly larger than its default/blue/green displacement (~.010–.011): red is not equally invariant. S7's projected overlap hides substantial full-space differences, including for its training colors. Green–red happens to have the smallest full-space color-pair displacement for S7 among these six pairs; that observation alone does not explain transfer or identify useful directions.

The three PCs retain41.04%/16.95%/21.17% of TRAIN pooled-color variance for D7/S7/C7. Most S7 variance lies outside this plot. Model-specific PC axes are independent coordinate systems, not semantically aligned axes between models. Axis limits may expand to include red; the actual projected coordinates and normalizer do not change. Red comparisons do not select a rank, checkpoint or hyperparameter.

## Same-state correspondences to red

Rows are default–red, blue–red and green–red; columns D7/S7/C7. Gray lines connect all128 actual same-state pairs in each panel. All panels of one model share the same axis limits and equal spatial axis scale.

![Matched pairs to held-out red](red_correspondences_3d.png)

## Downloads and checks

- PDFs: [four-color overview](four_colors_3d.pdf), [distance table](paired_distance_table.pdf), [red correspondences](red_correspondences_3d.pdf)
- [Metrics CSV](metrics.csv), [projected points](projected_points.csv), [source/protocol manifest](manifest.json), [validation](validation.json), [reproduction script](build.py)
- Earlier views: [three TRAIN colors](../train_color_pca_2026-12-04/README.md), [default/red](../paired_pca_2026-12-04/README.md)

All36 empirical W2 checks agree with the historical public all-color table; exact state/window pairing and W2≤paired RMS are verified. Earlier three-color coordinates are independently compared. This is a cached-data visualization, not a new independent experiment, training run or deployment; no GPU work or queue change occurs.

Default-color shape/noise follow-up: [T / real L / SNP5 for D7/S7/C7](../default_shape_noise_pca_2026-12-04/README.md). Uses the same TRAIN PCA axes with a different270-window replay cohort.
