> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# D7 / S7 / C7: paired default/red 3D PCA

PushT seed0, epoch5; this is a frozen representation visualization, not Medium or fresh-predictor deployment. Existing hash-verified caches are reused; no training, model inference or GPU allocation runs.

![Three-model overview](paired_pca_overview.png)

Blue circles are default, red triangles are red. The top row shows their distributions. The bottom row connects **all128 pairs of identical physical states** with gray lines. Eight predetermined pair IDs are labeled to help follow individual correspondences. Colors are appearances; numbers identify windows, not physical coordinates or training seeds.

Each model has one centered PCA fitted to768 TRAIN states:256 each default/blue/green. Red never fits the basis. Default and red use the **same model-specific basis and common TRAIN mean**, with no color-specific centering or alignment. No whitening is applied. Each axis is divided by the model's full-dimensional TRAIN/default centered RMS radius. Axes have equal spatial scaling within a panel; plotting bounds vary by model. Different models' PC axes are not aligned semantic coordinates.

| Model | TRAIN variance retained by3PCs | Paired RMS in3PCs / full TRAIN radius | Paired RMS in384D / full TRAIN radius |
|---|---:|---:|---:|
| D7 | 41.04% | .5140 | 1.1119 |
| S7 | 16.95% | .1914 | .9566 |
| C7 | 21.17% | .0692 | .1827 |

D7 has a visible color separation; C7 has much closer matched states. S7's overlapping clouds do not imply identity preservation: gray lines show within-state displacements. Moreover, its first3PCs retain only16.95% of TRAIN pooled-color variance. Its relatively small projected displacement hides much of the full-space change. Full-space results and exact empirical W2 are in the [distribution report](../color_wasserstein_2026-12-02/REPORT.md). Paired RMS preserves physical correspondence; it is not W2's optimally rematched distribution distance.

These are **actual encoded states**, not predictor outputs or action-effect vectors. Similarity in3D does not establish task information, accurate per-action prediction, physical readout transfer or planning quality. Top variance PCs are a descriptive projection, not selected useful dimensions. No red-selected rank, epoch, angle optimization or hyperparameter is used; two fixed camera angles are offered below.

## Individual models: two views of the same coordinates

### D7

![D7 paired views](D7_paired_pca.png)

[Vector PDF](D7_paired_pca.pdf)

### S7

![S7 paired views](S7_paired_pca.png)

[Vector PDF](S7_paired_pca.pdf)

### C7

![C7 paired views](C7_paired_pca.png)

[Vector PDF](C7_paired_pca.pdf)

**Additional colors:** [Default/blue/green comparison and paired-distance table](../train_color_pca_2026-12-04/README.md).

## Data and reproduction

[Overview PDF](paired_pca_overview.pdf) · [Projected points and physical-window IDs](projected_points.csv) · [Protocol/source hashes](manifest.json) · [Plotting script](build.py).

Evaluation uses128 matched windows from21 validation trajectories, with exact state and episode/frame identity verified across colors and all three models. Coordinates are derived public data; private384D caches remain excluded. Run `OPENBLAS_NUM_THREADS=2 python build.py` with NumPy/Matplotlib and access to the source caches named in the manifest. PCA signs are made deterministic from TRAIN loadings only. These plots reuse the existing W2 protocol; they are not an independent experiment or new untouched validation cohort.
