> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Color Wasserstein follow-up

Read [REPORT.md](REPORT.md) for results, definitions and caveats. Figures are PNG/PDF pairs under `figures/`.

- `distances.csv`: default versus blue/green/red; state/observed-transition; k3,16,64,128,384; raw, centered, paired distances and both normalizers.
- `all_color_pairs.csv`: all6appearance pairs, with one full-dimensional normalizer for dimensional comparisons.
- `bootstrap_summary.csv`: paired21-trajectory bootstrap,500draws, default/red at3D/full.
- `manifest.json`: exact cache identities, sample sizes, seeds and fitting conventions.
- `analyze.py`, `all_pairs.py`, `test_wasserstein.py`: CPU reproduction and tests. Use NumPy/SciPy/Matplotlib in the AdaJEPA environment; private feature caches are not distributed in Git.

The exact empirical W2 solver permits state rematching. Low W2 alone does not establish correct physical correspondence, useful information or planning robustness. Do not compare3D/full rows with changing normalizers as if they used a common scale; use the full-radius columns for that purpose.
