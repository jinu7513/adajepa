> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Follow-up oracle protocol

Registered after the primary error decomposition, before oracle computation. Motivated by the observed decrease in ||We||² alongside increased physical error. Exploratory diagnostic, never zero-shot.

Use existing1024validation endpoints,21trajectory clusters; deterministic3outer folds (seed20261263), all colors and predictor seeds sharing the same physical folds. Fit fixed-alpha1 ridge with one scalar RMS on14calibration trajectories; test7different trajectories. No tuning using red. Compare calibration/default→default, calibration/default→red, calibration/red→red, with identical calibration identities/counts and original fixed predicted endpoints. This is a new smaller calibration cohort, not the8192TRAIN decoder. Report actual endpoint readout error, predicted physical error, ||We||² and cross term for all12fits. Conditional2000trajectory bootstrap for each Residual−Direct contrast does not refit decoders, so intervals omit calibration dependence. Never imply the oracle would be available in deployment.
