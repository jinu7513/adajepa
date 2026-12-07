> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Head/tail evidence and figure index

Start with [the report](REPORT.md), or [the short GPT handoff](GPT_HANDOFF.md). This analysis separates dimensional split, realized energy fraction, and goal-score coefficient. There is no validated universal ratio.

|Question|Figure|Numeric source|
|---|---|---|
|What can head and tail decode?|[Information curves](figures/head_tail_information.png)|`physical_action_probes.csv`, `probe_paired_contrasts.csv`|
|Does the readout transfer to red?|[Default/red comparison](figures/default_red_transfer.png)|`physical_action_probes.csv`|
|Does the predictor capture each band's action effects?|[Response fidelity](figures/band_response_fidelity.png)|`band_pooled_summary.csv`, `band_signals.csv.gz`|
|Does choosing a weight generalize?|[Held-out choices](figures/heldout_policy_selection.png)|`selection_summary.csv`, `selected_per_start.csv`|
|How sensitive is the goal score to k and α?|[Sweep](figures/cost_weight_sweep.png)|`grid_summary.csv.gz`|
|What weights were selected?|Fold-specific table|`selected_parameters.csv`, `selected_weight_interpretation.csv`|

All figures also have vector PDF versions. Probes: seven models,256train/128validation windows,21validation trajectories. Candidate metrics: nine models,15starts, H3 primary excludes the exact-goal candidate. This is fixed-cache analysis, not new deployment.

Reproduce in the restored private analysis workspace with NumPy, pandas and Matplotlib installed:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python reports/head_tail_tradeoff_20261202/analyze.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python reports/head_tail_tradeoff_20261202/probes.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python reports/head_tail_tradeoff_20261202/summarize.py
python -m unittest discover -s reports/head_tail_tradeoff_20261202 -p test_analysis.py -v
```

The manifests retain original absolute source paths and hashes. Read the report's reproducibility section before moving files; private checkpoint/cache access is required for recomputation. No private NPZ, checkpoint or training log is included here.
