> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Contribution and implementation map

The original AdaJEPA method, simulator foundations, and world-model infrastructure
are upstream work. This research extension adds the following experiments and tooling.

| Contribution | Representative files |
|---|---|
|16-model manifests and training protocol|`scripts/factorial16.py`, `conf/experiment/factorial16/base.yaml`, `train.py`|
|Deterministic appearance pairing/S controls|`datasets/pusht_dset.py`, `scripts/same_window_controls.py`|
|Observed-delta inverse/residual prediction|`models/observed_delta_inverse.py`, `models/visual_world_model.py`|
|SIGReg integration|`models/sigreg.py`, `train.py`|
|Checkpoint identities and gate-aware reporting|`scripts/deploy_factorial16_all.py`, `scripts/report_factorial16.py`|
|Matched planner/adaptation matrix|`scripts/robustness_suite/expanded.py`, `expanded_report.py` in that directory|
|Noise/shape coverage and actual inverse-head audit|`scripts/robustness_suite/deploy.py`, `inverse_head_audit.py` in that directory|
|Exact-pose/counterfactual diagnostics|`scripts/transition_geometry/remeasure.py`, `counterfactual.py` in that directory|
|Spectra and physical probes|`scripts/probe_transition_subspaces.py`, `scripts/robustness_suite/analyse.py`|
|Medium paired data and smoke verification|`datasets/medium_color.py`, `scripts/prepare_medium.py`, `tests/test_medium_preparation.py`|
|Portability/recovery|`scripts/portability/`, `docs/handoff/`, `AGENTS.md`|

Shared training/planning changes include freezing, episode resets, paired RNG,
feedback diagnostics, and resumable bookkeeping. The history and tests describe
the changes; this is not a claim that all underlying infrastructure was built
from scratch.

The work demonstrates controlled experimental design, PyTorch implementation,
simulator evaluation, measurement debugging, provenance tracking, and honest
communication of contradictory results and causal limitations.
