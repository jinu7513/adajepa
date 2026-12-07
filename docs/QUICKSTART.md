> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](research/CURRENT_STATUS.md) and its rebuilt report.

# Quick start

For readers, no GPU or data download is needed: start with the main README,
research findings, and the static evidence JSON files.

For execution, this repository is a research pipeline with external checkpoints
and datasets. Follow [the migration guide](handoff/MIGRATION.md) rather than
assuming a clone contains experiment artifacts.

## Read-only checks

```bash
python -m scripts.portability.preflight
python -m compileall -q models datasets planning scripts
```

The preflight reports missing paths and package discovery without launching jobs.
Package discovery is not an import, simulator, or GPU compatibility test.

## Tests

With a compatible research environment and restored assets/path variables:

```bash
CUDA_VISIBLE_DEVICES= python -m pytest -q tests/test_factorial16.py tests/test_expanded_robustness_suite.py tests/test_transition_geometry_followup.py tests/test_transition_subspace_audit.py tests/test_transition_subspaces.py tests/test_same_window_controls.py
```

Some tests intentionally validate real registered manifests and require restored
artifacts. Medium tests additionally require its prepared sample renders, smoke
checkpoints, and planning logs. See `tests/test_medium_preparation.py` and the
private preparation snapshot. Smoke planning uses tiny budgets to check execution;
its success rate is not a research result.

## Start a Medium run only after readiness and budget confirmation

```bash
# Example budget, not an assertion that 20 epochs has already been run:
bash maze_python.sh -m scripts.medium_training --id C7 --epochs 20 --gpu 0
```

The launcher checks a READY marker, S-work completion, and GPU availability.
On a new server, reconcile these guards with restored artifacts and the actual
scheduler before launching; do not fake completion files to bypass them.
