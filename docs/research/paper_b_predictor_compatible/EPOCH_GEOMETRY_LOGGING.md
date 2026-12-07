> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Epoch checkpoints and training geometry

Added December 2, 2026. This is monitoring infrastructure, not a new result or a change to the training objective. Active GPU trainers were not interrupted.

## Preservation

New research-track trainer processes preserve every **completed** epoch when the save interval is one epoch. `training.archive_every_epoch` defaults to true for research tracks; explicitly set it false to restore the configured `checkpoint_epochs` retention filter. The evaluation protocol still uses its originally specified checkpoints (e.g. S6 epoch5); retaining extra checkpoints does not authorize choosing a better epoch using red results.

Already resident trainers cannot hot-load this change. A separate CPU watcher pins their atomically replaced `model_latest.pth` inode, reads its epoch/partial-batch metadata, and hard-links completed snapshots into `epoch_archive/epoch_NNN.pth`. A partial training checkpoint is never relabeled a completed epoch. Existing archives are immutable: a conflicting identity produces an error, not an overwrite. On restart the watcher discovers numbered checkpoints as well as latest. Hard links avoid duplicate physical storage; they are not an independent disk backup. An already overwritten old epoch cannot be recovered.

The initial capture recovered **Medium D7 epoch3**. D0 and S7 latest files were partial snapshots at watcher startup, so earlier completed epochs were unavailable. See the live status for subsequent captures. Polling is every5seconds; this is best-effort capture for resident processes, not a guarantee against a server outage or a checkpoint overwritten between polls. New-process epoch retention removes that polling dependency.

## Fixed diagnostic protocol

CPU-only inference in a separate process, two PyTorch/BLAS threads, one analysis at a time per watcher. Model eval mode, no optimizer/adaptation, no access to training-process RNG state. GPU memory is not allocated. Training batches, losses, learning rates and checkpoint-selection gates are unchanged; the sidecar does use host CPU, RAM and disk I/O.

- 256 fixed TRAIN windows per environment, seed20261202; same physical episode/start pairs for default, blue and green. Never red-based model selection.
- Source window length `(num_hist+1)*frameskip`, action chunks follow the training concatenation convention. Predict the final next state from the observed history. Input and diagnostic target use the same fixed color, even for C training. This measures common same-color dynamics, not the C training cross-color loss.
- Pool visual tokens only. Proprio and action are predictor inputs but not included in the reported state spectrum.
- State `z_t`, observed `z_(t+1)-z_t`, and predicted `z_hat_(t+1)-z_t`: centered sample covariance eigenvalues, total variance, mean squared norm and covariance-entropy effective rank. This uses squared singular values, not singular-value entropy. Constant matrices have rank0 by explicit convention.
- Top-k variance fractions and `R(k)` for k1,4,8,16,32,64,128. R projects **uncentered transition energy** onto the current checkpoint's TRAIN state PCA basis. State/transition centering and mean offsets are kept distinct.
- Predictor MSE, copy-current-latent MSE, predictor/copy ratio and prediction/target-variance ratio. Near-zero denominators are null, not invented finite gains.
- Principal angles and mean squared sine between each epoch's state subspace and the previous **available** epoch, within each color. Gaps are explicitly recorded. Near-degenerate eigenspaces can rotate; drift is descriptive, not a proof that task information changed.

With256 samples, centered sample rank is at most255 even for384-dimensional latents. Effective rank is cohort-size dependent. These are descriptive training-cohort diagnostics: they do not replace held-out physical/action probes, cross-color transfer or deployment. Lower latent MSE can result from changing encoder targets. Geometry alone does not establish predictor compatibility or physical accuracy. Historical probes with different sample sizes are not directly comparable.

## Artifacts and operation

For each registered run:

- `epoch_archive/epoch_NNN.pth`: immutable private snapshot.
- `geometry/epoch_NNN.json`: complete per-color spectrum, metric definitions, sample episode/start/source IDs, checkpoint/config/analysis SHA256 identities and predecessor epoch.
- `geometry/epoch_NNN.npz`: private features and PCA bases for later plotting/probes.
- `geometry/metrics.jsonl`: compact per-epoch metric history; individual JSON files are the authoritative completion markers.

On this server, watchers are tmux sessions `epoch-geometry-medium` and `epoch-geometry-pusht`. Their status and analysis logs are under `${ANALYSIS_ROOT}/epoch_geometry_20261202/{medium,pusht}`. Medium watches existing authorized D0,D7,S7 and queued C7,S0,C0 under `${MEDIUM_ROOT}/outputs/epochs20`. PushT watches the prepared S6 run under `${FACTORIAL_ROOT}/paper_b_s6_seed0/S6`; **watching does not start S6 training**. No historical experiment is relaunched. Geometry errors retry after an hour and remain visible in the watcher status and per-checkpoint log.

To register a future run, use its training Python environment and matching project source:

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python /path/to/scripts/epoch_geometry.py \
  --project /path/to/live/project --runs /path/to/run1 /path/to/run2 \
  --state /path/to/private/watcher-state
```

The state directory lock prevents duplicate watchers using that state directory. Do not create a second watcher for the same runs under a different state directory. Keep run/checkpoint/geometry paths private; publish reviewed aggregates and figures only. Preserve archived weights during migration along with configs and the fixed cohort metadata. A new arbitrary run needs registration; this is not an unbounded scanner of every historical output.

Validation: tests cover partial exclusion, atomic latest replacement, idempotent capture, conflict preservation, centered covariance entropy, offset-independent rank, uncentered transition energy, null denominators, and copy/predictor reference errors. Live CPU smoke analysis completed successfully on preserved Medium D7 epoch3: all three colors have256 identical physical windows,384-dimensional pooled visual features and finite metrics. The first record has no subspace predecessor. This validates execution, not a learning-trajectory conclusion.
