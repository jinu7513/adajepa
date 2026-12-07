> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../research/CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../research/CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Server migration and recovery

## Before the exchange server closes

The destination SSH server is not yet known. Download the recovery files to a
laptop or other durable storage now; a tar file on the closing server is not durable.
The old server's local archive directory is recorded in the private handoff note
delivered with this work. Use that path as `<backup-directory>` below.

Run on your laptop, substituting your existing SSH alias and download directory:

```bash
mkdir -p research-recovery
rsync -avP OLD_SERVER:<backup-directory>/research_recovery_core.tar research-recovery/
rsync -avP OLD_SERVER:<backup-directory>/pusht_training_data.tar research-recovery/
rsync -avP 'OLD_SERVER:<backup-directory>/*.sha256' research-recovery/
rsync -avP 'OLD_SERVER:<backup-directory>/*.files.json' research-recovery/
```

Refresh the archives after S training and other active jobs finish, if possible.
Keep the earlier snapshot until the newer checksums are verified. Do not copy
SSH keys, tokens, or the old virtualenv as the recovery plan.

## Restore on the new machine

```bash
git clone --branch research/robust-world-models-handoff https://github.com/jinu7513/adajepa.git
cd adajepa
```

In the directory containing the downloaded archives:

```bash
sha256sum -c research_recovery_core.sha256
sha256sum -c pusht_training_data.sha256
mkdir -p restored
tar -xf research_recovery_core.tar -C restored
tar -xf pusht_training_data.tar -C restored
```

On macOS use `shasum -a 256 -c` instead. The code and data paths below are examples;
set them to your actual restored locations. `RECOVERY_ROOT` is a task-specific
variable, not a replacement for HOME.

```bash
export RECOVERY_ROOT=/absolute/path/to/restored
export ADAJEPA_PUSHT_DATA="$RECOVERY_ROOT/datasets/pusht_noise"
export ADAJEPA_INITIAL_CHECKPOINT="$RECOVERY_ROOT/initialization/pusht_visual_shift/checkpoints/model_latest.pth"
export ADAJEPA_TARGETS="$RECOVERY_ROOT/datasets/pushobj_eval/val_T/plan_targets.pkl"
export ADAJEPA_OUTPUT_ROOT="$RECOVERY_ROOT/artifacts/factorial16"
export DATASET_DIR="$RECOVERY_ROOT/datasets"
export ADAJEPA_MEDIUM_SOURCE="$RECOVERY_ROOT/datasets/point_maze_medium_states"
python -m scripts.portability.preflight
```

## Rebase metadata in a working copy

Historical manifests/configurations contain old absolute paths. Environment
variables fix central source defaults, not strings already stored in metadata.
Make a working copy of the restored artifacts before editing them; retain the
tar files and checksums as the original record.

Create a JSON mapping of old absolute prefixes to new absolute prefixes. Use the
longest/specific prefixes first conceptually: the rebase tool sorts them by length.
Include experiment outputs, data, initialization, and source roots separately.

```bash
python -m scripts.portability.rebase_metadata --root /path/to/working-artifacts --mapping paths.json
# Inspect the dry-run list before applying to the working copy.
python -m scripts.portability.rebase_metadata --root /path/to/working-artifacts --mapping paths.json --apply
```

The tool creates `.before_rebase` copies, never edits checkpoint binaries, and
does not silently replace registered code hashes. If code/protocol hashes differ,
record migration provenance and create a migrated execution record. Do not simply
disable checks to force old workers to run.

## Rebuild the Python environments

The upstream `environment.yaml` is a reference, not a guarantee of compatibility
with every new GPU/driver. Install a compatible PyTorch build and the recorded
research dependencies in an isolated environment; run CPU tests first.
The private Medium preparation snapshot includes `python_packages.txt`.

The tested old Medium setup used Python 3.10, MuJoCo 210, mujoco-py 2.1.2.14,
Cython 0.29.37, NumPy 1.26.4, d4rl 1.1, h5py, and local OSMesa/OpenGL libraries.
It accessed existing base packages via a `.pth` file. Do not reproduce that old
absolute `.pth` path on the new machine; install the needed packages afresh.

Set these for the portable `maze_python.sh`:

```bash
export ADAJEPA_MAZE_PYTHON=/absolute/path/to/maze-venv/bin/python
export MUJOCO_PY_MUJOCO_PATH=/absolute/path/to/mujoco210
export ADAJEPA_MAZE_SYSROOT=/absolute/path/to/local-opengl-sysroot
bash maze_python.sh -c 'import mujoco_py; print(mujoco_py.__version__)'
```

The sysroot contains locally extracted `usr/include` and
`usr/lib/x86_64-linux-gnu` from OSMesa/OpenGL development/runtime packages.
Recreate it for the new OS; do not assume old binary libraries are portable.
No root-level changes to a shared training environment are required by this design.

## Medium recovery and validation

Regenerate paired images from the small state/action source if the large image
bank was not copied. `prepare_medium --smoke` checks physics and renders the
small train/validation sample used by the smoke workflow.

```bash
CUDA_VISIBLE_DEVICES= LP_NUM_THREADS=2 bash maze_python.sh -m scripts.prepare_medium --smoke
```

Launch full render workers with non-overlapping `--worker` indices and the same
`--workers` count. The supplied finalizer expects the old two-worker tmux names;
adapt its monitoring to the new launch method. Restore/recreate the smoke
checkpoints and planning logs before running `tests/test_medium_preparation.py`.
Only publish a new READY marker after checking the actual full image bank.

## Resume decisions

- First inspect S0/S7 stored checkpoint metadata. A partial epoch is resumable,
  not a completed model.
- Reconcile completed deployment cells against identities before scheduling missing cells.
- Start one worker per reserved GPU. Old session names do not constitute ownership.
- Medium 20 epochs remains a proposed budget; the launcher requires `--epochs`.
- Medium visual corruption/layout evaluation is prioritized. Mass/damping and
  the deferred PushT seed1 runs must not silently take precedence.

The original source snapshots remain available if the portable branch and a
historical execution differ. Preserve both and document the migration boundary.
