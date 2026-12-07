> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Authorized long-training queue — December 2,2026

The researcher explicitly requested use of idle GPUs for PointMaze medium D/S/C0,7 and/or encoder–predictor separation. This supersedes earlier "do not launch" notes for these specified studies. Existing active work is not preempted. The earlier20-epoch Medium proposal is used as the concrete budget; the frozen study has the bounded update budget below.

## PointMaze medium

- Six models: D0,D7,S0,S7,C0,C7, training seed0,20epochs, batch32. Checkpoints5,10,15,20; no automatic MPC during training.
- D=default only; S=random color per window with identical input/target appearance; C=different source/target colors. Support default/blue/green; red is held out.0=direct base,7=residual+inverse0.1+SIGReg0.01.
- Same from-scratch SmallResNetGeM384D and ViT predictor configuration; no PushT visual weights reused. The prepared optimizer and loss settings are retained.
-3600 training trajectories/400 validation trajectories;291,600/32,400 sliced windows per epoch. All12,400 rendered arrays (1.24M frames) were rechecked on disk, including shape/type and disjoint split. Core source hashes match the previously smoke-tested preparation.
- Nine existing preparation tests and two new same-window tests pass. S tests verify three-color diversity with no input/target color mismatch and matched budget.
- Proprio contains full x,y,vx,vy. This is not a purely visual state-inference benchmark; future visual-shift interpretation must preserve this qualification.

At launch GPU1 began D0. GPU0 waits for the existing S7 pipeline, then takes the next eligible Medium job. Initial measured D0 throughput projects roughly24–25hours for20epochs of training batches, plus validation/checkpoint overhead; this is provisional, not a finish-time guarantee. Six jobs across three GPUs can span days. Checkpoint5 is available earlier. Check current `dashboard.json`, not this static launch paragraph.

## Frozen encoder × fresh predictor

|Frozen visual encoder|Fresh Direct|Fresh Residual|
|---|---|---|
|C6 epoch5|3 initialization seeds|3 initialization seeds|
|C7 epoch5|3 initialization seeds|3 initialization seeds|

-12 fits, seeds0,1,2 for **predictor initialization only**,10,000updates each,batch32. A separate100-update C6/direct seed0 pilot must pass first. These are not additional encoder-training seeds.
-8192 fixed TRAIN physical windows,1024 validation windows from21 validation trajectories, same pairs across encoders/colors. This is a bounded new cohort, not a full repeat of original joint training.8192 training windows are from8192 distinct trajectories.
- Frozen encoder features cached for default/blue/green; validation additionally red. Source/target training colors differ uniformly, with identical per-seed batch/window/color schedules in all four cells. Red never fits a target distribution or physical readout.
- Common frozen action/proprio encoders come from the original shared initialization checkpoint. Exact action/proprio feature equality is verified across both encoder arms and all colors. Encoder and shared-module weights remain unchanged during extraction; training loads cached tensors, so no encoder gradients or running-stat changes are possible.
- Fresh predictor initial weights are identical between cells at each initialization seed. Direct/Residual differ only by adding the current visual/proprio latent; action output is direct and excluded from the loss. A numerical test checks parity with native `VWorldModel.predict`, and another checks causal masking/no future-slot leakage.
- Native loss: mean squared error over384visual+10proprio coordinates and3teacher-forced next-state slots. AdamW lr5e−4, default weight decay0.01, bf16. No inverse/SIGReg term is applied to fixed encoder features. Main validation reports the last next-state slot, copy-/within-color-variance-normalized errors, action-shuffle sensitivity, and separate visual/proprio errors.
- Physical readout: fixed ridge alpha1 and common RMS, fitted on TRAIN/default next-state visual features to agentXY/blockXY/sinθ/cosθ. Keep this new8192/1024-window protocol distinct from prior128-window or864/270-window probes.
- Save metrics/checkpoints at100,1000,5000,10000updates; final checkpoints are not chosen by validation. Optimizer and RNG state are saved for inspected resumption. Failure is preserved and does not count as a completed fit.

GPU2 began feature extraction as soon as the S7 OOD worker released its lock. Extraction took243seconds. The100-update pilot passed, and the first10,000-update fit started.100 updates took about4.1seconds of optimizer-loop time, suggesting roughly7minutes/fit plus validation, I/O and contention;12 fits are initially a1–2hour estimate. `timing_note.json` clarifies a legacy timing-field label: cache extraction and initial validation are not in that100-update interval. After separation jobs, GPU2 can take remaining Medium work.

## Scheduler and continuation

Three workers share the original per-GPU flock paths. They also reject GPUs with any compute PID, rather than relying on a permissive memory threshold. Each job has a lock and status; GPU locks release between jobs. No duplicate job is deliberately launched. The previously waiting S7 OFF worker was restarted with shared GPU locking; no running evaluation child was interrupted. Expanded and encoder-adaptation evaluation queues retain their existing dependencies.

Live local folder: `${ANALYSIS_ROOT}/long_training_20261202/`. `REPORT.md`/`dashboard.json` refresh every30seconds. Per-job stdout is `jobs/<id>/run.log`. Medium outputs live in `${MAZE_ROOT}/outputs/epochs20/<model>/`; frozen study in `${FACTORIAL_ROOT}/frozen_predictor_2x2_20261202/`.

Before migration, inspect running processes and checkpoints. Do not blindly restart every historical tmux session. Registered JSON commands contain the current host's absolute paths; preserve them as provenance and regenerate/rebase a working copy for the new host. Shared GPU locks must use one common `FACTORIAL_ROOT`. Public queue sources provide environment overrides; do not point a second queue at different lock files for the same GPUs.

```bash
# Current host, registration is idempotent; it does not launch training itself.
cd "$MAZE_ROOT"
bash maze_python.sh -m scripts.long_training_queue --register-medium
cd "$ADAJEPA_ROOT"
python -m scripts.register_frozen_predictor_study --queue-root "$ANALYSIS_ROOT/long_training_20261202"
# Launch at most one queue worker per GPU after inspecting current tmux/process state.
# The existing current-host workers are already running.
```

Earlier reports correctly say training was unstarted at their capture time. Current `preparation/status.json` now records training_started=true; historical READY.json is a data-readiness artifact, not the current training status. Do not infer completion from a launch or from a partial learning curve.
