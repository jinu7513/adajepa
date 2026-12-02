# Start here: continuing the research on another SSH server

This document is intended for the researcher and a new Codex session with no chat
history. The repository and private recovery archives together are the handoff.

Latest analysis: [mechanistic report and all figures](../research/mechanism_analysis_2026-12-02/README.md), including [hypothesis revision and the unlaunched frozen2×2 study](../research/mechanism_analysis_2026-12-02/HYPOTHESIS_REVISION_AND_ENCODER_PREDICTOR_STUDY.md). The earlier December2 snapshot remains historical.

## Read first

1. `AGENTS.md` and [STATE.md](STATE.md): current intent, completed work, queues.
2. [Experiment protocol](../research/EXPERIMENTS.md): model numbering and controls.
3. [KNOWN_ISSUES.md](KNOWN_ISSUES.md): invalid measurements and migration traps.
4. [MIGRATION.md](MIGRATION.md): restore artifacts and configure paths.

## First actions on a new machine

- Identify which recovery archive was actually downloaded and verify its SHA256.
- Inspect the archive timestamp. Some training/evaluation was still running when
  this snapshot was captured. Later snapshots, if available, take precedence.
- Restore code, initialization, checkpoints, data, and metadata before starting jobs.
- Run `python -m scripts.portability.preflight` with your path variables configured.
- Inspect GPU occupancy and restored checkpoint epochs/optimizer steps.
- Reconcile completion markers with checkpoint/target hashes. Do not count a log
  or checkpoint filename alone as proof that a stage completed.
- Restore Medium renders from a later copy or regenerate them from the small
  source-state archive. Rerun smoke tests before declaring the environment ready.
- Ask for the intended epoch budget if Medium training has not yet been approved;
 20 epochs was a proposal, not an executed run in this snapshot.

## Do not automatically restart

Historical tmux sessions and process IDs belong to the previous server. Do not
recreate every old session. The previous GPU0/2 seed1 workers were intentionally
deferred for Medium; they must not race the Medium work. The old watchdog also
contains server-specific Codex/VSCode assumptions and is not a migration launcher.

## Research priorities

1. Finish/reconcile existing PushT evaluation and S0/S7 controls.
2. Verify the completed Medium preparation on the current machine; then run D0/D7/C0/C7 after S training.
3. Medium evaluation: image noise/blur/occlusion and layout changes. Keep these
   distinct: layout changes affect routes and collisions as well as images.
4. Resume deferred PushT seed1 replication when resources allow.
5. Explain C7 through action-relevant prediction, candidate-action ranking, and
   contact behavior. Do not force a positive interpretation of every ablation.

## Prompt for the next Codex session

> Read AGENTS.md and docs/handoff/START_HERE.md. This is a continuation of an
> AdaJEPA robustness study. First inspect restored artifacts and current processes;
> do not launch training yet. Reconcile STATE.md against newer completion markers,
> identify missing data/dependencies and invalid old analyses, and report the next
> safe steps. Medium visual robustness is the current priority;20 epochs is still
> proposed unless a newer instruction confirms it.
