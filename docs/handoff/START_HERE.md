> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../research/CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../research/CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Latest continuation note — December2 authorized training

Read [the minimal context map](CONTEXT_INDEX.md). [Medium and frozen-predictor jobs are now authorized and running/queued](../research/long_training_2026-12-02/README.md). Inspect live queue/process/checkpoint state before restarting anything. Medium budget20epochs for D/S/C0,7; frozen2x2 uses3predictor initialization seeds and10,000updates/fit. Older "not launched/ask budget" wording below records the earlier snapshot and is superseded for these jobs.

# Start here: continuing the research on another SSH server

This document is intended for the researcher and a new Codex session with no chat
history. The repository and private recovery archives together are the handoff.

Latest analysis: [consolidated report and figures](../research/research_status_2026-12-02/README.md), including completed first frozen2×2 results, head/tail evidence and resource scheduling. Older unlaunched-study notes below are historical.

## Read first

For minimal context, start with [CONTEXT_INDEX.md](CONTEXT_INDEX.md) and follow only the route relevant to the task. Current scientific emphasis is domain randomization and predictor-usable structure, with D7/S7/C7 comparisons. The work list below is guidance for analysis, not authorization to launch training.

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

1. Use existing D7/S7/C7 evidence to study domain randomization and predictor-usable directions; start with the focused comparison linked in CONTEXT_INDEX.
2. Reconcile existing evaluation completion markers only when the task needs live status. Keep evidence-cut dates explicit.
3. Specify discriminating direction/basis controls before new training. The fresh-predictor study requires approval and a budget.
4. Medium visual robustness and deferred PushT seed replication remain future work. Medium20 epochs is still proposed; do not automatically launch it.

## Prompt for the next Codex session

> Read AGENTS.md and docs/handoff/CONTEXT_INDEX.md, then follow only the relevant task route. Current emphasis is domain randomization and useful representation directions that predictors can exploit. D7→S7 is the color-diversity comparison; S7→C7 tests additional cross pairing. Do not reinterpret the hypothesis as smaller rank always being better. Reuse validated caches and inspect source provenance before new computation. Do not launch new training without the required approval and explicit budget.
