# Reproduction and operations
See [December 28 reference mismatch findings](REFERENCE.md) for backend controls, failed attempts and gate recovery.

Use the research checkout and server paths in common27.py. The native checkout, source models, V3–V5 archives, simulator assets and private task bank must be mounted. Run from this directory. Keep PLAN.md and freeze.json immutable.

```bash
./cpu audit.py
./cpu precision.py
./cpu paired27.py smoke
./cpu intervention.py test
./cpu offline27.py
./cpu inventory.py
./cpu health.py
./cpu results.py
./cpu snapshot.py
./cpu status27.py
```

CPU commands set low priority, a single thread and hide GPUs. Historical launch inputs live under ~/adajepa-visual-robustness/rep27. The OFF pilot requires its original private engineering assets for verification. A clean run creates them. The frozen precision design is written before intervention collection. A failed partial attempt is held for review. Physical task arrays are compared after deserialization because pickle tensor storage identifiers differ between processes.

GPU 0 uses the existing UUID and shared locks. The initial worker drains Cycle and P23. It inherited a legacy post-run check for only four model names. reconcile.py validates completed artifacts with the actual checkpoint path, retaining error records. It never launches a replacement rollout. The detached handover waits for that worker to exit, checks pinned commands from schedule.py prepare, admits the next block and runs start.sh. Do not start a second worker. Archived worker_initial.py records the legacy behavior. Jobs with a started marker are never blindly restarted. The latest owner, done and failed records take precedence over historical queue counts.

```bash
O="$HOME/adajepa-visual-robustness/rep27"
tmux list-sessions | grep pb27
tail -n 20 "$O/worker.log"
tail -n 10 "$O/handover.log"
find "$O/jobs" -name done.json -o -name failed.json
nvidia-smi
./cpu gate27.py verify
```

A blocked gate intentionally exits nonzero. The bank job runs gate27.py primary on the assigned device then ancillary panels separately. It compares the frozen CPU panel, when present, with reference BF-free float32 inference and reuses verified V5 caches. Repair uses the original features.py device and batch sizes. Reference tolerance is rtol 1e−7 and atol .002. Historical failures remain in manifest.csv and per-start residual files. A gate must match all pinned inputs and 153600 candidate-color evaluations with a seed-0 dry run before schedule.py block2 may add jobs. No S4 or S5 replication is reserved before that check. The intervention and secondary D4–D6 follow either the block or its failed admission. Pilot parity is checked again on GPU with full CEM settings before production.

In starts.csv n=32. sumA and sumE are candidate sums. D and R sum centered response energies. B is TRAIN radius squared. U_D divides sumA by D. Default self-comparison tracking is undefined. The pooled nonlinear metrics use weighted sums before division. runs.csv contains individual seed estimates, contrasts.csv separates rep12 from seed 0. The all012 rows are descriptive. gap means Red minus Default. Training-palette F uses the unchanged eight-source V3 probe. A seed-0 ON prefix is a verified replay control. Missing early seed-1 captures stay missing. Health uses one step of five raw frames and physical displacement bins below 1, 1 to below 10, and at least 10 pixels. Probes use the fixed prior ridge penalty, training data alone and held-out episode errors. Conditional intervals resample the 15 starts, 48 control clusters or matching source episodes with 10000 draws and seed 1215.

Additional commands are `./cpu redgoal.py`, `./cpu quick_health.py` for the original four runs only, `./cpu probe_stats.py`, `./cpu expansion.py`, `./cpu eligibility.py` and `./cpu sensitivity.py`. Eligibility uses private links to frozen checkpoints and writes only into the new workspace. An empty eligible-only contrast means at least one required cell failed or lacks a verified gate. No replacement seed or epoch is used. The separate metadata audit `./cpu preflight27.py` composes the S4/S5 configurations before admission without starting a trainer.

The detached pb27_monitor process refreshes after the first CPU health run, then every two hours while the worker is active. It publishes this dated directory only, under the shared publisher lock. Check ~/adajepa-visual-robustness/rep27/monitor.log, health.log and eligibility.log. A partial failure stays visible in the worker logs. The original validation error for Cycle or P23 can coexist with a revalidated done record.

Run `./cpu restart_audit.py` to inspect the retained prefix states. Use `bash monitor.sh once` for one complete refresh. The full GPU pilot reruns on an excluded engineering source before the fixed 100–104 rollout schedule. First execution difference is measured at the replan level. Physical error uses block-center distance and wrapped angular error.
