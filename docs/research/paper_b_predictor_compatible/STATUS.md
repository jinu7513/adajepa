> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Historical audit log — superseded execution status

Use [CURRENT_STATUS.md](../CURRENT_STATUS.md) for the December5 audit. The dated entries below preserve prior evidence. In particular, statements that no fixed Medium checkpoints exist or that deployment seeds are only queued are obsolete.

# Five deployment seeds registered — December4,2026

[Protocol and queue snapshot](../pusht_deployment_seeds_2026-12-04/README.md). Existing joint D0/D7/S7/C7 epoch5, fixed training seed0, default/red CEM predictor-adaptive ON,50 tasks per evaluation seed100–104. Eight completed seed100 cells verified and reused;32 new cells queued without preemption. Eight tests and two CPU Hydra resolution checks passed.250 evaluation instances per model/color cover230 unique segments from217 source episodes, so retain task overlap in uncertainty. No new training; C7 fresh-predictor deployment remains separate and unregistered.

# Medium red diagnostic complete — December 3, 2026, 22:44 EST

[Paired validation report](medium_red_validation/REPORT.md): D0/D7/S7 completed epoch20; fixed hashes match retained geometry records. On 256 matched, disjoint validation episodes, default/red prediction-to-copy MSE ratios are D0 0.01182/24.11684, D7 0.01193/56.93218, S7 0.02778/3.67999. All red values exceed copy baseline; these are visual-latent diagnostics, not physical readouts or CEM success. CPU inference completed in 285.2s; six cached-array metric checks passed. C0/C7/S0 training keeps all GPU reservations. CEM was not launched or queued by this diagnostic; S6 and additional training remain unchanged. Earlier snapshots below are historical.

# Mechanism follow-up complete — December2,2026,19:04EST

[New report](../paper_b_frozen_predictor_mechanism_2026-12-02/REPORT.md) and [operational snapshot](../paper_b_frozen_predictor_mechanism_2026-12-02/operational_snapshot.json). Approved CPU endpoint replay completed in39.7s; no new GPU/training/deployment. All6redpaired comparisons reduce readout-weighted error while physical error rises through reduced decoder-error cancellation. Oracle and original-joint action/cost controls completed; fresh-predictor bank remains missing.13tests passed. Medium reservations unchanged, no fixed checkpoint; S6still prepared.

# Verified continuation — December 2, 2026, 18:45 EST

Local and remote branch HEAD were both accaae2734554f19b72c3cf9e13f3dc3c36e7278 at entry. No reset, training interruption, duplicate worker, new daemon, or GPU launch. [Live audit](live_audit_20261202_1845.json) records the current evidence; earlier snapshot below is historical.

Completed: S6 implementation/manifest inspection and five focused tests; frozen predictor 12/12 completion markers, 10000-update metrics, and marker-referenced checkpoint hashes reverified. The marker hashes checkpoint_latest.pt, not predictor_step10000.pt; both exist, but they are different serialized payloads. Three seeds remain predictor initializations only. New CPU [TRAIN-color readout analysis](pooled_readout/REPORT.md) completed for D0/D7/S7/C7; combined focused tests 7 passed.

Running: Medium D0 on GPU1, D7 on GPU0, S7 on GPU2. Actual compute PIDs 4059033/95909/105686 and worker reservation locks agree with queue state. C7/S0/C0 remain queued. No fixed Medium epoch5/10/15/20 checkpoint exists; mutable latest files are not final models and were not hashed as such. Medium evaluation JSON remains an unvalidated template.

Prepared: S6 seed0/five epochs plus default/red CEM ON only; manifest/execution protocol unchanged, no checkpoint, ready_waiting_for_idle_gpu. No S6 waiting daemon was registered. Legacy adaptation/evaluation worker processes also remain alive with their own locks; they were not restarted or terminated. Reservations must be rechecked before future S6 admission.

Unresolved: S6 matched residual control, Medium matched fixed-checkpoint assessment, pooled-readout regularization sensitivity and pooled validation objective, predictor use of the newly readable information, and planning consequences. Added joint-training seeds and S7/C7 fresh predictors remain unlaunched pending explicit compute-budget approval.

---

# Live audit snapshot — December 2, 2026, about18:15 EST

Host IESuper4. Worktree /home/jinwoo/adajepa-paper-b; branch research/paper-b-predictor-compatible; base b382b044e1288e3da70497e12dae257bce391282. audit_manifest.json records sources and checkpoint identities. Earlier GitHub status paragraphs are historical.

Completed: read-only audit; isolated S6 manifest and bounded runner;5 focused tests;12/12 frozen-predictor fits verified using completion markers and final10000-update metrics. S7 OFF remains complete (default90%,red74%). No independent joint training seeds completed beyond originalseed0 were identified in the active registry.

Running: Medium D0 GPU1 (epoch4), D7 GPU0 (epoch3), S7 GPU2 (epoch3). Queued C7/S0/C0. All3 GPU reservations occupied despite instantaneous0% samples. Only mutable model_latest checkpoints exist; no fixed5/10/15/20epoch checkpoints at this audit. No evaluation success claimed for Medium.

S6: no existing S6 model_5 checkpoint found in the active factorial output tree. Prepared output paper_b_s6_seed0/S6. Run attempt acquired no training budget: admission lease was occupied, returned ready_waiting_for_idle_gpu. No waiting daemon was added and no active training was interrupted. Run the documented command once a reservation becomes available; it rechecks locks and compute PIDs.

Unrun: pooled-TRAIN-color readout extension, Medium full checkpoint evaluation, additional corruption seeds, new joint training seeds and new S7/C7 fresh predictor fits. Design/preparation is not execution. No new deployment results were produced in this turn.
