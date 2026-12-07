> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../research/CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../research/CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Frozen-predictor mechanism completed — December2,2026,19:04EST

[Report](../research/paper_b_frozen_predictor_mechanism_2026-12-02/REPORT.md) · [short handoff](../research/paper_b_frozen_predictor_mechanism_2026-12-02/GPT_HANDOFF.md).

- All12fits and checkpoint identities reverified; approved CPU-only endpoint replay completed39.7s. No new training/GPU/deployment. Aggregate CPUfloat32vs originalbf16differences≤0.213%.
- Main negative result: Residual RED weighted XYprediction-versus-actual error decreases in all6paired fits, despite worse decoded true-physics error. Exact decoder cross term explains reversal: C6weighted519.19→267.70px²,cross−713.01→−140.22; C7weighted144.45→63.18,cross−191.81→−50.96. This contradicts the proposed sensitive-error increase for the tested decoder.
- Smaller disjoint-trajectory red-oracle decoder reverses physical ordering; diagnostic, not zero-shot. Fresh-predictor action banks/planning remain missing. Original-joint15startaction/costbridge is separately reverified; no causal bridge is inferred across cohorts.
-13tests passed;7figure pairs;27reusedCEMreference cells checked. D0baseline, adverse residual pairs and S0/proprio caveats preserved.
- MediumD0/D7/S7still running onGPU1/0/2; no fixed checkpoint at this snapshot. S6prepared, no launch/daemon. Added joint seeds/S7fresh predictor training remain unapproved. Existing jobs/checkpoints/queues preserved.

# Consolidated results and measured scheduling — December2,2026

[Full report and short handoff](../research/research_status_2026-12-02/README.md).

- Original16 default/red CEM/GD ON64/64 and SNP1/SNP5/L CEM ON48/48 complete. Refreshed expanded matrix136/320 seed0 (136/400 including80 deferred encoder-seed1 cells);147 unique completed cells including S0/S7.
- S7 pipeline including GD/probe complete; GD red37/50. First frozen-encoder×predictor four-cell initialization-seed0 study complete at10k updates. C7 red Direct→Residual latent/copy.143→.104 but blockXY12.00→14.36px; other initialization seeds continue.
- Medium D0 GPU1 and D7 GPU0 training. No active training was stopped. GPU2 completed C6 Direct seed1 (five of12 fits complete), then started `priority_s7_cem_off` exclusively before the next fit.
- Measured GD mean12.6% utilization; CEM has high bursts. Initial companion trial stopped because the utilization guard also applied after its peer finished. Fixed to check concurrent compute PIDs; interrupted attempt archived, not counted. S7 OFF is running exclusively on GPU2 at the report cut; no completed OFF rate yet.
- Current admission lease is loaded by GPU0's restarted queue; resident GPU1/2 legacy workers remain exclusive. Before future sharing on another GPU, inspect/restart only an idle worker with the matching lease protocol. Do not bypass active training locks.
- Live `${ANALYSIS_ROOT}/long_training_20261202/REPORT.md` and job completion markers supersede these static counts.

# Head/tail analysis complete — December2,2026

[Report and figures](../research/head_tail_tradeoff_2026-12-02/README.md). CPU-only reuse of audited caches; no new GPU allocation or deployment.

- C7 head16/tail368/full red block readout47.01/69.96/15.33px; observed-motion and action information also complementary. State variance head16=77.35%, realized candidate response capture64.90%; these are different energies.
- S7 default full block readout10.68px transfers poorly to red80.51px; head16 red57.72px. Full action readout still helps. A failed default-trained readout is not proof that physics is absent.
- Nine-model metric sweep: default10fit/5held-out starts per fold,3folds, H3 goal-excluded31candidates. Selected calibrated head/tail scores do not reliably improve C7/S7. No universal k or weight established; scalar score weighting is not new predictor training.
- Seven-model probes256train/128val windows,21valtrajectories; all readout tuning inside train. Six tests pass; hashes/native score anchors verified. Conditional uncertainty omits training/selection uncertainty.
- Previously authorized Medium/frozen-predictor queue continues. Inspect live `long_training_20261202/REPORT.md`; earlier snapshots below are historical.

# Color Wasserstein completed; long training authorized — December2,2026

[W2 report](../research/color_wasserstein_2026-12-02/README.md) · [Training protocol/status snapshot](../research/long_training_2026-12-02/README.md).

- W2 measured on8models, matched128validation windows/21trajectories, train-only pooled-color PCA,k3/16/64/128/full. Full red/default normalized state W2:D7 1.110,S7 .957,C7 .183. Include paired-state and offset controls; low distribution shift is not sufficient evidence of useful information.
- User explicitly authorized idle-GPU long training. Medium data revalidated12,400arrays; D/S/C0,7 seed0,20epochs each registered. GPU1 is training D0. GPU0 queue waits for existing S7 work without preemption.
- GPU2: shared frozen C6/C7 cache completed243seconds,100-update pilot passed, first fresh Direct predictor fit running.12fits total (2encoders×2predictors×3initialization seeds),10,000updates each. Full encoder training seeds remain unchanged.
- Existing S7 OOD finished: SNP1 41/50(82%),SNP5 34/50(68%),L39/50(78%). Fixed50tasks,CEM,adaptiveON. Separate from new training.
- Live queue: `${ANALYSIS_ROOT}/long_training_20261202/{REPORT.md,dashboard.json}`; snapshots here are not live. Medium `preparation/status.json` now records training_started=true. Historical READY.json records readiness, not current execution.
- Shared per-GPU locks prevent overlap; waiting S7 OFF worker was restarted with the same lock protocol. Earlier launch prohibitions are superseded only for the registered budgets. No duplicate workers or unrelated expansion.

# Subspace follow-up complete — December 2, 2026

[Report and evidence](../research/subspace_geometry_followup_2026-12-02/README.md), [short GPT handoff](../research/subspace_geometry_followup_2026-12-02/GPT_HANDOFF.md).

- Nine frozen checkpoints; state/default PCA on256 common TRAIN windows; actual/pred effect bases default-only grouped3fold over15 independent starts. C4/D6 missing states extracted on CPU. No new model training or closed-loop runs.
- Residual pairs consistently increase state-PC capture of actual action effects, but C4→C5/D6→D7 remain adverse choice examples. C6→C7 red/H3 response cosine .512→.807; actual capture at16 .227→.649. H3 goal-excluded top5 regret .814→.405. S7 .389; its difference from C7 is unresolved.
- C7 H1 predicted-endpoint block readout full/top16/remove-top22.67/34.53/41.06px, separate864-train-state readout protocol. Useful tails remain. S0/S7 lack this auxiliary readout cache; existing P2 results stay separate.
-3A cached decomposition and3B H1 predicted-increment interventions complete. For fixed source/goal, their orthogonal top/tail rankings are mathematically identical (16,740 rows verified). Do not count them as independent causal evidence. H3 altered rollouts and P3b fresh-predictor training remain unrun.
-17 numerical/render/replay tests pass; hashes and native-cost parity recorded. Public derived tables/figures/scripts in the linked folder; private local caches remain under `${ANALYSIS_ROOT}/reports/subspace_geometry_followup_20261202/`.
- Separately authorized S7 SNP5 CEM adaptive-ON completed34/50(68%) at13:20EST. L running, SNP1 queued at this snapshot. GPU0/GPU2 jobs untouched. Medium full training remains unstarted. Check live status rather than treating this static cut as a dashboard.

# S7 SNP/L evaluation launched — December 2, 2026, 13:10 EST

- User requested S7 salt-and-pepper and L deployment. GPU2 worker `adajepa_s7_ood` runs SNP5 → real L → SNP1, each50 paired tasks, epoch5, CEM200/top30/10, horizon25/max20 replans, predictor-only adaptive ON. No new model training.
- Live status/results: `${FACTORIAL_ROOT}/same_window_ood_20261202/{status.json,report.md,results.json}`. Launcher: `scripts/same_window_ood.py`; targeted tests:5passed. Check live completion markers before reporting success; this launch entry is not a completed result.
- Same checkpoint and target identities as the D7/C7 references are validated; those references are reused in the comparison table. GPU0's existing S7 GD pipeline and GPU1 queues are untouched.

# Current interpretation and reading route

The researcher clarified the focus after the12:51EST analysis: domain randomization (D7→S7), with cross-window pairing (S7→C7) as an additional comparison. A compact **task-useful / predictor-compatible** structure remains an open hypothesis; failure of top16 variance PCs does not refute it. See [minimal context map](CONTEXT_INDEX.md) and [D7/S7/C7 analysis](../research/domain_randomization_2026-12-02/README.md). No new model training was launched for this update.

# Mechanistic evidence update — December 2, 2026, 12:51 EST

See the [new report and figure gallery](../research/mechanism_analysis_2026-12-02/README.md).

- S7 epoch5 is complete; CEM adaptive-ON default47/50, red38/50. GD remained pending at this evidence cut.
- C7 red42/50 versus S7 red38/50 uses identical targets; paired difference8pp,95%CI[−2,+20]. One training seed only.
- P1/P2/P3a frozen diagnostics completed; P5 consolidates9saved snapshots. C7's candidate-quality advantage is horizon-dependent; residual-only improvements are not universal.
- P3b fresh-predictor2×2 is designed but has NOT been trained. Explicit approval and an agreed update/GPU budget are required. P4 is deferred.
- Medium preparation remains READY, training_started=false. This publication starts no training or deployment.
- Public metrics/figures/code: `docs/research/mechanism_analysis_2026-12-02/`. Original local immutable bundle: `${ANALYSIS_ROOT}/reports/mechanism_analysis_20261202_v1/`.
- Subsequent live completions require a new verified snapshot; this document is not a live dashboard.

## Historical earlier December2 snapshot

# State snapshot — December 2, 2026

See the [detailed dated report](../research/REPORT_2026-12-02.md) and `evidence/snapshot_2026-12-02/snapshot.json`.

- Main deployments: 64/64; SNP1/SNP5/L CEM ON: 48/48.
- S0: training and all four default/red ON evaluations complete.
- S7: epoch 3 diagnostics complete; final epoch 5 and deployments pending at capture.
- Training geometry: eight checkpoints completed, including the shared pretrained reference; no branch-specific epoch 0 exists.
- Medium render bank READY, 1.24M frames; full research training not launched.
- Expanded planner/adaptive and C7 encoder adaptation queues wait on S7-related work. Seed 1 remains deferred.
- Local `s0_c0_training_geometry_followup` waits for S7 epoch 5, then measures it and regenerates local figures/report. It does not publish automatically.
- New local analyses are under `${ANALYSIS_ROOT}/reports/s0_c0_pca_20261202` and `reports/training_geometry_20261202`. December 1 recovery archives predate these results and S0 completion; refresh before migration.

## Historical December 1 scheduler snapshot

# State snapshot — December 1, 2026

Captured at approximately 21:49 America/New_York. This is not a live dashboard.
See `evidence/snapshot_2026-12-01/snapshot.json` for the exact export timestamp.
Later raw artifacts take precedence after their identities are verified.

|Workstream|Snapshot state|Authoritative artifact under factorial16|
|---|---|---|
|Original16 training|Completed, fixed epoch 5|`D0…D7/C0…C7/checkpoints`, `selection.json`|
|Default/red CEM/GD ON|64/64 complete|`deployment_all16/results.json`|
|All16 SNP1/SNP5/L CEM ON|34/48 complete|`robustness_suite_20261201/deployment/`|
|Frozen representation analysis|80/80 complete|`robustness_suite_20261201/analysis/`|
|Actual inverse-head audit|8 models×5 environments complete|`robustness_suite_20261201/inverse_head_audit/`|
|S0/S7|Training on old GPU2/GPU0|`same_window_controls/`|
|Expanded planner/adaptive matrix|Registered, waiting for earlier work|`planner_adaptive_multiseed_20261201/`|
|PushT seed1:D0/C0/D7/C7|Deferred; not trained|same matrix, `seed1/`|
|C7 encoder-only/both adaptation|20 new cells queued|`c7_encoder_adaptation_20261201/`|
|Medium|Data downloaded,9 smoke tests pass, full renders ongoing|separate Medium workspace `preparation/`|

The expanded matrix contains320 seed0 cells plus80 seed1 cells. Its cached
report can remain at107 completed while its worker waits; subsequently finished
CEM-ON OOD cells belong to the earlier queue and must be resolved before reporting
an updated union. Do not infer that a stale counter means work disappeared.

## Old scheduler topology (reference only)

- `adajepa_same_window_s0` / `adajepa_same_window_s7`: S training and their own
  default/red ON evaluations/probes. Held GPU reservation locks through stages.
- `adajepa_all16_snp_L`: missing CEM-ON noise/L cells on GPU1.
- `adajepa_s7_off_followup`: waits for S7's complete pipeline, then two CEM OFF cells.
- `adajepa_expanded_eval_gpu1`: waits for the old OOD queue and S7 OFF before
  acquiring the shared GPU1 reservation.
- `adajepa_c7_encoder_adaptation`: also waits, then competes for that reservation.
  No guaranteed ordering between these two waiting consumers; choose priority
  deliberately when restoring instead of launching both blindly.
- `medium_render0/1`: CPU rendering; `medium_preparation_finalize` checks completion.
- `research_recovery_backup`: local archive creation; files still require off-server storage.

Medium's full training has **not** been registered for automatic launch.
The prepared command requires an explicit epoch argument, readiness verification,
S completion, and an idle GPU reservation. Frozen source/data snapshots and
checkpoints matter more than reconstructing these old process names.
