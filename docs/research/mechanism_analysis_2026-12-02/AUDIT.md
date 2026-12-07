> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Audit before computation

Audit date: December 2, 2026, America/New_York. Publication worktree HEAD f762f2ada608034b7b06296f2d0a096f0a91a818. Live experiment source HEAD c95ed45179c39c96e8224442c8eb3f6acb01e5f3 with dirty tracked source/untracked analysis tools. Hash live source, not only commit. Public evidence snapshot: snapshot_2026-12-02, captured12:15:15-05:00, is historical. Latest local training_geometry and spectral_diagnostics supersede its S7-pending statement.

Read AGENTS, START_HERE, STATE, KNOWN_ISSUES, REPORT_2026-12-02, FINDINGS, EXPERIMENTS, CONTRIBUTIONS. Inspected counterfactual/effect_analysis/remeasure/probe_transition_subspaces/robustness_suite and objective/evaluator/rollout implementation.

S7 checkpoint5 and frozen analyses complete. At audit, CEM default47/50 complete, red/GD pending. Medium rendering READY,1.24M frames,9 smoke tests, research training not started. No new training authorized here.

|Analysis|Already done / valid artifact|Reproducible|Missing / cost / extension|
|---|---|---|---|
|Paired-color PCA S0/C0|reports/s0_c0_pca_20261202; feature caches + script|Yes, fixed-alpha and scaling sensitivity explicitly separate|Do not rerun as new finding; add grouped probes and complete balanced partition|
|Training snapshots|reports/training_geometry_20261202,9 snapshots now including S7e5|Yes, matched windows, tuned train-trajectory ridge|Join P5 evidence, no epoch0 claim|
|Six-model kernels and candidate ranking|reports/spectral_diagnostics_20261202;12 checkpoints|Yes; fixed bank, native-equivalent terminal visual+proprio; exact-goal removal sensitivity|No C5/C6; lacks full channel cache, oracle repair, Kendall/elites and complete paired CI|
|Corrected H1/H3 bank|factorial16/transition_geometry_followup/20261201_v2/full_h1,full_h3/bank|Contract live-shape-color-v2,hashes,15 starts×32 actions each|Reuse all bank images/states/actions; no new bank generation|
|Action-effect decomposition|counterfactual.py/effect_analysis.py; corrected v4 summaries|Visual mean-token errors valid; inherited legacy readouts in older outputs invalid|Extend established decomposition to native-cost weighted visual+proprio vectors; cite Min et al.|
|Full all16 physical probes|robustness_suite_20261201/analysis,corrected renders|Yes,default-only train basis|Join matched-pair evidence; new paired-color windows for C5/C6 only if needed|
|P1 oracle repairs|No complete equivalent full native channel artifact|N/A|Bounded frozen inference7models×2colors×2horizons; full token/proprio cache; then CPU scoring|
|P3a residual audit|Live VWorldModel.predict|Yes|Skip adds to visual AND proprio; action remains direct,excluded from JEPA loss. CKA only cross-model|
|P3b frozen2×2 training|Not run|Design only|Requires explicit researcher approval; do not launch|
|P4 projections|Not run|Design only|Defer until P1/P2 discriminate mechanisms|

## Objective audit

Planner config is create_objective_fn(alpha=1,base=2,mode=staged). CEM passes complete rollout and outer planning step. At step0 native staged objective selects terminal visual MSE + proprio MSE (full rollout length>1); an endpoint-only call at step0 takes the all-branch but its one-frame weight is1, numerically identical. Test this parity. Claims here apply to first-stage terminal fixed-bank choice, not all later staged costs or closed-loop adaptation.

PushT eval_state returns success using combined agent/block XY norm<20 and wrapped block angle<pi/9, plus raw7D state_dist. It does NOT define the previous squared threshold-normalized scalar cost. Explicitly label T=(position_norm/20)^2+(wrapped_angle/(pi/9))^2 a derived physical proxy; additionally report exact evaluator success and its state_dist. Do not present T as an exact native scalar task cost.

Original15-step bank includes the recorded goal-generating candidate; full bank is primary with feasibility quantified, and exact-goal-excluded pool is a separately labelled sensitivity. Never silently exclude perfect candidates.

## Exclusions and sources

No color-v1/stale-pose-v3/legacy state-stepping probe evidence. Existing full_h1/raw readout fields may inherit legacy fits: do not reuse those decoded fields. Reuse only verified bank images and valid visual caches as validation anchors; new inference is needed for proprio/token oracle scoring. Existing reports/checkpoints remain untouched; all new outputs here.

Prior art: https://arxiv.org/abs/2610.05550 (center/response, E/P ladder, oracle repairs); https://huguesva.github.io/blog/2026/world-models/ (simplified mode-selection theory, not a proof for these models). Neither diagnostic is claimed novel.

## Completion update

S7 CEM red completed during analysis:38/50, verified against final per-task logs and the same target hash as C7. Paired C7−S7 difference8percentage points,95%CI[−2,+20]. GD remained pending at report preparation. Medium status was reread from `/home/jinwoo/adajepa-point-maze/preparation/status.json`: READY, research training_started=false.

Completed P1 for7specified models; P2 reused5feature caches and added matched C5/C6 frozen features. Added frozen C4/D6 counterfactual inference to complete P3a matched-pair candidate coverage:9checkpoints total, no training. P5 consolidates9existing snapshots; its historical readout tuning is not relabelled as3-foldCV. GPU2 was released after inference.

A final CPU scoring review fixed a numerical-tie edge case in pairwise preference agreement and added uniform-tie expected regret/success. The initial inference source is preserved in `provenance/p1_at_inference.py`; endpoints/checkpoints did not change. CPU tables and validation were recomputed after the fix.
