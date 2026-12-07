> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# AdaJEPA mechanistic analysis handoff

> **Later interpretation clarification:** The researcher’s hypothesis concerns useful directions and predictor-compatible organization, not universally smaller rank or sufficiency of top16 variance PCs. The top16 result does not refute that broader hypothesis. Current emphasis is domain randomization, with D7→S7 primary and S7→C7 additional. See [the current direction and focused comparison](../domain_randomization_2026-12-02/README.md). Numeric results below retain their original protocol.


Read `MECHANISM_REPORT.md` and the attached figure/CSV bundle before proposing a new loss. All claims are exploratory, one training seed.

- New verified S7 CEM adaptive-ON deployment: default47/50 (94%), red38/50 (76%). C7 red42/50 (84%). Matched50-task C7−S7 difference+8pp,95% bootstrapCI[−2,+20]pp; no universal cross-window necessity claim.
- P1 completed on15 identical starts×32 candidates, default/red,H1=5/H3=15 simulator controls: S0/C0/C5/C6/C7/D7/S7. Additional C4/D6 frozen runs complete same-loss residual pairs. Native stage0 visual+proprio objective, not visual-only. No adaptation in these diagnostics.
- Physical regret uses a clearly labelled proxy derived from evaluator thresholds; actual success/state-distance also recorded. H3 contains the exact goal candidate, so all32 is primary and exact-goal-excluded sensitivity is essential. Constant copy/no-action costs have undefined ranks; stable-sort selection is an artifact.
- C7 red H3 all32 regret0.212 vs C5=2.019,C6=0.706,S7=0.670,D7=6.656. C7−C6 CI includes0. In H1 C7=14.714,C6=10.643,C5=8.438: no general decision-ranking dominance.
- D7 red H3 exact-goal-excluded realized E regret0.141 versus predicted P6.568: predictor/decision mismatch, not evidence of universal encoder collapse.
- S0's apparently strong H3 native rank is carried by proprio: exact-goal-excluded native/proprio regret1.046, visual-only17.117. Broad Spearman is not sufficient.
- P2 paired default/red color-mean variance fraction: S0=96.20%,C7=0.12%,S7=5.32%; state×color interaction fractions S0=1.90%,C7=0.73%,S7=17.25%. State-index main effects are not exclusively physical information.
- Train/default-only PCA,3-fold train-trajectory CV,128 validation windows/21trajectories: red block-position EuclideanRMSE C7 top16=47.01px/full=15.33px; C0=26.56/25.25px; S7=57.66/80.51px. Constant81.77px. Useful transferable information is not demonstrably confined to top16; full readout improvements do not prove planner use or mediation.
- S0 default R16≈0.997 and rank≈1.42 coexist with red observed-delta action readout no better than constant. Its1974px red full linear position error is unbounded extrapolation, not literal deployed physical error. Do not equate this with absence of every nonlinear physical code.
- C7 H1 response oracle repair lowers regret14.714→2.663; center repair14.742. C7 H3 response repair barely helps. D7 H3 response repair worsens to53.236 with huge uncertainty: removing one MSE component need not improve decisions. These true-future diagnostics are not deployable and are established prior art (Min et al., arXiv2610.05550).
- Same-loss residual additions: C4→C5 red H3 regret change+0.980[+0.190,+1.923]; C6→C7−0.495[−1.137,+0.038]; D6→D7+3.097[+0.926,+5.660]. HighR16/lower latent loss are not a universal route to good choices.
- P5 reuses shared pretrained reference and S0/C0/C7/S7 epochs3/5; reference is not branch epoch0. S7 e3→e5 red normalized prediction improves while decoded block-motion RMSE slightly worsens. Sparse snapshots cannot locate learning transitions.

Most defensible paper direction: an analysis of when appearance-robust physical information survives joint encoder–predictor learning, and when that information is converted into useful predicted decisions. Show encoder accessibility, conditional dynamics, native metric and decision failures separately; preserve counterexamples prominently. Do not claim a novel diagnostic method, universal residual–inverse synergy, or low-rank causality.

Smallest next test: a predeclared, reachability-matched local/planner-derived bank for C6/C7/S7, with more independent starts and top5 quality as primary. To isolate encoder geometry from residual architecture, propose a frozen C6/C7 visual encoder×fresh Direct/Residual predictor2×2 with common frozen action/proprio paths. No new training has been launched; this2×2 requires researcher approval. Medium remains READY but research training not started.

Outputs: `/home/jinwoo/adajepa-visual-robustness/reports/mechanism_analysis_20261202_v1/`. Start with `MECHANISM_REPORT.md`, `P1_paired_CI.json`, `P2_uncertainty.json`, `P3a_candidate_quality.json`, and `NEXT_DECISIVE_EXPERIMENTS.md`.
