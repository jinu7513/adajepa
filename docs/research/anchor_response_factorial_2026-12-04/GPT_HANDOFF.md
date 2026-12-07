> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Paper B continuation: anchor calibration and response must be separated

Latest user question: **When does accurate action-conditioned prediction in latent space translate into reliable goal-conditioned decisions under appearance shifts?**

Read RESULTS.md and PROTOCOL.md here, not all history. Active branch research/paper-b-predictor-compatible. Inspect actual HEAD before changes. Existing joint seed0/epoch5 D7/S7/C7 only; no fresh predictor, new simulation, GPU inference or deployment. TRAIN-only default256/mixed256 physical readouts exactly reused. True physical goal supplied for diagnostic rescoring. All B/C/D and contact neutralizations are oracles.

A=predicted anchor/response, B=true anchor/predicted response, C=predicted anchor/true response, D=true both. Reference recorded action0, not zero action. H1 fivecontrols,32candidatepool,15starts. H3 fifteencontrols, primary31pool excludes exact-goal0 but uses it as reference; all32 sensitivity. Histories/initial states/goals match H1, but only2/32 action prefixes match, and15/15starts have reachable H3 candidates versus7/15atH1. Not independent replication or isolated horizon effect.

S7 red H1 top5 regret:
- default256 blockXY A2.233/B0.100/C1.948/D0; mixed A2.935/B0.084/C2.642/D0. Supports anchor bottleneck for this objective/reference.
- default256 combined A16.140/B8.885/C2.498/D0; mixed A25.156/B4.627/C9.829/D0. Both errors matter; mixed interaction A−B−C+D=10.700[2.770,19.095].
- Preserve adverse mixed−default combined A+9.016[0.248,19.845]. Under B difference−4.258[−8.407,−0.916]; under C+7.331[1.629,13.960]. Paired15startconditional exploratory intervals, not encoder-seed replication.
- Do not claim all combined metrics worsen: A top1 regret32.037→20.744 improves. Block anchor RMS69.11→58.21px also decreases despite worse A block ranking; goal-relative direction matters. Agent anchor RMS44.98→56.99px increases.

Goal-pair identity verified. For mixed S7 red H1 blockXY, chosen-versus-true-best mean true gap+7.004 is predicted−6.898; anchor contribution−8.623,response−3.766,interaction−1.514. These selected-pair terms are not the same quantity as top5 repair gains. XY algebra valid; wrapped-angle pose costs use numerical factorial decomposition.

No-contact negative control:176pairs/7eligibleH1starts; mixed S7 red falseblock RMS11.57px. About58.7%point toward truegoal,50.6%appear to improve cost relative to predictedanchor (equal-start means). Neutralizing falseblockXY worsens mean blockXY top5 regret4.698→6.137 on eligible starts rather than consistently improving. Cannot call false response the dominant failure cause. Physical ties among noncontact endpoints are not genuine ordering errors. H3only1eligiblecase/22pairs, no confidence/generalization claim.

H3 S7red31pool top5: default combined31.985/B0.355/C2.171; mixed2.095/B0.176/C2.018. Different goal/reference/action/reachability structure prevents a simple H1→H3 causal inference. Oracle anchor especially privileged because true reference is goal.

Completed CSVs, plots, paired bootstrap, tests, provenance and report. Exact legacyH1 computations reproduce previous results and selectionweights; newfloat64truecosts shift regrets by≤8.72e−6. Four numericaltests pass; XYidentity residual≤7.04e−13; oracleDregret≤3.56e−15. No checkpoint/gate changes, queue mutation, retraining or emails. Native visual+proprio planning and fresh predictor analyses remain distinct. Further operational status requires live audit.
