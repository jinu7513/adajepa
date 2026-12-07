> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Next decisive experiments, ranked after the results

No experiment in this file is launched. P3b new predictor training requires explicit researcher approval, as requested in the handoff. Expanded banks and planner evaluation also require an agreed budget. Estimates below are planning envelopes, not measured runtime promises.

|Priority|Question / protocol|Expected information gain|Estimated load and approval|
|---|---|---|---|
|1|Planner-derived reachable fixed bank for C6/C7/S7,50 new independent starts initially,64 candidates, matched H1/H3 goals; confirm with another preregistered cohort if useful|Tests whether C7 improves elite choices when coarse random proposals and H1 reachability confounds are removed|CPU replay generation + one idle GPU for frozen inference. Current9-model15×32×2h×2color frozen study took minutes; scaling is roughly linear but rendering/search can dominate. Reserve2GPU-hours maximum for a pilot, measure throughput and stop at cap. Budget approval before expansion|
|2|Frozen C6/C7 visual encoder × fresh Direct/Residual predictor2×2, matched schedules|Separates encoder-side accessibility from predictor parameterization better than post hoc rank/probe correlations|Four predictors per seed, three predictor initialization seeds preferred. First100-update timing-only pilot on one idle GPU; then agree total updates and GPU-hours. Do not launch without explicit training approval|
|3|Replicate C6/C7 and S7 joint training with additional seeds, or reuse future approved seed1 work|Tests whether key architecture/color schedule effects generalize beyond one jointly trained run|Full training + matched50-task deployments; substantially greater cost than frozen analysis. Explicit approval; current request does not authorize this|
|4|Energy-matched subspace sensitivity on the frozen models|Tests dependence on discarded changes; does not prove natural subspace usage or mediation|CPU projection + short frozen inference, no optimizer. Train/default PCA only. First verify one-step full-dimensional interfaces; do not jump to MPC. Defer until1/2 discriminate alternatives|

## Minimal expanded-bank protocol

- First specify a task goal reachable at the tested horizon using an independent reference rollout, then generate CEM proposals from the same start/history. Keep identical candidates for all evaluated models. Do not let each model choose its own test bank; either use a common reference proposal distribution or a documented union with equal source counts.
- Avoid using the exact goal-producing candidate as the only evidence of realized-cost quality. Keep it as a labelled calibration arm; primary decision test should include nearby useful alternatives and local perturbations.
- Preserve independent trajectories, full reset+prefix replay, paired render colors and all velocities/contact caches. Separate block movement/rotation from easy agent motion; report both native and auxiliary block-only physical criteria.
- Predeclare primary outcome: mean top5 physical-proxy regret, with task success as a separate secondary measure; C7−C6 and C7−S7 paired contrasts. Report H1/H3 separately and finite-bank feasibility. Broad Spearman is secondary because S0 demonstrates its weakness here.
- Proposed stopping rule: finish the fixed cohort or stop at the approved compute cap, not when a preferred confidence interval appears. Candidate branches are not independent observations. Use10000 start-bootstrap draws; if multiple primary contrasts, predeclare a family-wise correction or retain explicit exploratory status.

## P3b frozen2×2 specification

|Frozen visual encoder|Fresh Direct predictor|Fresh Residual predictor|
|---|---|---|
|C6 epoch5|A|B|
|C7 epoch5|C|D|

The primary comparison must use a **common, frozen action embedding and proprio path** from one documented shared reference in all four cells, with identical repeats/channel dimensions. This avoids confounding a visual-encoder effect with model-specific learned action/proprio coordinates. Freeze visual encoder, visual projector, shared action/proprio encoders and any other representation modules. Fresh predictor backbone/head/LN parameters are the only trained parameters. Verify parameter names and gradient masks before any optimizer step. If the current checkpoint classes cannot express these frozen interfaces cleanly, implement and review a small adapter first; do not silently fall back to co-adapted per-encoder action paths.

For each initialization seed, copy identical fresh predictor weights into Direct/Residual versions. Only the addition of the current visual/proprio latent changes; action output channels remain direct and excluded from prediction loss, consistent with the repository audit. Use fixed frozen encoder targets at the next frame, identical physical trajectories/color schedule/history3/action chunks5×2, hidden width/layers/heads, batch order, learning rate, optimizer and update budget. No inverse or SIGReg objective is needed with a frozen encoder. Any fixed covariance/scaling diagnostic is evaluation, not an added training loss.

Use a single predeclared training-color schedule for all cells; otherwise this is not an encoder×predictor factorial test. Record the schedule explicitly and evaluate held-out within-default/red targets, copy-normalized error, physical decoded transitions, and the same P/E finite-bank metrics. Track curves at fixed updates; do not compare each cell at an independently selected best validation epoch. Report both raw within-cell error and normalized metrics; a normalization does not make C6/C7 targets semantically identical.

Interpretation:

- C7 frozen visual features help both fresh predictor types: stronger evidence for encoder-side accessibility/compatibility, conditional on the common input paths and training task.
- Residual improves both encoders similarly: parameterization may account for a substantial portion.
- An interaction suggests co-adaptation, optimization or geometry compatibility; it does not uniquely establish causal mediation.
- Failure to fit a fresh predictor is not proof the original information was absent; inspect optimization/scale and uncertainty first.

## Optional P4 design

For each predictor compute `predicted_next - current`, even for Direct, then project only the visual increment into train/default top-k, its complement, or a random k-dimensional subspace. Reconstruct a full384D prediction; preserve proprio/actions and history interfaces. Include energy-matched random controls, identity/full-basis parity and a zero-change/copy baseline. Assess one step before repeated rollout before candidate ranking. Changed latent states can be off-manifold, and changing goal cost is a separate experiment. Closed-loop MPC is not authorized by this design.

## P5 continuation

No new checkpoints are needed for the already consolidated shared reference/e3/e5 comparison. The next additional training-time study should predeclare intermediate save points and fixed monitoring trajectories in an approved seed run. Existing e3/e5 cannot identify a transition time. Treat S0 as a shortcut negative control and S7 as a counterexample to universal same-window failure.
