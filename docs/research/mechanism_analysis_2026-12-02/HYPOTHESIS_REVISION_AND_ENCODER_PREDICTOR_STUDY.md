> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Revising the hypothesis and separating encoder from predictor effects

> **Later interpretation clarification:** The researcher’s hypothesis concerns useful directions and predictor-compatible organization, not universally smaller rank or sufficiency of top16 variance PCs. The top16 result does not refute that broader hypothesis. Current emphasis is domain randomization, with D7→S7 primary and S7→C7 additional. See [the current direction and focused comparison](../domain_randomization_2026-12-02/README.md). Numeric results below retain their original protocol.


**Status: analysis and experimental design, not a newly completed training experiment.** This note accompanies the [mechanistic results](MECHANISM_REPORT.md) and [figure gallery](README.md). It explains what the current evidence changes and what the proposed frozen-encoder study would actually test.

## 1. Does the hypothesis revision belong in the paper?

Yes, when it explains the scientific inference. Present the initial explanation, the diagnostic that challenges it, and the narrower explanation that remains testable. A paper need not reproduce every conversation or abandoned idea. It should preserve the negative observations that constrain its conclusions.

The distinction is between hypotheses generated using the current evidence and hypotheses tested against new evidence. Existing results are exploratory; a newly specified follow-up does not retroactively make them confirmatory. This distinction is discussed by [Nosek et al., The preregistration revolution](https://www.pnas.org/doi/10.1073/pnas.1708274114).

### A defensible revision in this project

|Initial explanation|Observation that challenges it|Revised claim / remaining test|
|---|---|---|
|Concentrating state and transition energy in a few leading PCs explains good control|S0 has very high R(16) but weak transferable action/physical readouts. C7 red block-position RMSE improves from47.01px at16PCs to15.33px with full latent.|Variance concentration is insufficient. Test which physical information survives, how action changes are predicted, and whether those predictions support useful decisions.|
|Residual improves predictor-compatible geometry and therefore planning|C4→C5 and D6→D7 worsen red H3 candidate regret; C6→C7's difference remains uncertain at15 starts.|Residual effects depend on the jointly trained representation, auxiliary losses and appearance schedule. Separate frozen encoder and fresh predictor effects before attributing the mechanism.|
|Cross-window pairing is necessary for color robustness|S7 achieves38/50 red CEM successes versus C7's42/50; paired difference+8pp has95%CI[−2,+20].|Cross-window pairing is associated with more transferable readouts in these models, but necessity or a reliable deployment advantage over S7 is unconfirmed.|
|Lower latent prediction error implies better physical action selection|C7's advantage depends on horizon; some oracle repairs reduce an error component while worsening decisions.|Evaluate prediction accuracy, native goal cost and physical candidate quality separately.|

The revised research question is:

> Under appearance shift, which physical and action-dependent information remains accessible in a jointly learned representation, and when can a predictor convert that information into useful planning decisions?

This is a **research question**, not an already proven explanation of every C7 result. A narrower working hypothesis is that C7 preserves information that is easier to transfer across colors and, in some candidate settings, easier to use for action-conditioned prediction. The fresh-predictor experiment below tests part of that hypothesis.

### Suggested paper organization

1. **Introduction:** visual robustness and the gap between latent loss/geometry and physical decisions.
2. **Controlled setup:** model bits, D/S/C appearance schedules, native planner, adaptation and task budgets; separate shape changes from appearance-only changes.
3. **Testing simple explanations:** low rank, R(16), color invariance and residual-alone explanations, with explicit counterexamples.
4. **Mechanistic localization:** encoder readouts → action-conditioned prediction → realized/predicted native costs → finite-bank choice. Credit established P/E and oracle-repair diagnostics to [Min et al.](https://arxiv.org/abs/2610.05550).
5. **Follow-up test:** the frozen encoder × fresh predictor study, only after it has actually run. Until then place the design in Discussion/Future Work.
6. **Limitations:** one encoder-training seed, small independent cohorts, exploratory contrast selection, changing learned targets, proprio and candidate-pool confounds.

A usable Results-to-Discussion transition is:

> We initially examined whether concentration of transition energy in leading state directions could explain robust planning. This explanation was insufficient: a concentrated representation could retain little transferable action information, while C7's physical readout benefited substantially from dimensions beyond the first16 PCs. We therefore distinguish accessible representation content, action-conditioned prediction, and decision quality. Their relationship remains conditional on appearance, horizon and the goal metric.

Do not describe the new hypothesis as preregistered or independently confirmed by the same observations that produced it. Preserve this dated report as the exploratory record, then specify primary comparisons and stopping rules before running new predictors or new-start banks.

## 2. Why the existing C6/C7 comparison cannot isolate the cause

C6 and C7 share cross-window training, inverse-action loss and SIGReg; C7 additionally uses residual prediction. During joint learning, both encoder and predictor can change. A better final C7 system could reflect:

- an encoder that preserves or organizes information more accessibly;
- a predictor parameterization that is easier to optimize;
- compatibility between the jointly trained encoder and predictor;
- or a combination, including scale and optimization effects.

Comparing the two final systems alone cannot distinguish these explanations. Simply connecting C6's trained predictor to C7's encoder is not a fair test: their latent coordinates need not correspond, and a mismatch can fail even if both representations contain useful information.

## 3. The proposed experiment: four fresh predictors

Let E6 and E7 be the epoch5 visual encoders from C6 and C7. Freeze their weights and train a new predictor from scratch for each cell:

|Frozen visual encoder|Fresh Direct predictor|Fresh Residual predictor|
|---|---|---|
|E6 from C6|A: E6 + Direct|B: E6 + Residual|
|E7 from C7|C: E7 + Direct|D: E7 + Residual|

The original trained predictors are not reused. “From scratch” refers to these fresh predictors, **not** to retraining the visual encoders or starting an entire world model from random initialization.

For a visual-only illustration, with h_t denoting the three-frame latent history and matching action history:

\[
\hat z_{t+1}^{\rm Direct}=f_\theta(h_t,a_t),\qquad
\hat z_{t+1}^{\rm Residual}=z_t+g_\theta(h_t,a_t).
\]

The target for encoder i is fixed throughout this fresh-predictor run:

\[
z_t^{(i)}=E_i(o_t),\quad z_{t+1}^{(i)}=E_i(o_{t+1}),\quad \nabla E_i=0.
\]

This removes the moving-target mechanism during the follow-up: the encoder cannot make prediction easier by discarding information as the fresh predictor learns. It **does not** make E6 and E7's targets identical; they remain different learned representations.

The actual repository predicts concatenated visual/proprio/action features. Its residual skip adds the source to visual **and proprio**, while action outputs remain direct and are excluded from JEPA prediction loss. The experiment must preserve this convention, rather than silently testing an image-only residual.

## 4. What stays fixed, and what is trained?

|Component|Primary controlled protocol|
|---|---|
|Visual encoder and visual projector|Freeze E6 or E7, including running/statistical state; eval mode|
|Action/proprio encoding|Use the same documented, frozen reference paths in all four cells; same repeats/dimensions|
|Predictor backbone, head and LN|New weights; these are the only optimized parameters|
|Inverse head / SIGReg loss|No new inverse or SIGReg optimization; their prior influence is already in the frozen encoder|
|Data and appearance schedule|Identical trajectory order, color pairs, histories and action chunks in all cells|
|Optimizer and budget|Identical LR schedule, batch size, updates, hidden size/depth and stopping rule|
|Predictor seeds|Pair initialization and batch order across cells; preferably at least3 fresh-predictor seeds|
|Evaluation|Identical held-out trajectories, physical candidate banks, default/red conditions and native objective|

Using each encoder's own learned action/proprio paths would confound a visual-encoder effect with those other paths. The common-reference protocol aims at a narrower visual-representation question. It also changes the interface relative to the original jointly trained systems, so it must be identified as a controlled follow-up, not a replacement deployment result. If compatibility requires an adapter, review it before training; do not silently introduce a trainable alignment module into only one cell.

For a matched predictor seed, copy the same initial backbone/head weights into Direct and Residual. The resulting functions at update0 are intentionally different because one adds the source. Compare learning curves and copy baselines as well as final scores. Faster optimization alone is a meaningful finding, but different initial prediction functions must not be hidden.

Removing inverse loss here does not mean inverse was irrelevant to C7. Its effect during joint training may remain in E7. Conversely, this four-cell study does **not** isolate inverse-loss synergy. Testing that would additionally require matched encoders without inverse (for example C4/C5), or a separately designed training factorial; that expansion is not launched.

## 5. What should be measured?

Predeclare the update budget, primary outcome and contrast family before fitting the four new predictors. Save curves at the same updates rather than selecting each cell's best-looking checkpoint.

1. **Fixed-target prediction:** one-step and autoregressive error, separately within default/red; compare to copy persistence and target variance. Raw MSE is meaningful within the same encoder, not a fair score across E6/E7.
2. **Use of action:** correct/current-action-shuffled/zero-action controls, candidate-relative response direction/amplitude and physical effect fidelity. Keep past history/proprio fixed.
3. **Physical accessibility:** train-only, capacity-matched readouts of observed and predicted changes; include block displacement/rotation and agent movement separately. Distinguish model failure from readout transfer failure.
4. **Common physical decisions:** P/E native goal costs, top5 physical-proxy regret, exact success and finite-bank feasibility on identical physical candidates. Use the same units across encoders; do not rely on raw cross-model latent MSE.
5. **Later closed-loop MPC:** only if fixed-bank tests are informative and with a separately approved, matched search/adaptation budget.

The realized E result is fixed for a given frozen encoder and goal metric; it provides a useful reference while its fresh predictor P improves. A better E but persistently poor P points toward fitting/prediction difficulty under this protocol. Poor E and P together leave an encoder/metric mismatch plausible.

## 6. How the four cells answer the question

Let M_A...M_D be a common physical error/regret measure, where lower is better.

- **Encoder effect with Direct fixed:** compare C against A.
- **Encoder effect with Residual fixed:** compare D against B.
- **Residual effect with E6 fixed:** compare B against A.
- **Residual effect with E7 fixed:** compare D against C.
- **Interaction:** `(M_D − M_C) − (M_B − M_A)` asks whether residual helps differently depending on the frozen encoder.

|Observed pattern|Supported interpretation|What it would not establish|
|---|---|---|
|C<A and D<B consistently|E7 is more useful/accessibly organized for both fresh predictor types under this protocol|A causal mediation path through low rank, or generality across encoder-training seeds|
|B<A and D<C similarly|Residual parameterization helps with either encoder|That encoder differences are irrelevant|
|Only D performs well|Encoder–predictor compatibility or an optimization interaction is plausible|That residual+inverse is universally synergistic|
|All cells become similar after enough updates|Original difference may involve optimization speed, co-adaptation, or other deployment factors|Proof that the original encoder representations are equivalent|
|Latent loss improves but physical choice does not|Prediction/metric/decision mismatch persists|A successful mechanism merely because training loss falls|

Multiple fresh-predictor seeds measure predictor-training variability conditional on two frozen encoders. They are not independent repetitions of the original C6/C7 encoder training. Generalizing an encoder effect still needs additional jointly trained seeds.

## 7. Execution status

No fresh-predictor training, new loss, Medium run or extra deployment was started for this publication. The design is ready for review. The earlier handoff explicitly requires approval before P3b GPU training; first agree the common input paths, training-color schedule, pilot timing and total update/GPU budget. See [the ranked next experiments](NEXT_DECISIVE_EXPERIMENTS.md).
