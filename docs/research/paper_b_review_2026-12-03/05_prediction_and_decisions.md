> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# 05. Action-conditioned prediction and fixed-bank decisions

The original joint predictors are evaluated on matched physical starts and candidate actions. This tests their existing encoder/predictor systems; it does not by itself establish that a new predictor can easily learn the frozen representation. D0 remains the deployment baseline but has no matched action bank in this audited bundle; missing D0 action metrics are not filled with another model.

## Action sensitivity versus actual correspondence

On the original red temporal diagnostic, correct/shuffled-action prediction-to-copy ratios are D7 4.382/6.106, S7 .172/1.609 and C7 .058/1.641. Changing action affects prediction, but a shuffled input without a corresponding true counterfactual endpoint is only a sensitivity control. The real candidate bank supplies stronger same-start action-response evidence.

| Red H3, original joint predictor | D7 | S7 | C7 |
|---|---:|---:|---:|
| Candidate-relative visual response cosine | .295 | .731 | .807 |
| Response squared error / actual response energy | 4.438 | .628 | .456 |
| Native top5 physical-proxy regret | 3.757 | .389 | .405 |
| Visual-only top5 regret | 3.757 | .608 | .358 |
| Proprio-only top5 regret | 16.080 | .618 | 1.487 |

The bank has 15 independent starts. H3 decision testing removes the exact-goal-generating candidate0, leaving31 candidates and15/15 feasible starts. H1 has32 candidates but only7/15 feasible starts. The physical proxy combines agent/block XY and wrapped angle errors; it is not the environment reward. Top5 regret measures the cost of selected candidates relative to the best five available in that finite bank, not closed-loop success.

S7−C7 native H3 regret is −.016 with a paired interval spanning zero. Better response fidelity does not automatically produce a better bank choice. Proprioception matters: on reachable H1 red starts, S7 proprio-only regret is .277 versus native1.298. At H3 native scoring is numerically better than either S7 pathway alone, but the advantage over proprio-only is uncertain. The evidence does not isolate vision as the sole driver.

## Preserve adverse pairs

C4→C5 increases red H3 top5 regret .935→1.202, and D6→D7 increases2.022→3.757, despite stronger response concentration/overlap. C6→C7 improves .814→.405; its paired top5 difference is −.409 [−.819,−.019]. These examples prevent interpreting favorable geometry as sufficient for decision utility. S0 has native regret .608 but visual-only11.555, so native success can conceal weak visual contribution.

## Changing subspaces is not automatically a new mechanism test

For a fixed start and goal, orthogonally projecting a one-step predicted increment and evaluating the corresponding projected goal metric gives identical candidate rankings. This was checked on16,740 rows. These two arms cannot be counted as independent confirmations. Physical endpoint errors can differ even when rankings agree; repeated intervened rollout need not preserve the equivalence.

An auxiliary C7 H1 red endpoint readout gives full22.67 px, retain-top16 increment34.53 px, and remove-top16 increment41.06 px. This differs from the state-probe47.01/15.33 comparison: the fitting cohort, endpoints and intervention are different. Both head and tail contribute under the auxiliary decoder.

## Default-selected head/tail scores did not give a reliable remedy

The score search fits on10 default starts and tests five held-out starts per fold. Basis, k and weight are selected on default, then transferred to red. Red native→selected top5 regret is C7 .405→.430, S7 .389→.474, D7 3.757→3.877. None establishes a gain; C7 also worsens on held-out default, illustrating selection overfit. Chosen weights vary across folds. Uniform vision/proprio gain controls are essential because changing a subspace weight can also change pathway balance.

These are fixed-bank rescoring results, not deployed planners. The controlled fresh predictors have no matching candidate bank yet, and their action/proprio interface differs from the original joint systems. Their bank results cannot be borrowed from these tables.

Sources: [mechanistic P1/P2/P3 study](../mechanism_analysis_2026-12-02/MECHANISM_REPORT.md), [subspace follow-up](../subspace_geometry_followup_2026-12-02/SUBSPACE_MECHANISM_REPORT.md), [score-weight search](../head_tail_tradeoff_2026-12-02/REPORT.md), [original/fresh predictor bridge](../paper_b_frozen_predictor_mechanism_2026-12-02/REPORT.md).
