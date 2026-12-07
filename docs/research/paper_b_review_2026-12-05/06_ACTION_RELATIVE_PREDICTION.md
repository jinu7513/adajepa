> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# 06. Does the predictor actually use actions?

## What this test controls

Every start has the same rendered three-frame history, same full simulator start state, same proprioception history and same past actions across32 candidates. Only future actions vary. True endpoints come from independent simulator branches restored by exact replay of the full prefix; predicted endpoints use native model rollout from that fixed history. The extraction code consumes observed history and actions, not true candidate future images, for prediction. Actual and predicted endpoints share candidate IDs.

Primary response: y(a)-y(a0) versus p(a)-p(a0), with a0 the existing recorded candidate0, across31 non-reference candidates. Analysis covers full384D visual endpoints, undoing native sqrt384 cost scaling. It does not compare raw coordinates between encoders. Statistics average15 starts equally; error bars bootstrap those15 starts10000 times, conditional on the fixed bank/model. This is one joint-training seed, not independent encoder replications.

## Reference-action results

|Model|Color|Cosine|Predicted/actual RMS|Response NSE|NSE95% interval|
|---|---|---:|---:|---:|---|
|D7|default|0.926|0.868|0.191|[0.154, 0.228]|
|D7|redBlock|0.311|1.590|2.419|[2.017, 2.874]|
|S7|default|0.919|0.832|0.212|[0.167, 0.261]|
|S7|redBlock|0.831|0.729|0.345|[0.295, 0.401]|
|C7|default|0.917|0.849|0.214|[0.173, 0.258]|
|C7|redBlock|0.897|0.835|0.264|[0.201, 0.337]|

NSE = squared relative-response error / actual relative-response energy.1 is the zero-relative-response baseline of any action-independent prediction at the fixed history;0 is perfect action-response prediction. The baseline does not require training a separate history-only model. It does not estimate what an optimally retrained action-ablated architecture would achieve on ordinary endpoint prediction.

S7 red response cosine0.831[0.806,0.854], amplitude0.729[0.702,0.757], NSE0.345[0.295,0.401]. S7 therefore predicts action-relative direction substantially, while underestimating response magnitude on this bank. Its zero-response-relative error reduction is about65.5%; this is a latent response metric, not a physical/planning improvement. C7 red is descriptively stronger, with cosine0.897, amplitude0.835 and NSE0.264. D7 red NSE2.419 is worse than ignoring the relative action effect, despite nonzero action dependence.

## Candidate-centered and shuffled-assignment controls

A fixed reference can emphasize one branch's error. As a complementary control, subtract each start's candidate mean from actual and predicted endpoints. This removes any constant temporal drift or constant prediction bias. Then permute predicted endpoints across action IDs within each start, keeping the same predicted distribution.999 draws are shared across models/colors. This tests correct action-to-response correspondence, not merely a plausible response span or response magnitude.

|Model|Color|Correctly paired centered NSE|Shuffled expected NSE|Monte Carlo lower-tail fraction|
|---|---|---:|---:|---:|
|D7|default|0.230|1.751|0.001|
|D7|redBlock|2.262|3.388|0.001|
|S7|default|0.248|1.688|0.001|
|S7|redBlock|0.378|1.544|0.001|
|C7|default|0.253|1.719|0.001|
|C7|redBlock|0.309|1.691|0.001|

For S7 red, correctly paired centered error0.378 versus shuffled expectation1.544 (sampled mean1.543). All six model/color cells beat every one of999 shuffle draws; the plus-one Monte Carlo value is0.001, the resolution limit, not zero. Treat this as an exploratory correspondence diagnostic on a structured, fixed candidate set, not population-level significance over actions, environments or encoder seeds.

Crucially, D7 red also beats shuffled assignment but remains worse than the zero-response baseline. **Using actions and using them accurately enough are different properties.** S7 passes both comparisons in this bank.

## Relation to today's temporal-delta result

Earlier S7 red cosine0.880 and error/copy0.186 measured ordinary temporal transitions across270 windows/15 replay trajectories. Current cosine0.831 and response NSE0.345 concern within-history differences between candidate actions on15 starts. They have different cohorts, reference endpoints and denominators and must not be treated as a before/after change or a common score.

The earlier result showed that red temporal deltas can be predicted despite default/red representation changes. This analysis additionally shows native S7 predictions vary with future actions and track the corresponding simulated visual response better than zero response and shuffled correspondence. A pure fixed-history-only explanation cannot account for accurate differences among action candidates at identical history. This does not quantify the fraction of all predictive power attributable to actions versus history; both can contribute and interact.

## Limits and next discriminating questions

- Existing joint predictors only; no fresh-predictor response claim.
- This table covers default/red H1. The later SNP5/L extension is chapter09; it is a separate condition bank, not retroactive evidence for this table.
- Visual output metric, with action and fixed proprio/history retained as inputs. Not a visual-input-only predictor test.
- Visual endpoint differences include agent appearance/motion as well as block state. Correct action effects on the agent can contribute strongly; this is not proof of block manipulation competence. Physical bank diagnostics are supplied, but no new physical readout is fitted here.
- Action-relative differences cancel constant offsets. Good response prediction does not establish correct absolute endpoint or goal cost.
- No new closed-loop deployment or fixed-bank candidate-ranking analysis; lower response NSE does not prove better planning.
- D0 remains the main performance baseline but is absent from this audited bank. Do not fabricate a D0 row.
- Candidate actions follow the historical recorded/local/diverse proposal; generalization outside this action set is unmeasured.
- Actual zero-action branch is missing. A future zero-reference extension needs actual simulator outcomes, not substitution of a predicted zero endpoint as truth.

The agent/block/contact follow-up is now complete in chapter07, and anchor/response ranking diagnostics in chapter08. Independent-goal generalization remains open. Fresh predictors require separately matched inputs/targets and their own bank. No new compute-heavy sweep or deployment has been scheduled by this analysis.

## Verification and completion

Verified15 bank hashes and90 feature-cache hashes against historical manifests; identical pixel/state histories/full simulator starts;32 unique action sequences per start;15 distinct episodes; fixed source encoding and fixed zero-future-action output; nonzero native predicted action variation; exact centered-error decomposition and permutation algebra. Three synthetic checks pass: constant predictions have response NSE1 and undefined cosine; common endpoint offsets cancel; exhaustive small-bank permutation mean matches the analytical expectation. Completed CPU-only analysis, publication of plots/tables/code/provenance. Historical datasets, gates and checkpoints preserved.

## Absolute action-response RMS companion

These are source-defined full visual response RMS values, averaged equally over starts after undoing native cost scaling. They are encoder-local scales, not pixel errors or directly comparable semantic distances across models. Ratios and cosine/error should accompany raw magnitude.

|Model|Condition|Actual response RMS|Predicted response RMS|
|---|---|---:|---:|
|D7|default|12.765|11.027|
|D7|redBlock|7.133|11.040|
|D7|snp5|13.410|11.355|
|D7|L|11.272|9.216|
|S7|default|11.092|9.191|
|S7|redBlock|12.490|9.058|
|S7|snp5|11.254|9.541|
|S7|L|9.749|7.771|
|C7|default|12.386|10.485|
|C7|redBlock|12.663|10.530|
|C7|snp5|12.454|10.683|
|C7|L|10.620|8.479|

## Earlier native H3 decisions and head/tail interventions

The following companion evidence uses native scoring and the historical H3 bank. It is distinct from the H1 response table above and from physical oracle rescoring in chapter08. Retained unfavorable interventions are important to the research hypothesis.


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

## H3 follow-up: magnitude, variance and common-location error

[New cache-only analysis and two figures](../h3_magnitude_variance_2026-12-05/RESULTS.md) separates response direction, per-action magnitude error, candidate variance/covariance and common centroid error. On red, D7 amplitude/variance ratios are2.110/4.671; S7 1.045/1.099; C7 1.027/1.060. C6 also has approximately correct scale (0.955/0.921) but lower cosine0.512 and seed100 success36%. Increasing predicted spread is not supported: TRAIN-normalized predicted variance has Spearman−0.050 with success across9 fixed models.

Variance is invariant to a common translation, and covariance can remain identical after action permutation. The new report therefore includes exact magnitude/direction and centroid/response error decompositions, goal-relative cost terms, default references and counterexamples. These are descriptive associations using15-start visual banks and separate50-task deployment cohorts, not causal or independent-training-seed evidence. D0 remains the performance baseline but has no audited H3 bank in this comparison.

## December6 rank-origin analysis

[Three new chapters and figures](../rank_origins_2026-12-06/README.md) analyze113 Medium epoch caches, local/pooled fixed-history PushT action covariance, paired appearance components and matched physical probes. Medium C7 rank increases7.99→23.08 while prediction improves; its0/7 contrast is objective-confounded. PushT C6→C7 color-averaged rank falls93.51→27.76 while red block readout/action fidelity improve. D6→D7 is an adverse red contrast. This does not support universal low-rank causality or pure color-nuisance removal. No new training, inference or deployment was run.
