> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Fixed history, changed future action: results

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
- Default/red H1 only; no SNP5/L claim, no long-horizon guarantee.
- Visual output metric, with action and fixed proprio/history retained as inputs. Not a visual-input-only predictor test.
- Visual endpoint differences include agent appearance/motion as well as block state. Correct action effects on the agent can contribute strongly; this is not proof of block manipulation competence. Physical bank diagnostics are supplied, but no new physical readout is fitted here.
- Action-relative differences cancel constant offsets. Good response prediction does not establish correct absolute endpoint or goal cost.
- No new closed-loop deployment or fixed-bank candidate-ranking analysis; lower response NSE does not prove better planning.
- D0 remains the main performance baseline but is absent from this audited bank. Do not fabricate a D0 row.
- Candidate actions follow the historical recorded/local/diverse proposal; generalization outside this action set is unmeasured.
- Actual zero-action branch is missing. A future zero-reference extension needs actual simulator outcomes, not substitution of a predicted zero endpoint as truth.

Useful next distinction: separate agent and block physical responses and contact strata; assess whether response fidelity supports action selection under independently specified goals. Fresh predictors require separately matched inputs/targets and their own bank. No new compute-heavy sweep or deployment has been scheduled by this analysis.

## Verification and completion

Verified15 bank hashes and90 feature-cache hashes against historical manifests; identical pixel/state histories/full simulator starts;32 unique action sequences per start;15 distinct episodes; fixed source encoding and fixed zero-future-action output; nonzero native predicted action variation; exact centered-error decomposition and permutation algebra. Three synthetic checks pass: constant predictions have response NSE1 and undefined cosine; common endpoint offsets cancel; exhaustive small-bank permutation mean matches the analytical expectation. Completed CPU-only analysis, publication of plots/tables/code/provenance. Historical datasets, gates and checkpoints preserved.
