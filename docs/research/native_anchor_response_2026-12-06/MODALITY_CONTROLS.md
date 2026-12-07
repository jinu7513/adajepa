> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# Full native-cost controls: repair one modality, hold the other prediction fixed

This supplement addresses the remaining ambiguity in the attached mechanistic-validation request. The existing native report already covers score parity, A/B/C/D repair, pairwise inversion, all32 references, centroid sensitivity and D physical-regret checks. The new analysis holds one modality’s **original predicted endpoint** fixed while repairing the other. All results use existing original-joint caches; no inference, fresh training or deployment.

## Exact control definition

`J_i = mean_visual_squared_error + mean_proprio_squared_error`, alpha1, with action channels excluded.

- Both modalities: existing full factorial replaces visual and proprio together.
- Visual repair: compute visual A/B/C/D and add the same original predicted proprio cost to every arm.
- Proprio repair: compute proprio A/B/C/D and add the same original predicted visual cost to every arm.

The unchanged modality is fixed **across repair arms**, not constant across candidate actions. All three versions of A must reproduce the original full native score. For comparisons across controls, native regret always uses the full actual visual+proprio endpoint score as the reference. Therefore **D in a partial repair is only a partial oracle** and may have nonzero native regret. Only both-modality D is the full latent oracle.

## Request reconciliation

|Requested check|Evidence|
|---|---|
|Native score reproduction|All180 cached A scores checked against native_P; original manifest records maximum deviation|
|Anchor/response repair gain|Original summary/paired_contrasts; added partial-modality tables below|
|Pairwise inversion and cost-gap error|Original inversion/term tables; new full_cost_gap_per_start.csv records total pairwise-cost NRMSE|
|Reference sensitivity|All32 candidate references and centroid; H3 reference-average excludes exact-goal0|
|D physical sanity check|Explicit full-oracle physical regrets below; no readout|
|S7/C7 comparison with D7 control|Both horizons and default/red, same15 starts per horizon|

H1 remains primary. H3 is sensitivity: ranking excludes exact-goal candidate0, reference0 is separately displayed, and primary reference averaging excludes0. This does not create an independent candidate bank; a new non-goal-generating bank is still unmeasured. SNP5 and fresh predictors are outside this supplement.

## Full native top1 regret

Regret is divided by the full actual candidate cost range; lower is better. The comparison target is identical across all three control rows. Partial D must not be mistaken for the full D.

### default

|Model|H|Reference|Repaired modalities|A|B|C|D (partial if one modality)|
|---|---:|---|---|---:|---:|---:|---:|
|D7|1|reference0|both_modalities|0.08868|0.08868|0.00054|0.00000|
|D7|1|reference0|visual_repair_predicted_proprio|0.08868|0.08868|0.00000|0.00000|
|D7|1|reference0|proprio_repair_predicted_visual|0.08868|0.08868|0.09157|0.09157|
|D7|1|reference_average|both_modalities|0.08868|0.09376|0.03666|0.00000|
|D7|1|reference_average|visual_repair_predicted_proprio|0.08868|0.09396|0.03701|0.00000|
|D7|1|reference_average|proprio_repair_predicted_visual|0.08868|0.08957|0.09066|0.09157|
|D7|1|centroid|both_modalities|0.08868|0.09685|0.00000|0.00000|
|D7|1|centroid|visual_repair_predicted_proprio|0.08868|0.09685|0.00853|0.00000|
|D7|1|centroid|proprio_repair_predicted_visual|0.08868|0.08922|0.09103|0.09157|
|D7|3|reference0|both_modalities|0.00312|0.00337|0.00154|0.00000|
|D7|3|reference0|visual_repair_predicted_proprio|0.00312|0.00337|0.00154|0.00000|
|D7|3|reference0|proprio_repair_predicted_visual|0.00312|0.00392|0.00364|0.00364|
|D7|3|reference_average|both_modalities|0.00312|0.01579|0.00876|0.00000|
|D7|3|reference_average|visual_repair_predicted_proprio|0.00312|0.01516|0.00883|0.00000|
|D7|3|reference_average|proprio_repair_predicted_visual|0.00312|0.00387|0.00359|0.00364|
|D7|3|centroid|both_modalities|0.00312|0.00461|0.00026|0.00000|
|D7|3|centroid|visual_repair_predicted_proprio|0.00312|0.00461|0.00052|0.00000|
|D7|3|centroid|proprio_repair_predicted_visual|0.00312|0.00392|0.00364|0.00364|
|S7|1|reference0|both_modalities|0.09920|0.09934|0.00023|0.00000|
|S7|1|reference0|visual_repair_predicted_proprio|0.09920|0.09934|0.00027|0.00014|
|S7|1|reference0|proprio_repair_predicted_visual|0.09920|0.09920|0.01657|0.01657|
|S7|1|reference_average|both_modalities|0.09920|0.08200|0.03730|0.00000|
|S7|1|reference_average|visual_repair_predicted_proprio|0.09920|0.08110|0.03070|0.00014|
|S7|1|reference_average|proprio_repair_predicted_visual|0.09920|0.09182|0.02849|0.01657|
|S7|1|centroid|both_modalities|0.09920|0.06011|0.00027|0.00000|
|S7|1|centroid|visual_repair_predicted_proprio|0.09920|0.06011|0.00023|0.00014|
|S7|1|centroid|proprio_repair_predicted_visual|0.09920|0.09920|0.01760|0.01657|
|S7|3|reference0|both_modalities|0.01372|0.01298|0.00148|0.00000|
|S7|3|reference0|visual_repair_predicted_proprio|0.01372|0.01507|0.00165|0.00031|
|S7|3|reference0|proprio_repair_predicted_visual|0.01372|0.01396|0.01300|0.01324|
|S7|3|reference_average|both_modalities|0.01372|0.01509|0.00967|0.00000|
|S7|3|reference_average|visual_repair_predicted_proprio|0.01372|0.01532|0.00913|0.00031|
|S7|3|reference_average|proprio_repair_predicted_visual|0.01372|0.01242|0.01279|0.01324|
|S7|3|centroid|both_modalities|0.01372|0.01366|0.00202|0.00000|
|S7|3|centroid|visual_repair_predicted_proprio|0.01372|0.01437|0.00131|0.00031|
|S7|3|centroid|proprio_repair_predicted_visual|0.01372|0.01709|0.00149|0.01324|
|C7|1|reference0|both_modalities|0.12854|0.12540|0.00033|0.00000|
|C7|1|reference0|visual_repair_predicted_proprio|0.12854|0.12540|0.00033|0.00001|
|C7|1|reference0|proprio_repair_predicted_visual|0.12854|0.12854|0.12854|0.12854|
|C7|1|reference_average|both_modalities|0.12854|0.11365|0.03988|0.00000|
|C7|1|reference_average|visual_repair_predicted_proprio|0.12854|0.11380|0.03997|0.00001|
|C7|1|reference_average|proprio_repair_predicted_visual|0.12854|0.12837|0.12826|0.12854|
|C7|1|centroid|both_modalities|0.12854|0.12790|0.00000|0.00000|
|C7|1|centroid|visual_repair_predicted_proprio|0.12854|0.12790|0.00113|0.00001|
|C7|1|centroid|proprio_repair_predicted_visual|0.12854|0.12854|0.12854|0.12854|
|C7|3|reference0|both_modalities|0.00557|0.00201|0.00229|0.00000|
|C7|3|reference0|visual_repair_predicted_proprio|0.00557|0.00201|0.00229|0.00019|
|C7|3|reference0|proprio_repair_predicted_visual|0.00557|0.00431|0.00557|0.00431|
|C7|3|reference_average|both_modalities|0.00557|0.01546|0.01049|0.00000|
|C7|3|reference_average|visual_repair_predicted_proprio|0.00557|0.01570|0.01105|0.00019|
|C7|3|reference_average|proprio_repair_predicted_visual|0.00557|0.00486|0.00487|0.00431|
|C7|3|centroid|both_modalities|0.00557|0.00779|0.00127|0.00000|
|C7|3|centroid|visual_repair_predicted_proprio|0.00557|0.00773|0.00170|0.00019|
|C7|3|centroid|proprio_repair_predicted_visual|0.00557|0.00431|0.00557|0.00431|
### redBlock

|Model|H|Reference|Repaired modalities|A|B|C|D (partial if one modality)|
|---|---:|---|---|---:|---:|---:|---:|
|D7|1|reference0|both_modalities|0.13038|0.11087|0.02621|0.00000|
|D7|1|reference0|visual_repair_predicted_proprio|0.13038|0.11303|0.03626|0.01498|
|D7|1|reference0|proprio_repair_predicted_visual|0.13038|0.13038|0.13038|0.13038|
|D7|1|reference_average|both_modalities|0.13038|0.16662|0.08735|0.00000|
|D7|1|reference_average|visual_repair_predicted_proprio|0.13038|0.17590|0.09576|0.01498|
|D7|1|reference_average|proprio_repair_predicted_visual|0.13038|0.13087|0.13152|0.13038|
|D7|1|centroid|both_modalities|0.13038|0.12630|0.01553|0.00000|
|D7|1|centroid|visual_repair_predicted_proprio|0.13038|0.12630|0.02250|0.01498|
|D7|1|centroid|proprio_repair_predicted_visual|0.13038|0.13038|0.13038|0.13038|
|D7|3|reference0|both_modalities|0.08101|0.01578|0.02334|0.00000|
|D7|3|reference0|visual_repair_predicted_proprio|0.08101|0.01519|0.02334|0.00105|
|D7|3|reference0|proprio_repair_predicted_visual|0.08101|0.08101|0.08101|0.08101|
|D7|3|reference_average|both_modalities|0.08101|0.18010|0.06097|0.00000|
|D7|3|reference_average|visual_repair_predicted_proprio|0.08101|0.18251|0.05840|0.00105|
|D7|3|reference_average|proprio_repair_predicted_visual|0.08101|0.08097|0.08082|0.08101|
|D7|3|centroid|both_modalities|0.08101|0.05836|0.02952|0.00000|
|D7|3|centroid|visual_repair_predicted_proprio|0.08101|0.07119|0.03533|0.00105|
|D7|3|centroid|proprio_repair_predicted_visual|0.08101|0.08101|0.08101|0.08101|
|S7|1|reference0|both_modalities|0.10637|0.10623|0.00079|0.00000|
|S7|1|reference0|visual_repair_predicted_proprio|0.10637|0.10623|0.00491|0.00414|
|S7|1|reference0|proprio_repair_predicted_visual|0.10637|0.10637|0.06045|0.06045|
|S7|1|reference_average|both_modalities|0.10637|0.10493|0.06192|0.00000|
|S7|1|reference_average|visual_repair_predicted_proprio|0.10637|0.10700|0.05961|0.00414|
|S7|1|reference_average|proprio_repair_predicted_visual|0.10637|0.10668|0.07866|0.06045|
|S7|1|centroid|both_modalities|0.10637|0.10837|0.00534|0.00000|
|S7|1|centroid|visual_repair_predicted_proprio|0.10637|0.10837|0.00796|0.00414|
|S7|1|centroid|proprio_repair_predicted_visual|0.10637|0.10637|0.06045|0.06045|
|S7|3|reference0|both_modalities|0.01767|0.00834|0.00398|0.00000|
|S7|3|reference0|visual_repair_predicted_proprio|0.01767|0.00750|0.00398|0.00004|
|S7|3|reference0|proprio_repair_predicted_visual|0.01767|0.01739|0.01616|0.01739|
|S7|3|reference_average|both_modalities|0.01767|0.03375|0.01480|0.00000|
|S7|3|reference_average|visual_repair_predicted_proprio|0.01767|0.03293|0.01586|0.00004|
|S7|3|reference_average|proprio_repair_predicted_visual|0.01767|0.01728|0.01673|0.01739|
|S7|3|centroid|both_modalities|0.01767|0.01510|0.00335|0.00000|
|S7|3|centroid|visual_repair_predicted_proprio|0.01767|0.01379|0.00364|0.00004|
|S7|3|centroid|proprio_repair_predicted_visual|0.01767|0.01592|0.01817|0.01739|
|C7|1|reference0|both_modalities|0.13657|0.13401|0.00012|0.00000|
|C7|1|reference0|visual_repair_predicted_proprio|0.13657|0.13401|0.00456|0.00000|
|C7|1|reference0|proprio_repair_predicted_visual|0.13657|0.13657|0.13657|0.15326|
|C7|1|reference_average|both_modalities|0.13657|0.12649|0.05189|0.00000|
|C7|1|reference_average|visual_repair_predicted_proprio|0.13657|0.12835|0.05251|0.00000|
|C7|1|reference_average|proprio_repair_predicted_visual|0.13657|0.13940|0.15728|0.15326|
|C7|1|centroid|both_modalities|0.13657|0.13659|0.00041|0.00000|
|C7|1|centroid|visual_repair_predicted_proprio|0.13657|0.13659|0.00485|0.00000|
|C7|1|centroid|proprio_repair_predicted_visual|0.13657|0.13657|0.13657|0.15326|
|C7|3|reference0|both_modalities|0.00478|0.00638|0.00215|0.00000|
|C7|3|reference0|visual_repair_predicted_proprio|0.00478|0.00638|0.00215|0.00010|
|C7|3|reference0|proprio_repair_predicted_visual|0.00478|0.00478|0.00478|0.00478|
|C7|3|reference_average|both_modalities|0.00478|0.02912|0.01722|0.00000|
|C7|3|reference_average|visual_repair_predicted_proprio|0.00478|0.02895|0.01705|0.00010|
|C7|3|reference_average|proprio_repair_predicted_visual|0.00478|0.00492|0.00525|0.00478|
|C7|3|centroid|both_modalities|0.00478|0.00721|0.00248|0.00000|
|C7|3|centroid|visual_repair_predicted_proprio|0.00478|0.00741|0.00248|0.00010|
|C7|3|centroid|proprio_repair_predicted_visual|0.00478|0.00478|0.00478|0.00478|

![H1 red partial-modality controls](modality_controls.png)

## True latent endpoints versus physical decisions

The full D row selects using actual encoded visual+proprio goal costs. Physical regret instead uses the explicit combined XY/angle proxy, not a learned readout. This distinguishes imperfect prediction from disagreement between the native metric and that physical proxy; it does not establish that the proxy is the task’s unique correct objective.

|Model|H|Color|A pair-cost NRMSE|D physical top1 regret|D physical top5 regret|
|---|---:|---|---:|---:|---:|
|D7|1|default|0.60313|2.88095|3.12816|
|D7|1|redBlock|1.68291|5.91014|2.77030|
|D7|3|default|0.33707|0.08224|0.14308|
|D7|3|redBlock|2.22537|0.14103|0.38109|
|S7|1|default|0.58206|2.61388|2.02485|
|S7|1|redBlock|0.64963|2.67975|3.41193|
|S7|3|default|0.27392|0.08204|0.09932|
|S7|3|redBlock|0.34710|0.12222|0.10073|
|C7|1|default|0.61906|2.62454|2.62637|
|C7|1|redBlock|0.64798|2.66852|4.69003|
|C7|3|default|0.32283|0.08224|0.17039|
|C7|3|redBlock|0.36544|0.13009|0.14013|

## Limits and interpretation

These repairs are oracle rescoring of a fixed candidate bank, not deployed corrections or proof of an encoder-specific defect. Even the full native endpoint score is not an entire25-control closed-loop CEM experiment. Partial-modality results control the cost contribution of the other modality; they do not remove that modality from predictor inputs. The separately specified three-way input-retraining control is still a different experiment.

Numerical improvements or adverse repairs must be read with reference sensitivity, interactions and start-level uncertainty. Original summary.csv and new modality_summary.csv contain10000-start-bootstrap intervals. References are averaged within each start before resampling; they are not independent repeats. The narrow conclusion remains that decoded block-position anchor dominance cannot be promoted to a universal native-latent bottleneck.

[Existing results](RESULTS.md) · [Partial-modality summaries](modality_summary.csv) · [All references](modality_per_reference.csv.gz) · [Full-cost gaps and D sanity checks](full_cost_gap_per_start.csv) · [Validation](modality_validation.json) · [Code](modality_control.py)

## Added result: S7 and C7 red H1

Holding proprio predictions fixed, S7 full native top1 regret is A0.10637, B0.10623, C0.00491, partialD0.00414 at reference0. C7 is A0.13657, B0.13401, C0.00456, partialD0.00000. Thus the weak anchor-repair effect is also present with the original predicted proprio contribution retained; it is not an artifact of removing proprio cost entirely. Reference-average and centroid controls are retained in the tables; this reference0 result is not a reference-independent causal attribution.
