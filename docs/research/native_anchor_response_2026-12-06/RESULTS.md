> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

**December6 partial-modality follow-up:** [Repair visual endpoints while retaining predicted proprio cost, and vice versa](MODALITY_CONTROLS.md). S7 red H1 full native regret: A0.10637, visual-anchor B0.10623, visual-response C0.00491 (reference0). C7 shows the same qualitative contrast. Partial D is not a full latent oracle. All reference controls, full cost-gap errors and D physical sanity checks are recorded; no new inference/deployment.

# Native latent anchor/response diagnostics

**Main finding: S7 red anchor dominance does not reproduce in native visual goal-cost ranking.** On H1, reference0 anchor repair changes normalized top1 native regret only0.1052→0.1043, whereas response repair gives0.0017. Averaging over references weakens the response-repair improvement and leaves anchor repair essentially unchanged. H3 oracle repair can worsen ranking when the privileged exact-goal reference is replaced. These are counterexamples to a universal anchor-bottleneck interpretation.

Existing original joint models only, seed0/epoch5;15 starts per horizon,32 candidates. No new inference, training or deployment. The approved fresh-predictor queue was not changed. D0 remains the deployment baseline but has no audited cache in this analysis.

## 1. What is being evaluated?

A uses predicted endpoints; B replaces the reference endpoint with its actual encoded endpoint while retaining predicted relative responses; C retains the predicted reference but replaces relative responses with actual encoded responses; D uses actual encoded endpoints. Every condition uses the same appearance-specific encoded goal, without a physical readout.

Primary regret measures disagreement with the **actual native latent goal-cost ordering**, divided by the within-start actual cost range. Lower is better;1 is the full worst-to-best candidate range. D is zero by definition, not evidence of perfect physical decisions. Physical regret is reported separately. Visual costs are coordinate means; full costs sum separately normalized visual and proprio terms.

H1 ranks all32 candidates. H3 ranks31, excluding exact-goal candidate0. Reference0 is still exceptionally privileged in H3. Main reference averaging uses all32 references in H1 and references1–31 in H3; average each metric over references within a start before averaging starts. Centroid uses the mean of all32 endpoints as its reference; this removes action choice but still uses oracle outcomes.

## 2. Red visual native ranking: all models and reference controls

Normalized top1 native regret; means over15 starts. Full intervals are in summary.csv.

|Model|Horizon|Reference|A predicted|B oracle anchor|C oracle response|D oracle both|
|---|---:|---|---:|---:|---:|---:|
|D7|1|reference0|0.1436|0.1213|0.0254|0.0000|
|D7|1|reference_average|0.1436|0.1750|0.0877|0.0000|
|D7|1|centroid|0.1436|0.1371|0.0156|0.0000|
|D7|3|reference0|0.1126|0.0352|0.0347|0.0000|
|D7|3|reference_average|0.1126|0.1971|0.0919|0.0000|
|D7|3|centroid|0.1126|0.0972|0.0347|0.0000|
|S7|1|reference0|0.1052|0.1043|0.0017|0.0000|
|S7|1|reference_average|0.1052|0.1066|0.0650|0.0000|
|S7|1|centroid|0.1052|0.1065|0.0032|0.0000|
|S7|3|reference0|0.0237|0.0158|0.0055|0.0000|
|S7|3|reference_average|0.0237|0.0549|0.0230|0.0000|
|S7|3|centroid|0.0237|0.0220|0.0054|0.0000|
|C7|1|reference0|0.1341|0.1309|0.0007|0.0000|
|C7|1|reference_average|0.1341|0.1243|0.0495|0.0000|
|C7|1|centroid|0.1341|0.1341|0.0007|0.0000|
|C7|3|reference0|0.0051|0.0048|0.0022|0.0000|
|C7|3|reference_average|0.0051|0.0329|0.0178|0.0000|
|C7|3|centroid|0.0051|0.0079|0.0024|0.0000|

![Native visual factorial and reference sensitivity](factorial_visual.png)

## 3. Paired S7 uncertainty and adverse cases

Differences are repair minus A; negative means improvement. Intervals bootstrap15 starts, not32×15 candidate pairs or independent encoder seeds. All contrasts are exploratory and conditional on this fixed bank.

|Horizon|Reference|Contrast|Difference and95% interval|
|---|---|---|---:|
|1|reference0|B_minus_A|-0.0009 [-0.0027, 0.0000]|
|1|reference0|C_minus_A|-0.1035 [-0.2378, -0.0051]|
|1|reference0|interaction|-0.0008 [-0.0037, 0.0013]|
|3|reference0|B_minus_A|-0.0078 [-0.0486, 0.0291]|
|3|reference0|C_minus_A|-0.0181 [-0.0505, 0.0010]|
|3|reference0|interaction|0.0023 [-0.0364, 0.0446]|
|1|reference_average|B_minus_A|0.0014 [-0.0165, 0.0162]|
|1|reference_average|C_minus_A|-0.0401 [-0.1673, 0.0529]|
|1|reference_average|interaction|-0.0664 [-0.0872, -0.0431]|
|3|reference_average|B_minus_A|0.0313 [0.0028, 0.0569]|
|3|reference_average|C_minus_A|-0.0007 [-0.0333, 0.0212]|
|3|reference_average|interaction|-0.0542 [-0.0851, -0.0237]|
|1|centroid|B_minus_A|0.0013 [-0.0027, 0.0067]|
|1|centroid|C_minus_A|-0.1020 [-0.2365, -0.0024]|
|1|centroid|interaction|-0.0045 [-0.0113, 0.0000]|
|3|centroid|B_minus_A|-0.0016 [-0.0226, 0.0158]|
|3|centroid|C_minus_A|-0.0183 [-0.0507, 0.0010]|
|3|centroid|interaction|-0.0038 [-0.0227, 0.0183]|

A/D are unchanged by reference choice. B/C are hybrid endpoints and change with the chosen reference. Replacing one imperfect component can remove error cancellation and worsen ranking; an oracle component does not make the whole hybrid an oracle. Do not choose the best-performing red reference as an intervention.

## 4. Top5 and proprioception controls

Red top5 native regret uses the mean true cost of the selected five minus the mean of the actual best five, divided by the actual cost range. Threshold ties are shared uniformly.

|Model|Horizon|Reference|A predicted|B oracle anchor|C oracle response|D oracle both|
|---|---:|---|---:|---:|---:|---:|
|D7|1|reference0|0.1003|0.0413|0.0168|0.0000|
|D7|1|reference_average|0.1003|0.1272|0.0516|0.0000|
|D7|1|centroid|0.1003|0.0644|0.0169|0.0000|
|D7|3|reference0|0.0798|0.0275|0.0336|0.0000|
|D7|3|reference_average|0.0798|0.1672|0.0573|0.0000|
|D7|3|centroid|0.0798|0.0577|0.0240|0.0000|
|S7|1|reference0|0.0516|0.0516|0.0013|0.0000|
|S7|1|reference_average|0.0516|0.0494|0.0324|0.0000|
|S7|1|centroid|0.0516|0.0370|0.0038|0.0000|
|S7|3|reference0|0.0151|0.0144|0.0075|0.0000|
|S7|3|reference_average|0.0151|0.0362|0.0146|0.0000|
|S7|3|centroid|0.0151|0.0172|0.0038|0.0000|
|C7|1|reference0|0.0874|0.0874|0.0000|0.0000|
|C7|1|reference_average|0.0874|0.0866|0.0260|0.0000|
|C7|1|centroid|0.0874|0.0867|0.0008|0.0000|
|C7|3|reference0|0.0121|0.0117|0.0048|0.0000|
|C7|3|reference_average|0.0121|0.0208|0.0094|0.0000|
|C7|3|centroid|0.0121|0.0115|0.0023|0.0000|

### Red proprio: normalized top1 native regret

|Model|Horizon|Reference|A predicted|B oracle anchor|C oracle response|D oracle both|
|---|---:|---|---:|---:|---:|---:|
|D7|1|reference0|0.0345|0.0124|0.0104|0.0000|
|D7|1|reference_average|0.0345|0.1044|0.0653|0.0000|
|D7|1|centroid|0.0345|0.0564|0.0036|0.0000|
|D7|3|reference0|0.0102|0.0024|0.0055|0.0000|
|D7|3|reference_average|0.0102|0.0238|0.0286|0.0000|
|D7|3|centroid|0.0102|0.0041|0.0021|0.0000|
|S7|1|reference0|0.0501|0.0281|0.0024|0.0000|
|S7|1|reference_average|0.0501|0.0530|0.0340|0.0000|
|S7|1|centroid|0.0501|0.0286|0.0030|0.0000|
|S7|3|reference0|0.0018|0.0009|0.0013|0.0000|
|S7|3|reference_average|0.0018|0.0072|0.0125|0.0000|
|S7|3|centroid|0.0018|0.0037|0.0025|0.0000|
|C7|1|reference0|0.0275|0.0270|0.0004|0.0000|
|C7|1|reference_average|0.0275|0.1006|0.0705|0.0000|
|C7|1|centroid|0.0275|0.0128|0.0028|0.0000|
|C7|3|reference0|0.0022|0.0024|0.0008|0.0000|
|C7|3|reference_average|0.0022|0.0081|0.0092|0.0000|
|C7|3|centroid|0.0022|0.0033|0.0018|0.0000|

### Red full: normalized top1 native regret

|Model|Horizon|Reference|A predicted|B oracle anchor|C oracle response|D oracle both|
|---|---:|---|---:|---:|---:|---:|
|D7|1|reference0|0.1304|0.1109|0.0262|0.0000|
|D7|1|reference_average|0.1304|0.1666|0.0874|0.0000|
|D7|1|centroid|0.1304|0.1263|0.0155|0.0000|
|D7|3|reference0|0.0810|0.0158|0.0233|0.0000|
|D7|3|reference_average|0.0810|0.1801|0.0610|0.0000|
|D7|3|centroid|0.0810|0.0584|0.0295|0.0000|
|S7|1|reference0|0.1064|0.1062|0.0008|0.0000|
|S7|1|reference_average|0.1064|0.1049|0.0619|0.0000|
|S7|1|centroid|0.1064|0.1084|0.0053|0.0000|
|S7|3|reference0|0.0177|0.0083|0.0040|0.0000|
|S7|3|reference_average|0.0177|0.0337|0.0148|0.0000|
|S7|3|centroid|0.0177|0.0151|0.0033|0.0000|
|C7|1|reference0|0.1366|0.1340|0.0001|0.0000|
|C7|1|reference_average|0.1366|0.1265|0.0519|0.0000|
|C7|1|centroid|0.1366|0.1366|0.0004|0.0000|
|C7|3|reference0|0.0048|0.0064|0.0022|0.0000|
|C7|3|reference_average|0.0048|0.0291|0.0172|0.0000|
|C7|3|centroid|0.0048|0.0072|0.0025|0.0000|

These component-wise diagnostics distinguish visual and proprio errors; full repair changes both pathways. They do not identify visual contribution to closed-loop planning or remove proprio from predictor inputs.

## 5. Native oracle is not a physical oracle

Red combined physical top1 regret (agent/block XY squared-distance over20px, plus wrapped block-angle squared over20degrees). A/B/C/D still select using the stated latent cost. This physical score requires no learned readout.

|Model|Horizon|Reference|A predicted|B oracle anchor|C oracle response|D oracle both|
|---|---:|---|---:|---:|---:|---:|
|D7|1|reference0|5.1134|12.6931|16.0585|28.0115|
|D7|1|reference_average|5.1134|40.1819|28.2855|28.0115|
|D7|1|centroid|5.1134|19.0712|29.1160|28.0115|
|D7|3|reference0|6.5679|0.7665|10.1151|0.1410|
|D7|3|reference_average|6.5679|305.5620|95.2823|0.1410|
|D7|3|centroid|6.5679|3.7781|121.2228|0.1410|
|S7|1|reference0|14.6696|14.5787|13.3138|13.4648|
|S7|1|reference_average|14.6696|14.7966|17.1276|13.4648|
|S7|1|centroid|14.6696|14.7060|13.7351|13.4648|
|S7|3|reference0|0.7346|0.3215|0.2653|0.1217|
|S7|3|reference_average|0.7346|22.0745|5.6575|0.1217|
|S7|3|centroid|0.7346|0.8717|0.2410|0.1217|
|C7|1|reference0|14.7141|14.7354|13.2797|13.4536|
|C7|1|reference_average|14.7141|12.5992|15.4139|13.4536|
|C7|1|centroid|14.7141|14.7415|13.4289|13.4536|
|C7|3|reference0|0.2317|0.2347|0.2220|0.1295|
|C7|3|reference_average|0.2317|7.5167|5.9763|0.1295|
|C7|3|centroid|0.2317|0.3422|0.2312|0.1295|

D can have nonzero physical regret because actual latent goal distance need not order candidates like this physical proxy. Thus predictor fidelity, latent-cost ordering and physical usefulness remain three different measurements.

## 6. Error directions and pairwise inversions

For e=p_b−y_b, the anchor pair term is2e·(r_i−r_j). Response and interaction terms complete the exact A−D cost-error decomposition. Weighted anchor norm equals raw per-coordinate RMS for visual/proprio alone; full norm combines their two separately normalized energies. Pairwise term RMS values are divided by actual pairwise-cost RMS. They do not add as percentages.

|Model|H|Anchor RMS|Anchor pair RMS / true pair RMS|Response term|Interaction term|A strict inversion|
|---|---:|---:|---:|---:|---:|---:|
|D7|1|0.4184|0.4099|1.8969|0.9988|0.3272|
|D7|3|0.7356|0.7688|3.5957|1.9020|0.2356|
|S7|1|0.1386|0.1143|0.6672|0.0732|0.1239|
|S7|3|0.2887|0.2000|0.4613|0.1521|0.1173|
|C7|1|0.0799|0.0597|0.6433|0.0294|0.1350|
|C7|3|0.1648|0.0980|0.4137|0.0640|0.0896|

![Error magnitude versus ranking sensitivity](anchor_directions.png)

The scatter plots are descriptive within a small fixed bank. Projection onto response differences is closer to cost error algebraically than raw norm, but the response and interaction terms can cancel it. No causal contribution or independent-seed correlation is inferred.

## 7. Goal-relative geometry across appearance

These are matched physical source and goal states. H1/H3 share the same source/goal cohort; only H3 rows are displayed here to avoid counting the pair twice. Cost-order metrics compare actual encoded endpoint costs between default/red, not predictions.

|Model|Transform|Goal-vector cosine|Red/default vector norm|Actual cost Spearman|Cost-order disagreement|
|---|---|---:|---:|---:|---:|
|D7|raw|0.6165|0.5038|0.9310|0.0848|
|D7|train_canonical_projection|0.4731|0.8214|0.8062|0.1595|
|S7|raw|0.7153|1.1489|0.9549|0.0563|
|S7|train_canonical_projection|0.9561|1.3608|0.9627|0.0492|
|C7|raw|0.9805|1.0133|0.9754|0.0369|
|C7|train_canonical_projection|0.9815|1.0126|0.9747|0.0372|

S7 raw relation vectors are less aligned than C7, yet actual goal-cost ordering is already highly correlated across appearance. A TRAIN-only canonical projection raises S7 vector cosine, but also changes scale and discards directions. D7 becomes worse under the same procedure. This does not establish a globally invertible appearance transform or a deployable improvement.

The auxiliary ridge map uses256 paired TRAIN states rendered in default/blue/green, each mapped toward its paired default features, with fixedalpha1 and a common default RMS scale. The same map is applied to both default and red vectors; no red data fit or selection. Its centered target rank is at most255, below384 latent dimensions. Increased cosine can partly reflect projection, not preservation of all useful information. Raw native factorial results never use this map.

## 8. What changes in the Paper B interpretation?

The earlier S7 red **decoded block-position** anchor-repair finding remains valid for its objective and readout. It does not generalize to the native visual objective examined here. The data favor a narrower claim: action-response fidelity, goal-cost geometry and physical usefulness must be tested separately, and hybrid-repair conclusions depend on reference choice and error interactions.

The proposed goal-relative representation hypothesis remains useful but unproven. Existing original-joint results cannot establish predictor-friendliness for a newly trained predictor; the separately queued matched study addresses that question. These analyses are fixed-bank rescoring, not predictor interventions executed in a simulator and not closed-loop deployment.

## Validation and files

All180 endpoint hashes and30 bank hashes matched their prior manifest, with encoder checkpoint identities retained. Encoded goal is constant across candidates; H3 candidate0 equals its encoded goal. Full weighted endpoint costs reproduce cached native_P within the recorded tolerance. Three synthetic tests cover anchor-induced inversion with perfect responses, all-reference signed decomposition/A-D invariance, and ties/native-oracle versus physical-oracle distinction.

[Protocol](PROTOCOL.md) · [Summaries](summary.csv) · [Paired contrasts](paired_contrasts.csv) · [All reference results](per_reference.csv.gz) · [Pairwise terms](pairwise_terms.csv.gz) · [Goal geometry](goal_geometry.csv) · [Provenance](manifest.json) · [Analysis](analyze.py) · [Tests](test_metrics.py)

## Relation to previous native analysis

The earlier P1 analysis already evaluated full native centroid repairs. This extension adds all reference actions, visual/proprio separation, native-oracle regret and explicit pairwise-error terms. All360 matching H1 full-centroid rows reproduce earlier physical regret within1.15e-5 (float64 versus earlier float32 arithmetic); see validation.json. It is not the first native oracle analysis.

Removing the learned readout also changes the primary ordering target from physical cost to native latent cost. Therefore the contrast with Chapter08 does not isolate the readout as the cause of the difference. The result limits the generality of the anchor claim, rather than identifying a single error source.
