# 02 — Closed-loop success, reconciled from completed outputs

Original joint models, training seed0/epoch5; CEM adaptation ON; five evaluation seeds100–104,50 tasks per cell. Means are descriptive. The default/red40 cells and SNP1/SNP5/L60 cells are complete. The latter were still incorrectly marked pending in the old result table and are corrected in this review.

|Model|Default|Red|SNP1|SNP5|Real L|
|---|---:|---:|---:|---:|---:|
|D0|65.2%|4.4%|60.0%|56.4%|51.2%|
|D7|84.8%|12.0%|79.6%|76.0%|72.4%|
|S7|87.2%|66.8%|77.6%|70.4%|74.8%|
|C7|87.2%|74.8%|82.0%|78.4%|70.0%|

![Five-condition closed-loop success](deployment_success.png)

Each table entry represents250 evaluation instances, not250 independent training seeds. Evaluation seeds can reuse physical segments. L has its own shape/task bank and changes dynamics, so its column is not an isolated visual shift intervention. No cross-condition causal ranking is implied.

S7 retains substantial Red success despite poor default-trained physical readout, but is not the strongest model in every visual condition. In SNP5, S7's70.4% is below D7's76.0% and C7's78.4%. In L, S7's74.8% is numerically higher than D7's72.4% and C7's70.0%. These descriptive differences need paired task-aware uncertainty before a strong ranking claim; they do not establish encoder-training generalization.

S7 adaptation-OFF seed100 reference is90% default/74% Red; C7 OFF is78%/80%. These are a different one-seed comparison and must not be mixed with the five-seed ON means above. Small ON/OFF differences in one seed do not prove equivalence or absence of adaptation effects.

Evidence: [default/red per-seed table](../pusht_deployment_seeds_2026-12-04/RESULTS.md), [updated SNP/L per-seed table](../pusht_ood_deployment_seeds_2026-12-05/RESULTS.md), and [new60-cell verification](ood_deployment_verified.json). PointMaze, fresh-predictor and oracle-pilot success rates remain unavailable; failed configuration startup is not0% success.
