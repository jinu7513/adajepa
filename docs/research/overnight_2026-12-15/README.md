# Push-T · Appearance pairing and objective interactions · 15 December 2026

Read [MORNING.md](MORNING.md) for the live queue and [METHODS.md](METHODS.md) for definitions. This is a running study. The following results are fixed at the first verified export. New results accumulate in the CSVs and plots. The archive includes an independent CPU-only verifier, offline.py.

## What improves on held-out Red?

Evaluation seed 100, training seed 0, epoch 5. Percent success on the identical 50 tasks. The initial S0 row is a weak, gate-ineligible fixed-epoch baseline. D0 also missed the original gate. These are observations of the requested checkpoints.

|Model|Default|Red|SNP1|
|---|---:|---:|---:|
|D0|70|10|68|
|D7|90|4|80|
|S0|18|22|18|
|S7|94|76|82|
|C0|70|46|70|
|C7|90|84|82|

**The S and C interactions have different interpretations.** S improves on both Default and Red from a very low S0 baseline. For C versus D, the added benefit is concentrated on Red. D deteriorates by six points on Red for 0→7 and 6→7. That contributes six points to each comparison against D.

|Contrast|Change|Red effect X|Red effect reference|Red interaction, conditional 95% CI|Default interaction|Red minus Default|SNP1 interaction|
|---|---|---:|---:|---:|---:|---:|---:|
|S−D|0→7|54|−6|60 [42.1,77.1]|56|4|52|
|C−D|0→7|38|−6|44 [27.5,60.8]|0|44|0|
|C−S|0→7|38|54|−16 [−37.5,7.8]|−56|40|−52|
|C−D|4→5|18|10|8 [−12,28]|−10|18|−12|
|C−D|6→7|48|−6|54 [33.3,74.5]|0|54|−26|
|C−D|4→6|−4|8|−12 [−34,9.6]|2|−14|26|
|C−D|5→7|26|−8|34 [17.3,51.0]|12|22|12|
|C−D|(5→7) − (4→6)|30|−16|46 [14,77.6]|10|36|−14|

All entries are percentage points. The Red interaction for adding inverse depends on residual at fixed SIGReg. The additional Red-minus-Default interaction is 36 [−2.0,75.5]. Its interval includes zero. This is exploratory and estimates training-seed variability poorly. The 0→7 change combines three losses. See [all one-bit pairs](seed0.csv), [matched and individual seeds](interactions.csv), [deployment](deployment.csv), [checkpoint sources](cells.csv) and [task outcomes](outcomes.csv).

The reference three-training-seed means reproduce Default/Red 66.0/6.7 for D0, 90.0/8.0 for D7, 87.3/77.3 for S7 and 84.7/78.7 for C7. No pooling of evaluation seeds. The S0/C0 contrasts use only seeds available to all four terms.

![Joint deployment interactions](interactions.png)

## Which latent changes accompany these results?

At training seed 0, C6→C7 reduces temporal offset energy from 0.1437 to 0.0098 and Red Q from 0.501 to 0.066. D6→D7 reduces offset energy from 0.2141 to 0.1390 while Red Q worsens from 2.946 to 4.208. A reduction alone cannot establish robust prediction. S0 has very low Red state variance (0.00407 versus TRAIN radius squared 19.109) and Red H1 action energy 0.000132 in TRAIN units. Its ratio metrics warrant caution. S7 retains strong Red action effects.

|Joint H1, mean over three training seeds|Offset A|Error E|Tracking NSE|Red action energy|Replacement Δ response NSE|Replacement Δ native regret|
|---|---:|---:|---:|---:|---:|---:|
|D7|.2288|.2696|1.179|.1252|−.353|+.0106|
|S7|.1957|.0842|.431|.3530|+.301|−.0135|
|C7|.0168|.0208|1.248|.3490|−.016|−.0072|

The S7 substitution increases temporal Q by 0.385 [0.344,0.427] and centered H1 response NSE by 0.301 [0.249,0.351]. Its H1 native regret change is −0.0135 [−0.0412,0.0015]. Tracking is supported. Evidence of a ranking benefit remains inconclusive. C7 has little discrepancy and substantial action energy. The current endpoints cannot establish a monotone transition, a best p, causal mediation of control, or generalization beyond these conditions.

[Cluster estimates](clusters.csv) · [Within-seed pooled metrics](mechanism.csv) · [Means](mechanism_means.csv) · [Paired uncertainty](joint_paired.csv) · [Latent interactions](latent_interactions.csv) · [Pending diagnostic caches](missing.json)

![Seed 0 measured pairing curve](sweep.png)

## Why did the physical regret differ?

The original numbers reproduce with identical physical scoring on the same 480 candidates. There is no divergent score computation. Candidate choices differ. Native means below are dimensionless block regret. Full visual repair replaces visual endpoints only. Full oracle uses true visual and proprioceptive endpoints with the native cost.

|Frozen model, Red H1, step 10k|Legacy native|Harmonized native|Visual only|Proprio only|Visual repair|Full oracle|
|---|---:|---:|---:|---:|---:|---:|
|D7 Residual|.594|.594|.418|3.021|.219|.496|
|S7 Residual|5.145|5.145|5.090|2.225|.401|.320|
|C7 Residual|5.162|5.162|5.076|5.342|.262|.331|

At start 0 (episode 0, control 75, goal 90), block cost is 0.07276 at physical optimum ID 0. All three S7 and C7 residual initializations select ID 27. Squared position error 19,906.90 px² and wrapped angle −1.00845 rad yield cost 58.11352 and regret 58.04076. D7 chooses ID 31 (34.65 px², +0.09607 rad, cost 0.16237, regret 0.08962). Start 0 contributes 84.9% of the S7−D7 mean difference. S7−D7 is +4.551 [−0.288,12.821]. Omitting starts 0 and 3 post hoc gives −0.075. This is a sensitivity analysis only. Retain every start for the primary comparison. The result gives no general D7 control advantage.

[Legacy per-start rows](legacy.csv) · [Harmonized Direct and Residual](harmonized.csv) · [Selections, repairs and paired changes](physical.csv) · [Matched differences](physical_paired.csv) · [Physical bank costs](physical_costs.csv) · [Start 0 trace](trace0.csv)
