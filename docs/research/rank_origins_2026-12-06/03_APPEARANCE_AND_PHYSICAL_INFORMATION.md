> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# 03. What variation was reduced, and was physical information lost?

## Paired appearance decomposition

For the same physical window i rendered in default/blue/green, let z_ic be its state feature. Decompose it into its mean across colors and its residual from that mean. The pooled population covariance equals covariance of the color-averaged physical windows plus the mean within-window color covariance. This includes state-dependent color interactions; subtracting only a global color centroid would miss them.

The between-window term is **not automatically task-relevant information**: it can contain any varying visual property of the window. Conversely, small appearance variance does not prove that unseen red is aligned. This decomposition uses only three TRAIN colors and fixed paired states.

|PushT model|Pooled state rank|Color-averaged state rank|Within-window appearance variance fraction|Appearance covariance trace|
|---|---|---|---|---|
|C6|94.084|93.512|0.24193%|0.90712|
|C7|27.758|27.756|0.00293%|0.00999|

The large C6→C7 rank reduction remains after averaging out TRAIN-color variation:93.51→27.76. C6 already allocates only about0.242% of pooled variance to those color changes, versus about0.00293% for C7. Therefore the reduction cannot be explained solely as removing the measured within-window TRAIN-color component. Most of the rank difference is present in variation across color-averaged physical windows.

This does not identify particular removed semantic axes. Different encoders have different coordinates, effective rank is an entropy statistic, and a weak coordinate may remain decodable. At C7's tiny appearance energy, the appearance component's effective rank is especially unsafe to interpret as semantic complexity. D6 lacks the paired blue/green cache, so that appearance contrast is explicitly unavailable.

## Matched physical probes: PushT

Fit linear ridge on864 TRAIN/default windows from48 trajectories, with fixed alpha1 and a common full-feature RMS scale. PCA for top16 and its complement is fit only on TRAIN. Evaluate270 windows from15 disjoint validation trajectories per condition. Across D6/D7/C6/C7, episode/transition identities and physical labels match exactly. L has its own physical labels and is not treated as the same dynamics as T.

XY error below is sqrt(mean squared Euclidean block-position error), in pixels. Orientation is obtained from sin/cos readout, with wrapped angular RMSE in radians. These are state readouts from observed visual features, not predictor endpoint readouts or planning interventions. Full and restricted probes are independently fit in their allowed feature spaces. No red hyperparameter is selected.

|Model|Condition|Full XY RMSE|Top16 XY RMSE|Tail-after16 XY RMSE|Full angle RMSE|
|---|---|---|---|---|---|
|D6|default|17.630|48.817|71.873|0.155|
|D6|redBlock|33.316|50.986|80.459|1.057|
|D6|snp1|19.831|49.545|71.545|0.148|
|D6|snp5|24.121|50.983|72.473|0.192|
|D6|L|58.877|95.535|79.397|0.988|
|D7|default|8.819|46.741|71.103|0.112|
|D7|redBlock|36.155|47.074|60.023|0.516|
|D7|snp1|10.866|46.880|69.349|0.122|
|D7|snp5|15.473|48.297|67.808|0.150|
|D7|L|47.937|95.902|82.759|0.611|
|C6|default|18.777|54.405|65.666|0.135|
|C6|redBlock|20.143|58.178|54.092|0.217|
|C6|snp1|20.538|55.079|66.870|0.140|
|C6|snp5|21.626|55.255|64.885|0.169|
|C6|L|57.892|117.865|61.412|1.054|
|C7|default|9.994|48.630|70.820|0.093|
|C7|redBlock|13.934|48.660|71.007|0.158|
|C7|snp1|10.802|48.310|69.834|0.092|
|C7|snp5|12.295|49.018|69.378|0.105|
|C7|L|43.968|97.483|76.746|0.544|

C7 retains better linear access to block position/orientation than C6 despite its lower state and action rank. Red full XY RMSE improves20.143→13.934px. The paired15-trajectory bootstrap difference (C7−C6) is−6.209px,95% interval[−8.184,−4.128]. Default, SNP1 and SNP5 also improve; the L difference's interval includes zero. These are conditional diagnostic intervals, not independent encoder-training uncertainty or multiplicity-adjusted claims.

D6→D7 red XY error instead changes33.316→36.155px, difference+2.839 with interval[−4.201,9.804], unresolved. Full angular error improves. Physical information has multiple components, so a single position number is not a complete information inventory.

Low rank does not imply top16 suffices: C7 red top16 XY error48.660px is much worse than full13.934px. Remaining directions jointly matter for this decoder. The tail-only decoder also performs poorly; the benefit is not that all useful information resides in either isolated subset. These within-model PCA subspaces do not identify axes removed by switching between encoders.

## Medium epoch probes and an explicit readout-transfer control

Use the same256 TRAIN diagnostic windows, with five episode-disjoint folds (all256 source episodes are distinct). At pre-specified available epochs1/3/5/10/15/20, fit a default-only full/top16 ridge within each fold. PCA and centering/scaling are fit only on that fold's training rows. Physical labels are at window offset10 for current state and15 for next state, matching the cached visual feature timestamps. This is cross-validation within TRAIN, not an untouched benchmark validation cohort.

C7 default current-position RMSE improves0.0749→0.0571 maze units from epoch1→20 while state rank increases7.99→23.08. C0 position RMSE worsens0.3014→0.4010 while its rank decreases14.79→12.88. Lower rank is not universally associated with better physical decoding.

![Appearance versus readout](appearance_and_readout.png)

S7 shows large default-to-blue/green transfer errors even though both colors appeared in training. To avoid mislabeling transfer failure as information loss, an explicitly **post-hoc** control fits the same-budget decoder separately within each TRAIN color, at epoch20 for all six models, on identical folds and with unchanged regularization. No red calibration is involved. The original transfer errors are retained:

|Model|Test color|Default-fit XY RMSE|Same-color-fit XY RMSE|Same-color velocity RMSE|
|---|---|---|---|---|
|D0|default|0.520|0.520|3.283|
|D0|blue|2.445|0.840|3.067|
|D0|green|0.899|0.590|3.261|
|D7|default|0.058|0.058|2.738|
|D7|blue|1.823|0.437|3.668|
|D7|green|0.162|0.074|2.754|
|S0|default|0.429|0.429|3.256|
|S0|blue|0.544|0.464|3.244|
|S0|green|0.574|0.470|3.255|
|S7|default|0.058|0.058|2.626|
|S7|blue|3.159|0.059|2.655|
|S7|green|2.599|0.058|2.635|
|C0|default|0.401|0.401|3.255|
|C0|blue|0.619|0.419|3.302|
|C0|green|1.101|0.453|3.266|
|C7|default|0.057|0.057|2.805|
|C7|blue|0.057|0.056|2.804|
|C7|green|0.057|0.057|2.799|

S7 blue/green position errors fall from3.159/2.599 to0.0594/0.0579 under within-color readout. Thus position remains linearly accessible on those TRAIN-color cohorts; the default decoder's coordinate transfer fails. C7 transfers the default decoder across TRAIN colors much more consistently. Neither observation establishes unseen-red performance or closed-loop navigation.

Velocity readouts deserve a negative conclusion: the matching fold-wise mean-target baseline has current-velocity RMSE2.471, while the reported epoch20 same-color probes are generally worse. Accurate position readout must not be described as preservation of full x/y/vx/vy state. A single-frame visual feature need not encode instantaneous velocity; the predictor also receives history/proprio. The mean-position baseline is2.666 maze units, making the position improvements substantial on this cohort.

The CSV additionally separates actual-next and predicted-next decoding, with the same current-state-trained readout. This distinguishes representational readout error from extra predictor-output mismatch, but neither alone identifies a physical mechanism. No physical readout intervention was deployed.

## Supported conclusion and remaining cause question

The evidence supports **redistribution of variance across physically varying states with retained, condition-dependent physical readout and action fidelity**, rather than a universal preference for small rank or a claim that only appearance directions disappear. It does not identify which objective term creates that redistribution or which directions are causally necessary for planning.

A cleaner causal test needs residual-only epoch trajectories under matched inverse/SIGReg objectives, repeated encoder-training seeds, and controlled subspace/score interventions evaluated on held-out decisions. The currently authorized PushT seed repetitions cover D0/D7/S7/C7 and do not automatically add matched D6/C6 training repetitions. No such extra training or intervention is launched here.
