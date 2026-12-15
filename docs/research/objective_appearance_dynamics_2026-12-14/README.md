# When does residual prediction transfer to an unseen block color?

**On the 270 matched PushT windows, adding residual prediction improved Default Q in all four pairs. Red Q improved in both cross-color pairs and worsened in both default-only pairs.** Observed transitions became more similar across colors in all four. This challenges explanations based on transition consistency alone.

[Decision memo](DECISION_MEMO.md) · [Protocol and commands](PROTOCOL.md) · [Inventory](INVENTORY.md) · [Checks](validation.json) · [Source hashes](provenance.json)

## Joint training, seed 0, epoch 5

Smaller values favor alignment for the first two metrics. Q measures one-step squared prediction error relative to copying the current latent. Smaller is better and 1 is parity. Each row compares models trained jointly with identical auxiliary settings. All intervals below resample the same 15 trajectories and hold checkpoints fixed.

|Pair|Red state gap / r|Observed EΔ|Default Q|Red Q|Change in Red Q [95% interval]|
|---|---:|---:|---:|---:|---:|
|D4→D5|1.208→1.033|1.312→0.691|0.179→0.037|2.491→2.926|+0.435 [0.108, 0.766]|
|D6→D7|1.064→1.108|0.895→0.723|0.182→0.027|2.946→4.208|+1.262 [0.987, 1.517]|
|C4→C5|0.544→0.282|0.476→0.153|0.174→0.053|0.486→0.256|−0.230 [−0.269, −0.193]|
|C6→C7|0.567→0.179|0.444→0.054|0.223→0.031|0.501→0.066|−0.435 [−0.498, −0.383]|

![Matched metrics and separate planning context](figures/context.png)

The [combined table](primary_pairs.csv) includes both TRAIN radii and the numerator and denominator scales. The right panel uses separate seed-100 CEM tasks with adaptation on. All 16 published Red counts reproduced, including D5 rising from 2% to 12% as Q worsens. With 50 tasks per cell this is descriptive. The first three panels use adaptation off, one recorded action sequence per physical window and no planner.

## What changed?

- **The denominator matters.** In D4→D5, Red error energy divided by TRAIN variance fell from 0.398 to 0.269. Observed transition energy in the same units fell faster, from 0.160 to 0.092. In D6→D7 these changes were 0.361→0.288 and 0.122→0.068. Thus D lost ground relative to persistence even as radius-normalized error improved. Predicted/observed energy ratios rose from 1.98 to 3.58 and 2.79 to 4.73. Direction cosine improved in both. Describing all aspects of forecasting as worse would be misleading.
- **Observed and predicted changes differ.** In C6→C7, Red observed EΔ fell from 0.444 to 0.054, predicted EΔ from 0.444 to 0.028, and prediction energy relative to observation moved from 1.074 to 0.959. D4→D5 improved observed EΔ more than C4→C5 did, yet had the opposite Q change. The D6→D7 state change of +0.044 has an interval spanning zero [−0.013, 0.104].
- **Variance alone fails.** C5 and C7 Red state traces were 323.6 and 332.8 in their respective units. Their Q values were 0.256 and 0.066, and historical success 58% and 84%. In the separate [32-action supplement](../residual_collapse_recovery_2026-12-07/action_supplement.csv), Default H3 response NSE favored C5 (0.246 vs 0.383). No new action bank was run.
- **Color support matters.** C7 appearance variance divided by TRAIN variance was under 0.0001 on the three supported colors and 0.0061 including Red. D7 gave 0.429 and 0.446. C7 nevertheless has Red Q above its Default Q. D7 gives 4.170 on Blue and 0.711 on Green. Both colors are unseen for D. Large between-state variance need not contain task information.

![Four-color prediction](figures/colors.png)

## Objective interactions

The residual effect on Red Q in C minus that in D was −0.665 [−1.011, −0.325] with SIGReg and −1.698 [−1.976, −1.411] with inverse plus SIGReg. For observed EΔ these interactions were +0.298 and −0.219. Signs depend on the objective and metric.

![Paired changes and interactions](figures/effects.png)

With SIGReg present, adding inverse shifted the residual effect on Red Q by −0.206 in C and +0.828 in D. With inverse present, adding SIGReg shifted it by −0.705 in C and +2.364 in D. Without SIGReg, C2→C3 worsened Q (0.273→0.543) while D2→D3 improved it (4.195→3.093). C3 retained measurable Red variation (trace 0.392, transition energy 0.110). D1 and C1 had near-zero variation around 1e-11 and receive no Q ranking. D0 and C0 gave 4.195 and 0.483. C changes both color exposure and pairing relative to D. The [modifier table](modifiers.csv) gives paired intervals.

## Independent training seeds

|Model|Red Q seed 0|Seed 1|Seed 2|Mean ± sample SD|Mean state gap|Mean observed EΔ|
|---|---:|---:|---:|---:|---:|---:|
|D0|4.195|3.366|4.986|4.182 ± 0.810|1.016|1.093|
|D7|4.208|2.962|2.825|3.332 ± 0.762|1.100|0.725|
|S7|0.186|0.204|0.186|0.192 ± 0.010|0.999|0.753|
|C7|0.066|0.069|0.066|0.067 ± 0.002|0.176|0.052|

C7 has the lowest Red Q in this subset for every training seed. S7 beats D7 on Q even when S7 has higher EΔ in seeds 1 and 2. The four residual toggles still have only one joint training seed each. Evaluation repeats cannot fill missing factorial cells. [All replication points](replication.csv)

## Frozen-encoder checks on a separate cohort

Each cell averages three predictor initializations. Within each row the encoder and evaluation windows were fixed. These metrics use 1,024 validation windows and a fixed Default-trained endpoint readout.

|Study and encoder|Default Q Direct→Residual|Red Q Direct→Residual|Red block RMSE px Direct→Residual|
|---|---:|---:|---:|
|[Matched](fresh.csv) S7|0.085→0.074|0.713→0.213|84.20→96.23|
|Matched C7|0.079→0.071|0.149→0.098|11.51→14.10|
|[Legacy](legacy_fresh.csv) C6|0.370→0.449|0.696→0.610|20.99→27.62|
|Legacy C7|0.082→0.071|0.146→0.100|11.93→14.21|

Predictor choice changes Q even at fixed geometry. Lower Red Q coexists with worse decoded block position in all four averages. A biased prediction can cancel readout bias. The designs differ in training schedules, and neither comparison identifies a planning benefit. See the [decoder decomposition](../paper_b_review_2026-12-05/10_FROZEN_ENCODER_FRESH_PREDICTORS.md).

## Data files

[Model/color metrics](metrics_per_model_color.csv) · [Pair effects](paired_residual_effects.csv) · [Intervals](intervals.csv) · [Cluster means](per_trajectory_metrics.csv) · [Variance components](variance.csv) · [Row identities](window_ids.csv.gz) · [Original controls](controls.json). Full features stay outside Git. Read the [decision memo](DECISION_MEMO.md) before attributing mechanisms.
