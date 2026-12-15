# Does the joint predictor track changes in the Red–Default offset?

On held-out Red, S7 predicts much of the appearance-dependent displacement. C7 exhibits little such displacement. D7 has substantial displacement and its prediction increases squared error relative to predicting zero change in offset.

![Offset energy, tracking error and transfer](tracking.png)

## Matched replay

Epoch 5, H1, 15 validation trajectories × 18 aligned windows, 3 history slots at stride 5. Both colors come from exact-pose renders of the same physical replay. The 20 action and proprioceptive coordinates match exactly at all slots. Only the 384 visual coordinates are scored. Each checkpoint uses its own encoder for both observations and targets. Only history and actions enter prediction.

Let d and r be the actual Default and Red displacements, and D and R the corresponding predicted displacements. For each checkpoint, A, P and E are mean squared vector norms of r−d, R−D and (R−D)−(r−d), each divided by the mean squared distance from the TRAIN Default centroid across 864 origins. Raw squared norms are in seeds.csv. NSE = E/A uses pooled sums. Zero predicted offset change gives 1. Cosine uses the flattened stack of vectors. Red Q divides Red endpoint squared error by Red transition energy.

|Model|A|P|E|NSE [95%]|Cosine|A / normalized Red motion|Red Q|
|---|---:|---:|---:|---:|---:|---:|---:|
|D7|.1412|.2541|.2499|1.773 [1.561, 1.996]|.386|1.911|3.332|
|S7|.0989|.0751|.0332|.337 [.310, .373]|.818|.553|.192|
|C7|.0095|.0045|.0089|.943 [.864, 1.054]|.385|.049|.067|

Ratios are calculated within each training seed and averaged equally over seeds 0–2. The motion ratio is a scale diagnostic and can exceed one. Intervals use 10,000 paired trajectory bootstrap draws across models, transformations and seeds, conditional on the fitted models and maps. They exclude training-population uncertainty. The 270 windows overlap. All comparisons are exploratory.

S7 beats zero drift on 94.6% of windows averaged over seeds. Reusing the previous observed offset increment gives NSE 1.017. Averaging squared errors after each of the 17 nonzero circular shifts of predictions within each episode gives 1.739. This tests temporal correspondence descriptively. S7's projection coefficient onto true drift is .712, so magnitude recovery remains incomplete.

## Does the difference help Red prediction?

The offset error vector is exactly the Red endpoint error minus the Default endpoint error. Common errors can cancel. An additional paired diagnostic replaces the Red predicted displacement by the Default predicted displacement at the Red origin. This uses paired Default observations and no future offset. It is equivalent to the earlier framewise correction with current-offset restoration. The native minus transferred Q differences are in transfer.csv.

|Model|Transferred Q|Native Q|Difference [95%]|
|---|---:|---:|---:|
|D7|1.868|3.332|+1.463 [1.088, 1.864]|
|S7|.577|.192|−.385 [−.425, −.343]|
|C7|.071|.067|−.004 [−.009, .003]|

## Loss comparisons and coordinate interventions

Seed 0 only for matched ablations. All these fits use SIGReg. Adding residual prediction reduces A in all four comparisons. D4→D5 (.3065→.1285) and D6→D7 (.2141→.1390) both worsen NSE (1.376→2.112 and 1.781→2.105). C4→C5 (.1086→.0237) worsens NSE (.990→1.498). C6→C7 (.1437→.0098) improves it (1.088→.952). C5→C7 suggests additional suppression with inverse supervision under residual prediction. These comparisons cannot isolate SIGReg or identify which S7 loss produces tracking. Other ablation seeds are pending.

Five-fold paired Red-to-Default calibration on 216 other trajectory windows per fold uses origins only, with inverse mapping of predicted endpoints back to Red. Default predictions are unchanged. Scale and rotation are centered at the Red calibration centroid. Similarity combines centroid translation, radius scaling and proper orthogonal alignment. The rotation has an identity tie-break in underdetermined directions. These are diagnostic oracle maps.

|Offset NSE|Native|Translation|Scale|Rotation|Similarity|
|---|---:|---:|---:|---:|---:|
|D7|1.773|1.041|1.016|1.869|.657|
|S7|.337|.972|.334|.684|.353|
|C7|.943|.910|.943|1.299|1.224|

S7 translation reduces P from .0751 to .0052 and worsens Red Q to .556. Similarity largely preserves tracking. D7 similarity improves tracking but leaves Q above one. These findings concern the behavior of a fixed predictor on one color shift. They do not identify a visual-only pathway, exclude proprioceptive interactions, distinguish action effects from history cues, or establish closed-loop control.

## Reproduction

In the local AdaJEPA environment run run.py on CPU, then aggregate.py and plot.py. The archived episode summaries suffice for aggregation. Full inference requires local joint checkpoints, the audited private similarity cache and native code. inputs.json records verified source hashes. The runner checks history continuity, paired inputs, the endpoint identity and agreement with the previous Red Q within 0.0001 across 51 conditions. Aggregation checks the squared error decomposition and native Q against the earlier oracle replay. intervals.csv and contrasts.csv give trajectory intervals. seeds.csv separates training seeds.
