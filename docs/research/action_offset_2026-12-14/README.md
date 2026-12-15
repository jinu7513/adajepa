# Prediction and suppression of action-dependent appearance effects

**S7 tracks the action-specific component on held-out Red across all three training seeds.** C7 has much less appearance variation to predict. D7 shows some action correspondence but its squared error exceeds zero response. The same ordering of centered offset errors relative to the zero baseline holds at H3.

![Matched offset results](offset.png)

## Joint epoch 5, three training seeds

H1 means, with paired 95% start bootstrap intervals for NSE. A, P and E are actual energy, predicted energy and error divided by squared TRAIN radius. A zero response gives NSE 1.

|Model|A|P|E|RMS ratio|Cosine|NSE [95%]|Permuted|Common NSE|H3 centered NSE|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|D7|.2288|.1989|.2696|.932|.371|1.179 [1.049, 1.332]|1.871|2.158|1.334|
|S7|.1957|.1180|.0842|.777|.755|.431 [.384, .488]|1.604|.337|.586|
|C7|.0168|.0061|.0208|.606|.107|1.248 [1.059, 1.472]|1.382|.843|1.291|

For S7, centered variation accounts for 71.2% of the bank's actual offset energy. Common and centered errors add to .0267 + .0842 = .1109. Pooled NSE over the whole bank is .404. S7 beats zero at all 15 starts when averaging per-seed start NSE. Dropping any one start gives .421–.446. Its native Red action-response NSE is .365 versus .666 after substituting predicted Default responses. The paired difference is −.301 [−.351, −.249]. Magnitude is still underestimated. D7 and C7 also beat random permutation, so their results allow limited action information.

## Same seed 0 visual encoder within each model

Joint uses its original predictor. Fresh means average over three initializations, with a common auxiliary encoder across all fresh models. Q uses the same 1,024 replay windows across these nine rows. All other columns refer to the H1 Red candidate bank. Common and response use original squared visual norms. See matched.csv for all metrics including physical goals.

|Model|Predictor|Q|Common|Response|Response NSE|Offset NSE|Native regret|Fix mean|Fix response|Block regret|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|D7|Joint|4.593|84.57|81.19|2.052|1.150|.1304|.1263|.0155|1.285|
|D7|Direct|4.423|82.34|81.74|2.066|1.259|.0430|.0239|.0164|.629|
|D7|Residual|2.428|49.50|66.45|1.680|.938|.0670|.1035|.0244|.594|
|S7|Joint|.184|9.73|41.65|.368|.439|.1063|.1083|.0053|5.265|
|S7|Direct|.713|39.06|50.08|.442|.632|.0983|.0785|.0086|4.963|
|S7|Residual|.213|15.54|54.27|.479|.552|.0748|.0735|.0057|5.145|
|C7|Joint|.067|4.83|34.19|.291|1.393|.1366|.1366|.0004|5.261|
|C7|Direct|.149|12.76|48.65|.414|1.225|.1605|.1028|.0009|5.865|
|C7|Residual|.098|11.02|55.69|.474|1.162|.0954|.1062|.0031|5.162|

D7 fresh Residual improves both error components. Default Q is .101 yet Red Q remains above copying. Its offset NSE interval [.842, 1.063] crosses one. A predictor change partly rescues performance. These data do not establish irreversible encoder information loss. H1 native regret can be low even with poor prediction. The D7 block regret advantage at H1 reverses for the joint models at H3, where D7/S7/C7 three-seed means are 1.229/.258/.130. A short bank and native cost normalization are insufficient to infer closed-loop success.

## Decision relevance

For joint D7/S7/C7 averaged over training seeds, H1 top-five inversion rates are .624/.153/.140. The RMS cost-gap interaction of centroid and centered errors is .351/.045/.037. Mean signed interaction contributions to distortion between the optimal and selected actions are +.374/−.031/−.022, including zero when correct. The selected pair depends on the predictions. These signed decompositions describe the realized choice, without identifying a causal effect.

Fresh H1 Red, Residual minus Direct, normalized by the true cost range. Extra goals average the 10 and 20 control replay goals within each start.

|Model|All gap RMS change|Top-five gap RMS change|Original regret change [95%]|Extra regret change [95%]|
|---|---:|---:|---:|---:|
|D7|+.1073|−.0107|+.0240 [−.0090, .0751]|+.0410 [−.0071, .1044]|
|S7|+.0375|−.0068|−.0236 [−.0582, −.0024]|−.0212 [−.0683, .0395]|
|C7|+.0501|+.0001|−.0651 [−.1581, .0222]|−.0134 [−.0394, .0130]|

Only S7 shows a clear reduction of original top-five gap RMS [−.0141, −.0007]. Its top-five inversion rate difference still spans zero. Removing predicted color-specific visual responses changes joint S7 regret from .1156 to .1021, a difference of −.0135 [−.0411, .0015]. Substituting true color-specific responses gives .0179. The contribution to visual prediction is stronger than the evidence for a selection benefit.

## What could cause suppression?

The dataset samples three same-color pairs for S and six ordered unequal pairs for C. Consider an idealized uniform draw conditional on an identical physical transition with fixed visual targets z1, z2, z3. Let V be the mean squared distance to their color centroid. If the predictor knows the physical outcome and input color but cannot see target color, the same-color draw has zero conditional target variance. With cross-color pairing, for input i the two other targets j and k give optimal mean (zj+zk)/2 and minimum squared error ||zj−zk||²/4. Averaging over inputs gives 3V/4 by the pairwise variance identity.

At 864 matched TRAIN Default/Blue/Green origins the hypothetical cross-color term divided by TRAIN radius squared averages .3150/.3619/.0000256 for D7/S7/C7. These are state-level diagnostics under a counterfactual uniform target draw. They are not measured training losses. The code uses deterministic keyed sampling across epochs. The formula captures uncertainty about target color given input color under the draw model. It neither forces every representation to suppress color nor proves transfer to unseen Red or centered dynamics. Matched S4/S5/S6 controls and changes to the pairing distribution remain open.

## Reproduction

[Protocol](PROTOCOL.md) details controls and limitations. In addition to the main scripts, run contrast.py, matched.py and pairing.py for paired intervention differences, encoder-matched tables and the three-color variance check. contrasts.csv stores intervention minus native regret, while ranking.csv stores absolute levels and architecture contrasts. All confidence intervals condition on trained checkpoints. The 18 model/mode/horizon checks cover 810 offset rows and 4,860 decisions. The separate 6-fit training provenance is in training.csv. No joint queue changes.
