# Appearance, action response and translation equivariance on PushT

**Reduced response size alone cannot explain the smaller Red–Default discrepancies.** Separately normalizing every observed action response to unit length still gives lower discrepancies for D5 than D4, and D7 than D6. The Red response predictors for D5 and D7 nevertheless perform worse than a predictor with zero action response.

![Three comparisons](overview.png)

## Prediction, motion and physical information

Epoch 5 joint seed 0. The first three columns after the model use the individual TRAIN/default state variance as a common divisor within each model. Temporal data cover 270 observed transitions. Response energy and NSE use the distinct 15-start, 32-action bank. The last two columns use the actual Red origin latent with a TRAIN/default readout.

|Model|Transition|Error|Action energy|Response NSE|Block RMSE px|Angle MAE °|
|---|---:|---:|---:|---:|---:|---:|
|D4|.1596|.3977|.1528|2.028|63.77|55.34|
|D5|.0918|.2686|.1441|1.875|49.18|20.08|
|D6|.1225|.3607|.1279|1.871|33.32|48.01|
|D7|.0684|.2880|.1164|2.052|36.16|19.23|
|S7|.1839|.0342|.3606|.368|71.63|33.03|
|C4|.2357|.1145|.2671|.508|27.33|10.74|
|C5|.1621|.0415|.3004|.478|24.40|7.23|
|C6|.3167|.1587|.3508|.593|20.14|9.86|
|C7|.1932|.0127|.3456|.291|13.93|6.51|

D4→D5 and D6→D7 both lose roughly 43–44% of normalized Red temporal energy. The fixed-history Red response energy changes are −.0086 [−.0338, .0172] and −.0115 [−.0327, .0085]. Both include zero. Relative to Default the amplitude attenuation is substantial. D7’s Default action energy is .3434 versus .1164 on Red. The Default and Red changes cannot be reduced to one common scaling of both domains.

Some physical information may be less accessible. D6→D7 observed displacement readout error rises from 10.88 to 13.30 px and observed rotation error from 7.58° to 10.56°, while current angle decoding improves. D4→D5 displacement improves from 18.81 to 15.28 px. S7 has strong response fidelity and poor coordinate transfer. The readouts test linear transfer under a color shift and cannot determine irreversible information loss. Full state, endpoint, forecast, displacement and action-specific readouts appear in [diagnostics](diagnostics.csv) with [intervals](intervals.csv) and [paired changes](effects.csv).

## Separating amplitude from alignment

For Default vector array X and Red Y, use the full flattened vectors across windows or across start-centered actions. Set r = ‖Y‖/‖X‖ and U = 2(1 − cos(X,Y)). Then EΔ = ‖Y−X‖²/‖X‖² = (1−r)² + rU. The exact symmetric decomposition of a model-pair change allocates mean(r) × ΔU to alignment and Δ[(1−r)²] + mean(U) × Δr to relative amplitude. This splits the product interaction equally. It is a descriptive accounting convention. It cannot identify a causal fraction. Uniformly shrinking both domains leaves EΔ unchanged.

|Pair|Temporal ΔEΔ|Size|Alignment|Action ΔEΔ|Size|Alignment|
|---|---:|---:|---:|---:|---:|---:|
|D4→D5|−.621|−.091|−.530|−.415|−.036|−.379|
|D6→D7|−.172|−.042|−.130|−.131|−.012|−.119|
|C4→C5|−.323|+.002|−.325|−.109|+.015|−.124|
|C6→C7|−.391|+.011|−.402|−.407|+.003|−.410|

The global angle includes the distribution of magnitudes across samples. As a second test, normalize every action response independently before computing mean squared distance. The paired changes are −.566 [−.644, −.498], −.234 [−.319, −.149], −.061 [−.188, .073], and −.429 [−.476, −.385], respectively. C4→C5 is inconclusive under this stricter control. See [decomposition](decomposition.csv).

## A. Oracle corrections

Keep the same three history frames, action chunks and proprioception. Let bᵢ = Redᵢ − Defaultᵢ, measured only on the 384 visual coordinates. Baseline uses Red directly. Subtract bₜ from all history frames for Constant or bᵢ from each corresponding frame for Framewise. The latter reconstructs Default history, verified against Default forecasts. The origin of both corrected histories is Default. For both, add bₜ to the raw output for a common present-time inverse. For Framewise this explicitly carries the last observed offset forward. Its true future inverse is unknown. Baseline uses identity.

All entries below are Q against the true Red endpoint with the same Red persistence denominator. Raw corrected outputs lack the return translation. Their large errors include a coordinate mismatch. The [full table](experiment_A.csv) also scores raw outputs against Default with Default persistence and gives decoded Red endpoint errors after inversion.

|Model|Baseline|Constant raw|Framewise raw|Constant + bₜ|Framewise + bₜ|
|---|---:|---:|---:|---:|---:|
|D5|2.9258|11.600|11.641|1.3609|1.3655|
|D7|4.2080|18.281|18.337|1.9454|1.9605|
|S7|.1861|5.052|5.053|.5149|.5143|
|C5|.2562|.511|.512|.1696|.1698|
|C7|.0658|.182|.183|.0728|.0728|

Framewise minus Constant changes Q by +.0151 [.0108, .0199] on D7 and +.0046 [.0020, .0073] on D5. Both small changes worsen Q. Three other primary models change by less than .001 in absolute value. Even on D7, squared output difference divided by Red transition energy is only .00146. This intervention finds little additional predictive benefit from replacing the older visual history. It does not establish that the full past is unused.

Across seeds 0/1/2, Constant improves D7 each time, worsens S7 each time, and changes C7 by +.0070, −.0012 and +.0058. In particular, the seed-0 C7 sign does not generalize to all three seeds. See [paired intervals](experiment_intervals.csv) and [trajectory contributions](episode_errors.csv).

### Future-oracle upper bound, isolated

[Future-only results](future_oracle.csv) add bₜ₊₁ after prediction. No model sees this offset. Framewise Q becomes .0751, .0747, .0227, .0509 and .0290 for D5, D7, S7, C5 and C7. This uses the true future and algebraically reduces the error numerator to Default forecast error. The denominator remains Red transition energy. It is a privileged diagnostic, with no guaranteed ordering or deployable performance interpretation. Small differences between the two input corrections say little about future drift. For D7, the energy of bₜ₊₁−bₜ alone equals 2.031 times observed Red energy.

## B. Predictor equivariance

On Red history, apply T with b = −bₜ. On Default use +bₜ. Compute the mean squared Euclidean norm of f(Tx) − f(x) − b at the visual endpoint using the full native predictor. Verify it equals the difference in predicted increments. For residual models these are the learned residual outputs. The [full table](experiment_B.csv) includes raw values, TRAIN variance normalization, transition normalization and division by shift energy. The actual shift varies between windows and stays fixed across the three input slots. Equal uses the same direction at 0.1 TRAIN radius per window. Random averages 16 fixed isotropic directions at that radius, random seed 20261214. Coordinates are specific to each encoder.

|Red input|Raw E equiv|Actual / shift²|Equal / shift²|Random / shift²|
|---|---:|---:|---:|---:|
|D5|87.337|.240|.755|.087|
|D7|100.851|.242|.709|.077|
|S7|23.133|.080|.294|.133|
|C5|8.018|.300|.374|.071|
|C7|1.668|.153|.145|.032|

C7 is least sensitive under both fixed-size tests among the five. S7 has the lowest ratio at the actual shifts. The two comparisons use different magnitudes. C7 also experiences smaller natural offsets. Synthetic equivariance and Red accuracy are distinct. Let e be original Red error and h the corrected minus original prediction. The change in Q is (mean ‖h‖² + 2 mean ⟨e,h⟩) / Red energy. D7 gives 4.334 − 6.596 = −2.263 while S7 gives .401 − .072 = +.329. A large deviation from equivariance can cancel an existing error.

## Scope and reproduction

Use the local private caches and the [parent replay protocol](../objective_appearance_dynamics_2026-12-14/PROTOCOL.md). Paired whole-episode bootstrap with 10,000 draws, RNG 20261214, 15 independent resampling units per bank. Intervals condition on checkpoints. No multiplicity adjustment. Joint epoch 5, one-step H1, adaptation off. D7, S7, C7 include independent seed 1/2 repetitions for A/B. The action and decomposition panels are seed 0 only. The two banks share episodes and differ in queries. They cannot be pooled as independent evidence.

For the H1 action bank remove each start's mean over 32 actions from observed and predicted endpoints separately. Action energy is mean squared centered length. Response NSE divides pooled centered error by pooled observed energy, where one corresponds to predicting a constant. The separate start_NSE column equally averages the 15 start ratios and reproduces the original D7/S7/C7 references. No new simulation. Missing D4/D5/D6 responses were inferred on the existing bank. C4 was replayed to verify its unpinned cache within .0002. Historical native cache coordinates were unscaled by √384. The original ridge helper fits only 864 disjoint TRAIN/default origins with λ=1. Decode XY and sin/cos angle, recover angle with atan2 and report wrapped absolute degrees. A separate delta probe uses displacement and wrapped rotation. Action-specific block NSE centers decoded and true XY within starts. Rotation error compares wrapped differences to candidate 0 over the 31 alternatives.

Run in this directory. GPU scripts require idle GPU 0 and native locks. With private inference caches already present, run only diagnostics, results and plot. Original training jobs on GPUs 1 and 2 remain separate. No deployment or weight updates.

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 SDL_VIDEODRIVER=dummy
P="$HOME/.venvs/adajepa/bin/python"
"$P" gpu.py
"$P" diagnostics.py
"$P" experiments.py
"$P" results.py
"$P" plot.py
```

[Action sources](action_provenance.json) · [Diagnostic inputs](diagnostic_sources.json) · [Inference checks](inference.json)
