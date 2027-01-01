# RQ1 decision • PushT inverse dynamics

**Keep the decoding claim. Narrow physical prediction to the measured readouts. Drop the claim of a replicated positive control interaction.** Results below use Cross seed 0 for discovery and equal means over independently trained seeds 1 and 2 for replication. Intervals condition on the fitted checkpoints and probes.

![Inverse effects by seed](inverse_effects.png)

## Evidence for the decision

- **Representation.** Red action R² rose from 0.595 to 0.761 with residual prediction (C5→C7). The changes were +0.160 and +0.172, mean +0.166 [0.119, 0.236]. Direct prediction (C4→C6) gained more, +0.349 [0.293, 0.422]. The interaction was −0.183 [−0.256, −0.116]. The extra gain on Red relative to Default was +0.016 [−0.013, 0.049] for residual and +0.061 [0.028, 0.100] for direct.
- **Agent motion.** True agent displacement alone decoded actions at R² 0.794. Adding observed visual displacement gave incremental R² of −0.083 for C5 and −0.100 for C7. No model beat this baseline on average. The visual-only improvement could reflect agent motion. The larger ridge model may also transfer poorly. In contrast, adding predicted visual changes improved incremental R² for contact block displacement from 0.599 to 0.850. This control uses privileged test labels.
- **Physical prediction.** Red contact block displacement RMSE from predicted latents fell from 7.03 to 4.24 world units for C5→C7 and changed from 8.25 to 8.43 for C4→C6. The interaction in error was −2.98 [−4.29, −1.74]. Observed errors fell by 3.33 and 1.06 respectively, so a better decoder input can contribute to the prediction result. Both comparisons improved predicted position and orientation. The interaction was inconclusive for each of these two endpoints.
- **Response.** Red centered response NSE changed from 0.488 to 0.325 for C5→C7. Mean raw error sums fell from 23,918 to 18,608 and signal sums rose from 49,255 to 57,169. C4→C6 changed from 0.557 to 0.593, with error 25,741 → 38,335 and signal 46,218 → 64,649. Ratios are computed per seed. Raw scales can vary across encoders.
- **Control.** Red adaptive success was 29% → 44% for direct and 67% → 76% for residual. The corresponding Default rates were 53% → 66% and 75% → 82%. Extra Red gains were +2 pp for each, with intervals [−14.3, 18.6] and [−12.0, 15.7]. Residual had less headroom. The discovery interaction of +30 pp [4.1, 55.1] changed to −10 and −2 pp, mean −6 [−26.0, 14.3]. The replication does not establish a reversal either.

## Draft Results

On PushT, adding inverse dynamics to Cross training increased held-out Red action decodability in both replication seeds. The mean improvement in visual-displacement R² was 0.166 with residual prediction and 0.349 with direct prediction. Across 170 contact windows from 15 held-out trajectories, predicted block displacement RMSE decreased by 2.80 units with residual prediction, whereas the direct comparison was inconclusive (+0.18 units). In 50 matched adaptive planning tasks from 48 source episodes, Red success increased by 9 and 15 percentage points, respectively. The discovery interaction (+30 points) did not replicate (−6 points, paired 95% interval −26.0 to 14.3). Agent displacement alone decoded actions well, limiting attribution of the representation gain to block dynamics. Intervals condition on the two fitted replication seeds and do not quantify training-population uncertainty.

## Exploratory and pending at first release

Same seed 0 is a counterexample to a simple chain from decoding to physical prediction. S5→S7 Red R² rose from −0.446 to 0.604 and success increased by 30 pp, yet predicted contact displacement RMSE rose from 7.66 to 10.13. S4→S6 gained 0.496 R² and 14 pp. Same replication awaits four existing fits. Single-color replication increased decoding in both rows but contact displacement changes were inconclusive. Twelve Single deployment cells remain reserved. Cross mean NSE over the 16 original V5 colors changed by +0.027 for direct and −0.823 for residual. Inspect the individual signal energies before generalizing that equal-color mean. No panel-wide deployment claim follows.

[Updated estimates and intervals](RESULTS.md) · [Validation](validation.json) · [Live dependencies](watch.csv)
