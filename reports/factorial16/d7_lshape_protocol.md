# D7 real-L follow-up — 2026-11-29

The user requested D7 evaluation after observing D0/C0/C7 shape-transfer results.
Scope: real L only, CEM adaptive ON,50 episodes,seed100,horizon25,max20 replans,
selected epoch5 checkpoint. No additional noise sweeps or model retraining.

Use `scripts.eval_c7_lshape.command` and its checkpoint/target identity, with the
D7 checkpoint substituted and the exact existing C7 L segment pool unchanged.
The original model-selection records remain unchanged. Predictor-only online
adaptation and episode RNG reset follow the already tested production configuration.

Entry point: `python -m scripts.eval_d7_lshape --gpu 1`. The bounded worker waits
for the earlier baseline worker to finish before launching on GPU1, validates
checkpoint and target hashes, and skips an already complete matching evaluation.
One worker lock prevents duplicate D7 launches. Failure stops and records status.

Output: `two_track_outputs/seed0_a5500/factorial16/D7/shape_L_study/`.
Four-model comparison: `two_track_outputs/seed0_a5500/factorial16/shape_L_comparison/`.
Report all50 tasks and the same45 moving-object L tasks. Compute paired D0/C0 and
D7/C7 differences on identical L tasks. This single-seed analysis does not identify
contour reliance or separate color diversity from cross-window pairing. T/L goal
difficulty differs, so clean T to L success differences are not purely visual shift.
