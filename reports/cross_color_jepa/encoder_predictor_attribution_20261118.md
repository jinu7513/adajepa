# Cross-window color robustness: encoder and predictor diagnostics

## Setup

Compared epoch-3 `same_window_random` and `cross_window_random` checkpoints. Both were initialized from the same released PushT checkpoint and evaluated on paired physical validation trajectories. Encoder probes used 128 training episodes, 21 validation episodes, and a ridge head trained on default, blue, and green mid-episode embeddings. The red videos were unseen during training. Latent rollout diagnostics used the 21 validation trajectories with at least 40 frames. All measurements here are frozen and use the same physical trajectories across colors.

## Encoder evidence

| Encoder | Paired default/red cosine | Paired color distance / between-state distance | Default block pose RMSE (px) | Red block pose RMSE (px) | Default/red embedding standard deviation |
|---|---:|---:|---:|---:|---:|
| Same-window | -0.295 | 84.73 | 71.59 | 84.37 | 0.01699 / 0.00178 |
| Cross-window | 0.939 | 0.300 | 42.29 | 46.14 | 1.01977 / 1.00293 |

Cross-window retains much more similar embeddings for the same physical state after changing block color, while preserving useful state variation. The same-window encoder has very low across-state variation, especially in red. Its low prediction MSE therefore does not imply accurate physical prediction.

## Predictor/encoder crossover

Swapped the predictor, action embedder, and proprio embedder between checkpoints while holding the visual encoder fixed. Numbers below are horizon-1 autoregressive visual relative MSE. This is a compatibility diagnostic; swapping independently trained components creates out-of-distribution interfaces and is not an isolated causal estimate of their training contributions.

| Visual encoder | Transition side | Default | Red |
|---|---|---:|---:|
| Same-window | Same-window | 0.00091 | 0.000008 |
| Same-window | Cross-window | 0.15398 | 0.10004 |
| Cross-window | Same-window | 0.08269 | 0.06527 |
| Cross-window | Cross-window | 0.01458 | 0.03537 |

The cross-window transition side is better matched to its own encoder than the swapped same-window transition side, but the same-window latent loss is artificially tiny because of low encoder variation. Consequently, a claim that predictor robustness *caused* the MPC gain is not justified by these swaps. The encoder evidence strongly supports improved color robustness as a material contributor. Predictor co-adaptation may also contribute.

## Paired-action color intervention

Used the same 21 validation trajectories and exactly identical 20-frame physical states and action arrays. Only the block color in the four sampled input images changed. For each model, we compared the three teacher-forced one-step predictions and future target embeddings under default and red.

| Model | Input embedding color shift | Prediction color shift | Predicted transition color shift | Clean predicted transition magnitude | Clean / red prediction error |
|---|---:|---:|---:|---:|---:|
| Same-window | 33.97 | 33.95 | 0.121 | 0.115 | 0.369 / 0.052 |
| Cross-window | 11.82 | 10.70 | 3.10 | 3.78 | 2.20 / 3.45 |

All distances are mean visual latent L2 per transition. The paired prediction shift largely follows the encoder input shift in both models (output/input ratios 0.999 and 0.905). For the cross-window model, color changes the predicted transition by 3.10, about 82% of its clean predicted transition magnitude, so the predictor's *dynamics output* is not fully color invariant. Its red prediction error is also higher than clean (3.45 vs 2.20). The same-window predicted transition is near zero, making its small absolute prediction error uninformative about physical dynamics. These results measure end-to-end predictor behavior under color intervention; they do not isolate the predictor weights from the encoder without a shared input latent space.

### Requested cosine and MSE comparison

Using four paired observed frames and three identical action-conditioned one-step predictions per validation episode (21 episodes):

| Model | Default/red actual embedding cosine | Default/red actual embedding MSE | Default predicted/actual next cosine | Default predicted/actual next MSE | Red predicted/actual next cosine | Red predicted/actual next MSE |
|---|---:|---:|---:|---:|---:|---:|
| Same-window | -0.2694 | 3.0084 | 0.99943 | 0.001360 | 0.999997 | 0.000008 |
| Cross-window | 0.8692 | 0.3710 | 0.99343 | 0.018379 | 0.98644 | 0.038085 |

For cross-window, red minus default prediction cosine is -0.00699 (paired episode bootstrap 95% CI [-0.01056, -0.00395]) and red minus default MSE is +0.01971 (95% CI [0.01127, 0.02917]); red MSE is 2.07 times default MSE. Thus the two colors do **not** have equivalent latent prediction accuracy. Same-window's nearly perfect prediction cosine and tiny MSE are artifacts of strongly reduced state variation, not evidence of accurate physical dynamics. Cosine near 1 can likewise be inflated by a dominant common offset; compare prediction *deltas*, state probes, and MPC alongside it. These figures are from frozen checkpoints, not online-adapted states during MPC.

## Next controlled experiment

Use a 2×2 fine-tuning design from one common pretrained checkpoint: freeze encoder and train predictor only under same/cross color pairing; freeze predictor and train encoder only under same/cross color pairing. Match steps, data, seeds, and compute, then measure paired color embedding shift, physical state probes, rollout degradation, and MPC success. This separates trainable-component effects without relying on incompatible checkpoint swaps.

## Data

- `two_track_outputs/seed0_a5500/cross_color_jepa/probe/{same_window_random,cross_window_random}/results.json`
- `two_track_outputs/seed0_a5500/cross_color_jepa/latent/{same_window_random,cross_window_random,encoder_same_predictor_cross,encoder_cross_predictor_same}/summary.json`
- `two_track_outputs/seed0_a5500/cross_color_jepa/paired_predictor/{same_window_random,cross_window_random}/summary.json`
