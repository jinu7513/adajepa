# Push-T AdaJEPA to cross-window adaptation: consolidated results

Status: 2026-11-19. Cross-window adaptation ablations are complete; same-window predictor-only evaluation is being rerun after an interrupted initial attempt. All final values below use the same 50 physical validation goals, seed 100, and GD planner with `planner.max_iter=30`. The baseline A and cross-window `plan_targets.pkl` files were checked elementwise: initial and goal observations, initial and goal physical states, ground-truth actions, and goal horizon match. RedBlock means the actual T-block is colored red.

## Main deployment results (final)

| Checkpoint | Online update | Default | Red T-block |
|---|---|---:|---:|
| Existing AdaJEPA A | None (frozen) | 32/50 (64%) | 4/50 (8%) |
| Existing AdaJEPA A | Predictor final transformer block + final LayerNorm only; encoder frozen | 41/50 (82%) | 9/50 (18%) |
| Existing AdaJEPA A | Predictor final transformer block + final LayerNorm, encoder projection | 43/50 (86%) | 6/50 (12%) |
| Same-window random | None (frozen) | 13/50 (26%) | 18/50 (36%) |
| Same-window random | Predictor last block + encoder projection | 12/50 (24%) | 18/50 (36%) |
| Cross-window random | None (frozen) | 30/50 (60%) | 13/50 (26%) |
| Cross-window random | Predictor last block + encoder projection | 38/50 (76%) | 21/50 (42%) |

Cross-window and same-window both start from the same pretrained PushT checkpoint and use default, blue, and green training colors. Same-window pairs the same color across a training window; cross-window pairs different input and target colors for the same physical trajectory. Red is held out. The cross-window result is not a monotonic improvement over same-window: default improves strongly, but frozen red falls from 36% to 26%. Online adaptation increases cross-window success by 8 goals (+16 percentage points) in each color. Cross-window both-adapted red (42%) exceeds existing A both-adapted red (12%) by 30 percentage points, but existing A retains higher default success (86% versus 76%).

## Cross-window adaptation parameter ablation (final)

| Cross-window online update | Default | Red T-block |
|---|---:|---:|
| Predictor last transformer block + final norm only; encoder frozen | 39/50 (78%) final | 27/50 (54%) final |
| Encoder all layers only; predictor frozen | 32/50 (64%) final | 18/50 (36%) final |
| Encoder projection only; predictor frozen | 30/50 (60%) final | 17/50 (34%) final |
| Predictor last block + encoder projection (existing run) | 38/50 (76%) final | 21/50 (42%) final |

The predictor-only red run finished at 54%, 12 percentage points above the existing joint-adaptation 42%. On paired goals, predictor-only succeeds where joint adaptation fails on 8 goals; joint adaptation succeeds where predictor-only fails on 2 (two-sided exact McNemar p=0.109). The direction is promising but this 50-goal sample does not establish a reliable difference between those two adaptive variants. Encoder-all-only reached 36% red, and encoder-projection-only reached 34% red. The encoder-only ablation updates all 52 encoder parameter tensors; encoder-projection-only updates six projection tensors. Predictor-only updates 13 tensors in the sixth of six transformer blocks plus the final norm. These are online adaptation ablations, not retraining-from-scratch experiments.

## Paired representation and prediction diagnostics

On 21 matched validation episodes, holding physical frames and actions fixed and recoloring only the block:

| Frozen checkpoint | Default/red embedding cosine | Default/red embedding MSE | Default predicted/actual next cosine | Default predicted/actual next MSE | Red predicted/actual next cosine | Red predicted/actual next MSE |
|---|---:|---:|---:|---:|---:|---:|
| Same-window | -0.2694 | 3.0084 | 0.99943 | 0.001360 | 0.999997 | 0.000008 |
| Cross-window | 0.8692 | 0.3710 | 0.99343 | 0.018379 | 0.98644 | 0.038085 |

The cross-window encoder maintains much closer representations across colors. A frozen ridge probe's block-position RMSE changes from 42.3 px default to 46.1 px red for cross-window, compared with 71.6 to 84.4 px for same-window. The cross-window red latent prediction MSE remains 2.07 times default. Same-window's near-perfect prediction cosine and tiny MSE are misleading because its embeddings vary little with physical state (red across-state mean feature standard deviation 0.00178, versus 1.003 for cross-window). Raw latent MSE should not be used to rank these predictors across encoders.

## Interpretation and limits

1. Cross-window training yields markedly more color-stable, state-informative embeddings, but its frozen red control is only 26%. Representation robustness alone did not deliver high red control in this evaluation.
2. The strongest observed red control is cross-window plus predictor-only online adaptation at 54%. This points to a useful interaction between cross-color representation training and predictor adaptation. The apparent 12-point gain over joint adaptation needs replication.
3. The paired cosine/MSE diagnostics use frozen checkpoints. They do not show how online adaptation changes the latent transition during MPC.
4. The 50-goal deployment comparisons are paired on physical goals. They are one seed and one validation goal set, so additional seeds are needed before broad generalization claims.

## Source artifacts

- Existing AdaJEPA A: `/home/jinwoo/adajepa-experiments/runs/redblock-a5500-b16-seed0-cuda-init-fix/aggregate/summary.json`
- Same/cross frozen and both-adapted: `/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/cross_color_jepa/eval/` and `eval_adaptive/`
- Current adaptation ablation: `/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/cross_color_jepa/adaptation_ablation/`
- Paired representation/prediction: `/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/cross_color_jepa/paired_predictor/`
- Diagnostic detail: `/home/jinwoo/adajepa-two-track/reports/cross_color_jepa/encoder_predictor_attribution_20261118.md`
