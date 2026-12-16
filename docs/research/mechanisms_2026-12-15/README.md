# Push-T reviewer follow-up · 15 December 2026

[최신 검증 결과 · Live results](LATEST.md)

[Overnight study](../overnight_2026-12-15/README.md) · [Task audit](on.csv) · [Joint contrasts](interactions.csv) · [Visual skip test](skip_test.json)

The 50 evaluation tasks use seed 100 and 48 source episodes. Recomputed historical Red C minus D interactions in percentage points are +44 for 0→7, +54 for 6→7, +8 for 4→5 and +46 for the difference of the last two effects. On half-count logits these are +2.619, +3.025, −0.859 and +3.884. The component interaction is exploratory. S0 and C0 are still missing for replication seeds. The visual skip test checks local differentiation at identical weights. It cannot establish how training changes representations.

## 16 December · Five-step forecasts

세 학습 seed의 5단계 예측을 완료했다. S7은 색상에 따른 후보 간 차이를 5단계에서도 추적했다. C7은 색상 차이가 작고 Red 응답 오차가 낮았다. 두 모델의 목표 선택 성능 차이는 아직 불확실하다.

![Three model forecast curves](rollout.png)

The [summary](rollout_summary.csv) recomputes every [seed estimate](rollout.csv) from [2,700 start records](rollout_starts.csv). It uses 15 distinct source episodes, 32 candidate sequences of 25 controls each, 5 controls per forecast, 2 renders of each physical trajectory, joint epoch 5 and training seeds 0–2. The five-step bank uses its own candidate windows. Its H1 results must be compared within this bank. The original H1 and H3 controls are in [cross terms](cross_terms.csv).

| Red, step 5, autoregressive | Offset NSE | Actual offset energy | Offset error | Response NSE | Goal regret |
|---|---:|---:|---:|---:|---:|
| D7 | 1.482 | .304 | .450 | 2.286 | .121 |
| S7 | .450 | .276 | .123 | .309 | .096 |
| C7 | 1.508 | .022 | .033 | .206 | .046 |

These are seed means of ratios of pooled sums. Energy and squared error use each model's squared TRAIN radius. We center the 384 visual features over candidates per start and color. Offset NSE compares the predicted Red minus Default endpoint response with the true difference. A zero centered prediction scores one. Goal regret is the true cost gap of the predicted minimizer divided by the true cost range within that start. Cost sums visual and proprioceptive mean squared distances in each model. Latent goals depend on the model. Repeated sampling of the same 15 starts with replacement, paired across all cells, gives conditional 95% intervals from 10,000 draws. Seed SD is separate.

| Observation | Possible explanation | Counterevidence or limit | Remaining confound | Next test |
|---|---|---|---|---|
| S7 offset NSE .336 at step 1 and .450 [.390, .525] at step 5 | It predicts appearance-specific effects | Teacher-forced step 5 scores .099, showing substantial accumulation | True histories expose past action effects | Vary pairing probability |
| C7 has 7.9% of S7's step 5 normalized offset energy | Color variation is suppressed | Tracking NSE exceeds one | Small denominator and encoder geometry | Matched skip intervention |
| C7 minus S7 Red response NSE −.103 [−.120, −.085] | Suppression may benefit long forecasts | Goal regret difference −.050 [−.125, .002] | Native goal and finite bank | Matched closed-loop controls |
| D7 Red response NSE exceeds two | Appearance shift distorts candidate responses | Teacher forcing improves the response | Predictor and encoder co-adaptation | Compare frozen predictors separately |

Teacher forcing supplies true histories up to the preceding step. Its copy baseline uses the previous true endpoint. The autoregressive copy baseline uses the initial state. Avoid direct cross-mode Q comparisons. The evidence supports distinct prediction behaviors under this Push-T color shift. It does not establish a causal role of the skip gradient or a general deployment advantage.

Reproduce on the research server with `./cpu.sh rollout.py` and `./cpu.sh summarize_rollout.py`. For the live queue read `cat ~/adajepa-paper-b/docs/research/mechanisms_2026-12-15/MORNING.md`. The [job table](jobs.csv) records six reused OFF cells. The [remaining diagnostics](fit_specs.json) depend on release of the existing GPU 0 queue. The [diagnostic test](diagnostic_test.json) and [pairing checks](law_checks.csv) are preflight tests. See [OFF controls](off_contrasts.csv) for the historical seed with step-zero configuration and no retrospective weight hash.
