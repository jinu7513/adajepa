# Five-step fresh-predictor evaluation — separate design

**Design complete; no new evaluation runner, simulator bank or queue entry created.** Existing fresh predictor training/deployment is unchanged.

The user requested a single-hypothesis follow-up: compare S7/C7 fresh predictors on identical Default/Red physical trajectories and action sequences over1–5 model steps (5–25 simulator controls), recording raw MSE, copy-normalized error and action-relative cosine/NSE.

[Full pre-analysis protocol](PROTOCOL.md) specifies the12 full-data final predictors,24 model/color cells, one shared15-start×32-action bank, predicted-proprio autoregression, native indexing checks, clustered uncertainty and artifact schema. The additional evaluation has no assigned GPU budget or registered job.

## Cache audit

The existing full_h1 and full_h3 banks store three history frames per candidate but only one future endpoint image/state. Their actions cover5 and15 controls respectively. They therefore do not supply actual endpoints for all5,10,15,20,25 controls of a shared25-control sequence. Combining their endpoint metrics would not be a valid rollout curve.

The fresh cache writer also saves only final targets/predictions for H1/H3. At this audit, zero fresh fit completion markers and zero fresh candidate-cache files existed. This is an availability observation, not failed training.

A new independently versioned bank is required unless a further audit locates a complete compatible trajectory cache. Full prefix/VAL identities must be verified before using the15 source histories. The fresh study's existing private runner and inputs must not be changed to generate this bank.

## Why both trajectory and branch structure matter

A recorded trajectory supports temporal prediction error, but one action sequence per unrelated history cannot measure fixed-history action-relative response fidelity. The proposed shared branch bank allows all requested metrics on one cohort. Its action windows are sampled from TRAIN independently of goals; it is not an on-policy or CEM distribution.

Primary open-loop evaluation feeds back predicted visual and proprio channels. History length3 matches the fresh candidate analysis; native deployment starts with one observed frame. Model identities match deployment, but evaluation contexts/cohorts do not become identical. Geometry remains an explanatory candidate and no causal conclusion is predeclared.
