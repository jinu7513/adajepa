# Five-step fresh-predictor evaluation — implemented and queued

**Implemented and queued; scientific evaluation has not started.** [Execution and validation](EXECUTION.md) · [Audited queue/gates](execution_audit.json). Existing fresh predictor training/deployment is unchanged.

The user requested a single-hypothesis follow-up: compare S7/C7 fresh predictors on identical Default/Red physical trajectories and action sequences over1–5 model steps (5–25 simulator controls), recording raw MSE, copy-normalized error and action-relative cosine/NSE.

[Full pre-analysis protocol](PROTOCOL.md) specifies the12 full-data final predictors,24 model/color cells, one shared15-start×32-action bank, predicted-proprio autoregression, native indexing checks, clustered uncertainty and artifact schema. A separate four-hour exclusive GPU /10GiB ceiling is registered. The job waits for the entire matched fresh study, including its deployment cells, to complete.

## Original cache audit (before implementation)

The existing full_h1 and full_h3 banks store three history frames per candidate but only one future endpoint image/state. Their actions cover5 and15 controls respectively. They therefore do not supply actual endpoints for all5,10,15,20,25 controls of a shared25-control sequence. Combining their endpoint metrics would not be a valid rollout curve.

The fresh cache writer also saves only final targets/predictions for H1/H3. At this audit, zero fresh fit completion markers and zero fresh candidate-cache files existed. This is an availability observation, not failed training.

A new independently versioned bank is now frozen by a manifest. All15 source histories reproduce the archived H3 history images, states and full simulator starts exactly. The first32-candidate start has been generated and replay-checked; the remaining14 will be generated inside the bounded job. The fresh study's private runner and inputs were not changed.

## Why both trajectory and branch structure matter

A recorded trajectory supports temporal prediction error, but one action sequence per unrelated history cannot measure fixed-history action-relative response fidelity. The proposed shared branch bank allows all requested metrics on one cohort. Its action windows are sampled from TRAIN independently of goals; it is not an on-policy or CEM distribution.

Primary open-loop evaluation feeds back predicted visual and proprio channels. History length3 matches the fresh candidate analysis; native deployment starts with one observed frame. Model identities match deployment, but evaluation contexts/cohorts do not become identical. Geometry remains an explanatory candidate and no causal conclusion is predeclared.
