# Methods and provenance

## Scope and artifacts

CPU/cache-only audit of D4/D5/D6/D7/C4/C5/C6/C7, frozen original joint PushT seed0 epoch5 checkpoints. No checkpoint tensors were loaded, and no checkpoint inference, training, simulation, deployment, GPU allocation or scheduler changes occurred. Checkpoint files were read only for SHA256 verification. Previous published tables were not edited. [Provenance](provenance.json) contains cache, marker, checkpoint, source-code, configuration and preceding audit hashes; [config audit](config_audit.json) retains exact relevant settings.

Cache root: `/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16/robustness_suite_20261201/analysis/{model}/features.npz`. Each complete marker is non-smoke and agrees with the epoch5 checkpoint SHA256 and the previous collapse/recovery provenance. We compare all270 ordered `(episode,transition)` pairs, physical states/deltas and actions across all eight models and both conditions. Thus no model/color gets a different physical cohort. There are15 physical trajectories,18 windows each. The default/red images differ; the physical labels/actions agree. No pooling of colors or substitution of TRAIN colors occurs.

C7's retained training config lists an original10-epoch budget, whereas its selection record identifies the actual fixed epoch5 checkpoint used here. All other configs list5. We do not infer evaluation epoch from the configured maximum: verified checkpoint identity/selection metadata establish epoch5. No training restart or checkpoint reselection is made.

## Architecture, objective and precision

All eight use SmallResNetGeM with384D global visual features, original ViT predictor and full proprioception/action pathway. Context length3, frameskip5, one-step target; H1 is5 simulator controls. Proprioception and action embedding dimensions are10 with one repetition, concatenated with vision (`concat_dim=1`). SIGReg weight0.01 throughout; inverse weight0 for4/5 and0.1 for6/7. Direct for4/6; residual for5/7. D uses default-only appearance; C uses cross-window TRAIN default/blue/green pairing. These are distinct jointly learned encoders, not predictor parameterizations applied to a common frozen target representation.

The original objective has stop-gradient targets, no straightening or decoder loss, encoder LR1e-5 and predictor/action LR5e-4. Training precision isbf16; cached analysis latents are float32 from CPU evaluation, with float64 reconstruction/reductions in this audit. Models remain frozen for these diagnostics. Red has no fitting, model selection, whitening, PCA truncation or tuning. Red target variance is a reported diagnostic denominator, not a fitted transformation fed into a predictor or planner.

## Endpoint reconstruction audit

The native `VWorldModel.predict` adds the source observation embedding to raw predictor output when `forward_mode='residual'`, leaving action channels direct. The extractor calls this endpoint-returning function on the three-frame history, takes the final visual slot, then saves `predicted_delta = predicted_endpoint - source`. It does **not** save the unassembled neural-network residual under an ambiguous endpoint label.

We reconstruct `predicted_endpoint = cached_z + cached_predicted_delta` in float64 and score against `cached_next_z`. We verify `next_z-z` against the cached observed delta and verify endpoint squared errors against predicted-minus-observed delta errors. A synthetic test calls the actual native predict method with a constant stub predictor, checking direct outputs, residual endpoint addition and unchanged action channels. This is no learned-model/checkpoint inference.

**Limit:** a separate original predicted endpoint tensor is not stored in this cache. Thus reconstruction is verified by code semantics, synthetic execution and algebraic consistency, not by independently regenerating original model outputs. Float32 subtraction when the cache was created causes tiny differences when reconstructing in float64: maximum per-window squared-error discrepancy2.81e-6; maximum difference from previously reported aggregate Q is1.10e-9. These tolerances and every model/color comparison are retained in [checks.json](checks.json).

## Definitions

For N windows, d=384 visual coordinates, z=current, y=actual encoded next latent, and p=reconstructed predicted endpoint:

- Prediction MSE `P = sum_i ||p_i-y_i||² / (N*d)`.
- Copy MSE `C = sum_i ||z_i-y_i||² / (N*d)`.
- `Q = P/C`, the ratio of summed errors. It is not the mean of window-level or trajectory-level Q.
- Target variance `V_y = sum_i ||y_i-mean(y)||²/(N*d)`.
- Target-normalized prediction error `E = P/V_y`.
- State variance `S = mean_i ||z_i-mean(z)||²`; radius `sqrt(S)`.
- Temporal transition vector RMS `sqrt(mean_i ||y_i-z_i||²) = sqrt(d*C)`.

Each model's own target and copy baseline are used. Lower raw P across encoders can reflect changed coordinate scale and is not a common physical-accuracy comparison. Both Q and E cancel a uniform latent rescaling, but they still depend on learned geometry/content. E and Q answer different relative-error questions and need not agree.

For residual/direct comparisons, `Q_ratio = P_ratio/C_ratio`. Both differences and ratios are published for Q,P,C,E. Log attribution is exact: `log Q_ratio = log P_ratio - log C_ratio`. We do not claim an identical-denominator causal effect or assign order-dependent shares of improvement to predictor versus representation.

## Denominator and collapse checks

Across16 model/condition rows, copy MSE ranges0.060604–0.315012; target variance per coordinate0.398435–0.953902. The minimum individual-window copy MSE is0.001851. State variance ranges157.07–367.87 and variance/raw-state-energy fractions0.456–0.974. These are far from the C1/D1 near-constant regime (~1e-11 state variance) and do not inherit its ill-conditioned Q or numerically unstable rank problem. Zero/near-zero aggregate denominators raise an error rather than receiving an arbitrary epsilon floor. Resampled target/copy denominators are also checked.

The eight requested rounded before/after Q pairs were checked within0.000501 rounding tolerance; full-precision previous values reproduce within1.10e-9. There were no scientific Q discrepancies to overwrite. The metadata issue was the retained C7 configured budget, which is disclosed separately above.

## Paired uncertainty

Use2000 resamples of the15 physical trajectory IDs, RNG seed20261207. The same index draws are used for direct and residual within each contrast. Every selected trajectory contributes all18 windows and retains its physical/action pairing. For each draw, sum prediction/copy errors and divide only after summation. For E, recompute the pooled next-latent mean and variance within that resample, including between-trajectory variation; do not freeze the denominator to its full-cohort value.

Report percentile95% intervals for differences and ratios of Q,P,C,E. These intervals condition on the chosen seed0 checkpoints, observed trajectories and protocol. They are not encoder-training-seed intervals or a causal synergy test. No familywise multiple-comparison correction is claimed. All raw sums, sample sizes and pairing IDs needed for the Q bootstrap appear in the per-trajectory CSVs; re-centered target-variance bootstraps additionally use the pinned target feature caches.

## Candidate-action and deployment context

The separate audited bank has15 histories×32 action candidates at H1/H3,5/15 simulator controls. Candidate-centered responses subtract each history's candidate mean; NSE is ratio of summed response squared errors to summed actual response energy. Cosine averages valid per-candidate vector cosines. This differs from reference-action0 normalization. C4/C5/C6/C7/D6/D7 use cache hashes and checkpoint identities from the earlier subspace audit, including the C4/D6 p3 expansion. D4/D5 audited banks are missing. Missing values are not reconstructed from temporal transitions; no new inference is requested by this report.

Success values reuse previously verified CEM adaptation-ON seed100,50-task outcomes. Complete identities and per-iteration log hashes are rechecked against previous provenance. These tasks are not paired to the270 temporal windows. Planning includes its original proprioception pathway, native cost and online adaptation; no success claim isolates visual prediction alone. D0 remains the main baseline, but is outside these four SIGReg-ON contrasts.

## Reproduction

From repository root, using the existing local runtime/caches:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /home/jinwoo/.venvs/adajepa/bin/python docs/research/sigreg_conditional_residual_prediction_2026-12-07/test_metrics.py
OPENBLAS_NUM_THREADS=2 /home/jinwoo/.venvs/adajepa/bin/python docs/research/sigreg_conditional_residual_prediction_2026-12-07/analyze.py
OPENBLAS_NUM_THREADS=2 /home/jinwoo/.venvs/adajepa/bin/python docs/research/sigreg_conditional_residual_prediction_2026-12-07/report.py
```

Tests cover endpoint reconstruction, actual native direct/residual semantics with a synthetic stub, detection of mismatched windows, aggregate-Q versus mean-of-ratios, and paired-bootstrap aggregation. Model checkpoints are hashed, never deserialized. Code writes only this new report directory; prior experiments, tables and queue state are read-only.

Per-trajectory target variance and normalized error use that trajectory's own target mean; they must not be averaged to obtain the aggregate E. Aggregate and bootstrap E recompute the appropriate pooled target mean. The raw error sums and counts remain additive for P,C and Q.
