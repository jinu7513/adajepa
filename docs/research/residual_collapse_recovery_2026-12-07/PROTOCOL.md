# Pre-analysis protocol: residual collapse versus useful dynamics

Use existing frozen PushT joint epoch5 encoder/predictor caches only. No training, inference, simulator call, GPU allocation or queue change. Primary contrast C1→C5; contextual C1/C3/C5/C7 and the matched D arms. Include all16 for residual conditional contrasts0→1,2→3,4→5,6→7. Retain D0 as the main baseline.

State/temporal cohort: identical270 validation windows from15 physical trajectories, plus864 TRAIN/default windows from48 trajectories. Default and Red share physical labels/actions. Full384D, raw encoder coordinates, no per-axis whitening or Red fitting. Report TRAIN rank separately from condition-specific validation rank.

Metrics: covariance entropy effective rank exp(-sum p log p), p from squared singular values of centered features; population state variance trace E||z-Ez||²; state RMS radius=sqrt(trace); raw feature RMS norm; temporal transition energy E||z_next-z||² and vector RMS; prediction/copy Q=sum||pred_delta-observed_delta||² / sum||observed_delta||². These are temporal, not same-history action-relative effects. Report scale-relative variance and temporal energy/state variance; do not call low rank alone collapse. Undefined zero-energy denominators remain missing.

Use physical-trajectory bootstrap (2000 shared resamples) for paired differences in transition energy and Q. This is conditional on fixed models/cohort, not encoder-seed uncertainty. Rank is descriptive; no frame-independent significance or universal collapse threshold. Existing full-feature TRAIN/default linear physical readout is complementary accessibility evidence, not predictor-native physical accuracy.

Action-response supplement: reuse only auditable existing32-candidate same-history caches, with candidate-centered observed/predicted endpoints. H1/H3 separate. Missing C1/C3/D1/D3 banks are missing, not zero fidelity; do not invent their action response from temporal transitions. Thus the candidate analysis may not resolve the primary C1→C5 mechanism.

Closed-loop column: verify existing CEM adaptive-ON seed100,50-task markers/checkpoint identities and actual outcomes. It is not a fresh deployment, adaptation-OFF comparison or causal attribution. Do not merge the old128-window state-rank numbers with this270-window validation cohort. All findings remain one trained model per ablation; SIGReg causal mechanisms are hypotheses.
