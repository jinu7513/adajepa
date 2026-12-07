> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# Predictor compatibility: primary metrics and input-information controls

December6 research-priority update. The approved36-fit/24-deployment full-input study remains unchanged. This document specifies analysis priorities and a **proposed, unregistered** input-control study; it does not authorize extra GPU work or alter the pinned runner.

## Primary endpoints

1. **Q: copy-normalized visual prediction error.** Use only the384 visual output coordinates, identical held-out physical windows and appearance conditions, with the encoder-specific actual next visual latent as target. Aggregate squared prediction errors first, then divide by aggregate squared observed transition magnitudes. Report both numerator and denominator, actual state variance, and raw MSE. Q=1 is copy-current; Q<1 improves on that reference in the encoder's own metric. It is not a shared physical accuracy unit across encoders.
2. **R: action-relative visual response fidelity.** For fixed history/start and candidate actions, use candidate-centered actual and predicted endpoints: u_i=y_i−mean_j y_j, v_i=p_i−mean_j p_j. Primary R=sum||v−u||²/sum||u||² across starts/candidates; preserve per-start ratios and their mean as secondary results for comparison with earlier reports. This pooled energy ratio differs from an unweighted mean of per-start ratios. Report zero-response R=1, expected action-shuffle R, cosine, amplitude ratio and the numerator/denominator; do not reduce fidelity to cosine alone. Candidate-centering avoids choosing an advantageous reference action. Reference-action R remains a named sensitivity, not an interchangeable metric.
3. **Fresh predictor learning curves.** Distinguish performance versus unique available physical windows1024/4096/8192 at fixed updates (data efficiency), from performance versus updates0/100/300/1000/3000/10000 at fixed available data (optimization efficiency). Report sample presentations separately. Red is evaluation-only; no red-selected threshold, stopping time, checkpoint or architecture. Use the same initialization seeds, minibatch/color schedule, physical splits and cached targets across paired comparisons.

Q/R are reported separately by default/red and H1/H3 where available. The registered final-slot validation Q is teacher-forced one-step; candidate R uses fixed-history autoregressive H1/H3. They are different cohorts and estimands, not two interchangeable views of one sample. Cluster uncertainty by physical trajectory/start; predictor initialization repeats are not encoder-training repeats. Bootstrap R by resampling starts and recomputing the ratio of sums, not averaging ratios by accident. Zero or negligible response energy is an undefined/unstable ratio to report, not a reason to silently drop unfavorable examples.

Readouts remain separate physical-information/accessibility diagnostics. Native ranking/regret and actual closed-loop deployment remain downstream validation. No single weighted combined score is proposed. The registered runner already saves the Q denominators and per-start R energy components needed for this hierarchy; no re-training or executable change is required to summarize them this way.

## Proposed three-way input control

|Input condition|Observed visual history|Observed proprio history|Past/future actions|Main target|
|---|---|---|---|---|
|Visual + Action|Present|Absent|Present|Same384D next visual latent|
|Proprio + Action|Absent|Present|Present|Same384D next visual latent|
|Visual + Proprio + Action|Present|Present|Present|Same384D next visual latent|

Within each encoder, keep the same target arrays, history length3, frameskip5, candidate bank, optimizer, data schedule and update budget. The minimal design uses Direct predictors, identical404-coordinate architecture and parameter initialization. Remove unavailable input channels by a deterministic constant mask at training and evaluation, with fixed identical capacity; mask every history slot and every autoregressive call. Missing visual/proprio channels must not be restored from true future states, observed images, an unmasked residual skip, a goal embedding, or online feedback during the diagnostic rollout. Action embeddings remain common frozen modules. Instrument input/output dependencies and gradients before launch.

A constant channel does not carry sample-specific information even if it has trainable biases. Preserve input size, attention blocks and output dimensions for parameter-count matching; supervise the same384 visual coordinates in all three arms. This avoids changing the training task when removing a modality. Pure proprio-to-proprio prediction is a different target and cannot replace this control.

**The existing approved full-input fits are not exact controls for this visual-target-only loss:** they optimize394 visual+proprio coordinates. Reusing them would mix an input ablation with a loss change. A clean minimal follow-up would therefore require18 fits (2 encoders ×3 input conditions ×3 predictor initialization seeds) at8192 windows, including matched full-input Direct controls. Alternatively keep the existing394D loss in every arm and label it a joint-target input ablation; that permits reuse of matched full-input Direct fits if every other schedule/config is identical, but answers a different optimization question. This design decision and compute budget remain unresolved; neither variant is registered.

Residual models need an additional explicit control. A visual residual skip gives V+A and V+P+A access to z_t; copying z_t in P+A leaks the removed modality. Zeroing its skip changes the functional prior. Thus use Direct as the clean first comparison; do not interpret a later Direct/Residual input sweep as an isolated information ablation without documenting this asymmetry.

## Interpretation limits and useful checks

- P+A predicts encoder-specific visual latents; poor error can reflect unavailable appearance information, not merely poor physical dynamics. With matched default/red history states/actions and no appearance label, a deterministic P+A model must output the same prediction in both conditions. Check this equality explicitly. For any common prediction, the mean squared error averaged over the two appearances is at least one quarter of their squared latent-target difference; this is a joint two-appearance bound, not a red-only error floor or evidence that red was used to fit a model.
- P+A can still have action-specific response accuracy because actions and agent proprio contain predictive information. Current full-input R alone therefore cannot establish that the visual representation was necessary.
- Compare full versus V+A to assess the benefit of observed proprio; compare full versus P+A to assess the benefit of observed vision, conditional on the training procedure. Gaps measure usefulness to this architecture/budget, not mutual information or a unique causal allocation of shared information.
- V+A still receives past actions and visual history that can reveal agent motion. P+A receives only the defined agent proprio/history, not simulator block pose or contact labels.
- Masking an already full-input-trained model at test time is an out-of-distribution reliance diagnostic. It is not a substitute for training the three conditions separately with matched masks.
- Per-action response, endpoint accuracy and physical information remain distinct even after input controls. Deployment is outside this proposed control's initial scope, and is not automatically added to the approved24 cells.

## Status

Completed: metric hierarchy and concrete input-control specification; audit of compatibility with the approved target/loss and data schedule. Existing full-input36-fit study remains registered, with no change to its scope or budget. Proposed: three-way input controls, minimal Direct visual-target design and its runtime estimate. No new predictor or deployment was launched for this document.
