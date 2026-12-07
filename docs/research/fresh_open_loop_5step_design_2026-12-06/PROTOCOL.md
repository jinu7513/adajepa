# Separate five-step open-loop evaluation: pre-analysis design

Status: implemented and registered after explicit user authorization. See [execution record](EXECUTION.md) and [machine-readable audit](execution_audit.json). The original fresh study remains unchanged. This separate evaluator has a four-hour exclusive GPU /10GiB ceiling, waits for the entire fresh job to complete, and is not a completed scientific result.

## Hypothesis and primary comparison

Geometry is an explanatory candidate, not the target metric or a causal intervention. Ask whether frozen S7/C7 representations support matched fresh predictors that retain accurate action-conditioned prediction over the native planning horizon under an appearance shift.

Primary matrix: S7/C7 frozen joint seed0 epoch5 encoders × fresh Direct/Residual × predictor initialization0/1/2 × Default/Red. Use the12 full-data8192-window fits at the fixed10000-update checkpoint:24 evaluation cells. This matches the approved24 adaptation-OFF deployment cells by model identity, but the open-loop task cohort is distinct. Never treat initialization repeats as encoder-training repeats. Incomplete fits are unavailable, not zeros; do not substitute whichever epoch looks best in Red.

The smaller data budgets and intermediate training checkpoints are a prespecified possible extension, not part of the primary evaluation. Existing one-step learning curves remain the data/update-efficiency evidence. Original joint predictors may later be contextual controls; they are not silently pooled with fresh predictors.

## Time units and bank construction

H=1,...,5 predictor steps correspond to5,10,15,20,25 simulator controls, frameskip5. Use history3 as in fresh training/candidate diagnostics, not the deployment's single observed-frame initialization. This distinction must appear beside deployment comparisons.

One bank provides both temporal and action-response metrics:15 held-out start histories,32 candidate sequences/start,25 primitive controls/sequence. The same states, history, actions and simulator randomness are used for every encoder/predictor/color. Each color is a matched rendering of the same physical sequence. Store the complete actual path, not merely its endpoint.

Use the15 source-history IDs of the audited full_h3 bank only after validating their original trajectory IDs, VAL split and full episode-prefix provenance. If an original prefix or state reconstruction cannot be reproduced, stop preparation; do not silently replace starts. The required primitive-action prefix must reconstruct velocities and contact history, not only a7D pose reset.

For the new future actions, freeze a manifest using seed20261206: sample32 contiguous25-control action windows per start from the TRAIN physical-action pool, independent of the start's future, goals and Red observations. Preserve within-sequence temporal structure and action units. Record chosen TRAIN trajectory/offset IDs and any duplicates. This defines an empirical-TRAIN-action intervention distribution; it is not the native CEM proposal distribution or an on-policy dataset. No candidate is a privileged goal-generating action. A future CEM-proposal bank is a different evaluation and is not included.

Do not concatenate old H1 and H3 endpoint results into a five-step curve. Do not append an arbitrary zero/held-action tail to an old15-control candidate and call it the original protocol.

Physical branch generation precedes appearance rendering. Verify Default/Red physical states and agent proprio match at every saved time, that default/red image rendering actually differs where expected, and that repeated replay recovers the same state/image path. Use a separate simulator and full-prefix replay; never mutate an executing deployment environment. Include contact and noncontact technical cases; descriptive contact strata use actual outcomes without selecting the bank or model.

## Predictor interface and open-loop rule

Assemble each fresh predictor with its own frozen visual encoder and the study's common frozen action/proprio modules. Verify component hashes against the fresh study. Do not use original joint action/proprio modules by convenience.

Three history observations require two past action blocks plus five future blocks. Respect the native convention that the last observed token carries the first future action block. After each forecast, feed predicted visual **and predicted proprio** forward with the next known action embedding. No true future image, true future proprio, state label, goal or contact flag enters prediction. Do not teacher-force future proprio while calling the result open-loop.

Use eval mode, float32 inference, no adaptation and no gradient updates. Score only384 visual dimensions for primary metrics. Save proprio errors separately in their own units/normalization. A cached forward path must match native Direct/Residual rollout for all five outputs; verify action indexing, residual skip behavior and history truncation, not only final-step equality.

A common additive appearance offset does not affect within-color temporal differences, but geometry across encoders still differs. Raw/normalized errors are not a shared physical-error metric.

## Metrics

For start s, candidate i, appearance c and horizon k, let y_sik be actual visual latent, p_sik predicted latent and z_s0 the last actual history latent. All sums below are within one model/appearance/checkpoint.

**Raw per-coordinate MSE:** MSE_k = sum_s,i ||p_sik−y_sik||² / (number_of_starts ×32 ×384).

**Copy-normalized error:** Q_k = sum_s,i ||p_sik−y_sik||² / sum_s,i ||y_sik−z_s0||². This is persistent copy of the initial observation; do not change the baseline to the unavailable true previous future latent. Q=1 is copy-current. Save both energy sums, count and the raw copy MSE.

**Action-relative response:** within each start/time/color, u_sik=y_sik−mean_j y_sjk and v_sik=p_sik−mean_j p_sjk. Primary R_k = sum_s,i ||v_sik−u_sik||² / sum_s,i ||u_sik||². Zero predicted response has R=1 when actual response energy is positive. Candidate-centering avoids reference-action selection. Do not center across unrelated starts.

**Response cosine:** for each valid candidate pair compute dot(u,v)/(||u||||v||); average within start, then equally across starts with valid candidates. Save candidate/start values and valid counts. Mean cosine and energy-pooled R use different weighting and are not interchangeable. Also report response RMS/amplitude and candidate variance as scale diagnostics.

A norm-product/energy threshold1e-12 in native float32 coordinates flags numerical degeneracy. Undefined ratios/cosines remain null with raw energies and counts; also show low-energy starts instead of silently dropping unfavorable observations. No epsilon-only ratio without its denominator. Distinguish zero predicted response with nonzero truth from both being zero.

**Cumulative error:** cumulative Q through H is the ratio of sums of prediction/copy energies across k≤H, not the mean of Q_k. Raw cumulative MSE divides by H and the same count/dimension factors. Stepwise curves remain primary so cumulative averaging cannot hide late divergence. No claim that this is identical to published LRC.

Optional local-error control: teacher-forced one-step predictions at the same future states, with matched available histories. Keep it separately labeled and outside the primary open-loop matrix. Diverging open-loop curves alone do not prove feedback amplification; later states may simply be harder to predict. Without this control, report error accumulation descriptively, not as an identified causal mechanism.

## Aggregation, comparisons and outputs

Store per-start/candidate/time raw errors before summary. Report each predictor initialization separately and paired S7−C7 contrasts within Direct and within Residual. Red-minus-Default degradation is paired on the exact same physical branches. Report H1–H5 curves and prespecified H5 values; do not choose the most favorable horizon.

Use physical source-trajectory cluster bootstrap (2000 draws, seed20261206), carrying all starts, candidates, horizons and colors within a sampled trajectory. Recompute ratios of summed energies for every draw. If the15 starts share fewer trajectories, report that smaller independent-cluster count. Candidate branches and five timepoints are not independent observations. Bootstrap intervals are conditional on the frozen encoders and action bank; initialization spread is separate.

Artifacts: immutable bank_manifest.json; physical states/actions/contact; raw paired observations or exact render recipes and hashes; per-encoder actual visual/common-proprio features; predicted trajectories; per_candidate.csv.gz; per_start.csv; summaries.json; provenance.json; technical_gates.json. Required IDs: bank/start/source trajectory/action-window/color/encoder/predictor mode/init seed/data budget/update/model step/simulator controls. Save missing-result status explicitly.

Expected primary prediction tensor dimensions per fit/color:15×32×5×384 (plus separate proprio). Each encoder/color actual path requires15×32×5=2400 future images,9600 future-image encoder evaluations across2 encoders×2 colors before deduplication; histories and other gates add overhead. Prediction has24×15×32×5=57,600 candidate-step outputs. This is workload accounting, not a wall-time or GPU-memory estimate.

Before execution, benchmark one start with32 candidates and all five steps, including replay, rendering, encoding, transfer and storage. Set an explicit total cap and preserve existing queue precedence. The existing16-hour fresh reservation is not available to this new evaluator by default.

## Interpretation and decision rules

C7 improving across matched fresh prediction and deployment supports an association with its representation properties, not a causal alignment effect. Similar S7/C7 performance despite different coordinate alignment weakens alignment as a necessary explanation under this protocol. Full-input results cannot establish that vision alone supplies the predicted dynamics.

Only after this evaluation should appearance-mapping fidelity, predictor commutation and actual Red prediction error be linked. Red-calibrated transforms remain oracle diagnostics. Task/nuisance subspace interventions are deferred. The unchanged fresh deployment and already-queued oracle pilot remain separate studies.
