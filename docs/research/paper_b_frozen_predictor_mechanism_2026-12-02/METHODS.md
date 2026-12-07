> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Methods and reproducibility

## Independent cohorts and identities

Primary frozen study: C6/C7 encoder checkpoints epoch5, joint-training seed0. Direct/Residual predictor initialization0/1/2, final update10000. Different initialization seeds replicate predictor fitting only. Within each seed all four cells have identical initial predictor tensors and identical sampled window/source-color/target-color schedule digests. Source color is sampled from default/blue/green and target differs uniformly; red is never in training. Shared action/proprio modules come from the common initialization. Model input404D = visual384 + proprio10 + action10.

Cache shape is N×4×404 at relative physical steps0,5,10,15. Predictor sees the first3tokens, produces3teacher-forced next tokens; main endpoint is prediction slot2 against observed slot3, with copy at slot2. H1 therefore means one5-step transition. Fresh-study main metrics are not H3 candidate rollout metrics. The shared readout fits TRAIN/default slot3visual state against agentXY, blockXY, sin(angle), cos(angle); original ridge alpha1, unpenalized intercept, one scalar RMS. No refitting in the primary analysis. Reconstructing its coefficients on the same8192states matches the saved readout.

All8192TRAIN windows have distinct trajectory IDs. The1024validation windows come from21trajectories. Numeric IDs are local to split namespaces; they cannot be used to infer cross-split overlap. Original data split provenance remains in the training manifests. Exact pairs/states/actions and shared input features were tested across encoders/colors. `audit.json` hashes caches; `provenance.csv` hashes all12fixed predictors, encoder checkpoints, completion markers and protocols. Original marker references optimizer-containing `checkpoint_latest.pt`; fixed `predictor_step10000.pt` has different bytes but identical step, protocol and predictor weights. No replacement was made.

## CPU endpoint reconstruction and numerical precision

Original GPU bf16 evaluation did not retain per-window predictions. A separately approved CPU-only run (2threads,900smaximum) reconstructs every final checkpoint's default/red predictions plus action-shuffle controls. A64window pilot processes correct and shuffled inputs; estimated36.3s and completed39.7s. Model is eval-mode, gradients disabled, CPU float32; CUDA visibility is empty. No optimizer, encoder forward pass, simulator or planner is invoked. Raw predictions are outside Git at the recorded private path. SHA identity sidecars prevent silent reuse after checkpoint/input/code changes.

Shuffle reproduces the original negative control: last history token's action embedding is replaced with the next validation window's embedding, modulo1024. Other input tokens are unchanged. This is not a matched counterfactual physics outcome. It assesses action sensitivity relative to the original target, not accurate action-to-effect correspondence.

`precision_parity.csv` compares CPU float32 and original CUDA bf16 latent/copy, shuffled/copy and physical RMSE for all24conditions. Maximum relative difference0.002129; this numerical difference is disclosed rather than claiming bitwise parity. Decompositions are internally exact for the CPU predictions. Model architecture is imported from the explicit live-source root; its file hash and original training protocol hashes are retained.

## PCA and energy definitions

For each encoder, center8192TRAIN/default slot3visual endpoints and eigendecompose covariance XᵀX/N, float64. Use a full384Dorthonormal basis U and descending nonnegative eigenvalues. No whitening, separate color fit, validation basis fitting, or red-selected k. State variance fraction sums eigenvalues; it is not a transition/information fraction.

For each validation window, e=pred−actual and Δ=actual−current. Per-PC energies are (eU)² and (ΔU)². For k in4,8,16,32,64,128, head sums firstkenergies and tail sums the entire complement. Mean vector squared norms are reported, not coordinate averages; the original latent coordinate MSE is full vector energy/384. Fractions divide summed projected energy by summed full energy. Q divides summed projected error energy by summed projected actual-change energy, with head and tail having their own denominators. Denominators≤1e−20 produce undefined/empty CSV values, never zero. Ratios are aggregated over windows before division. No centering of errors or changes beyond fitting the state basis.

All per-window head+tail/full and full-basis/native identities are checked to floating tolerance. This is projection for scoring, never a modified rollout. Across-encoder latent magnitudes and PCA axes are not a common semantic metric.

## Decoder-weighted exact decomposition

Saved decoder is r(z)=(z−μ)coef/scale+bias. BlockXY uses columns2:4; W=coef[:,2:4]ᵀ/scale. Effective affine offset is bias[2:4]−Wμ. For e=pred−actual, q=We, d=r(actual)−true blockXY,

- F=mean ||d||²: encoded-target readout reference (often called floor, but **not a lower bound**).
- A=mean ||q||²: prediction-versus-encoded-target physical discrepancy.
- C=2mean〈q,d〉: signed cancellation/amplification.
- B=mean ||q+d||² = F+A+C: actual decoded prediction MSE.

Physical RMSE=sqrt(B), weighted RMSE=sqrt(A). Differences in RMSE are not additive; all exact decomposition contrasts use MSE. Same encoder/color/decoder makes F constant across predictor variants. W's thin SVD W=L diag(s)Vᵀ gives A=sum_j s_j² mean(e·v_j)² with at most2directions. Both algebraic identities are checked per window. This only identifies sensitivity of the chosen linear XY decoder, not all action/task directions or a nonlinear physical metric.

Motion strata use true endpoint-current block displacement≥2px OR |wrapped rotation|≥0.02rad, fixed before computation. No contact labels are available for this frozen cohort. Earlier teacher-forced slots use the same slot3-fitted decoder as a descriptive check; they do not establish dense temporal contact localization.

## Diagnostic oracle

See `ORACLE_PROTOCOL.md`, registered after the primary decomposition and before calibration. Validation trajectories are partitioned into3fixed outer folds (seed20261263). Each probe fits14trajectories, tests7; all windows/colors/predictor seeds share physical folds. Fixed alpha1 and one scalar RMS, intercept; no hyperparameter search on red. Compare calibration default→default, default→red and red→red with matched physical fitting identities. Predictions are frozen. Red→red is explicitly oracle/non-zero-shot. The calibration data budget (roughly two-thirds of1024correlated windows) is unlike8192independent TRAIN trajectories; use matched controls, not an unqualified comparison with original decoder performance. Actual fold sizes are in `oracle_manifest.json`.

## Original-joint-predictor action and planning bridge

This is a separate existing cohort:15independent physical starts,32shared action sequences, H1 and H3, default/red, modelsD7/S7/C7/S0/C6/D6/C4/C5. D0 has no candidate cache in the audited manifest and is retained as the deployment/readout baseline only. Fresh predictors have no such cache using their common frozen input modules. No substitution is made.

Banks are corrected live-shape-color-v2 physics, using the later validated caches; hashes match the audited subspace study. Invalid color-v1 and stale-pose-v3 are excluded. Endpoint arrays p/y/g are in native coordinates: visual divided by sqrt384 and proprio by sqrt10. Native cost is squared norm of their difference, exactly visualMSE+proprioMSE. Recomputed costs match saved native_P with maximum absolute2.14e−6. Both predicted and realized endpoint costs retain the same goal; visual-only and proprio-only pathways are separately computed for both endpoint sources.

Independent physical proxy is (agentXY squared distance + blockXY squared distance)/400 + (wrapped angle/(π/9))². It is a derived analysis score, not a new native CEM objective. Top5regret is average proxy cost under the five lowest encoded costs minus the minimum possible five-candidate mean proxy. Exact/numerical cutoff ties use uniform expected inclusion, tolerance1e−10×max(1,max|score|). Pairwise ordering agreement ignores physical ties and scores predicted ties as1/2. No deterministic-index tie handling.

H3candidate0exactly generates the goal; remove it for all primary ranking results, leaving31. H1 uses32with7/15reachable starts; H3has15/15reachable starts. Response fidelity uses all32vectors centered by their within-start candidate mean. Per-action cosine is undefined for norms below max(1e−10,1e−8×RMSresponse); amplitude ratio has the same actual-norm guard. Response NSE is summed vector error energy / summed actual response energy, not a mean of per-action ratios. Output retains both energies and valid counts.

Contact strata mean any actual physical contact in the branch; no-contact is its complement. Global32candidate means are retained for both subsets, to preserve the same reference response. Contact is observed, not randomized. Raw paired candidate cosines/amplitudes and true block displacement/rotation are exported. No latent trajectory at each contact instant exists, so sparse-versus-spread contact amplification remains unresolved. Previously fitted default-only crossfit effect-subspace overlap is reused as a distinct measure at k16, not recomputed or confused with action-wise cosine. Cross-color responses pair the exact same physical/action branches and separate centroid shift from centered response correspondence.

## Uncertainty

Primary contrasts are paired Residual−Direct per initialization seed,2000bootstrap draws of21physical validation trajectories (seed20261261), retaining all windows within each sampled trajectory. Compute mean per-window MSE difference. Motion tables are descriptive; no frame-level independent CI is claimed. The seed-wise report does not treat three predictor seeds as independent encoders. No aggregate seed-population confidence interval.

Bridge intervals resample15starts (seed20261262), retaining each start's paired scores/actions. They condition on original fixed models/banks. Oracle contrasts use trajectory bootstrap without refitting calibration decoders: shared-fold dependence and calibration uncertainty are not represented. All intervals are exploratory/unadjusted for multiple comparisons, conditional on fitted models and chosen protocol. A positive point difference with an interval crossing zero is not called decisive.

## Reproduction

Scripts: [primary audit/inference/decomposition](../../../scripts/paper_b_frozen_mechanism.py), [oracle](../../../scripts/paper_b_mechanism_oracle.py), [original-predictor bridge](../../../scripts/paper_b_mechanism_bridge.py), [anchor verification](../../../scripts/paper_b_verify_anchors.py), [figure generation](../../../scripts/paper_b_mechanism_figures.py).

From the Paper B checkout, with NumPy, PyTorch, Hydra/OmegaConf, Matplotlib and pytest available. No pandas requirement. Use paths from the authoritative handoff or an explicit migration mapping; private caches are prerequisites.

```bash
PYTHON=/home/jinwoo/.venvs/adajepa/bin/python
FACTORIAL_ROOT=/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16
LIVE_ROOT=/home/jinwoo/adajepa-two-track
ANALYSIS_ROOT=/home/jinwoo/adajepa-visual-robustness
REPORT_ROOT=docs/research/paper_b_frozen_predictor_mechanism_2026-12-02
PRIVATE_ROOT="$ANALYSIS_ROOT/reports/paper_b_frozen_predictor_mechanism_20261202"

"$PYTHON" scripts/paper_b_frozen_mechanism.py --input-root "$FACTORIAL_ROOT/frozen_predictor_2x2_20261202" --source-root "$LIVE_ROOT" --output-root "$REPORT_ROOT" --private-root "$PRIVATE_ROOT" --dry-run
# Writes only the new evidence directory and private endpoint cache; current task authorized CPU inference.
"$PYTHON" scripts/paper_b_frozen_mechanism.py --input-root "$FACTORIAL_ROOT/frozen_predictor_2x2_20261202" --source-root "$LIVE_ROOT" --output-root "$REPORT_ROOT" --private-root "$PRIVATE_ROOT" --stage all --max-seconds 900
"$PYTHON" scripts/paper_b_mechanism_oracle.py --input-root "$FACTORIAL_ROOT/frozen_predictor_2x2_20261202" --output-root "$REPORT_ROOT" --private-root "$PRIVATE_ROOT"
"$PYTHON" scripts/paper_b_mechanism_bridge.py --analysis-root "$ANALYSIS_ROOT" --factorial-root "$FACTORIAL_ROOT" --output-root "$REPORT_ROOT"
"$PYTHON" scripts/paper_b_verify_anchors.py --factorial-root "$FACTORIAL_ROOT" --source-root "$LIVE_ROOT" --output-root "$REPORT_ROOT"
"$PYTHON" scripts/paper_b_mechanism_figures.py --output-root "$REPORT_ROOT"
"$PYTHON" scripts/paper_b_package_mechanism.py --report-root "$REPORT_ROOT" --pooled-root docs/research/paper_b_predictor_compatible/pooled_readout
"$PYTHON" -m pytest tests/test_paper_b_frozen_mechanism.py tests/test_paper_b_pooled_readout.py tests/test_paper_b_s6.py -q
```

For a new protocol/code version use new output/private directories; do not overwrite the retained evidence bundle. Stage `audit` runs without model inference; stage `analyze` only consumes newly cached predictions. All analysis roots are explicit CLI parameters; current input files' original paths are preserved in manifests. Figures can be regenerated from public CSVs without private data. Source reconstruction and the original shared-input modules are required before extending to a fresh-predictor candidate bank.

Publication packaging normalizes newly generated CSV CRLF line endings to LF without changing values, then records report/figure and published-code SHA256 hashes. The executed analysis scripts are retained unchanged; `SHA256SUMS` covers the packaged public bytes.
