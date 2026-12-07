> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# What residual training changes, and whether the changed directions matter

December 2, 2026. Analysis-only follow-up to the mechanistic report. Nine seed-0 checkpoints, no world-model training, new candidate bank, adaptive update, or closed-loop deployment in this study. Existing separately authorized S7 deployments continue independently.

## Results in plain English

Residual counterparts consistently concentrate more realized action-effect energy into leading **state** PCs. That result survives replacing ordinary temporal transitions with candidate-centered responses from identical physical starts. But concentration and subspace overlap are not sufficient explanations for good decisions: C4→C5 and D6→D7 become more aligned while their red choice quality worsens. C6→C7 is different: action-relative response direction and error improve substantially. S7 already shows good response fidelity, and has **greater actual/predicted subspace overlap than C7**, despite slightly worse response fidelity. A good span and accurate use of that span are different properties.

C7 still needs information outside its leading16 PCs. Its H1 red block-position readout from the full predicted endpoint is22.67px RMSE, versus34.53px after retaining only the top16 predicted-increment directions and41.06px after removing them. These are an auxiliary frozen readout on candidate endpoints; they are not deployment success or the earlier47.01/15.33px state-probe comparison.

One mathematical finding changes the interpretation of the requested experiment: for a fixed start and goal, orthogonal one-step increment projection and the corresponding projected goal metric yield **identical candidate rankings**. We verified16,740 matched rows with zero differences in expected top1/top5 regret or elite success. Thus3A and the unscaled projection arms of3B cannot be counted as independent evidence of mechanism. Their endpoint errors can differ, and their equivalence does not extend automatically to repeated intervened rollout.

## Protocol and validation

- Models: C4/C5, C6/C7, D6/D7, S0/C0, S7/C7. C=cross-color input/target; D=default only; S=same random color within each window. Bits: residual1, inverse2, SIGReg4. Same-loss pairs isolate the residual training configuration **within joint training**, not a frozen encoder causal effect.
- `U_state`: centered PCA of identical256 TRAIN/default states. C4/D6 lacked this exact cache; only their frozen encoder outputs were extracted on CPU. Every model uses the same sampled episode/window pairs. Numerical state rank is at most255; it is not a population intrinsic dimension.
- `U_actual`, `U_pred`: covariance of endpoints minus each start's32-candidate mean. Three grouped folds,10 default starts to fit and5 to evaluate; equal weight per independent start. All15 starts are held out once. Red does not fit any basis. Effect bases characterize the original32-proposal distribution, even though H3 decision testing excludes the exact-goal candidate.
- Native visual coordinates are one384D token. Cached visual entries were divided by√384; we undo that scaling for geometry, then divide squared visual goal/error norms by384. The10D proprio term is separately preserved with its native normalization. Action channels never enter PCA or goal costs.
- k=4,8,16,32,64,128 was declared before analysis. Effective rank is entropy of covariance eigenvalues, not singular values. Eigenvalues below max(1e−20,λmax×1e−10) are numerical nulls. Requested dimensions above numerical rank yield undefined equal-k overlap. No such problem affects the reported k16 comparisons. Small boundary gaps are flagged in FigureB and `spectrum_summary.csv`.
- Energy capture is **ratio of equal-start mean captured and total energies**, not the mean of individual direction fractions. Fidelity and normalized response error are means of start-level scores. Near-zero cosine vectors are excluded and counted. Color offsets and changes in action-relative responses are separately tabulated.
- Primary H3 decision pool:31 candidates, exact goal removed. All32 calibration is retained. H1:32 candidates, only7/15 starts feasible. H3 without the exact-goal candidate remains feasible at15/15 starts.
- Physical proxy: squared combined agent/block XY error divided by20² plus squared wrapped block-angle error divided by(π/9)². It is a diagnostic proxy, **not a native environment reward**. Top5 regret is the expected mean proxy of selected5 minus the best achievable mean5 in that bank. Actual environment success is separate.
- Ties use uniform expected inclusion at the elite cutoff; copy is not allowed to inherit candidate0's favorable outcome. Tolerance is1e−10×max(1,max|cost|), recorded in the manifest. Random controls use seeds20261221–23; average seeds within each start before uncertainty estimation. Seeds are not extra independent data.
-10,000 bootstraps of15 independent starts, paired across models. Intervals are exploratory and unadjusted; cross-fit bases are held fixed during bootstrap. They omit basis refitting uncertainty, seed-to-seed training variability and the full consequences of shared fitting folds.

All30 physical-bank hashes and540 endpoint-cache hashes were recorded. Checkpoint/config identities and inference source files match prior manifests. The previous exact reset/full-prefix replay, velocities, contact, history and paired-render audit was reused by hash. Twelve existing replay/render tests and five new numerical tests pass. Maximum absolute errors: visual top+tail goal parity8.97e−15; full prediction-error decomposition6.50e−13; agreement with float32 cached native objective2.14e−6; projector orthogonality3.33e−15. See `validation.json` and `subspace_manifest.json`.

## 1. Concentration survives the action-specific test, but does not suffice

Red/H3, k16. Capture is realized response energy in state PCs. Overlap is the mean squared cosine of principal angles between default-fitted actual/predicted effect subspaces. Error is centered predicted-versus-real response squared error divided by realized response energy; lower is better. Ratios are within each model's representation and are not information-content units across encoders.

|Model|State covariance effective rank|Actual capture|Actual/pred overlap|Response cosine|Normalized response error|Amplitude ratio|
|---|---:|---:|---:|---:|---:|---:|
|C4|67.41|0.388|0.755|0.665|0.668|0.939|
|C5|23.43|0.841|0.870|0.631|0.878|1.124|
|C6|93.47|0.227|0.645|0.512|0.925|0.955|
|C7|27.75|0.649|0.799|0.807|0.456|1.027|
|D6|71.33|0.277|0.677|0.164|3.603|1.700|
|D7|27.43|0.564|0.833|0.295|4.438|2.110|
|S0|1.42|0.871|0.400|−0.047|626.595|12.451|
|C0|13.97|0.783|0.687|0.645|0.890|1.174|
|S7|14.86|0.553|0.850|0.731|0.628|1.045|

S0's enormous normalized error is sensitive to its small response denominator and a few starts; absolute energies are provided. It is a negative control for interpreting concentration as useful action information. D7's amplitude overshoot demonstrates why span overlap alone can miss an important failure.

The paired increase in actual capture is C4→C5:+0.453 [0.403,0.503], C6→C7:+0.422 [0.380,0.460], D6→D7:+0.286 [0.242,0.331]. Yet normalized response error changes by **+0.210** [0.047,0.446], **−0.469** [−0.541,−0.399], and **+0.835** [0.362,1.296], respectively. The sign difference is central to the interpretation, not an inconvenient exception.

![Capture and independent physical readouts](figures/A_capture_and_physical_readout.png)

FigureA's left panels use the new256-state basis and counterfactual responses; shaded regions are start-bootstrap intervals for realized capture. Right panels reuse the **different**864-train/270-validation-window,48/15-trajectory, fixed-alpha physical probe protocol. They are not samples from one learning curve. Historical temporal R(k), transition spectra and P2 physical/action probes are preserved as explicitly named `reused_*` files.

![Overlap and fidelity](figures/B_overlap_and_response_fidelity.png)

Default-fitted basis overlaps cannot change merely because the held-out evaluation color changes. FigureB therefore shows those overlaps once and shows response fidelity/capture separately for default/red. Cross-color paired response cosine and offset energies are in `cross_color_response.csv`; we do not align or directly compare C6 and C7 raw eigenvectors.

Across nine models in red/H3, descriptive Spearman correlations between actual/predicted overlap and top5 regret are+0.10; between actual capture and regret,−0.13. Overlap has a moderate descriptive association with response cosine(+0.55), but provides essentially no monotonic ordering of physical elite choice. These nine jointly trained models are not independent experimental replicates; no significance or causal claim is made from these correlations.

## 2. Actual choices preserve the negative pairs

Full native scoring, red/H3, primary31-candidate pool. Elite success is the mean success fraction within the selected5, not50-task closed-loop deployment success.

|Model|Top1 proxy regret|Top5 proxy regret|Elite success|
|---|---:|---:|---:|
|C4|1.036|0.935|53.3%|
|C5|1.943|1.202|45.3%|
|C6|1.226|0.814|54.7%|
|C7|0.232|0.405|66.7%|
|D6|3.828|2.022|38.7%|
|D7|6.568|3.757|26.7%|
|S0|1.046|0.608|66.7%|
|C0|1.377|0.932|54.7%|
|S7|0.643|0.389|61.3%|

C4→C5 top1 regret worsens+0.908 [0.131,1.870]. D6→D7 top5 regret worsens+1.734 [0.233,3.406]. C6→C7 top5 improves−0.409 [−0.819,−0.019]; its top1 change is−0.994 [−1.891,−0.267]. These are the **goal-excluded** analysis, so they do not contradict the prior all32 top1 C6→C7 interval that included0. Removing one special candidate changes the estimand. Neither result establishes universal C7 superiority across horizons, bank distributions or seeds.

S7→C7 top5 regret changes+0.016 [−0.181,0.250]: no resolved difference. C7 has better response fidelity but not better mean elite regret here. Domain randomization remains a useful primary research axis; necessity of cross-color pairing is not established.

Agent/block sensitivity also matters. C6→C7 top5 agent cost falls1.188→0.728, while block cost rises0.346→0.396. The combined choice improvement should not be called proof of better block control. `physical_bank_signal.csv` reports agent/block endpoint spread and contact counts; phase summaries retain independent-start counts. Small phase groups are descriptive, not replicated contact mechanisms.

## 3. Top/tail deletion: information, scoring and output perturbation

### 3A — H3 goal-metric sensitivity

For C7 red/H3, top5 regret is0.405 for full native scoring,0.396 for top16+proprio, and0.387 for tail+proprio. Differences from full are−0.009 [−0.118,0.142] and−0.019 [−0.098,0.050]. There is no resolved evidence that top16 is necessary or sufficient for the full planning behavior. Both subspaces can rank this small fixed bank reasonably; this does not mean either preserves all useful state information.

Visual-only C7 regret is0.358, versus proprio-only1.487. S0 is the opposite warning: full/proprio-only regret both0.608, visual-only11.555. Proprio can hide failure of the visual action representation. D6 visual-only regret13.315 versus native2.022 shows another such dependence. See full visual/proprio decomposition and randomized controls in FigureC and CSVs.

![H3 scoring sensitivity](figures/C_H3_metric_sensitivity.png)

FigureC is a **changed objective**, not an H3 altered autoregressive rollout. Curves show means; intervals and all negative model pairs are in the tables. Random controls preserve rank, not captured energy; their separate energy-aware counterparts are in H1.

### 3B — H1 increment intervention and an exact equivalence

For every architecture, let δ=p−z. We retain384 dimensions and form p_top=z+Pδ or p_tail=z+(I−P)δ, preserving the original goal and predicted proprio. For a fixed start z and goal g:

\[
\|z+P(p-z)-g\|^2=\|P(p-g)\|^2+\|(I-P)(z-g)\|^2.
\]

The second term is constant across candidates. Therefore top-only increment ranking equals top-metric ranking, including the unchanged proprio contribution. The complement has the analogous identity. We verified that all starts have identical source/goal features across candidates; maximum residual nonconstant term was4.88e−15. Candidate-quality results match exactly in16,740 joined rows. **Do not cite agreement between3A and3B as a second independent confirmation.**

Endpoint accuracy is a different measurement. C7 red H1 prediction/copy error ratio is0.248 for full output,0.520 for top16-only,0.728 for remove-top. Its fixed train-only block readout gives22.67px,34.53px and41.06px, respectively. Thus both partitions contribute to one-step endpoint fidelity. This reinforces, without duplicating, the old held-out state readout result47.01px(top16) versus15.33px(full) from the separate128-window P2 protocol.

![H1 output intervention](figures/D_H1_increment_intervention.png)

Random energy matching scales the random projection **per start** to match the state-top/tail predicted-increment energy. It uses no realized outcome, but is a gain change as well as an orientation control and is no longer an orthogonal projector. Kept/removed increment and action-relative energies, scaling factors and unsupported matches are recorded per condition. For C7 red k16, the matched random-top arm has lower mean top5 regret5.759 than full8.852, yet block readout worsens22.67→52.07px and prediction/copy error rises0.248→1.226. This is a concrete reason not to interpret favorable finite-bank rescoring as better dynamics. Only7/15 H1 starts have any successful action in the bank; no deployment benefit is established.

The auxiliary intervention readout uses fixed-alpha1 ridge on864 TRAIN/default states, with one common RMS scale and targets blockXY/sinθ/cosθ. It is frozen for all output conditions. Matching caches are missing for S0/S7, so their intervention physical-readout cells are explicitly unavailable; their existing P2 readouts remain available separately. No agent readout was invented for the missing cohort.

## Competing explanations after these results

|Explanation|What this study supports or contradicts|
|---|---|
|H1: generic concentration|Supported descriptively in all three matched pairs. Rejected as a sufficient explanation of physical fidelity or good choices by C4/C5,D6/D7,S0.|
|H2: useful action alignment|C6/C7 supports a conditional account when **paired response direction and magnitude** are included. Overlap alone fails; S7 has higher actual/predicted overlap than C7 without better response fidelity.|
|H3: scale / optimization / parameterization|Still unresolved. D7 amplitude overshoot and gain-control tradeoffs make it plausible that optimization or coordinates matter. This observational study cannot distinguish these causally.|
|H4: useful tail information|Supported by held-out physical readouts and C7 intervention errors. This does not imply every tail direction is useful or that the leading PCs are unnecessary for all tasks.|

The strongest defensible revision is: **residual training changes where action-induced variation lies; favorable performance additionally requires accurate action-relative responses in the learned coordinates, usable physical information beyond the highest-variance axes, and a goal metric that does not rely on shortcuts.** This remains a conditional observational account. It neither disproves useful compact task subspaces nor proves an optimal rank.

## What is not established

No causal mediation by PCA, superiority of low rank, top-PC necessity, universal residual/inverse synergy, cross-window necessity, improved closed-loop control after projection, or multiple independent training-seed generality. Representation-space errors across independently trained encoders are not direct information comparisons. Candidate covariance mixes action effects with action/state interaction and bank composition; it is not a controllability Gramian. Absolute state/error spectra and physical curves use distinct explicitly labelled cohorts. Fresh encoder×predictor separation, H3 intervened rollout and new deployments have not been run here.

## Smallest next decisive experiment and cost

1. **Reachability-matched bank, only after an approved budget:**50 new independent starts,64 shared candidates, H1/H3, C6/C7/S7 initially. Predeclare top5 physical regret and separate agent/block outcomes, keep goal-producing actions as calibration, and stop at a fixed compute cap. This is6.7× the per-model endpoint count of the current15×32 bank; replay/render/search costs need a timed pilot. A provisional ceiling of2 GPU-hours plus CPU replay time is a budget envelope, not a measured forecast. It addresses whether the present choice results survive more representative reachable alternatives.
2. **Frozen encoder × fresh predictor2×2:** C6/C7 frozen visual encoders crossed with fresh Direct/Residual predictors, common frozen action/proprio encoders, identical targets/schedule/updates,3 predictor initialization seeds if affordable. Four cells per seed,12 fits. Approve a100-update throughput pilot first; total cost =12×approved updates×measured seconds/update plus evaluation. No honest fixed-hour estimate exists before this pilot. This separates representation accessibility from predictor parameterization better than more PCA plots.
3. **Repeated H3 intervention:** deferred. One-step ranking equivalence and physical-error degradation do not justify calling current projections a better planner. If later approved, use fixed starts/candidates, verify off-manifold effects and full-rollout parity before any closed-loop test. Existing endpoint caches cannot simulate changed internal histories; new bounded frozen rollout inference would be required.

No approval is requested as a blocking step for this completed analysis; these are optional future experiments that have not been launched.

## Separate live evaluation update

At13:20EST, the already authorized S7 CEM/adaptive-ON SNP5 evaluation completed34/50(68%); L was running and SNP1 remained queued. D7/C7 references are38/50(76%)/37/50(74%) on SNP5. This single checkpoint/task-cohort result is not additional training-seed replication. Consult the current worker status for later completion; these deployments are separate from the frozen red/default analysis above. Medium training remains unstarted.
