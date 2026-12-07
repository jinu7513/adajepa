> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Why lower latent loss can worsen decoded physical prediction

**The proposed readout-sensitive error-allocation mechanism is contradicted for the tested decoder.** Across both frozen encoders and all three paired predictor initializations on red, Residual reduces aggregate latent error **and** the readout-weighted prediction-versus-target discrepancy. Physical RMSE still worsens because Direct prediction errors cancel more of the default-trained decoder's error on actual red endpoints. The exact cross term explains the reversal; latent loss alone does not measure physical prediction quality.

This is an algebraic explanation conditional on the decoder and cohort, not proof that Direct learns physically better dynamics, that cancellation was intentional, or that Residual is a better planner. A separate red-oracle diagnostic reverses the decoded physical ranking again, reinforcing decoder dependence. No new training or deployment ran.

## Scope and provenance

- Twelve completed fits: fixed C6/C7 visual encoder seed0/epoch5 × fresh Direct/Residual × predictor initialization0/1/2, update10000. All completion hashes, shared initial weights and per-seed sample schedules checked. Fixed predictor weights equal the marker-referenced latest weights, despite different serialized checkpoint hashes.
- 8192 TRAIN windows from8192 trajectories; 1024 validation windows from21 trajectories; same physical identifiers, states, actions, and frozen proprio/action embeddings across both encoder/color arms. TRAIN and validation trajectory numbers have separate namespaces. Physical readout is the original fixed alpha1 TRAIN/default endpoint ridge, independently reconstructed to numerical tolerance.
- New PCA uses only8192 TRAIN/default endpoints. Evaluation uses the final of three teacher-forced next-state slots: H1 is5physical steps; it is not a three-step open-loop rollout. Predictor training uses different TRAIN source/target colors; evaluation is within-color default/red.
- Missing predictions were reconstructed on **CPU only, two threads**, after user approval of a900s limit. Pilot estimated36.3s; actual inference39.7s. CPU float32 versus original CUDA bf16 relative metric difference ≤0.213%. Original published results remain intact.
- Separate original-joint-predictor candidate cohort:15physical starts ×32actions at H1/H3; H3 primary decisions exclude exact-goal candidate0. These results cannot be attributed to the fresh predictors.

Full identifiers and hashes: [provenance.csv](provenance.csv), [audit.json](audit.json), [inference manifest](inference_manifest.json), [supplemental verification](supplemental_verification.json). Methods and commands: [METHODS.md](METHODS.md). The initial and oracle protocols were written before their respective computations.

## 1. Every paired seed: the original contradiction survives re-evaluation

Below are CPU float32 results. Each row pairs Direct→Residual for one fixed encoder and predictor initialization. Latent Q is within-encoder visual MSE/copy MSE; weighted MSE is ||W(pred−actual)||² in px²; physical RMSE compares decoded prediction with true block XY in px.

|Encoder|Init|Color|Latent Q D→R|Weighted MSE D→R|Physical RMSE D→R|
|---|---:|---|---:|---:|---:|
|C6|0|default|0.371→0.432|229.52→160.75|15.48→16.58|
|C6|0|redBlock|0.688→0.585|468.58→261.16|22.16→28.15|
|C6|1|default|0.373→0.484|223.41→179.95|15.07→16.04|
|C6|1|redBlock|0.718→0.661|541.20→297.15|20.47→27.42|
|C6|2|default|0.366→0.431|204.45→185.45|15.40→16.84|
|C6|2|redBlock|0.681→0.583|547.78→244.79|20.36→27.28|
|C7|0|default|0.078→0.074|60.00→40.09|9.48→7.83|
|C7|0|redBlock|0.143→0.104|137.18→61.54|11.97→14.36|
|C7|1|default|0.089→0.070|80.36→43.16|9.42→7.92|
|C7|1|redBlock|0.151→0.101|164.26→62.39|11.58→14.16|
|C7|2|default|0.079→0.070|74.52→44.33|9.19→7.73|
|C7|2|redBlock|0.144→0.097|131.92→65.61|12.23→14.10|

Red mean ± sample SD of per-fit physical RMSE (initialization spread only):
C6: direct 21.00 ± 1.01px, residual 27.62 ± 0.47px.
C7: direct 11.93 ± 0.33px, residual 14.21 ± 0.14px.

Default is not the same pattern as red: C6 Residual has larger aggregate latent error and physical error, even though weighted discrepancy decreases; C7 Residual improves all three. Across encoders, raw latent errors are not a shared semantic scale. These are three predictor initializations of one encoder, not three world-model training seeds.

![Latent, weighted and physical errors](figures/latent_weighted_physical.png)

## 2. The exact cross term accounts for the physical reversal

Let e=pred−actual and d=r(actual)−true XY. Then decoded prediction error is We+d, and

**physical MSE = encoded-target decoder MSE + weighted predictor MSE + 2 mean〈We,d〉.**

The encoder/readout/true endpoints are fixed within an encoder/color, so the first term is identical between Direct and Residual. Offsets cancel in We but not in d. The cross term is signed; the decoder reference is not a mathematical lower bound.

Red mean across three initialization seeds (MSE terms in px²):

|Encoder|Predictor|Decoder reference|Weighted predictor error|Cross term|Physical MSE|
|---|---|---:|---:|---:|---:|
|C6|direct|635.41|519.19|-713.01|441.59|
|C6|residual|635.41|267.70|-140.22|762.90|
|C7|direct|189.67|144.45|-191.81|142.31|
|C7|residual|189.67|63.18|-50.96|201.88|

C6: weighted error decreases by251.49px², while the cross term rises by572.80px² (less negative), yielding +321.31px² physical MSE. C7: −81.28 +140.85 = +59.57px². Red mean per-seed physical RMSE changes21.00→27.62px for C6 and11.93→14.21px for C7. A mean of RMSEs is not the square root of a mean MSE; the table reports means of MSE terms for exact additivity.

All six paired red weighted-error changes are negative, with conditional21-trajectory bootstrap intervals below zero. All six physical MSE point differences are positive; C7 initialization2 has an interval crossing zero (−8.05,+113.81px²). There is no claim of population-level statistical replication from three predictor seeds. Full intervals and denominators are in [paired_contrasts.csv](paired_contrasts.csv).

![Exact decomposition and paired intervals](figures/cross_term_decomposition.png)

The rank≤2 SVD of W exactly reconstructs weighted discrepancy. [Sensitive-direction values](sensitive_directions.csv) do not support an increase in total decoder-sensitive error hidden by lower latent loss. Plausible mechanisms for cancellation include decoder bias, prediction smoothing toward the default manifold, and appearance-dependent calibration. These data identify the signed cancellation, not which learning mechanism produced it.

## 3. State-PC error allocation does not rescue the original hypothesis

All predeclared k=4,8,16,32,64,128 were computed; head+tail equals full squared error per window. At k16, mean red head/tail squared errors change C6:12.44/66.36→9.41/59.66; C7:5.70/3.77→4.04/2.47. Both bands improve in aggregate here. C6 default instead worsens in both bands. Detailed per-PC changes remain heterogeneous; no k is selected from red.

[Head/tail results](head_tail.csv) distinguish error fractions from actual transition-energy fractions, with explicit copy denominators. The state PCA is descriptive and does not identify useful directions. No predictor rollout was projected or retrained.

![Per-PC errors, three initializations](figures/per_pc_error.png)
![Head/tail error and motion energy](figures/head_tail_energy.png)

Moving/near-stationary results are retained in [results.csv](results.csv), using actual displacement≥2px or rotation≥0.02rad. These are not contact labels. The three observed-history prediction slots in [teacher_forced_slots.csv](teacher_forced_slots.csv) are teacher-forced diagnostics, not evidence of time-local error amplification during autonomous contact rollouts.

## 4. Red calibration reverses the decoded ranking, but is an oracle

Post-primary exploratory control: three outer trajectory folds,14calibration/7test trajectories, same identities and sample counts for default and red calibration, fixed alpha1 with no red tuning. The original1024validation windows serve as calibration/test in disjoint folds; this is a new diagnostic cohort and no longer zero-shot. All predictions remain frozen.

Mean per-seed predicted XY RMSE (px):

|Encoder|Decoder calibration→evaluation|Direct|Residual|
|---|---|---:|---:|
|C6|default_to_default|40.97|43.41|
|C6|default_to_redBlock|40.31|42.82|
|C6|redBlock_to_redBlock|39.44|38.20|
|C7|default_to_default|18.45|18.24|
|C7|default_to_redBlock|18.43|18.49|
|C7|redBlock_to_redBlock|20.49|19.09|

Under red→red oracle decoding, Residual has lower physical MSE in all six paired fits. This weakens an interpretation of the original decoded ranking as decoder-independent physical accuracy. It does **not** prove global information preservation, establish a superior deployable predictor, or claim that red calibration improves every decoder. These much smaller, correlated calibration sets generalize poorly: C6 oracle encoded-target RMSE is38.38px and C7 is19.12px. The original8192TRAIN decoder is a different data-budget comparison. For C7, oracle calibration can worsen absolute error even while changing the Direct/Residual ordering.

![Matched diagnostic decoder sensitivity](figures/oracle_sensitivity.png)

[Oracle results](oracle_results.csv), [contrasts](oracle_contrasts.csv), [folds and counts](oracle_manifest.json). Conditional bootstrap intervals do not refit calibration models and omit shared-fold dependence.

## 5. Original-predictor action fidelity and planning bridge

This section reuses audited original joint predictors, **not the12fresh predictors**. All cached p/y/goal and physical-bank hashes match the earlier subspace manifest. Recomputed native costs agree to2.14e−6. H1 only7/15starts are feasible; H3 is15/15. Primary H3 decisions use31goal-excluded actions; response statistics retain32candidate-centered vectors. Uniform tie weights avoid candidate-index artifacts.

Red H3 native top5 physical-proxy regret, mean across15starts:

|Model|Predicted encoded endpoints|Realized encoded endpoints|Interpretation boundary|
|---|---:|---:|---|
|D7|3.757|0.381|Original joint predictor, fixed bank|
|S7|0.389|0.101|Original joint predictor, fixed bank|
|C7|0.405|0.140|Original joint predictor, fixed bank|
|S0|0.608|0.398|Original joint predictor, fixed bank|
|C6|0.814|0.288|Original joint predictor, fixed bank|
|D6|2.022|0.610|Original joint predictor, fixed bank|
|C4|0.935|0.292|Original joint predictor, fixed bank|
|C5|1.202|0.168|Original joint predictor, fixed bank|

Prediction error and geometry/goal-cost mismatch are separated operationally: predicted versus realized costs differ only in endpoint source; realized-cost regret remains relative to independently measured physical outcomes. These regret differences are **not an additive causal decomposition**, and realized native scores are not a physical oracle. Goal weighting and proprio remain material. S0 native regret0.608 contrasts with visual-only11.555; randomization alone is insufficient. Negative residual pairs remain: C4→C5 native regret0.935→1.202; D6→D7 2.022→3.757.

S7 versus C7 retains its important mismatch: greater effect-span overlap does not imply better action correspondence. Published crossfit k16 overlap S7 .850 vs C7 .799 is retained separately from all32 per-action red H3 cosine .731 vs .807. Raw per-action cosine/amplitude, zero-response masks, actual/predicted energies, and contact/no-contact strata are recorded. Contact means any actual branch contact; the centered reference stays the full32-action mean. Stratified summaries are descriptive, not an intervention or dense rollout analysis. Large S0 normalized errors require inspecting its small denominator rather than treating ratios as a universal physical scale.

![Original action responses and decision bridge](figures/action_and_planning_bridge.png)

D0 remains the primary baseline in deployment and the separate pooled-readout study, but has no candidate bank in this audited source; no D0 bank metric is fabricated. Fresh predictors likewise lack matched candidate-action banks, so H2/H4 are **not tested for the controlled fresh-predictor comparison**. The cached shuffled-action negative control is only sensitivity to changed input action; it lacks the corresponding true counterfactual endpoint.

## 6. Appearance-dependent structure: evidence and limits

[Cross-color response table](cross_color_response.csv) separates color-centroid displacement from same-action candidate-relative correspondence. Existing S7 oracle/alignment results remain separate128-window/21-trajectory evidence: default-trained red80.51px, red calibration28.53px; translation alone fails, richer fitted maps help but are underidentified in384D. Their original hash-verified evidence is linked from the predictor-friendliness report; they are not recomputed as part of the8192/1024frozen cohort.

The preceding [TRAIN-color readout study](../paper_b_predictor_compatible/pooled_readout/REPORT.md) supplies a zero-red-fitting counterpoint: S7 full red position104.59→50.52px with equal-row mixed TRAIN colors,42.30px pooled, while D7/C7 can worsen. Its new regularization procedure explains why104.59must not replace the old80.51 result. Retained information, transfer of a fixed decoder, accurate predictor use and planning remain four separate claims. No global invertible appearance transform or preserved planning metric has been established.

Reverified27CEM adaptive-ON reference cells preserve D0 and adverse results: D0 default/red/SNP1/SNP5/L=70/10/68/64/60%; D7=90/4/80/76/78%; S7=94/76/82/68/78%; C0=70/46/70/58/60%; C7=90/84/82/74/74%; S0 default/red18/22% and OOD unavailable. Fifty tasks are evaluation repetitions. L changes actual dynamics. S7 OFF default90%,red74% source hashes were rechecked; adaptation is not required for substantial observed red performance, but equivalence is not established. These are reused full-native deployment results, not fresh-predictor or top-k deployment.

![Paired cross-color response geometry](figures/cross_color_geometry.png)

## 7. Hypotheses, competing mechanisms and falsification

|Hypothesis|Current result|Competing explanation / decisive falsification|
|---|---|---|
|H1: Residual moves error into physical-readout-sensitive directions|Contradicted for this fixed XY decoder: weighted error decreases in every paired red fit|Decoder error cancellation explains the measured reversal. Test an independent, well-generalizing physical target or matched true action outcomes; the rank2decoder does not span all task relevance.|
|H2: Span alignment can coexist with incorrect action mapping|Supported by original joint-model diagnostics, including S7/C7 overlap-versus-cosine mismatch|Finite-bank geometry and response norms may drive differences. Fresh-predictor matched same-state/action outcomes are missing; accurate paired effects there would weaken the mapping account.|
|H3: S7 retains appearance-dependent usable structure|Consistent with separate oracle, pooled-readout, original prediction and planning evidence|Proprioception, decoder calibration and original coadaptation remain alternatives. Matched frozen S7/C7 learnability and pathway controls are not completed.|
|H4: Physically sensitive errors explain decision errors|Not established for fresh fits; original-bank predicted/realized discrepancies are measured|Native cost mismatch or proprio may dominate. Need a matched fresh-predictor candidate bank and independent physical ranking, not a correlation of unrelated cohorts.|

**Single next discriminating experiment:** evaluate the already trained12predictors on one fixed, matched counterfactual H1 action bank using the common frozen action/proprio interface and actual physical endpoints, then compare action-relative errors and native predicted/realized/physical ranks. This needs no new predictor training, but missing common-interface endpoint histories must be constructed and validated. Start with the existing15physical starts ×32actions ×default/red; preserve goal exclusion where appropriate and register budgets before any encoder inference or simulator work. Do not transplant original predictor caches: their proprio/action pathways differ. No such run is authorized or launched here.

## Validation and operational boundary

13focused tests passed (new scientific invariants plus S6/readout tests). Tests cover rank-deficient PCA/additivity, exact decoder offset and cross terms, a counterexample with better weighted but worse physical error, corrupted pairing rejection, tied rankings, and native coordinate scaling. Runtime assertions check all actual cache identities, original decoder reconstruction, per-window SVD/head-tail/physical additivity and native-cost parity. [Precision parity](precision_parity.csv) preserves all original CUDA values.

Existing jobs, checkpoints, caches, original gates, invalidation records and queues were preserved. No S6 training, new seed, GPU job, CEM deployment, architecture or loss was added. Mutable Medium latest checkpoints are not treated as completed models. Public outputs contain lightweight derived data, seven PNG/PDF figures and code; raw predictions remain in a new private analysis directory. Pending fresh-predictor action/candidate and contact-rollout analyses are explicit, not filled using another cohort.
