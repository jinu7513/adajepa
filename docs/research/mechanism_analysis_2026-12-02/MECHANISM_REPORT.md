> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Mechanistic analysis of AdaJEPA latent dynamics

> **Later interpretation clarification:** The researcher’s hypothesis concerns useful directions and predictor-compatible organization, not universally smaller rank or sufficiency of top16 variance PCs. The top16 result does not refute that broader hypothesis. Current emphasis is domain randomization, with D7→S7 primary and S7→C7 additional. See [the current direction and focused comparison](../domain_randomization_2026-12-02/README.md). Numeric results below retain their original protocol.


## Scope and newest verified evidence

**The strongest supported account is selective preservation and prediction of useful physical information under appearance change, not low rank or universal residual–inverse synergy.** C7 retains transferable physical readouts and better red H3 elite quality than several controls. However, the fixed-bank decision advantage is horizon-dependent, and favorable spectrum changes can coexist with worse choices.

P1 is complete for S0/C0/C5/C6/C7/D7/S7 at epoch5, default/red, H1/H3. P2 adds balanced appearance partitions, grouped-CV physical/action probes, action controls and cross-appearance response comparison; contact evidence is consolidated from the validated bank and existing corrected readouts. P3a now covers all same-loss pairs C4/C5, C6/C7 and D6/D7, including new frozen candidate costs for C4/D6. P3b is a design only. P4 is deferred. P5 consolidates nine existing valid snapshots; it is not a new per-checkpoint3-foldCV study.

During this analysis S7 completed CEM adaptive-ON red deployment: **38/50 (76%)**, versus C7 **42/50 (84%)**. The paired-task difference is +8 percentage points, with exploratory95% task-bootstrap interval **[-2,+20] points**. Both use the identical target hash; these are50 evaluation tasks, not50 training seeds. S7 default is47/50 (94%). At report preparation S7 GD was pending. Medium preparation is READY; no Medium or seed1 training was launched by this work.

Publication HEAD: `f762f2ada608034b7b06296f2d0a096f0a91a818`. Live experiment HEAD: `c95ed45179c39c96e8224442c8eb3f6acb01e5f3`, with uncommitted source changes, so file hashes are authoritative. Public `snapshot_2026-12-02` captured12:15EST is historical; local completed S7 artifacts supersede its pending entry.

## Protocol and audit corrections

All newly evaluated models are **frozen, without adaptation**. Each checkpoint keeps its own encoder and predictor. Primary P1 uses15 independent validation trajectories, one start each,32 shared candidate actions, and two colors. H1 is5 simulator controls; H3 is15. The same real endpoints, history, goal, candidate actions and seeds are used across models. Bootstrap resamples starts, not480 correlated branches. Confidence intervals are exploratory, percentile,10,000 draws, without multiple-comparison correction.

The native planner is `create_objective_fn(alpha=1,base=2,mode='staged')`. At outer step0 on the full rollout, the objective is terminal **visual MSE + proprio MSE**. We call this exact implementation and test endpoint/full-rollout parity. Every visual and proprio dimension is retained; action channels do not enter the cost. The weighted394D concatenation scales384 visual and10 proprio components by their respective square-root dimensionality, allowing exact center/response decomposition in native-cost units. These results do not reproduce later staged objectives, online adaptation or closed-loop replanning.

The evaluator itself does **not** define a scalar physical task cost. It reports success when the combined agent/block XY norm is below20px and wrapped block angle error is belowπ/9, plus raw7D state distance. We explicitly define a derived physical proxy:

`T = ||[agent_xy,block_xy] - goal_xy||²/20² + wrap(angle-goal_angle)²/(π/9)²`.

Regret is selectedT minus minimumT within the identical finite pool. It is unitless, not a failure percentage. Exact native success, state distance, elite success, Kendall, Spearman, pairwise preference, top5/top10 overlap and elite costs are retained in CSV. A block-only physical proxy and visual-only/proprio-only costs are **auxiliary changed-metric sensitivities**, not the primary objective.

Goal reachability matters: H1 has a successful candidate in7/15 starts. H3 has one in15/15 and includes the exact recorded goal-producing candidate. Consequently full-bank E selecting that candidate and obtaining zero regret is partly tautological. We retain all32 as requested and separately exclude the exact-goal candidate (31 remain in H3); all15 starts still contain a successful candidate. We never silently replace the primary pool.

Copy and zero-future-action controls produce identical outputs across all candidates. Their rank is undefined. Stable sorting chooses candidate0, which is the perfect H3 goal candidate, so their apparently good chosen-action score is an ordering artifact. `P1_tied_controls.json` reports uniform-tie expectations; raw tied-control top-k selections must not be interpreted as planning ability.

## P1 results: decision quality is not explained by latent error alone

All entries below are mean physical-proxy regret; lower is better. Top5 regret compares the selected five candidates with the true best five in the same pool.

|Model|H1 red P, all32|H3 red P, all32|H3 red P top5, all32|H3 red P, exclude exact goal|H3 red E, exclude exact goal|
|---|---:|---:|---:|---:|---:|
|S0|0.887|0.323|0.482|1.046|0.152|
|C0|1.963|1.053|0.766|1.377|0.177|
|C5|8.438|2.019|1.234|1.944|0.122|
|C6|10.643|0.706|0.701|1.226|0.145|
|C7|14.714|0.212|0.309|0.232|0.130|
|D7|4.957|6.656|3.802|6.568|0.141|
|S7|14.568|0.670|0.408|0.643|0.122|

Here P uses the predicted endpoint and E uses the encoded real endpoint with the same native goal cost. All cross-model comparisons below use fixed physical outcomes, rather than raw cross-model MSE. See [the H3 figure](figures/P1_ladder_h3.png), [H1 figure](figures/P1_ladder_h1.png) and [paired intervals](P1_paired_CI.json).

**A supported predictor bottleneck for D7 on red.** With the exact-goal candidate excluded, D7's realized cost has regret0.141, but predicted cost has regret6.568. This supports a substantial prediction-to-decision mismatch within this bank. It does not support declaring its encoder universally collapsed. A good E cannot separate encoder quality from the chosen goal metric or establish physical sufficiency.

**C7's advantage is narrower than the original story.** In H3, C7 minus C5 P regret is-1.808 [−2.905,−0.885]; C7 minus S7 is-0.458 [−0.918,−0.092]. Against C6, the estimate is-0.495 [−1.137,+0.038], so a decisive improvement is not established. At H1, C7's mean regret is14.714, versus10.643 for C6 and8.438 for C5; intervals for these differences include zero. The strongest universal-ranking version of the C7 mechanism is falsified/not supported. H1's less reachable goal and sensitivity to a few poor choices also limit interpretation.

**Broad rank correlation can hide elite failure.** S0 has H3 red native Spearman0.917, higher than C7's0.872, despite poor visual information. In the exact-goal-excluded sensitivity, S0's native predicted regret1.046 is exactly reproduced by proprio-only choices; visual-only regret is17.117. C7 native and visual-only regret are both0.232, while proprio-only is0.933. Thus S0's seemingly good native ordering can be carried by proprio. This is a concrete reason to avoid using a single broad rank statistic as the mechanism. Broad/random candidate proposals make easy coarse ordering different from selecting useful elites.

**Prediction errors are model-specific and action-dependent.** H3 red visual prediction/copy error ratios (ratio of summed errors across starts) are S0=6.342, C0=0.869, C5=0.813, C6=0.760, C7=0.306, D7=5.035 and S7=0.449. C7 is closer to its own realized target than the controls under this normalization, but independently learned targets can retain different information. The ratio does not equalize tasks across latent spaces. In P1, target variance is within-start dispersion across candidate endpoints; in P2 it is dispersion across sampled validation windows. Copy error measures persistence from the current encoded state. These denominators answer different questions and must not be pooled.

## Oracle repairs localize some errors, but do not monotonically improve decisions

For each start, `mean||p-y||² = ||mean(p)-mean(y)||² + mean||(p-mean(p))-(y-mean(y))||²` is checked numerically. C replaces predicted mean with true mean; R replaces candidate-relative response with the true response; E replaces everything. These use unavailable true future and are **non-deployable diagnostics**, following [Min et al., When Low Prediction Error Misleads Planning](https://arxiv.org/abs/2610.05550), not new contributions.

For C7 H1 red, response repair lowers mean regret14.714→2.663; paired change-12.052 [−29.148,−0.338]. Center repair barely changes it,14.714→14.742. This supports response error, rather than a removable common shift, as a bottleneck for these short-horizon choices. It does not explain all C7 deployment successes.

For C7 H3 red, response repair changes0.212→0.211, essentially no mean benefit; center repair gives0.291. D7 H3 response repair increases mean regret6.656→53.236, with a very wide paired change interval [−7.815,+151.234]. Its center repair gives4.336 and full E gives0. This is an uncomfortable negative: mathematically reducing one latent error component need not improve physical choice, because the remaining center, candidate response and goal metric interact. The large D7 mean is outlier-sensitive, not evidence that truthful responses are generally harmful. See [oracle repairs](P1_oracle_repair.csv) and [decomposition figure](figures/P1_center_response.png).

## P2 results: content matters, and useful information is not confined to top16

The new probe protocol uses256 train/default windows and128 validation windows drawn from **21 independent validation trajectories**. PCA is fit on train/default only and refit inside each3-fold trajectory CV split for ridge selection. Feature scaling uses a common RMS, without whitening small eigenvalues. No red data selects the basis, readout or regularization. Full means all384 native visual dimensions, not a truncated PCA span. Physical probes predict blockXY, angle sin/cos and agentXY; action probes read normalized action chunks from observed latent changes projected on state PCs. Constant-train-state/action baselines are included.

The balanced paired-color decomposition is `z(c,s)=grand + color(c) + state_index(s) + interaction(c,s)`. Its orthogonal energy terms sum to centered total variance. “State-index” includes all state-correlated visual content, not exclusively physics. Appearance-dependent state information contributes to the interaction. Without repeated noisy renders, an independent measurement-noise term is not identifiable; the near-zero remainder is numerical, not evidence of no nuisance.

|Model|Red/default color-mean fraction|Color×state interaction fraction|Red blockXY RMSE, top16 (px)|Red blockXY RMSE, full (px)|
|---|---:|---:|---:|---:|
|S0|96.20%|1.90%|665.26|1974.30|
|C0|0.96%|2.60%|26.56|25.25|
|C5|0.55%|1.78%|41.40|23.63|
|C6|1.04%|6.59%|48.98|29.56|
|C7|0.12%|0.73%|47.01|15.33|
|D7|17.97%|17.67%|64.01|38.92|
|S7|5.32%|17.25%|57.66|80.51|

RMSE above is EuclideanXY RMSE; coordinate RMSE is smaller by√2 and separately stored. The constant-state Euclidean baseline is81.77px. S0's1974px result is unbounded linear-readout extrapolation under red, not a literal physical position error of the deployed policy. It establishes poor transfer of this particular default-trained linear readout, not absence of every possible nonlinear physical code. Uncertainty is in [P2_uncertainty.json](P2_uncertainty.json): validation-trajectory bootstrap conditional on the trained model/readout, not training-seed uncertainty.

**S0 is the explicit negative control.** Its default-only state effective rank is1.416 and R16=0.9972, yet full-latent red action readout is no better than a train-constant baseline (MSE ratio1.0002). Its default/red color-mean fraction is96.20%. Earlier pooled-training-color rank≈2.10 is a different sampling/basis protocol and is not contradicted by1.416. Do not join these as a training trend.

**C7 has useful information beyond the high-variance PCs.** Its red block readout improves47.01→15.33px from16PCs to full. C0 at16PCs is already26.56px, better than C7 at16PCs, despite worse closed-loop red performance. Thus “the top few components suffice” is unsupported, and top-k physical accessibility does not order deployment success. C7 full-latent red action MSE is0.258 of the train-constant baseline, versus C6=0.349, C5=0.462 and C0=0.485. These are accessible information tests, not proof the planner uses the same readout.

**S7 challenges both necessity and sufficiency claims.** S7's paired color-mean fraction is5.32%, with17.25% interaction, while C7's corresponding fractions are0.12% and0.73%. Nevertheless S7 achieves76% red deployment, and the C7–S7 task interval includes zero. S7's full default-trained red block readout is80.51px, nearly the constant baseline, despite useful relative dynamics and control. A poor absolute linear readout therefore does not prove absence of useful planning information; basis/regularization and appearance-dependent coordinate changes matter.

**Action intervention is supported, not a standalone causal explanation.** Shuffling only the current action, while preserving history/past actions/proprio, increases red prediction error by factors1.12(S0),3.62(C0),7.90(C5),2.96(C6),28.09(C7),1.39(D7),9.34(S7). C7's large ratio partly reflects its small correct-action denominator. We retain absolute and copy-normalized errors, zero-action controls and real counterfactual response fidelity. Cross-appearance comparison centers responses within each start, so a constant color offset is separated from candidate discriminability; all vector comparisons are within the same encoder coordinates.

Actual replay contact flags, distance-to-contact, block displacement≥2px and wrapped rotation≥0.02rad are recorded in `P2_contact_bank_counts.csv`. Contact/no-contact subsets have15 contributing starts but correlated candidates; start-phase subgroups are smaller and explicitly counted. Existing corrected physical contact readouts are reused with their separate fixed-alpha protocol. We do not infer that contact causes a failure or that all observed action signal is block movement; agent motion is an important competing signal.

## P3a: same-loss residual pairs are not a universal improvement

Residual skip applies to **visual and proprio channels**, excluding action channels. Action outputs are direct and excluded from the JEPA prediction loss. Therefore adding residual changes more than an image-only increment. Matched same-loss pairs and their red H3 native choice changes are:

|Direct→Residual pair|Change in mean P regret|Paired95% interval|
|---|---:|---:|
|C4 -> C5|+0.980|[+0.190, +1.923]|
|C6 -> C7|-0.495|[-1.137, +0.038]|
|D6 -> D7|+3.097|[+0.926, +5.660]|

C4→C5 raises R16 from0.319 to0.828 in the corrected replay protocol and lowers prediction/copy error0.486→0.256, yet H3 choice regret worsens. D6→D7 raises R16 from0.231 to0.548 while red prediction/copy error worsens2.946→4.208 and H3 choice regret worsens. C6→C7 improves accessible readouts and normalized prediction substantially, but its H3 choice improvement is uncertain at N=15. These comparisons reject an explanation based on residual, low rank or highR16 being generically good.

`P3a_spectra.json` includes centered covariance spectra and absolute energies, not just normalized rank. `P3a_matched_pair_metrics.csv` retains R(k)/readout summaries and copy/target-variance normalization with the historical protocol clearly labelled. Paired-example linear CKA is descriptive; raw PCA eigenvectors from independently trained encoders are not compared as if their coordinates were aligned. A post hoc correlation is not causal mediation. Encoder geometry versus predictor parameterization remains unresolved; only the proposed frozen2×2 test directly addresses it.

## P5: sparse saved snapshots, not a resolved learning trajectory

Nine existing snapshots are consolidated: shared released pretrained reference plus S0/C0/C7/S7 at epochs3 and5. The reference is not branch epoch0 and has no matched newly initialized inverse heads. Centered state/observed/predicted spectra, absolute energy, effective rank, R16, physical prediction, action reconstruction, copy/variance-normalized error, paired-color partition, current-action shuffle and subspace drift/CKA are linked in the P5 files.

A useful counterexample is S7 e3→e5 on red: prediction/copy improves0.246→0.172, but decoded block-motion RMSE changes8.59→9.01px. S0 remains poor despite a highly concentrated representation. Existing drift was measured in a model's tracked coordinates and can reflect rotations or near-degenerate eigenspaces. Existing readouts select ridge with a held-out train-trajectory split; they are not silently relabelled as the new3-foldCV probes. With only e3/e5, no onset time, monotonic development or exact stabilization claim is justified.

## What the results do not show

These analyses do not establish causal mediation by residual learning, universal cross-window necessity, universal residual–inverse synergy, low-rank sufficiency, absence of physical information in S0/D7/S7, or C7 dominance on SNP5/L. A finite-bank oracle does not guarantee closed-loop success. Frozen H1/H3 analysis cannot explain all adaptive-ON MPC behavior. The favorable H3 comparisons are exploratory and include negative H1 results; one training seed and15 independent starts limit generality. The probe set has128 windows but only21 validation trajectories. Candidate pool geometry, goal reachability, proxy weights and proprio can substantially affect the answer.

## Reproducibility and next decision

Small deterministic tests passed:16 P1/replay/render tests and2 PCA/partition tests. Additional validation replays cached H1/H3 branches exactly, including full physical state/velocity/contact/history and pixels;300 native-cost comparisons agree with prior independent frozen inference to maximum absolute difference9.60e−7;10,080 selected candidate IDs match their physical outcome metrics. Checkpoint/config/bank/source hashes, seeds, software versions and source dirty-state digest are in the manifests. Invalid color-v1, stale-pose-v3 and legacy state-stepping evidence is excluded. Original checkpoints and reports were not edited.

The smallest next decisive study is a **reachability-matched, planner-derived fixed bank** for C6/C7/S7, with local candidates and enough independent starts to test elite quality rather than easy coarse ordering. Do not auto-run it. If the research claim specifically concerns architecture-induced encoder geometry, the frozen C6/C7 encoder × fresh Direct/Residual predictor2×2 is the decisive follow-up, requiring approval and a budget. P4 projection/planning interventions are deferred until these ambiguities are resolved. See [NEXT_DECISIVE_EXPERIMENTS.md](NEXT_DECISIVE_EXPERIMENTS.md).

The report uses established analysis ideas, not a new method: [Min et al.](https://arxiv.org/abs/2610.05550) for P/E and oracle repairs; [Van Assel's spectral view](https://huguesva.github.io/blog/2026/world-models/) for the distinction between variance, predictability and useful action modes; [Simon et al.](https://proceedings.mlr.press/v202/simon23a.html) as inspiration for comparing saved modes through training, without assuming its SSL theory holds here.
