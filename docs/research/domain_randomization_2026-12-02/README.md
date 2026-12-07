> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Domain randomization and predictor-usable representation structure

**Current research direction, clarified by the researcher after the mechanistic report.** This note adds a focused CPU-only comparison of existing D7/S7/C7 caches. No new world model, predictor, loss or deployment was trained here. For minimal reading routes, use the [context index](../../handoff/CONTEXT_INDEX.md).

## The hypothesis, stated correctly

> Useful physical/action information may be organized in a limited set of effective directions that a predictor can exploit. Simply increasing variance or dimensionality is not sufficient; the organization, predictability and task relevance of that information matter.

This does **not** assert that smaller rank is always better, that every representation should be low rank, or that the first16 variance PCs suffice. The broader hypothesis remains open. The previous report's top16-versus-full result challenges a narrower variance-PCA sufficiency claim; it does not reject a compact task-useful subspace, a different basis, a larger effective k, or a nonlinear organization. Nor does it show that maximizing variance in all directions is preferable.

Keep three questions distinct:

1. **Variance directions:** where does the representation vary? PCA and covariance spectra answer this.
2. **Useful directions:** which changes encode physical state, block motion, rotation and action effects? Capacity-controlled probes and counterfactual physics help answer this.
3. **Predictor-usable directions:** which of those changes can the predictor reliably produce and the native planner use? Prediction/copy comparisons, action interventions and physical choices are needed.

A useful direction can have low variance; a high-variance direction can be predictable appearance or irrelevant motion. Concentration by itself answers none of these questions. Conversely, failure of a particular top-k PCA readout does not eliminate the useful-structure hypothesis.

## Domain randomization is the primary contrast

All three models contain residual, inverse and SIGReg and share initialization/epoch budget. Their appearance schedules differ:

|Model|Training appearance|Main comparison role|Default CEM ON|Held-out red CEM ON|
|---|---|---|---:|---:|
|D7|Default color only|No color randomization|45/50 (90%)|2/50 (4%)|
|S7|Random color per window; input/target same|Color diversity with within-window appearance consistency|47/50 (94%)|38/50 (76%)|
|C7|Random different input/target colors|Additional cross-color pairing bias|45/50 (90%)|42/50 (84%)|

These are the verified December2 12:51EST evidence-cut results, not a live status feed. S/C use default/blue/green during training; red is held out. Fifty tasks are evaluation repetitions, not training seeds. Sources: the [mechanistic report](../mechanism_analysis_2026-12-02/MECHANISM_REPORT.md) and [paired S7/C7 evidence](../mechanism_analysis_2026-12-02/latest_deployment_evidence.json).

**D7→S7** is the primary color-diversity comparison. **S7→C7** asks what different-color input/target pairing adds when training color support is matched. Per-window schedules are not identical, and one encoder-training seed does not establish a universal causal effect.

Cross-color pairing makes exact target appearance less predictable from source appearance; under the prediction objective this creates pressure to suppress or avoid relying on unpredictable appearance variation. It is not a hard mathematical constraint that every color feature disappears. Same-window randomization leaves color predictable within each pair, so a useful model can in principle retain appearance variation while learning shared dynamics. It can also take an appearance shortcut, as S0 shows. Neither schedule guarantees useful representations.

S7 is therefore a valuable primary model, not merely a failed approximation to C7. Its76% red result supports taking same-window domain randomization seriously. The C7−S7 paired difference is8pp with95% interval[−2,+20]; this neither proves S7 superior nor establishes equivalence. Prefer same-window as a research direction because of the question it tests, while keeping performance claims limited to measured evidence.

## Paired-state 3D PCA

![D7 S7 C7 paired-color PCA](figures/paired_color_pca3d.png)

[Vector PDF](figures/paired_color_pca3d.pdf). Each model has a separate PCA basis fit to its train-split default/blue/green features; red is never used in fitting. This pooled-color diagnostic basis does not mean D7 was trained on blue/green. Top-row colors denote appearance; bottom-row colors denote true block x, with marker shape distinguishing default/red. Thin lines join a subset of the exact same physical states across appearances. Axes, signs and scales are model-specific; do not compare raw PCA coordinates between encoders.

D7 shows a pronounced appearance displacement in this projection. C7 paired points nearly coincide; S7 is intermediate and preserves nontrivial appearance-dependent variation. This is descriptive, not a proof of physical usefulness or absence of a color code. The top3 components capture only part of the representation, and their explained-variance fractions are labelled.

The existing full-dimensional paired default/red decomposition helps quantify the distinction:

|Model|Color-mean fraction|State-index main-effect fraction|Color×state interaction|
|---|---:|---:|---:|
|D7|17.97%|64.36%|17.67%|
|S7|5.32%|77.43%|17.25%|
|C7|0.12%|99.15%|0.73%|

Source: [balanced feature partition](../mechanism_analysis_2026-12-02/P2_feature_content.csv). State-index variation is not exclusively physics; interaction is not automatically noise. Small variance in a color direction does not prove color is undecodable. These fractions quantify geometry, not control success.

## Where variation lies versus how well it is predicted

![State and transition energy versus prediction skill](figures/pca_energy_and_predictor_skill.png)

[Vector PDF](figures/pca_energy_and_predictor_skill.pdf). Here the basis is **train/default-only** state PCA, unlike the pooled-color basis used for the visualizations above. Each panel compares cumulative state variance, observed/predicted change energy and prediction error relative to persistence. The data are the same128 paired validation windows from21 trajectories for all models.

For a projection U_k, the lower panels report:

\[
Q(k)=\frac{\sum_t\|U_k^\top(\hat z_{t+1}-z_{t+1})\|^2}
{\sum_t\|U_k^\top(z_{t+1}-z_t)\|^2}.
\]

Q<1 means the existing prediction is better than copying the current latent in the scored directions. Full includes all384 dimensions. We **only project for scoring**: there is no modified rollout, new compact predictor, or proof that the original predictor internally uses only those directions. Different k retain different target information, so a smaller Q at one k does not establish that choosing that k improves control.

|Model|Default full Q|Red full Q|Red95% trajectory-bootstrap interval|
|---|---:|---:|---|
|D7|0.026|4.382|[3.667,5.180]|
|S7|0.033|0.172|[0.157,0.189]|
|C7|0.029|0.058|[0.046,0.073]|

D7 is highly accurate relative to copy in default, yet worse than copy in red. S7 keeps useful within-color prediction on red despite remaining appearance variation. C7 improves this latent diagnostic further. Each ratio uses the model's own learned target; it does not equalize retained task information across encoders. Bootstrap intervals are conditional on fixed models/bases, with21 trajectory clusters, not128 independent windows or multiple encoder seeds.

Selected exploratory examples show why both location and predictability matter:

- **S7 top16:**94.81% of train/default state variance, but only56.32% of red observed-change energy; Q=0.130. Large state variance coverage does not mean all dynamics are captured.
- **C7 top64:**99.69% of train/default state variance and98.38% of red observed-change energy; Q=0.052. This is consistent with concentrated, predictable changes in this basis, but does not show those64 directions suffice for physical planning.
- **D7 top64:**99.72% of state variance and90.89% of red observed-change energy; Q=4.643. High coverage alone does not ensure the predictor handles the changed appearance.

The old C7 block readout improves47.01→15.33px from16 variance PCs to full latent. That result tells us to avoid equating **leading variance PCs** with the **best useful directions**; it does not refute the researcher's broader hypothesis.

## A staged test of useful structure, without immediately retraining everything

1. **Completed cheaply here:** paired-color PCA, state/change energy and directional prediction/copy curves, using existing cached features. CPU computation took about5seconds on this server (excluding documentation/publication).
2. **Next analysis-only candidate:** compare variance PCs with train-fitted physical/action-aligned or predictor-response directions at matched k. Select k/regularization on training trajectories, keep red held out, and include random/energy-matched controls. This would test accessibility; supervised axis selection must be disclosed and cannot itself prove planner usage.
3. **Stronger necessity/sufficiency test:** retain/remove candidate directions with matched controls, starting with one-step accuracy then multi-step and fixed-bank decisions. Watch for off-manifold artifacts; do not interpret every projection failure as mediation.
4. **Later controlled training:** fit fresh predictors on frozen encoders, or compare compact input/output structures under a fixed budget. First agree which hypothesis the cells address. The existing C6/C7×Direct/Residual2×2 isolates part of the residual question; it does not replace the D7/S7/C7 domain-randomization comparison. Any expansion to D7/S7/C7 with two predictor types would be six cells and requires a separate budget.

Feature caching can avoid repeated frozen-encoder forward passes during a fresh-predictor study. More seeds and full MPC are the expensive stages. No reliable end-to-end runtime is claimed before a throughput pilot; neither this note nor the researcher's timing comment launches new training.

## Evidence and reproduction

- [Directional values for every k](directional_prediction.csv)
- [Full prediction/copy values and intervals](prediction_summary.csv)
- [Source hashes, fit protocol and internal checks](provenance.json)
- [CPU analysis script](analyze.py)
- [Published-file hashes](files.sha256)
- [Earlier full evidence and limitations](../mechanism_analysis_2026-12-02/README.md)

The script uses NumPy/Matplotlib only and imports no model/trainer. It verifies cached-feature SHA256, paired sample identity, PCA orthonormality and equality between full-basis and unprojected error ratios. Cached features remain outside Git. For reproduction, place the script in `${ANALYSIS_ROOT}/reports/domain_randomization_20261202_v1/` and restore the original adjacent `mechanism_analysis_20261202_v1/P2_manifest.json` plus the feature files it names. Public plots and CSVs need no server access.
