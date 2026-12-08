# Does residual improve prediction when SIGReg is present?

**Default: yes across all four comparisons, including raw and target-normalized error. Red: C improves Q, but the adverse D cases require a denominator-aware interpretation.** Raw Red prediction MSE decreases even in D; it is not correct to describe these D results as universally worse endpoint fitting.

All prior Q values were reproduced, maximum absolute difference1.10e-9. Frozen seed0 epoch5 PushT joint models; identical270 windows/15 trajectories; full384D visual endpoints. No new inference, training, simulation, deployment or queue changes. The older published tables are unchanged.

|Contrast|Condition|Q before→after|Prediction MSE before→after|Copy MSE before→after|Target-normalized error before→after|Existing success % before→after|
|---|---|---:|---:|---:|---:|---:|
|D4→D5|default|0.1786→0.0371|0.0389→0.0061|0.2180→0.1647|0.0430→0.0071|52→76|
|D4→D5|redBlock|2.4910→2.9258|0.3711→0.2381|0.1490→0.0814|0.6544→0.5308|2→12|
|D6→D7|default|0.1818→0.0266|0.0410→0.0045|0.2256→0.1702|0.0445→0.0053|70→90|
|D6→D7|redBlock|2.9456→4.2080|0.3403→0.2550|0.1155→0.0606|0.6325→0.6401|10→4|
|C4→C5|default|0.1743→0.0532|0.0372→0.0072|0.2136→0.1356|0.0409→0.0086|50→64|
|C4→C5|redBlock|0.4860→0.2562|0.1071→0.0363|0.2204→0.1418|0.1205→0.0433|40→58|
|C6→C7|default|0.2231→0.0307|0.0703→0.0050|0.3150→0.1613|0.0737→0.0058|70→90|
|C6→C7|redBlock|0.5012→0.0658|0.1546→0.0112|0.3084→0.1710|0.1688→0.0131|36→84|

MSEs are per visual coordinate. Target-normalized error = prediction MSE / centered variance of the actual next latent, measured separately for each model/condition. Different models have different learned target scales; raw MSE is not a common physical-accuracy scale. Success is the existing CEM adaptation-ON seed100 outcome over50 tasks, not a result on these270 windows. D0 remains the main baseline outside these targeted contrasts.

![Four conditional residual contrasts](conditional_Q.png)

## Numerator versus denominator

Every comparison has a **smaller copy denominator** after residual, not a larger one. On Default, prediction MSE falls by80.6–92.9%, more than the copy-MSE reduction, so Q improves in every contrast. On Red:

- **D4→D5:** prediction MSE ×0.642; copy MSE ×0.546; Q ×1.175. Nevertheless target-normalized error improves0.654→0.531 (paired difference95% interval[-0.194,-0.069]).
- **D6→D7:** prediction MSE ×0.749; copy MSE ×0.525; Q ×1.429. Target-normalized error is0.633→0.640, with difference interval[-0.069,0.113].
- **C4→C5:** prediction MSE ×0.339; copy MSE ×0.643; Q ×0.527.
- **C6→C7:** prediction MSE ×0.073; copy MSE ×0.554; Q ×0.131.

Both adverse D Red ΔQ intervals exclude zero, conditional on this fixed cohort/models. This does not establish training-seed generalization. Q measures performance relative to **each encoder's own copy baseline**, not an intervention with identical targets and denominator.

## Action and planning are separate checks

C4→C5 improves Red temporal Q, yet its same-history H3 action-response NSE **worsens0.652→0.769** and cosine0.665→0.631. H1 improves slightly. C6→C7 improves Red H1/H3 response fidelity. D6→D7 improves Red response cosine but worsens NSE at both horizons. D4/D5 audited candidate banks are missing; no responses were inferred from temporal transitions. [Full separate action table](action_supplement.csv).

Existing success does not uniformly track Q: D4→D5 Red success is2→12% despite worse Q. C4→C5 Red success rises40→58% despite worse H3 action-response NSE. These are descriptive outcome contexts, not paired task-level causal analyses.

## Professor-facing interpretation

With SIGReg fixed ON, residual prediction reduces raw visual endpoint MSE, target-variance-normalized error, and prediction/copy ratio in all four Default comparisons. On held-out Red, raw MSE also decreases in all four comparisons, but the D models have larger proportional reductions in their copy denominators, so their Q ratios worsen; target-variance normalization improves for D4→D5 and is inconclusive for D6→D7. The C comparisons improve both normalized temporal metrics on Red, although C4→C5 worsens H3 candidate-action response fidelity there. These fixed-seed joint-model comparisons support conditional predictive compatibility, not a universal residual benefit or proof that SIGReg causally makes residual prediction focus on meaningful actions.

## Deliverables

[Answers to the five interpretation questions](FINDINGS.md) · [Methods, numerical checks and limitations](METHODS.md) · [Provenance](provenance.json) · [Config audit](config_audit.json) · [Tests](test_metrics.py) · [Test result](test_results.txt).

[Aggregate model/condition metrics](aggregate.csv) · [All differences, ratios and cluster intervals](contrasts.csv) · [Per-trajectory sufficient errors](per_trajectory.csv) · [Paired per-trajectory comparison](paired_per_trajectory.csv) · [Reproduction checks](checks.json). Figures are available as [PNG](conditional_Q.png) and [PDF](conditional_Q.pdf).
