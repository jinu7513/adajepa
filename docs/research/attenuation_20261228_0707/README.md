# PushT action-response attenuation

[Decision memo](DECISION.md) · [Analysis plan](PLAN.md) · [Provenance](provenance.json) · [Checks](validation.json) · [Live deployment matrix](../four36_20261228_0651/STATUS.md)

## Reproduce on the research server

Use the original host and worktree. freeze.py records the original evidence cutoff and refuses to overwrite the plan. Leave it frozen on reruns. All calculations use the existing CPU wrapper. Run sequentially when resources are limited by reducing xargs parallelism in the two shell files.

```bash
cd ~/adajepa-paper-b/docs/research/attenuation_20261228_0707
cpu=../replication_20261227_2156/cpu
"$cpu" "$PWD/metrics.py"
"$cpu" "$PWD/costs28.py"
bash encode.sh
"$cpu" "$PWD/audit28.py"
bash probe.sh
for f in aggregate28 paired28 baseline28 plots28 refresh check28; do "$cpu" "$PWD/$f.py"; done
```

To read the live results without writing to the study, queue or deployment directories, run the following from this directory. This creates an independent report in a new temporary directory. The existing v2 watcher continues to operate independently.

```bash
dest=$(mktemp -d)
../replication_20261227_2156/cpu "$PWD/refresh.py" "$dest"
cat "$dest/deployment_validation.json"
```

## Estimands

- Input order in the V5 CPU FP32 cache is condition × observed/predicted × 32 candidates × 394 coordinates. The visual slice has width 384. We keep ten learned proprioceptive coordinates separate. The action order and state, contact, image, model and goal references are checked against H1. All reductions use float64. Temporal costs are outside this terminal analysis.
- metrics_by_seed.csv contains sums over 480 candidates, unnormalized means, TRAIN squared radius B, pooled ratios and averages of per-start ratios. energy_starts.csv preserves individual terms. Default tracking is undefined. In tracking_terms.csv a negative gap versus removal favors the full prediction. The removal control keeps the Default prediction fixed. A zero predicted color difference instead has tracking NSE 1. Wins are counted within each seed over starts.
- geometry.csv and geometry_starts.csv use observed and predicted responses separately. Each scalar is constrained nonnegative. Oracle minimizes residual within start. Held-out fits pool the other 14 starts. Residual is unexplained energy divided by shifted energy. Distance rank uses average ranks across 496 unordered candidate pairs per start. The interval resamples starts with fixed cross-fitted predictions. Repeated pairs do not define independent trials.
- contact_totals.csv gives pooled sums and counts. Any measured agent–block contact in the five controls labels contact. Center all keeps the full-bank action mean. Center within redefines responses around the candidate mean in each subgroup, retaining groups with at least two candidates. Each group has 15 parents. We pool over retained candidates, so starts with more subgroup members have more weight.
- TRAIN images use recorded states, direct pose assignment and shape reindexing before native rendering. Replaying a saved post-reset state through another simulator reset advanced physics. A first static-render attempt cached outdated shapes. The affected attempt was excluded. The final run checks state, visible agent centroid, block RGB, motion and frozen Default/Red endpoint parity. Raw media, individual states, old attempts and per-candidate scores stay under the private server cache at ~/adajepa-visual-robustness/attenuation_0707.
- Visual-only ridge uses 144 contact-enriched windows from 48 separate TRAIN episodes, six episode folds, training-fold centering and a ridge multiplier times mean kernel diagonal from 0.001 through 10. Select by validation squared error. Direction is fitted as cos and sin and scored in wrapped radians. Pixel errors are per coordinate. R² pools held-out H1 episodes and is omitted for angular scores or variance below 1 px². Free-motion MAE is the preferred score. Modes transfer, within and scaled use a frozen Default decoder, a same-color decoder or a TRAIN-derived inverse scalar on visual differences. The latter is undefined when the fitted nonnegative scale is zero and can be unstable near zero. No scalar is applied to absolute pose. The predicted feature uses the same observed start. The privileged block_extra model adds a visual ridge on residuals to a physical agent-displacement ridge. This diagnostic uses the true agent displacement even when the visual feature is predicted.
- costs.csv compares native visual MSE plus learned proprio MSE, visual alone, proprio alone and two oracle simulations. The shifted response RMS divided by Default response RMS sets the scale. Only Default visual response or both Default response and mean-to-goal displacement are scaled. Default proprio costs remain fixed. A common additive constant is immaterial. Native regret uses the observed shifted score range. Block regret uses squared position distance / 400 plus squared wrapped angle / (π/9)², relative to the best available candidate. Ties use mean regret. No adaptive proposal trajectories are reconstructed.
- intervals.csv, contact_summary.csv, probe_summary.csv, paired_diagnostics.csv and cost_summary.csv use one shared set of 10,000 H1 parent draws, NumPy seed 1215. Seed mean and sample SD condition on the three trained models. Percentile intervals are pointwise and conditional on the readouts. Ratios pool before division in each draw. For deployment the original 48-parent, 50-task bootstrap is reused, keeping seed 0, replication and pooled contrasts distinct. Missing comparisons are absent until complete. deployment_validation.json lists every pending ID. No H1 task is paired with a deployment task.
- Figure 1 uses intervals.csv. Figure 2 uses intervals.csv and probe_summary.csv. Figure 3 uses deployment_join.csv. Vector PDFs accompany the PNGs.
