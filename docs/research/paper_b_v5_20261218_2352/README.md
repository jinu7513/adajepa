# AdaJEPA Paper B v5 · First release

[Decision memo](DECISION_MEMO.md) · [Registration](PLAN_V5.md) · [Evidence status](status.csv) · [Budget](budget.csv) · [Queue](queue_diff.json)

The brief used c7ead0a as its cutoff. Work began on 21e53aa without resetting the research checkout. SG18 observations already discussed are retrospective. [freeze.json](freeze.json) pins the actual registration time, cohort, H1 bank IDs and colors. [inventory.csv](inventory.csv) records the read-only audit. ZIP metadata tokens are hints, never proof of a resumable optimizer. Epoch files were hard-linked within the same filesystem. v4 sidecar archives remain in place. The 57-cell allocation is unchanged. No additional SG or planner job was admitted. C0 keeps its original monitor.

## Reproduction

Use Linux, the original private server assets and ~/.venvs/adajepa/bin/python (Python 3.10). The cpu wrapper sets CPU-only operation, low priority and single-thread math. Directories are in env5.py. Run only once per worker, after checking tmux. Use existing freeze.json. register.py refuses to overwrite it.

```bash
cd ~/adajepa-paper-b/docs/research/paper_b_v5_20261218_2352
tmux list-sessions
cat ~/adajepa-visual-robustness/sg18/queue.json
bash ../priority_20261217/monitor.sh
./cpu decision.py && ./cpu validate5.py && ./cpu sham.py
./cpu curves.py
./cpu render.py
for lane in 0 1 2; do ./cpu panel.py "$lane"; done
./cpu physical_color.py && ./cpu physical5.py
./cpu five.py && ./cpu horizon.py
./cpu gradients.py source
./cpu full_adam.py
./cpu prepare.py && ./cpu allocation.py
bash refresh.sh
```

Large arrays and logs are private under ~/adajepa-visual-robustness/v5_2352. [artifacts.csv](artifacts.csv) gives data hashes. Existing SG18, overnight and reviewer jobs own the authoritative deployment and temporal reports. The first v5 gradient process inherited the home output prefix from v4. report.py imports those results into the versioned cache. Subsequent gradient launches use the versioned directory directly. The fit5 entry point requires an admitted job. proposals.csv records Hydra configuration checks only. No training smoke test is claimed.

## Analysis

- [H1](decision_paired.csv) gives equal means across three runs. decision_summary.csv uses pooled within-run ratios, 10,000 shared RNG 1215 paired draws and 15 start deletions. Largest contribution is the largest absolute start numerator divided by total absolute numerator. For the equal-run table it uses the across-run mean numerator. IDs are zero-based. The 32 actions are nested. Uncertainty is conditional on the fitted checkpoints.
- decision_candidates.csv stores unscaled DD, RD, DR, RR visual terms. fixed scores include Red proprioception. D and R use their own proprioceptive costs. cost_decomposition.csv uses terms 0 common, 1 response, 2 interaction and 3 nonvisual. Off-diagonal entries include the factor two. Native terminal MSE is on 384 visual and 10 learned proprioceptive coordinates with unit weights and no action penalty. Production staged CEM orders ascending, selects 30 of 200 and later aggregates time with base 2. Offline H1 and H5 terminal scores do not simulate that planning loop. H5 has its own bank. sham.json checks H1 elite identities only.
- Physical probes use TRAIN Default grouped five-fold ridge selection with fold-specific scaling. Pose uses absolute endpoint features. Displacement, rotation diagnostics and ten action coordinates use matched references. Nested contact regression uses privileged actual agent displacement. A negative partial R² means higher SSE after adding features. No learned projection was used. H1 Violet is separate from temporal validation. Pairwise color variance is not the three-color TRAIN fraction.
- Balanced gradients use four windows and shared predictor masks. Rates are signed per unit learning rate in half-squared loss units. Multiply by 2/394 for production MSE. The 1e-12 floor is flagged below 1e-10. adam_virtual.csv isolates the encoder optimizer. adam_full.csv, when available, uses independent model and four-optimizer clones on CPU, with fixed rates and no clipping or scheduler in the native loop. No GPU precision equivalence is assumed. The cached sampler comparison uses the first training batch, separately from balanced nine-pair losses.
- SG deployment uses the [existing verifier](../sg_deployment_20261218/README.md). Success intervals preserve the original 48 episode clusters. Specificity here is Red minus Default. The earlier SG18 gap uses the reverse sign. Half-count logits use the 50-task equivalent rate. Primary C0 remains governed by the original v3 implementation. [C3 cost scaling](../paper_b_v4_20261216_0332/cost_intervals.csv) changed Red H1 physical regret by −0.019 [−0.137, 0.083]. Preserve this null and its failed gate.
- Plots use log axes only for positive energy and cost-change ratios. No fitted run was excluded. Panel rows appear only after all 15 starts for a run pass both reference checks. Color descriptors use D65 CIELAB distance and relative luminance. Colors and fitted runs are fixed, not sampled populations.

![Decision diagnostics](decisions.png)
![Probe trajectories](trajectory.png)
![Deployment](deployment.png)

## Live continuation

A single v5_follow session refreshes validated public outputs every two hours. It consumes the existing replication reports and does not launch another C0 monitor. See ~/adajepa-visual-robustness/v5_2352/follow.log. The primary panel estimate is published only when all required paired starts and training seeds exist. The same-start means and response substitutions are offline hybrids. The broad GPU request remains subject to the allocation in queue_diff.json. Active pilot workers retain their original definitions.

The H1 timing comparison is conditional on the observed early divergence. Forks require partial-batch resume parity for optimizer counters, RNG, data position, scheduler if any and precision state. No fork is permitted from a weights-only archive. Proposed secondary controls use identical ON/SG low-output initialization, followed by 0.25 and 0.5 intermediate skip derivatives only after replication. The environment budget is a proxy for three models pending a validated matched physics bank.

For the balanced source batch, the full optimizer clone and encoder-only check agree within 1e-5 on both finite variance changes. adam_full.csv reports individual branch changes and marks snapshots incomplete until all three batch conditions have run. The release does not pool these with the GPU trajectories.

## December 27 release

All three D7/S7/C7 seeds passed both reference checks at every start. The aggregation previously aborted on the first ancillary discrepancy. The same tolerance now gates each entire model and seed independently. See [audit](panel_audit.csv), [paired results](color_paired.csv), [panel figure](panel.png) and [updated memo](DECISION_MEMO.md). Run ./cpu complete_panel.py to fill the late S7-SG and C6 seed 2 caches before a subsequent refresh. Historical status in queue_diff.json describes the original reservation audit.
