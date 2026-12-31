# Paper B · PushT priority update, 31 December 2026

[Execution ledger and success table](STATUS.md) · [Decision memo](DECISION_MEMO.md) · [Meeting summary](MEETING.md) · [Checks](checks.json)

## P0 · Four-color control

The [December 28 plan](../four36_20261228_0651/PLAN.md) recorded the potential decline at 12 relative to 4 and 8 after seeing offline evidence and before valid four-color deployments. IDs 0, 4, 8, 12 were fixed before offline analysis. HSV Value changes are hue-specific, with no claim about isolated luminance. Use the [renderer audit](../four36_20261228_0651/renderer_audit.md) and [registered matrix](../four36_20261228_0651/manifest.json).

All eight pilot failures were the same prelaunch assertion. The scheduler pinned a growing runs.csv. New analysis rows changed its hash. No planner process, per-task output or partial success existed for those attempts. The other 28 cells had no attempts. [Audit](repair_audit.csv) and [smoke tests](repair.json) retain the original classification. repair.py uses the exact registered table from f35b287, verifies its hash, compares the 64 relevant rows to live data, and checks all other pins unchanged. Failed records move to prelaunch_failure.json on acquisition. No change to tolerances, checkpoints or planner. Both devices reproduced four archived S7 Red first-replan values exactly.

GPU 1 and 2 own separate device locks and an exclusive cell lock. Recovery runs only during the GPU 0 S7-late fit. Completed or previously started evaluations are skipped. Failures after launch stop the affected worker and require review. The original worker skips done cells. Per-cell validation compares the epoch-5 hash, complete Hydra config, physical segments, all initial and goal RGB hashes, finite aligned replan logs and terminal outcomes. Evaluation seed 100, original adaptive CEM, 50 tasks from 48 episodes.

- [Individual tasks](deployment_outcomes.csv), [cells](deployment_cells.csv), [rates](deployment_summary.csv), [paired effects](deployment_contrasts.csv), [discordance](deployment_discordance.csv) and [coverage](deployment_reconciliation.csv). O = 8 − 0, C = 12 − 4, I = C − O in percentage points. Only complete pairs enter contrasts.
- [Deployment and offline join](deployment_join.csv) uses matching checkpoint and color. rho and rho_hat divide observed and predicted energy by their own Default values. Response NSE = L_sum/R_sum. Tracking NSE = E0_sum/A0_sum. [Block errors](offline_block.csv) are separate offline readouts. The joined errors use contact windows and Default-trained probes. The planner records combined state distance, with no isolated terminal block error. Avoid matching offline starts to control tasks.

## P1 and P2 · Fixed probes and held-out response

![Matched trajectory](trajectory.png)

[Trajectory](trajectory.csv), [missing](unavailable.csv), [interactions](interaction.csv), [final effects by seed](final_effects.csv), [start sums](h1_raw.csv), [restart checks](resume.csv), [deployment changes in pp](control_minus_on.csv). Step 61929 is epoch 1. Points are actual checkpoints only. Seed 0 ON uses the matched reference prefix and the original final training run where retained. See [branch code](../replication_20261227_2156/delayed.py). Initialization, visual history and target including augmentation and color, actions, proprioception, RNG and probe fingerprints match at 0/100/300. Prefix and resumed control agree before 300/301 and after 301/302 on model, auxiliary, optimizer groups including learning rates, counters, RNG and available input signatures. The branch matches before 300, first altered update 301. [Skip test](../replication_20261227_2156/skip_test.json) checks forward, predictor and auxiliary gradients. This tests restart and switch fidelity. Post-switch weights diverge by design.

CPU FP32 remeasurement uses eight fixed TRAIN parents, three frames, three training appearances and eight action branches per parent. F = app/(app+state). Transition and action are mean squared latent norms. Small differences from historical online instrumentation can arise from precision. On 15 independent evaluation episodes × 32 actions, D and R are sums of squared centered visual responses. offset is the sum for Red minus Default centered responses. offset_raw divides by 480, offset_scaled additionally divides by this small palette's total. Response NSE divides loss by corresponding energy. Tracking divides tracking_loss by offset. Use factorial.csv for the separate original TRAIN-radius metric.

![Observed versus predicted block readouts](health.png)

[Health](health.csv), [paired predicted minus observed RMSE](compatibility.csv), [episode errors](probe_errors.csv), [entropy effective rank of covariance](rank.csv). Ridge uses 48 contact-enriched TRAIN episodes with three five-step windows each, six grouped folds and trace-scaled regularization. Default transfer is primary, Red within-color secondary. No refit on predicted endpoints. Position and circular angle use endpoints, displacement, action and any-contact use endpoint minus current. Errors are per-coordinate simulator units, wrapped radians and action units respectively. R² uses 1 − SSE/SST, omitted for contact, angle or variance ≤1 physical unit² or ≤1e−6 action units². Contact AUC uses both classes, group accuracy uses threshold 0.5. These scores depend on sampling and probe class.

## P3 through P5

[Projection](projections.csv), [virtual Adam](virtual_updates.csv), [ON minus SG](virtual_difference.csv), [availability](gradient_inventory.csv), [independence audit](independent.json). Both pairings use the same parameters and optimizer state for each row group. Initialization and pre-switch shared prefixes are represented once. The first four examples enumerate all same and all unequal pairs. Native pairing uses 32 examples from the same diagnostic batch. These are dependent checks. Positive dot/variance predicts first-order reduction under gradient descent. Cosine and ratios are omitted near zero. Adam restores the actual four optimizer states with identical randomness. Probe parents are disjoint from update episodes. The local block decoder fits 32 TRAIN parents and scores 16 others, fixed across updates. This single-batch diagnostic has no population interval. It cannot identify the full training mechanism.

[Adaptation audit](adaptation.csv), [tasks](adaptation_tasks.csv), [summary](adaptation_summary.csv). Reuses 18 matched ON/OFF comparisons, including actual update counts and configuration hashes. [Factorial](factorial.csv) and [residual differences](residual.csv) use [start sums](../replication_20261227_2156/starts.csv) plus [verified D6](extra_starts.csv). A and E divide summed centered appearance energy and squared tracking error by 480 times TRAIN radius squared. Tracking = E/A, retention = R/D. Panel16 averages 16 ratios with equal weights. Missing cells are excluded from comparisons. The [existing queue](queue.csv) retains the S4/S5 block-2 gate and sweep work.

Intervals are conditional percentile intervals from 10,000 paired original-episode cluster draws (seed 1215), with fixed probes and checkpoints. They do not include training uncertainty. Read individual training seeds and sample SD separately. Seed 0 is discovery, seeds 1 and 2 are replication where present. Secondary and exploratory comparisons are unadjusted.

## Server reproduction

Run from this directory with the original private checkpoints and replay banks. The initial audit in repair.py is state-specific. Do not replay it over existing outcomes. launch.sh only resumes untouched cells during the authorized fit after device parity. The two-hour watcher updates this directory and verifies the remote commit.

```bash
cpu=../replication_20261227_2156/cpu
"$cpu" "$PWD/off31.py"
bash compute.sh && bash gradients.sh
for script in independent health31 analyze ../attenuation_20261228_0707/refresh collect seedstats status31
do
  "$cpu" "$PWD/$script.py" "$PWD"
done
tmux ls
tail -n 5 ~/adajepa-visual-robustness/priority31/{eval1,eval2,watch}.log
tail -c 300 ~/adajepa-visual-robustness/rep27/jobs/S7-late_0_fit/log
```
