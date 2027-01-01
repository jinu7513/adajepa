# PushT inverse dynamics replication

[Decision memo and draft paragraph](DECISION_MEMO.md) · [Seed tables](RESULTS.md) · [Plan](PLAN.md) · [Frozen inventory](inventory.csv) · [Current dependencies](watch.csv) · [Checks](validation.json)

As of 2027-01-01 the Cross study is complete. All twelve original Cross epoch-5 checkpoints and 24 adaptive evaluation cells passed. Same has a complete discovery comparison. At freeze S4 seed 1 was training, S4 seed 2 and both S5 replications were reserved. The four missing rows in the earlier eligibility export are pending, with no failure recorded. The older failed bank attempt is distinct from those fits. The [December 28 recovery](../replication_20261227_2156/REFERENCE.md) and the verified replacement caches govern the primary panel.

## Provenance and methods

- The [starting revisions](revisions.txt) record the paper checkout, non-Git runtime folder and live training checkout, followed by the remote branch head. Blank Git metadata in the runtime folder has no revision meaning. [Local changes](changes.txt) records pre-existing paths. No training, deployment launch, reservation change or checkpoint write was needed. An initial helper import resolved to an older audit module. Its regenerated on.csv was restored and the complete pre-work tracked diff digest was verified before publication. The helper is now named inventory01.py.
- [Freeze](freeze.json) binds the protocol and inventory before scoring the new probe tests. Discovery scores and existing deployments were known. Audit inspection included historical deployment headers and a C4 seed 1 completion record. Replication planning contrasts are retrospective. All available seeds passed selection at epoch 5 with the same selection windows, 309,645 optimizer updates, batch 32 and identical initialization file. C7 seed 0 was configured for ten epochs. Its eligible epoch-5 snapshot is used throughout. A configured training horizon can affect optimization. The inventory lists the original configuration, realized five-epoch color counts, checkpoint and selector digests. Unlisted means outside the replication queue.
- Every cell uses SIGReg 0.01. Digits 4/6 use direct prediction and 5/7 residual prediction. Inverse weight is 0 for 4/5 and 0.1 for 6/7. The training code in train.py and models/observed_delta_inverse.py uses the spatially averaged difference between consecutive observed source-color visual features, a 384→128→10 ReLU network, and detached normalized controls for five steps. Cross uses six ordered unequal pairs of Default, Blue and Green. Same uses the three equal pairs. Single uses only Default. The held-out color is Red.
- [Split](split.csv) and [feature provenance](features.csv) use the original trace hashes and episode folds, pose reindexing without physics steps and the native three-frame predictor. Default and Red share history, actions and physical labels. New all-window features use CPU FP32. We validate archived features by replaying the first episode of each cache. All train and test labels are checked against the source episodes. The full-window seed-0 action scores reproduce the [historical controls](discovery.csv). Visual endpoint and displacement probes apply the observed fit unchanged to the corresponding prediction. No true actions, proprioception or trained inverse head enter the main probe. Predicted features already condition on actions. Their action decoding is a diagnostic.
- [Probe table](probes.csv) includes raw sums, counts, loss, penalty and observed/predicted errors. Contact spans 170 windows and free spans 100. Contact accuracy and Brier score use both classes. XY error is per coordinate in the 512-unit simulator frame. Orientation error is wrapped in degrees. A negative incremental R² means higher held-out SSE than agent-only. Both regressions use the same target and grouped folds with separately selected penalties. [Episode totals](episode_totals.csv.gz) allow paired reaggregation.
- [Response sums](response.csv) use only the 384 visual dimensions. [Start totals](response_by_start.csv), [source paths](bank_sources.csv) and [action hashes](starts.csv) keep each group of 32 controls intact. We use the exact 16 HSV colors in PLAN_V5, excluding the anchor colors from that mean. Cross C4/C5 seed 0 use the validated CPU replay, the other Cross cells use the pinned V5 or corrected replication caches. The December 27 gate with the original thresholds applies. Single-color D4/D5 discovery uses the same CPU replay with an independent check against each native historical H1 anchor. Missing secondary panel outputs await the existing queue. Native D controls without a panel use historical or newly extracted CPU endpoints.
- [Evaluation audit](deployment.csv) and [task outcomes](tasks.csv) use the original task IDs, physical target hash, image hashes for both start and goal, checkpoint/config identities and terminal logs. Evaluation seed 100, 50 tasks from 48 sources. Adaptive CEM uses horizon 25, 200 samples, top 30, ten optimization steps, five executed actions, and one last-layer predictor update per replanning step. No contours, drift, frozen controls or alternate tasks. [Pending commands](pending_deployment.csv) are for audit only. Existing reservations own their execution.
- [Estimates](metrics.csv) and [effects](contrasts.csv) include percentile intervals from 10,000 paired multinomial cluster draws with seed 1215. The main [subset](headline.csv) separates action recovery, physical prediction, response NSE, agent controls and success. The same source-episode draws are used for all fitted models, both evaluation colors, and the H1 bank with the same 15 source IDs. Deployment draws preserve all tasks per source. Degenerate draws are omitted and counted. Average nonlinear statistics across seeds after calculating them per draw. A two-seed mean requires both. Success is in percent, differences in percentage points. All changes are ON minus OFF except the figure, which flips RMSE to show improvement upwards in numerical value.

## Alternate-cache sensitivity

In a separate audit 23 of 98 arrays from 14 overlapping historical temporal caches exceeded the numerical bound used for H1 (absolute 0.002, relative 1e-7). The largest discrepancy was 0.003940. [Parity records](parity.csv) retain every nonmatch. These alternate arrays never replace the primary all-window features or the gated H1 inputs. Numerical backend variation is plausible given the earlier investigation, but this comparison cannot isolate a specific kernel. Holding the TRAIN fits fixed and changing validation features yielded maximum absolute differences of 0.000973 in observed action R² and 0.00286 world units in predicted contact RMSE. [Sensitivity data](sensitivity.csv) cover the available overlaps. They do not test retraining probes on alternate features.

## Reproduction on the research server

The revision-specific scripts depend on sibling research folders, the two-track model checkout and the original private arrays. Keep inventory.csv and freeze.json intact. The one-time inventory01.py refuses to replace them. From this folder, the following commands reproduce the analysis using original authorized inputs. Existing generated arrays are reused.

```bash
cpu=../replication_20261227_2156/cpu
bash extract.sh
bash runprobes.sh
T=$HOME/adajepa-visual-robustness/inverse0101
for id in D4_1 D4_2 D5_1 D5_2 D6_2; do
  if ! test -s "$T/bank_$id.json"; then
    "$cpu" "$PWD/d_bank.py" "${id%_*}" "${id#*_}"
  fi
done
"$cpu" "$PWD/single_panel.py"
"$cpu" "$PWD/deploy.py"
"$cpu" "$PWD/parity.py"
"$cpu" "$PWD/sensitivity.py"
bash refresh.sh
```

The detached inverse01_watch process runs publish.sh every two hours. follow.py reads the existing job markers and processes additional Same checkpoints only after selection. Updated deployment, panel and probe tables require the corresponding validated outputs. The initial memo and inventory remain dated snapshots. Monitor with the following commands.

```bash
tmux has-session -t '=inverse01_watch'
tail -n 20 "$HOME/adajepa-visual-robustness/inverse0101/publish.log"
cat watch.csv
```

## Practical limits

The December 27 jobs for S4/S5 own four separate training, selection and panel sequences. D4/D5/D6 also have secondary panel reservations for seeds 1 and 2. At first release 27 of the 32 fitted checkpoints have verified full panels, and 52 of 72 possible Default/Red evaluations are complete. Missing dependent outputs must stay blank until those reservations produce valid artifacts. The CPU and CUDA cache paths differ. In particular, no raw all-window array from the supplementary parity test was used to waive an H1 gate. For deployment, past config, target and log hashes allow local artifact auditing. They cannot prove the integrity of the historical GPU runtime. The data are specific to this PushT bank and control protocol.
