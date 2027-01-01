# PushT · black contours and real-time color changes

[Current results](STATUS.md) · [Prespecified comparisons](PLAN.md) · [Job ledger](jobs.csv) · [Registration](registration.json)

## Matched contour test

|Condition|Usual RGB|Black stroke|
|---|---|---|
|Bright Cyan|![cyan](../bright_rgb_20270101/cyan_00_start.png)|![black cyan](rim12_obs_0.png)|
|Bright Orange|![orange](../bright_rgb_20270101/orange_00_start.png)|![black orange](rim8_obs_0.png)|

Only the two polygons' existing stroke paint changes. The internal seam also becomes black. No extra thickness, mask dilation, change to the interior paint, dynamics or objective. The intervention is applied consistently to current observations, replay and goal. A black outline adds a novel visual feature. Recovery would support cue sensitivity and would leave the role of brightness versus other feature changes open.

## Within-episode drift

Following the [CAO Catch theme](https://cao-ws.github.io/), monitor fresh feedback error before adaptation. The goal RGB stays Dark Cyan throughout. First feedback includes observations through simulator step 25. Change starts at 26. The model sees every fifth frame and first receives changed feedback at replan 2. An alarm at that point has zero additional interval delay. The model gets no schedule or detector signal. The fixed goal means that drift also creates a mismatch with the goal image.

Matched simulator smoke replay with identical controls across rows. These are diagnostic renders, independent of closed-loop success.

|Schedule|25|50|75|
|---|---|---|---|
|Jump|![25](jump_25.png)|![50](jump_50.png)|![75](jump_75.png)|
|Ramp|![25](ramp_25.png)|![50](ramp_50.png)|![75](ramp_75.png)|

## Reading the results

- Each condition runs the original 50 tasks from 48 sources using eval seed 100. Static baselines come from the [validated four-color matrix](../four36_20261228_0651/). Rows appear after complete verification. Unfinished cells have no success estimates.
- In effects.csv, delta is intervention minus matched static success in percentage points. The rim12-rim8 row is the difference of these changes. Delta_exposed includes only tasks still active after the first interval. Repeated tasks from each source share a bootstrap draw across arms and seeds. Replication averages seeds 1 and 2. Seed 0 is separate.
- In catch.csv, eligible means exposed without an earlier alarm. Hit, immediate and miss use that denominator. Pre and static_false use all tasks. Delay is conditional on a hit, in replanning intervals. Thresholds are calibrated from independent source episodes within each static run. Uncertainty is conditional on thresholds and checkpoints. The static arm and dynamic arms can have different durations. Longer episodes have more opportunities for an alarm. This is an exploratory monitor, with no claim about advance prediction of failure.
- In offline.csv, black minus baseline is reported with 95% intervals over 15 paired starts. Each start has 32 actions. Energy uses action-centered squared visual responses. In starts.csv D and G are observed and predicted Default energy sums. R, P, L are observed energy, predicted energy, and squared response error. Ratios use sums across starts. Report R/D, P/G and L/R. Black uses the unchanged Default reference. All original renders agree bytewise with the frozen panel before changing the stroke.
- The renderer patch is process-local. The first worker rollout constructs static targets. Subsequent cumulative rollouts replay the deterministic paint clock from zero. test.py checks 50 matched endpoints per schedule and one 75-step trajectory, including prefix replay. run01.py validates configuration, physical state, image hashes, feedback traces, threshold-independent first-interval parity and actual color presence before marking jobs complete. Previously started cells are never automatically rerun.

## Server commands

The initial registration was created once by preflight.sh. Existing workers use the original GPU locks. No edits to native planning or training code.

```bash
cd ~/adajepa-paper-b/docs/research/boundary_20270101
../replication_20261227_2156/cpu "$PWD/audit01.py"
../replication_20261227_2156/cpu "$PWD/summary01.py"
tmux ls | grep boundary01
tail -n 3 ~/adajepa-visual-robustness/boundary01/eval{1,2}.log
```

offline.sh recomputes the CPU bank and readouts. launch.sh starts the two detached evaluation workers for unstarted cells. watch.sh publishes verified summaries at two-hour intervals.

## Initial finding · offline only

Replication seeds 1 and 2 show a strong response to black outlines on Bright Cyan. The observed response energy relative to Default increases by 0.411 [0.347, 0.472] for S7 and 0.353 [0.308, 0.397] for C7. Bright Orange changes by −0.067 and +0.015 respectively. The outline leaves a large residual deficit for Cyan.

The model also predicts larger changes. See [scale and alignment](scale.csv). C7 response cosine falls from 0.468 to 0.289 while its predicted/actual RMS ratio rises from 0.756 to 1.237. S7 has inconclusive changes in both metrics. Squared prediction error divided by unchanged Default energy increases for both. Higher observed energy alone cannot establish accurate action prediction or improved control. The six original checkpoint baselines reproduce the previous energy and NSE results. scale01.py checks these against the archived tables.

The [jump](jump_check.json) and [ramp](ramp_check.json) subprocess tests verify paint in the actual vector environment. Each schedule reproduces the same 75-step physical state trace under fixed controls. See worker_test.py. In live closed-loop runs actions may diverge after drift.
