# Five-step fresh-predictor evaluation: implementation and reservation

Implemented and registered on December6,2026 (America/New_York). **The scientific evaluation is queued, not complete.** [Pre-analysis protocol](PROTOCOL.md), [audit evidence](execution_audit.json), [runner](../../../scripts/fresh_open_loop_5step.py), [tests](../../../tests/test_fresh_open_loop_5step.py).

## What will run

|Item|Frozen scope|
|---|---|
|Encoder|S7/C7 original joint seed0, epoch5, frozen|
|Predictor|Fresh Direct/Residual, initialization0/1/2|
|Checkpoint|N8192, exactly10000 updates;12 predictors|
|Appearance|Default/Red;24 evaluation cells|
|Starts and candidates|15 held-out histories ×32 TRAIN-action sequences|
|Time|History3;5 model steps, corresponding to5/10/15/20/25 simulator controls|
|Autoregression|Predicted visual384 and common proprio10; no future observations/proprio supplied|
|Adaptation/training|None|
|Metrics|Visual raw MSE, persistent-initial-copy-normalized Q, centered action-response cosine/NSE, amplitude/RMS/variance, cumulative Q/MSE; proprio embedding error separately|
|Uncertainty|2000 source-trajectory cluster bootstrap draws, fixed seed20261206; paired Red−Default and S7−C7 contrasts within predictor mode/initialization|

The first evaluation is a full-input compatibility test. It does not establish visual-only information sufficiency. Predictor initialization repeats are not independent encoder-training seeds. History3 differs from the original fresh deployment's single-frame initialization; model identities match deployment, cohorts and initialization context do not.

## Source provenance and new action bank

Existing H1/H3 banks contain final endpoints only. They cannot be combined into this five-step trajectory. The new immutable manifest preserves the15 audited H3 source histories and selects32 contiguous25-control windows/start uniformly, with replacement, from48 archived TRAIN replay trajectories. It records source trajectory, replay offset, original dataset offset and duplicates. No Red outcome, future goal or model score selects candidates.

The archived validation trace starts from a recorded dataset state, not necessarily original episode time0. We reproduce the exact archived H3 reset seed/state and **every action from that trace origin to the chosen start**. This distinction is explicit in the manifest; we do not claim replay from the original dataset episode origin. Resetting the current7D pose alone would lose contact/velocity state and is not used.

CPU verification reproduced all15 histories, history states and full simulator start states exactly against the archived bank. The first start's32 branches were generated through25 controls and its first branch repeated exactly in every saved state/image. Default/Red are renderings of the same physical branch; the renderer asserts unchanged full physical state when recoloring. All25 control states/contact flags and all five boundary images are saved.

First-start generation took12.947seconds, including exact replay verification and compressed storage; linear15-start projection194.2seconds is a simulation estimate, not GPU queue ETA. The first start includes35 contact and765 noncontact control steps. These counts are technical coverage, not a scientific finding. The remaining14 starts are generated inside the bounded job.

## Validation completed

- Six tests pass: perfect/copy baselines; common offset versus centered response; amplitude scaling; degenerate/nonfinite handling; energy-pooled normalization; action/proprio autoregression; and an integrated summary/paired-cluster/figure test (some cases are combined in one test).
- Actual S7 checkpoint and common frozen action/proprio modules, with untrained fresh initialization: native versus cached autoregression agrees at all five outputs for Direct/Residual and Default/Red, maximum absolute difference0. Weights remain unchanged. These are implementation checks, not trained-predictor performance.
- At execution, parity is repeated with every trained predictor and both colors; component/checkpoint/source hashes are checked before and after. A wrong checkpoint, missing completion marker, hash change, numerical failure or parity failure stops the job and preserves partial evidence.
- TRAIN/VAL provenance, action indexing and complete-prefix reconstruction are frozen. No existing training, fresh cache, deployment or queue manifest was changed.

A full32-candidate ×5-step CPU encoding/inference/storage smoke also passed using the actual S7 encoder/common interface:14.269seconds for Default, both fresh random-initialized parameterizations, all outputs finite. Together with the12.947-second replay stage this checks the complete first-start data path. It is neither a GPU timing result nor trained-predictor evidence.

## Queue and budget

Job ID: `fresh_s7_c7_open_loop_5step_20261206`.

It is a separate exclusive job, family `fresh`, priority12000, with dependency `matched_fresh_s7_c7_data_efficiency_20261206`. The existing fresh study remains priority10000, and the separate visual-oracle pilot remains priority11000. Existing10 queue manifests are byte-for-byte unchanged. Resident workers discover new `*_jobs.json` manifests without restart.

The dependency is deliberately conservative: **the whole fresh job, including36 fits and24 OFF deployment cells, must complete**. Having some or even all12 required checkpoints alone does not release this job. If that dependency fails or stops at its16-hour cap, this job stays pending; it does not restart training or bypass failure.

This evaluator has its own maximum **4 exclusive GPU-hours and10GiB output storage**, independent of the original16-hour/40GiB fresh budget. A supervisor enforces the ceiling, terminates only its own process group, preserves partial files and prevents automatic retries. GPU admission checks the queue parent PID and assigned device. A complete32-candidate five-step encoding/inference benchmark runs at admitted startup; an over-budget projection stops execution before the full feature sweep. Four hours is a ceiling, not a prediction of runtime or completion time.

The bank includes no goal targets or planning success evaluation. Native CEM deployment stays in the existing fresh job. No teacher-forced local-error control, equivariance transform, task-subspace intervention or extra predictor training was added.

## Outputs and interpretation

Private artifacts live under:

`/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16/fresh_open_loop_5step_20261206`

The job saves physical bank/images, actual feature caches, all predicted trajectories, `per_candidate.csv.gz`, `per_start.csv`, `summaries.json`, paired bootstrap intervals, `curves.png`/`curves.pdf`, provenance/component hashes and technical gates. The completion marker is written only after all24 cells, five horizons, aggregation and validation succeed. Missing cells are not zero performance.

Copy error uses the last actual observation at the initial time at every future horizon. Response centering occurs within each start/horizon/color across candidates; it is not centering across unrelated states. Raw numerator/denominator energies and valid counts remain available. Zero-energy ratios/cosines are undefined, not silently regularized. Bootstrap resamples whole source trajectories, preserving the shared actions/horizons/colors; ratios are recomputed from summed energies. Proprio errors are in the common learned10D embedding, not pixels or raw velocity units.

Scientific conclusions await actual fixed-checkpoint results. Increasing error over time is descriptive accumulation; without the separate teacher-forced control, it does not identify feedback amplification as the cause. Neither low normalized latent error nor high response cosine by itself establishes physical accuracy or closed-loop success.
