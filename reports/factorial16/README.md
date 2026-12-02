# AdaJEPA PushT 16-condition factorial study

The user revised the active budget on 2026-11-24 to five epochs per condition,
followed by deployment and probes using the epoch-five checkpoint. The original
ten-epoch manifest remains as provenance. `execution_protocol.json` records the
active budget and overrides new launches. Epochs 3 and 5 are retained. Existing
C0 and C7 processes are supervised to stop after a complete epoch-five checkpoint,
then resume the deployment pipeline on GPU0 and GPU2. The established collapse
eligibility gates remain active and any rejected checkpoint is recorded.

The five-epoch revision passed 26 focused tests, including production Hydra
composition of the effective five-epoch command and rejection of an inconsistent
deployment epoch. An isolated tmux integration check supplied a completed
epoch-five checkpoint and verified replacement of a dummy worker by the correct
GPU worker command. The supervisor waits for the former process tree to exit.
The actual C0/C7 epoch-five transitions remain pending until training reaches
that boundary.

## Additional GD deployment on 2026-11-26

GPU1 runs the additional GD deployment queue after completion of both direct
three-horizon training runs. It evaluates each eligible selected checkpoint in
default and red with the same 50 tasks, evaluation seed 100, per-episode planner
seed policy, online predictor updates, objective, horizon 25, five executed action
chunks per replan, and maximum 20 replans as the current CEM study.

GD uses Adam with action learning rate 0.1 and 100 action optimization steps.
CEM uses 200 sampled candidates, top 30, and 10 optimization rounds. Compute
cost differs between the planners. The previous historical GD benchmark used
30 replans. The additional queue uses 20 to align the current control budget.

The worker waits for newly selected checkpoints and retries a failed deployment
once. The existing selection gates also apply to this queue. Outputs are under
each condition's `eval_gd/default` and `eval_gd/redBlock`. GD feedback errors
before and after updates, paired GD/CEM task outcomes, and descriptive success
differences are written to `gd_comparison.json`, `gd_paired_outcomes.csv`, and
`gd_comparison.md` in the factorial output root.

Run with `bash scripts/run_factorial16_gd.sh`. The tmux session is
`adajepa_factorial16_gd` and its queue log is `gd_worker.log`.

After a 30-sample, one-second GPU1 utilization check averaged 10.7% with
910 MiB allocated, a parallel red-only GD worker was started on GPU1 at the
user's request. It uses the same per-condition/per-environment execution lock
and completion checks as the original worker. A sequential worker encountering
an active red evaluation waits for that lock and then skips the completed cell.
The helper records GPU1 utilization, memory and power every 15 seconds in
`gpu1_gd_utilization.csv`. Its session is `adajepa_factorial16_gd_red` and
its log is `gd_red_worker.log`.

## Conditional C7 corruption follow-up

C7 exceeded the user's >75% threshold in both CEM environments with 45/50
default successes and 42/50 red successes. The follow-up queue evaluates the
same checkpoint on default block renders with Gaussian blur sigma 2.0,
`snp1`, and `snp5`, 50 tasks each. It waits for both current C0 GD cells
to complete and for GPU1 memory use below 4 GB before starting.

The existing SNP implementation draws salt and pepper coordinates independently,
with replacement, using density 0.01 or 0.05 for each. These labels therefore
do not describe the exact total altered-pixel fraction. Initial, goal, and
online feedback observations are corrupted, with physical dynamics, actions,
and proprioception preserved. Feedback noise changes with each call and uses
an explicit seed 20261126 for reproducibility. This seed option is opt-in.

The CEM horizon, task seeds, replan budget, and predictor-only adaptation follow
the primary study. No additional training is performed. Results and feedback
diagnostics are written to C7's `corruption_results.json`,
`corruption_results.csv`, and `corruption_report.md`. Session
`adajepa_c7_ood` writes queue logs to `c7_ood_worker.log`.

The follow-up audit on 2026-11-26 passed 31 focused tests and real-GPU reduced
deployments for blur, snp1, and snp5. Each reduced deployment used two tasks,
two replans, four CEM candidates and one CEM optimization round. Online
adaptation and feedback error recording completed with finite values.
Initial and goal physical states matched across all three corruptions.
Audit outputs are under `/tmp/c7-corruption-audit-nd4m9h_h` and have no
primary-study completion markers. Full corruption evaluations remain queued.

Status on 2026-11-23: implementation and smoke checks completed; 0/16 full training runs and 0/32 adaptive MPC evaluation cells completed. The queue is running in `tmux` session `adajepa_factorial16_queue`, waiting for the two earlier direct-3 training jobs, which in turn wait for free GPUs. No success rates have been measured in this study.

## Architecture and sampling audit

- Released initialization: `/home/jinwoo/adajepa-experiments/checkpoints/pusht_visual_shift/checkpoints/model_latest.pth`, SHA256 in the immutable manifest. The checkpoint reports epoch 3, but its modules initialize all 16 new runs; its epoch count is not inherited.
- `models.encoder.resnet.SmallResNetGeM` produces one 384D visual token per frame. `models.vit.ViTPredictor` is a six-block, 16-head causal transformer. With `concat_dim=1`, each input token is 384 visual + 10 proprio + 10 action features = 404 dimensions. The predictor has no separate visual output head. `models.visual_world_model.VWorldModel.predict()` adds the identity skip to the visual and proprio channels in residual conditions; action channels stay direct. The shared method is used in offline training, online JEPA loss, and autoregressive MPC rollout.
- `num_hist=3`, `num_pred=1`, `frameskip=5`. `TrajSlicerDataset` draws four observation times per physical window and concatenates five normalized 2D low-level controls into each 10D action token. Offline teacher forcing uses source frames 0,1,2 and target frames 1,2,3. The inverse target for observed frame transition `t -> t+1` is action token `t` (five low-level controls).
- Train and validation are separate directories under `data_full/pusht_noise`, and their state/action/length hashes are in `manifest.json`. The train loader contains 1,981,721 stride-one physical windows, or 61,929 optimizer batches per full epoch at batch 32. A 10-epoch condition therefore costs 619,290 optimizer steps; all 16 would cost 9,908,640 steps. This is a large compute obligation, not a completed experiment.
- `D*` conditions use default-color source and target. `C*` conditions choose different source/target colors from default, blue, green with a deterministic per-epoch window hash. Red is absent from both training and model-selection validation. The inverse branch always uses two source-color observed images. SIGReg uses one observed source state per distinct physical state in a batch.
- Training updates encoder, predictor, and action embedder from the same released modules. The inverse decoder, when enabled, is newly initialized under the fixed seed and saved in checkpoints. Its loss is half mean squared error on normalized 10D action chunks. SIGReg uses random unit projections and the Epps-Pulley characteristic-function objective from the [official LeJEPA implementation](https://github.com/rbalestr-lab/lejepa/blob/main/lejepa/univariate/epps_pulley.py); it is computed in float32 on observed visual encoder outputs. The forward target remains detached in all cells.
- Provisional auxiliary weights are `lambda_inv=0.1` and `lambda_sig=0.01`. They have **not** yet been selected by a validation-only sweep. Do not interpret full-run contrasts as tuned effects until a declared pilot validates these weights. No SVReg, slowness, gate, GRU, or flow predictor is active.
- Checkpoints at epochs 3, 5, 10 include model modules, optimizer states, RNG state and the current epoch. `model_latest.pth` is refreshed each epoch and at partial-batch intervals for resume. There is no learning-rate scheduler in the inherited training protocol.

## Validation and evaluation

`scripts/select_factorial16.py` uses 256 fixed validation windows in training colors, a released-checkpoint reference on the same windows, and a predeclared rule: both visual feature variance and effective rank must be at least half the reference; among eligible 3/5/10 checkpoints, select the smallest normalized prediction error, breaking ties toward the earlier checkpoint. It never reads red data. This is a collapse guard, not proof of physical-state information. After selection, `scripts/probe_factorial16.py` fits block-position and sin/cos orientation ridge probes on training-color trajectories only, then evaluates the same physical validation states in default and red and logs paired embedding cosine/MSE. Contact-specific analysis and a state-only inverse shortcut control remain incomplete.

The primary deployment uses the existing CEM configuration in `conf/adajepa_plan_cem_pushobj.yaml`: horizon 25, 200 candidates, 10 CEM optimization steps, top 30, 20 replans, five executed actions per replan. The only online trainable parameters are the final predictor transformer block and final transformer LayerNorm. The entire encoder is frozen from the first planning step. Online updates use existing one-step JEPA loss, one Adam step at 5e-4 per replan with `recent5` replay, and no auxiliary loss. Adapted weights reset per episode; the optimizer is recreated on each online update, so moments do not persist between updates or episodes. The red condition changes the T-block's physical render color with `{color: Red}`. Each condition uses the same 50 target episodes and seed 100 in default and red.

The existing `plan_targets.pkl` and train/validation trajectories live in separate assets. `scripts/audit_factorial16_eval_overlap.py` checked all 1,000 evaluation segment starts against all stored train/validation frames in the five physical state coordinates. Fourteen evaluation segments share an initial physical state with at least one training frame, but none share the complete 26-frame physical state trajectory; validation had no matching starts. This rules out exact trajectory reuse at float32 precision, while documenting repeated initial states. The evaluation itself uses observed feedback only for adaptation; future observations do not enter the online update.

## Reproduce and monitor

Use `/home/jinwoo/.venvs/adajepa/bin/python3` from `/home/jinwoo/adajepa-two-track` with the repository dependencies already installed. `WANDB_MODE=offline` keeps logs for a later online sync.

```bash
/home/jinwoo/.venvs/adajepa/bin/python3 scripts/factorial16.py manifest
/home/jinwoo/.venvs/adajepa/bin/python3 -m pytest -q tests/test_factorial16.py
/home/jinwoo/.venvs/adajepa/bin/python3 scripts/audit_factorial16_eval_overlap.py --output two_track_outputs/seed0_a5500/factorial16/eval_overlap_audit.json
tmux ls | rg adajepa_factorial16_queue
tail -f two_track_outputs/seed0_a5500/factorial16/queue.log
```

The queue starts C0–C3, then the remaining twelve conditions. It gives the two earlier direct-3 sessions priority while they are active, then looks for a GPU with less than 1 GB in use for 30 seconds. It retries a failed stage once after 60 seconds. Training resumes from the latest checkpoint. A deployment attempt must exit successfully and produce all 50 episode records before the completion marker is written. If a stage still fails, the queue logs it and continues with the next feasible stage or condition. It exits with a nonzero status if any condition is incomplete. The queue log records stage errors, with subprocess details in `train.log` and `eval/<color>/eval.log`. Relaunching skips finished training and deployment for the same inputs:

```bash
tmux new-session -d -s adajepa_factorial16_queue 'bash /home/jinwoo/adajepa-two-track/scripts/run_factorial16_queue.sh'
```

Individual commands, after a GPU is free:

```bash
/home/jinwoo/.venvs/adajepa/bin/python3 scripts/factorial16.py train --id C0
/home/jinwoo/.venvs/adajepa/bin/python3 -m scripts.select_factorial16 two_track_outputs/seed0_a5500/factorial16/C0
/home/jinwoo/.venvs/adajepa/bin/python3 -m scripts.probe_factorial16 two_track_outputs/seed0_a5500/factorial16/C0
/home/jinwoo/.venvs/adajepa/bin/python3 scripts/factorial16.py evaluate --id C0 --condition default
/home/jinwoo/.venvs/adajepa/bin/python3 scripts/factorial16.py evaluate --id C0 --condition redBlock
/home/jinwoo/.venvs/adajepa/bin/python3 scripts/report_factorial16.py two_track_outputs/seed0_a5500/factorial16
```

The manifest, per-condition run directories, CSV/JSON outcomes, and automatically updated Markdown results are in `two_track_outputs/seed0_a5500/factorial16/`. The report preserves missing cells as pending and computes factorial contrasts only from completed matched cells. All comparisons currently have a single training seed; Wilson intervals describe episode sampling uncertainty and are not multi-seed uncertainty.

## Checks completed

- 19 tests passed: 16 synthetic one-batch cells, predictor-only online parameter whitelist and gradient behavior, SIGReg ordering and gradient, manifest coverage.
- Actual paired-video loader checked for default and cross-window colors, frame/action shapes and five-control action alignment.
- Actual released checkpoint passed a CPU four-window cross-color forward/backward smoke with residual prediction, inverse loss and SIGReg; gradients reached encoder and predictor.
- Hydra training and CEM evaluation overrides parsed successfully. No full epoch or MPC episode from this new study has run yet.

## Deployment probe automation and interpretation

The queue runs both MPC color conditions before fitting and reporting post-selection probes for each checkpoint. Default and red share episode targets and the per-episode planner seed. Candidate actions can still differ when models or observations differ. The factorial deployment keeps final videos and disables intermediate replan videos to reduce storage use.

- Paired cosine and MSE isolate the effect of color on the same observations. Variance, effective rank, and held-out position and orientation probe errors show whether similar embeddings still encode physical state.
- True and shuffled actions test action sensitivity. Copying the current visual latent gives a persistence reference. Delta magnitude and cosine characterize underprediction and direction errors, separately for moving and nearly stationary blocks. This split uses displacement and rotation rather than physical contact labels. Open-loop errors at horizons 1–3 measure error growth when the model reuses its predicted latents.
- First-feedback prediction error, executed action RMS, and the within-segment loss change from the online update are summarized for eventual successes and failures. The post-update value describes improvement on the observed segment used for adaptation. The report treats these associations as descriptive because action choice and task difficulty can affect both the diagnostics and success.
- The automated report includes matched default/red outcome counts and measured diagnostics. It leaves missing stages pending. It cannot repair unknown code or environment errors by itself. A persistent error remains visible and can be fixed and resumed without rerunning completed deployments.

A reduced CPU smoke with the released checkpoint exercised the real PushT CEM and predictor-only update path for one episode and one replan. The forward diagnostics and physical-state probes also ran on a small set of actual default/red renders. These checks are separate from the full study.

## End-to-end audit on 2026-11-23

The actual training CLI ran the cross-window residual, inverse, and SIGReg condition on two real trajectories per split, with 24 windows and three optimizer steps per epoch. It saved epoch 1, loaded model and optimizer state in a fresh process, and continued through epoch 3 with nine recorded optimizer steps. The selector accepted the epoch 3 checkpoint. The deployment runner evaluated two matched tasks in each color with one replan and four CEM candidates on CPU. Initial and goal physical states matched across colors, and the rendered observations differed. Both deployment completion markers, post-deployment probes and results CSV/JSON/Markdown were generated in a temporary audit directory. This reduced run checked execution paths only.

The first deployment attempt exposed a missing Hydra key for `finetune_predictor` in the CEM configuration. Adding the key with the existing trainer default fixed both evaluation commands. New regression tests compose the production Hydra commands and validate the report's artifact and episode checks. The focused suite passed 24 tests. File enumeration confirmed 18,685 nonempty training videos per training color and 21 validation videos per color, including red.

SIGReg now draws projections from a generator keyed by seed and optimizer step, computes the projection in float32 under mixed precision, and logs the fraction of batches where the term is omitted due to fewer than four distinct source states. Checkpoint selection pools validation error and variance over individual windows. Deployment and probe outputs are matched to the selected checkpoint SHA-256, and incomplete or mismatched deployment records are excluded from the results.

Full-data GPU training, GPU mixed precision and the full 50-task CEM runs still require execution. The revised queue is active on the host.

## GPU consolidation scheduled on 2026-11-23

After the first complete direct-3 cross checkpoint is readable, the consolidation
session moves that condition from GPU2 to GPU1, sharing GPU1 with direct-3 default.
Epoch-level resume preserves completed epochs. Work performed after the saved
epoch and before the 30-second polling check can be replayed. The current
direct-3 trainer saves at epoch boundaries, so the move waits for the first epoch.

GPU0 continues the factorial queue. Once GPU2 is released, a second factorial
worker starts from C7 and proceeds in reverse order. Per-condition training and
deployment locks prevent workers from executing the same stage concurrently.
Completion checks skip already completed stages. Report writes share a file lock.
The current C0 process predates these stage locks, so it continues independently
while the second worker begins at the opposite end of the condition list.

Session `adajepa_gpu_consolidation` logs to
`two_track_outputs/seed0_a5500/cross_color_jepa/long_horizon/direct3_full3ep_seed0/migration.log`.
The second worker logs to `two_track_outputs/seed0_a5500/factorial16/second_worker.log`.
Both 3-step jobs currently require roughly 3.2 GiB each. Shared execution still
needs a throughput measurement after migration because CPU data loading may
limit both jobs.


## Hourly incident-triggered Codex repair

Registered on 2026-11-26 at the user's request. User cron runs
`scripts.research_watchdog` at minute 25 of each hour on this server
(America/New_York). This schedule survives closing VS Code and the chat.
It requires the server, cron daemon, and Codex authentication to remain available.

The local check uses no model tokens. It checks expected worker sessions,
unresolved traceback/launch failures in current logs, training logs stalled for
90 minutes, and storage below 8 GiB. Completed or superseded failed attempts
are ignored. A detected incident starts an unattended Codex CLI task to inspect
current evidence, fix code, run relevant verification, and resume affected work.

The repair task runs with the same unrestricted user account permissions as this
SSH/IDE session. The CLI workspace sandbox failed the host health-check command.
An actual unrestricted CLI shell check succeeded. Prompt instructions preserve
experimental assumptions, saved work, other users' jobs, and all existing source
changes. Code changes to this watchdog and its schedule are excluded from the
repair prompt. Approval-dependent actions must be reported as blocked.

Before invoking Codex, the watchdog stores a source archive and tracked diff.
Each repair attempt has its prompt, event log, stderr log and final report.
Status and model-reported token usage are saved under
`two_track_outputs/seed0_a5500/factorial16/watchdog/`.
`status.json` gives the latest state and `checks.jsonl` records checks.
The marker in user crontab is `adajepa-hourly-code-repair`.
A process lock prevents overlapping checks and repair tasks. The same incident is limited to three repair invocations across hourly checks. Continued failure sets needs_attention_retry_limit and keeps local monitoring active without further model calls until a healthy check or a changed incident.

Read-only verification is available with
`/home/jinwoo/.venvs/adajepa/bin/python3 -m scripts.research_watchdog --check-only`.
The initial local check found no incidents. Three detector regression tests
passed together with the existing suite, for 34 focused tests total.
Detection covers the listed symptoms. An error without those symptoms can still
require manual inspection. Repair depends on CLI availability and account limits.
