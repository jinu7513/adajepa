# PointMaze Medium · D0 first

[Execution ledger](STATUS.md) · [Decision rule](PLAN.md) · [CPU and input checks](validation.json) · [Registered dependencies and file hashes](manifest.json) · [Released training configuration](../medium_release_recipe_2026-12-07/RELEASED_HYDRA.yaml)

## What runs

After completion of the existing PushT reservations on GPUs 1 and 2, the first available worker takes D0. The other can evaluate the original released checkpoint. D0 evaluation requires a completed and verified epoch 20. Each model has six evaluations (two CEM modes × three evaluation seeds), 50 episodes per run. Four separate minimum counts govern three conditional fits. D7, S7 and C7 have training seed 0 only. The scheduler consumes the existing four training IDs once. The old long-training dashboard's default queued label does not imply admission. No modification to its job manifest is needed.

The comparison follows the [paper](https://arxiv.org/pdf/2606.32026) and the planner snapshot at 51d8665. The [v2 protocol](../medium_release_recipe_2026-12-07/README.md) preserves the checkpoint's SmallResNet with BatchNorm, global 384D embedding, straightening cos1e-1, detached decoder, batch 32, history 3, prediction 1 and frameskip 5. Training uses the serialized encoder learning rate 5e-4. Adaptive evaluation uses encoder 1e-5. Training split is 3,600/400 from 4,000 trajectories using Torch seed 42. Normalization uses all 4,000 trajectories following the original loader. The original training RNG, exact split IDs and rendered dataset byte identity are unavailable. This is a configuration-matched reproduction attempt. The public sampler includes equality at distance three. We enforce the stricter paper definition and preserve the previously fixed strict 100 cohort. Seeds 100–102 generate 148 unique source IDs over 150 draws. The repeated source remains in each seed's score.

## Execution and checks

The evaluation wrapper loads upstream planner and model code using the release hydra.yaml. The file actually loaded is selected by the explicit load_ckpt hook. In the upstream console, the model directory printed by load_model is the release configuration path even for D0. Check protocol.json and the SHA-256 in results to identify actual weights. The CPU D0 fixture was trained for one update. All four smoke tests run one replan only. An initial adaptive test exposed string-valued rates in plain YAML parsing. The adapter casts both rates to float and compares the full dictionary to the native Hydra export. The smoke fixtures cannot meet the production gate.

Workers hold per-device training and evaluation locks, check other compute processes and free storage and acquire the registered per-job training lock. Existing partial outputs are never automatically replaced. The isolated training runner has a 72-hour ceiling per fit. A failure, changed source pin or partial attempt requires inspection. The two-hour publisher updates this directory only. Model weights, data and logs remain local.

## Monitor on the server

```bash
cd ~/adajepa-paper-b/docs/research/medium_gate_20270101
tmux ls | grep medium01
tail -n 5 ~/adajepa-visual-robustness/medium_gate01/worker{1,2}.log
tail -c 300 ~/adajepa-visual-robustness/long_training_20261202/jobs/medium_release_v2_D0_seed0/run.log
../replication_20261227_2156/cpu "$PWD/gate.py"
../replication_20261227_2156/cpu "$PWD/report.py"
```

The controller checks the signed-off thresholds against exact success counts, separately for both checkpoints and modes. Missing evidence stays pending. Once complete, a failed threshold holds every follow-up fit. No automatic modification to tasks or training conditions follows failure. Consult jobs.csv for technical failures.
