# PushT joint training, 14 December 2026

The 18 existing configurations are D0–7, C0–7 and S0/S7. All have seed 0. D0, D7, S7 and C7 already have completed seeds 1 and 2 under joint_training_seeds_20261205. Their eight checkpoint hashes were checked before launching the remaining 28 fits. S6 had no completed seed-0 cell in these manifests.

Two persistent tmux sessions pusht_joint14_gpu1 and pusht_joint14_gpu2 draw from [the dedicated queue](pusht_joint_training_seeds_jobs.json). Each takes native shared-eval and worker locks, checks live compute occupancy, then holds an individual job lock. GPU 0 stays available for analysis. Earlier Medium, oracle and five-step jobs remain separate. The dedicated worker merges environment overrides after setting defaults to avoid the old SDL_VIDEODRIVER exception.

First wave in order of eligibility is C6, D6, C4, D4, C5, D5 for seed 1 then seed 2. The remainder is C0, S0, C2, D2, C3, D3, C1, D1 for seed 1 then seed 2. Both workers use the same queue. All use the common initial checkpoint, batch 32, 5 epochs with checkpoints 3 and 5 and original training-color selection diagnostic. No deployment. Epoch 5 is fixed for comparisons. See [protocol](protocol.json).

Run from this directory to read live progress.

```bash
python3 status.py --all
```

Outputs live in ~/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16/joint_training_seeds_20261214/seed{1,2}/MODEL. Check train.log, sampling_progress.jsonl, training_complete.json and complete.json. Individual worker failures stay visible under jobs/JOB/status.json and run.log. The launch script starts absent workers only. Inspect partial runs before any restart. The prepare script records how this queue was created and refuses to overwrite existing runner files.
