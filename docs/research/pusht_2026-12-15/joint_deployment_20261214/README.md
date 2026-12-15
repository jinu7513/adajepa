# Joint PushT deployment for evaluation seed 100

Only evaluation seed 100 is active. The original protocol is retained for hash verification and reference. Its other evaluation seeds are excluded at admission and aggregation. active_seed100.json enumerates the 40 additional cells. The 20 seed 0 reference cells are reused. Four models, five conditions, three training seeds and 50 tasks per cell give 3,000 evaluations including 2,000 new ones. Each model and condition uses the same evaluation seed for all three training seeds.

The tmux session pusht_eval100_gpu0 holds both GPU 0 leases and permits at most two CEM evaluations with separate outputs. GPU 1 and GPU 2 remain assigned to training. D0 uses existing epoch 5 checkpoints, with the original gate nonselection reported. CEM adaptation runs in memory and resets at each episode.

Use python3 status.py to check progress. Each new cell needs 50 validated terminal records, matching success summary, paired physical target hash and verified checkpoint. cells.csv lists completed evaluations with local log paths omitted in this published copy. summary.csv gives success percentages, equal-weight means and sample standard deviations in percentage points across the three training seeds once complete. Blanks are pending. This design measures training variability conditional on a single evaluation seed.

The one-minute single-worker measurement and two one-minute paired measurements are in single.json, pair0.json and pair1.json. They measure replan throughput, not whole evaluation time. Raw outputs are under the factorial16 joint_deployment_20261214 directory. launch.sh uses the seed-100 scheduler. Avoid running the superseded serial worker or repeating the one-time handover.
