# Paper B · Residual gradient deployment

[Decision memo](DECISION.md) · [reservations](schedule.csv) · [task outcomes](tasks.csv) · [paired estimates](effects.csv) · [validation](validation.json)

## Execution on the research server

The persistent queue is in ~/adajepa-visual-robustness/sg18/queue.json. The GPU worker runs in pb18_sg and the CPU publisher runs in pb18_reports at two-hour intervals. Commands below assume the original research checkout and server assets.

```bash
cd ~/adajepa-paper-b/docs/research/sg_deployment_20261218
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python_path="$HOME/.venvs/adajepa/bin/python"
cat ~/adajepa-visual-robustness/sg18/queue.json
bash ../priority_20261217/monitor.sh
"$python_path" protocol.py
"$python_path" encode.py C7 S7
bash refresh.sh
```

If the corresponding worker is down, resume it with the commands below. Each has its own exclusive process lock. Existing attempts are retained. Incomplete attempts get at most one retry. Review blocked attempts in dispatch.log and the per-attempt planner.log before any manual intervention.

```bash
tmux new-session -d -s pb18_sg 'cd ~/adajepa-paper-b/docs/research/sg_deployment_20261218 && CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ~/.venvs/adajepa/bin/python -u dispatch.py >> ~/adajepa-visual-robustness/sg18/dispatch.log 2>&1'
tmux new-session -d -s pb18_reports 'cd ~/adajepa-paper-b/docs/research/sg_deployment_20261218 && bash follow.sh >> ~/adajepa-visual-robustness/sg18/follow.log 2>&1'
```

GPU 0 uses the same shared evaluation and worker locks as priority17. Existing ready replication evaluations take precedence. Only verified fits qualify. The primary queue uses training seed 0, epoch 5 and adaptive seed 100. Original planner commands and target files are pinned. YAML is compared to the original C7 Default config allowing only checkpoint path and color changes. The terminal trace checker enforces 50 tasks and the original replan budget. Secondary Violet (#823EB5) commands are prepared after all four new cells pass verification and require separate execution. They are excluded from primary estimates.

## Definitions

- geometry.csv contains the v4 three-frame TRAIN probe. F is app / total with total = app + state. Transition and action are unnormalized squared energies. Epoch 1 ON checkpoints are unavailable. Epochs 3 and 5 use historical ON and native SG measurements at matching optimizer steps. Only epoch 5 is primary.
- diagnostics.csv pools 15 × 18 held-out transitions or 15 × 32 matched H1 candidates. H1 subtracts each start's candidate mean. D and R denote Default and Red. Within color, num is mean squared visual prediction error and den is actual transition energy, centered for H1. Their ratios are temporal Q or centered response NSE. Actual and error are the squared energy and squared tracking residual of Red minus Default deltas. A and E divide those by TRAIN radius squared, NSE divides error by actual. This is a ratio of means. All models use features.py with the same matched inputs. ON features were recomputed on CPU. SG uses the validated native endpoint cache. Key ratios and Red native regret are checked against the original reports.
- readout.csv fits separate ridge models per encoder on 48 Default TRAIN episodes using a common scalar feature scale and unit penalty. Pose uses 18 visual states per episode and predicts x, y, cosine and sine. Change uses 17 consecutive latent differences and predicts displacement and wrapped rotation. Both use all 384 dimensions. Validation uses 270 transitions from 15 disjoint episodes for each color. The same fitted weights decode observed and predicted features. RMSE is the square root of summed squared Euclidean or wrapped angular error divided by n. Cross-color readout also measures transfer of the Default decoder.
- ranking_starts.csv uses native visual MSE plus proprioceptive MSE for the matched goal. Tied predicted minimizers share weight. Native regret divides true excess cost by the true candidate range. Physical regret subtracts the best physical cost from the selected cost in squared 20 px and 20 degree units. ranking.csv averages the 15 start-level regrets. These are offline selections.
- success.csv and effects.csv use common paired multinomial draws over 48 episodes, sampling with replacement and weighting every nested task by its episode multiplicity. Intervals are percentile 95% over 10,000 draws with RNG 1215. The contrast is SG minus ON in percentage points. Positive gap change means extra deterioration in Red. Checkpoint and physical state hashes identify every cell. Missing cells remain pending.
