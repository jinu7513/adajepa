> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Agent/block responses and action ranking

December4,2026. Existing PushT joint D7/S7/C7 H1 default/red candidate bank; no new predictor training, inference or deployment.

**Main result:** S7 red block-response readout depends strongly on TRAIN-color support. Mixed-color fitting with the same256 physical states reduces actual-latent response RMSE47.10→24.10px and predicted-latent RMSE41.54→19.13px. Signed error cancellation contributes. This does not yield lower diagnostic blockXY top5 regret (2.233→2.935; see paired intervals before inferring a difference). Accurate action-relative latent prediction is not yet equivalent to accurate physical control.

![Physical responses](physical_response.png)

![Readout versus ranking](readout_vs_ranking.png)

- [Detailed results and limitations](RESULTS.md)
- [Protocol](PROTOCOL.md)
- [Physical response summaries and conditional intervals](response_summary.csv)
- [Per-start decomposition](response_per_start.csv)
- [Contact-stratified ranking](ranking_summary.csv), [per-start ranking](ranking_per_start.csv)
- [Paired readout contrasts](paired_readout_contrasts.csv)
- [Descriptive error–regret associations](error_regret_association.csv)
- [Provenance and numerical validation](manifest.json)
- [Analysis](build.py), [report builder](summarize.py), [tests](test_metrics.py)

Reproduce with CPU2threads using build.py, then summarize.py. Private cached endpoints and TRAIN states are required at manifest paths. All readouts are diagnostic linear maps of visual latents; native predictors still receive proprioception/history/action. Decoded physical rescoring uses a true physical goal and is privileged diagnostic analysis. Native visual-only/proprio-only/full scoring is reported separately. Fresh predictors, SNP5/L and closed-loop outcomes are outside this study.
