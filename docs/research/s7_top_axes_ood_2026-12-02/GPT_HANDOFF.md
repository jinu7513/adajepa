> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Short handoff: S7 top axes under noise and shape shift

Read REPORT.md for methods/details; preserve the distinction between readout, projected prediction, candidate selection and closed-loop planning.

- New CPU-only frozen S7 evaluation:270 replay windows from15 trajectories ×default/red/SNP1/SNP5/actual L. PCA and ridge choices are unchanged from the original256TRAIN/default cohort. All130 original default/red readouts reproduce within1e−5; no OOD fitting.
- Top16/full block-position RMSE(px): default26.27/10.33, red60.43/75.83, SNP1 27.10/16.27, SNP5 29.50/19.95, L58.29/29.88. Conditional paired15-trajectory intervals exclude zero for these five top16−full contrasts. Cohort differs from the old128-window24.19/10.68(default),57.72/80.51(red) result.
- Top16 contains94.81% of TRAIN/default state variance, but full features improve observed-delta action readout in every condition. Position and action need not favor the same axes. Small SNP5 observed-motion top16 gain is uncertain; L rotation top16 improves over full but remains slightly worse than a constant.
- Projected latent prediction/copy is lower in top16 in every condition, despite physical-readout losses in four conditions. Retained transition energy differs by condition (red58.6%; others82.8–88.0%). These are different prediction targets, not proof that a compact predictor is superior.
- L has different dynamics/labels and only47contact/41moving windows, versus170/150 in T. It cannot isolate appearance robustness. SNP uses one fixed diagnostic noise realization per trajectory.
- Existing H3 native/full→top16 regret(default).273→.293,(red).389→.437. Top64 red .365 gives an uncertain−.024 difference. No established top-k planning gain, and no top-k SNP/L banks or closed-loop deployments were run.
- Existing full-model CEM ON success:default94%,red76%,SNP1 82%,SNP5 68%,L78%. These50-task outcomes are separate from the replay probe cohort.
- Interpretation: variance order is not a universal usefulness order; coordinate transfer, task content and predictability must be assessed jointly. This does not refute a task-informed compact subspace hypothesis, nor establish an optimal k.
- Six checks pass; three new PNG/PDF figures, raw derived CSVs and hash/sample manifests are published. No new GPU job/training, no old checkpoint/report rewrite.
