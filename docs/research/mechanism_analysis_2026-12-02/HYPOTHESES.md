> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Hypotheses and competing explanations

All findings are exploratory, single training seed. Each model is evaluated with its own jointly trained encoder and predictor. Cross-model raw latent MSE is not a common prediction task.

|Hypothesis|Competing explanation|Discriminating observation / falsifier|
|---|---|---|
|C7 preserves useful action-dependent predictions under red|Latent fidelity improves without better candidate choice|P vs physical proxy and exact success, P–E decision gap, C7 vs C5/C6 paired starts; abandon this particular decision-quality account if rankings are similar|
|Cross-color pairing suppresses an appearance shortcut|Color diversity plus residual/inverse/SIGReg already suffices|S0/C0 and especially final S7/C7; S7 matching C7 would refute necessity of cross pairing|
|Large low-dimensional transition coverage is useful|Predictable color/common signals dominate; little physical/action content|S0 negative control; R16 cannot substitute for block/angle/action probes and fixed-bank choice|
|Center bias explains poor decisions|Incorrect action-relative responses distort choices|True-center C versus true-response R oracle repairs; both use unavailable true future and are not interventions during training|
|Good realized goal distances imply a good encoder|Goal metric or agent-position dominance, not physical block content|Full native metric versus auxiliary visual/block-only sensitivities and physical readouts; E cannot identify encoder alone|
|Residual joint training produces predictor-compatible encoder geometry|Residual predictor parameterization alone is advantageous|Same-loss C4/C5, C6/C7, D6/D7 descriptive comparisons; decisive C6/C7 frozen encoder × fresh Direct/Residual predictor2×2 requires approval|

The primary fixed-bank pool is all32. H3 includes a recorded exact-goal candidate, so report an exact-goal-excluded sensitivity. H1 and H3 answer different reachability questions. Native first-stage objective is full visual MSE + proprio MSE; physical scalar is an explicitly derived threshold-normalized proxy, accompanied by native evaluator success.

Oracle repairs and center/response decomposition follow established prior analyses, notably [Min et al.](https://arxiv.org/abs/2610.05550). Low rank, alignment or a successful readout alone is neither causal mediation nor a novel method.
