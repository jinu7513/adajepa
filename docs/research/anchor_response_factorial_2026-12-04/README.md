> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Absolute anchor versus action-relative response

December4,2026. Existing joint D7/S7/C7, seed0 epoch5, default/red. Same TRAIN-only physical readouts and cached candidate endpoints. No new training, inference, simulation or deployment.

**S7 red H1 blockXY supports an anchor bottleneck:** mixed256 top5 regret A2.935, oracle-anchor B0.084, oracle-response C2.642, oracle-both D0. Combined cost has substantial anchor/response interaction. The adverse mixed-minus-default combined top5 difference+9.016[0.248,19.845] is retained; with oracle anchor it reverses to−4.258[−8.407,−0.916]. These are conditional fixed-bank diagnostics, not deployment improvements.

![H1 factorial](H1_factorial.png)

**Counterpoints:** removing no-contact false block responses does not consistently improve regret; H3 mixed-readout combined results improve rather than deteriorate. H3 shares starts/history/goals but only2/32 action prefixes match H1, and reference0 is exactly the goal. These limitations are part of the result, not omitted exceptions.

- [Detailed results, negative controls and interpretation](RESULTS.md)
- [Prespecified protocol](PROTOCOL.md)
- [Short continuation note](GPT_HANDOFF.md)
- [H3 figure](H3_factorial.png), [H1 PDF](H1_factorial.pdf), [H3 PDF](H3_factorial.pdf)
- [Factorial summaries](factorial_summary.csv), [paired gains/interactions](paired_contrasts.csv), [per-start scores](factorial_per_start.csv)
- [Selected-pair/all-pair diagnostics](pairwise_summary.csv), [per-start decomposition](pairwise_cost_decomposition.csv)
- [No-contact negative control](no_contact_summary.csv), [per-start outcomes](no_contact_per_start.csv)
- [Anchor/response magnitudes](anchor_response_sizes.csv), [horizon/reachability audit](bank_audit.csv)
- [Manifest and checks](manifest.json), [analysis](build.py), [summary builder](summarize.py), [numerical tests](test_metrics.py)

A/B/C/D use predicted/true anchor and predicted/true relative response in a2x2 factorial. B/C/D require simulator outcomes; A physical rescoring also receives a true physical goal. None is a deployable planner evaluation. Native planning, fresh predictors and independent training-seed validation remain separate. H1 primary32 candidates; H3 primary31 excludes exact-goal candidate0, with all32 sensitivity. Candidate0 remains the reference. Four tests and full numerical/parity audits passed. Reproduce with CPU2threads using build.py then summarize.py; prior physical readout code and private caches are required.
