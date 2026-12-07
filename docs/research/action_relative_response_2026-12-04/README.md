> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Does S7 use future actions beyond a fixed history?

**On this existing counterfactual bank, S7 is action-sensitive and predicts meaningful action-relative visual responses, including red.** This is stronger evidence than ordinary temporal-delta predictability. It does not establish accurate block-only dynamics or planning utility.

![Reference-action response](action_response.png)

[Results and interpretation](RESULTS.md) · [Protocol](PROTOCOL.md) · [Summary and95% intervals](summary.csv) · [Action-shuffle control](action_shuffle.csv) · [Per-start data](per_start.csv) · [Physical bank diagnostics](physical_bank.csv) · [Provenance](manifest.json) · [Reproduction](build.py) · [Metric checks](test_metrics.py).

Completed December4,2026, on `research/paper-b-predictor-compatible`. No new branch was created. This extends previously published candidate-centered response analyses using a fixed reference action and shuffled action-assignment control; it is not a new simulator or predictor run. Reused data are15 held-out starts x32 candidate action sequences at H1, default/red, existing PushT joint D7/S7/C7 seed0 epoch5. H1 spans five simulator control steps. No training, inference, queue mutation or deployment.

The reference is candidate0 (recorded action sequence), not zero action. Actual zero-action endpoint is unavailable; the cached predicted zero-action outputs alone are insufficient for that comparison. Fresh predictor, SNP5 and L results are unavailable here. Visual384D output is analyzed; the native predictor still receives fixed proprioception/history and candidate actions. Full visual+proprio planning is a separate analysis.
