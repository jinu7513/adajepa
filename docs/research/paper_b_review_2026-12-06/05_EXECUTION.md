# 05 — Actual execution state, December 6 audit

|Work|Completed|Running / queued|Meaning|
|---|---|---|---|
|Original PushT joint models|Existing seed0 checkpoints and reported deployment|No rerun|Main baseline D0 retained|
|New joint encoder/predictor fits|D0 seed1 and D7 seed1, fixed epoch5|S7/C7 seed1 and D0 seed2 running; D7/S7/C7 seed2 queued|Eight new fits total; no added deployment sweep|
|Medium training|All six D0/D7/S7/C7/S0/C0 epoch20|None still training|Old C0/C7-running statements are superseded|
|Medium deployment|No complete cell|30 cells/1,500 tasks pending|First D0/default configuration error repaired; retry awaits GPU|
|Legacy frozen C6/C7 predictors|12 fits,10k updates each|None|Cross-color auxiliary control,3 predictor initializations|
|Matched S7/C7 fresh predictors|None|36 fits +24 OFF deployment cells queued|Data budgets1024/4096/8192,16-hour/40GiB ceiling|
|S7 oracle planning pilot|CPU engineering gates|4 cells/32 episodes queued|Reduced search,8-hour/8GiB ceiling|
|S6|Implementation/tests only|Not registered, no fixed checkpoint|Do not describe it as completed or automatically waiting|

D0 seed1 finished in15.43 hours; its original gate selected no epoch. D7 seed1 finished in22.85 hours and selected epoch5. Both fixed5 checkpoints exist. Gate failure is retained and is not zero deployment success. Three total joint seeds per model include the original seed0; these are not independently pretrained encoders.

The three actual GPU assignments in the audit are GPU0 D0 seed2, GPU1 S7 seed1, GPU2 C7 seed1. Existing work is not preempted. Admission depends on priority and technical dependencies, not momentary utilization. No training is restarted just because a report says pending.

The Medium Hydra fix supplies the original absolute config directory to imported plan.main. All54 Medium/OOD/fresh wrapper configurations matched their saved values, and15 targeted tests passed. The failed attempt and protocols were archived; only the failed pilot returned to pending. Configuration validation is not evidence that end-to-end GPU deployment has already succeeded.

The fresh study uses common frozen action/proprio modules and fixed same-color schedules. It is not the old C7 cross-color study. Training-data budgets and update counts distinguish data efficiency from optimization efficiency. Proprio-only/visual-only input ablations are designed but not registered. Budget-limited partial execution is not completion.

[Audited job registry and worker states](live_audit.json). Status is a timestamped snapshot and must be refreshed before scheduling or restoring a queue on another server.
