**Separate follow-up design:** [Five-step open-loop evaluation](../fresh_open_loop_5step_design_2026-12-06/README.md), not queued and not charged to the existing fresh study.

> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

**December6 configuration repair:** [Entry-point fix, validation and queue recovery](../deployment_config_repair_2026-12-06/README.md). Original failed pilot retained; retry awaits an exclusive GPU. Scientific settings unchanged.

**December6 metric-priority clarification:** [Q/R learning curves and proposed proprioception input controls](METRICS_AND_INPUT_CONTROLS.md). The approved full-input study is unchanged. Visual-only/proprio-only inputs require matched retraining; residual skips and the394D versus384D training target must be controlled. Additional input-ablation training is not registered.

**December 6 authorization update:** The user approved the data-efficiency-inclusive scope:36 fits at nested1024/4096/8192 windows and24 full-data adaptation-OFF deployments, capped at16 exclusive GPU-hours and40GiB. The bounded serial study is now registered behind existing queue work. See [execution details](EXECUTION.md) and [registration snapshot](registration.json). No new GPU result exists yet. Earlier budget-pending statements describe the preparation snapshot.

# Matched fresh-predictor study: concrete design and CPU compatibility audit

**Prepared, not trained, deployed or queued.** Main comparison:S7/C7 frozen encoders ×fresh Direct/Residual, initialization seeds0/1/2, same-window TRAIN-color targets, followed by default/red adaptation-OFF deployment. Existing cross-color C6/C7 fits remain separate controls.

[Full protocol, scope choices and measured budget estimates](PROTOCOL.md) · [CPU checkpoint/interface audit](audit.json) · [Original joint OFF references](joint_off_reference_audit.json) · [Proposed training matrix](training_matrix.csv) · [Proposed deployment matrix](deployment_matrix.csv) · [CPU audit/assembly code](../../../scripts/fresh_predictor_compatibility.py) · [Matrix generator](build_matrix.py).

The existing C7 predictor must be retrained for the main matched same-color comparison. Its cached frozen visual features can be reused. The common frozen action/proprio modules are verified by parameter hashes; native model prediction reproduces the study helper, including residual addition. The CPU audit also exposed and corrected an export issue: an absent decoder must be omitted from the checkpoint, because the native loader calls .to(device) on present module entries. The invalid compatibility-only payload remains preserved privately; it was never deployed.

Core scope:12 new fits at8192 windows +24 OFF evaluations (1200 tasks), proposed12 GPU-hour ceiling. Adding actual sample-efficiency measurement at nested1024/4096/8192 windows yields36 new fits, with the same24 deployments, proposed16 GPU-hour ceiling. Update curves alone are optimization efficiency, not sample efficiency. A GPU pilot is still required; estimated runtime is not a completion guarantee.

Original joint OFF references are technically matched at the task/planner level but retain their own learned auxiliary modules and training budgets. They are deployment references, not an isolated coadaptation intervention. Adaptation-ON, visual-only-input training, extra encoder seeds and new C6 training are outside this initial scope.

No current GPU job or registry was changed. The initial user handoff explicitly required budget approval before S7/C7 fresh-predictor training; this document makes the requested scope reviewable before that decision.
