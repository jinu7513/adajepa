# Matched fresh-predictor study: concrete design and CPU compatibility audit

**Prepared, not trained, deployed or queued.** Main comparison:S7/C7 frozen encoders ×fresh Direct/Residual, initialization seeds0/1/2, same-window TRAIN-color targets, followed by default/red adaptation-OFF deployment. Existing cross-color C6/C7 fits remain separate controls.

[Full protocol, scope choices and measured budget estimates](PROTOCOL.md) · [CPU checkpoint/interface audit](audit.json) · [Original joint OFF references](joint_off_reference_audit.json) · [Proposed training matrix](training_matrix.csv) · [Proposed deployment matrix](deployment_matrix.csv) · [CPU audit/assembly code](../../../scripts/fresh_predictor_compatibility.py) · [Matrix generator](build_matrix.py).

The existing C7 predictor must be retrained for the main matched same-color comparison. Its cached frozen visual features can be reused. The common frozen action/proprio modules are verified by parameter hashes; native model prediction reproduces the study helper, including residual addition. The CPU audit also exposed and corrected an export issue: an absent decoder must be omitted from the checkpoint, because the native loader calls .to(device) on present module entries. The invalid compatibility-only payload remains preserved privately; it was never deployed.

Core scope:12 new fits at8192 windows +24 OFF evaluations (1200 tasks), proposed12 GPU-hour ceiling. Adding actual sample-efficiency measurement at nested1024/4096/8192 windows yields36 new fits, with the same24 deployments, proposed16 GPU-hour ceiling. Update curves alone are optimization efficiency, not sample efficiency. A GPU pilot is still required; estimated runtime is not a completion guarantee.

Original joint OFF references are technically matched at the task/planner level but retain their own learned auxiliary modules and training budgets. They are deployment references, not an isolated coadaptation intervention. Adaptation-ON, visual-only-input training, extra encoder seeds and new C6 training are outside this initial scope.

No current GPU job or registry was changed. The initial user handoff explicitly required budget approval before S7/C7 fresh-predictor training; this document makes the requested scope reviewable before that decision.
