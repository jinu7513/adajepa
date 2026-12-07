> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Historical audit log — superseded execution status

Use [CURRENT_STATUS.md](../CURRENT_STATUS.md) for the December5 audit. The dated entries below preserve prior evidence. In particular, statements that no fixed Medium checkpoints exist or that deployment seeds are only queued are obsolete.

# Medium audit and evaluation readiness

Researcher-reported completion was checked against live outputs, not assumed. There are no completed20epoch fits and no immutable5/10/15/20epoch checkpoints at this audit. D0/D7/S7 have mutable latest checkpoints while still training; C7/S0/C0 are queued. Retraining was not started. Evaluation is blocked by unavailable matched checkpoints and GPU reservations.

Dataset: existing3600/400 trajectory split and20epoch scratch-training protocol retained. READY and queue manifests are hashed in audit_manifest.json. The environment has x,y,vx,vy proprio, so success need not demonstrate visual state inference.

Evaluation template is existing `conf/adajepa_plan_cem_maze.yaml`: seed100,50 hard goals,horizon25,execute5,max20replans. The template enables encoder adaptation as well as predictor adaptation, unlike PushT predictor-only results; record this distinction rather than silently overriding it. Default/red goal identities must be checked equal before claiming paired effects. Color override uses the wrapper's red particle color. No layout/corruption expansion is authorized here.

When fixed matched checkpoints become available: freeze checkpoint/config hashes; inspect original success/feasibility and hard-goal sampler; run one default/red paired protocol through the shared reservation; verify50 terminal outcomes and completion markers. Then cache true physical trajectories and fit TRAIN-only x/y/vx/vy and navigation/collision probes. Preserve visual/proprio control scores. No raw PushT-vs-Medium RMSE/W2 comparisons. The old planning smoke is not a50-task model evaluation.

|Environment|Training|Available control evidence|Remaining|
|---|---|---|---|
|PushT|Pretrained initialization,seed0,epoch5|Completed default/red/noise/L; probes and bank analyses|Independent training seeds; S6|
|Medium|Scratch,seed0,20epochs planned|Data/planning smoke and partial training only|Fixed checkpoints, paired closed-loop assessment, physical probes|

Twelve proposed command templates are recorded in `medium_evaluation_templates.json`, all blocked on finalepoch20 checkpoints. Success is XY distance<0.5 in the actual wrapper. Templates are not a validated automatic evaluation worker: first resolve configs and persist/verify identical hard-goal tasks before launching.
