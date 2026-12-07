> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

**December6 metric-priority clarification:** [Q/R learning curves and proposed proprioception input controls](METRICS_AND_INPUT_CONTROLS.md). The approved full-input study is unchanged. Visual-only/proprio-only inputs require matched retraining; residual skips and the394D versus384D training target must be controlled. Additional input-ablation training is not registered.

**December 6 authorization update:** The user approved the data-efficiency-inclusive scope:36 fits at nested1024/4096/8192 windows and24 full-data adaptation-OFF deployments, capped at16 exclusive GPU-hours and40GiB. The bounded serial study is now registered behind existing queue work. See [execution details](EXECUTION.md) and [registration snapshot](registration.json). No new GPU result exists yet. Earlier budget-pending statements describe the preparation snapshot.

# Matched S7/C7 frozen encoder → fresh predictor → OFF deployment

Prepared December6. **No new predictor training or deployment is registered.** CPU compatibility has been checked against all12 existing C6/C7 fits. This is a concrete proposed execution scope; the earlier explicit fresh-training budget boundary remains in force pending selection of the scope below.

## Main question and comparisons

Does the same predictor learn accurate action-conditioned dynamics more efficiently from S7 or C7 visual features, and does that transfer to native closed-loop planning under red appearance shift? Keep prediction and action-response fidelity primary; use ranking/regret and deployment as downstream validation.

The primary comparison is S7 versus C7 **within each fresh predictor mode**, with the same frozen common action/proprio paths. Existing C6/C7 cross-color-trained fresh predictors remain a separate control. Their weights cannot fill the C7 cells of the new same-color protocol. The original C7 feature cache can be reused after its hashes and identities are checked: encoded examples are not themselves trained predictors.

## Fixed training recipe

- Frozen original joint seed0 epoch5 S7 and C7 visual encoders; original checkpoint/config identities in audit.json. These are not new encoder-training seeds.
- One common frozen action encoder and proprio encoder from the original released reference checkpoint. Never substitute the original joint model's corresponding modules. Raw proprio has4 channels; embeddings are visual384 + proprio10 + action10 =404. Loss covers394 visual/proprio coordinates; action-output coordinates are excluded and candidate actions are reinserted during rollout.
- Fresh identical ViT predictor architecture:depth6,heads16,MLP2048,dropout0.1. Predictor initialization/dropout seeds0/1/2; initialization parameter hashes match across encoders and modes for each seed. Direct and Residual have the same raw network but different initial prediction functions; residual adds the input state, so equal parameter initialization is not equal functional initialization.
- History3, frameskip5, three teacher-forced next-state slots. Primary one-step evaluation uses the final slot. H3 action-response evaluation is autoregressive, not teacher-forced H1 relabeled as H3.
- Same physical window indices, normalization and color sequence across encoders/modes/seeds. Input and target use the **same** independently sampled TRAIN color per window:default/blue/green. Red is never in training, hyperparameter selection, checkpoint selection or data-budget selection.
- AdamW, learning rate5e-4, weight decay0.01, batch32, bf16, fixed10000 updates, no encoder/action/proprio optimizer entries. Log/checkpoint updates0,100,300,1000,3000,10000. Deploy only update10000, all seeds; never the best red checkpoint.
- Keep sample-order/color RNG separate from initialization: fixed schedule seed20261206 shared across predictor initialization seeds and encoders/modes. Dropout remains tied to predictor seed. Existing legacy study varied the schedule with seed; retain that protocol difference.

## Two bounded scopes for selection

|Scope|Distinct training-window budgets|New predictor fits|OFF deployment cells|New deployment tasks|
|---|---|---:|---:|---:|
|Core comparison|8192|2 encoders ×2 modes ×3 seeds =12|12 fitted models ×2 colors =24|1200|
|Core + actual data efficiency|1024,4096,8192, nested|2 ×2 ×3 ×3 =36|Only the8192-window fits:24|1200|

The audited full cache has8192 distinct (dataset-episode,start) tuples and8192 distinct dataset episode indices. Nested indices have been prepared from a fixed permutation; they are common across all fits. Validation retains the existing1024 windows from21 held-out trajectories, with identical physical tuples across colors/models. Do not equate row-level uncertainty with trajectory independence.

Update curves at fixed8192 data measure optimization efficiency, not genuine data efficiency. The nested-data option measures performance versus the number of distinct available physical windows at fixed optimization budget, while separately reporting32×updates sample presentations. This still uses one nested subset realization, conditional on encoder seed0 and shared pretraining; it does not estimate encoder-seed or dataset-resampling variation.

## Prediction and mechanistic evaluation

At fixed checkpoints, measure default/red final-slot visual MSE, prediction/copy and prediction/target-variance ratios. Report actual state/response variance alongside ratios to expose small denominators. Keep visual and proprio errors separate. Frozen latent targets allow within-encoder learning curves; normalization does not create a common semantic scale across encoders.

Reuse the existing15-start/32-candidate H1 and H3 simulator banks. Histories, past actions, proprio and physical starts are identical across candidate actions; only future controls vary. Reuse audited visual endpoint targets when encoder identity matches, but **re-encode all action/proprio history and goal paths with the common frozen modules**. Joint-cache auxiliary coordinates are not compatible input by default. Candidate-history feature materialization is part of the new preparation, not an already completed fresh action-response evaluation.

Primary fixed-history metrics: centered response cosine, NSE, amplitude ratio and per-action magnitude error, plus action-shuffle and zero-response controls. Distinguish common endpoint/centroid error from candidate-relative response. Keep H1/H3, visual/full cost, agent/block/angle readouts and contact regimes separate. H3 exact-goal candidate0 may enter response statistics but is excluded from primary ranking, following the existing bank contract.

Use identical TRAIN-only physical readout protocols and retain the readout error on actual endpoints beside the error on predicted endpoints. Default-only transfer and within-TRAIN-color accessibility are different diagnostics. No red-calibrated decoder is counted as zero-shot. Rank/appearance/transition geometry are explanatory variables, not objectives selected after red results.

## Adaptation-OFF deployment

Reuse native PushT CEM:seed100,50 matched segment tasks per color,200 candidates,top30,10 iterations,horizon25 controls,execute5,max20 replans,one initial observation. The predictor supports variable history length1–3; the initial deployment history is shorter than the training history, as in the joint reference protocol. Retain native visual+proprio goal cost (alpha1,base2,staged), action reuse and normalization. This differs from Medium's visual-only objective.

Set adaptation steps0 and learning rate0, with encoder adaptation disabled. The native AdaJEPA wrapper may retain finetune_predictor=true as an API flag, but zero steps means no optimizer update. Assert state hashes unchanged across deployment. Package the chosen frozen visual encoder, fresh predictor and common frozen action/proprio modules in an isolated model directory; the config's forward_mode must match the fresh predictor, not the source encoder's original joint predictor. Missing decoder modules must be omitted from serialized payloads, not saved as decoder=None.

Original joint S7/C7 OFF references have been audited:all four settings/physical-target hashes match;50 terminal outcomes per cell. S7 default/red45/37 successes, C7 default/red39/40, each out of50. Reuse them as references, not new jobs. They keep their original joint action/proprio interfaces and larger/different training budget; a fresh-versus-joint difference therefore does not isolate coadaptation causally.

Report success, physical goal distance and per-regime outcomes. Aggregate predictor-seed variability separately from matched task/trajectory uncertainty. No extra evaluation seeds, online adaptation-ON or visual-only-input ablation are included initially. Visual-only scoring alone is not a visual-only predictor.

## Measured costs, provisional ceilings and admission

Existing12 cached10000-update fits took1.325 exclusive-GPU wall-hours in total (roughly6.4–6.8 minutes each). The old two-encoder cache build took243 seconds. Existing50-task adaptive-ON PushT cells took0.113–0.292 hours each, median0.167; these are planning estimates for OFF, not measurements of the new models.

Core: training roughly1.3h plus deployment roughly2.7–7.0h, plus new S7 cache, candidate-history materialization and validation. Proposed overall ceiling:12 exclusive-GPU hours, storage25GiB.

Nested data: training roughly4.0h plus the same deployment, plus preparation/validation. Proposed overall ceiling:16 exclusive-GPU hours, storage40GiB. Each predictor snapshot is about76MiB and optimizer-resume checkpoint228MiB; intermediate snapshots make storage material.

These are budget ceilings, not guaranteed runtimes or completion times. A bounded100-update GPU pilot must validate memory, runtime and frozen hashes before remaining training; pilot work is reused where resume is validated or explicitly accounted for. Admit through the shared queue and budget ledger, preserve partial/failed results, and stop expansion at the approved ceiling. First technical OFF deployment gates the rest regardless of success rate. No existing Medium, OOD or PushT joint job is preempted or reprioritized without an explicit scope decision. No new registry is written by this preparation.

## Completed versus remaining

Completed:12 legacy checkpoint/step/hash audits; common-interface hash verification; native prediction parity at history1 and3 for all12; four small CPU CEM code-path checks on synthetic normalized inputs; one exported-model native loader roundtrip; S7/C7 fresh initialization parity; original joint OFF outcome/settings/target audit; nested training-row specification.

Not completed:matched S7 caches, new predictor training, real fresh-predictor counterfactual evaluation, full-budget GPU CEM validation, fresh closed-loop deployment and budgeted queue worker. CPU smoke uses8 candidates,one iteration and synthetic observations with no simulator; it is interface evidence, not planning performance. New execution awaits a concrete budget/scope choice.
