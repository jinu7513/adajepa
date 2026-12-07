> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# S7 visual-oracle closed-loop pilot

## Question and scope

Does replacing the visual predictions scored by the native planner with simulator-derived visual latents improve physical control, while retaining its predicted proprioception? This is a simulator-assisted diagnostic, not a deployable method, a fresh-predictor study, or a claim that latent prediction accuracy alone determines task success.

Use the original S7 joint encoder/predictor, training seed0, fixed epoch5. Default and Red share eight preselected physical task segments and episode RNG seeds. Selection is fixed by evaluation seed100, before inspecting outcomes. Each color runs A (original prediction) and D (actual visual path, predicted proprio path). Adaptation is OFF. No additional model training, D7/C7 expansion, or B/C closed-loop sweep is registered.

## Search budget and time units

This is a **reduced-search pilot**:32 CEM candidates,2 optimization iterations,top5, compared with the usual200/10/top30. A and D share these settings. Horizon remains25 simulator controls, execute5 controls per replan, maximum20 replans. The native workspace divides horizon and executed controls by the checkpoint frameskip5: actual predictor horizon5 and execute1 model step. The control budget remains100 simulator controls. Do not multiply the configured horizon25 by frameskip again.

The native staged objective, alpha1,base2, remains unchanged. Its first phase scores the terminal endpoint and its later phase scores the weighted path. All predicted visual times are replaced in D; the observed initial timestep remains identical. No proprioceptive target, recursive predictor context, internal rollout latent, or executed action is directly corrected. The oracle affects CEM scoring and therefore subsequent sampling, action selection and visited states. Identical task/seed pairing does not imply identical candidate banks after policies diverge.

## Oracle construction and isolation

A separate PushT environment starts from the same original episode seed/state and replays the entire executed action prefix followed by each candidate sequence. This matches the native MPC evaluator's full-prefix replay semantics, avoiding the incomplete-state problem of setting only the current pose. Model-time observations are sampled at the same frameskip boundaries and encoded by the same frozen encoder. Rendering color and task shape match the original environment.

For **every queried candidate**, the replayed current visual/proprio inputs must match native MPC feedback before encoding future observations. A failure stops the job. Oracle queries run with Python, NumPy and Torch RNG state restored afterward. The actual environment is never used for candidate oracle queries. Model weight hashes must be unchanged after planning.

## Stages and gates

1. CPU preflight:16 recorded replay cases (eight per color), independent-environment state/pixel equality, preservation of the reference environment, and an additional stationary-block control. Record target state and render hashes before deployment.
2. Actual native CEM candidate diagnostic for each color: first task, first candidate batch, native horizon. Save A/B/C/D visual scores, candidate actions, actual/predicted visual paths, predicted proprio, physical endpoints and query time. B/C use candidate0, the current CEM mean; this reference is predetermined. This is a selection diagnostic, not a complete rollout. Each must pass before closed-loop evaluation.
3. Paired A/D closed-loop runs:8 tasks per color/arm,32 total episodes. All native terminal outcomes and the final physical trajectory replay must agree. No success-based gate or Red hyperparameter selection.

B uses `z0 + (pred_i-pred_0)`; C uses `pred_0 + (z_i-z0)`. These are scored with unchanged predicted proprio. Reference sensitivity is not resolved by this small pilot; the existing all-reference fixed-bank findings remain necessary context.

## Admission and stop rules

One serial job, family fresh, priority11000 (after the existing fresh study priority10000 and other eligible queued work). It requires the resident queue's parent PID, GPU assignment and exclusive lease. No existing job or priority is changed and no worker is restarted. It may run on another free GPU while an earlier job is still running; priority is admission order, not a completion dependency.

Maximum8 exclusive GPU-wall-hours and8GiB of outputs. The supervisor terminates only its own child process group at the time/storage guard, preserving partial results. Completion requires all four cells, validated inputs and terminal replay agreement. A budget stop or technical failure is not a completed/zero-success experiment and is not automatically retried.

## Interpretation and expansion

D is a **partial oracle**: proprio remains predicted. A/D success differences measure the policy effect of this particular intervention at this reduced search budget. They do not estimate an independent contribution of an error component, prove an upper bound on success, establish encoder-seed generalization, or identify latent goal geometry as the unique residual bottleneck.

Eight paired tasks per color are feasibility evidence, not a powered comparison. Report task-level outcomes and failure cases, not a decisive ranking. Existing full-budget success rates are context only. More models, full-budget search, B/C deployment, alternate references and non-oracle corrections require a separate decision after this pilot.
