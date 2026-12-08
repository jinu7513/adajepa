**December7 deployment priority:** [Legacy C6/C7 fresh deployment first, at a completed-epoch boundary](../research/fresh_deployment_priority_2026-12-07/README.md).24 adaptation-OFF cells registered; one GPU will yield after a validated completed epoch, then the joint fit resumes from optimizer/RNG checkpoint state. Matched S7/C7 now interleaves full-data paired training with deployment before smaller-data fits, with unchanged scope/budget. At registration all3 trainers still ran epoch3; no new deployment success result.

**December7 meeting analysis:** [Residual collapse and recovery](../research/residual_collapse_recovery_2026-12-07/README.md). Existing all16 epoch5 caches show near-constant D1/C1 (~1e-11 state variance); SIGReg arms recover state/temporal variation. C3 remains useful at low scale; C5→C7 improves Red prediction beyond variance recovery. Collapsed-arm entropy rank is precision-sensitive. Matched270-window analysis, separate candidate supplement, existing seed100 deployment, no new GPU/training.

**December7 released Medium recipe correction:** [Actual checkpoint audit and four-model retraining](../research/medium_release_recipe_2026-12-07/README.md). Released SmallResNet,encoder LR5e-4,cos1e-1,batch32,20epochs,decoder ON supersede paper/README guesses. Four CPU-validated seed0×20epoch jobs are now registered and pending. The new D0/D7/S7/C7 recipe-matched cohort is separate from existing Medium and PushT results; no new success rates.

**December6 five-step implementation:** [Execution record](../research/fresh_open_loop_5step_design_2026-12-06/EXECUTION.md). Separate24-cell fresh open-loop job registered behind the full fresh study, cap4 GPU-hours/10GiB. All15 H3 source histories reproduce exactly; native Direct/Residual rollout parity at all5 outputs passed on CPU. One new32-candidate bank start generated,14 deferred to admitted execution. No scientific scores yet; preserve existing jobs.

**December6 authoritative refresh and preservation:** [Rebuilt review](../research/paper_b_review_2026-12-06/README.md). All six Medium fits and100 original-joint deployment cells are complete. D0/D7 seed1 joint fits are complete; three other fits run. Medium/fresh/oracle deployments are queued, not complete. Large-file preservation is explicitly user-authorized via GitHub Releases; never commit weight blobs into Git or copy credentials. Recheck the preservation ledger and live queue before claiming completion.

**December6 authorized oracle pilot:** [S7 Default/Red visual-oracle MPC](../research/oracle_visual_pilot_2026-12-06/README.md) implemented and registered:4 cells ×8 tasks, adaptation OFF, reduced CEM32 candidates/2 iterations, original25-control horizon. CPU replay/configuration and actual checkpoint/replan smoke checks passed; no complete deployment outcomes yet. One exclusive job capped at8 hours/8GiB; existing queue priorities and training preserved. B/C are candidate diagnostics only.

**December6 execution repair:** [Hydra entrypoint fix and preserved failed pilot](../research/deployment_config_repair_2026-12-06/README.md). Medium D0/default failed before rollout; absolute original config paths now pass all54 real entrypoint configuration checks. Existing15 tests pass. Failed pilot is requeued pending an exclusive GPU; other jobs and active training are preserved. Fresh deployment received the same preventive fix. No new deployment result.

**December6 full384D geometry audit:** [Widening versus coordinate reorganization](../research/full384_color_geometry_2026-12-06/GPT_HANDOFF.md). S7 Red/default radius1.219 in PCA3D but1.022 in384D; full pair-distance Spearman0.896. Translation+scale explains38.3% out of fold, Red-oracle orthogonal+scale88.7%. TRAIN-only canonicalization transfers partially; no mapped deployment or causal success claim.128 matched windows/21 trajectories; cache-only, six tests passed.

**December6 partial-modality follow-up:** [Repair visual endpoints while retaining predicted proprio cost, and vice versa](../research/native_anchor_response_2026-12-06/MODALITY_CONTROLS.md). S7 red H1 full native regret: A0.10637, visual-anchor B0.10623, visual-response C0.00491 (reference0). C7 shows the same qualitative contrast. Partial D is not a full latent oracle. All reference controls, full cost-gap errors and D physical sanity checks are recorded; no new inference/deployment.

**December6 predictor-compatibility priority:** [Q, candidate-centered R and fresh-predictor data/update curves](../research/matched_fresh_predictor_design_2026-12-06/METRICS_AND_INPUT_CONTROLS.md) are primary; readouts and deployment remain separate. Three-way V+A/P+A/V+P+A input controls are designed, not registered. Keep the approved36-fit full-input protocol intact; do not leak vision through residual skips or mistake test-only masking for matched retraining.

**December6 native-latent follow-up:** [Visual/proprio/full A/B/C/D with all reference actions](../research/native_anchor_response_2026-12-06/RESULTS.md). S7 red H1 visual native top1 regret is A0.1052, B0.1043, C0.0017 (reference0); reference averaging gives B0.1066/C0.0650. Thus the decoded block-position anchor finding does not generalize to native visual cost. H3 reference sensitivity and adverse oracle repairs are retained. Cache-only original-joint analysis, not fresh-predictor deployment.

**December 6 approved and registered:** [Matched S7/C7 fresh predictor + data efficiency](../research/matched_fresh_predictor_design_2026-12-06/EXECUTION.md):36 fits,24 adaptation-OFF cells (1200 tasks),16 exclusive GPU-hour/40GiB ceiling. New explicit user approval supersedes earlier budget-pending instructions for this scope only. Six CPU tests passed; execution is queued behind existing work, not completed training/deployment.

**December 6 matched fresh-predictor preparation:** [S7/C7 protocol and CPU compatibility audit](../research/matched_fresh_predictor_design_2026-12-06/README.md). All12 legacy snapshots passed native prediction/interface checks; four tiny synthetic CPU CEM checks passed. Proposed same-color main comparison:12 fits, or36 with nested data budgets;24 adaptation-OFF deployment cells. No new training/deployment is queued; explicit compute-budget selection remains pending. Existing cross-color C6/C7 results remain separate controls.

**December6 completed cache analysis:** [Rank origins](../research/rank_origins_2026-12-06/README.md):113 Medium epoch snapshots plus PushT state/action covariance and matched physical probes. Rank can increase as prediction improves; C6→C7 rank reduction persists after TRAIN-color averaging. No new inference/training/deployment. Residual-only epoch onset and independent-seed causality remain unresolved.

**December 6 Medium OOD extension:** [SNP1/SNP5 and one held-out maze](../research/medium_ood_deployment_2026-12-06/README.md) registered as18 additional50-task cells. With default/red:30 cells/1500 outcomes. Existing training is preserved; these are queued evaluations, not completed success rates. SNP keeps the default targets; the alternate maze has its own connected start/goal bank.

**December 6 Medium update:** All six epoch20 training checkpoints are complete and payload-validated. [Default/red deployment is now registered](../research/medium_deployment_2026-12-06/README.md):12 cells ×50 tasks, seed100, original Medium encoder+predictor adaptation and visual-only cost. GPU0/1/2 currently train PushT seed1 D7/S7/C7. Medium deployment is queued, not completed; the D0/default technical pilot gates the other11 cells. This supersedes older C0/C7-running and unregistered-deployment descriptions.

**December 5 H3 magnitude/variance follow-up:** [Cache-only results and figures](../research/h3_magnitude_variance_2026-12-05/RESULTS.md). D7 red response scale is inflated; S7/C7 are close to actual scale, but C6 shows calibration alone is insufficient. Predicted variance has little model-level association with success; common centroid bias and action correspondence are separate. All270 caches verified; no new inference/training/deployment.

**New December5 authorization:** [D0/D7/S7/C7 joint-training seeds0/1/2](../research/pusht_joint_training_seeds_2026-12-05/README.md): seed0 reused,8 new five-epoch fits registered for seeds1/2. This explicitly supersedes the earlier unapproved status for these specific runs; no extra seeds or deployment sweep are implied.

**Latest comprehensive synthesis (December 5):** [14-chapter report with all subsequent analyses, deployment repetitions and research-direction decisions](../research/paper_b_review_2026-12-05/README.md). Use this for the current narrative; older reports retain their original evidence and scope.

**New December5 authorization and registration:** [SNP1/SNP5/L five-seed deployment](../research/pusht_ood_deployment_seeds_2026-12-05/README.md). Existing joint D0/D7/S7/C7, seeds100–104;12 reused +48 new queue cells. Do not register duplicates or confuse these with40 completed default/red cells.

> **Status reconciled December 5, 2026:** [Current results and execution status](../research/CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Paper B — authoritative handoff for a new research session

**December 5 SNP5 / real L extension:** [D7/S7/C7 results, figures and continuation note](../research/snp5_L_action_analysis_2026-12-05/README.md). Completed original-joint H1 CPU analysis. All three retain action-relative latent fidelity; L block-ranking diagnostics benefit more numerically from oracle response than oracle anchor. S7 red anchor dominance is not universal; predictor/readout attribution remains unresolved. No new training/deployment; L has its own replayed states/goals.

**December4 anchor/response factorial:** [Latest results and short continuation note](../research/anchor_response_factorial_2026-12-04/GPT_HANDOFF.md). S7 red H1 block ranking strongly benefits from oracle anchor; combined cost has response/anchor interaction and preserves adverse mixed-readout+9.016[0.248,19.845]. No-contact neutralization does not consistently help; H3 has important counterexamples and bank differences. Cache-only, no new model/deployment. Research question now explicitly links action-conditioned latent prediction to goal-conditioned decisions.

**December4 physical-response follow-up:** [Agent/block readouts, contact strata and action ranking](../research/physical_action_response_2026-12-04/README.md). Same joint H1 bank: S7 red block response is strongly readout-dependent; matched-budget TRAIN-color probe reduces decoded error, with signed cancellation, but does not improve diagnostic ranking. Native visual/proprio/full costs remain separate; no fresh predictor or deployment.

**December4 action-relative follow-up:** [Fixed-history candidate actions, original joint D7/S7/C7](../research/action_relative_response_2026-12-04/README.md). Reused H1 default/red bank: S7 red reference-action response cosine0.831, amplitude0.729, NSE0.345; centered paired NSE0.378 versus shuffle expectation1.544. Supports action-specific visual-response use beyond action-independent temporal prediction on this bank; not block-only dynamics, fresh predictors or planning. No new GPU work.

**Deployment-seed extension (completed, verified December5):** [Existing joint D0/D7/S7/C7, five evaluation seeds](../research/pusht_deployment_seeds_2026-12-04/README.md). User clarified deployment randomness, not training seeds. Eight seed100 default/red CEM ON cells reused;32 new cells for seeds101–104 are now complete, verified against 50 terminal outcomes per cell. See the updated per-seed RESULTS table. No new joint training or fresh-predictor deployment. Recheck live statuses.

**Researcher review package:** [Nine detailed chapters, six new figures and source catalog](../research/paper_b_review_2026-12-03/README.md). Prepared for choosing the next research direction; it adds no experiment queue.

**Latest Medium result (December 3):** [Epoch-20 paired default/red validation](../research/paper_b_predictor_compatible/medium_red_validation/REPORT.md) is complete for D0/D7/S7. Red prediction/copy ratios are 24.12/56.93/3.68, all worse than copy-current. This is CPU latent prediction diagnosis, not CEM. C0/C7/S0 retain GPU reservations. Earlier statements that no fixed Medium checkpoint exists are historical.

**Epoch monitoring:** [checkpoint retention and fixed-cohort latent geometry](../research/paper_b_predictor_compatible/EPOCH_GEOMETRY_LOGGING.md). Active GPU training is preserved; check the live watcher status for captured epochs.

**Mechanism update:** [Completed frozen-predictor analysis](../research/paper_b_frozen_predictor_mechanism_2026-12-02/GPT_HANDOFF.md): weighted readout error decreases in all paired red fits; reduced decoder-error cancellation explains worse decoded physics. CPU-only replay approved and completed; no new training/deployment.

**Continuation update:** See [latest verified status](../research/paper_b_predictor_compatible/STATUS.md) and [completed TRAIN-color readouts](../research/paper_b_predictor_compatible/pooled_readout/REPORT.md). The pooled-readout work marked unrun in the historical snapshot below is now complete for D0/D7/S7/C7; GPU jobs remain reserved and Medium has no fixed checkpoint at the new audit.

Snapshot: December 2, 2026, 18:21 EST (America/New_York). This document consolidates the research direction and operational state; it is not a live dashboard. Start by checking the current branch HEAD and live artifacts. Do not restart experiments merely because an old report calls them pending.

## 1. Research objective and scope

Tentative title: **Beyond Latent Invariance: Predictor-Compatible Representations for Robust Visual World Models**.

Question: Which representation properties enable action-conditioned prediction and useful planning under appearance and dynamics shifts, even when embeddings themselves change with the environment?

The researcher wants a mechanism-oriented explanation, not simply “residual wins,” “cross-window is required,” “higher/lower rank is better,” or an empirical ablation leaderboard. The working hypothesis concerns **task-relevant structure that a predictor can exploit**. It does not assert that useful directions must be the leading variance PCs, that fewer dimensions always help, or that all coordinates need large variance.

Organize evidence into four levels:

1. Distribution geometry: spectrum, effective rank, paired-state shift, centroid offsets and normalized Wasserstein distance.
2. Task/action content: state and transition probes, observed action effects and transfer of physical relations.
3. Predictor compatibility: action-specific direction/amplitude/error, fresh-predictor learning with frozen encoders, and coadaptation alternatives.
4. Decision utility: native candidate ranking/regret, proprio controls and actual closed-loop planning.

Approximate dynamics equivariance under an appearance-dependent transform is a **hypothesis only**. No global, linear, invertible, metric-preserving transform has been established. Distribution matching, effect-span overlap, accurate per-action predictions and good planning are different claims. No new loss, latent split, attention mechanism or architecture is requested now. Do not send an advisor email.

## 2. Repository and runtime map

| Role | Location |
|---|---|
| GitHub | `jinu7513/adajepa` |
| Active Paper B branch | `research/paper-b-predictor-compatible` |
| Paper B worktree | `/home/jinwoo/adajepa-paper-b` |
| Previous public worktree | `/home/jinwoo/adajepa-research-release` |
| Historical research branch | `research/robust-world-models-handoff` |
| Live PushT code | `/home/jinwoo/adajepa-two-track` |
| Analysis workspace | `/home/jinwoo/adajepa-visual-robustness` |
| Live Medium code | `/home/jinwoo/adajepa-point-maze` |
| PushT Python | `/home/jinwoo/.venvs/adajepa/bin/python` |
| Medium runtime | `/home/jinwoo/adajepa-point-maze/maze_python.sh` |
| FACTORIAL_ROOT | `/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16` |
| Live queue | `/home/jinwoo/adajepa-visual-robustness/long_training_20261202` |

Host at audit: **IESuper4**. Paper B implementation commit before this handoff: `8e7874f5f2df113488427f3e1842b9af287a936a`; historical branch baseline: `b382b044e1288e3da70497e12dae257bce391282`. Use current HEAD, not these as a request to reset.

**Important:** public worktrees are not the live training directories. The new S6 runner explicitly imports the live PushT implementation through `ADAJEPA_LIVE_ROOT`, defaulting to the path above. Existing processes do not hot-reload public Git commits. Do not assume changing a public file changes a resident worker. Do not reset dirty live repositories. Weights, datasets, feature caches and private logs are deliberately excluded from Git.

For migration, read [MIGRATION.md](MIGRATION.md). No destination SSH alias/path has been chosen. Preserve original provenance paths and create an explicit mapping on a new server; never rewrite the only recovery copy.

## 3. Read in this order; avoid loading all history

1. Root `AGENTS.md`, this handoff, then the newest applicable `KNOWN_ISSUES.md` entries.
2. [Paper B STATUS](../research/paper_b_predictor_compatible/STATUS.md), [charter](../research/paper_b_predictor_compatible/RESEARCH_CHARTER.md), [experiment matrix](../research/paper_b_predictor_compatible/EXPERIMENT_MATRIX.md).
3. Inspect live queue `REPORT.md`, `dashboard.json`, per-job statuses, processes, GPU locks, actual checkpoint files and completion markers.
4. Open **only the evidence relevant to the next task**:

| Task | Source |
|---|---|
| S6 execution | [S6 protocol](../research/paper_b_predictor_compatible/S6_PROTOCOL.md), `scripts/paper_b_s6.py`, `tests/test_paper_b_s6.py` |
| Medium evaluation readiness | [Medium audit](../research/paper_b_predictor_compatible/MEDIUM_AUDIT_AND_RESULTS.md), `medium_evaluation_templates.json`, live Medium outputs |
| Completed frozen predictor study | `paper_b_predictor_compatible/frozen_predictor_final.csv`, `frozen_predictor_summary.csv`, `audit_manifest.json` |
| S7 failed physical readout | [Predictor friendliness](../research/predictor_friendliness_2026-12-02/S7_C7_PREDICTOR_FRIENDLINESS.md) |
| S7 top PCs under default/red/noise/L | [Short handoff](../research/s7_top_axes_ood_2026-12-02/GPT_HANDOFF.md) |
| Head/tail and score-weight controls | [Head/tail report](../research/head_tail_tradeoff_2026-12-02/REPORT.md) |
| Effect geometry and candidate ranking | [Subspace report](../research/subspace_geometry_followup_2026-12-02/SUBSPACE_MECHANISM_REPORT.md) |
| New joint seeds | [Replication protocol](../research/paper_b_predictor_compatible/SEED_REPLICATION_PROTOCOL.md), `seed_jobs_proposed.json` |
| Paper structure | [Synthesis](../research/paper_b_predictor_compatible/PAPER_B_SYNTHESIS.md), [figure plan](../research/paper_b_predictor_compatible/FIGURE_PLAN.md) |

Do not copy whole large manifests into context. Filter model/color/horizon/rank/metric. Keep a short state note with exact paths, what was actually completed and the next independent action.

## 4. Model definitions and comparison logic

D = default appearance only. S = random default/blue/green, with the same input/target color in each temporal window. C = different input/target training colors. Red is held out from training and zero-shot model selection.

Bits: residual1, inverse2, SIGReg4. Model0 has none; model6 is Direct+inverse+SIGReg; model7 is Residual+inverse+SIGReg. D0 is the main baseline. D0→S0→C0 and D7→S7→C7 examine color coverage/pairing conditional on recipe. D6/S6/C6 versus D7/S7/C7 are matched residual configurations within each appearance regime. D0→C7 changes multiple factors and is not a single-factor causal test.

Existing encoder results use one joint training seed, usually epoch5. Three fresh predictor initialization seeds are **not** three encoder/world-model seeds. Historical S/C color schedules have intended matching marginal support but are not necessarily identical physical-window color assignments.

## 5. Verified operational state at this snapshot

| Work | State |
|---|---|
| Medium D0 | Running GPU1, epoch4/20 |
| Medium D7 | Running GPU0, epoch3/20 |
| Medium S7 | Running GPU2, epoch3/20 |
| Medium C7/S0/C0 | Queued |
| Medium final evaluation | Not run; no fixed5/10/15/20epoch checkpoint found at latest audit |
| Frozen C6/C7×Direct/Residual×init0/1/2 | **12/12 completed**,10,000updates each |
| S7 adaptive OFF default/red | Completed:90% /74% |
| S6 joint training | Prepared, **not started**; ready_waiting_for_idle_gpu |
| S7/C7 matched same-window fresh predictors | Design only, not queued |
| Additional joint encoder seeds | Proposed, not launched |

Medium has mutable `model_latest.pth` while training. This is not evidence of a completed20epoch fit. The researcher initially believed Medium training had finished; the live audit contradicted that. Recheck because this will change.

All three GPUs have active Medium reservations. A momentary0% utilization sample does not make a GPU free. No active job was stopped or restarted. The S6 safe attempt encountered `.shared-eval-gpu0.lock` and returned without training. **No S6 waiting daemon or automatic queue entry was added.** A future session must deliberately retry after checking availability.

## 6. What was implemented versus only prepared

Implemented and tested:

- `scripts/paper_b_s6.py`: isolated manifest/output; actual S7 row copied with only identity/output and residual→direct changed; immutable execution protocol fixes deployment/gate diagnostic toepoch5; shared admission and GPU locks; no-compute-PID check; source/split/target/checkpoint hashes; existing trainer resume; original gate retained; two bounded CEM evaluations; terminal50-task validation; failed partial evaluations preserved.
- `tests/test_paper_b_s6.py`: **5 passed** covering exact configuration delta, output isolation, immutable registration, deterministic color coverage/pairing, bounded scope and fixed-epoch registration. End-to-end interrupted S6 training recovery has not been tested because S6 has no checkpoint yet.
- `scripts/paper_b_audit.py`: source/checkpoint/status audit snapshot; do not hash an actively rewritten latest checkpoint as a stable final model.
- `scripts/paper_b_frozen_summary.py`: three-initialization final means/SD and figure. Those error bars are initialization spread, not population confidence or encoder-training variance.
- `scripts/paper_b_prepare_jobs.py`: creates8 proposed seed-training argument vectors and12 Medium default/red evaluation templates. **It launches nothing.**

Prepared, not validated end-to-end:

- Medium templates need fixed checkpoints, config resolution, identical hard-goal task identities, physical success/feasibility checks, leases and complete-outcome recording before launch. They are not a finished automatic evaluation worker.
- Additional seed argument vectors require explicit budget approval and a fresh duplicate-run audit before execution. Commands alone are not a safe scheduler.
- Pooled-TRAIN-color readouts, new SNP/L action banks and extra noise realizations remain unrun. Do not describe them as completed analysis.

## 7. Findings to preserve, including contradictions

### Existing full-model CEM adaptive-ON success

50 paired tasks per environment, PushT seed0/epoch5. These are not top-k planner results or means across training seeds.

| Model | Default | Red | SNP1 | SNP5 | Real L |
|---|---:|---:|---:|---:|---:|
| D0 |70%|10%|68%|64%|60%|
| D7 |90%|4%|80%|76%|78%|
| S0 |18%|22%|pending|pending|pending|
| S7 |94%|76%|82%|68%|78%|
| C6 |70%|36%|80%|78%|50%|
| C7 |90%|84%|82%|74%|74%|

S7 OFF red74% versus ON76%; C7 OFF80% versus ON84%. Online adaptation is not necessary for substantial red success in these runs, but these small differences do not establish equivalence or no adaptation effect. L changes physical shape/dynamics. One noise realization/task set does not establish general SNP5 fragility or an overall robustness ranking.

### Readout transfer is not information absence

Original128-window/21-trajectory default-trained red block-position RMSE: D7 38.92px, S7 80.51px, C7 15.33px. S7 red-calibrated linear readout on disjoint trajectories reaches28.53px. Translation alone fails; orthogonal/affine maps help S7, but can worsen C7. Red calibration is an oracle diagnostic, not zero-shot correction.384D alignment is underidentified from the small calibration span.

### Top variance axes are not universally sufficient

S7 new270-window/15-trajectory replay cohort, block-position RMSE top16/full: default26.27/10.33, red60.43/75.83, SNP1 27.10/16.27, SNP5 29.50/19.95, L58.29/29.88px. Top16 helps this red probe but hurts the other conditions. Full features improve observed-delta action readout in all five conditions. Projected latent prediction/copy error can be smaller in top16 despite worse physical readouts. Top-k closed-loop deployment is **unmeasured**.

### Span overlap is not action-to-vector correspondence

Default-fitted top16 actual/predicted effect-span overlap: S7 .850, C7 .799. Red per-action response cosine instead favors C7 (.807 versus S7 .731); response NSE .456 versus .628. Similar spans can have wrong action associations, direction or amplitude. H3 native top5 regret S7 .389 versus C7 .405 has an unresolved paired difference on15 starts. Proprio and goal-cost weighting remain material confounds.

### Completed fresh-predictor result: three initializations

All values below are means of3 predictor initialization seeds, same frozen encoders and10k update budget.8192 TRAIN windows/1024 validation windows from21 validation trajectories; common frozen action/proprio path. TRAIN/default physical decoder. Existing predictor training uses cross-color targets, not the proposed shared same-window S7/C7 schedule.

| Encoder / fresh predictor | Default latent/copy | Default block XY px | Red latent/copy | Red block XY px |
|---|---:|---:|---:|---:|
| C6 Direct |.370|15.32|.695|20.99|
| C6 Residual |.449|16.49|.610|27.62|
| C7 Direct |.082|9.37|.146|11.93|
| C7 Residual |.071|7.83|.100|14.21|

Red residual lowers latent error but worsens physical decoding for both encoders in all3 initializations. Default residual helps C7 and hurts C6 in all3. C7's advantage is not confined to its original coadapted predictor under this tested protocol. However, physical decoder transfer and model-specific targets remain limitations; no new planner superiority follows.

## 8. Authorized work and approval boundaries

Already authorized:

- Existing Medium six-model seed0×20epoch queue; let it continue.
- Existing12 frozen-predictor fits; already complete, do not repeat.
- **One bounded S6 seed0 five-epoch fit** and initial default/red CEM ON,50 tasks each. No new approval is needed to run it safely when a GPU is free.
- Read-only audit, CPU/cache diagnostics, reporting and preparation of Medium evaluation for actual available matched checkpoints.

Not authorized to auto-launch:

- Eight added joint-training fits for D0/D7/S7/C7 seeds1/2.
- Six added matched S7/C7 fresh residual fits using a common same-window schedule.
- S6 GD/OFF/SNP/L expansion or an unrestricted new deployment/architecture sweep.

The explicit user Paper B handoff requires a compute estimate and approval for heavy additions beyond bounded S6. Existing broad historical “use idle GPUs” messages do not erase this newer scope. Do not ask again about work already authorized.

Rough budget notes: config-file→epoch5 checkpoint timestamp spans are D0 15.3h,D7 22.9h,C7 23.6h,S7 22.8h. These are wall-span proxies including I/O/possible interruptions, not audited active GPU hours. Eight extra fits suggest about169 single-GPU-equivalent wall-hours; the provisional170–220GPU-hour planning allowance needs validation on an approved pilot and excludes deployment. Storage allowance96GiB is conservative, not measured expected usage. S6 may take about20–30h plus evaluation. No guaranteed finish time.

## 9. Recommended next session order

1. Confirm Paper B branch/current HEAD and working-tree status; inspect live queue/processes/leases/checkpoints. No global restart, kill or duplicate workers.
2. If a GPU is safely free, attempt the bounded S6 command below. If occupied, complete useful CPU work rather than polling or preempting.
3. **Best available CPU follow-up:** default-only versus pooled TRAIN default/blue/green readouts, with one default-fitted PCA basis, grouped physical-trajectory CV and paired-color identities kept in the same fold. Start S7/C7 (add D0/D7 if their common caches support it). Red remains evaluation-only. Include training-budget controls so3×color samples do not masquerade as a pure coordinate effect. Distinguish state, observed motion, rotation and action; primary full/top16, other fixed ranks descriptive. Write the protocol before computing; reuse existing default and red-oracle results with their cohort labels.
4. When Medium fixed checkpoints exist, resolve/validate its actual CEM template and paired hard goals before assessing models. The template enables encoder and predictor adaptation; PushT reference evaluations use predictor-only adaptation. The Medium success criterion is XY distance<0.5; record physical trajectories and proprio contribution. Do not silently change protocol to match a favorable outcome.
5. Review explicit budget choices for independent joint seeds and the matched S7/C7 predictor experiment. Neither has been launched. Keep additional encoder-seed uncertainty separate from task bootstrap and noise-pattern variability.
6. Publish completed results, negative findings and unresolved questions separately; update handoff pointers instead of rewriting historical evidence.

Safe S6 command on the current host:

```bash
/home/jinwoo/.venvs/adajepa/bin/python /home/jinwoo/adajepa-paper-b/scripts/paper_b_s6.py --run --gpu 0
```

Use an inspected GPU0/1/2. The runner exits waiting if locks/PIDs indicate use; it is not a resident waiting service. Status/output: `FACTORIAL_ROOT/paper_b_s6_seed0/S6`. Failed partial evaluations are retained and require inspection. Do not delete their logs just to make a retry pass.

## 10. Measurement and workflow traps

- Exclude invalid counterfactual color-v1, stale pose-v3 and legacy renders; use audited exact-pose-v4 or later validated caches. A directory namedv1 may instead contain valid closed-loop deployment: audit the protocol, not only the name.
- Keep128-window/21-trajectory,270-window/15-trajectory,15-start candidate and1024-window frozen-study cohorts separate. L replay labels/motion distribution differ from T.
- Native visual+proprio weighting is the main planner; projection/reweighting is a changed metric. H3 excludes exact-goal candidate; H1 only7/15 starts feasible.
- Predicted action decoding is not evidence that action is independently represented: action is predictor input.
- Effective rank definitions, centering, numerical rank and denominator must be explicit. PCA energy fraction is not information fraction. Bootstrap by physical trajectory/start/task, not frames or candidate pairs.
- Fixed-target latent losses can disagree with physical usefulness; different encoders' losses are not a common semantic scale.
- Do not present red calibration, best-looking red k, changed goal weights or checkpoint selection as zero-shot robustness.
- S6 tests verify targeted logic/configuration, not an already completed training/evaluation. Medium JSONs are templates; seed JSONs are proposals.
- Preserve active jobs, original gates, invalidated records, private data and checkpoint hashes. Do not send messages/emails on the researcher's behalf.

## 11. What the researcher expects in replies

Use Korean for discussion and English for repository reports. Be direct about what is completed, currently running, blocked by resources and only proposed. Keep D0 and adverse results visible. Explain implications without turning hypotheses into facts. Make routine reversible progress autonomously; request approval only for the explicit additional compute budgets or truly missing decisions. Do not imply a prepared command has been executed or a new chat has already taken ownership of a queue.
