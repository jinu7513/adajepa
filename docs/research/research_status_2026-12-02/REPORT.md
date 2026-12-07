> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Research progress: appearance robustness and predictor-usable latent structure

Evidence cut: **2026-12-02 14:17 America/New_York**. Scheduling notes are updated separately below. This is an AdaJEPA research extension, not authorship of the original method. All published outcomes are distinguished from unfinished work and hypotheses.

## Research question and current interpretation

The project asks what makes a visual latent world model useful for choosing actions when appearance changes. The most informative comparison now begins with **D7→S7**, which adds training color diversity while keeping source/target color the same within a window. **S7→C7** then measures the additional effect of different-color source/target pairing. Residual prediction, inverse-action learning, SIGReg and online adaptation are interacting mechanisms to investigate.

The current evidence supports studying **task information, its stability across appearance, and its use by the predictor together**. Neither low latent MSE, high rank, low rank, invariance alone, nor retaining a fixed number of high-variance PCs explains all results. The claim is not that every latent coordinate needs large variance, nor that smaller rank is universally preferable.

The latest frozen-target experiment makes this more concrete: after fixing an encoder, adding a residual predictor can lower latent prediction error while worsening red block-position prediction. Thus the moving-target problem during encoder learning is important, but it is not the only reason latent loss and physical usefulness can disagree.

## 1. Completed work and what remains

|Workstream|Verified status at the evidence cut|
|---|---|
|Original D0…D7/C0…C7 training|16 fixed epoch5 checkpoints; original gate decisions preserved|
|Original16 default/red, CEM/GD, adaptive ON|64/64 evaluation cells complete|
|Original16 SNP1/SNP5/L, CEM adaptive ON|48/48 complete|
|Extended planner/adaptation matrix|136/320 seed0 cells complete; historical registry also contains80 deferred seed1 cells, hence136/400 overall|
|Same-window S0/S7 default/red CEM/GD ON|8/8 complete; S7 GD red newly finished37/50|
|S7 SNP1/SNP5/L CEM ON|3/3 complete|
|Unique completed deployment cells in this consolidation|147; reused results counted once|
|Frozen C6/C7 encoder × fresh Direct/Residual|Five of12 fits complete: all four initialization-seed0 fits plus C6 Direct seed1; remaining fits queued|
|Medium maze D/S/C0,7|20epochs each registered; training in progress, no completed Medium robustness claim|
|S7 CEM OFF default/red|Running exclusively on GPU2; interrupted resource trial excluded|
|C7 encoder-only / encoder+predictor adaptation|20 new cells remain queued; existing OFF/predictor cells reused separately|
|PCA, spectrum, W2, head/tail, physical/action probes|Completed frozen-cache studies linked below; protocols/cohorts differ|

A “cell” is one model/training seed/environment/planner/adaptation setting with50 tasks. Counts are not numbers of trained models. The previous extended-matrix report showing107 was stale: resolving completed source evaluations produced136 without rerunning them. The80 additional PushT seed1 evaluation cells still wait for deferred full encoder training. Fresh-predictor initialization seeds do **not** fill that gap.

## 2. Model map and deployment results

D: default appearance only. S: random training color, same for input and target in each window. C: different random input/target colors. Training colors are default/blue/green; red is held out. Component bits are residual1, inverse2, SIGReg4: model0 has none, model4 has SIGReg, model5 adds residual, model6 adds inverse, model7 has all three.

All percentages below use50 paired tasks, training seed0, epoch5, **CEM with predictor-only online adaptation ON**. The original effective-rank gate was not rewritten; failed-gate models were evaluated under the previously authorized fixed-checkpoint comparisons. Actual zero success is distinguished from missing evaluation.

|Model|Default|Red|SNP1|SNP5|L|
|---|---:|---:|---:|---:|---:|
|D0|70%|10%|68%|64%|60%|
|D1|0%|0%|0%|0%|0%|
|D2|66%|4%|70%|70%|46%|
|D3|52%|22%|54%|50%|50%|
|D4|52%|2%|48%|46%|46%|
|D5|76%|12%|76%|66%|62%|
|D6|70%|10%|52%|54%|54%|
|D7|90%|4%|80%|76%|78%|
|C0|70%|46%|70%|58%|60%|
|C1|2%|2%|2%|2%|0%|
|C2|70%|54%|76%|68%|54%|
|C3|56%|56%|40%|38%|54%|
|C4|50%|40%|50%|60%|40%|
|C5|64%|58%|66%|66%|44%|
|C6|70%|36%|80%|78%|50%|
|C7|90%|84%|82%|74%|74%|
|S0|18%|22%|pending|pending|pending|
|S7|94%|76%|82%|68%|78%|

![Deployment overview](figures/deployment_overview.png)

S7's red success76% versus D7's4% is strong evidence that same-window color exposure can support robustness **in the full model7 setting**. The matched-task difference is+72percentage points, conditional95% bootstrap interval[60,84]. S0's poor default performance prevents the broader claim that domain randomization alone is sufficient for every configuration.

C7 red84% versus S7's76% has a paired difference+8pp, interval[−2,18] in this10,000-resample export. This is consistent with either a modest benefit or no clear advantage at the available sample size; uncertainty is not proof of equivalence. Earlier bootstrap exports can differ by a few points at discrete percentile endpoints. S7 already demonstrates that cross-color pairing is not necessary for useful red performance in this setup.

S7's newly completed GD result is default44/50(88%), red37/50(74%). CEM/GD use different optimization budgets and are not compute-matched. SNP settings specify the existing salt/pepper sampling protocol, not an exact total fraction of changed pixels. L changes object geometry and physical interactions, so its success is not a pure color/appearance-invariance result.

## 3. Residual × inverse: real but conditional interaction

We recomputed the additive success-probability interaction:

`[residual gain with inverse] − [residual gain without inverse]`.

This compares0/1/2/3 when SIGReg is absent and4/5/6/7 when it is present. Red CEM ON results:

|Family|SIGReg|Residual gain without inverse|Residual gain with inverse|Interaction, paired95% interval|
|---|---|---:|---:|---:|
|C|No|−44pp|+2pp|+46pp [26,66]|
|C|Yes|+18pp|+48pp|+30pp [6,56]|
|D|No|−10pp|+18pp|+28pp [12,46]|
|D|Yes|+10pp|−6pp|−16pp [−30,−2]|

![Residual/inverse interaction](figures/residual_inverse_interaction.png)

There is a meaningful conditional pattern in C4…C7, but not a universal positive residual–inverse effect. D4…D7 gives the opposite red pattern. Moreover, C0…C3's large positive interaction is partly driven by C1 failing: adding residual to C2 changes red54→56%, only+2pp. A large difference-in-differences is not automatically a large useful improvement of the combined model.

These are50-task paired bootstrap intervals, one encoder-training seed, with no multiplicity correction. They describe interaction on the additive success scale, not a demonstrated mechanistic coupling in latent space. All conditions/planners are retained in `residual_inverse_interactions.csv`, including negative examples.

## 4. How much is online adaptation responsible?

Completed CEM controls:

|Model / environment|OFF|ON|ON−OFF, paired95% interval|
|---|---:|---:|---:|
|C7 default|78%|90%|+12pp [2,22]|
|C7 red|80%|84%|+4pp [−6,16]|
|C7 SNP5|76%|74%|−2pp [−10,6]|
|C7 L|72%|74%|+2pp [−4,8]|
|C5 red|64%|58%|−6pp [−16,4]|
|C6 red|24%|36%|+12pp [−2,26]|
|D7 red|8%|4%|−4pp [−10,0]|

C7 is already strong on red with adaptation OFF. Its red performance cannot be attributed entirely to online adaptation. Adaptation helps some conditions and is uncertain or adverse in others. Comparing C7 OFF80% against C0 ON46% or D0 ON10% is useful descriptively, but changes several training factors simultaneously and does not isolate one component.

S7 OFF is running and still needed to interpret its adaptation gain; no partial trial outcome is substituted. C7 encoder-only/both controls also remain unfinished. Full completed controls are in `deployment_cells.csv` and `paired_deployment_contrasts.csv`.

## 5. New result: frozen encoder × fresh predictor

All four initialization-seed0 fits completed10,000 updates on the same8192 training windows, with1024 validation windows from21 trajectories. Visual encoders C6/C7 are frozen. Action/proprio encoders come from the same frozen reference. Fresh predictors share initialization, batch indices and cross-color sampling schedule within seed; their hashes/digests were verified. Both variants optimize the same native visual+proprio objective. Direct predicts the next latent; residual adds its predicted increment to the input visual/proprio coordinates.

Physical values below decode predicted latents through a per-encoder ridge readout fitted on TRAIN/default. The readouts and target representations differ across encoders; raw latent losses are not calibrated common-task errors across C6/C7. Within an encoder, targets/readout are fixed across the Direct/Residual comparison.

|Frozen encoder|Fresh predictor|Default prediction/copy|Red prediction/copy|Default blockXY RMSE|Red blockXY RMSE|
|---|---|---:|---:|---:|---:|
|C6|Direct|.371|.688|15.48px|22.15px|
|C6|Residual|.432|.585|16.58px|28.15px|
|C7|Direct|.078|.143|9.49px|12.00px|
|C7|Residual|.074|.104|7.83px|14.36px|

“Prediction/copy” means visual next-latent MSE divided by the MSE of copying the current latent as the next latent, evaluated within the same color. Below1 beats copying. It is not a deployment success percentage. A small ratio can still misallocate error onto physically important directions.

![Frozen predictor learning curves](figures/frozen_predictor_learning.png)

Two observations matter:

- **C7's encoder supports a fresh Direct predictor well.** Its useful behavior is not restricted to retaining the original trained residual predictor. This is consistent with a contribution from the representation learned during joint residual training. One original encoder seed and encoder-specific readouts limit the causal/general claim.
- **A lower latent loss does not guarantee a better physical prediction even with fixed targets.** On red, switching Direct→Residual lowers prediction/copy for both encoders, yet worsens blockXY RMSE in both. For C7, .143→.104 accompanies12.00→14.36px. In default C7, residual improves both measures. Thus the discrepancy depends on domain and error direction, not just target drift during encoder training.

Shuffling the final action input raises red prediction/copy to1.438/1.191/1.682/1.657 for the four rows respectively. This supports action-dependent predictive use under this perturbation; it is not an inverse-head reconstruction score or a complete causal-control test.

Readout controls are in `readout_references.csv`: C6/C7 encoded-target red block errors25.21/13.77px, current-latent-copy errors29.52/19.37px. Encoded-target readout error is **not a strict lower bound** on predicted-latent readout error; the encoder plus linear decoder can be noisy, and predicted latents can move decoded values toward the physical target. These controls help distinguish decoder accessibility from predictor error.

C6 Direct initialization-seed1 has also finished; its rows are included in the raw tables. The other seed1/2 combinations are still queued, so there is no second complete four-cell replication yet. Do not present the first four fits as replicated encoder-training evidence. No new predictor checkpoint has been assessed in closed-loop MPC here.

## 6. Geometry evidence and limits

The earlier [Wasserstein study](../color_wasserstein_2026-12-02/README.md) finds full-dimensional default/red state W2 normalized by default training radius of D7 **1.110**, S7 **.957**, C7 **.183**. C7 is more invariant, but S7 can plan usefully despite substantial latent shift. Distribution rematching can hide mismatched physical states; paired-state distances and mean-offset controls remain essential.

The [head/tail study](../head_tail_tradeoff_2026-12-02/README.md) finds that C7 head16 captures77.35% of default state variance, while red block-position readout errors are **47.01px head,69.96px tail,15.33px full**. Observed displacement and action readouts also benefit from both. This supports complementary content outside the leading PCs; rotation is a weaker/negative example. In S7, full default-trained physical readout transfers poorly to red, while full action readout remains useful.

A search over state/actual-effect/predicted-effect bases, six split points, and nine head/tail score coefficients did **not** yield reliable held-out C7/S7 candidate-selection improvement. Dimensional fraction, energy fraction, and goal-score coefficient are different ratios. There is no established universal top-k or70:30 rule.

The [subspace mechanism study](../subspace_geometry_followup_2026-12-02/README.md) shows C7 improves action-relative response fidelity in the corrected candidate bank. It also proves that one-step orthogonal output projection and projected-goal scoring have identical fixed-start rankings, so they must not count as two independent causal tests.

Keep cohorts separate:256train/128val-window geometry probes,15-start candidate banks, historical864/270-window replay readouts, and the new8192/1024-window predictor study are different protocols. Neither low-dimensional plots nor a cross-study ranking by differently normalized MSE establishes the mechanism.

## 7. GPU scheduling: measured sharing, heavy CEM kept exclusive

The user authorized concurrent lightweight evaluations where resources permit. Before the trial,26 samples over50seconds measured GPU0 GD deployment at **12.6% mean utilization,14% peak,793MiB peak memory**. Medium GPU1 peaked at97%; frozen-predictor GPU2 averaged14.5% but was already executing its registered sequence.

One S7 OFF CEM evaluation was started alongside the known GPU0 GD pipeline, with a two-evaluator limit and a separate admission lease to prevent the training queue from racing startup. The GD pipeline completed normally, including its existing probe. CEM showed much larger demand: observed peaks100% utilization and5175MiB total memory. The38-sample trace averaged77.2%, but mixes the initial overlap and later CEM-only period; it is **not a controlled throughput benchmark**.

The first utilization guard was overly broad: it still applied after the GD peer had finished, and stopped the remaining CEM evaluator. This was corrected so the sustained-utilization rule applies only when another GPU compute process is present; the memory limit remains unconditional. The interrupted default attempt is archived under `default_shared_interrupted_1410`, with no completion marker and no success-rate contribution. It was not an OOM or a model result.

During that interval GPU0 correctly acquired its released reservation and began authorized **Medium D7** training. That active training was preserved. The same two S7 OFF cells are now running as `priority_s7_cem_off`, using an **exclusive GPU2 reservation before the next frozen fit**. No additional evaluation budget, checkpoint change, or target change is involved. Existing GPU1 Medium D0 and GPU2 predictor fitting are preserved.

Operational policy: keep CPU/cache analysis concurrent; consider measured low-load GD/probe sharing with a bounded lease; do not assume CEM or encoder adaptation is lightweight from another planner's utilization. No general throughput speedup is claimed by this short trial. Six resource/admission tests pass, including the corrected solo-process case. Live state is in `${ANALYSIS_ROOT}/long_training_20261202/REPORT.md`; this document is a snapshot.

## 8. Paper direction and next decisive checks

A defensible working title is **“Appearance robustness through predictor-usable latent structure.”** The present study is an empirical/mechanistic investigation; it has not yet established a new training objective that improves robustness.

A coherent paper sequence is:

1. Show the appearance failure and controlled D/S/C comparisons, including S0 and D7 as counterexamples to universal explanations.
2. Demonstrate conditional component interactions and adaptation controls; avoid claiming residual+inverse is always beneficial.
3. Show that global geometry and latent MSE do not fully predict physical usefulness: preserved tail content, readout-transfer failures, and the new fixed-target loss/physics disagreement.
4. Use the frozen-encoder×fresh-predictor study to test whether the encoder organizes useful information and which predictor can exploit it. Report all initialization seeds, learning curves, shared controls and negative cases.

Next, finish the registered seeds and S7 OFF controls. Then compare default-only versus pooled TRAIN-color physical readouts while holding the PCA basis fixed, followed by contact/motion-conditioned readouts and error-direction analysis. These would distinguish inaccessible information from appearance-dependent decoding, and physically important errors from nuisance errors. They have not been run in this report. Any new loss or architecture should be selected using training validation and tested on new trajectories/seeds, rather than fitted to the current red heatmaps.

## Audit and navigation

- `snapshot_manifest.json`: exact source hashes, capture time and completion counts.
- `deployment_cells.csv`, `deployment_task_outcomes.csv`, `completion_identities.json`: all registered/current cells, paired outcomes for completed cells, and source markers. Every counted deployment has50 matched outcomes.
- `residual_inverse_interactions.csv`, `paired_deployment_contrasts.csv`: all calculated contrasts,10,000 paired-task bootstrap draws, no multiplicity correction.
- `frozen_predictor_completed.csv`, `frozen_predictor_learning_curves.csv`, `frozen_fit_completion.json`: completed/interim distinction, initialization/schedule identities, and checkpoint rehash verification.
- `gpu_baseline_summary.json`, `gpu_cohost_summary.json`, `resource_guard_correction.json`, `scheduling_change.json`: resource trial, correction and preserved attempt.
- `queue_*`: dated queue snapshots, not live dashboards. No private latent arrays, weights, datasets, credentials or training logs are published.

One encoder-training seed remains the main limitation. Episode intervals quantify task sampling, not training variability. New ongoing results require a later verified snapshot; missing cells are never treated as zero success.
