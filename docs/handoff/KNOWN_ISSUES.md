> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../research/CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../research/CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Frozen-predictor decoder-cancellation finding — December2,2026

The new [mechanism report](../research/paper_b_frozen_predictor_mechanism_2026-12-02/REPORT.md) contradicts the proposed explanation that Residual reduces latent loss by increasing XYreadout-sensitive error. All6paired redfits reduce ||W(pred−actual)||². Worse decoded physics arises through less negative correlation with decoder error on actual endpoints; preserve the exact signed cross term. Encoded-target error is a reference, not a lower bound. Diagnostic red-oracle calibration reverses physical ranking, but is not zero-shot and uses a smaller correlated cohort. CPUfloat32replay differs≤0.213%from originalCUDAbf16metrics. Original-joint candidate results do not constitute a fresh-predictor planning test. No new training/deployment occurred.

# Latest resource and result audit — December2

- The initial shared S7 OFF attempt was stopped by an overly broad utilization guard after the GD peer completed. No OOM; archived `default_shared_interrupted_1410`, no completion marker, excluded from success statistics. The guard now distinguishes solo versus concurrent compute. Exclusive retry is registered as `priority_s7_cem_off`.
- New queue admission lease prevents training/shared-evaluator startup races; only restarted GPU0 worker has loaded this revision. GPU1/2 resident workers remain exclusive. Do not infer all running processes hot-reload source edits.
- S7 OFF job uses the separation priority lane but `kind=deployment`; it is not a predictor fit. Dashboard recognizes its50-task conditions, not optimizer updates.
- Extended136/400 means136/320 seed0 plus0/80 deferred full-training seed1. Adding S0/S7 yields147 unique completed deployment cells at this cut; reused cells must not be counted twice.
- Frozen-target predictor comparison uses fixed targets/readout within an encoder, but different targets/readouts across encoders. Initialization seeds are not encoder-training seeds. Lower latent MSE can coexist with worse physical decoding even with fixed targets.

# Head/tail interpretation cautions — December2

- k/384 is a dimensional fraction; retained variance is an energy fraction; alpha is a goal-score coefficient. They are not interchangeable. Even alpha=.125 can yield90.7% realized head cost.
- Head/tail probes refit train/default PCA within CV and share FULL-feature RMS across bands. Tail includes the full orthogonal complement;256states do not identify384 nonzero-variance training PCs. No per-axis whitening.
- Full versus band readout differences concern accessible content and default-to-red transfer, not causal predictor use or nonlinear synergy. S7's red physical readout can worsen while its action readout benefits; no single tail interpretation fits all targets.
- Head/tail decision selection uses default fit starts only; red sweep cells are descriptive. Bootstrap intervals condition on fitted policies and omit outer-fold dependence/selection uncertainty. This is not new deployment or an untouched dataset.
- New band response table uses ratios of summed energies and all32candidate-centered effects; primary policy selection uses31goal-excluded candidates. Do not splice with earlier means of per-start ratios or temporal-delta probes.

# Latest Wasserstein / training cautions — December2

- Cross-color W2 can rematch physical states and hide incorrect correspondence. Keep paired RMS. Use one train-only PCA per model; never fit independent color PCA axes for this distance.3D/full normalized table rows can have different denominators; use full-radius columns for dimension comparisons. Empirical high-dimensional W2 is not a population-invariance certificate.
- Registered new training is authorized; older no-launch notes are historical. The three frozen-study seeds are predictor initialization seeds, not independent encoder training. Medium includes full proprio. The bounded8192/1024-window frozen study differs from earlier probe cohorts.
- `timing_note.json` corrects an imprecise pilot field label: the100-update interval excludes initial validation/cache/process startup. Wall-clock job time is separately recorded. All live-source identities remain preserved.
- On migration, queue commands contain original absolute paths. Regenerate/rebase a working copy; all GPU workers must agree on the same lock directory. Never launch a second copy merely because an old static report says pending.

# New analysis cautions — December 2 subspace follow-up

- For fixed source z and goal g, orthogonal one-step increment projection adds only a candidate-independent goal-cost term to projected-metric scoring.3A and unscaled3B rankings are identical; their agreement is not independent evidence of causal representation use. Verified16,740 rows. Energy-matched random projection additionally changes gain.
- New H3 primary results exclude exact-goal candidate0. These31-candidate confidence intervals can differ from prior32-candidate calibration. Always state pool, horizon, top1/top5 metric, proprio pathway and independent start count.
- New state bases use256 common TRAIN/default states; effect bases use default-only grouped crossfit. Historical864/270-window probes and128-window P2 probes are different cohorts. C7 intervention readout22.67/34.53px is not the earlier state-readout15.33/47.01px. S0/S7 missing864-cohort intervention readouts are unavailable, not failures or zeros.
- See [full report](../research/subspace_geometry_followup_2026-12-02/SUBSPACE_MECHANISM_REPORT.md). Prior issues below remain relevant.

# Audit ledger and known limitations

## Invalid measurements — never use as evidence

1. **Counterfactual color-v1:** color changed after shapes were created, leaving
   default/red images identical. See
   `transition_geometry_followup/20261201_v1/INVALID_COUNTERFACTUAL.json`.
   This invalidates that counterfactual color analysis, not all deployment results.
2. **Exact-pose-v3:** body poses changed but the Pymunk shape cache was not
   reindexed; pixels did not track the intended pose. Do not use
   `20261201_v2/exact_pose_probes`, `full_h1_readout_v3`, `full_h3_readout_v3`,
   the old `gpt_handoff`, or `INVALID_gpt_handoff_pose_v3.zip` under that root.
3. **Legacy probe rendering:** `_set_state` stepped physics and did not fully
   restore velocities. Prefer corrected exact-pose caches for numerical comparisons.

## Corrected sources

Under `transition_geometry_followup/20261201_v2/`:

- `exact_pose_probes_v4/`: direct pose assignment + reindexing, no physics tick.
- `full_h1/`, `full_h3/`: corrected live-color counterfactual runs.
- `full_h1_readout_v4/`, `full_h3_readout_v4/`: corrected physical decoding.
- `gpt_handoff_v4/`: corrected report.
- `v4_live_render_check.json`:20 checked live frames exactly matched pose renders.

The later `robustness_suite_20261201` uses the corrected renderer. L uses its own
real physical replay bank; it is not a same-state visual-invariance comparison.

## Interpretation traps

- Effective rank can be high for tiny numerical fluctuations in collapsed features.
  Inspect energy/variance and physical readouts. C1/D1 have extreme probe errors;
  do not quietly delete them or describe their ranks as useful capacity.
- PCA2D/3D overlap is not proof of physical content or control usefulness.
- H3 physical decoding transfers an H1 readout; it is not a matched-H3 decoder.
- Inverse MLP accuracy, linear probe accuracy, and action decoding from predicted
  deltas are distinct. Predicted latents already depend on action.
- Existing task/trajectory bootstrap intervals do not establish training-seed robustness.
- S controls are required to distinguish color exposure from different-color pairing.

## Migration traps

- Historical `manifest.json`, `hydra.yaml`, logs, and commands contain absolute paths.
  Public source now exposes central path variables, but old metadata must still
  be rebased in a working copy. Keep the original archive unchanged.
- Registered source hashes will differ after portability changes. Do not disable
  the audit silently. Record old/new code hashes and use a migrated protocol/output
  directory, or restore the exact archived runner with an audited path adjustment.
- Some old tools rely on `/tmp/adajepa-pca3d-deps` for Plotly. Install Plotly in the
  new environment or regenerate portable HTML assets; `/tmp` is not persistent.
- The original Medium environment reused base Python packages through a `.pth`
  entry. Copying its venv alone will not recreate it. Build a fresh environment
  from pinned packages and test MuJoCo, rendering, training, and planning.
- Medium's renderer/finalizer uses specific tmux names. A new host must launch
  the matching workers or adapt the monitor; an old READY file is not proof that
  all current files are present.
- Medium proprio contains full position/velocity. Image robustness alone does
  not establish purely visual state inference.

## December 2 metric clarification

Pooled-color target-variance normalization can reward a large between-color denominator. Always compare within-color and copy-normalized errors. The training-geometry study uses a shared pretrained reference, not saved branch epoch 0. Its final probes tune ridge strength on held-out TRAIN trajectories; early fixed-alpha metrics are superseded. Standalone S0/C0 PCA probes are a separate fixed-alpha protocol; common-RMS sensitivity results should accompany per-PC-scaled results. S7 epoch-3 diagnostics are not final deployment results.

## December2 mechanistic audit additions

- Native stage0 planning cost is visual MSE + proprio MSE. The evaluator has threshold success and raw state distance, but no native squared scalar task cost; the new report labels its threshold-normalized scalar as a derived physical proxy.
- H3's fixed bank includes the exact goal-generating candidate. Full-bank E zero regret is partly tautological; keep the exact-goal-excluded sensitivity.
- Copy/no-action costs are constant across candidate branches. Stable sorting can select the exact-goal candidate by index and create spurious control success. Use undefined ranks and uniform-tie expectations.
- Pairwise numerical ties receive exactly half agreement; a final CPU correction and revalidation are recorded in the new report. Frozen inference did not change.
- New P2 default-only PCA/3-foldCV, historical replay fixed-alpha probes and P5 held-out-trajectory tuning are different protocols. Do not splice their rank/readout values into one learning curve.
