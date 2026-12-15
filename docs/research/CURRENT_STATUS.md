**December 15, 2026** · [PushT results and analysis index](pusht_2026-12-15/README.md). With evaluation seed 100, Red success averaged 8.0% for D7, 77.3% for S7 and 78.7% for C7 over three training seeds. The deployment table includes pending conditions.

**December7 deployment priority:** [Legacy C6/C7 fresh deployment first, at a completed-epoch boundary](fresh_deployment_priority_2026-12-07/README.md).24 adaptation-OFF cells registered; one GPU will yield after a validated completed epoch, then the joint fit resumes from optimizer/RNG checkpoint state. Matched S7/C7 now interleaves full-data paired training with deployment before smaller-data fits, with unchanged scope/budget. At registration all3 trainers still ran epoch3; no new deployment success result.

**December7 meeting analysis:** [Residual collapse and recovery](residual_collapse_recovery_2026-12-07/README.md). Existing all16 epoch5 caches show near-constant D1/C1 (~1e-11 state variance); SIGReg arms recover state/temporal variation. C3 remains useful at low scale; C5→C7 improves Red prediction beyond variance recovery. Collapsed-arm entropy rank is precision-sensitive. Matched270-window analysis, separate candidate supplement, existing seed100 deployment, no new GPU/training.

**December7 released Medium recipe correction:** [Actual checkpoint audit and four-model retraining](medium_release_recipe_2026-12-07/README.md). Released SmallResNet,encoder LR5e-4,cos1e-1,batch32,20epochs,decoder ON supersede paper/README guesses. Four CPU-validated seed0×20epoch jobs are now registered and pending. The new D0/D7/S7/C7 recipe-matched cohort is separate from existing Medium and PushT results; no new success rates.

**December7 baseline clarification:** [Medium D0 audit](medium_deployment_results_2026-12-07/BASELINE_AUDIT.md): D0 is an internal from-scratch factorial control, not a verified original AdaJEPA reproduction. Straightening is disabled. The large paper-to-D0 success gap is unresolved; no new training/evaluation was launched.

**December7 live result update:** [PointMaze deployment:30/30 cells,1,500 outcomes](medium_deployment_results_2026-12-07/README.md). S7 Default/SNP1/SNP5/Red:60%/60%/56%/0%. Original joint epoch20, adaptation ON; not fresh predictors. PushT S7/C7 seed1 and D0 seed2 also completed; D7/S7/C7 seed2 now run. Fresh/oracle/five-step studies remain pending. Earlier operational snapshots below are historical.

**New implementation and reservation:** [Matched fresh five-step open-loop evaluation](fresh_open_loop_5step_design_2026-12-06/EXECUTION.md):24 cells,15 starts×32 action sequences, H1–H5; CPU replay/interface gates and six tests passed. Separate4-hour/10GiB job waits for the entire fresh study; no completed scientific evaluation yet.

# Current results and execution status — December 6, 2026

This page supersedes older operational summaries. [Full rebuilt report](paper_b_review_2026-12-06/README.md) · [Live audit snapshot](paper_b_review_2026-12-06/live_audit.json) · [Preservation status](preservation_2026-12-06/README.md).

## Complete

- Original joint D0/D7/S7/C7 default/red:40/40 evaluation cells,2,000 outcomes.
- Original joint SNP1/SNP5/real L:60/60 cells,3,000 outcomes. The earlier pending table was stale; all terminal outcomes and final summaries were rechecked. [All five conditions](paper_b_review_2026-12-06/02_DEPLOYMENT.md).
- Medium D0/D7/S7/C7/S0/C0:all six fixed epoch20 checkpoints exist. C0/C7 are no longer training.
- Added joint fits D0 seed1 and D7 seed1:epoch5 complete; D0 original gate remains null, D7 selects5. Neither has new deployment outcomes.
- Legacy C6/C7 frozen Direct/Residual predictors:12 complete fits,10k updates each. Not the new matched S7/C7 study.
- Full384 geometry, effective-rank origins, native/partial-modality anchor-response, H3 magnitude/variance and earlier readout/action-response diagnostics are complete for their documented cohorts.

## Running

GPU0 D0 joint seed2; GPU1 S7 joint seed1; GPU2 C7 joint seed1 at the audit. Existing training is preserved. D7/S7/C7 seed2 remain queued.

## Queued, not completed

- Medium deployment:12 default/red +18 SNP1/SNP5/held-out-maze cells. D0/default failed before rollout due to Hydra config lookup. The original failed attempt is preserved, the fix passed54 actual config entrypoints, and that job is pending retry. Failure is not zero success.
- Matched fresh S7/C7:36 fits with nested data budgets and24 full-data OFF deployments.16-hour/40GiB ceiling; partial work is not completion.
- S7 visual-oracle pilot:Default/Red × A/D ×8 tasks,32 episodes; reduced CEM32 candidates/2 iterations,8-hour/8GiB ceiling. B/C are candidate diagnostics only. CPU engineering tests passed; no closed-loop success result yet.

## Prepared or unresolved

S6 has no fixed checkpoint and no registered automatic job. V+A/P+A/full-input matched ablations are designed but not registered. Red calibration remains diagnostic oracle evidence; geometry transformations have not been deployed. Independent-training-seed performance and fresh-predictor closed-loop utility are unresolved.

## Preservation

The user expects SSH access to end in about four days. A separate CPU/I/O backup captures checkpoints, derived caches, evaluation outcomes, protocols and live source snapshots; raw training data and credentials are excluded. Large files use Release assets with hashes. **Local packaging and partial uploads are not complete off-server preservation.** See the dedicated preservation report and latest release manifest. Existing GPU jobs are not restarted or interrupted.

The old append-only status page is retained as [history](CURRENT_STATUS_HISTORY_2026-12-06.md). Historical numerical results remain associated with their original cohort, horizon, objective and seed type.
