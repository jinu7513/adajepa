**December6 authoritative refresh and preservation:** [Rebuilt review](docs/research/paper_b_review_2026-12-06/README.md). All six Medium fits and100 original-joint deployment cells are complete. D0/D7 seed1 joint fits are complete; three other fits run. Medium/fresh/oracle deployments are queued, not complete. Large-file preservation is explicitly user-authorized via GitHub Releases; never commit weight blobs into Git or copy credentials. Recheck the preservation ledger and live queue before claiming completion.

**December 6 approved and registered:** [Matched S7/C7 fresh predictor + data efficiency](docs/research/matched_fresh_predictor_design_2026-12-06/EXECUTION.md):36 fits,24 adaptation-OFF cells (1200 tasks),16 exclusive GPU-hour/40GiB ceiling. New explicit user approval supersedes earlier budget-pending instructions for this scope only. Six CPU tests passed; execution is queued behind existing work, not completed training/deployment.

**New December5 authorization:** [D0/D7/S7/C7 joint-training seeds0/1/2](docs/research/pusht_joint_training_seeds_2026-12-05/README.md): seed0 reused,8 new five-epoch fits registered for seeds1/2. This explicitly supersedes the earlier unapproved status for these specific runs; no extra seeds or deployment sweep are implied.

**December 5 status:** Read [CURRENT_STATUS.md](docs/research/CURRENT_STATUS.md) before interpreting older operational instructions. S7 evaluations and 40/40 deployment-seed cells are complete; frozen fits12/12 complete; Medium D0/D7/S7/S0 complete, C0/C7 running. S6 remains prepared, with no automatic daemon. This update changes no compute authorization.

# Research continuation instructions

For the current Paper B continuation, read `docs/handoff/PAPER_B_NEW_CHAT_HANDOFF.md` first, then follow its task-specific links and verify live status. Paper B studies predictor-compatible representations across distribution geometry, task/action content, prediction and planning; it is not a residual-only or universal low-rank claim. The bounded PushT S6 seed0 five-epoch control plus default/red CEM ON is authorized, but its safe launch was GPU-blocked. Additional joint training seeds and the matched S7/C7 fresh-predictor study require explicit budget approval. Prepared templates are not completed experiments.

Read `docs/handoff/CONTEXT_INDEX.md` first and follow the relevant task route.
Before experiments or interpreting old measurements, also read the applicable
`docs/handoff/STATE.md` and `KNOWN_ISSUES.md` sections; avoid loading all history. This is an AdaJEPA research extension, not authorship
of its original method.

- Current analysis priority: **domain randomization and predictor-usable structure**.
  D7→S7 tests color diversity; S7→C7 tests extra cross-color pairing. Do not
  misstate the hypothesis as "lower rank is always better" or "top16 PCs suffice."
  Medium visual robustness remains a later environment plan; layout changes
  alter navigation/collisions and are not pure visual shifts. Run only the explicitly authorized queue described below.
- D/C means default-only/cross-window. Bits:residual1,inverse2,SIGReg4.
  S0/S7 use the same random color for input and target.
- Preserve original gates and protocols. Gate failure is not zero success.
  Pending/failed evaluations are not completed experiments.
- Counterfactual color-v1 and pose-render-v3 are invalid. Use corrected v4 or
  the later audited robustness suite. Exact paths are in KNOWN_ISSUES.
- Linear probes, trained inverse MLPs, and inverse decoding of predicted
  latents are different measurements. The predictor receives action.
- Do not restart all historical tmux workers after migration. Inspect live
  processes, checkpoint identities, and GPU reservations first. PushT seed1
  training was deferred for Medium, not completed.
- December2 training is now authorized and running/queued: Medium D/S/C0,7,
  seed0,20epochs each; frozen C6/C7 encoder × Direct/Residual predictor,
  initialization seeds0/1/2,10,000updates per fit after a100-update pilot.
  Use shared GPU locks and inspect live queue/checkpoints before any restart.
  No unrelated budget expansion is implied. See docs/research/long_training_2026-12-02/.
- Lightweight evaluation concurrency is now user-authorized when measured headroom permits. CEM proved heavy in the December2 trial; S7 OFF is promoted for exclusive execution via `priority_s7_cem_off`. Use matching admission leases, preserve active training, and never count interrupted attempts as completed results. See the consolidated research_status report.
- Use the path variables in MIGRATION.md. Historical manifests contain old
  absolute paths. Never rewrite the only recovery copy.
- Keep weights, datasets, private logs, archives, and credentials out of Git.
- Update English status documents and separate findings from hypotheses when
  new evidence changes the interpretation.
