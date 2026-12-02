# Research continuation instructions

Read `docs/handoff/CONTEXT_INDEX.md` first and follow the relevant task route.
Before experiments or interpreting old measurements, also read the applicable
`docs/handoff/STATE.md` and `KNOWN_ISSUES.md` sections; avoid loading all history. This is an AdaJEPA research extension, not authorship
of its original method.

- Current analysis priority: **domain randomization and predictor-usable structure**.
  D7→S7 tests color diversity; S7→C7 tests extra cross-color pairing. Do not
  misstate the hypothesis as "lower rank is always better" or "top16 PCs suffice."
  Medium visual robustness remains a later environment plan; layout changes
  alter navigation/collisions and are not pure visual shifts. No automatic training.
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
- Medium20 epochs remains proposed. Its launcher requires an explicit budget
  and verified readiness. Full Medium training has not started in this snapshot.
- Use the path variables in MIGRATION.md. Historical manifests contain old
  absolute paths. Never rewrite the only recovery copy.
- Keep weights, datasets, private logs, archives, and credentials out of Git.
- Update English status documents and separate findings from hypotheses when
  new evidence changes the interpretation.
