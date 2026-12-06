**December6 full384D geometry audit:** [Widening versus coordinate reorganization](docs/research/full384_color_geometry_2026-12-06/README.md). S7 Red/default radius1.219 in PCA3D but1.022 in384D; full pair-distance Spearman0.896. Translation+scale explains38.3% out of fold, Red-oracle orthogonal+scale88.7%. TRAIN-only canonicalization transfers partially; no mapped deployment or causal success claim.128 matched windows/21 trajectories; cache-only, six tests passed.

**December6 native-latent follow-up:** [Visual/proprio/full A/B/C/D with all reference actions](docs/research/native_anchor_response_2026-12-06/RESULTS.md). S7 red H1 visual native top1 regret is A0.1052, B0.1043, C0.0017 (reference0); reference averaging gives B0.1066/C0.0650. Thus the decoded block-position anchor finding does not generalize to native visual cost. H3 reference sensitivity and adverse oracle repairs are retained. Cache-only original-joint analysis, not fresh-predictor deployment.

**December 6 approved and registered:** [Matched S7/C7 fresh predictor + data efficiency](docs/research/matched_fresh_predictor_design_2026-12-06/EXECUTION.md):36 fits,24 adaptation-OFF cells (1200 tasks),16 exclusive GPU-hour/40GiB ceiling. New explicit user approval supersedes earlier budget-pending instructions for this scope only. Six CPU tests passed; execution is queued behind existing work, not completed training/deployment.

**December 6 matched fresh-predictor preparation:** [S7/C7 protocol and CPU compatibility audit](docs/research/matched_fresh_predictor_design_2026-12-06/README.md). All12 legacy snapshots passed native prediction/interface checks; four tiny synthetic CPU CEM checks passed. Proposed same-color main comparison:12 fits, or36 with nested data budgets;24 adaptation-OFF deployment cells. No new training/deployment is queued; explicit compute-budget selection remains pending. Existing cross-color C6/C7 results remain separate controls.

**New December5 authorization:** [D0/D7/S7/C7 joint-training seeds0/1/2](docs/research/pusht_joint_training_seeds_2026-12-05/README.md): seed0 reused,8 new five-epoch fits registered for seeds1/2. This explicitly supersedes the earlier unapproved status for these specific runs; no extra seeds or deployment sweep are implied.

# Appearance-Robust Latent World Models

**Comprehensive review — December 5:** [Start here: 14 detailed chapters, current results, figures and research decisions](docs/research/paper_b_review_2026-12-05/README.md). Rebuilt from the original question through the December4/5 mechanistic analyses and completed five-seed deployment results. [Executive synthesis](docs/research/paper_b_review_2026-12-05/00_EXECUTIVE_SYNTHESIS.md) · [Research direction](docs/research/paper_b_review_2026-12-05/13_RESEARCH_DIRECTION_AND_DECISIONS.md).

**Epoch monitoring:** [checkpoint retention and fixed-cohort latent geometry](docs/research/paper_b_predictor_compatible/EPOCH_GEOMETRY_LOGGING.md). Active GPU training is preserved; check the live watcher status for captured epochs.

**A research engineering study of what makes visual world models useful for planning under distribution shift.**

Research extension by [jinu7513](https://github.com/jinu7513), built on
[AdaJEPA](https://github.com/agentic-learning-ai-lab/adajepa). The original method
and upstream infrastructure belong to their authors. This repository documents
my additional experiments, implementation changes, diagnostics, and reproducibility work.

**Quick overview:** [Research overview](docs/research/OVERVIEW.md) · [Findings](docs/research/FINDINGS.md) · [Contributions](docs/research/CONTRIBUTIONS.md)

**Continuing on another server:** [Start here](docs/handoff/START_HERE.md) · [Migration](docs/handoff/MIGRATION.md) · [Current state](docs/handoff/STATE.md)

## Read this first to conserve context

**Current Paper B continuation:** [New-session research handoff](docs/handoff/PAPER_B_NEW_CHAT_HANDOFF.md) · [Verified audit and implementation status](docs/research/paper_b_predictor_compatible/STATUS.md). Start with this handoff on `research/paper-b-predictor-compatible`; preserve active Medium training and recheck live checkpoints.

**[Minimal context map for Codex / GPT](docs/handoff/CONTEXT_INDEX.md)** — current intent, model definitions and task-specific references. Start there; open one relevant evidence file instead of loading all reports.

**Current question:** how does domain randomization change the structure that a predictor can use? Compare **D7→S7** for color diversity, then **S7→C7** for the extra effect of cross-color pairing. The working hypothesis concerns useful directions and their organization; it does **not** assume that lower rank is always better or that the leading16 variance PCs suffice.

**[D7 / S7 / C7 comparison and new PCA figures](docs/research/domain_randomization_2026-12-02/README.md)**

## Latest research progress — December 5, 2026

**New evaluation extension:** [SNP1/SNP5/real L across five seeds](docs/research/pusht_ood_deployment_seeds_2026-12-05/README.md),12 reused +48 new evaluations registered; existing joint D0/D7/S7/C7, no retraining.

**[Current results, completed work and remaining questions](docs/research/CURRENT_STATUS.md)** is the status entrypoint. The December3 review is a historical synthesis, not the latest queue snapshot.

- All five deployment seeds are complete: **40/40 cells** for existing D0/D7/S7/C7, default/red, CEM ON. [Per-seed results and averages](docs/research/pusht_deployment_seeds_2026-12-04/RESULTS.md). These are evaluation seeds, not retrained models.
- S7 joint training, CEM ON/OFF and SNP/L evaluations are complete. The seed100 table below retains its original cohort.
- All **12 frozen C6/C7 Direct/Residual predictor fits** are complete. [Error-cancellation mechanism](docs/research/paper_b_frozen_predictor_mechanism_2026-12-02/REPORT.md).
- Medium **D0/D7/S7/S0** completed20epochs. C0/C7 are running. D0/D7/S7 paired red latent diagnosis is complete; this is not closed-loop success.
- [D7/S7/C7 SNP5 and real-L action responses, physical readouts and oracle ranking](docs/research/snp5_L_action_analysis_2026-12-05/README.md) are complete, with three figures. S7 is not universally limited by anchor error.
- S6 remains prepared; independent joint-training repetitions and fresh-predictor deployment are not completed.

## The problem

A robot can encounter a different object color, corrupted camera image, or unfamiliar
shape at deployment. A world model must still predict action consequences well enough
to choose useful actions. A compact latent space or low prediction loss alone does
not establish that ability.

This study asks how **domain randomization and learned representation structure
preserve useful action-dependent predictions under appearance changes**. Same-window
randomization is the primary color-diversity control; cross-window pairing tests an
additional invariance-inducing training bias. Residual prediction, inverse learning,
regularization and adaptation are mechanisms to investigate, not presumed universal gains.

## What I built and investigated

| Work | Concrete implementation |
|---|---|
| Controlled comparisons | A 16-model factorial design over appearance pairing, residual prediction, inverse loss, and SIGReg |
| Matched planning evaluation | CEM/GD and adaptation ON/OFF, paired tasks, fixed budgets, checkpoint identities, resumable workers |
| Robustness evaluation | Held-out color, salt-and-pepper noise, and a physically simulated L-shaped object |
| Representation diagnostics | State/transition spectra, physical/action probes, contact stratification, counterfactual action comparisons |
| Measurement debugging | Identified identical-color renders and stale physics shape caches; invalidated affected analyses and remeasured |
| Second-environment training | Medium-maze data/render validation, isolated MuJoCo runtime, and authorized D/S/C0,7 training at20epochs |
| Research continuity | Evidence snapshots, explicit limitations, backup tools, and a guide for the next researcher or coding agent |

See the [implementation map](docs/research/CONTRIBUTIONS.md) for source files and attribution.

## Selected results

**PushT/PushObj, training seed0, epoch 5, CEM with predictor-only adaptation,
50 paired tasks per environment.** These are not averages over training seeds.

| Model | Training appearance | Components | Default | Held-out red | SNP5 | Real L |
|---|---|---|---:|---:|---:|---:|
| D0 | Default only | Base | 70% | 10% | 64% | 60% |
| D7 | Default only | Residual + inverse + SIGReg | 90% | 4% | 76% | 78% |
| C0 | Cross-window colors | Base | 70% | 46% | 58% | 60% |
| C7 | Cross-window colors | Residual + inverse + SIGReg | 90% | 84% | 74% | 74% |
| S0 | Same-window random colors | Base | 18% | 22% | pending | pending |
| S7 | Same-window random colors | Residual + inverse + SIGReg | 94% | 76% | 68% | 78% |

![Matched deployment success rates](evidence/figures/deployment_comparison.png)

Within the cross-window family, the combined model improves held-out red success
from **46% to 84%**. It is **not best in every environment**: D7 is higher on L,
and C6 reaches 78% on SNP5. C7 already reaches 80% on red with adaptation OFF.
The evidence supports conditional explanations, not universal component gains.

Sources: [main deployments](evidence/snapshot_2026-12-01/main_deployments.json),
[noise/shape deployments](evidence/snapshot_2026-12-01/ood_deployments.json),
[protocol](docs/research/EXPERIMENTS.md).

## A useful distinction discovered during analysis

Residual prediction can make actions easier to read with a **linear probe** without
improving the **trained nonlinear inverse head**. C6→C7 improves default-color
linear action-probe R² from 0.661 to 0.757, while trained inverse-head R² remains
approximately 0.89. The focus is therefore **predictable, action-relevant transition
representations**, rather than action reconstruction accuracy alone.

See [the evidence and counterexamples](docs/research/FINDINGS.md).

## Status

See the [December5 verified status](docs/research/CURRENT_STATUS.md), including live evidence and separate completed/running/prepared categories. Historical reports and registration snapshots must not be used as current queue state.

## Interpretation and reproducibility

One completed training seed; task bootstrap intervals do not measure seed uncertainty.
C/D differs in both color exposure and pairing; S controls are needed to isolate pairing.
L changes geometry and physics. CEM/GD are not compute-matched. Some historical
analyses are invalid; consult the [audit ledger](docs/handoff/KNOWN_ISSUES.md).

See [Quick start](docs/QUICKSTART.md). Full checkpoints and datasets are intentionally
not committed to Git. Public evidence is a dated snapshot, not a live dashboard.

## Attribution

Built on AdaJEPA, temporal-straightening, and DINO-WM. See the preserved
[upstream README](UPSTREAM_README.md) and [LICENSE](LICENSE).
This study is an experimental extension, not the original AdaJEPA paper.
