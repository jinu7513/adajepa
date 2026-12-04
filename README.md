# Appearance-Robust Latent World Models

**Full review (December 3):** [Detailed chapter index, all results and figures](docs/research/paper_b_review_2026-12-03/README.md). Includes the latest Medium red diagnostic and separates completed evidence from running or proposed work.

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

## Latest research progress — December 2, 2026

**[S7 top axes across default, red, SNP and real L](docs/research/s7_top_axes_ood_2026-12-02/REPORT.md):** fixed default-trained top16 features improve the red block-position probe but lose to full384 on default, SNP1, SNP5 and L. New matched replay analysis includes rank curves, action/motion probes and paired uncertainty; top-k closed-loop success remains unmeasured.

**New focused follow-up:** [Predictor friendliness beyond linear probing](docs/research/predictor_friendliness_2026-12-02/S7_C7_PREDICTOR_FRIENDLINESS.md). S7 red block-position error falls from 80.51 px to 28.53 px with a red-calibrated linear readout on disjoint trajectories; this is an oracle diagnostic, not zero-shot deployment. Previously queued S7 CEM OFF also completed: default 90%, red 74%. The report separates coordinate-transfer evidence from the still-unrun matched S7/C7 fresh-predictor test. Earlier snapshots below retain their original cutoff.

**[Consolidated report, figures and results](docs/research/research_status_2026-12-02/README.md)** · **[Short handoff for GPT / Codex](docs/research/research_status_2026-12-02/GPT_HANDOFF.md)**

- **Same-window color diversity works in the full model:** D7→S7 red CEM success rises4%→76%; C7 reaches84%, with an uncertain8pp advantage over S7. S0 and adverse component interactions limit universal claims.
- **Latent error and physical usefulness can disagree even with fixed targets.** The first frozen-encoder×fresh-predictor four-cell study is complete. For C7 on red, a residual predictor lowers prediction/copy error.143→.104 but worsens decoded block-position error12.00→14.36px. Other predictor initialization seeds continue.
- **Useful information extends beyond the leading variance axes.** C7 full versus head16 red block readout15.33 versus47.01px; head/tail score tuning does not establish a universal best ratio.

The refreshed extended matrix has136/320 seed0 cells complete; its historical400-cell registry includes80 deferred encoder-seed1 cells. Including S0/S7, this report consolidates147 completed deployment cells. S7 GD red has now finished37/50(74%). Medium D0/D7 are training; S7 OFF now runs exclusively on GPU2 after a measured concurrency trial showed CEM is heavier than GD. Missing or interrupted evaluations are not zero-success results.

Focused evidence: [Head/tail](docs/research/head_tail_tradeoff_2026-12-02/README.md) · [Wasserstein](docs/research/color_wasserstein_2026-12-02/README.md) · [Subspace mechanisms](docs/research/subspace_geometry_followup_2026-12-02/README.md) · [Training budgets](docs/research/long_training_2026-12-02/README.md). The consolidated report links older analyses with their original scope and limitations.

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

Snapshot: **December 2, 2026, America/New_York**. Ongoing research.

- Completed: 64/64 default/red adaptive-ON deployments; 48/48 CEM-ON noise/L
  deployments; 80 frozen model/environment representation analyses.
- In progress/queued at the12:51EST evidence cut: S7 GD evaluations, additional planner/adaptation
  combinations, and encoder-versus-predictor adaptation controls.
- Completed: S0/S7 epoch5 training, S0 four deployments, S7 CEM default/red94%/76%; nine frozen training snapshots.
- New analysis: nine frozen checkpoints, paired native-cost diagnostics, physical/action probes and same-loss residual comparisons. See the dedicated mechanistic report.
- Deferred: additional PushT training seed, to prioritize Medium after S training.
- Medium: all four configurations pass small CPU training/checkpoint tests;
  CEM/GD execution and adaptation pass smoke tests. Full paired rendering is complete (1.24 million frames).
  **No Medium research success rate is available yet.**
- Next visual robustness directions: observation corruption/occlusion and layout
  changes. Layout changes are a separate structural generalization test.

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
