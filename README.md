# Appearance-Robust Latent World Models

**A research engineering study of what makes visual world models useful for planning under distribution shift.**

Research extension by [jinu7513](https://github.com/jinu7513), built on
[AdaJEPA](https://github.com/agentic-learning-ai-lab/adajepa). The original method
and upstream infrastructure belong to their authors. This repository documents
my additional experiments, implementation changes, diagnostics, and reproducibility work.

**Quick overview:** [Research overview](docs/research/OVERVIEW.md) · [Findings](docs/research/FINDINGS.md) · [Contributions](docs/research/CONTRIBUTIONS.md)

**Continuing on another server:** [Start here](docs/handoff/START_HERE.md) · [Migration](docs/handoff/MIGRATION.md) · [Current state](docs/handoff/STATE.md)

## Read this first to conserve context

**[Minimal context map for Codex / GPT](docs/handoff/CONTEXT_INDEX.md)** — current intent, model definitions and task-specific references. Start there; open one relevant evidence file instead of loading all reports.

**Current question:** how does domain randomization change the structure that a predictor can use? Compare **D7→S7** for color diversity, then **S7→C7** for the extra effect of cross-color pairing. The working hypothesis concerns useful directions and their organization; it does **not** assume that lower rank is always better or that the leading16 variance PCs suffice.

**[D7 / S7 / C7 comparison and new PCA figures](docs/research/domain_randomization_2026-12-02/README.md)**

## Latest update — what head and tail contribute

**[Head/tail report, five figures and data](docs/research/head_tail_tradeoff_2026-12-02/README.md)** · **[Short GPT handoff](docs/research/head_tail_tradeoff_2026-12-02/GPT_HANDOFF.md)**

C7's leading16 PCs explain77.35% of default state variance, but red block-position
readout error is47.01px with the head,69.96px with the tail, and15.33px with both.
Low-variance directions retain complementary physical/action information. S7 shows
that content and cross-color readout transfer can differ. A held-out search over
split points and goal-score weights finds **no reliable universal ratio or C7/S7
planning-metric gain**. These are frozen-cache probes and candidate-bank metrics,
not new closed-loop success rates. Six numerical tests pass.

## Earlier update — color distributions and authorized training

**[Wasserstein report and figures](docs/research/color_wasserstein_2026-12-02/README.md)** · **[Training queue / budgets](docs/research/long_training_2026-12-02/README.md)**

On matched validation states, normalized full-dimensional default/red W2 is
D7 **1.110**, S7 **0.957**, C7 **0.183**. C7 is more appearance-invariant,
while S7's useful red planning coexists with substantial representation shift.
Distribution similarity alone does not establish correct physical correspondence.
The report separates3D/full-space, mean offset, centered deformation and paired-state distances.

Long training is now authorized: **Medium D/S/C0,7 ×20epochs**, and a frozen
C6/C7 encoder ×fresh Direct/Residual predictor study with3predictor initialization
seeds and10,000updates per fit. GPU1 started Medium D0; GPU2 passed the frozen
cache/pilot and started the first fit; GPU0's worker waits for its active S7 work.
These are running/queued studies, not completed results. S7 OOD evaluation did
finish: **SNP1 82%, SNP5 68%, L78%** (50tasks each).

## Earlier update — December 2, action-effect subspaces

**[New report, figures and data](docs/research/subspace_geometry_followup_2026-12-02/README.md)** · **[Short GPT handoff](docs/research/subspace_geometry_followup_2026-12-02/GPT_HANDOFF.md)**

Residual counterparts concentrate more realized action effects into leading state
PCs, but only some improve response accuracy and physical choices. C4/C5 and
D6/D7 preserve the negative examples. C7 improves action-relative response fidelity
while useful information remains in low-variance directions. One-step PCA output
projection and projected-goal scoring have identical rankings for a fixed start;
they must not be counted as independent mechanistic evidence. Nine checkpoints,
CPU/cache analysis,17 numerical/replay tests, no new model training.

Separately, S7 SNP5 CEM/adaptive-ON completed **34/50 (68%)**; L/SNP1 remain
in the existing evaluation queue at this snapshot. Check live state for completion.

## Earlier December 2 mechanistic analysis

**[Full report, all figures and numeric evidence](docs/research/mechanism_analysis_2026-12-02/README.md)** · **[Hypothesis revision and encoder × predictor study](docs/research/mechanism_analysis_2026-12-02/HYPOTHESIS_REVISION_AND_ENCODER_PREDICTOR_STUDY.md)** · [GPT handoff](docs/research/mechanism_analysis_2026-12-02/GPT_HANDOFF.md)

C7 retains transferable physical information under held-out red, but low rank,
large R(16), residual alone and broad candidate-rank correlation do not explain
all results. Its advantage depends on the horizon and decision metric. S7 now
achieves **76% red CEM success**, versus C7's84%; the paired difference remains
uncertain. A four-cell frozen-encoder/fresh-predictor study is designed, **not run**.

The [earlier December 2 report](docs/research/REPORT_2026-12-02.md) preserves the
preceding deployment/PCA snapshot. New evidence and counterexamples are separated
from proposed mechanisms; all results still use one encoder-training seed.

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
| Second-environment preparation | Medium-maze data validation, paired appearance rendering, isolated MuJoCo setup, end-to-end smoke tests |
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
