# Appearance-Robust Latent World Models

**A research engineering study of what makes visual world models useful for planning under distribution shift.**

Research extension by [jinu7513](https://github.com/jinu7513), built on
[AdaJEPA](https://github.com/agentic-learning-ai-lab/adajepa). The original method
and upstream infrastructure belong to their authors. This repository documents
my additional experiments, implementation changes, diagnostics, and reproducibility work.

**Quick overview:** [Research overview](https://github.com/jinu7513/adajepa/blob/research/robust-world-models-handoff/docs/research/OVERVIEW.md) · [Findings](https://github.com/jinu7513/adajepa/blob/research/robust-world-models-handoff/docs/research/FINDINGS.md) · [Contributions](https://github.com/jinu7513/adajepa/blob/research/robust-world-models-handoff/docs/research/CONTRIBUTIONS.md)

**Continuing on another server:** [Start here](https://github.com/jinu7513/adajepa/blob/research/robust-world-models-handoff/docs/handoff/START_HERE.md) · [Migration](https://github.com/jinu7513/adajepa/blob/research/robust-world-models-handoff/docs/handoff/MIGRATION.md) · [Current state](https://github.com/jinu7513/adajepa/blob/research/robust-world-models-handoff/docs/handoff/STATE.md)

**Active research code:** [`research/robust-world-models-handoff`](https://github.com/jinu7513/adajepa/tree/research/robust-world-models-handoff). This default branch provides the overview; use the research branch for implementations and evidence.

## Latest research update — December 2

**[Detailed report and GPT handoff](https://github.com/jinu7513/adajepa/blob/research/robust-world-models-handoff/docs/research/REPORT_2026-12-02.md)** — complete deployment tables, paired-color PCA, training snapshots, metric definitions, and open questions.

S0 concentrates its representation on appearance: copying the current latent nearly matches its predictor. C0 retains more readable physical information. S7 at epoch 3 already uses action strongly, so the S0 result does not generalize to the full same-window model. S7 final deployment is still pending. These are single-seed observations, not a causal proof.

## The problem

A robot can encounter a different object color, corrupted camera image, or unfamiliar
shape at deployment. A world model must still predict action consequences well enough
to choose useful actions. A compact latent space or low prediction loss alone does
not establish that ability.

This study asks whether **residual prediction, inverse-action learning, and
representation regularization work together to preserve useful transition information
under appearance changes**, and whether online adaptation adds further value.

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

See the [implementation map](https://github.com/jinu7513/adajepa/blob/research/robust-world-models-handoff/docs/research/CONTRIBUTIONS.md) for source files and attribution.

## Selected results

**PushT/PushObj, training seed0, epoch 5, CEM with predictor-only adaptation,
50 paired tasks per environment.** These are not averages over training seeds.

| Model | Training appearance | Components | Default | Held-out red | SNP5 | Real L |
|---|---|---|---:|---:|---:|---:|
| D0 | Default only | Base | 70% | 10% | 64% | 60% |
| D7 | Default only | Residual + inverse + SIGReg | 90% | 4% | 76% | 78% |
| C0 | Cross-window colors | Base | 70% | 46% | 58% | 60% |
| C7 | Cross-window colors | Residual + inverse + SIGReg | 90% | 84% | 74% | 74% |

![Matched deployment success rates](https://github.com/jinu7513/adajepa/blob/research/robust-world-models-handoff/evidence/figures/deployment_comparison.png)

Within the cross-window family, the combined model improves held-out red success
from **46% to 84%**. It is **not best in every environment**: D7 is higher on L,
and C6 reaches 78% on SNP5. C7 already reaches 80% on red with adaptation OFF.
The evidence supports conditional explanations, not universal component gains.

Sources: [main deployments](https://github.com/jinu7513/adajepa/blob/research/robust-world-models-handoff/evidence/snapshot_2026-12-01/main_deployments.json),
[noise/shape deployments](https://github.com/jinu7513/adajepa/blob/research/robust-world-models-handoff/evidence/snapshot_2026-12-01/ood_deployments.json),
[protocol](https://github.com/jinu7513/adajepa/blob/research/robust-world-models-handoff/docs/research/EXPERIMENTS.md).

## A useful distinction discovered during analysis

Residual prediction can make actions easier to read with a **linear probe** without
improving the **trained nonlinear inverse head**. C6→C7 improves default-color
linear action-probe R² from 0.661 to 0.757, while trained inverse-head R² remains
approximately 0.89. The focus is therefore **predictable, action-relevant transition
representations**, rather than action reconstruction accuracy alone.

See [the evidence and counterexamples](https://github.com/jinu7513/adajepa/blob/research/robust-world-models-handoff/docs/research/FINDINGS.md).

## Status

Snapshot: **December 2, 2026, America/New_York**. Ongoing research.

- Completed: 64/64 default/red adaptive-ON deployments; 48/48 CEM-ON noise/L
  deployments; 80 frozen model/environment representation analyses.
- In progress/queued: S7 final color-exposure control, additional planner/adaptation
  combinations, and encoder-versus-predictor adaptation controls.
- Completed: S0 training and four default/red deployments; eight frozen training snapshots.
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
analyses are invalid; consult the [audit ledger](https://github.com/jinu7513/adajepa/blob/research/robust-world-models-handoff/docs/handoff/KNOWN_ISSUES.md).

See [Quick start](https://github.com/jinu7513/adajepa/blob/research/robust-world-models-handoff/docs/QUICKSTART.md). Full checkpoints and datasets are intentionally
not committed to Git. Public evidence is a dated snapshot, not a live dashboard.

## Attribution

Built on AdaJEPA, temporal-straightening, and DINO-WM. See the preserved
[upstream README](https://github.com/jinu7513/adajepa/blob/research/robust-world-models-handoff/UPSTREAM_README.md) and [LICENSE](https://github.com/jinu7513/adajepa/blob/research/robust-world-models-handoff/LICENSE).
This study is an experimental extension, not the original AdaJEPA paper.
