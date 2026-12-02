# D7 components and adaptation gain — 2026-11-29

The user requested testing whether residual prediction, inverse supervision and
SIGReg amplify online adaptation, rather than only improve frozen representations.

## Control evaluations

Evaluate D7, D6 (without residual), D5 (without inverse), D3 (without SIGReg).
Use existing selected epoch-5 checkpoints and eligibility gates. Do not retrain,
change gates, or treat rejected checkpoints as zero successes. A rejected ablation
makes its corresponding interaction unavailable under this protocol.

Reuse validated existing adaptive ON evaluations. Add OFF with the same production
command except `planner.adapt.steps=0` and `planner.adapt.lr=0.0`. Use default/red,
50 paired targets, seed100, horizon25, maximum20 replans, predictor-only configuration.
CEM and GD are separate strata; they do not have equal compute cost. ON/OFF actions
may diverge. Each episode resets the model. Check checkpoint and target hashes.

For each condition compute delta = ON success rate minus OFF success rate, with
paired task outcomes. Report delta(D7)-delta(D6/D5/D3) for the corresponding factor.
Positive differences are descriptive evidence of amplification conditional on the
other two components being enabled. One training seed cannot establish reproducibility.

## Fixed-data adaptation probe

Use 64 deterministic validation windows, seed20261129, identical physical slices
across models and default/red. Eleven frames at stride5 define ten transitions.
Support transitions0..4 are the only optimization data. Query transitions5..9
are never optimized; frame5 is their shared boundary/context, not a shared target
transition. Reset weights for each window. Use frozen encoder, last predictor block
plus normalization, Adam lr5e-4. Repeated single-step calls match production optimizer
reinitialization. Measure support and query MSE at updates0/1/5/10.

Repeated updates reuse the same support. This isolates adaptation to fixed evidence;
it does not reproduce the online recent5 replay policy or establish closed-loop
benefit. Query loss is the production latent observation prediction objective.
Compare within-model error reductions rather than raw MSE across latent spaces.
No test-color tuning or checkpoint selection occurs in this probe.

## Execution and artifacts

`python -m scripts.adaptation_gain --gpu 1` is a bounded resumable worker, ordered
D7, D6, D3, D5, waiting for missing selections. It checks GPU1 memory below4GB
before each new job, allowing existing lightweight GD workers to coexist; it never
stops existing jobs or claims their lifetime GPU lock. Single worker lock prevents
duplicate launches. A failed job stops with status failed, rather than retrying forever.
Existing workers continue to supply ON evaluations. No recurring cron job is added.

Outputs: `two_track_outputs/seed0_a5500/factorial16/adaptation_gain/`.
`results.json` contains counts, paired outcomes, interactions and fixed-data curves;
`report.md` is the readable summary; `status.json` and `worker.log` track execution.
Per-condition probe JSON retains physical slice IDs and individual errors. Reduced
smoke results are isolated under `smoke/` and never aggregated into full results.
