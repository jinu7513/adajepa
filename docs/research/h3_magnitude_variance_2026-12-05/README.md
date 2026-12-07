> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# H3: direction is not the whole prediction

[Detailed results, formulas, counterexamples and figures](RESULTS.md). Nine original joint models, default/red, fifteen starts and32 candidates per start. CPU-only reuse of audited H3 caches; no model inference or deployment.

This extension separates magnitude calibration, candidate variance/covariance, common centroid error and goal-relative cost error, then compares them with actual deployment success. It tests a sharper hypothesis than simply asserting that better prediction should help.

[Per-start data](per_start.csv) · [Summary and intervals](summary.csv) · [Deployment join](deployment_joined.csv) · [All correlations](correlations.csv) · [Provenance](manifest.json) · [Analysis code](analyze.py) · [Plot/report code](report.py) · [Tests](test_metrics.py)
