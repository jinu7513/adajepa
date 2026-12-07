> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Residual geometry and useful action directions — December 2, 2026

Start with [the report](SUBSPACE_MECHANISM_REPORT.md) or the shorter [GPT handoff](GPT_HANDOFF.md). This is a completed CPU/cache analysis, not new world-model training or deployment. It complements the prior mechanistic report without replacing its evidence.

|Question|Read|
|---|---|
|What was validated and reused?|[Audit](AUDIT_UPDATE.md), [manifest](subspace_manifest.json), [validation](validation.json)|
|What could each competing explanation predict?|[Pre-computation hypotheses](HYPOTHESES.md)|
|Where do real/predicted action effects lie?|`geometry_summary.csv`, `subspace_energy_overlap.csv.gz`, `spectrum_summary.csv`, `subspace_spectra.json`|
|Do the directions support good choices?|`candidate_summary.csv`, `matched_pair_contrasts.csv`, `projection_paired_contrasts.csv`|
|What changes with appearance/contact?|`cross_color_response.csv`, `physical_bank_signal.csv`, `geometry_phase_summary.csv`, `candidate_phase_summary.csv.gz`|
|What does projection remove?|`projection_error_cost.csv.gz`; entries retain visual/proprio, kept/removed energies, control seeds/scales|
|Where are original per-start elite results?|`projection_candidate_quality.csv.gz` (uniform expected tied elites; decompress/filter locally)|
|Does one-step output editing improve physical fidelity?|`intervention_physical_summary.csv`, `intervention_physical_probe.csv.gz`; S0/S7 missing this864-window probe cohort|
|Which prior measurements were reused?|`reused_*` tables;256/128-window P2 and864/270-window replay probes are separate cohorts|

Figures: [A: capture + physical readout](figures/A_capture_and_physical_readout.png), [B: overlap + fidelity](figures/B_overlap_and_response_fidelity.png), [C: H3 **metric** sensitivity](figures/C_H3_metric_sensitivity.png), [D: H1 **increment** intervention](figures/D_H1_increment_intervention.png). Each has a PDF alongside it.

Reproduction scripts: `prepare_missing.py` (only C4/D6 frozen CPU encoder extraction), `metrics.py`, `analyze_followup.py`, `summarize.py`, `final_validation.py`, `test_metrics.py`. Use the existing AdaJEPA Python environment and source repository on PYTHONPATH. The plotting/summary step additionally needs pandas2.2.3; for this run it was installed in an isolated temporary dependency directory, without modifying active training environments. Threads were limited to2. Absolute source locations/hashes are in the manifest; resolve them against the migration path map on a new server. Run scripts in the order above, with numerical tests before analysis. A full rerun needs private datasets/checkpoints/caches that are deliberately not in Git.

Locally, uncompressed per-start CSVs, extracted features and basis arrays also exist in the dated report folder. Public Git includes derived statistics, code and figures, not latent arrays, weights, datasets or private simulator logs. `files.sha256` checks the curated public bundle. Read summaries first; do not load entire large tables into a language-model context.
