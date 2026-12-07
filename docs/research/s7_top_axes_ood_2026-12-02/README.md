> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# S7 top axes across five conditions

**[Read the report](REPORT.md)** · **[Short GPT handoff](GPT_HANDOFF.md)** · [Predeclared protocol](PROTOCOL.md)

S7 top16 improves the default-trained block-position probe on red, but full384 is better on default, SNP1, SNP5 and actual L replays. All comparisons use the original TRAIN/default PCA/readout choices. This is not a top-k deployment result.

| Artifact | Purpose |
|---|---|
| [Primary comparison](figures/primary_block_readout.png) | Top16/full block-position errors and paired intervals |
| [Rank curves](figures/rank_transfer_curves.png) | k4/8/16/32/64/128/full across state, motion and action |
| [Prediction versus retained information](figures/prediction_and_retained_information.png) | Projected prediction/copy, retained energy and rotation controls |
| `readout_curves.csv` | All455 new fixed-readout cells |
| `paired_band_contrasts.csv` | Band−full paired15-trajectory intervals |
| `per_trajectory_errors.csv.gz` | Reconstruct aggregate errors/uncertainty without latent caches |
| `head16_full_strata.csv` | Contact/motion counts and errors |
| `band_dynamics.csv` | Projected prediction error and retained transition/state energy |
| `reused_original_probe_curves.csv` | Explicitly reused128-window S7 default/red results |
| `reused_candidate_summary.csv` | Existing H3 default/red candidate selection; not deployment |
| `reused_deployment_manifest.json` | Verified existing full-model CEM success and hashes |
| `original_probe_parity.csv` | Reconstructed old probe parity |
| `analysis_manifest.json`, `extraction_manifest.json` | Exact data/checkpoint/code identities and sample IDs |
| `AUDIT_RESULT.json`, `SHA256SUMS` | Checks and public-artifact hashes |

PNG and PDF versions are included. Private feature arrays, model weights, fitted errors and raw logs are excluded. Start with the report's primary table; consult the older predictor-friendliness report only for red calibration and encoder/predictor separation.
