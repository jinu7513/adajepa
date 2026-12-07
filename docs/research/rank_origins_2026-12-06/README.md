> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# Effective-rank origins: trajectories, action covariance and physical readouts

Completed December6 using existing cached features only. No training, model inference, simulator branch or queue modification.

**Main findings:** Medium C7 rank increases as prediction improves, reversing its early ordering relative to C0. In PushT C6→C7, rank decreases in both state and action responses, but the reduction persists after averaging out TRAIN-color variation. Physical position readout and action fidelity improve for C7, while D6→D7 supplies an adverse red counterexample. Lower effective rank is not a universal causal explanation.

- [01 — Epoch trajectories and missing early checkpoints](01_EPOCH_TRAJECTORIES.md)
- [02 — State versus local/pooled action covariance](02_STATE_AND_ACTION_COVARIANCE.md)
- [03 — Appearance decomposition, physical information and readout transfer](03_APPEARANCE_AND_PHYSICAL_INFORMATION.md)
- [Pre-analysis protocol](PROTOCOL.md) and [explicit post-hoc control](POSTHOC_CONTROL.md)

![Epoch trajectories](epoch_rank_loss.png)

## Reproducibility

[Analysis](analyze.py), [post-hoc control](color_readout_control.py), [plots/reports](report.py), [four synthetic checks](test_metrics.py), [primary provenance](manifest.json), [post-hoc provenance](posthoc_manifest.json), [epoch availability](epoch_inventory.json), [residual-contrast configuration audit](contrast_configs.json).

Run analyze.py, then color_readout_control.py, then report.py with the existing private caches and dataset labels. Analysis uses two CPU threads. Published CSVs include all conditions and metrics; per-episode squared errors are gzip-compressed. Private weights/features are not uploaded.

- [Medium epoch metrics](medium_epochs.csv), [appearance components](medium_appearance.csv), [probe summaries](medium_probes.csv), [per-episode probe errors](medium_probe_per_episode.csv.gz)
- [Within-color control](medium_same_color_control.csv), [mean-target baselines](medium_mean_baseline.csv)
- [PushT state/action ranks](pusht_state_action_rank.csv), [appearance components](pusht_appearance.csv), [physical probes](pusht_probes.csv), [per-episode errors](pusht_probe_per_episode.csv.gz), [paired contrasts](pusht_paired_contrasts.csv)

Validation:113 matched Medium snapshots,36 actual/predicted action-covariance decompositions, four matched PushT probe models, all candidate hashes verified against the previous audited manifest, four synthetic tests passed. No independent training-seed confidence claim; Medium0/7 objective confounding is explicit. D0 remains the main performance baseline, with its Medium analysis retained and its missing PushT candidate bank stated.
