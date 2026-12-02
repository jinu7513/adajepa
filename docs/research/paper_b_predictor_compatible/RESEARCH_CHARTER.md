# Paper B research charter

Scientific question: Which latent properties support accurate action-conditioned prediction and robust control when appearance changes? D0 remains the primary baseline. Domain randomization (D→S), extra cross-color pairing (S→C), joint residual configuration (6→7), and frozen-encoder fresh-predictor comparisons answer different questions.

Four evidence levels: distribution geometry; physical/action content; predictor compatibility; planning utility. Approximate dynamics equivariance is a hypothesis, not an identified transform or proven preserved goal metric. No new loss, architecture, latent weighting or universal rank is proposed.

Primary endpoints: fixed-epoch default/red paired CEM success; native H3 goal-excluded top5 physical regret; action-centered prediction cosine/error/amplitude; default-trained and pooled-TRAIN-color physical readouts. Secondary: spectrum, normalized W2 and head/tail energies. k=4/8/16/32/64/128/full is descriptive; red selects nothing. Red-calibrated maps/readouts remain diagnostic oracles. Preserve counterexamples D7, S0, C4→C5 and D6→D7.

Independent units: joint training seed for model replication, trajectory for probes, start for candidate banks, task for paired deployment. Predictor initialization seeds are not encoder seeds. Keep split namespaces, exact renderer versions, target denominators and checkpoint hashes in every analysis.
