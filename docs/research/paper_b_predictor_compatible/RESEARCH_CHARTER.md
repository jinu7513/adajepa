> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Paper B research charter

Scientific question (refined December4): **When does accurate action-conditioned prediction in latent space translate into reliable goal-conditioned decisions under appearance shifts?** D0 remains the primary baseline. Domain randomization (D→S), extra cross-color pairing (S→C), joint residual configuration (6→7), and frozen-encoder fresh-predictor comparisons answer different questions.

Four evidence levels: distribution geometry; physical/action content; predictor compatibility; planning utility. Approximate dynamics equivariance is a hypothesis, not an identified transform or proven preserved goal metric. No new loss, architecture, latent weighting or universal rank is proposed.

Primary endpoints: fixed-epoch default/red paired CEM success; native H3 goal-excluded top5 physical regret; action-centered prediction cosine/error/amplitude; default-trained and pooled-TRAIN-color physical readouts. Secondary: spectrum, normalized W2 and head/tail energies. k=4/8/16/32/64/128/full is descriptive; red selects nothing. Red-calibrated maps/readouts remain diagnostic oracles. Preserve counterexamples D7, S0, C4→C5 and D6→D7.

Independent units: joint training seed for model replication, trajectory for probes, start for candidate banks, task for paired deployment. Predictor initialization seeds are not encoder seeds. Keep split namespaces, exact renderer versions, target denominators and checkpoint hashes in every analysis.

Current mechanism priority: separate absolute endpoint/goal calibration from action-relative response fidelity using [the cached oracle-anchor/response factorial](../anchor_response_factorial_2026-12-04/README.md). These are diagnostic oracle repairs, not deployment improvements. Preserve adverse combined-regret changes, interaction terms, contact negative controls and horizon-dependent counterexamples. Do not define predictor-friendly representation solely by low latent prediction error.
