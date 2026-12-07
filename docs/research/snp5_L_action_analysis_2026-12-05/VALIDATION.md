> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# Reproduction and validation

Run extract.py with the existing AdaJEPA environment, then analyze.py and report.py with the analysis environment. Absolute input/output paths and checkpoint hashes are recorded in manifest.json and the scripts. Use CUDA_VISIBLE_DEVICES empty and OMP_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS set to 2. Simulation requires SDL_VIDEODRIVER=dummy. Scripts depend on private original datasets/checkpoints and earlier analysis helpers; the public report alone is not a self-contained dataset.

Completed extraction: 30 condition/start banks and 90 model/condition/start endpoint caches. Existing T artifacts and checkpoints were preserved. Private COMPLETE.json records completion; checkpoint identities were checked before/after extraction. L reference replay checks exact state/image determinism. SNP5 physical endpoints remain the original T outcomes. Live dependency hashes were captured during the main run and checked again in analysis.

Duplicate-history encoding was checked against native model.rollout, with differences around 1e-7 on the CPU equivalence samples. Separately, CPU versus historical GPU default-cache calibration passed for all models/fields: maximum relative L2 approximately 0.0116%. The first pilot rejected an overly strict absolute 2e-5 tolerance (S7 maximum approximately 3.99e-5). That log was preserved; the subsequent calibration required both maximum absolute error below 2e-4 and relative L2 below 1e-3. This is a numerical-equivalence tolerance, not condition-specific performance tuning.

Three targeted analysis tests passed. All 1,422 additive physical-error decomposition checks passed; oracle-both maximum numerical regret was 3.55e-15. Single-start strata receive no bootstrap interval. Main extraction summaries total approximately 192 seconds, excluding pilot attempts; no GPU, training, queue or deployment changes were made.

Physical-cost units and angle handling are specified in analyze.py and the preceding anchor/response analysis. Paired repair/readout contrasts and no-contact neutralization are retained as CSV, including negative results. These exploratory intervals condition on 15 starts, a fixed noise realization, fixed readouts and one encoder-training seed.
