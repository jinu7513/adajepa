> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Head/tail trade-off protocol, declared before new computation

CPU/cache analysis; do not change active training or deployment. Existing source bundle: `../subspace_geometry_followup_20261202`. This study reuses previously analyzed trajectories; held-out folds are held out from this parameter selection, not a newly untouched research test set.

Separate three questions:
1. Where to split: k=4,8,16,32,64,128 of384 axes, in train/default state PCA or default-fitted realized/predicted action-effect PCA. The latter two use the existing3grouped folds:10fit starts/5held-out starts, H3 bases. H1 is a transfer diagnostic using the H3-fitted policy/basis.
2. How much weight: alpha=0,.125,.25,.375,.5,.625,.75,.875,1 is the HEAD coefficient. Raw metric=2alpha*top +2(1-alpha)*tail; alpha=.5 exactly recovers native visual cost. alpha is NOT a fraction of retained dimensions or of realized cost energy.
3. What information: train-only head/tail/full physical/action ridge probes, plus per-band candidate response fidelity, appearance shift and signal energy. Tail contains both useful information and error/appearance sensitivity; neither is presumed dominant.

For goal scoring report visual-only, raw visual+unchanged proprio, and fit-default-energy-calibrated visual+unchanged proprio. Calibration rescales weighted visual cost to match the full visual mean on the10fit/default starts, preventing a trivial mean visual/proprio rebalance. All calibration and k/alpha/basis selection exclude held-out starts and red. Raw and calibrated anchors atalpha=.5 equal native cost exactly. A separate selected uniform visual-gain control checks whether improvement is only pathway reweighting.

Primary selection: mean top5 physical-proxy regret, H3 default, exact-goal candidate excluded(31proposals). Select jointly over basis/k/alpha using10fit starts. Evaluate all15held-out predictions once, both default and paired red; transfer to H1(32proposals,7/15feasible). Also report a one-standard-error improvement guard as an exploratory stability heuristic, not a significance correction. A retrospectively best red configuration is labelled descriptive/oracle and is never called held-out improvement.

Tie-aware expected elite metrics; paired10,000bootstrap draws over15starts conditional on fitted/selected policies. Intervals omit model-selection/basis-refit uncertainty and multiple-comparison correction. Record fold-specific choices and training versus held-out regret. No claimed optimal architecture ratio or improved closed-loop planner.

Physical probes: seven models with full256train/128validation-window caches(C5,C6,C7,D7,S0,C0,S7);21validation trajectories. PCA refit inside3TRAIN-trajectory folds for ridge selection; no red fitting. Use a common FULL-feature RMS across bands within each fit; no per-axis whitening. Alpha grid1e-4,1e-3,.01,.1,1,10,100,1000. State probes:blockXY andangle sin/cos; observed temporal-change probes:block displacement/rotation and normalized10Daction. Keep these separate from15-start candidate effects and previously published probe tuning.
