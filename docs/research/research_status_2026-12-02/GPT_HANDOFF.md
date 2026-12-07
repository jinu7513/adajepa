> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Research handoff: current evidence and next questions

Start with this file, REPORT.md for detail, and snapshot_manifest.json for the exact cut. Avoid loading all historical reports. Latest user intent: domain randomization and predictor-usable structure, including complementary head/tail information; no universal low-rank claim. Lightweight evaluation concurrency is permitted when measured resources allow.

**Model map:** D default-only; S random same input/target color; C different random input/target colors. Bits residual1/inverse2/SIGReg4. S/C train on default/blue/green; red held out. One encoder-training seed, epoch5.

**Deployment:** Original16 default/red CEM/GD ON64/64 complete; SNP1/SNP5/L CEM ON48/48 complete. Extended matrix136/320 seed0 complete (136/400 historical registry including80 deferred seed1 cells). S0/S7 default/red CEM/GD ON8/8; S7 OOD3/3.147 unique completed cells in this consolidation. S7 GD red newly37/50(74%).

**Core CEM ON:** D7 default/red/SNP1/SNP5/L=90/4/80/76/78%; S7=94/76/82/68/78%; C7=90/84/82/74/74%. D7→S7 supports same-window color diversity in the full7 model. S0 default/red18/22% prevents a claim that randomization universally suffices. C7−S7 red+8pp remains uncertain. L changes physics, not just pixels.

**Interaction:** Red additive residual×inverse success interaction C(noSIG)=+46pp, C(SIG)=+30pp, D(noSIG)=+28pp, D(SIG)=−16pp. C(noSIG) is partly rescue from C1 collapse: C2→C3 itself only54→56%. Preserve negative examples; one seed and exploratory paired-task intervals.

**Adaptation:** C7 CEM OFF→ON default78→90%, red80→84%, SNP5 76→74%, L72→74%. Strong shifted performance already exists OFF. S7 OFF now runs exclusively on GPU2; incomplete resource trial is excluded. C7 encoder/both adaptation remains queued.

**New frozen-target four-cell result, initialization seed0,10k updates:**

|Encoder / fresh predictor|Red visual MSE / copy MSE|Red predicted blockXY RMSE|
|---|---:|---:|
|C6 /Direct|.688|22.15px|
|C6 /Residual|.585|28.15px|
|C7 /Direct|.143|12.00px|
|C7 /Residual|.104|14.36px|

Frozen visual encoders, common frozen action/proprio paths, matched initialization and sample/color schedule.8192train/1024val windows,21valtrajectories. Same default-trained physical readout within each encoder; targets/readouts differ across encoders. C7 also supports Direct prediction well. For both fixed encoders, lower residual latent error coexists with worse red physical error; target drift cannot explain that within-encoder discrepancy. Default C7 residual improves physical error9.49→7.83px. Action shuffling increases red loss substantially. Other initialization seeds remain incomplete as a full replication; none are new encoder-training seeds. No MPC of these new predictors yet.

**Geometry:** W2 full normalized D7/S7/C7=1.110/.957/.183; invariance is not necessary for S7's useful planning. C7 head16 has77.35% state variance but red block readout47.01px versus full15.33px. Tail content can be complementary; S7 physical readout transfer is fragile while action readout benefits. Head/tail goal-cost tuning does not reliably improve held-out C7/S7. Keep state variance, transition energy and score coefficient distinct.

**Operations:** Low-load GD was tested with one companion CEM evaluator. CEM is much heavier. An overly broad utilization guard stopped the OFF trial after GD finished; corrected, preserved, and excluded. Medium D0/GPU1 and D7/GPU0 are training. S7 OFF is running exclusively on GPU2 after C6 Direct seed1 completed (five of12 predictor fits now complete). No active training was killed. CPU analyses can run alongside training; arbitrary evaluation concurrency is not enabled.

**Next decisive work:** finish predictor initialization seeds and S7 OFF, compare default-only versus pooled TRAIN-color physical readouts at a fixed PCA basis, then contact/motion-conditioned content and task-direction prediction errors. Hypothesis: useful organization and transfer of physical/action information matter beyond aggregate latent loss or spectrum size. No improved new objective has been demonstrated.
