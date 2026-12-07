> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Evidence and experiment matrix

|Question|Comparison|Unit|Current evidence / missing|
|---|---|---|---|
|Color coverage|D0/S0/C0; D7/S7/C7|One joint seed,50 paired tasks|Existing PushT deployment; no new replication|
|Residual under same-window colors|S6/S7|Joint seed0,50 paired tasks|S6 prepared, GPU reserved by Medium|
|Encoder vs fresh predictor|C6/C7 × Direct/Residual|3 predictor initializations;21 validation trajectories|12/12 complete, final CSV in this folder|
|Same-window predictor learnability|Frozen S7/C7 × matched residual|Fresh predictor seeds, same-window schedule|Design only; extra GPU budget needs approval|
|Information vs transfer|Default vs pooled TRAIN-color probes|Grouped physical trajectories|Default and red oracle retained; pooled/mixed TRAIN-color CPU probes completed for D0/D7/S7/C7; see pooled_readout/REPORT.md|
|Second environment|Medium D/S/C0,7|Joint seed0,paired physical tasks|No completed20epoch models or fixed5epoch checkpoint at audit|
|Generalization across training|D0/D7/S7/C7 seeds0/1/2|Independent joint training seed|New8 fits not authorized; existing seed1 registry deferred|

## D0-centered existing CEM ON reference

|Model|Default|Red|SNP1|SNP5|Real L|
|---|---:|---:|---:|---:|---:|
|D0|70%|10%|68%|64%|60%|
|D7|90%|4%|80%|76%|78%|
|S0|18%|22%|pending|pending|pending|
|S7|94%|76%|82%|68%|78%|
|C7|90%|84%|82%|74%|74%|

Reused seed0/epoch5,50-task evidence from ../research_status_2026-12-02 and ../s7_top_axes_ood_2026-12-02/reused_deployment_manifest.json. Pending is not zero. L changes physics.

|Matched residual comparison|Direct control|Residual model|Status|
|---|---|---|---|
|Default-only|D6|D7|Existing, do not infer universal residual gain|
|Same-window|S6|S7|S6 pending; no invented rates|
|Cross-window|C6|C7|Existing|
