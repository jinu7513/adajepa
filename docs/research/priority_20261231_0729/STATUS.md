# Execution ledger

Validated four-color cells 2/36. Gradient checkpoints 7/26 available. Trajectory measurements 58. Final probe fits 17/18.

## Active at snapshot

- GPU 1 · S7_0_H195V90
- GPU 2 · S7_0_H015V90
- GPU 0 · S7-late_0_fit

See [worker ledger](queue.csv) and [validation](deployment_validation.json). The original bank failure is historical and was superseded by the [strict preflight](../replication_20261227_2156/block2_preflight.json). Pilot failures listed in repair_audit.csv are preflight refusals. Their original failed markers remain until recovery acquires each cell. Actual planner failures require review.

## Matched success by seed (%)

|Model|Seed|Default|Red|Dark orange|Dark cyan|Bright orange|Bright cyan|I (pp), 95% CI|
|---|---|---|---|---|---|---|---|---|
|S7|0|94|76|76|82|—|—|pending|
|S7|1|86|76|—|—|—|—|pending|
|S7|2|82|80|—|—|—|—|pending|
|S7|1–2|—|—|—|—|—|—|pending|
|C7|0|90|84|—|—|—|—|pending|
|C7|1|86|72|—|—|—|—|pending|
|C7|2|78|80|—|—|—|—|pending|
|C7|1–2|—|—|—|—|—|—|pending|
|D7|0|90|4|—|—|—|—|pending|
|D7|1|92|12|—|—|—|—|pending|
|D7|2|88|8|—|—|—|—|pending|
|D7|1–2|—|—|—|—|—|—|pending|

Primary brightness comparison uses training seeds 1–2. A blank indicates missing validation. The pilot has a separate row.

## Delayed SG at epoch 5

- S7-late · F pending · Default pending · Red pending
- C7-late · F 0.8497366853810309 · Default 4% · Red 2%
