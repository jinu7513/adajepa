# Execution ledger

Validated four-color cells 36/36. Gradient checkpoints 27/27 available. Trajectory measurements 62. Final probe fits 18/18.

## Active at snapshot

- GPU 0 · S7-late_0_default

See [worker ledger](queue.csv) and [validation](deployment_validation.json). The original bank failure is historical and was superseded by the [strict preflight](../replication_20261227_2156/block2_preflight.json). Pilot failures listed in repair_audit.csv are preflight refusals. Their original failed markers remain until recovery acquires each cell. Actual planner failures require review.

## Matched success by seed (%)

|Model|Seed|Default|Red|Dark orange|Dark cyan|Bright orange|Bright cyan|I (pp), 95% CI|
|---|---|---|---|---|---|---|---|---|
|S7|0|94|76|76|82|74|20|-60.0 [-77.1, -42.0]|
|S7|1|86|76|76|76|68|14|-54.0 [-73.5, -34.6]|
|S7|2|82|80|76|80|72|16|-60.0 [-78.0, -42.0]|
|S7|1–2|—|—|—|—|—|—|-57.0 [-73.5, -40.2]|
|C7|0|90|84|88|88|76|20|-56.0 [-72.9, -38.0]|
|C7|1|86|72|90|80|76|16|-50.0 [-65.4, -33.3]|
|C7|2|78|80|82|90|78|12|-74.0 [-88.2, -59.2]|
|C7|1–2|—|—|—|—|—|—|-62.0 [-72.5, -51.0]|
|D7|0|90|4|16|4|16|10|6.0 [-8.3, 20.8]|
|D7|1|92|12|34|8|16|6|16.0 [3.9, 28.8]|
|D7|2|88|8|24|6|16|12|14.0 [0.0, 28.0]|
|D7|1–2|—|—|—|—|—|—|15.0 [6.9, 23.5]|

Primary brightness comparison uses training seeds 1–2. A blank indicates missing validation. The pilot has a separate row.

## Delayed SG at epoch 5

- S7-late · F 0.0019716641885594815 · Default pending · Red pending
- C7-late · F 0.8497366853810309 · Default 4% · Red 2%
