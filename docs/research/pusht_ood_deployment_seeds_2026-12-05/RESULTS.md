> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# PushT SNP1/SNP5/L: five evaluation seeds — complete

Verified December 6, 2026 against all60 completion markers, terminal task records and final summaries.12 reused +48 newly executed cells,3,000 outcomes. Original joint seed0; these are evaluation repetitions, not independent training seeds.

|Model|Condition|100|101|102|103|104|Mean success|
|---|---|---:|---:|---:|---:|---:|---:|
|D0|snp1|34/50|33/50|28/50|29/50|26/50|60.0%|
|D0|snp5|32/50|30/50|28/50|28/50|23/50|56.4%|
|D0|L|30/50|31/50|24/50|25/50|18/50|51.2%|
|D7|snp1|40/50|38/50|42/50|39/50|40/50|79.6%|
|D7|snp5|38/50|39/50|40/50|36/50|37/50|76.0%|
|D7|L|39/50|35/50|37/50|35/50|35/50|72.4%|
|S7|snp1|41/50|42/50|40/50|35/50|36/50|77.6%|
|S7|snp5|34/50|40/50|37/50|31/50|34/50|70.4%|
|S7|L|39/50|35/50|38/50|32/50|43/50|74.8%|
|C7|snp1|41/50|41/50|45/50|37/50|41/50|82.0%|
|C7|snp5|37/50|38/50|45/50|37/50|39/50|78.4%|
|C7|L|37/50|35/50|34/50|35/50|34/50|70.0%|

L uses its separate physical task bank; do not treat it as a pixel-only intervention. SNP uses the fixed corruption protocol. Task overlap across evaluation seeds remains; these are not250 independent training runs or necessarily250 independent trajectories.

[Verification](../paper_b_review_2026-12-06/ood_deployment_verified.json).
