# PushT · 50 matched tasks per cell

Success in percent, mean ± sample SD across three training seeds. Dashes indicate incomplete coverage. Default and Red are historical references.

|Model|Default|Red|ID 0|ID 4|ID 8|ID 12|Four-color mean|
|---|---|---|---|---|---|---|---|
|D7|90.0 ± 2.0|8.0 ± 4.0|—|—|—|—|—|
|S7|87.3 ± 6.1|77.3 ± 2.3|76.0 ± 0.0|—|—|—|—|
|C7|84.7 ± 6.1|78.7 ± 6.1|—|—|—|—|—|

## Matched changes in percentage points

|Group|Model|Orange|Cyan|Mean|Cyan − orange|ID 12 − 8|
|---|---|---|---|---|---|---|
|pilot|D7|—|—|—|—|—|
|pilot|S7|-2.0 [-11.3, +6.2]|-62.0 [-75.5, -47.2]|-32.0 [-40.0, -24.0]|-60.0 [-77.1, -42.0]|-54.0 [-68.8, -39.2]|
|pilot|C7|-12.0 [-24.0, +0.0]|-68.0 [-80.4, -54.9]|-40.0 [-49.0, -30.6]|-56.0 [-72.9, -38.0]|-56.0 [-70.6, -40.8]|
|pilot|S7-C7|+10.0 [-4.0, +23.5]|+6.0 [-6.2, +18.7]|+8.0 [-2.0, +18.0]|-4.0 [-22.0, +13.5]|—|
|replication|D7|—|—|—|—|—|
|replication|S7|—|—|—|—|—|
|replication|C7|—|—|—|—|—|
|replication|S7-C7|—|—|—|—|—|
|pooled|D7|—|—|—|—|—|
|pooled|S7|—|—|—|—|—|
|pooled|C7|—|—|—|—|—|
|pooled|S7-C7|—|—|—|—|—|

## ID 12 and control

D7 retained 5.3% of Default action energy at ID 12. Deployment comparison pending.

S7 retained 10.3% of Default action energy at ID 12. Deployment comparison pending.

C7 retained 8.1% of Default action energy at ID 12. Deployment comparison pending.

Only the S7 and C7 replication interactions are primary. Compare simple changes before interpreting a negative interaction. Intervals condition on the trained checkpoints and the four selected colors.

![Diagnostics](aligned.png)

![Individual seeds](interaction.png)
