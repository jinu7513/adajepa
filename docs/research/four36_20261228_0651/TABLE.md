# PushT · 50 matched tasks per cell

Success in percent, mean ± sample SD across three training seeds. Dashes indicate incomplete coverage. Default and Red are historical references.

|Model|Default|Red|ID 0|ID 4|ID 8|ID 12|Four-color mean|
|---|---|---|---|---|---|---|---|
|D7|90.0 ± 2.0|8.0 ± 4.0|24.7 ± 9.0|6.0 ± 2.0|16.0 ± 0.0|—|—|
|S7|87.3 ± 6.1|77.3 ± 2.3|76.0 ± 0.0|79.3 ± 3.1|71.3 ± 3.1|16.7 ± 3.1|60.8 ± 2.3|
|C7|84.7 ± 6.1|78.7 ± 6.1|86.7 ± 4.2|86.0 ± 5.3|76.7 ± 1.2|16.0 ± 4.0|66.3 ± 1.4|

## Matched changes in percentage points

|Group|Model|Orange|Cyan|Mean|Cyan − orange|ID 12 − 8|
|---|---|---|---|---|---|---|
|pilot|D7|+0.0 [-10.4, +11.5]|+6.0 [-4.0, +16.3]|+3.0 [-4.2, +10.4]|+6.0 [-8.3, +20.8]|-6.0 [-16.0, +4.1]|
|pilot|S7|-2.0 [-11.3, +6.2]|-62.0 [-75.5, -47.2]|-32.0 [-40.0, -24.0]|-60.0 [-77.1, -42.0]|-54.0 [-68.8, -39.2]|
|pilot|C7|-12.0 [-24.0, +0.0]|-68.0 [-80.4, -54.9]|-40.0 [-49.0, -30.6]|-56.0 [-72.9, -38.0]|-56.0 [-70.6, -40.8]|
|pilot|S7-C7|+10.0 [-4.0, +23.5]|+6.0 [-6.2, +18.7]|+8.0 [-2.0, +18.0]|-4.0 [-22.0, +13.5]|—|
|replication|D7|-13.0 [-19.6, -6.7]|—|—|—|—|
|replication|S7|-6.0 [-15.6, +4.0]|-63.0 [-75.0, -50.0]|-34.5 [-41.8, -27.0]|-57.0 [-73.5, -40.2]|-55.0 [-68.4, -41.2]|
|replication|C7|-9.0 [-16.0, -2.0]|-71.0 [-80.6, -60.8]|-40.0 [-46.5, -33.2]|-62.0 [-72.5, -51.0]|-63.0 [-74.0, -52.0]|
|replication|S7-C7|+3.0 [-9.0, +14.7]|+8.0 [-3.0, +18.5]|+5.5 [-1.5, +12.2]|+5.0 [-13.0, +22.5]|—|
|pooled|D7|-8.7 [-15.6, -2.5]|—|—|—|—|
|pooled|S7|-4.7 [-11.5, +2.1]|-62.7 [-73.5, -51.3]|-33.7 [-39.3, -28.1]|-58.0 [-72.4, -43.3]|-54.7 [-66.7, -42.7]|
|pooled|C7|-10.0 [-15.3, -4.8]|-70.0 [-79.6, -59.9]|-40.0 [-46.0, -33.7]|-60.0 [-70.0, -49.7]|-60.7 [-70.6, -50.3]|
|pooled|S7-C7|+5.3 [-2.7, +13.2]|+7.3 [-0.0, +15.3]|+6.3 [+1.7, +10.9]|+2.0 [-10.5, +15.3]|—|

## ID 12 and control

D7 retained 5.3% of Default action energy at ID 12. Deployment comparison pending.

S7 retained 10.3% of Default action energy at ID 12. ID 12 minus 4 and 8 gave -62.7 and -54.7 pp. Both observed contrasts were negative.

C7 retained 8.1% of Default action energy at ID 12. ID 12 minus 4 and 8 gave -70.0 and -60.7 pp. Both observed contrasts were negative.

Only the S7 and C7 replication interactions are primary. Compare simple changes before interpreting a negative interaction. Intervals condition on the trained checkpoints and the four selected colors.

![Diagnostics](aligned.png)

![Individual seeds](interaction.png)
