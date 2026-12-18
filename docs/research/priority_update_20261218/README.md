# Paper B interim results · 18 December 2026

[December 17 amendment](../priority_20261217/AMENDMENT.md) · discovery seed 0 and replication seed 1 kept separate. Seed 2 is incomplete.

## Cross visual skip gradient

SG blocks the visual residual skip gradient during training. The same forward skip remains. Encoder initialization matched. At steps 0, 1, 10, 11, 25, 50, 100 and 300 the recorded history, target, action, proprioception, probe and RNG digests matched the short ON reference. At step 300 TRAIN appearance fraction was 0.01406 ON and 0.49151 SG. The endpoint uses historical ON, since the matched reference ends at 300.

|Seed 0 epoch 5|C7 ON|C7 SG|
|---|---:|---:|
|TRAIN appearance fraction|0.00003481|0.876251|
|Appearance variance|0.01007|324.386|
|State variance|289.419|45.812|
|Transition energy|28.544|139.040|
|Action energy|40.249|97.803|
|Red centered offset energy A|0.01416|0.60859|
|Red centered action energy|0.34557|0.33520|
|Red action response NSE|0.2911|1.0157|
|Red temporal Q|0.06578|2.90387|

Primary D_C +0.87622. Secondary A difference +0.59444 on 15 × 32 actions. ON meets both suppression thresholds (0.000305 and 0.0465), SG exceeds both. Raw centered offset energy rises from 4.81 to 221.69 before TRAIN radius normalization. State variance falls sharply, so a selective mechanism with preserved state variance is unsupported. Red response accuracy deteriorates even with comparable normalized Red action energy. No SG deployment inference. S7-SG at step 3000 has fraction 0.0522 vs C7-SG 0.4000. D_pair awaits the Same endpoint.

Sources include [native v4 probe subset](probe.csv), [historical curves](../paper_b_v4_20261216_0332/matched_curves.csv), [SG endpoint](../mechanisms_2026-12-15/endpoint_C7-SG.csv) and [joint metrics](../overnight_2026-12-15/mechanism.csv).

## Replication

Run python audit.py for [paired estimates](paired.txt). Intervals use 10,000 paired episode draws with RNG 1215, conditional on the observed runs. Deployment uses adaptive seed 100 and 50 matched tasks from 48 episodes. Latent estimates use 15 paired clusters. E and A divide by TRAIN radius squared. Relative variation divides actual offset energy by Default energy.

Seed 1 S6 to S7 improves temporal tracking NSE by 0.413 and centered NSE by 0.381. Both absolute errors fall while relative variation rises. C6 to C7 centered A falls from 0.16354 to 0.01867, with tracking NSE 1.061 to 1.146. This supports distinct behaviors.

Red gains in percentage points are 30 Cross and 18 Same. The interaction shrinks from +22 in discovery to +12 [−14, 37.25]. Red minus Default interaction is +16 [−6.12, 38.78]. C0 to C7 versus D0 to D7 gives +18 [0, 35.42] versus discovery +44. The frozen C0 rule requires the seeds 1 and 2 mean at least 20 and lower bound above zero. Decision pending.

P50 seed 0 achieved 84% Default and 80% Red with realized switching probability 0.50014. Centered A was 0.03731, between S7 (0.17941) and C7 (0.01416). A single intermediate point cannot establish monotonicity or an optimum.
