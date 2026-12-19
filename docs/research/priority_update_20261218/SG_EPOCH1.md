# Same and Cross with the visual skip gradient blocked

Interim observation on December 18 at 20:54 EST. Both seed 0 runs began with the same encoder weights. At the [four sampled updates](sg_epoch1.csv), the v4 probe, recorded action, proprioception and RNG digests matched across runs. Rendered histories and targets differed. Epoch 1 counts confirmed 1,981,721 pairs per run, all diagonal in Same and all off-diagonal in Cross.

|Update|Same SG TRAIN appearance fraction|Cross SG TRAIN appearance fraction|
|---:|---:|---:|
|0|0.62148|0.62148|
|300|0.33318|0.49151|
|3,000|0.05220|0.39996|
|61,929|0.00363|0.79912|

At epoch 1 Same SG had lower absolute appearance variance (1.25 vs 313.23) and higher state variance (341.97 vs 78.74). The fraction gap thus reflects changes in both components. Same SG still exceeds the 0.000305 suppression threshold. Its large transition and action energies warrant checking Red prediction separately.

Blocking this gradient allows divergent trajectories under different pairing protocols. The SG-only contrast cannot estimate the pairing by gradient interaction. Historical ON epoch 1 measurements are unavailable in the matched curves. The prespecified epoch 5 comparison and Same SG Red diagnostics remain pending. No deployment conclusion follows from TRAIN geometry.
