# Meeting summary

We tested whether visual skip gradients sustain appearance structure and whether strong Red control requires online adaptation. We replayed the first 300 updates, switched off only the identity gradient, tested frozen physical probes and compared virtual Adam updates at the same weights.

The two pairing regimes diverged after the switch. Same lost most of its appearance fraction by epoch 1, while Cross regained it. Blocking the gradient also impaired Default block readout in both seeds. At initialization the Same fraction could rise because state variance fell faster than appearance variance. A selective appearance mechanism is therefore too narrow.

Without adaptation, replication Red success remained 70% for Same and 72% for Cross versus 8% for Default-only training. Adaptation helped Same. The Cross interval remains inconclusive.

The four-color deployment failure was a stale input hash before planning. Recovery passed two 50-task checks. S7 seed 0 reached 82% on Dark Cyan and 76% on Dark Orange. The [ledger](STATUS.md) tracks brightness contrasts and final delayed Same control. The relationship between response attenuation and control, gradient effects across minibatches, and the role of inverse dynamics remain open.
