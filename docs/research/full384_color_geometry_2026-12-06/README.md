> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# Full384D color geometry: widening is projection-dependent

[Detailed results and three figures](RESULTS.md) · [GPT handoff](GPT_HANDOFF.md) · [Protocol](PROTOCOL.md) · [Limitations](LIMITATIONS.md) · [Provenance](manifest.json) · [Validation](validation.json).

S7 Red/default radius is1.219 in PCA3D but1.022 in full384D. Full pair-distance Spearman remains0.896. Translation+scale alone explains38.3% on held-out trajectories; Red-oracle orthogonal+scale explains88.7%. TRAIN-only canonicalization also transfers partially to Red, but neither invertibility nor deployment benefit is established.

Original joint D7/S7/C7 seed0epoch5;128 paired states/21 trajectories; CPU cached arrays only. No new inference, training or deployment.
