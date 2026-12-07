> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

# Continuation note — December 5, 2026

SNP5 and real L original-joint D7/S7/C7 H1 analysis is complete. See RESULTS.md, PROTOCOL.md and PHYSICAL_AND_CONTACT.md before interpreting the tables.

S7 action-relative visual NSE is 0.297 (SNP5) and 0.316 (L), below the action-independent baseline 1; all three models beat the within-bank shuffle control. This does not imply block-specific accuracy or deployment success.

Default-only physical readout block top5 regret A/B/C: S7 SNP5 1.886/0.114/0.381; L 2.586/1.846/0.140. C7 L 2.474/1.647/0.050; D7 L 3.326/2.187/0.370. Thus the earlier S7 red anchor diagnosis is not universal. L response repair has a larger point-estimate benefit, but decoded response error still mixes predictor and readout errors. Combined-cost diagnosis differs again; mixed-color readout is not uniformly helpful. Preserve adverse outcomes and paired uncertainty.

L replays the original prefix under actual L physics, with its own goal; 13/15 histories differ from T. SNP5 preserves T physics and uses shared endpoint noise masks across actions, one realization/start. Do not present either as matched-state shape causality or an independent-noise deployment study. Fresh predictors, H3 and additional encoder seeds remain outside this extension. D0 remains the main performance baseline elsewhere.

New private caches: /home/jinwoo/adajepa-visual-robustness/reports/snp5_L_action_20261205. Do not rerun completed extraction or launch training from this note. Audit live jobs separately; no queue was changed.
