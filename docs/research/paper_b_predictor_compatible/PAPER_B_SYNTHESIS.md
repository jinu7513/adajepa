> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](../CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](../CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Beyond latent invariance: predictor-compatible representations

Question: can appearance-dependent representations support robust control through action-conditioned predictability and useful decisions, without globally aligned absolute coordinates? Motivation: S7's red probe transfer fails while control remains useful; C7 transfers absolute coordinates better but does not establish superior fixed-bank decisions. Distribution distance alone cannot explain these outcomes.

Supported: domain diversity can help the full recipe (D7→S7) without strict color invariance; physical readout transfer is not equivalent to information absence; head/tail content is task-dependent; lower fixed-target latent error can accompany worse physical decoding. D0 is the baseline, not an ablation of one factor from C7. S0, D7 and adverse residual pairs limit general claims.

New audit: all12 frozen C6/C7×Direct/Residual fits completed. Three predictor initializations repeat the red disagreement: residual lowers prediction/copy but worsens decoded block XY for both encoders. C7 default benefits from residual; C6 default worsens. Encoder-training replication is still missing. Final raw values are in frozen_predictor_final.csv. These are readout outcomes, not deployment effects.

Overlap vs correspondence: default-fitted actual/predicted top16 effect-span overlap S7.850 exceeds C7.799, while red per-action cosine S7.731 is below C7.807. Sharing a span does not align each action with the correct vector, amplitude or sign. Neither overlap nor invariance ensures native goal ranking. S7/C7 H3 regret difference remains uncertain; proprio contributes.

S7 red/L success and lower SNP5 rate do not rank general robustness. One training seed,50tasks,corruption realization uncertainty and changed L dynamics prevent that conclusion. Medium replication remains unmeasured, not positive evidence.

Competing explanations: appearance-conditioned readout coordinates; encoder/predictor coadaptation; predictable but task-weak targets; proprio and MPC feedback; score scaling. No equivariant transform has been identified. No causal mediation claim or new method is established.
