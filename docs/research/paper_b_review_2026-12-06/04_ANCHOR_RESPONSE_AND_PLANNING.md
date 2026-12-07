# 04 — Anchor/response: objective dependence, not a universal winner

For actual candidate endpoints z_i and predictions p_i, define error e_i=p_i−z_i. Reference0 gives four repairs: A=p_i; B=z_0+(p_i−p_0); C=p_0+(z_i−z_0); D=z_i. Their remaining errors are e_i, e_i−e_0, e_0 and0. Anchor and response are therefore reference-dependent components, not independent physical modules.

Decoded block-position ranking in S7 Red can improve strongly under oracle anchor repair. Native visual ranking instead favors response repair on the H1/reference0 bank: normalized top1 regret A0.1052, B0.1043, C0.0017. Reference averaging and H3 weaken or reverse some repair effects; S7 H3 reference-averaged anchor repair can be adverse. Changing the scoring objective also changes the definition of a good candidate, so this is not proof that one analysis is wrong or that readout error alone explains the contrast.

Holding predicted proprio cost fixed across visual-repair arms gives S7 Red H1 full-cost A0.106374, visual B0.106225, visual C0.004913, partial D0.004138. C7 gives A0.136569, B0.134014, C0.004559. The held-fixed proprio cost still varies across candidates. Visual-only D is not the full latent oracle.

Full latent D has zero regret against its own native candidate cost by construction, but can have nonzero physical regret. Neither this tautological native optimum nor a physical-readout oracle demonstrates closed-loop success. SNP5/L analysis also rejects a universal S7 anchor-only bottleneck.

The newly registered oracle pilot is the next bounded test: original S7 Default/Red, A versus visual D, adaptation OFF,8 paired tasks per color, reduced CEM search. B/C are candidate diagnostics only. Separate simulators replay complete executed prefixes; every current feedback match is checked before querying future states. A CPU test has exercised actual CEM and a subsequent replan, but no full pilot deployment result exists yet.

Evidence: [native results](../native_anchor_response_2026-12-06/RESULTS.md), [modality controls](../native_anchor_response_2026-12-06/MODALITY_CONTROLS.md), [physical factorial](../anchor_response_factorial_2026-12-04/RESULTS.md), [oracle pilot protocol](../oracle_visual_pilot_2026-12-06/PROTOCOL.md).
