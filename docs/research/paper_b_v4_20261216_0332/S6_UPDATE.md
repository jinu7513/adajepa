# S6 follow-up · 17 December 2026

The previously missing S6 epoch 5 point is available. This supplement preserves the original v4 snapshot. Use [S6 endpoint](s6_endpoint.csv), [paired latent changes](s6_paired.csv) and [deployment interactions](../overnight_2026-12-15/interactions.csv) at this commit. Run `./cpu s6_endpoint.py` on the server with the v4 inputs and overnight results from c995c25.

| Claim | Scope | Seed | Regime | Default 6→7 | Red 6→7 | Red minus Default change |
|---|---|---|---|---|---|---|
| H4/B1 | Retrospective | 0 | Same | 68→94% | 50→76% | 0 pp |
| H4/B1 | Retrospective | 0 | Cross | 70→90% | 36→84% | +28 pp |
| H4/B1 | Retrospective | 0 | Default only | 70→90% | 10→4% | −26 pp |

Adaptive deployment used evaluation seed 100 and the same 50 tasks from 48 source episodes. Switching from Direct to Residual with inverse and SIGReg present improved Same equally in both domains. Cross narrowed its Red deficit by 28 pp more than Same (paired 95% interval +3.85 to +54.00 pp). This exploratory interaction is conditional on the measured runs.

At 309,645 updates S6 TRAIN appearance fraction is 0.2443, close to its epoch 3 value 0.2445. S7 ends at 0.4501. On the separate 15-start, 32-action H1 bank, Same offset tracking NSE falls 0.848→0.439 (change −0.409, interval −0.510 to −0.316). Its normalized offset energy changes 0.146→0.179 with an interval for the difference that includes zero. Cross offset energy falls 0.153→0.014 (change −0.139, interval −0.154 to −0.123), while its tracking ratio worsens on the much smaller denominator. Both improve Red response NSE. Intervals use 10,000 paired source resamples, RNG 1215. These results support different representation and prediction behaviors. They leave the role of skip gradients and training-seed reproducibility open.
