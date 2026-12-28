# Paper B · replication and decision experiments

This memo covers the December 27 launch. [Current validated deliveries](STATUS.md) update independently. See [plan](PLAN.md), [estimates](contrasts.csv), [task outcomes](tasks.csv) and [checks](validation.json). All intervals condition on the fitted checkpoints. The new fits have no role in the historical estimates below.

## What changes the decision

**Representation.** Red H1 was seen before this plan. Without inverse, Same residual changed A by −.1130 and E by −.0355 in seed 0. With inverse the changes were +.0337 and −.0447. J_S(A) was +.1468 [.1066,.1896], while J_C(A) was −.1110 [−.1299,−.0893]. Cross changed A by −.0277 without inverse and −.1387 with inverse. The Same sign reversal in the point estimates concerns representation. The upper component alone is close to zero at its lower confidence limit. Absolute tracking error decreased in both comparisons. Representation scale and joint adaptation remain alternatives. The prospective test requires the complete 16-color J_S(A) in both new seeds.

**Replication with inverse present.** Red A rose on Same in both previously fitted replication seeds (+.0510, +.0405) and fell on Cross (−.1449, −.1248). Mean changes were +.0458 [.0099,.0817] and −.1349 [−.1535,−.1162]. E decreased by .0383 and .1348 respectively. Red success improved by 22 and 32 points. The direct Cross-minus-Same difference was +10 [−7.8,27.5] points and its Red-minus-Default contrast was +10 [−9.2,28.4]. A larger Cross control gain remains uncertain. For the original seed-0 factorial, Red J_S and J_C were +16 and +30 points, difference +14 [−20,45.8]. Cross Default J_C was +6, including C4 at 25/50. These reanalyses do not resolve the missing no-inverse replication.

**Gradient intervention.** Seed 0 increased Cross F by .8762 and decreased Same F by .4480. Held-out Red A rose for both (+.5944 Cross, +.2492 Same). Adaptive control changed by −90 Default and −82 Red points for Cross, −46 and −36 for Same. Red-minus-Default effects were +8 [−2.0,19.6] and +10 [−4.2,25.0]. The floor in Cross and the large Default losses favor broad degradation over a selective Red penalty. The signed F prediction for seed 1 and delayed maintenance test remain separate. The archive at step 300 follows a forward pass, so the delayed launcher requires an optimizer-boundary replay and exact continuation checks. Preservation requires all three plan criteria plus a relevant F change for any selective interpretation.

**Color and planning.** Recomputed frozen V5 S7 minus C7 U_D was +.3224 [.2782,.3600]. S7 tracking NSE was below one for 14/16 colors. ID 6 has upper limit below one, ID 7 lower limit above one and IDs 4 and 15 span one. These are pointwise. The [six exploratory descriptors](descriptors.csv) use 16 colors. The nearest-TRAIN correlation with S7 NSE was .335, range .193 to .493 under deletion. No colors were chosen on these correlations. Cycle changes support and conditional means as well as entropy. Its comparison with P23 cannot identify an entropy threshold.

S7 seed 0 native and visual A_dec reproduce .08022 and .11922. [Cost checks](decision_audit.csv) include all four combinations using each domain's mean relative to its matched goal, fixing the Red nonvisual term, plus original matched costs. Visual squared norm is divided by 384 and learned proprioceptive squared norm by 10. Positive rescaling can change gap energy while preserving ranks. Closed-loop replacement is privileged, changes geometry, and cannot by itself identify mediation.

**Precision.** Among 1,000 eligible segments from 769 labeled episodes the sampler yielded 250 pairs, 230 distinct segments, 217 episodes. Seed 100 was seen. No exact segment match was found in the training state array. Shared upstream parent IDs remain unknown. Overlap is retained in episode clusters. Simulated equivalence power was 2.9% to 60.9% at zero. Median 95% widths ranged from 7.8 to 12.6 points there. Use estimation only. The short CPU engineering check is excluded from inference.

**Generality.** Recovered three existing 20-epoch PointMaze Medium checkpoints. Verified hashes, 50-task terminal histories and the existing physical target checks. Default to redBlock counts were D7 24→3, S7 30→0 and C7 17→2. The apparent Push-T benefit fails to transfer in these observed runs. Lower baseline success, different shift, training budget and hard goals preclude attributing the discrepancy to environment alone. No duplicate maze fits. Fresh predictors and small-output controls are staged only. Compare fixed data, budgets and initialization replicates before pooling any old predictors.

![H1 energies and factorial](factorial.png)
![Measured training geometry](trajectory.png)
![Paired intervention effects](effects.png)

## Additional checks on previously inspected seed-0 fits

The Default-trained linear center readout evaluated at actual Default endpoints deteriorates from 9.22 to 25.55 pixels on Same and 9.01 to 28.83 on Cross. The SG/ON RMSE ratios are 2.77 [1.91,4.60] and 3.20 [2.38,4.90] across 15 paired held-out episodes. This supports broad loss of linear accessibility under early SG. It does not prove erasure of information or determine what delayed SG will do. In 170 Red contact windows, the agent-only displacement baseline has 7.35 pixels per-coordinate MAE. Adding a Default-trained residual displacement readout from observed changes gives S7 9.44 and C7 3.58. Predicted changes give S7 8.54 and C7 2.70. These exploratory results use actual agent movement as privileged input. S7's offset tracking does not guarantee that this physical readout transfers.

With the Red visual goal held fixed for both mean choices and Red learned proprioceptive cost held fixed, substituting the Default centered predicted response changed the S7 seed-0 top choice in just 1/15 starts. The associated physical regret increase of .0352 [0,.1055] disappears on deleting that start. S7 seeds 1 and 2 changed 3 and 4 selections. D7 changed 9, 11 and 13 selections across the three seeds. This leaves room for accurate tracking with weak decision sensitivity. Refer to [fixed Red goal](fixed_red_goal.csv) separately from the V5 matched-goal decomposition.

The [pool audit](overlap.json) identified 14 of 1,000 segment starts matching an individual training frame, including 3 of 250 scheduled pairs. None matched a complete 26-frame segment. These tasks remain in the locked estimand. The duration of shared physical ancestry cannot be recovered from these hashes.

## New matched Cycle deployment

The seed-0 deterministic cycle achieved 43/50 Default (86%) and 38/50 Red (76%) with adaptive CEM, evaluation seed 100. Red minus Default was −10 points [−23.1,+2.0], with two gains and seven losses. On Red the paired comparison against S7 was 0 points [−14.0,+13.7] with six wins and six losses, and against C7 it was −8 [−22.4,+6.1] with four wins and eight losses. Equal marginal counts hide disagreement on 12 tasks. These task intervals do not establish equivalence. Cycle's larger historical H1 A than C7 coexists with substantial Red success. The conditional mapping and pair support remain competing explanations. See [deployment.csv](deployment.csv).

## December 28 follow-up

[Reference mismatch audit](REFERENCE.md) and [seed-0 dry run](dry_run_by_color.csv). The complete bank passed all 153,600 planned candidate-color checks at the original tolerance. In the seed-0 Same condition, both residual contrasts increase A when averaged over the 16 colors. The Red sign reversal is therefore color dependent in this run. Keep the planned replication independent.
