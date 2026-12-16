# Paper B v4 • What transfers beyond Red?

[Decision memo in Korean](DECISION_MEMO.md) · [Frozen plan](PLAN_V4.md) · [Claim crosswalk](hypothesis_ledger.csv) · [Status](status.csv) · [Input manifest](run_manifest.json) · [v3](../residual_dr_v3_2026-12-16_0301/README.md)

The clearest counterexample is the agent intervention. The planned C7 interaction is positive even though changing the agent makes Violet decoding worse. The second is C3. A large change in visual ranking influence has little reliable one-step physical benefit.

## Evidence boundaries

The plan was frozen at 03:32:49 EST on 16 December 2026, SHA256 `cd90775ff14be1e94bbde7b96bf42b05fd0874a508e1c0a5ae52c3442b4f2610`. The brief names H3 and H6 without enumerating all IDs. H1–H4 follow the v3 plan, H5 labels its C0 rule and H6 the longitudinal intervention. B1/B2 and C1/C2 are diagnostic IDs. The H1 and H5 **banks** denote one and five model steps, independent of claim numbering.

Reported intervals are descriptive paired 95% percentiles conditional on the fitted models. Common multinomial weights resample 15 independent physical starts or source episodes 10,000 times with RNG 1215. Center all 32 candidates within start, pool energies before ratios and squared errors before roots. No candidate or frame is an independent replicate. Unless labeled otherwise results use joint seed 0. One run cannot measure training uncertainty. Only the new paints were prospective on these familiar checkpoints. No new formal family or adjusted significance tests. The pre-existing H5 decision rule remains separate.

## H2 and H6 • A local pathway and an unresolved training intervention

![Matched energies](matched.png)

[Three-frame results](matched_curves.csv) · [Older two-frame pilot](pilot_two_frame.csv) · [Missing observations](missing_points.csv) · [Pairing](pair_audit.csv)

The shared source has the v3 digest 9098082f1d40bfa7b4f4884571db30a0fed4a0aa26ad7dab8db11415437b8b32. No additional provenance resolves its original mode or color law. The initial output scale cannot identify the cause of collapse. C1-small stays deferred.

One frozen TRAIN cohort contains eight starts, three history slots at stride five, Default/Blue/Green and eight future actions each. Encoder output is one 384-dimensional visual slot. FP64 sums separate within-state color energy from between-state energy of color means. F is the former divided by the sum. Transition is consecutive history energy. Action is within-start and within-color centered endpoint energy. Total equals the two absolute components. The older two-frame pilot measured batch 10 before its update. C6 had lower F (0.560 versus 0.606) and higher appearance energy (144.15 versus 95.23). After 11 completed CPU updates the three-frame readings give the same ordering, 0.504 versus 0.565 and 146.68 versus 94.97. No interpolation.

At epoch 5 C6 and C7 have F of 0.002678 and 0.0000348. Their appearance energies are 0.874 and 0.0101, state energies 325.37 and 289.42 and action energies 61.41 and 40.25. S7 has F 0.450 and action energy 31.17. C7 suppression includes an absolute reduction with substantial state energy, while its smaller action energy versus C6 warrants caution. Direct C6 also suppresses strongly. S6 at epoch 3 has F 0.245 vs C6 0.00358. S6 epoch 5 was unavailable at snapshot.

![Gradient diagnostics](gradient.png)

[Paths](gradient_paths.csv) · [Individual virtual updates](adam_branches.csv) · [Observer test](instrument_test.json)

The v3 identity and Adam calculations are adapted to the same first four cached TRAIN windows, fixed across seven saved weight snapshots. Compare six off-diagonal and three diagonal pairs with identical predictor masks, slots 0/5/10 and detached targets 5/10/15. At each snapshot all four residual branches share weights and inputs. Full encoder gradients include the 394-coordinate MSE, 0.1 inverse and 0.01 SIGReg with common random numbers. CPU FP32 differs from production BF16 and the full 32-window batch. Adam restores saved encoder moments and counters after initialization. Each branch starts afresh from the same weights and state. Finite updates and projections use the separate frozen three-frame cohort.

For half squared visual loss G is ON minus SG for the Cross minus Same contrast. Its balanced identity is 0.75 grad V_app + 1.5 R with R the centered history Jacobian applied in reverse to the future minus current color residual. B is half grad V_app. rho is norm(R)/norm(B), kappa the projection coefficient on B, and J_scale is norm(G)/(1.5 sqrt(future appearance energy)). G_over_total applies the factor 2/394 before comparing with the full Cross ON encoder gradient. Raw app and state projections are dot products. Direct versus SG relative discrepancies were at most 1.18e−5. The identity residual was at most 4.23e−5. These are algebra and numerical checks, with no independent vote or p-value.

The source cosine is 0.982 and scaled norm ratio 0.335. The local Adam contrast is (C ON − C SG) − (S ON − S SG) in post-minus-pre energy. State-relative minus appearance-relative change is +0.0291 at source, +0.0000403 at C7 epoch 5 and +0.0701 at S7 epoch 5. C7's absolute virtual Cross ON appearance change is **positive** (+6.28e−6). Local selectivity cannot establish long-term suppression. Gradient additivity does not extend to Adam or separately trained weights.

### Live handoff

The research checkout started at 8e9b88f and the dirty training checkout at c95ed45. Runtime copies, source hashes and queue IDs are in the manifest. Existing GPU 0 worker pb15_reviewer waits for pusht_overnight15 to finish and acquires the original exclusive locks. S6 was training. GPUs 1 and 2 remain reserved. No device, fit, deployment or worker was restarted. Both SG runs and both references were unstarted. The references stop before batch 300 after exactly 300 updates. The SG budget is 309,645 updates. Native two-frame diagnostics measure pre-update indices 0, 10, 25, 50, 100, 300, 500, 1000, 3000, 185786, 309644 when reached, with post-update diagnostics except the reference stop.

The existing hash-pinned worker is unchanged. A single read-only collector runs in tmux pb4retain using `./cpu sidecar.py`. It copies atomically published reference checkpoints and available SG epochs 1/3/5 to private storage, with a 30 GiB floor. Reference partial saves are expected after 1, 11, 26, 51, 101 and 300 updates. Polling can miss replacements. The collector cannot recover unsaved weights. Native in-process diagnostics remain available independently. No early three-frame SG series is guaranteed.

The versioned replacement is **inactive**. `./cpu versioned_queue.py` checks the command substitutions. Only during an explicitly authorized handover with the old owner absent and before any of the four starts would `./cpu versioned_queue.py --authorized-handover` enter the original scheduler. Its children inherit the scheduler's device environment. Never start a second owner. The four exact child commands in the manifest resolved to the pinned Hydra configs. The observer records completed-update marks 0/1/10/11/25/50/100/300/1000/3000 and epochs 1/3/5, with sparse state archives through 3000 and normal epoch files. Two CPU updates with and without logging matched outputs, gradients, state and RNG digests. The isolated test updates only the encoder. ON/SG first forward and predictor gradients matched, encoder gradients differed. Only the additive visual skip is detached. GPU trajectory fidelity remains untested.

Across 352 cached windows ON/SG specifications match all history and target draws within regime. Cross and Same history colors match 33.8%. These are deterministic input checks. Actual native batch digests must be checked after launch. `./cpu replay4.py C6` and the S6 equivalent prepare a capped 11-update CPU prefix. The optional --execute flag is unused to avoid repeating the existing pilot. It cannot restore historical GPU weights.

After native saves run `./cpu collect4.py` and `./cpu retained_paths.py C7-SG` for each available run name, then `./cpu summarize4.py`. The collector emits contrasts only for measured pairs. Compare SG with the short reference through 300 and historical ON only at equal completed steps with verified data and optimization settings. D_C and D_S are SG minus ON fractions, D_pair their difference. Epoch 5 D_C is primary. No null or seed-consistency conclusion is available.

## H4 • Red, Violet and interventions

![Object readouts](objects.png)

[Contrasts](violet_contrasts.csv) · [Unscaled energies](color_starts.csv) · [Probes](object_probes.csv) · [Start MSE](object_starts.csv) · [Color rule](color_controls.json) · [Raster audit](render_audit.json) · [Pixel modes](paint_modes.json) · [Decoded TRAIN](decoded_pixels.json)

The original H1 bank fixes the physical history, candidate controls, proprioception and goal. Exact replay recovers all Default and Red frames, all previous Violet endpoint and history pixels and the same simulator states. TRAIN radius squared is the centered Default TRAIN feature energy, checked against the mechanism cache. E, L, A and T are centered response, error, offset and offset-error energies. ED and LD refer to the matching Default agent condition. P is predicted offset energy. Divide raw energies by radius squared once. U_D = A/ED, retention = E/ED, tracking = T/A, response = L/E and excess = (L−LD)/radius². Undefined Default tracking is omitted.

S7 minus C7 U_D is +0.577 on Red and +0.499 on Violet. Excess changes from +0.0437 to −0.0392. The sign reversal coexists with Violet response NSE 1.947 for S7 versus 1.211 for C7. S7 retains only 0.359 of its Default energy. S7 tracking is 0.439 [0.393, 0.498] on Red versus 0.944 [0.854, 1.055] on Violet. Corresponding normalized A is 0.179 and 0.240. C7 A rises from 0.0142 to 0.1086. Violet weakens both simple accounts. There is no Violet success estimate.

Readouts use observed Default TRAIN visual features only, 864 windows from 48 episodes. Five grouped folds choose each ridge penalty from 0.1, 10, 100, 1000, 10000 with fold-specific standardization. Freeze coefficients before scoring observed and predicted latents. Position is Euclidean RMSE in 512-world pixels, normalized by root summed TRAIN variance. Relative errors subtract agent from block. Orientation uses sine/cosine with wrapped radians and normalized chord error. Signed bias and projections toward the other object are descriptive. Strata use true contact over the branch, terminal shape intersection, missing agent core pixels and center distances below 60, 60–120 and at least 120. Occlusion is a raster proxy. Poor transfer can reflect remapping.

The live environment paints a white 512 canvas, LightGreen goal and debug shapes, brightens fills by 1.2 with clipping, then resizes via OpenCV to 224. Agent-mask comparisons use paired black/white renders and check identical outside pixels. The first frame has dominant changed RoyalBlue pixels (78,126,255), Violet (156,74,217) and Default (143,163,184). Nominal Violet and Default distances from RoyalBlue are 89.5 and 95.2. The triangle bound rules out matching a 79.9 Default distance and 312.6 agent distance. The locked grid maximized a Lab score, with residual mismatches recorded. Use refined hull distances from the raster audit for numerical precision.

Agent (0,128,56) gives C7 observed block interaction +19.52 px [11.13, 27.31]. Violet changes 32.20→39.59 and Default 16.38→43.29. Both deteriorate. Agent RMSE also deteriorates. This contradicts an absolute Violet rescue. With RoyalBlue held fixed the separate block (24,112,16) reduces C7 block RMSE by 14.89 px versus Violet and raises retention by 0.385. S7 tracking 0.208 [0.174, 0.251] meets the pilot criterion with A/radius² 0.257. That paint is 50.37 RGB units from training Green and 168.43 from Default. Color distance, object confusion and general OOD transfer remain confounded.

## C1 and C2 • Planner diagnostics

![Planner results](cost.png)

[Components](cost_components.csv) · [Candidate costs](cost_candidates.csv) · [Decisions](cost_interventions.csv) · [Paired intervals and leave-one-out](cost_intervals.csv) · [TRAIN lock](scale_lock.json)

The native planner passes the outer MPC iteration to every CEM round. A single initial frame and 25 controls at stride 5 yield T=6. Terminal scoring applies before step 5. Later steps and None use normalized powers of two followed by an extra temporal mean. The single goal broadcasts over time. Native alpha is one. All fixed-bank FP32 totals and torch argsort orders match the runtime function, with exact minimum sets and tie counts reported. CPU tie order may differ on GPU. H1 uses only T=1. The separate H5 path includes three recorded history frames plus five model steps, T=8, tested at steps 0 and 7. It uses the original corresponding encoder goal. These are frozen diagnostics without adaptive replanning.

Within each start, total variance is Var(V)+Var(P)+2Cov. Signed shares assign one covariance term to each component. Flag variance below 1e−12. Rank and top-five overlap compare native with P only. Gaps subtract the physical best from the native choice. C3 and C1 failed their earlier gates. C1 has tiny predicted variance at all 15 Red starts. C1/C5 are collapse controls only.

Predicted H1 Red removal switches are C7 12/15 versus C3 3/15, difference +0.600 [0.333, 0.867], leave-one-out 0.571–0.643. No top ties occurred in these two cells. The observed endpoint difference is +0.467. Mean predicted visual signed shares are 0.963 and 0.294. Agreement between terms can also reduce switches.

Calibration pooled centered predicted costs on eight TRAIN Default starts with 16 matched control sequences and goals. SD ratios 0.2912 and 13.938 fix the C3 multiplier at 47.8652, C7 at its reciprocal. Only scoring changes. Native regret always uses original true costs. Physical block regret is excess squared xy distance in 20 px units plus squared wrapped angle in π/9 units. Pose adds agent xy in 20 px units. All starts count.

C3 Red changes 6/15 choices. Block regret shifts −0.0187 [−0.137, 0.083] and combined pose +0.104. Default block change is +0.041. Reciprocal C7 Red gives −0.315 [−2.245, 1.275], opposite the expected loss. At H5 terminal C7 instead loses +0.532 [0.015, 1.319]. C3 H5 all-frame change is −0.318 [−0.699, 0]. Stage dependence and imprecision support sensitivity only. No evidence establishes mediation or warrants a new deployment from this test alone.

## H3 and H5 • Decoding and replication

[Color-specific readouts](h3_color_probes.csv) · [Episode MSE](h3_color_episodes.csv) · [Paired changes](h3_effects.csv) · [Realized and predicted responses](h3_pairs.csv) · [Raw starts](h3_starts.csv) · [Gate audit](gate_audit.csv)

Frozen visual delta readouts use the same grouped TRAIN procedure. Contact is a linear probability score, with undefined R² inside constant-label strata. Angle change uses wrapped sine/cosine. Each of the five two-axis controls has its own probe. The default_action_R2 column is a common Default anchor. Use the color-specific file for Red. Action optimization targets, block motion, centered latent response and adaptive success measure different quantities.

Red 4→6 action MSE decreases in D and C. In C, action R² rises 0.452→0.726 while displacement R² falls 0.513→0.415, angle R² falls 0.234→0.182 and response NSE worsens +0.085 [0.032, 0.141]. For C5→C7 action R² rises 0.597→0.762, displacement 0.466→0.814 and NSE improves −0.187 [−0.290, −0.112]. D response changes are −0.157 [−0.293, 0.029] and +0.176 [0.015, 0.356] respectively. C7 Default action R² is 0.712 with contact and 0.821 without. Agent motion remains a plausible shortcut. Neither causal predictor use nor full information retention follows. Existing failed gates include C1, C3, D0, D1, D3 and S0. S0 discovery success was 18% Default and 22% Red in v3.

[Replication](replication.csv) · [Per-run logits](replication_cells.csv) · [Original rule](../residual_dr_v3_2026-12-16_0301/PLAN.md)

The first preflight at approximately 03:32 EST found no new C0 results. The existing pb16_C0_v3 monitor checks all 16 required cells every two hours and writes into v3. No duplicate monitor. Epoch 5, evaluation seed 100, 50 tasks from 48 source episodes. C7, D7, D0 means for seeds 1 and 2 are 76, 10, 5 on Red and 82, 90, 64 on Default. Thus Red I = 71 − mean C0 and Default I = 56 − mean C0 in percentage points. Compare Red minus Default for specificity. Both C0 runs are missing. Seed 0 discovery is +44 pp on Red and zero on Default. No substitution. Logits use a half count on successes and failures per run. The unchanged rule requires Red I ≥20 pp and lower paired cluster percentile bound above zero with 10,000 common resamples and RNG 1215. Average runs equally.

## Reproduction and resource use

Run `bash reproduce.sh` from this directory on the research server with the private frozen inputs and caches. The script verifies the original snapshot, then runs CPU-only checks and analyses serially for lower peak RAM. The original execution overlapped rendering, three inference workers, calibration, four even/odd path shards and three gradient workers under nice 15 and idle I/O, one compute thread per worker except the isolated two-thread smoke test. Commands are enumerated in the script. No images, checkpoints, task files or credentials are distributed. The input hashes reference the server's two original checkouts. Run `./cpu verify4.py` for table checks. The artifact is a timestamped snapshot. Later results belong in separate updates. Avoid replacing a lock or editing v3.

The 32-candidate CPU profile took 2.23 s and peaked at 1.00 GiB. Timed shards summed to 510 s for 45 color units, 718 s for 30 complete paths and 772 s for seven gradient snapshots. Approximate CPU work for these cores is 33 minutes excluding setup, rendering, readouts and audits. Peak recorded worker RSS was 5.75 GiB. Initial private footprint was 713 MiB, with about 231 GiB free. Allow another 4 GiB for native retention if all partial and epoch checkpoints appear. Stage completion timestamps and individual shard times are in the manifest. No proxy or GPU inference was used here.

[Exact deferred planner commands](deferred.csv) are for the training checkout after funding, with matching model and dataset paths. Only Hydra config resolution was tested for the distinct templates. Use the existing lease manager, evaluation seed 100 and identical segment sequence, fresh adaptive policy and paired per-episode RNG. Preserve last-layer predictor adaptation, one Adam step at 0.0005, recent five buffer, 20 replans, five executed controls, 200 proposals, ten rounds and top 30. The native segment loader applies block overrides before the rollout creating both initial and goal observations. Before accepting Violet results validate the paint in both and each subsequent render, fixed RoyalBlue and physical task hashes. Do not infer success from the static render audit. At the prior estimate of 0.27 GPU hours per cell, three Violet seed-0 jobs cost 0.81 h, six distinct seed extensions 1.62 h and four optional matched Red jobs 1.08 h. For visual factor q the deployment template divides alpha by q, preserving the mathematical ranking up to a positive scalar. Numerical ties and adaptation still require live checks. No jobs in this file were submitted.

## Decision

**If the skip contributes**, matched SG should weaken Cross suppression beyond Same, with preserved state and action energy, stable absolute components and independent training reproduction. Control consequences require deployment evidence.

**If the skip contribution is weak or indeterminate**, report pairing-associated suppression, strong local alignment at initialization and possible compensation. The present evidence is in this category. A null effect cannot establish that pairing alone caused suppression.

**Next action** is to score the queued epoch-5 intervention against matched historical ON weights using D_C, D_pair and absolute state and action energy before considering more deployments.
