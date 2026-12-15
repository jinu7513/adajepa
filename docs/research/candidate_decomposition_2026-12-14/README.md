# Which action prediction errors affect goal selection?

Frozen S7 and C7 seed 0 encoders, 8,192 training windows, 10,000 updates, three paired fresh initializations. The cached candidate analysis finds worse centered visual prediction for Residual on both encoders. Its selected action has lower mean native regret on Red. Evidence for that regret difference is strongest on S7 and is concentrated in a few decisions.

![Matched H1 comparison](comparison.png)

## Same bank, three questions

Primary H1 held-out Red uses all 32 candidates at 15 starts. Secondary H3 removes exact-goal candidate 0 before centering and ranking, leaving 31. Default is a separate control. All candidates at a start share visual and proprioceptive history. Both predictors receive the same action inputs and goal for evaluation. The goal is used in scoring. No temporal replay Q enters this analysis.

|H1 Red|Total|Common|Response|NSE|RMS ratio|Pooled cosine|Native regret|Pair disagreement|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|S7 Direct|89.14|39.06|50.08|.442|.713|.748|.0983|.130|
|S7 Residual|69.80|15.54|54.27|.479|.679|.723|.0748|.132|
|C7 Direct|61.41|12.76|48.65|.414|.756|.765|.1605|.122|
|C7 Residual|66.70|11.02|55.69|.474|.755|.726|.0954|.146|

Errors are mean squared 384-dimensional vector norms within each encoder. Common is squared error of the candidate centroid. Response is mean squared error after centering predictions and outcomes separately at each start. Their sum matches total per start. Common depends on the candidate distribution. It cannot establish the training objective's priorities.

For each initialization, pool centered vectors over starts. With g = predicted/actual RMS and c = flattened cosine, NSE = (g−1)² + 2g(1−c). Average the terms across initializations. Residual minus Direct gives +.0208 amplitude and +.0162 angular terms on S7, +.0006 and +.0594 on C7. The angular term includes misassignment across candidates. S7's gain contrast spans zero. Both cosine contrasts are negative across all initializations. H1 Red NSE at 1k/3k/10k updates is .566/.440/.442 versus .608/.511/.479 for S7, and .518/.416/.414 versus .559/.490/.474 for C7. Continued improvement leaves optimization as an open explanation.

## Ranking and counterfactual repairs

Use the native terminal cost, visual MSE plus proprioceptive MSE to the same-color encoded goal. Regret is the true encoded cost of the predicted minimum minus the true minimum divided by the true cost range at the start. Pair disagreement counts inverted orders, with half credit for predicted ties and true ties excluded. Native selections match saved choices. Top ties use equal weights. All baseline choices are unique.

|H1 Red|Native|Fix mean|Fix response|Fix visual response only|Swap response with paired model|
|---|---:|---:|---:|---:|---:|
|S7 Direct|.0983|.0785|.0086|.0113|.0829|
|S7 Residual|.0748|.0735|.0057|.0211|.0835|
|C7 Direct|.1605|.1028|.0009|.0194|.1067|
|C7 Residual|.0954|.1062|.0031|.0234|.1486|

Fix mean uses actual centroid plus predicted responses. Fix response preserves predicted centroid and inserts actual centered outcomes. Both modalities are repaired unless specified. These oracle interventions use simulated futures. Swapping takes the other predictor's centered responses with the original mean and needs no future states. A common shift cancels in action differences but can change squared goal-distance rankings through its inner product with response differences.

Residual increases mean per-start normalized centered goal-cost error by .077 on S7 and .147 on C7. Even so, the best candidate can improve. Only 12/45 S7 and 13/45 C7 paired decisions change. S7 start 3 accounts for about 70% of its average native improvement. The S7 contrast remains negative when removing any single start. Its Default contrast is +.044 [−.023, .152]. Avoid extrapolating to all goals.

## Physical sensitivity

Physical costs use simulator endpoints. Combined pose sums agent and block squared distances divided by 20² px² and squared wrapped angle divided by (π/9)². Block cost omits the agent. Each regret subtracts its own candidate minimum. Component regrets need not sum. Position response uses centered block xy RMSE. Angle response uses RMS wrapped error of pairwise angle differences. Both decode with the existing TRAIN Default ridge; observed endpoint decoding is a probe control.

|H1 Red|Combined regret|Block regret|Block after fixing response|Position px|Relative angle °|
|---|---:|---:|---:|---:|---:|
|S7 Direct|9.732|4.963|.463|29.66|32.82|
|S7 Residual|8.869|5.145|.443|25.82|23.39|
|C7 Direct|9.005|5.865|.331|19.95|14.91|
|C7 Residual|8.898|5.162|.826|20.42|15.62|

The observed-latent probe itself gives 36.22 px / 38.65° on S7 and 15.36 px / 6.74° on C7. Predictor smoothing could reduce probe errors. Simulator block regret contrasts span zero for both encoders. S7's combined improvement chiefly reflects agent position. Native oracle choices still incur physical regret. No closed-loop evaluation was run.

## Secondary horizon and uncertainty

H3 Red Direct→Residual NSE is .897→1.029 on S7 and .772→1.040 on C7. Native regret is .0343→.0195 and .0191→.0121. H3 includes autoregressive feedback. The H1 skip cancellation argument applies directly only when the current latent is fixed.

summary.csv gives per-initialization values and 95% percentile intervals using 10,000 paired bootstrap draws of 15 starts shared across predictors. Recompute pooled metrics within initialization and then average. Intervals condition on the trained models, fixed candidate sets and goals. Comparisons are exploratory without multiplicity correction. Neither a universal trade-off nor a closed-loop advantage follows.

Run analyze.py in the local environment to verify source hashes, matched schedules, checkpoints, paired physical data, saved costs, selections and decompositions. sources.json records inputs. The included starts.csv and steps.csv suffice to rerun aggregate.py, checks.py and plot.py with the sibling gate.py. learning.csv covers H1 steps; stability.csv reports changed decisions and leave-one-start-out contrasts. No training or deployment changes.
