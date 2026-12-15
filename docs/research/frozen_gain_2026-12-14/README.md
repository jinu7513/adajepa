# Why Red action prediction deteriorates on frozen D7

D7 learns a weakly useful direction and amplifies it too much. Red calibration removes most excess response error over zero but leaves about twice the calibrated error of S7 or C7. It changes actions without a reliable H1 regret benefit.

![Residual learning curves](residual.png)

## H1 Red, three paired predictor initializations

|Encoder and predictor|Step|Q|RMS ratio|Cosine|Response NSE|Held-out NSE|Native regret|
|---|---:|---:|---:|---:|---:|---:|---:|
|D7 Residual|100|1.074|.126|.200|.967|.961|.3212|
|D7 Residual|3,000|2.539|1.267|.266|1.933|.931|.0393|
|D7 Residual|10,000|2.430|1.167|.293|1.680|.917|.0670|
|D7 Direct|10,000|4.423|1.365|.297|2.066|.915|.0430|
|S7 Residual|10,000|.213|.679|.723|.479|.4795|.0748|
|S7 Direct|10,000|.713|.713|.748|.442|.442|.0983|
|C7 Residual|10,000|.098|.755|.726|.474|.476|.0954|
|C7 Direct|10,000|.149|.756|.765|.414|.415|.1605|

Q is a separate temporal cohort. [Direct curves](direct.png) and [methods](METHODS.md) describe the design. One frozen seed 0 encoder per family limits generalization.

From step 100 to 10,000 D7 Residual cosine rose by .094 [.049, .142]. In NSE = 1 + g² − 2gc, mean g² increased by 1.348 and mean 2gc by .635. Net NSE rose .713 [.481, 1.059]. The near-zero early predictor was barely better than zero. From 3,000 to 10,000 g² fell .241, 2gc rose .012, and NSE recovered .253 [.103, .385]. Direct also recovered late, with cosine falling from .316 to .297.

At 10,000 the best global Red multiplier was .252. Its in-sample NSE was .914. Holding out each start gave .917 [.885, .950] with pooled cosine .288. Even fitting a separate oracle scalar on each start yielded .897. Default-only transfer gave 1.564. D7's held-out NSE exceeded S7 by .438 [.361, .511] and C7 by .442 [.365, .513]. Residual errors include poor correspondence across actions or directions within starts. Scaling alone cannot distinguish those.

## Appearance and decisions

The D7 Residual centered error identity changed from 38.25 = 113.68 + 74.90 − 150.32 (rounded) to 66.45 = 55.37 + 70.37 − 59.29. Default errors and appearance tracking errors cancelled less. Their cross term increased by 91.03 [71.68, 110.20]. The tracking error change alone was −4.53 [−13.10, 4.27]. This is algebraic dependence, not a causal pathway. C7's final tracking error was only 5.59 on energy 4.81 despite NSE 1.162. Temporal D7 tracking NSE went from .983 to 1.300 on the separate 1,024 windows.

D7 Residual native regret fell .254 [.149, .367] over 100→10,000 while response NSE rose. At the final step Red gain calibration switched 16 of 45 choices and changed regret by +.0112 [−.0125, .0477]. Omitting one start gave changes from −.0053 to +.0164. Simulator block regret rose from .594 to 1.041. True visual response repair gave native regret .0327, visual mean repair .0893, full visual repair .0064, paired Default response substitution .0748. The separate all-modality oracle has zero native regret by construction. H3 gain correction increased native regret by .0089 [.0027, .0156]. Fixed-bank results cannot establish deployment performance.

A controlled loss ablation targeting centered action correspondence is warranted alongside a gain control. Preserve endpoint and goal metrics. No training was run.

The primary tables are [summary](summary.csv), [paired contrasts](contrasts.csv), [seeds](seeds.csv), [starts](starts.csv) and [leave-one-out regret](leave_one_out.csv). Temporal files use a separate prefix. See [validation](validation.json), [manifest](manifest.json) and [commands](commands.sh).
