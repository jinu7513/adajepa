# Meeting brief: residual collapse and recovery

**Main finding:** C1 and D1 have nearly constant visual representations; SIGReg-containing residual models recover substantial state and transition variation. However, avoiding collapse does not by itself explain OOD prediction or success. No new training, inference or deployment was run.

|Model|Color|State rank†|State variance|Transition RMS|Temporal Q‡|Success %|
|---|---|---:|---:|---:|---:|---:|
|C1|Default|155.478|1.20e-11|4.86e-06|1.18e+06|2.000|
|C1|Red|153.623|1.22e-11|4.86e-06|1.19e+06|2.000|
|C3|Default|7.749|0.451|0.357|0.201|56.000|
|C3|Red|7.431|0.392|0.331|0.543|56.000|
|C5|Default|17.297|326.928|7.217|0.053|64.000|
|C5|Red|16.334|323.632|7.378|0.256|58.000|
|C7|Default|20.914|332.211|7.870|0.031|90.000|
|C7|Red|20.769|332.754|8.103|0.066|84.000|

† Rank uses centered covariance eigenvalue entropy on270 validation windows/15 trajectories. C1's apparently high rank normalizes variation of only~1e-11; it is not evidence of rich information. ‡ C1's enormous Q divides by near-zero transition energy and is ill-conditioned. Preserve the raw value for audit, but do not read it as a meaningful “million-fold” physical error comparison. Success is existing adaptive-ON CEM,50 tasks, evaluation seed100, one encoder-training seed.

![Matched collapse/recovery diagnostics](collapse_recovery.png)

The [precision audit](precision_and_gate_audit.json) finds C1 rank1.10 with float32 centering versus155.48 with float64 centering on the *same*270 windows; C5 remains17.30 either way. Thus the collapsed-arm rank is numerically unstable. Historical independent256-window gates also recorded near-zero variance for C1/D1; their rejected-gate records are preserved.

## What this supports

1. **C1→C5 supports recovery from a near-constant representation.** Default state variance rises from1.20e-11 to326.93; transition RMS rises from4.86e-6 to7.217. C5's Q is0.053 Default/0.256 Red, below copy=1, while success is64%/58% versus2%/2%. This is not simply a beneficial increase in rank: the raw entropy rank actually falls from155.48 to17.30.
2. **C3 disproves “large variance is necessary.”** Inverse-only regularization yields radius0.672 Default, far below C5's18.081, but Q0.201/0.543 and success56%/56%. Small-amplitude representations can retain usable information. Training and readout scale matter.
3. **C5→C7 needs an explanation beyond collapse prevention.** Their state variances are similar (~327–333), but Red Q improves0.256→0.066, full-feature physical readout RMSE24.40→13.93px, and success58%→84%. The cached same-history H3 response NSE improves0.769→0.444; cosine0.631→0.807. This contrast adds inverse learning, not SIGReg.
4. **D5/D7 are essential adverse controls.** Their default representations recover, but Red Q remains2.926/4.208 and Red success12%/4%. Preventing collapse does not guarantee appearance robustness. Cross-color training is a separate factor.

## Same-history action-response supplement

H3,15 histories×32 candidates; separate from the270-window temporal table.

|Model|Default response NSE|Red response NSE|
|---|---:|---:|
|C1|Not cached|Not cached|
|C3|Not cached|Not cached|
|C5|0.246|0.769|
|C7|0.383|0.444|

C7 improves Red but has worse Default H3 response NSE than C5, despite higher deployment success. H1/H3 full results are retained in the CSV.

## What remains unresolved

C1/C3 have no audited same-history candidate response bank. Their temporal transitions cannot substitute for action-relative responses. We therefore cannot establish how much SIGReg's C1→C5 benefit is specifically action-information recovery rather than broader state/temporal recovery. These fixed endpoint comparisons also do not show *when* collapse occurred or whether optimization instability caused it. No independent encoder-seed causal claim is made.

**Suggested meeting statement:** “Residual-only D1/C1 learn almost constant visual representations in this trained cohort. SIGReg restores substantial state and transition variation, while inverse learning can support useful prediction at a much smaller latent scale. Preventing collapse is therefore part of the explanation, but robust prediction and task success additionally depend on how the recovered dynamics remain usable under visual shifts.”

## Evidence and reproducibility

[Detailed metrics and definitions](DETAILS.md) · [Conditional residual effects](CONDITIONAL_EFFECTS.md) · [Pre-analysis protocol](PROTOCOL.md) · [Source hashes](manifest.json) · [Analysis](analyze.py) · [Figures/report generator](report.py).

All16 state/temporal measurements: [CSV](state_temporal.csv). [Trajectory-level terms](per_episode.csv), [paired conditional contrasts](paired_contrasts.csv), [verified deployment](deployment.csv), [separate candidate-response supplement](action_supplement.csv). Missing candidate values are not zeros.
