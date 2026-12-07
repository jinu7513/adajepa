> **Execution status superseded by the December6 audit.** This document retains its dated protocol/results. For current completion, queue and backup state, use [CURRENT_STATUS](CURRENT_STATUS.md) and its rebuilt report.

> **Status reconciled December 5, 2026:** [Current results and execution status](CURRENT_STATUS.md). S7 joint/OOD/OFF evaluations, all 12 frozen fits and all 40 five-seed deployment cells are complete. Medium D0/D7/S7/S0 training is complete; C0/C7 remain running. Any earlier pending/running statements below describe their original snapshot, not current execution. S6 and fresh-predictor deployment remain unexecuted.

# Latest consolidated findings — December2

[Full current report](research_status_2026-12-02/README.md). The frozen encoder×fresh predictor study is complete: all 12 fits across three predictor initialization seeds. C7 supports Direct prediction well; adding residual lowers red latent/copy error.143→.104 but raises blockXY readout error12.00→14.36px. Fixed-target loss/physics disagreement complements the earlier moving-target concern. All three predictor initialization seeds are complete.

S7 CEM red76%, C7 OFF red80%, and conditional residual×inverse interactions constrain a universal explanation. The report consolidates147 completed deployment cells, all16 OOD results, adaptive controls, geometry evidence and explicit counterexamples. Prior proposed/unlaunched wording below is historical.

# Interpretation clarification: useful directions remain an open hypothesis

The current focus is domain randomization and D7/S7/C7. Failure of top16 **variance** PCs does not reject a compact task-useful or predictor-compatible subspace, nor imply that spreading variance across more dimensions is better. See [the focused comparison](domain_randomization_2026-12-02/README.md) before interpreting the earlier report below.

# December2 mechanistic update

The [dedicated report and all figures](mechanism_analysis_2026-12-02/README.md) supersede earlier pending-S7 statements. C7 retains transferable physical readouts, but low rank/R(16), residual addition and broad rank correlations are insufficient explanations. S0 can rank candidates through proprio despite poor visual information; C4→C5 and D6→D7 can worsen red H3 choices. C7's full-latent readout substantially improves over top16. S7 red CEM76% challenges cross-window necessity; the84% C7 versus76% S7 difference remains uncertain.

See [the explicit hypothesis revision and controlled2×2 design](mechanism_analysis_2026-12-02/HYPOTHESIS_REVISION_AND_ENCODER_PREDICTOR_STUDY.md). It is a proposed experiment, not a completed causal attribution.

## Earlier findings and their original scope

# Findings, counterexamples, and open questions

**Update:** Read the [December 2 report](REPORT_2026-12-02.md) for completed OOD evaluations, S0 results and training-geometry diagnostics. The dated findings below retain their original scope.

All numbers below refer to the dated seed0 snapshot in `evidence/snapshot_2026-12-01/`.
They are descriptive evidence, not a multi-seed claim of general superiority.

## 1. The benefit depends on appearance training

CEM adaptive-ON red success: D0=10%,D7=4%,C0=46%,C7=84%.
The combined model works well in the cross-window family, but the same component
bundle does not rescue D7 from red shift. C/D also changes color exposure, so
S0/S7 are needed before attributing the difference specifically to pairing.

With SIGReg on, the residual×inverse interaction is rate7−rate5−rate6+rate4.
On red/CEM it is +30pp in C and −16pp in D. C−D is +46pp, task-bootstrap95%
interval[16,76]. The corresponding GD contrast is +22pp, interval[−6,50].
These exploratory intervals are not adjusted for multiple comparisons and do
not reflect training-seed variability. The probability scale and low D success matter.

## 2. C7 is already strong without online adaptation

|C7 environment|CEM OFF|CEM ON|ON−OFF|
|---|---:|---:|---:|
|Default|78%|90%|+12pp|
|Red|80%|84%|+4pp|
|SNP5|76%|74%|−2pp|
|L|72%|74%|+2pp|

The shifted-environment performance cannot be explained solely by adaptation.
SNP1 OFF and GD OFF remain missing in this snapshot. Encoder-only and joint
encoder/predictor controls are queued, not completed findings.

## 3. Action readability is not the same as inverse-head accuracy

Default-color C6→C7 linear observed-delta action-probe R²:0.661→0.757.
The actual trained inverse MLP gives0.890→0.887 on the same validation protocol.
On SNP5 the actual head improves0.783→0.833; on L it decreases0.792→0.754.
D6→D7 improves SNP5 reconstruction but worsens red reconstruction.

Therefore residual prediction does not universally improve inverse-head accuracy.
The plausible benefit is a representation that is easier to use for prediction,
not simply a more accurate action decoder. Predicted-delta action decoding is
not independent evidence: the predictor receives the action as input.

Source: [trained inverse-head audit](../../evidence/snapshot_2026-12-01/inverse_head_audit.json).

## 4. Inverse loss on top of residual often improves relative forward prediction

The normalized error is sum||predicted_delta−observed_delta||² / sum||observed_delta||².
One means the error of predicting no change. This normalization removes uniform
scale differences, but does not make differently learned representations identical.

|Environment|C5→C7|D5→D7|
|---|---:|---:|
|Default|0.053→0.031|0.037→0.027|
|Red|0.256→0.066|2.926→4.208 (worse)|
|SNP5|0.119→0.089|0.128→0.090|
|L|0.369→0.170|0.233→0.167|

Decoded predicted block-movement RMSE on red also improves C5→C7:
9.83→5.04px. However, each encoder and predictor was learned jointly. A stronger
test would freeze the respective encoders, train matched fresh predictors, and
compare learning curves and retained physical information.

## 5. Counterfactual actions provide stronger evidence than PCA alone

Corrected tests use15 validation trajectories×32 action sequences, default/red,
H1/H3. Red H1 action-effect fidelity error is0.478 for C5,0.593 for C6,0.291 for
C7,2.052 for D7 (lower is better). These are model-specific latent metrics.
The corrected physical readouts also favor C7 on H1 red, but are probe-decoded
errors, not simulator-state outputs. H3 transfers an H1-trained readout.

Next diagnostic priority: compare actual physical candidate quality, latent cost
on real future images, and latent cost on predicted futures using the same candidate
bank. This can help distinguish goal-metric errors from transition-prediction errors.

Source: [corrected v4 evidence](../../evidence/snapshot_2026-12-01/corrected_v4_report.md).

## Claims not established

- Universal residual/inverse synergy, or C7 dominance in every environment.
- An isolated cross-window effect without the S controls.
- Causal mediation from rank or PCA appearance to planning success.
- Better inverse reconstruction as the sole explanation of better control.
- Generality across training seeds or successful Medium deployment.

The next visual-shift experiments prioritize corruption/occlusion and separately
interpreted layout changes. Dynamics shifts are currently deferred.
