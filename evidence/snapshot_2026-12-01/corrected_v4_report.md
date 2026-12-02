# GPT research handoff — corrected remeasurement

Version4: both counterfactual-v1 (identical-color bug) and exact-pose-v3 (stale shape-cache bug) are invalidated. Use this v4 report and its referenced sources. Earlier deployment cells remain separate. Exact-pose feature cache replaces legacy state-stepping renders for these six-model diagnostics.

| Model | Color | State rank | Observed rank | Predicted rank | R16 | Predicted movement RMSE | Legacy RMSE |
|---|---|---:|---:|---:|---:|---:|---:|
| C4 | default | 35.822 | 58.807 | 50.681 | 0.3241 | 9.897 | 9.897 |
| C4 | redBlock | 33.586 | 55.930 | 48.095 | 0.3186 | 11.581 | 11.721 |
| C5 | default | 17.297 | 18.491 | 17.086 | 0.8192 | 7.372 | 7.349 |
| C5 | redBlock | 16.334 | 17.578 | 16.369 | 0.8283 | 9.833 | 9.759 |
| C6 | default | 51.516 | 84.974 | 75.701 | 0.1872 | 9.196 | 9.218 |
| C6 | redBlock | 49.121 | 80.389 | 73.429 | 0.1933 | 11.587 | 11.625 |
| C7 | default | 20.914 | 22.070 | 20.754 | 0.6936 | 4.838 | 4.816 |
| C7 | redBlock | 20.769 | 21.558 | 20.628 | 0.6919 | 5.042 | 5.048 |
| D6 | default | 38.071 | 67.018 | 57.031 | 0.2896 | 7.441 | 7.463 |
| D6 | redBlock | 24.434 | 66.655 | 50.944 | 0.2306 | 33.192 | 33.168 |
| D7 | default | 21.167 | 22.075 | 21.124 | 0.6724 | 4.846 | 4.828 |
| D7 | redBlock | 13.498 | 28.192 | 20.827 | 0.5485 | 29.555 | 29.304 |

## Counterfactual evidence

15 independent validation trajectories ×32 candidate action sequences,5 primary models, default/red, H1/H3. Live colored shapes and unchanged physics verified. Physical readouts refit using exact-pose train/default cache, saved in the versioned corrected-readout directories. H3 physical decoding remains an H1-readout transfer diagnostic. Latent fidelity, physical oracle outcomes and ranking do not depend on the physical readout. No fresh training seeds. No causal mediation claim.

### H1 action-effect fidelity (lower is better)

| Model | Color | Ratio of sums | Cluster95% interval |
|---|---|---:|---|
| C4 | default | 0.41541243116055987 | 0.3675835388124539 – 0.4660279343965453 |
| C4 | redBlock | 0.508089925041902 | 0.45722310838214414 – 0.568163500620087 |
| C5 | default | 0.27587413964470003 | 0.22769376183707615 – 0.3336736267180113 |
| C5 | redBlock | 0.4777835995225573 | 0.3804291272521372 – 0.6048913121094739 |
| C6 | default | 0.4920207644558535 | 0.4501105621925609 – 0.537352835768462 |
| C6 | redBlock | 0.593104506296115 | 0.5500210700352379 – 0.6485943912606023 |
| C7 | default | 0.24492205087526703 | 0.20375461911792278 – 0.28820632320845124 |
| C7 | redBlock | 0.29110537456855384 | 0.23554783490056588 – 0.35632723535060407 |
| D7 | default | 0.22441081831955187 | 0.18642529168343258 – 0.26491370686837673 |
| D7 | redBlock | 2.0516608700525136 | 1.7883246236348735 – 2.402403525296743 |
### H3 action-effect fidelity (lower is better)

| Model | Color | Ratio of sums | Cluster95% interval |
|---|---|---:|---|
| C4 | default | 0.45003067436511385 | 0.3904130160992269 – 0.5161062407160244 |
| C4 | redBlock | 0.6516252167432959 | 0.5827167171578563 – 0.7196639522499728 |
| C5 | default | 0.2463220808177343 | 0.1866368369792368 – 0.32193951706172147 |
| C5 | redBlock | 0.7691424863675586 | 0.6662455360598463 – 0.9113760393993919 |
| C6 | default | 0.6103530367187248 | 0.5437812806143123 – 0.6887090401022271 |
| C6 | redBlock | 0.9069084253524771 | 0.8354229753136923 – 0.9814148752401111 |
| C7 | default | 0.38326147924826437 | 0.34472968403887916 – 0.42659607628250024 |
| C7 | redBlock | 0.4442672850258826 | 0.4106299331138675 – 0.4874631548125029 |
| D7 | default | 0.3967368453574662 | 0.36155828514926724 – 0.43769862280577104 |
| D7 | redBlock | 3.6598489979595135 | 3.058875771323085 – 4.556328983883962 |

## Current deployment scope

# C4-C7 SNP5 and real L factorial

Epoch5, CEM adaptive ON, default color, 50 paired tasks per condition. All four models use SIGReg and cross-window training. C5/C7 results are reused with identity validation.

| Model | SNP5 | Real L |
|---|---:|---:|
| C4 | 30/50 (60%) | 20/50 (40%) |
| C5 | 33/50 (66%) | 22/50 (44%) |
| C6 | 39/50 (78%) | 25/50 (50%) |
| C7 | 37/50 (74%) | 37/50 (74%) |

SNP5 samples salt and pepper separately at0.05 with replacement. L changes geometry, physics and replay-generated goals. Pair tasks within conditions. One training seed; this ON-only experiment does not isolate adaptation gain.


## Remaining uncertainty

D4/D5 and S controls follow original workers; inclusion is not implied by completion of this six-model report. Replication, corrected contact-event/reconstruction-specific analyses, long-horizon MPC attribution and P4/P5 remain separate. Training and gate metadata were not changed. P0/P1 original paired task statistics are in20261201_v1; only its counterfactual color analysis is invalid.

## Additional verification and H1 physical evidence

All6 v4 result JSONs are finite and identify exact-pose-probe-v4. In a20-frame live-rollout check, pose-rendered images matched live renders exactly (all pixel-channel differences0); this check supplements translation and no-physics-step regression tests, not universal validation.

H1 counterfactual red mean per-start block RMSE differences (C7 minus comparator),paired trajectory bootstrap20000,seed20261201,n15: versusC5 −3.909px [−6.472,−1.553]; versusC6 −4.043px [−7.238,−0.678]; versusD7 −12.755px [−17.352,−8.680]. Readouts fit corrected default-train observed deltas and applied to predicted deltas. Exploratory single-training-seed results; not direct simulator-state prediction or proof of pusher-independent causal information. H3 uses transferred H1 readouts and is separately qualified.

## Update: all16 completed, December1 14:55 EST

64/64 default/red CEM/GD adaptive-ON cells now validated. D4 CEM default/red52%/2%,GD54%/4%. S0/S7 have started training; no S evaluation yet.

SIGReg-on residual×inverse interaction I=rate7-rate5-rate6+rate4: D CEM default−4pp,red−16pp; C CEM default+6pp,red+30pp. C-minus-D interaction red+46pp, paired-task95% bootstrap[16,76]. GD red corresponding contrast+22pp[−6,50].20000 resamples,seed20261201. Single training seed, exploratory unadjusted intervals; low D red success and success-probability scale matter. This supports a conditional appearance-training interaction, not universal residual/inverse synergy and not a cross-window-only causal claim. D/C confounds color exposure and pairing; S controls still pending.
