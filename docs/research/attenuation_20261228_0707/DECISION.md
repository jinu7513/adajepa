# What survives attenuation?

**Report the absolute response energies together with both normalized errors.** On this fixed PushT panel, tracking below one can coexist with a large response error and even a disadvantage relative to removing the predicted response. ID 12–14 results are exploratory. All means below weight the three training seeds equally. Brackets give pointwise paired 95% intervals from 15 H1 parent episodes, conditional on those fits.

## 1. Different denominators and imperfect compensation

|Fit|ID|Observed retention|Predicted retention|Tracking NSE|Response NSE|Full tracking minus removal|
|---|---:|---:|---:|---:|---:|---:|
|D7|12|.053|.345|.428|3.879|+.151|
|S7|4|1.108|.999|.980|.333|−6.162|
|S7|10|.418|.387|.446|.798|−.078|
|S7|12|.103|.216|.373|1.524|+.055|
|S7|13|.107|.470|.557|3.123|+.238|
|S7|14|.118|.211|.390|1.544|+.063|
|C7|12|.081|.065|.302|.875|−.012|
|C7|13|.074|.083|.320|1.268|+.017|
|C7|14|.124|.223|.426|1.747|+.095|

For S7 ID 13, the Default error, shifted error and direct cross term contribute .249 + .324 − .016 = .557. The response denominator is small, whereas the color difference is close in energy to the original Default response. The observed tracking error exceeds the Default response NSE limit of .256 by .301. Predicted energy remains .315 relative to observed Default energy. The limiting approximation fails here. Averaging start ratios instead of pooling gives 4.972 versus 3.123 for response NSE. For C7 ID 12, the same choice changes 1.089 to .875.

Zero color difference scores 1. Keeping the Default prediction and zeroing the shifted response scores .320 for S7 ID 13. Full minus removal is +.238 [.189, .293]. For C7 ID 12 the sign reverses, −.0123 [−.0214, −.0008]. Small denominators also matter at the dark controls. C7 ID 4 has large cancelling tracking terms.

![Energy and errors](fig1_retention.png)

## 2. A single scalar explains little

For S7 ID 13 the within-start oracle leaves .973 of observed energy unexplained. Cross-fitted scaling leaves .988 [.979, 1.000] and pairwise distance rank correlation remains .801 [.762, .839]. Predicted responses also retain distance order (.842) despite high scaling residual (.942). The S7 ID 4 observed cross-fitted residual is .099. Thus attenuation can coexist with preserved relative distances and altered coordinate directions. These data do not identify a rotation.

## 3. Physical evidence is selective

There are 220 contact and 260 free candidates. With separate centering, S7 ID 12 response NSE is .923 for contact and 6.375 for free. With the original centering it is .924 and 4.030. The more severe mismatch on free actions argues against a purely contact-specific account.

For S7 contact candidates, moving from 4 to 12 increases within-color observed agent displacement RMSE by 29.72 px [25.21, 37.04] and orientation RMSE by .683 rad [.444, .941]. Observed block displacement changes by +.44 px [−3.10, 3.85]. Its predicted-feature counterpart increases by 5.53 px [1.85, 9.03]. C7 shows an observed block displacement change of +1.23 px [−1.81, 4.13]. The evidence is insufficient to establish either equivalence or loss of all block information.

S7 ID 13 block displacement improves by 2.83 px with same-color fitting versus transfer. A TRAIN-only inverse scalar can strongly amplify errors, particularly with small fitted slopes. For S7 ID 12 the scaled block RMSE is 264.84 px versus 16.18 for transfer and 15.50 within color. The privileged agent-only baseline is weak (31.32 px versus 26.83 for zero motion). Adding a residual visual readout improves it by 12.67 px at ID 4 but worsens it by .79 px at ID 12. This diagnostic depends on the residualization and the small contact-enriched calibration sample.

![Geometry and contact probes](fig2_mechanism.png)

## 4. Candidate selection changes, with mixed consequences

For S7 ID 12, predicted mean-to-goal squared distance retains .154 of Default. Total cost rank correlates .944 with learned proprioceptive cost and .852 with visual cost. Native selection changes on 80.0% [62.2, 95.6] of starts averaged across seeds. Scaling only Default responses changes 44.4%, and jointly scaling the response and mean-to-goal vector changes 22.2%. C7 changes 82.2%, 55.6% and 40.0%, respectively. These percentages describe different counterfactuals and cannot be subtracted as mediated fractions. S7 mean physical block regret actually falls from 4.84 on Default to 3.31 on ID 12. A switch alone does not show worse control.

All 540 reference candidate lists reproduced exactly from their source vectors. The separate V5 panel missed the stricter cost comparison on 35 lists (maximum difference 0.00000394). We retained that flag. All 540 complete rankings and selected actions matched. No change to the original vector tolerance was made.

## 5. Closed-loop evidence

At audit, 0/36 new deployment cells were complete. The 18 Default/Red reference cells are separate. ID 12 is the only focal color in the four-color deployment. See [pending list](deployment_validation.json), [refresh instructions](README.md) and [live study](../four36_20261228_0651/STATUS.md).

![Closed-loop coverage](fig3_deployment.png)

## Suggested paper wording

**4.4** On the frozen PushT bank, accurate tracking relative to a zero-difference baseline sometimes coexisted with poor action-response prediction. For S7 on ID 13, observed and predicted response energies retained 10.7% and 47.0% of their respective Default values. Removing the shifted prediction reduced tracking NSE from 0.557 to 0.320.

**5.4** A single scale factor explained little of the shifted response geometry despite substantial preservation of pairwise distance ranks. Agent motion and block orientation became harder to decode, while evidence for reduced block-displacement decodability was mixed. Offline cost rescaling changed candidate choices. Its implications for adaptive closed-loop performance remain untested.
