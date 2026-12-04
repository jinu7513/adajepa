from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
read=lambda f:list(csv.DictReader((R/f).open()))
a=read('response_summary.csv');b=read('ranking_summary.csv');raw=read('response_per_start.csv');rank=read('ranking_per_start.csv')
def select(rows,**kw):return [x for x in rows if all(x[k]==str(v) for k,v in kw.items())]
def one(rows,**kw):
 out=select(rows,**kw);assert len(out)==1,(kw,len(out));return out[0]
boot=np.random.default_rng(20261207).integers(0,15,(10000,15));contrasts=[]
for what,target,field,rows,extra in [('physical_response','block_xy','total_mse',raw,dict(stratum='all')),('ranking','block_xy','top5_regret',rank,dict(method='decoded_predicted')),('ranking','block_pose','top5_regret',rank,dict(method='decoded_predicted')),('ranking','combined','top5_regret',rank,dict(method='decoded_predicted'))]:
 key='target' if what=='physical_response' else 'objective';vals=[]
 for reg in ['default256','mixed256']:
  vals.append(np.array([float(one(rows,model='S7',color='redBlock',readout=reg,start=s,**{key:target},**extra)[field]) for s in range(15)]))
 diff=vals[1]-vals[0];lo,hi=np.quantile(diff[boot].mean(1),[.025,.975]);contrasts.append(dict(model='S7',color='redBlock',contrast='mixed256 minus default256',measurement=what,target=target,metric=field,mean=float(diff.mean()),ci_low=float(lo),ci_high=float(hi)))
with (R/'paired_readout_contrasts.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(contrasts[0]),lineterminator='\n');w.writeheader();w.writerows(contrasts)
s='''# Physical action-relative response: results

## Main finding and boundary

The existing S7 red action-relative latent fidelity does **not** directly establish accurate block physical prediction. Default-trained readout has substantial error even on actual candidate endpoint latents. A matched-state, matched-row-budget TRAIN-color readout reduces block-response error, but this does not yield lower action-ranking regret on this bank. Predictor/readout error cancellation is material. No new model, simulator run or deployment was performed.

All results use existing joint seed0 epoch5, H1 (five simulator controls),15 VAL starts x32 candidates, default/red. Responses subtract recorded candidate0; all31 other actions are included. Root-mean start MSE is reported as RMSE (not mean start RMSE). Models have separate fixed TRAIN-only full384D readouts; no red fitting or selection. Default256 and mixed256 use the identical256 physical states; mixed256 assigns86 default,85 blue,85 green rows. These are diagnostic probes, not fresh world-model predictors.

## Red physical response readout

Each cell is actual-latent readout RMSE / predicted-latent readout RMSE. Smaller is better, but actual-latent error is not a lower bound.

|Model|Readout|Agent XY (px)|Block XY (px)|Block angle (deg)|
|---|---|---:|---:|---:|
'''
for m in ['D7','S7','C7']:
 for reg in ['default256','mixed256']:
  vals=[one(a,model=m,color='redBlock',readout=reg,group='all',target=t) for t in ['agent_xy','block_xy','block_angle_deg']]
  s+=f'|{m}|{reg}|'+ '|'.join(f"{float(x['readout_rmse']):.2f} / {float(x['total_rmse']):.2f}" for x in vals)+'|\n'
s+='''
Reference true response RMS is118.92px agent,24.49px blockXY,12.30deg block angle, common across models/colors. Thus agent movement supplies large physical variation, but physical units and latent sensitivity differ; this does not quantify how much of latent cosine comes from the agent. Agent readout errors are substantial even for actual latents, so no clean agent-versus-block attribution of latent fidelity is established.

S7 default appearance, default256 probe: actual/predicted block response RMSE12.80/17.27px, angle6.90/9.60deg. Under red the same probe gives47.10/41.54px and31.26/28.63deg. This exposes a major readout transfer limitation, not proof that red block information is absent. Mixed TRAIN colors improve S7 red block readout; D7's mixed readout instead worsens, and C7 changes little. No universal color-pooling benefit is claimed.

## Decomposition: separate readout and predictor-induced error

For XY or sin/cos response, let b=decode(actual response)-true physical response and e=decode(predicted response)-decode(actual response). Then totalMSE=E||b||²+E||e||²+2E[b·e]. Readouts are applied to endpoint latents before subtraction. Linear XY/sin/cos maps give exact decomposition. Wrapped angle RMSE is separate and is not assigned this Euclidean decomposition.

S7 red blockXY, units px²:

|Readout|Actual-latent readout MSE|Predictor-induced MSE|Signed cross term|Total MSE|
|---|---:|---:|---:|---:|
'''
for reg in ['default256','mixed256']:
 x=one(a,model='S7',color='redBlock',readout=reg,group='all',target='block_xy')
 s+=f"|{reg}|{float(x['readout_rmse'])**2:.2f}|{float(x['predictor_increment_rmse'])**2:.2f}|{float(x['cross_term_mean']):.2f}|{float(x['total_rmse'])**2:.2f}|\n"
s+='''
Predicted-latent physical RMSE being smaller than actual-latent readout RMSE reflects cancellation, not a superior ground-truth target or proof that the predictor repairs physical state. AllXY/sin-cos decompositions are verified numerically. The predictor is unchanged between readouts; changes in decoded errors are diagnostic sensitivity to the coordinate-to-physics map.

## Contact regimes

Precontact is fixed before branching:6 contact starts and9 noncontact starts. It is the primary stratification. Future-contact strata classify each candidate/reference pair according to whether either branch makes contact during the forecast; these are outcome-defined descriptive subsets, not causal groups.

S7 red blockXY:

|Readout|Stratum|Starts|Pairs|Actual-latent RMSE|Predicted-latent RMSE|True response RMS|
|---|---|---:|---:|---:|---:|---:|
'''
for reg in ['default256','mixed256']:
 for group in ['precontact','pre_noncontact','pair_future_contact','pair_no_future_contact']:
  x=one(a,model='S7',color='redBlock',readout=reg,group=group,target='block_xy')
  s+=f"|{reg}|{group}|{x['starts']}|{x['candidate_pairs']}|{float(x['readout_rmse']):.2f}|{float(x['total_rmse']):.2f}|{float(x['true_rms']):.2f}|\n"
s+='''
In no-future-contact pairs, true block-relative motion is zero on this bank, yet decoded predictions can imply block motion. This may reflect readout crosstalk from agent motion and/or predictor error; actual-latent readout errors confirm that the readout itself contributes. Normalized block response error is undefined when true energy is zero; no zero denominator is interpreted as good accuracy. Pair strata weight starts equally despite unequal candidate counts; do not recombine their means by pair counts.

## Does better decoded response yield better action ranking?

Diagnostic rescoring compares decoded actual/predicted physical endpoints with the **true physical goal**. This is privileged-goal, fixed-bank analysis, not a deployed policy or goal-image-only planner. Top5 regret is the selected five candidates' mean true cost minus the oracle five's mean true cost. Ties get uniform inclusion;0 is optimal within this bank. BlockXY cost divides squared pixel distance by400; block pose adds squared wrapped-angle/(pi/9)^2. Combined adds agentXY cost. The historical goal is15 controls ahead while candidate horizon is5; only7/15 starts have any successful candidate. This limits deployment interpretations.

S7 red top5 regret:

|Readout|Ranking source|Agent|Block XY|Block pose|Combined|
|---|---|---:|---:|---:|---:|
'''
for reg in ['default256','mixed256']:
 for method in ['decoded_actual','decoded_predicted']:
  vals=[one(b,model='S7',color='redBlock',readout=reg,group='all',objective=o,method=method) for o in ['agent','block_xy','block_pose','combined']]
  s+=f'|{reg}|{method}|'+ '|'.join(f"{float(x['top5_mean']):.3f}" for x in vals)+'|\n'
s+='''
S7 red predicted block response RMSE improves41.54→19.13px with mixed256, but blockXY top5 regret is2.233→2.935 and block-pose regret3.035→3.447. Numerical increases are not automatically significant. Paired15-start bootstrap contrasts (mixed minus default) are below; MSE and regret are different quantities.

|Measurement|Target|Mean difference|95% conditional interval|
|---|---|---:|---|
'''
for x in contrasts:s+=f"|{x['metric']}|{x['target']}|{x['mean']:.3f}|[{x['ci_low']:.3f}, {x['ci_high']:.3f}]|\n"
s+='''
Action-relative error cancels common offsets, whereas absolute goal-cost ranking may remain sensitive to those offsets. Direction, response magnitude, absolute physical calibration, goal geometry and candidate reachability can all matter. These results do not isolate one causal explanation for ranking behavior.

## Native visual/proprio pathways kept separate

The original native costs are reused, with numeric parity checked against cached native_P. Readout changes do not change native scores. No new planner was run. For S7 red:

|Native ranking score|Agent regret|Block-pose regret|Combined regret|
|---|---:|---:|---:|
'''
for method in ['native_visual','native_proprio','native_full']:
 vals=[one(b,model='S7',color='redBlock',readout='default256',group='all',objective=o,method=method) for o in ['agent','block_pose','combined']]
 s+=f'|{method}|'+ '|'.join(f"{float(x['top5_mean']):.3f}" for x in vals)+'|\n'
s+='''
These H1 numbers must not be mixed with the earlier H3 goal-excluded regret values. The visual-only score changes only scoring, not the proprioception available to the native predictor.

## Error–regret association

error_regret_association.csv reports Spearman correlations across15 starts separately for each model/color/readout, with readout error, predictor-induced error and total response error linked to decoded and native ranking. These are exploratory descriptive associations; no causal mediation or population significance is claimed. S7 red blockXY total-error versus decoded blockXY regret correlations are−0.195(default256) and−0.068(mixed256): there is no simple monotonic relationship in this small bank. Native full ranking yields0.293 and0.421 respectively, showing dependence on the decision rule. Do not pool models/colors as independent observations or select a favorable correlation.

## Limits and completion

Completed: matched TRAIN probe fits, agent/block/angle response readouts, signed decomposition, precontact and future-contact strata, diagnostic/native ranking, paired uncertainty, descriptive error–regret linkage, plots and reproducible artifacts. Four numerical checks cover cancellation, tie-uniform ranking, angular wrapping and common-offset invariance. Cached native cost parity and every response decomposition passed.

The256-state full384D linear probes are underdetermined without regularization; fixed alpha1 is a diagnostic choice, not an optimal or exhaustive information test. Mixed256 is one fixed color assignment. No red calibration or hyperparameter selection is used. Candidate endpoint distribution can differ from TRAIN source states. No new encoder seeds, fresh predictors, SNP5/L, H3 extension or closed-loop deployment. D0 is absent from the audited bank and remains the main performance baseline elsewhere. Existing checkpoints, gates and invalidated records remain preserved.

The supported conclusion is that S7's action-sensitive latent predictions coexist with readout-dependent physical response fidelity; better decoded relative response alone did not ensure better goal-conditioned candidate selection. Accurate block dynamics and planning compatibility are not yet established by latent cosine.
'''
(R/'RESULTS.md').write_text(s)
fig,axs=plt.subplots(1,2,figsize=(10,4))
for j,(key,title,rows,extra) in enumerate([('total_rmse','S7 red block response RMSE (px)',a,dict(group='all',target='block_xy')),('top5_mean','S7 red blockXY top5 regret',b,dict(group='all',objective='block_xy',method='decoded_predicted'))]):
 vals=[float(one(rows,model='S7',color='redBlock',readout=reg,**extra)[key]) for reg in ['default256','mixed256']]
 axs[j].bar(['default256','mixed256'],vals,color=['#777777','#4c78a8']);axs[j].set_title(title)
fig.suptitle('Changing the physical readout: lower response RMSE does not ensure lower regret',fontsize=11);fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(R/f'readout_vs_ranking.{ext}',dpi=140,bbox_inches='tight')
print(json.dumps(contrasts,indent=2))
