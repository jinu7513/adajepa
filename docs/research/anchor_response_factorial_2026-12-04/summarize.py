from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
read=lambda f:list(csv.DictReader((R/f).open()))
S=read('factorial_summary.csv');C=read('paired_contrasts.csv');P=read('pairwise_cost_decomposition.csv');N=read('no_contact_per_start.csv');Z=read('anchor_response_sizes.csv')
def sub(rows,**kwargs):return [x for x in rows if all(x[k]==str(v) for k,v in kwargs.items())]
def one(rows,**kwargs):
 r=sub(rows,**kwargs);assert len(r)==1,(kwargs,len(r));return r[0]
def value(h,reg,obj,cell,metric='top5',m='S7',c='redBlock',pool=None):
 return one(S,model=m,color=c,horizon=h,readout=reg,objective=obj,cell=cell,metric=metric,pool=pool or ('all32' if h==1 else 'goal_excluded31'))
def write(name,rows):
 with (R/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
# Eligible-start-only no-contact effects. H3 n=1 is a case study, no interval.
rng=np.random.default_rng(20261209);ns=[]
keys=sorted(set((x['model'],x['color'],x['horizon'],x['readout'],x['pool'],x['objective']) for x in N))
for key in keys:
 base=dict(zip(['model','color','horizon','readout','pool','objective'],key));rr=sub(N,**base);n=len(rr);d=np.array([float(x['regret_top5_neutral'])-float(x['regret_top5_A']) for x in rr]);lo,hi=np.quantile(d[rng.integers(0,n,(10000,n))].mean(1),[.025,.975]) if n>1 else ('','')
 out=dict(**base,eligible_starts=n,candidate_pairs=sum(int(x['no_contact_pairs']) for x in rr),false_block_rms=float(np.sqrt(np.mean([float(x['false_block_rms'])**2 for x in rr]))),neutral_minus_A_top5=float(d.mean()),delta_ci_low=lo,delta_ci_high=hi)
 for field in ['fraction_toward_true_goal','fraction_apparent_improvement','regret_top5_A','regret_top5_neutral','selected_no_contact_top1_A','selected_no_contact_top1_neutral','selected_no_contact_top5_A','selected_no_contact_top5_neutral']:
  vv=[float(x[field]) for x in rr if x[field]!=''];out[field]=float(np.mean(vv)) if vv else ''
 ns.append(out)
write('no_contact_summary.csv',ns)
ps=[]
for key in sorted(set((x['model'],x['color'],x['horizon'],x['readout'],x['pool'],x['objective']) for x in P)):
 base=dict(zip(['model','color','horizon','readout','pool','objective'],key));rr=sub(P,**base)
 out=dict(**base,starts=len(rr),suboptimal_A_starts=sum(float(x['true_gap'])>1e-8 for x in rr))
 for field in ['true_gap','predicted_gap','anchor_contribution','response_contribution','interaction_contribution','pairwise_disagreement','strict_inversion_fraction']:
  vv=[float(x[field]) for x in rr if x[field]!=''];out[field]=float(np.mean(vv)) if vv else ''
 ps.append(out)
write('pairwise_summary.csv',ps)
s='''# Oracle anchor versus response: results

## Main conclusion

The anchor explanation is supported for S7 red H1 block-position ranking in this fixed bank: replacing the decoded reference endpoint with its true endpoint nearly removes top5 regret, whereas replacing relative responses alone leaves substantial regret. Combined agent+block cost also depends on response error and a large interaction. This does not license a universal anchor-dominance claim or a deployable correction.

Every B/C/D cell uses simulator truth. A also uses the true physical goal for diagnostic rescoring. Native joint predictor inputs retain proprioception/history/action; measured endpoints come from visual-latent physical readout. Fresh predictors and closed-loop deployment are not tested. Default256/mixed256 readouts, TRAIN data, regularization and assignments are unchanged from the previous study. Red is never used to fit or select them.

## S7 red H1: four-cell top5 regret

A=full predicted; B=oracle anchor; C=oracle response; D=oracle both. Lower is better; D is the oracle within this fixed32-candidate bank, not a success rate.

|Readout|Objective|A|B|C|D|
|---|---|---:|---:|---:|---:|
'''
for reg in ['default256','mixed256']:
 for obj in ['agent','block_xy','block_pose','combined']:
  s+=f'|{reg}|{obj}|'+ '|'.join(f"{float(value(1,reg,obj,k)['mean']):.3f}" for k in 'ABCD')+'|\n'
s+='''
For mixed256 blockXY, anchor repair reduces regret2.935→0.084, while response repair gives2.642. Anchor gain2.851 has a positive paired interval; response gain is much smaller and its interval includes0. For default256 blockXY, anchor repair is also much more effective than response repair. The results support an anchor/goal-calibration bottleneck for this objective and reference, rather than merely insufficient response RMSE.

## Paired gains and interaction

Gain(anchor)=A−B; gain(response)=A−C. Regret interaction I=A−B−C+D. The joint gain A−D equals the sum of individual gains minus I. A positive I means individual gains overlap; gains are not independent shares of error. Intervals bootstrap the same15 starts10000 times with fixed readouts/bank, not encoder seeds or probe-fitting uncertainty.

S7 red H1 mixed256:

|Objective|Contrast|Mean|95% paired interval|
|---|---|---:|---|
'''
for obj in ['block_xy','combined']:
 for label in ['anchor_gain_A_minus_B','response_gain_A_minus_C','interaction_A_B_C_D']:
  x=one(C,model='S7',color='redBlock',horizon=1,readout='mixed256',pool='all32',objective=obj,metric='top5',contrast=label)
  s+=f"|{obj}|{label}|{float(x['mean']):.3f}|[{float(x['ci_low']):.3f}, {float(x['ci_high']):.3f}]|\n"
s+='''
## Preserve the adverse combined-cost result

The prior mixed-minus-default H1 combined top5 regret difference **+9.016[0.248,19.845]** is retained. It is adverse, exploratory and conditional, unlike the block-position/pose differences whose intervals include0. It must not be summarized as all ranking differences being inconclusive.

The factorial localizes this discrepancy:

|Cell|Mixed minus default combined top5 regret|95% paired interval|
|---|---:|---|
'''
for k in 'ABCD':
 x=one(C,model='S7',color='redBlock',horizon=1,readout='mixed256',pool='all32',objective='combined',metric='top5',contrast='mixed_minus_default_'+k)
 s+=f"|{k}|{float(x['mean']):.3f}|[{float(x['ci_low']):.3f}, {float(x['ci_high']):.3f}]|\n"
s+='''
With true anchors(B), mixed256 is better than default256 on combined top5 regret; with true responses(C), mixed256 remains worse. This supports an unfavorable anchor/calibration contribution to the mixed-readout A result, conditional on the tested hybrid combinations. However both individual repairs improve mixed256 combined ranking and their regret interaction is large; no unique causal percentage is assigned.

S7 H1 red reference-endpoint RMS errors: agent44.98→56.99px, block69.11→58.21px for default→mixed. Thus block anchor *norm* actually falls while block ranking does not improve; direction relative to the goal and interaction with responses matter, not only anchor RMSE. Combined top1 regret also differs from top5: A is32.037→20.744. Preserve this counterpoint rather than claiming every combined decision metric worsens.

## Goal-relative pairwise ranking inversion

For the A-selected versus true-best candidate, average over ties rather than choose favorable indices. The true cost gap is nonnegative; predicted gap is nonpositive by selection. Exactly:

predicted gap − true gap = anchor contribution(C−D) + response contribution(B−D) + interaction(A−B−C+D).

For Euclidean XY costs, the anchor term is2(anchor error)·(r_i−r_j)/400 and the interaction is2(anchor error)·(response-error_i−response-error_j)/400. Numerical checks match these expressions. Wrapped-angle costs use the exact numerical factorial identity, not a globally Euclidean angle derivation.

S7 red H1 mean selected-pair gaps/contributions,15 starts:

|Readout|Objective|True gap|Predicted gap|Anchor term|Response term|Interaction|
|---|---|---:|---:|---:|---:|---:|
'''
for reg in ['default256','mixed256']:
 for obj in ['block_xy','combined']:
  x=one(ps,model='S7',color='redBlock',horizon=1,readout=reg,pool='all32',objective=obj)
  s+=f'|{reg}|{obj}|'+ '|'.join(f"{float(x[k]):.3f}" for k in ['true_gap','predicted_gap','anchor_contribution','response_contribution','interaction_contribution'])+'|\n'
s+='''
For mixed256 blockXY, a true positive gap7.004 is scored as−6.898; anchor, response and interaction terms all push it downward. These selected-pair contributions concern one decision contrast, not the same quantity as top5 repair gains. All-start/pair records and all-strict-pair inversion rates are provided. Centered cost RMSE removes candidate-independent cost offsets and is available alongside absolute cost RMSE.

## No-contact false block response: a negative result for a simple explanation

H1 has176 eligible candidate/reference pairs in7 starts where neither branch contacts the block and true block-relativeXY is zero. For S7 red mixed256, false decoded block-response RMS is11.57px. Mean per-start58.7% point toward the true goal, and50.6% appear to reduce blockXY cost relative to the *predicted* reference endpoint. These are different notions because the predicted anchor can be displaced.

We neutralize only false blockXY responses in these verified no-contact pairs, preserving predicted anchor,agent and angle. This uses outcome knowledge and is another oracle diagnostic. Selection/regret are still evaluated over the full candidate pool, not just the eligible subset. Table averages only the7 eligible starts:

|Readout|Objective|A top5 regret|Neutralized top5 regret|Neutralized−A|95% interval|
|---|---|---:|---:|---:|---|
'''
for reg in ['default256','mixed256']:
 for obj in ['block_xy','combined']:
  x=one(ns,model='S7',color='redBlock',horizon=1,readout=reg,pool='all32',objective=obj)
  s+=f"|{reg}|{obj}|{x['regret_top5_A']:.3f}|{x['regret_top5_neutral']:.3f}|{x['neutral_minus_A_top5']:.3f}|[{x['delta_ci_low']:.3f}, {x['delta_ci_high']:.3f}]|\n"
s+='''
Removing false block movement does not consistently improve ranking; for mixed blockXY its mean regret increases4.698→6.137. This contradicts a simple claim that these false responses are the dominant cause of the observed regret. They may interact with anchor error and competing candidate errors; neutralization does not identify their origin (readout agent leakage versus predictor error). With physically tied no-contact block endpoints, selecting a different tied candidate is not itself an error. For mixed H1 blockXY, top1 selection mass on noncontact non-reference candidates changes0.143→0.000, demonstrating selection sensitivity without establishing benefit.

## H3 extension: same starts, different horizon and candidate sequences

All90 H3 model/color caches and15 physical banks are present and hashed. H1/H3 share exact initial full simulator states, history states/past actions and goals. Only2/32 action prefixes match between horizons for each start; this is not the same32 sequences simply rolled longer. H1 has7/15 reachable starts, H3 has15/15 even after excluding candidate0. Report horizons separately, not as an independent-bank replication or an isolated horizon causal effect.

Candidate0 is exactly the goal in H3. Primary ranking excludes it (31 candidates), but the reference anchor remains x0=goal. Thus oracle anchor is exceptionally privileged and the goal-relative term vanishes at the true anchor. Secondary all32 tables are supplied; do not advertise the presence of the exact-goal candidate as planner performance.

S7 red H3,31 ranked candidates:

|Readout|Objective|A|B|C|D|
|---|---|---:|---:|---:|---:|
'''
for reg in ['default256','mixed256']:
 for obj in ['block_xy','block_pose','combined']:
  s+=f'|{reg}|{obj}|'+ '|'.join(f"{float(value(3,reg,obj,k)['mean']):.3f}" for k in 'ABCD')+'|\n'
s+='''
Mixed256 combined A improves strongly at H3, contrasting with its H1 top5 deterioration. Different action sequences, reachability and reference-goal geometry prevent attributing this reversal solely to horizon length. H3 no-contact negative control has only1 eligible start/22 pairs: retain it as a case study, with no uncertainty/generalization claim. Since x0 equals the goal, a true-goal direction from the anchor is undefined there and is recorded as missing rather than zero.

## D7/C7 comparison retained

Red H1 blockXY top5 regret, same default256 probe protocol:

|Model|A|B|C|D|
|---|---:|---:|---:|---:|
'''
for m in ['D7','S7','C7']:
 s+=f'|{m}|'+ '|'.join(f"{float(value(1,'default256','block_xy',k,m=m)['mean']):.3f}" for k in 'ABCD')+'|\n'
s+='''
Full default/red, both readouts, both horizons, all objectives and top1/top5 are in the CSVs. D0 is absent from this audited bank and remains the main baseline for performance elsewhere. No claim of general superiority or independent-training-seed robustness follows.

## Verification and scope

Four synthetic checks passed: perfect responses can rank incorrectly with a shifted anchor; factorial pair identity; oracle-both/tie handling; circular-angle recomposition. All180 endpoint caches and30 physical banks match historical hashes. The exact previous H1 scoring computation reproduces prior regrets, and A-selected top1/top5 tie weights are unchanged. This analysis computes true costs in float64, whereas previous physical costs used float32: maximum resulting regret difference is8.72e−6; historical numbers remain preserved. XY pairwise algebra residual is7.04e−13; D regret is zero to3.56e−15. Tiny negative oracle roundoff is not interpreted as improvement beyond oracle.

Completed: factorial cells, paired gains/interactions, goal-cost errors and selected-pair/all-pair inversion diagnostics, no-contact neutralization, audited H3 extension, plots/code/data/provenance. No GPU work, new model learning or deployment. Oracle repairs identify conditional mechanisms in a fixed bank, not operational policies. Readout fitting uncertainty, independent encoder seeds, goal generalization and alternative-reference sensitivity remain unmeasured.
'''
(R/'RESULTS.md').write_text(s)
for h in [1,3]:
 fig,axs=plt.subplots(1,3,figsize=(14,4.5))
 for ax,obj in zip(axs,['block_xy','block_pose','combined']):
  for reg,off,color in [('default256',-.17,'#777777'),('mixed256',.17,'#4c78a8')]:
   rr=[value(h,reg,obj,k) for k in 'ABCD'];v=np.array([float(x['mean']) for x in rr]);lo=np.array([float(x['ci_low']) for x in rr]);hi=np.array([float(x['ci_high']) for x in rr]);err=np.maximum(0,np.stack([v-lo,hi-v]));ax.bar(np.arange(4)+off,v,.32,color=color,label=reg);ax.errorbar(np.arange(4)+off,v,yerr=err,fmt='none',ecolor='black',capsize=3)
  ax.set_xticks(range(4),['A: pred','B: anchor','C: response','D: both'],rotation=20);ax.set_title(obj);ax.set_ylabel('Top5 physical regret');ax.legend(fontsize=8)
 fig.suptitle(f'S7 red H{h}: oracle anchor / response factorial | '+('32 candidates' if h==1 else '31 candidates; exact-goal reference excluded from ranking')+'\n95% start-bootstrap intervals; true physical goal; diagnostic only',fontsize=11);fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(R/f'H{h}_factorial.{ext}',dpi=140,bbox_inches='tight')
 plt.close(fig)
print('Report, two figure pairs, pairwise and no-contact summaries generated.')
