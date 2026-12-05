from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
read=lambda name:list(csv.DictReader((R/name).open()))
A=read('action_response_summary.csv');F=read('factorial_summary.csv');P=read('physical_response_summary.csv');C=read('paired_contrasts.csv');N=read('native_ranking_summary.csv');AUDIT=read('bank_audit.csv')
def subset(rows,**kw):return [x for x in rows if all(x[k]==str(v) for k,v in kw.items())]
def one(rows,**kw):
 x=subset(rows,**kw);assert len(x)==1,(kw,len(x));return x[0]
def val(rows,**kw):return float(one(rows,**kw)['mean'])
def write(name,rows):
 with (R/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
# Complete, paired contrasts rather than choosing an advantageous cell.
raw=read('factorial_per_start.csv');boot=np.random.default_rng(20261207).integers(0,15,(10000,15));extra=[]
for m in ['D7','S7','C7']:
 for c in ['snp5','L']:
  for obj in ['agent','block_xy','block_pose','combined']:
   values={}
   for reg in ['default256','mixed256']:
    for cell in 'ABCD':values[reg,cell]=np.array([float(one(raw,model=m,condition=c,readout=reg,objective=obj,cell=cell,start=s)['top5']) for s in range(15)])
   for reg in ['default256','mixed256']:
    d=values[reg,'B']-values[reg,'C'];lo,hi=np.quantile(d[boot].mean(1),[.025,.975]);extra.append(dict(model=m,condition=c,objective=obj,readout=reg,contrast='B_minus_C',mean=float(d.mean()),ci_low=float(lo),ci_high=float(hi)))
   for cell in 'ABCD':
    d=values['mixed256',cell]-values['default256',cell];lo,hi=np.quantile(d[boot].mean(1),[.025,.975]);extra.append(dict(model=m,condition=c,objective=obj,readout='mixed_minus_default',contrast=cell,mean=float(d.mean()),ci_low=float(lo),ci_high=float(hi)))
write('readout_and_repair_contrasts.csv',extra)
neg=read('no_contact_per_start.csv');ns=[];rng=np.random.default_rng(20261211)
for key in sorted(set((x['model'],x['condition'],x['readout'],x['objective']) for x in neg)):
 base=dict(zip(['model','condition','readout','objective'],key));rr=subset(neg,**base);d=np.array([float(x['top5_neutral'])-float(x['top5_A']) for x in rr]);n=len(rr)
 lo,hi=np.quantile(d[rng.integers(0,n,(10000,n))].mean(1),[.025,.975]) if n>1 else ('','')
 ns.append(dict(**base,starts=n,pairs=sum(int(x['n']) for x in rr),false_block_rms=float(np.sqrt(np.mean([float(x['false_block_rms'])**2 for x in rr]))),top5_A=float(np.mean([float(x['top5_A']) for x in rr])),top5_neutral=float(np.mean([float(x['top5_neutral']) for x in rr])),neutral_minus_A=float(d.mean()),ci_low=lo,ci_high=hi))
write('no_contact_summary.csv',ns)
text='''# SNP5 and real L: joint D7/S7/C7 results

## Main finding

S7 predicts action-relative visual responses in both SNP5 and real L, but the physical decision bottleneck is condition- and objective-dependent. In S7's L block-position diagnostic, oracle response is much more effective numerically than oracle anchor, unlike the earlier red block-position result. It is incorrect to label S7 universally as an anchor-only failure. D7 and C7 also show substantial action-relative latent fidelity here; latent scores do not determine physical ranking.

New data:15 matched source episodes x32 candidate actions per condition, H1=five simulator controls. SNP5 reuses T physical outcomes with controlled common noise masks. L uses a new exact-prefix simulator replay and its own15-control physical goal. Existing joint seed0/epoch5 encoders/predictors, no new training or deployment.90 new model/condition/start endpoint caches,30 condition banks; original data preserved. CPU2threads only. Read PROTOCOL.md before comparing these conditions to prior noise or deployment results.

## Action-relative latent response

Reference is recorded action0. Full384D visual output; each statistic averages15 starts equally. Cosine1/amplitude1/NSE0 are ideal; zero action-relative output has NSE1. Input retains native proprioception and observed history.

|Model|Condition|Cosine|Predicted/actual RMS|Response NSE|
|---|---|---:|---:|---:|
'''
for m in ['D7','S7','C7']:
 for c in ['snp5','L']:
  text+=f'|{m}|{c}|'+ '|'.join(f"{val(A,model=m,condition=c,method='reference0',metric=k):.3f}" for k in ['cosine','amplitude_ratio','response_nse'])+'|\n'
text+='''
All six cells have action-relative NSE below1. Under candidate-centered action-shuffle controls, correct correspondence also beats all999 shuffles (Monte Carlo resolution0.001); exact shuffled expectations and measured errors are in action_shuffle.csv. This is conditional on the fixed model/bank/noise realization, not independent encoder-seed inference. L visual response includes agent motion and shape-specific dynamics; accurate block-only dynamics do not follow from latent cosine.

## Oracle anchor/response factorial: block-position top5 regret

A=predicted anchor and response; B=true anchor, predicted response; C=predicted anchor, true response; D=true both. All cells use the true physical goal for diagnostic scoring. B/C/D additionally use simulator outcomes. None is a deployed planner result. Regret is selected-five mean true cost minus oracle-five mean true cost among32 candidates; XY squared distance/400. D is zero by construction and does not imply goal reachability.

Primary default-only256-state readout:

|Model|Condition|A|B: oracle anchor|C: oracle response|D|
|---|---|---:|---:|---:|---:|
'''
for m in ['D7','S7','C7']:
 for c in ['snp5','L']:
  text+=f'|{m}|{c}|'+ '|'.join(f"{val(F,model=m,condition=c,readout='default256',objective='block_xy',metric='top5',cell=k):.3f}" for k in 'ABCD')+'|\n'
text+='''
S7 SNP5 benefits from both repairs (A1.886→B0.114/C0.381); B is numerically lower, but comparing both gains and their paired uncertainty is necessary. L changes the picture: A2.586→B1.846/C0.140. D7 and C7 L also improve more numerically with response repair. Do not conclude that the native predictor alone is responsible: physical endpoints are decoded through a T-trained readout, so response errors include predictor and readout contributions.

For context, previously published S7 red/default256 blockXY A/B/C was2.233/0.100/1.948; default appearance was0.588/0.585/0.060. New L does not share T physical histories/goals, so these are condition-specific diagnoses rather than a causal shape-only contrast.

S7 default256 paired repair gains (A−B/A−C; positive is improvement):

|Condition|Contrast|Mean|95% start-bootstrap interval|
|---|---|---:|---|
'''
for c in ['snp5','L']:
 for label in ['anchor_gain_A_B','response_gain_A_C','interaction_A_B_C_D']:
  x=one(C,model='S7',condition=c,readout='default256',objective='block_xy',metric='top5',contrast=label)
  text+=f"|{c}|{label}|{float(x['mean']):.3f}|[{float(x['ci_low']):.3f}, {float(x['ci_high']):.3f}]|\n"
text+='''
Direct B−C contrasts are included for every model/condition/objective/readout, not just favorable cases. Interaction=A−B−C+D; individual repair gains need not sum to the joint gain. Intervals are exploratory, conditional on15 starts and fixed readouts; no multiplicity or encoder-seed generalization is claimed.

## Matched-budget mixed-TRAIN-color readout sensitivity

Same256 physical states, one fixed default/blue/green color per state, same full384D ridgealpha1. No red/SNP5/L fitting or selection.

|Model|Condition|Block A|Block B|Block C|Combined A|Combined B|Combined C|
|---|---|---:|---:|---:|---:|---:|---:|
'''
for m in ['D7','S7','C7']:
 for c in ['snp5','L']:
  text+=f'|{m}|{c}|'+ '|'.join(f"{val(F,model=m,condition=c,readout='mixed256',objective=obj,metric='top5',cell=k):.3f}" for obj in ['block_xy','combined'] for k in 'ABC')+'|\n'
text+='''
Mixed-color fitting is not universally beneficial. S7 SNP5 block A is1.886→3.780 and combined A7.398→10.358. S7 L block A2.586→2.213 and combined4.225→3.661 change more modestly; the oracle-response advantage remains. D7 mixed L combined A4.378→16.709 is an adverse result retained in the tables. Treat these as readout sensitivities, not changed world models or newly trained policies.

## Combined objective differs from block-only diagnosis

Combined adds agentXY/400 to blockXY/400 and wrapped block-angle error/(pi/9)^2. Primary default256:

|Model|Condition|A|B|C|D|
|---|---|---:|---:|---:|---:|
'''
for m in ['D7','S7','C7']:
 for c in ['snp5','L']:
  text+=f'|{m}|{c}|'+ '|'.join(f"{val(F,model=m,condition=c,readout='default256',objective='combined',metric='top5',cell=k):.3f}" for k in 'ABCD')+'|\n'
text+='''
For S7 SNP5, combined A7.398→C0.466 is much lower than B4.707, despite B being numerically best for blockXY. This repeats the warning that the limiting error depends on the task cost. Both block-pose and agent-only tables, top1/top5, cost-pair inversion terms and native visual/proprio/full scores are supplied separately.

## What is and is not established

Completed: original-joint SNP5/L extraction, exact-history/action controls, action-relative and shuffled correspondence checks, physical readout/decomposition/contact strata, A/B/C/D and pairwise ranking diagnostics, no-contact neutralization, native score separation, conditional uncertainty and provenance.

Not established: deployment improvement, accurate task dynamics from latent cosine alone, predictor-versus-readout causal attribution, universal anchor dominance, robustness across noise patterns/training seeds, fresh predictor behavior or H3 performance in these conditions. D0 remains the main performance baseline outside this requested three-model bank. No new joint/fresh-predictor training or GPU work was performed.
'''
(R/'RESULTS.md').write_text(text)
# Physical readouts/contact are kept in a separate report.
s='''# Physical readout, contact and native decisions

All physical response errors are relative to recorded action0. Root-mean start MSE is used for RMSE;15 starts contribute equally. Actual-latent readout errors diagnose limitations before prediction; predicted-latent errors contain both readout and predictor effects. A smaller predicted error can arise through signed cancellation and is not proof of better-than-truth prediction.

## Primary default256 readout

Each cell is actual-latent / predicted-latent response RMSE.

|Model|Condition|Agent XY (px)|Block XY (px)|Block angle (degrees)|
|---|---|---:|---:|---:|
'''
for m in ['D7','S7','C7']:
 for c in ['snp5','L']:
  vals=[]
  for target in ['agent_xy','block_xy','block_angle_deg']:
   vals.append(' / '.join(f"{val(P,model=m,condition=c,readout='default256',group='all',target=target,metric=k):.2f}" for k in ['readout_rmse','total_rmse']))
  s+=f'|{m}|{c}|'+ '|'.join(vals)+'|\n'
s+='''
S7 L actual-latent angle readout error exceeds predicted-latent angle error. Do not attribute all decoded physical error to predictor failure; angle is reconstructed through sin/cos readout plus atan2, and its circular RMSE does not have a simple linear signed decomposition. Exact additive readout/predictor/cross-term decomposition is retained for XY and sin/cos targets in physical_response_per_start.csv. All1422 such identities passed.

## Bank and contact audit

|Condition|Starts|Reachable within32 candidates|Precontact starts|No-contact candidate/reference pairs|History state identical to T|
|---|---:|---:|---:|---:|---:|
'''
for c in ['snp5','L']:
 rr=subset(AUDIT,condition=c);s+=f"|{c}|15|{sum(x['reachable']=='True' for x in rr)}|{sum(x['precontact']=='True' for x in rr)}|{sum(int(x['no_contact_pairs']) for x in rr)}|{sum(x['T_history_same']=='True' for x in rr)}|\n"
s+='''
SNP5 preserves the exact T physical history/endpoints/goal. L replays the full prefix under L physics, so13 of15 histories differ from T and the goal/visitation/contact structure changes. Same episode/origin/actions does not mean same physical state across shapes. H1 goal is15 controls ahead, candidate horizon5. Reachability is a bank property, not a measured policy success rate. Precontact L has only1 start: confidence intervals are intentionally missing for single-start strata, and no group generalization is made.

## No-contact false movement

Eligible pairs have no future contact in either candidate or reference, and true block-relativeXY is verified zero. Neutralize predicted blockXY response only, holding predicted anchor,agent and angle fixed. This uses true contact/outcome knowledge and is an oracle diagnostic. Summaries are conditional on eligible starts, not all15. Within a physically tied no-contact set, altered ranking alone is not physical regret.

S7, default256:

|Condition|Objective|Eligible starts|Pairs|False block RMS (px)|A top5 regret|Neutralized top5 regret|
|---|---|---:|---:|---:|---:|---:|
'''
for c in ['snp5','L']:
 for obj in ['block_xy','combined']:
  x=one(ns,model='S7',condition=c,readout='default256',objective=obj);s+=f"|{c}|{obj}|{x['starts']}|{x['pairs']}|{x['false_block_rms']:.2f}|{x['top5_A']:.3f}|{x['top5_neutral']:.3f}|\n"
s+='''
All models/readouts and paired neutralization intervals are in no_contact_summary.csv. No single origin of false motion is established: actual-latent readout crosstalk and predictor-induced error can both contribute. Interpret correction gains with the retained anchor and other candidate errors, rather than assume zeroing false movement must help.

## Native scores: separate from physical readout rescoring

These reuse the frozen joint predictor's encoded goal and weighted visual/proprio paths. A visual-only score removes proprio from scoring, not from predictor inputs. No new CEM or closed-loop deployment is run.

S7, mean top5 physical regret:

|Condition|Scoring method|Agent objective|Block pose objective|Combined objective|
|---|---|---:|---:|---:|
'''
for c in ['snp5','L']:
 for method in ['native_visual','native_proprio','native_full']:
  s+=f'|{c}|{method}|'+ '|'.join(f"{val(N,model='S7',condition=c,objective=obj,method=method):.3f}" for obj in ['agent','block_pose','combined'])+'|\n'
s+='''
Native scores use rendered/encoded goals (noisy in SNP5, L-shaped in L); physical oracle factorial scores instead use true physical goal coordinates. These are different decision rules and must not be merged into one planning result. Full D7/S7/C7 native results are in native_ranking_summary.csv.
'''
(R/'PHYSICAL_AND_CONTACT.md').write_text(s)
# Three scientific figures; all annotations name the evaluated quantity.
old=list(csv.DictReader((R.parent/'action_relative_response_2026-12-04/summary.csv').open()))
fig,axs=plt.subplots(1,3,figsize=(14,4))
for ax,key,title in zip(axs,['cosine','amplitude_ratio','response_nse'],['Action-response cosine','Predicted / actual RMS','Response error / zero-response error']):
 for j,(cond,color) in enumerate([('default','#777777'),('redBlock','#c94c4c'),('snp5','#e69f00'),('L','#9361b7')]):
  rr=[one(old,model=m,color=cond,method='reference0',metric=key) if cond in ['default','redBlock'] else one(A,model=m,condition=cond,method='reference0',metric=key) for m in ['D7','S7','C7']]
  v=np.array([float(x['mean']) for x in rr]);err=np.array([[float(x['mean'])-float(x['ci_low']) for x in rr],[float(x['ci_high'])-float(x['mean']) for x in rr]])
  xx=np.arange(3)+(j-1.5)*.18;ax.bar(xx,v,.17,color=color,label=cond.replace('redBlock','red'));ax.errorbar(xx,v,yerr=err,fmt='none',ecolor='black',capsize=2)
 ax.set_xticks(range(3),['D7','S7','C7']);ax.set_title(title,fontsize=10);ax.legend(fontsize=7)
fig.suptitle('Original joint models, H1 | fixed-history action responses\nDefault/red reused; SNP5 controlled shared noise; real L changes physical history/goal;95% start intervals',fontsize=11);fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(R/f'action_response_conditions.{ext}',dpi=140,bbox_inches='tight')
plt.close(fig)
for obj in ['block_xy','combined']:
 fig,axs=plt.subplots(2,3,figsize=(14,8))
 for i,c in enumerate(['snp5','L']):
  for j,m in enumerate(['D7','S7','C7']):
   ax=axs[i,j]
   for off,reg,col in [(-.17,'default256','#777777'),(.17,'mixed256','#4c78a8')]:
    rr=[one(F,model=m,condition=c,readout=reg,objective=obj,metric='top5',cell=k) for k in 'ABCD'];v=np.array([float(x['mean']) for x in rr]);err=np.maximum(0,np.array([[float(x['mean'])-float(x['ci_low']) for x in rr],[float(x['ci_high'])-float(x['mean']) for x in rr]]));ax.bar(np.arange(4)+off,v,.32,color=col,label=reg);ax.errorbar(np.arange(4)+off,v,yerr=err,fmt='none',ecolor='black',capsize=2)
   ax.set_xticks(range(4),['A: pred','B: anchor','C: response','D: both'],rotation=20);ax.set_title(f'{m} / {c}');ax.set_ylabel('Top5 physical regret');ax.legend(fontsize=7)
 fig.suptitle(f'H1 {obj}: oracle anchor/response diagnostic |32 candidates,15 starts\nTrue physical goal; B/C/D use simulator outcomes;95% start-bootstrap intervals; not deployment',fontsize=11);fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(R/f'factorial_{obj}.{ext}',dpi=140,bbox_inches='tight')
 plt.close(fig)
print('Reports, paired comparisons, no-contact summary and six figures generated.')
