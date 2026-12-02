"""Start-bootstrap summaries, paired contrasts and publication figures from frozen analysis."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;O=Path('/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16');OLD=R.parent/'mechanism_analysis_20261202_v1'
KS=[4,8,16,32,64,128];rng=np.random.default_rng(20261224);IDX=rng.integers(0,15,(10000,15));W=np.stack([(IDX==i).sum(1)/15 for i in range(15)],axis=1)

def summary(vals,den=None):
 a=np.asarray(vals,float);ok=np.isfinite(a)
 if den is not None:ok &= np.isfinite(den)
 if not ok.any():return np.nan,np.nan,np.nan
 if len(a)==15 and ok.all():
  b=W@a;v=a.mean()
  if den is not None:b=b/(W@den);v=v/np.mean(den)
 else:
  a=a[ok];ix=np.random.default_rng(20261224).integers(0,len(a),(10000,len(a)));b=a[ix].mean(1);v=a.mean()
  if den is not None:d=np.asarray(den)[ok];b=b/d[ix].mean(1);v=v/d.mean()
 lo,hi=np.nanpercentile(b,[2.5,97.5]);return float(v),float(lo),float(hi)
def write(name,df):df.to_csv(R/name,index=False,lineterminator='\n')
def savefig(fig,name):
 fig.savefig(R/'figures'/f'{name}.png',dpi=180,bbox_inches='tight');fig.savefig(R/'figures'/f'{name}.pdf',bbox_inches='tight');plt.close(fig)

def main():
 (R/'figures').mkdir(exist_ok=True);g=pd.read_csv(R/'subspace_energy_overlap.csv');q=pd.read_csv(R/'projection_candidate_quality.csv');rows=[]
 gm=['actual_in_state','pred_in_state','actual_in_actual','actual_in_pred','pred_in_actual','pred_in_pred','overlap_state_actual','overlap_state_pred','overlap_actual_pred','response_cosine','response_nrmse2','amplitude_ratio','actual_energy','predicted_energy','prediction_over_copy','prediction_over_target_variance','state_variance_fraction']
 for keys,a in g.groupby(['model','horizon','color','k']):
  a=a.sort_values('start');assert len(a)==15
  for metric in gm:
   den=a.actual_energy.values if metric.startswith('actual_in_') else a.predicted_energy.values if metric.startswith('pred_in_') else None
   vals=a[metric].values*(den if den is not None else 1);v,lo,hi=summary(vals,den)
   rows.append(dict(zip(['model','horizon','color','k'],keys))|{'metric':metric,'mean':v,'ci_low':lo,'ci_high':hi,'independent_starts':15,'estimator':'ratio_of_equal_start_mean_energies' if den is not None else 'mean_start_score'})
 gs=pd.DataFrame(rows);write('geometry_summary.csv',gs)
 # Average three random bases WITHIN each start; random seeds are not independent starts.
 qm=['top1_regret','top5_regret','top10_regret','top1_success','top5_success','top10_success','top5_agent_cost','top5_block_cost','feasible']
 group=['model','horizon','color','stage','variant','k','pool'];qs=q.groupby(group+['start'],as_index=False)[qm].mean();rows=[]
 for keys,a in qs.groupby(group):
  a=a.sort_values('start');assert len(a)==15
  for metric in qm:
   v,lo,hi=summary(a[metric].values);rows.append(dict(zip(group,keys))|{'metric':metric,'mean':v,'ci_low':lo,'ci_high':hi,'independent_starts':15})
 summaryq=pd.DataFrame(rows);write('candidate_summary.csv',summaryq)
 # Stratified descriptive means, phase assigned before candidate outcomes. Counts stay independent starts.
 write('candidate_phase_summary.csv',q.groupby(group+['phase'],as_index=False).agg(independent_starts=('start','nunique'),top5_regret=('top5_regret','mean'),top5_success=('top5_success','mean')))
 write('geometry_phase_summary.csv',g.groupby(['model','horizon','color','k','phase'],as_index=False).agg(independent_starts=('start','nunique'),response_cosine=('response_cosine','mean'),response_nrmse2=('response_nrmse2','mean')))
 # Preserve full physical probe errors on fixed original actual endpoints; summarize RMS only after pooling errors.
 ph=pd.read_csv(R/'intervention_physical_probe.csv');pr=[]
 for keys,a in ph.groupby(['model','color','variant','k']):
  aa=a.groupby('start')[['block_xy_mse_px2','block_angle_mae_deg']].mean().sort_index()
  for metric in aa:
   v,lo,hi=summary(aa[metric].values)
   if metric=='block_xy_mse_px2':v,lo,hi=np.sqrt([v,lo,hi]);metric='block_xy_rmse_px'
   pr.append(dict(zip(['model','color','variant','k'],keys))|{'metric':metric,'mean':v,'ci_low':lo,'ci_high':hi,'n_starts':len(aa)})
 write('intervention_physical_summary.csv',pd.DataFrame(pr))
 contrasts=[]
 for left,right in [('C4','C5'),('C6','C7'),('D6','D7'),('S0','C0'),('S7','C7')]:
  for h in [1,3]:
   for c in ['default','redBlock']:
    for metric in ['actual_in_state','pred_in_state','response_cosine','response_nrmse2','overlap_actual_pred']:
     a=g[(g.model==left)&(g.horizon==h)&(g.color==c)&(g.k==16)].sort_values('start');b=g[(g.model==right)&(g.horizon==h)&(g.color==c)&(g.k==16)].sort_values('start')
     # Ratio difference for capture, direct mean difference otherwise.
     if metric.endswith('_in_state'):
      den='actual_energy' if metric.startswith('actual') else 'predicted_energy';av=a[metric].values*a[den].values;bv=b[metric].values*b[den].values
      bd=(W@bv)/(W@b[den].values)-(W@av)/(W@a[den].values);v=bv.mean()/b[den].mean()-av.mean()/a[den].mean();lo,hi=np.percentile(bd,[2.5,97.5])
     else:v,lo,hi=summary(b[metric].values-a[metric].values)
     contrasts.append({'comparison':left+'->'+right,'horizon':h,'color':c,'metric':metric,'k':16,'difference':v,'ci_low':lo,'ci_high':hi})
    pool='goal_excluded31' if h==3 else 'all32'
    for metric in ['top1_regret','top5_regret','top5_success']:
     a=qs[(qs.model==left)&(qs.horizon==h)&(qs.color==c)&(qs.stage=='3A')&(qs.variant=='full_native')&(qs.pool==pool)].sort_values('start');b=qs[(qs.model==right)&(qs.horizon==h)&(qs.color==c)&(qs.stage=='3A')&(qs.variant=='full_native')&(qs.pool==pool)].sort_values('start')
     v,lo,hi=summary(b[metric].values-a[metric].values);contrasts.append({'comparison':left+'->'+right,'horizon':h,'color':c,'metric':metric,'k':384,'difference':v,'ci_low':lo,'ci_high':hi})
 write('matched_pair_contrasts.csv',pd.DataFrame(contrasts))
 ic=[]
 for keys,a in qs.groupby(['model','horizon','color','stage','pool']):
  full=a[a.variant==('full_native' if keys[3]=='3A' else 'full_native')].sort_values('start')
  if len(full)!=15:continue
  for (variant,k),b in a.groupby(['variant','k']):
   if variant=='full_native':continue
   b=b.sort_values('start')
   for metric in ['top1_regret','top5_regret','top5_success']:
    v,lo,hi=summary(b[metric].values-full[metric].values);ic.append(dict(zip(['model','horizon','color','stage','pool'],keys))|{'variant':variant,'k':k,'metric':metric,'difference_from_full_native':v,'ci_low':lo,'ci_high':hi})
 write('projection_paired_contrasts.csv',pd.DataFrame(ic))
 # Historical physical probe and original temporal spectra are REUSED with their cohort identified.
 hist=[]
 for m in ['C4','C5','C6','C7','D6','D7']:
  path=O/f'robustness_suite_20261201/analysis/{m}/results.json';r=json.loads(path.read_text())
  for c in ['default','redBlock']:
   for v in r['analysis']['colors'][c]['curves']:
    hist.append({'model':m,'color':c,'k':v['k'],'cohort':'864train48trajectories_270val15trajectories_fixedalpha1','temporal_R_observed':v['R_observed'],'temporal_R_predicted':v['R_predicted'],**v['state_readout'],**{'predicted_'+k:v for k,v in v['predicted_delta_readout'].items()}})
 hp=pd.DataFrame(hist);write('reused_physical_curves.csv',hp)
 for name in ['P2_topk_physical.csv','P2_topk_action.csv','P3a_Rk.csv','P3a_matched_pair_metrics.csv','P3a_spectra.json']:
  import shutil;shutil.copyfile(OLD/name,R/('reused_'+name))
 def curve(ax,df,metric,model,color,style,label):
  a=df[(df.model==model)&(df.color==color)&(df.metric==metric)].sort_values('k');ax.plot(a.k,a['mean'],style,label=label);return a
 # A: action-effect capture (new256-window state basis) vs separately labelled physical probes.
 fig,ax=plt.subplots(3,3,figsize=(15,11),layout='constrained')
 for row,(a,b) in enumerate([('C4','C5'),('C6','C7'),('D6','D7')]):
  for col,c in enumerate(['default','redBlock']):
   for m,cl in [(a,'tab:blue'),(b,'tab:orange')]:
    dd=gs[(gs.model==m)&(gs.horizon==3)&(gs.color==c)]
    for metric,ls,label in [('actual_in_state','-','actual effects'),('pred_in_state','--','predicted effects'),('state_variance_fraction',':','state variance')]:
     z=dd[dd.metric==metric].sort_values('k');ax[row,col].plot(z.k,z['mean'],ls,color=cl,label=m+' '+label)
     if metric=='actual_in_state':ax[row,col].fill_between(z.k,z.ci_low,z.ci_high,color=cl,alpha=.12)
   ax[row,col].set_title(f'{a}/{b}, {c}, H3');ax[row,col].set_ylim(0,1.03);ax[row,col].set_ylabel('Captured energy / variance');ax[row,col].legend(fontsize=7)
  for m in [a,b]:
   dd=hp[(hp.model==m)&(hp.color=='redBlock')];ax[row,2].plot(dd.k,dd.block_position_rmse_px,'o-',label=m)
  ax[row,2].set_title('Red block-position readout (reused cohort)');ax[row,2].set_ylabel('XY RMSE (px)');ax[row,2].legend()
 for a in ax.flat:a.set_xscale('log',base=2);a.set_xlabel('k');a.grid(alpha=.2)
 fig.suptitle('A. Concentration is not physical sufficiency\nLeft: new256-train-state PCA,15 held-out starts. Right: separate864/270-window fixed-alpha probe; not one learning curve.')
 savefig(fig,'A_capture_and_physical_readout')
 # B: fixed default bases vs held-out color-specific fidelity. Overlap deliberately color invariant.
 models=['C4','C5','C6','C7','D6','D7','S0','C0','S7'];fig,ax=plt.subplots(1,3,figsize=(16,6),layout='constrained')
 specs=[('Default-fit basis overlap',['overlap_state_actual','overlap_state_pred','overlap_actual_pred'],'default'),('Default held-out responses',['actual_in_state','response_cosine','response_nrmse2'],'default'),('Red held-out responses',['actual_in_state','response_cosine','response_nrmse2'],'redBlock')]
 for axis,(title,metrics,c) in zip(ax,specs):
  arr=np.array([[gs[(gs.model==m)&(gs.horizon==3)&(gs.color==c)&(gs.k==16)&(gs.metric==v)]['mean'].iloc[0] for v in metrics] for m in models]);shown=arr.copy()
  if 'response_nrmse2' in metrics:shown[:,-1]=np.log10(np.maximum(shown[:,-1],1e-6))
  labels=[]
  for m in models:
   gaps=g[(g.model==m)&(g.horizon==3)&(g.k==16)][['state_gap','actual_gap','pred_gap']].values
   labels.append(m+(' †' if np.nanmin(gaps)<.05 else ''))
  im=axis.imshow(shown,aspect='auto',cmap='coolwarm',vmin=-1,vmax=1);axis.set_yticks(range(len(models)),labels);axis.set_xticks(range(3),[v.replace('overlap_','').replace('response_nrmse2','log10(error / actual energy)').replace('response_cosine','response cosine').replace('actual_in_state','actual in state') for v in metrics],rotation=28,ha='right',fontsize=8);axis.set_title(title)
  for i in range(len(models)):
   for j in range(3):axis.text(j,i,f'{arr[i,j]:.2f}',ha='center',va='center',fontsize=8)
 fig.suptitle('B. H3, k=16; numbers are original scores (error color uses log10).\nDefault-only grouped crossfit. † At least one fit has relative boundary gap <0.05; interpret axes cautiously. All ranks ≥16.')
 savefig(fig,'B_overlap_and_response_fidelity')
 # C changed metric only, H3 primary.
 fig,ax=plt.subplots(2,4,figsize=(18,8),layout='constrained')
 for col,m in enumerate(['C6','C7','S7','D7']):
  for row,suffix in enumerate(['native','visual']):
   a=ax[row,col];dd=summaryq[(summaryq.model==m)&(summaryq.horizon==3)&(summaryq.color=='redBlock')&(summaryq.stage=='3A')&(summaryq.pool=='goal_excluded31')&(summaryq.metric=='top5_regret')]
   for v,ls in [('top_'+suffix,'o-'),('tail_'+suffix,'s-')]+([('random_top_native','^--'),('random_tail_native','v--')] if suffix=='native' else []):
    d=dd[dd.variant==v].sort_values('k');a.plot(d.k,d['mean'],ls,label=v)
   for v,ls in [('full_'+suffix,'-.'),('proprio_only',':')]:
    val=dd[dd.variant==v]['mean'].iloc[0];a.axhline(val,linestyle=ls,color='black' if v.startswith('full') else 'gray',label=v)
   a.set_title(m+' / '+('visual + unchanged proprio' if row==0 else 'visual only'));a.set_xscale('log',base=2);a.set_ylabel('Top-5 physical-proxy regret');a.set_xlabel('k');a.grid(alpha=.2);a.legend(fontsize=7)
 fig.suptitle('C. H3 red,31 candidates (exact goal excluded):3A cost sensitivity ONLY\nFull/top/tail/random project the scoring metric; no multi-step predictor intervention. Random curves average3fixed bases;15starts.')
 savefig(fig,'C_H3_metric_sensitivity')
 fig,ax=plt.subplots(1,4,figsize=(18,4.8),layout='constrained')
 for a,m in zip(ax,['C6','C7','S7','D7']):
  dd=summaryq[(summaryq.model==m)&(summaryq.horizon==1)&(summaryq.color=='redBlock')&(summaryq.stage=='3B')&(summaryq.metric=='top5_regret')]
  for v in ['top_native','tail_native','random_top_native','random_top_energy_matched_native']:
   d=dd[dd.variant==v].sort_values('k');a.plot(d.k,d['mean'],'o-',label=v)
  for v,ls in [('full_native','-.'),('copy_native',':')]:a.axhline(dd[dd.variant==v]['mean'].iloc[0],linestyle=ls,color='black',label=v)
  a.set_title(m);a.set_xscale('log',base=2);a.set_xlabel('k');a.set_ylabel('Top-5 physical-proxy regret');a.legend(fontsize=6);a.grid(alpha=.2)
 fig.suptitle('D. H1 red:3B predicted-increment edit (p−z for every architecture)\nOriginal384D goal and predicted proprio unchanged;32candidates; only7/15starts have any success. Energy matching uses predicted increments only.')
 savefig(fig,'D_H1_increment_intervention')
 # Observational relation, no inferential p-values across jointly trained models.
 desc=[]
 for c in ['default','redBlock']:
  for h in [1,3]:
   pool='all32' if h==1 else 'goal_excluded31'
   for x in ['overlap_state_actual','overlap_actual_pred','actual_in_state']:
    xx=[gs[(gs.model==m)&(gs.horizon==h)&(gs.color==c)&(gs.k==16)&(gs.metric==x)]['mean'].iloc[0] for m in models]
    for y in ['response_cosine','response_nrmse2','top5_regret']:
     yy=[(summaryq[(summaryq.model==m)&(summaryq.horizon==h)&(summaryq.color==c)&(summaryq.stage=='3A')&(summaryq.variant=='full_native')&(summaryq.pool==pool)&(summaryq.metric==y)]['mean'].iloc[0] if y=='top5_regret' else gs[(gs.model==m)&(gs.horizon==h)&(gs.color==c)&(gs.k==16)&(gs.metric==y)]['mean'].iloc[0]) for m in models]
     desc.append({'horizon':h,'color':c,'x':x,'y':y,'spearman_across9models_descriptive':spearmanr(xx,yy).statistic,'warning':'not independent training replicates; no causal or significance interpretation'})
 write('geometry_choice_descriptive_association.csv',pd.DataFrame(desc))
 print('summaries and figures complete',flush=True)
if __name__=='__main__':main()
