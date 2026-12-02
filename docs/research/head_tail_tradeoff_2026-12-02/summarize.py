"""Derived summaries, conditional trajectory bootstrap and static scientific figures."""
from pathlib import Path
import numpy as np,pandas as pd,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;F=R/'figures';F.mkdir(exist_ok=True);KS=[4,8,16,32,64,128];MODELS=['D7','S7','C7'];p=pd.read_csv(R/'physical_action_probes.csv');s=pd.read_csv(R/'selection_summary.csv');g=pd.read_csv(R/'grid_summary.csv');b=pd.read_csv(R/'band_signals.csv')
def save(fig,name):
 fig.savefig(F/(name+'.png'),dpi=165);fig.savefig(F/(name+'.pdf'));plt.close(fig)
# Trajectory-aggregated probe errors preserve original window weights when clusters resampled.
a=np.load(R/'probe_errors_private.npz');rows=[]
for m in p.model.unique():
 ep=a[m+'_val_episode'];eps=np.unique(ep)
 for c in ['default','redBlock']:
  for t in p.target.unique():
   base=a[f'{m}_{c}_{t}_baseline']
   for band,k in [('full',384)]+[(band,k) for k in KS for band in ['head','tail']]:
    er=a[f'{m}_{c}_{t}_{band}{k}_mse']
    for e in eps:
     mask=ep==e;rows.append(dict(model=m,color=c,target=t,band=band,k=k,episode=int(e),windows=int(mask.sum()),squared_error_sum=float(er[mask].sum()),constant_squared_error_sum=float(base[mask].sum())))
tr=pd.DataFrame(rows);tr.to_csv(R/'probe_per_trajectory.csv',index=False);contrasts=[];draw=np.random.default_rng(20261229).integers(21,size=(5000,21))
for keys,x in tr.groupby(['model','color','target']):
 full=x[x.band=='full'].sort_values('episode');assert len(full)==21
 for band in ['head','tail']:
  for k in KS:
   y=x[(x.band==band)&(x.k==k)].sort_values('episode');assert np.array_equal(full.episode,y.episode)
   de=full.squared_error_sum.to_numpy()-y.squared_error_sum.to_numpy();den=full.constant_squared_error_sum.to_numpy();ds=de[draw].sum(1)/den[draw].sum(1);lo,hi=np.percentile(ds,[2.5,97.5]);contrasts.append(dict(zip(['model','color','target'],keys))|dict(comparator=band,k=k,full_minus_band_nmse=float(de.sum()/den.sum()),low=float(lo),high=float(hi)))
pd.DataFrame(contrasts).to_csv(R/'probe_paired_contrasts.csv',index=False)
# Pooled signal energies: ratio of summed energies, NOT mean of per-start ratios.
bb=b.groupby(['model','horizon','color','basis','k','band'],as_index=False)[['actual_response_energy','predicted_response_energy','response_error','color_effect_deformation_energy']].sum();bb['response_nse']=bb.response_error/bb.actual_response_energy;bb['color_deformation_over_response']=bb.color_effect_deformation_energy/bb.actual_response_energy;den=bb.groupby(['model','horizon','color','basis','k']).actual_response_energy.transform('sum');bb['actual_fraction']=bb.actual_response_energy/den;bb.to_csv(R/'band_pooled_summary.csv',index=False)
# Numeric policy table including native and uniform-gain anchors.
ss=s.query("way=='calibrated_native' & rule=='erm' & horizon==3 & metric=='top5_regret'").copy();ss['native_regret']=ss['mean']-ss.change_from_full;ss.to_csv(R/'policy_comparison.csv',index=False)
# Selected coefficients do not equal realized cost fractions.
sel=pd.read_csv(R/'selected_parameters.csv');cal=pd.read_csv(R/'calibration.csv');merged=sel.merge(cal,on=['model','fold','way','basis','k','alpha_head'],validate='many_to_one',suffixes=('','_cal'))
merged['fit_head_cost_fraction']=merged.alpha_head*merged.fit_top_mean/(merged.alpha_head*merged.fit_top_mean+(1-merged.alpha_head)*merged.fit_tail_mean);merged.to_csv(R/'selected_weight_interpretation.csv',index=False)
fig,axs=plt.subplots(3,3,figsize=(13,10),layout='constrained')
for row,m in enumerate(MODELS):
 for col,(target,title) in enumerate([('block_xy','Block location'),('block_displacement','Observed block displacement'),('action','Observed change → action')]):
  ax=axs[row,col];z=p.query('model==@m & color=="redBlock" & target==@target')
  for band,color in [('head','#2563eb'),('tail','#d97706')]:
   q=z[z.band==band].sort_values('k');ax.plot(KS,q.mse_vs_train_constant,'o-',color=color,label=band)
  full=float(z[z.band=='full'].mse_vs_train_constant.iloc[0]);ax.axhline(full,color='#059669',lw=2,label='full');ax.axhline(1,color='gray',ls=':',label='train-mean baseline');ax.set_xscale('log',base=2);ax.set_xticks(KS,list(map(str,KS)));ax.set_xlabel('Split k (head k axes; tail 384−k)');ax.set_ylabel('MSE / train-mean MSE');ax.set_title(m+' · '+title);ax.grid(alpha=.2)
axs[0,0].legend(fontsize=8);fig.suptitle('Red transfer: default-trained linear probes; all ridge choices use TRAIN CV');save(fig,'head_tail_information')
fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
for ax,m in zip(axs,MODELS):
 for c,ls in [('default','-'),('redBlock','--')]:
  for band,color in [('head','#2563eb'),('tail','#d97706')]:
   z=p.query('model==@m & color==@c & target=="block_xy" & band==@band').sort_values('k');ax.plot(KS,z.euclidean_rmse,ls,color=color,marker='o',ms=3,label=c+' '+band)
  full=float(p.query('model==@m & color==@c & target=="block_xy" & band=="full"').euclidean_rmse.iloc[0]);ax.axhline(full,color='#059669',ls=ls,label=c+' full')
 ax.set_xscale('log',base=2);ax.set_xticks(KS,list(map(str,KS)));ax.set_title(m);ax.set_xlabel('Split k');ax.set_ylabel('Block Euclidean RMSE (px)');ax.grid(alpha=.2)
axs[0].legend(fontsize=7);fig.suptitle('Physical content versus transfer of the same default-trained readout');save(fig,'default_red_transfer')
fig,axs=plt.subplots(2,3,figsize=(13,7),layout='constrained')
for row,c in enumerate(['default','redBlock']):
 for ax,m in zip(axs[row],MODELS):
  z=g.query('model==@m & color==@c & horizon==3 & basis=="state" & way=="calibrated_native"');table=z.pivot(index='k',columns='alpha_head',values='top5_regret').loc[KS];native=table[.5].iloc[0];im=ax.imshow(table.to_numpy()-native,aspect='auto',cmap='RdBu_r',vmin=-.5,vmax=.5);ax.set_xticks(range(9),['0','.125','.25','.375','.5','.625','.75','.875','1'],rotation=45);ax.set_yticks(range(6),KS);ax.set_xlabel('Head coefficient α (0=tail only, 1=head only)');ax.set_ylabel('Split k');ax.set_title(f'{m} · {c} (native {native:.3f})')
fig.colorbar(im,ax=axs.ravel().tolist(),label='Change in top5 proxy regret (negative better; clipped ±0.5)',shrink=.85);fig.suptitle('State-PCA score sweep: fit-default energy calibrated, unchanged proprio\nDescriptive grid; red is not used for policy selection');save(fig,'cost_weight_sweep')
fig,axs=plt.subplots(1,2,figsize=(13,4.8),layout='constrained');order=['C4','C5','C6','C7','D6','D7','S0','C0','S7']
for ax,c in zip(axs,['default','redBlock']):
 for rule,shift,color in [('erm',-.12,'#2563eb'),('guard1se',.12,'#d97706')]:
  z=s.query('way=="calibrated_native" & rule==@rule & horizon==3 & color==@c & metric=="top5_regret"').set_index('model').loc[order];v=z.change_from_full.to_numpy();ax.errorbar(v,np.arange(9)+shift,xerr=np.array([v-z.change_low.to_numpy(),z.change_high.to_numpy()-v]),fmt='o',color=color,ms=4,label=rule)
 ax.set_yticks(range(9),order);ax.axvline(0,color='black',lw=1);ax.set_xlabel('Held-out selected − native top5 proxy regret');ax.set_title(c);ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle('Selection on default fit starts: no consistent C7/S7 improvement\nConditional 95% paired-start bootstrap; 15 starts, exploratory');save(fig,'heldout_policy_selection')
fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
z=bb.query('horizon==3 & color=="redBlock" & basis=="state" & k==16 & model in @MODELS')
for ax,metric,title in zip(axs,['actual_fraction','response_nse','color_deformation_over_response'],['Realized response energy fraction','Prediction error / realized response energy','Color deformation / realized response energy']):
 for i,band in enumerate(['head','tail']):
  y=z[z.band==band].set_index('model').loc[MODELS];ax.bar(np.arange(3)+(i-.5)*.34,y[metric],width=.34,label=band)
 ax.set_xticks(range(3),MODELS);ax.set_title(title,fontsize=10);ax.grid(axis='y',alpha=.2);ax.legend()
fig.suptitle('Head16 / tail368: candidate-centered action effects, red H3, all32 candidates\nRatios of summed energies; separate from goal-excluded selection metric');save(fig,'band_response_fidelity')
print('summaries and figures complete')
