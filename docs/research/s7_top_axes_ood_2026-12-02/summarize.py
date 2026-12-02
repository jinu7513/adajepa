from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;F=R/'figures';F.mkdir(exist_ok=True);CONDS=['default','redBlock','snp1','snp5','L'];LABELS=['Default','Red','SNP1','SNP5','Real L'];COLORS=['#475569','#dc2626','#0d9488','#0284c7','#7c3aed'];d=pd.read_csv(R/'readout_curves.csv');b=pd.read_csv(R/'band_dynamics.csv');q=pd.read_csv(R/'paired_band_contrasts.csv')
fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
for j,(band,k,label,color) in enumerate([('head',16,'Top 16','#2563eb'),('full',384,'Full 384','#f59e0b')]):
 a=d[(d.target=='block_xy')&(d.band==band)&(d.k==k)].set_index('condition').loc[CONDS];v=a.euclidean_rmse.to_numpy();axes[0].bar(np.arange(5)+(j-.5)*.36,v,.36,label=label,color=color,yerr=[v-a.low.to_numpy(),a.high.to_numpy()-v],capsize=2)
a=q[(q.target=='block_xy')&(q.band=='head')&(q.k==16)].set_index('condition').loc[CONDS];v=a.rmse_minus_full.to_numpy();axes[1].errorbar(range(5),v,yerr=[v-a.low.to_numpy(),a.high.to_numpy()-v],fmt='o',capsize=5,color='#334155');axes[1].axhline(0,color='black',lw=1);axes[1].set_ylabel('Top16 minus full RMSE (px)\nnegative: top16 better');axes[0].set_ylabel('Block position Euclidean RMSE (px)');axes[0].legend()
for ax in axes:ax.set_xticks(range(5),LABELS);ax.grid(axis='y',alpha=.2)
fig.suptitle('S7 fixed default-trained probes: leading axes help red, hurt other conditions\n270 replay windows / 15 trajectories; conditional paired 95% bootstrap intervals; L changes physics')
for ext in ['png','pdf']:fig.savefig(F/f'primary_block_readout.{ext}',dpi=170)
plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
settings=[('observed','block_xy','euclidean_rmse','Block position readout (px)'),('observed','block_displacement','euclidean_rmse','Observed change → block displacement (px)'),('observed','action','mse_vs_train_constant','Observed change → action (MSE / constant)'),('predicted','block_displacement','euclidean_rmse','Predicted change → block displacement (px)')]
for ax,(mode,target,metric,title) in zip(axes.flat,settings):
 for c,label,color in zip(CONDS,LABELS,COLORS):
  a=d[(d.condition==c)&(d['mode']==mode)&(d.target==target)&(d.band.isin(['head','full']))].sort_values('k');assert len(a)==7;ax.plot(a.k,a[metric],'o-',label=label,color=color,ms=4)
 ax.set_xscale('log',base=2);ax.set_xticks([4,8,16,32,64,128,384],['4','8','16','32','64','128','Full']);ax.set_xlabel('Number of leading TRAIN/default state PCs');ax.set_title(title,fontsize=10);ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle('S7: no single variance cutoff is best across conditions and targets\nRidge choices fixed from original TRAIN CV; curves are descriptive, not OOD rank selection')
for ext in ['png','pdf']:fig.savefig(F/f'rank_transfer_curves.{ext}',dpi=170)
plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
for band,k,label,offset,color in [('head',16,'Top16',-.24,'#2563eb'),('tail',16,'Remaining368',0,'#7c3aed'),('full',384,'Full384',.24,'#f59e0b')]:
 a=b[(b.band==band)&(b.k==k)].set_index('condition').loc[CONDS];axes[0].bar(np.arange(5)+offset,a.prediction_over_copy,.23,label=label,color=color)
a=b[(b.band=='head')&(b.k==16)].set_index('condition').loc[CONDS];axes[1].bar(range(5),a.observed_transition_energy_fraction*100,color=COLORS);axes[1].set_ylim(0,100)
for c,label,color in zip(CONDS,LABELS,COLORS):
 a=d[(d.condition==c)&(d['mode']=='observed')&(d.target=='block_rotation')&(d.band.isin(['head','full']))].sort_values('k');assert len(a)==7;axes[2].plot(a.k,a.mse_vs_train_constant,'o-',label=label,color=color,ms=3)
axes[0].set_ylabel('Projected prediction MSE / projected copy MSE');axes[0].set_title('Lower latent error is not sufficient');axes[0].legend(fontsize=7);axes[1].set_ylabel('Observed change energy in top16 (%)');axes[1].set_title('Different retained transition targets');axes[2].set_ylabel('Rotation-change MSE / TRAIN constant');axes[2].set_title('Rotation: smaller error can remain near constant');axes[2].set_xscale('log',base=2);axes[2].set_yscale('log');axes[2].set_xticks([4,16,64,384],['4','16','64','Full']);axes[2].axhline(1,color='black',ls=':',lw=1);axes[2].legend(fontsize=7)
for ax in axes[:2]:ax.set_xticks(range(5),LABELS)
for ax in axes:ax.grid(axis='y',alpha=.2)
fig.suptitle('S7 band diagnostics: same frozen model; projection is analysis, not a new predictor')
for ext in ['png','pdf']:fig.savefig(F/f'prediction_and_retained_information.{ext}',dpi=170)
plt.close(fig)
# Reuse the old candidate metrics explicitly, with their own cohort and scope.
r=R.parent/'subspace_geometry_followup_20261202';old=pd.read_csv(r/'projection_candidate_quality.csv');old=old[(old.model=='S7')&(old.stage=='3A')&(old.horizon==3)&(old.pool=='goal_excluded31')&(((old.variant=='top_native')&(old.k.isin([16,64])))|((old.variant=='full_native')&(old.k==384)))];old.groupby(['color','variant','k']).agg(top5_regret=('top5_regret','mean'),independent_starts=('start','nunique')).reset_index().to_csv(R/'reused_candidate_summary.csv',index=False)
source=R.parent/'head_tail_tradeoff_20261202/physical_action_probes.csv';orig=pd.read_csv(source);orig[(orig.model=='S7')].to_csv(R/'reused_original_probe_curves.csv',index=False)
p=pd.read_csv(R/'per_trajectory_errors.csv.gz');x=p[((p.band=='head')&(p.k==16))|(p.band=='full')].groupby(['condition','mode','target','band','stratum']).agg(error=('coordinate_squared_error_sum','sum'),constant=('constant_squared_error_sum','sum'),windows=('n','sum'),trajectories=('trajectory','nunique'),dimensions=('target_dimensions','first')).reset_index();x['euclidean_rmse']=np.sqrt(x.error/x.windows*x.dimensions);x['mse_vs_train_constant']=x.error/x.constant;x.to_csv(R/'head16_full_strata.csv',index=False)
print('3 figure pairs and summaries complete')
