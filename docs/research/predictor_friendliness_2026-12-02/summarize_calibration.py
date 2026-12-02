from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;F=R/'figures';F.mkdir(exist_ok=True);d=pd.read_csv(R/'calibration_errors.csv');draw=np.random.default_rng(20261245).integers(21,size=(10000,21));rows=[]
for (m,method,target),a in d.groupby(['model','method','target']):
 a=a.sort_values(['trajectory','window_start']);s=a.groupby('trajectory').agg(err=('squared_error','sum'),base=('constant_squared_error','sum'),n=('squared_error','size'));assert len(s)==21;rmse=np.sqrt(s.err.to_numpy()[draw].sum(1)/s.n.to_numpy()[draw].sum(1));lo,hi=np.percentile(rmse,[2.5,97.5]);base=d[(d.model==m)&(d.method=='raw_red')&(d.target==target)].sort_values(['trajectory','window_start']);assert np.array_equal(a[['trajectory','window_start']],base[['trajectory','window_start']]);bs=base.groupby('trajectory').squared_error.sum().to_numpy();delta=rmse-np.sqrt(bs[draw].sum(1)/s.n.to_numpy()[draw].sum(1));dl,dh=np.percentile(delta,[2.5,97.5]);rows.append(dict(model=m,method=method,target=target,euclidean_rmse=np.sqrt(a.squared_error.mean()),low=lo,high=hi,rmse_change_from_raw_red=np.sqrt(a.squared_error.mean())-np.sqrt(base.squared_error.mean()),change_low=dl,change_high=dh,mse_vs_train_constant=a.squared_error.sum()/a.constant_squared_error.sum(),angle_mae_deg=a.angle_abs_error_deg.mean(),windows=len(a),independent_trajectories=21))
s=pd.DataFrame(rows);s.to_csv(R/'calibration_summary.csv',index=False);co=pd.read_csv(R/'correspondence_errors.csv');cs=[]
for (m,method),a in co.groupby(['model','method']):
 z=a.groupby('trajectory').normalized_squared_correspondence_error.agg(['sum','count']);ar=np.sqrt(z['sum'].to_numpy()[draw].sum(1)/z['count'].to_numpy()[draw].sum(1));lo,hi=np.percentile(ar,[2.5,97.5]);cs.append(dict(model=m,method=method,normalized_paired_rmse=np.sqrt(a.normalized_squared_correspondence_error.mean()),low=lo,high=hi,trajectories=21))
cs=pd.DataFrame(cs);cs.to_csv(R/'correspondence_summary.csv',index=False);r=pd.read_csv(R/'query_distance_rankings.csv');rs=[]
for key,a in r.groupby(['model','method','target']):
 f=a.groupby('fold').spearman.mean();rs.append(dict(zip(['model','method','target'],key))|dict(mean_query_spearman=a.spearman.mean(),min_fold_mean=f.min(),max_fold_mean=f.max(),query_states=len(a),independent_trajectories=a.trajectory.nunique(),min_neighbors=a.neighbors.min(),max_neighbors=a.neighbors.max()))
pd.DataFrame(rs).to_csv(R/'query_distance_summary.csv',index=False)
methods=['default','raw_red','cal_default_to_default','cal_default_to_red','cal_red_to_red','translation_red','orthogonal_red','affine_red'];labels=['Original default → default','Original default → red','Calibration default → default','Calibration default → red','Calibration red → red (oracle)','Default probe + translation','Default probe + orthogonal','Default probe + affine'];fig,axs=plt.subplots(1,2,figsize=(13,5.5),layout='constrained')
for ax,m in zip(axs,['S7','C7']):
 a=s[(s.model==m)&(s.target=='block_xy')].set_index('method').loc[methods];v=a.euclidean_rmse.to_numpy();ax.barh(range(8),v,xerr=np.array([v-a.low.to_numpy(),a.high.to_numpy()-v]),color=['#64748b','#dc2626','#94a3b8','#ef4444','#2563eb','#a78bfa','#8b5cf6','#059669']);ax.set_yticks(range(8),labels,fontsize=8);ax.invert_yaxis();ax.set_xlabel('Block XY Euclidean RMSE (px)');ax.set_title(m);ax.set_xlim(0,105);ax.grid(axis='x',alpha=.2)
fig.suptitle('Red calibration diagnostics: independent test trajectories\n21-trajectory conditional bootstrap; original probe: 256 train states; calibration: 82–88 states');fig.savefig(F/'red_calibration_readouts.png',dpi=175);fig.savefig(F/'red_calibration_readouts.pdf');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained')
for i,m in enumerate(['S7','C7']):
 a=cs[cs.model==m].set_index('method').loc[['raw_red','translation_red','orthogonal_red','affine_red']];axs[0].bar(np.arange(4)+(i-.5)*.36,a.normalized_paired_rmse,width=.36,label=m)
 for method,ls in [('default','-'),('raw_red','--')]:
  a=pd.DataFrame(rs);a=a[(a.model==m)&(a.method==method)].set_index('target').loc[['agent_xy','block_xy','block_angle','combined']];axs[1].plot(range(4),a.mean_query_spearman,'o'+ls,label=m+' '+method)
axs[0].set_xticks(range(4),['Raw red','Translation','Orthogonal','Affine']);axs[0].set_ylabel('Paired latent RMSE / TRAIN-default radius');axs[0].set_title('Within-model correspondence on unseen states');axs[1].set_xticks(range(4),['Agent XY','Block XY','Angle','Combined']);axs[1].set_ylabel('Mean query Spearman');axs[1].set_title('Within-color latent vs physical distance ranks')
for ax in axs:ax.legend(fontsize=8);ax.grid(alpha=.2)
fig.suptitle('New paired-state geometry controls; pair counts are not independent samples');fig.savefig(F/'alignment_and_relations.png',dpi=175);fig.savefig(F/'alignment_and_relations.pdf');plt.close(fig)
print(s[(s.target=='block_xy')][['model','method','euclidean_rmse','low','high','rmse_change_from_raw_red','change_low','change_high']].to_string(index=False));print(cs.to_string(index=False))
