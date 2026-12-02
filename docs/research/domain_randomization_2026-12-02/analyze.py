"""CPU-only D7/S7/C7 comparison from verified paired-window caches. No model training."""
from pathlib import Path
import json,csv,hashlib,time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'mechanism_analysis_20261202_v1'
MODELS=['D7','S7','C7'];KS=[1,2,4,8,16,32,64,128,384]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_csv(p,rows):
 with p.open('w') as f:w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
 t=time.time();manifest=json.loads((OLD/'P2_manifest.json').read_text());raw={};summary=[];curves=[];pcadata={};checks=[]
 for model in MODELS:
  src=Path(manifest['sources'][model]['path']);assert sha(src)==manifest['sources'][model]['sha256'];a=dict(np.load(src));raw[model]=a
  assert np.array_equal(a['val_default_pairs'],a['val_redBlock_pairs'])
  if model!='D7':assert np.array_equal(a['val_default_pairs'],raw['D7']['val_default_pairs'])
  for c in ['default','blue','green']:assert np.array_equal(a['train_default_pairs'],a[f'train_{c}_pairs'])
  # A train-only pooled-color basis for paired-color visualization; red never enters the fit.
  train=np.concatenate([a[f'train_{c}_z'] for c in ['default','blue','green']]).astype(float);mean=train.mean(0);_,sing,vh=np.linalg.svd(train-mean,full_matrices=False);basis=vh.T
  scores={c:(a[f'val_{c}_z']-mean)@basis[:,:3] for c in ['default','redBlock']};pcadata[model]=(scores,sing[:3]**2/(sing**2).sum())
  # Default-only state PCA for directional prediction diagnostics; full384 includes the orthogonal complement.
  x=a['train_default_z'].astype(float);mu=x.mean(0);_,s,vh=np.linalg.svd(x-mu,full_matrices=True);u=vh.T;power=np.pad(s*s,(0,384-len(s)))
  assert np.allclose(u.T@u,np.eye(384),atol=1e-10)
  eps=a['val_default_pairs'][:,0]
  for c in ['default','redBlock']:
   dz=(a[f'val_{c}_next']-a[f'val_{c}_z']).astype(float);dp=(a[f'val_{c}_pred']-a[f'val_{c}_z']).astype(float);obs=dz@u;pred=dp@u
   for k in KS:
    den=float(np.square(obs[:,:k]).sum());error=float(np.square(pred[:,:k]-obs[:,:k]).sum());curves.append(dict(model=model,color=c,k=k,train_state_variance_fraction=float(power[:k].sum()/power.sum()),observed_transition_fraction=float(np.square(obs[:,:k]).sum()/np.square(dz).sum()),predicted_transition_fraction=float(np.square(pred[:,:k]).sum()/np.square(dp).sum()),prediction_error_over_copy=error/den if den>1e-20 else None,observed_energy_per_window=den/len(dz),prediction_error_per_window=error/len(dz)))
   assert np.isclose(curves[-1]['prediction_error_over_copy'],np.square(dp-dz).sum()/np.square(dz).sum(),rtol=1e-10)
   # Bootstrap at trajectory level with fitted basis/model fixed; no training-seed uncertainty.
   units=np.unique(eps);num=np.array([np.square(dp[eps==e]-dz[eps==e]).sum() for e in units]);den=np.array([np.square(dz[eps==e]).sum() for e in units]);ix=np.random.default_rng(20261212).integers(len(units),size=(5000,len(units)));ratios=num[ix].sum(1)/den[ix].sum(1)
   summary.append(dict(model=model,color=c,windows=len(dz),trajectories=len(units),prediction_over_copy=float(num.sum()/den.sum()),low=float(np.quantile(ratios,.025)),high=float(np.quantile(ratios,.975))))
  checks.append(dict(model=model,source=str(src),sha256=sha(src),train_windows=256,validation_windows=128,validation_trajectories=len(np.unique(eps)),basis_orthonormal=True,full_projection_error_parity=True))
 out=ROOT/'figures';out.mkdir(exist_ok=True)
 fig=plt.figure(figsize=(14,8),layout='constrained')
 for j,m in enumerate(MODELS):
  scores,power=pcadata[m]
  for row in [0,1]:
   ax=fig.add_subplot(2,3,1+j+3*row,projection='3d')
   for idx in range(0,128,6):
    v=np.vstack([scores['default'][idx],scores['redBlock'][idx]]);ax.plot(v[:,0],v[:,1],v[:,2],c='gray',alpha=.28,lw=.6)
   for c,marker in [('default','o'),('redBlock','^')]:
    z=scores[c];kw={'c':'steelblue' if c=='default' else 'orangered'} if row==0 else {'c':raw[m]['val_default_state'][:,0],'cmap':'viridis','vmin':float(raw['D7']['val_default_state'][:,0].min()),'vmax':float(raw['D7']['val_default_state'][:,0].max())}
    sc=ax.scatter(z[:,0],z[:,1],z[:,2],s=11,alpha=.7,marker=marker,label=c,**kw)
   ax.set_title(m+(' / observation color' if row==0 else ' / true block x'));ax.set_xlabel(f'PC1 ({power[0]*100:.1f}%)');ax.set_ylabel(f'PC2 ({power[1]*100:.1f}%)');ax.set_zlabel(f'PC3 ({power[2]*100:.1f}%)');ax.tick_params(labelsize=7)
   if row==0:ax.legend(fontsize=7)
  # Shared horizontal colorbar avoids overlap with the 3D z-axis labels.
 fig.colorbar(sc,ax=[ax for ax in fig.axes if 'true block x' in ax.get_title()],orientation='horizontal',shrink=.55,pad=.04,label='True block x (px)')
 fig.suptitle('D7 / S7 / C7: matched physical states, default vs held-out red\nEach model has its own train-pooled-color PCA basis; axes are not aligned across models. Lines join matched states.')
 fig.savefig(out/'paired_color_pca3d.png',dpi=180);fig.savefig(out/'paired_color_pca3d.pdf');plt.close(fig)
 fig,axs=plt.subplots(2,3,figsize=(14,8),layout='constrained')
 for col,m in enumerate(MODELS):
  for c,cc in [('default','steelblue'),('redBlock','orangered')]:
   rr=[r for r in curves if r['model']==m and r['color']==c];xx=np.arange(len(KS));axs[0,col].plot(xx,[r['observed_transition_fraction'] for r in rr],color=cc,label=c+' observed change');axs[0,col].plot(xx,[r['predicted_transition_fraction'] for r in rr],color=cc,ls='--',label=c+' predicted change');axs[1,col].plot(xx,[r['prediction_error_over_copy'] for r in rr],color=cc,marker='o',label=c)
  axs[0,col].plot(xx,[r['train_state_variance_fraction'] for r in rr],color='black',ls=':',label='Train state variance');axs[0,col].set_title(m);axs[0,col].set_ylabel('Cumulative energy fraction');axs[1,col].axhline(1,color='gray',ls='--',label='Copy baseline');axs[1,col].set_yscale('log');axs[1,col].set_ylabel('Projected prediction error / copy error');axs[1,col].set_ylim(.01,10);axs[0,col].set_ylim(0,1.02)
  for ax in axs[:,col]:ax.set_xticks(xx,[str(k) if k!=384 else 'full' for k in KS]);ax.grid(alpha=.2);ax.set_xlabel('Train/default state PCs');ax.legend(fontsize=7)
 fig.suptitle('Where does variation lie, and is it predicted better than persistence?\nFrozen existing predictions projected for scoring only; no projected rollout or new predictor training.')
 fig.savefig(out/'pca_energy_and_predictor_skill.png',dpi=180);fig.savefig(out/'pca_energy_and_predictor_skill.pdf');plt.close(fig)
 write_csv(ROOT/'directional_prediction.csv',curves);write_csv(ROOT/'prediction_summary.csv',summary)
 (ROOT/'provenance.json').write_text(json.dumps(dict(source_checks=checks,script_sha256=sha(Path(__file__)),bootstrap_seed=20261212,bootstrap_draws=5000,fit='All PCA bases fit only on train split; red never used. Visualizations pooled default/blue/green, directional diagnostics default-only. Paired windows, own basis per model; no raw cross-model coordinate alignment.',scope='Scoring projections only. No training, projected rollout, adaptation, or new deployment. Does not identify an optimal useful subspace or prove natural predictor subspace use.',elapsed_seconds=time.time()-t),indent=2))
 print(json.dumps(summary,indent=2));print('seconds',time.time()-t)
if __name__=='__main__':main()
