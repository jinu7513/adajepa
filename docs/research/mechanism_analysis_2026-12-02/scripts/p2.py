"""Extend existing paired-state caches: balanced variance partition and grouped probes."""
import sys,json,gc,time
from pathlib import Path
import numpy as np,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from scripts.factorial16 import OUT,sha256
from plan import load_model
ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent/'training_geometry_20261202'
sys.path.insert(0,str(OLD))
from analyze import extract
from p1 import save,csvwrite,MODELS
KS=[1,2,4,8,16,32,64,'full'];ALPHAS=[.1,1.,10.,100.,1000.,10000.]

def pca(x):
 mu=x.mean(0);_,s,v=np.linalg.svd(x-mu,full_matrices=False);return mu,v.T,s*s

def partition(x):
 # Balanced color x state x feature tensor. Orthogonal two-way ANOVA, no replication noise identifiable.
 grand=x.mean((0,1));color=x.mean(1)-grand;state=x.mean(0)-grand;interaction=x-grand-color[:,None]-state[None];total=float(np.mean(np.sum((x-grand)**2,2)));ce=float(np.mean(np.sum(color*color,1)));se=float(np.mean(np.sum(state*state,1)));ie=float(np.mean(np.sum(interaction*interaction,2)));assert np.isclose(total,ce+se+ie,rtol=1e-7,atol=1e-8)
 return dict(total_energy=total,color_mean_fraction=ce/total,state_mean_fraction=se/total,interaction_fraction=ie/total,same_state_appearance_fraction=(ce+ie)/total,unexplained_numerical_fraction=(total-ce-se-ie)/total)

def fit(x,y,alpha):
 mu=x.mean(0);scale=max(float(np.sqrt(np.mean((x-mu)**2))),1e-6);ym=y.mean(0);ys=y.std(0).clip(1e-6);z=(x-mu)/scale
 w=np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]),z.T@((y-ym)/ys));return mu,scale,ym,ys,w

def predict(x,f):
 mu,scale,ym,ys,w=f;return ((x-mu)/scale@w)*ys+ym

def projected(x,mu,b,k,is_delta=False):return x if k=='full' else (x if is_delta else x-mu)@b[:,:k]

def probe(trainz,trainx,y,episodes,valx,is_delta=False):
 eps=np.random.default_rng(20261210).permutation(np.unique(episodes));folds=np.array_split(eps,3);fold_data=[]
 for fe in folds:
  v=np.isin(episodes,fe);mu,b,p=pca(trainz[~v]);fold_data.append((v,mu,b))
 mu,b,power=pca(trainz);results={}
 for k in KS:
  scores=[]
  for alpha in ALPHAS:
   losses=[]
   for v,fmu,fb in fold_data:
    xx=projected(trainx,fmu,fb,k,is_delta);f=fit(xx[~v],y[~v],alpha);ys=y[~v].std(0).clip(1e-6);losses.append(float(np.mean(((predict(xx[v],f)-y[v])/ys)**2)))
   scores.append(np.mean(losses))
  alpha=ALPHAS[int(np.argmin(scores))];f=fit(projected(trainx,mu,b,k,is_delta),y,alpha);preds={c:predict(projected(x,mu,b,k,is_delta),f) for c,x in valx.items()};results[k]=(preds,dict(alpha=alpha,cv_normalized_mse=list(map(float,scores)),train_variance_explained=1. if k=='full' else float(power[:k].sum()/power.sum())))
 return results,dict(seed=20261210,fold_train_episode_ids=[list(map(int,f)) for f in folds],PCA='Re-fit on each CV training fold; final train/default fit; no validation/red fitting',scale='One common RMS for features, no per-axis whitening; outputs train standardized for alpha selection',alphas=ALPHAS)

def collect():
 sources={}
 for m in MODELS:
  if m in ['C5','C6']:
   dest=ROOT/'features'/f'{m}.npz';dest.parent.mkdir(exist_ok=True)
   if not dest.exists():
    run=OUT/m;cfg=OmegaConf.load(run/'hydra.yaml');cp=run/'checkpoints/model_5.pth';digest=sha256(cp);model=load_model(cp,cfg,int(cfg.num_action_repeat),torch.device('cuda:2'));model.eval();packed={}
    for split,n,colors in [('train',256,['default','blue','green']),('val',128,['default','blue','green','redBlock'])]:
     for c in colors:
      a=extract(model,cfg,split,c,n,'cuda:2',None)
      for key,v in a.items():packed[f'{split}_{c}_{key}']=v
      print(m,split,c,flush=True)
    assert sha256(cp)==digest;np.savez_compressed(dest,**packed);del model;gc.collect();torch.cuda.empty_cache()
  else:dest=OLD/('color_baseline_comparison/D7_features.npz' if m=='D7' else f'{m}_e5/features.npz')
  sources[m]=dict(path=str(dest),sha256=sha256(dest))
 return sources

def main():
 torch.set_num_threads(2);sources=collect();content=[];curves=[];actions=[];conditional=[];provenance={};cache={};datasets={};cfg=OmegaConf.load(OUT/'C0/hydra.yaml');data=Path(cfg.env.dataset.data_path)
 for split in ['train','val']:datasets[split]=torch.load(data/split/'states.pth',map_location='cpu',weights_only=False).numpy()
 firstpairs={}
 for m,src in sources.items():
  a=dict(np.load(src['path']));cache[m]=a;ys={}
  for split in ['train','val']:
   pairs=a[f'{split}_default_pairs'];firstpairs.setdefault(split,pairs);assert np.array_equal(firstpairs[split],pairs)
   state=datasets[split][pairs[:,0],pairs[:,1]+10];assert np.allclose(state[:,2:5],a[f'{split}_default_state'])
   ys[split]=np.c_[state[:,2:4],np.sin(state[:,4]),np.cos(state[:,4]),state[:,:2]].astype(float)
   for c in ['default','blue','green']+(['redBlock'] if split=='val' else []):assert np.array_equal(pairs,a[f'{split}_{c}_pairs']) and np.array_equal(a[f'{split}_default_state'],a[f'{split}_{c}_state'])
   for colors,label in [(['default','blue','green'],'training_colors'),*([(['default','redBlock'],'default_red')] if split=='val' else [])]:
    x=np.stack([a[f'{split}_{c}_z'] for c in colors]).astype(float);content.append(dict(model=m,split=split,colors=label,paired_states=x.shape[1],**partition(x)))
  z=a['train_default_z'].astype(float);valz={c:a[f'val_{c}_z'].astype(float) for c in ['default','redBlock']};episodes=a['train_default_pairs'][:,0];vs=a['val_default_pairs'][:,0]
  result,prov=probe(z,z,ys['train'],episodes,valz);provenance[m]=prov
  mu,b,p=pca(z);norm=p[p>1e-16]/p.sum();rank=float(np.exp(-(norm*np.log(norm)).sum()));delta=a['val_default_next']-a['val_default_z'];r16=float(np.square(delta@b[:,:16]).sum()/np.square(delta).sum())
  for k,(preds,meta) in result.items():
   for c,pred in preds.items():
    for group,sl in [('block_xy',slice(0,2)),('angle_sincos',slice(2,4)),('agent_xy',slice(4,6))]:
     err=(pred[:,sl]-ys['val'][:,sl]);baseline=ys['train'][:,sl].mean(0)-ys['val'][:,sl];curves.append(dict(model=m,color=c,k=k,target=group,n=len(pred),independent_trajectories=len(np.unique(vs)),coordinate_rmse=float(np.sqrt(np.mean(err**2))),euclidean_rmse=float(np.sqrt(np.mean(np.sum(err**2,1)))),constant_coordinate_rmse=float(np.sqrt(np.mean(baseline**2))),normalized_mse_vs_constant=float(np.mean(err**2)/np.mean(baseline**2)),alpha=meta['alpha'],train_variance_explained=meta['train_variance_explained'],train_default_state_erank=rank,R16_default=r16))
  dx=a['train_default_next']-a['train_default_z'];vdx={c:a[f'val_{c}_next']-a[f'val_{c}_z'] for c in valz};ar,ap=probe(z,dx.astype(float),a['train_default_actions'].astype(float),episodes,vdx,True);provenance[m]['action_probe']=ap
  for k,(preds,meta) in ar.items():
   for c,pred in preds.items():
    target=a[f'val_{c}_actions'];err=pred-target;base=target-a['train_default_actions'].mean(0);actions.append(dict(model=m,color=c,k=k,n=len(pred),normalized_action_rmse=float(np.sqrt(np.mean(err**2))),mse_vs_train_constant=float(np.mean(err**2)/np.mean(base**2)),alpha=meta['alpha'],train_variance_explained=meta['train_variance_explained']))
  for c in valz:
   target=a[f'val_{c}_next'];cur=a[f'val_{c}_z'];copy=float(np.mean((target-cur)**2));tv=float(np.mean(np.var(target,axis=0)))
   for label in ['pred','shuffle1','shuffle5','zero_action']:
    x=a[f'val_{c}_{label}'];mse=float(np.mean((x-target)**2));conditional.append(dict(model=m,color=c,method=label,visual_mean_token_mse=mse,over_copy=mse/copy,over_target_variance=mse/tv,ratio_to_correct=mse/float(np.mean((a[f'val_{c}_pred']-target)**2)),n=len(target),independent_trajectories=len(np.unique(vs))))
  print('P2 CPU probes',m,'done',flush=True)
 csvwrite(ROOT/'P2_feature_content.csv',content);csvwrite(ROOT/'P2_topk_physical.csv',curves);csvwrite(ROOT/'P2_topk_action.csv',actions);csvwrite(ROOT/'P2_conditional_action.csv',conditional)
 save(ROOT/'P2_manifest.json',dict(sources=sources,data={str(data/s/'states.pth'):sha256(data/s/'states.pth') for s in ['train','val']},script_sha256=sha256(Path(__file__)),protocol=provenance,partition='Two-way balanced color x matched physical-state index ANOVA; state-index main effect is NOT all physics; interaction combines appearance-dependent state content, not separable noise; no independent noise replicates',probes='Train/default ONLY. Full means all384 raw latent coordinates; top-k never whitened. Red used only for evaluation. Action probe uses observed change projected onto state PCA basis. Normalized action units from dataset.',training_windows=256,validation_windows=128))
 out=ROOT/'figures';out.mkdir(exist_ok=True)
 fig,axs=plt.subplots(2,3,figsize=(15,8),layout='constrained')
 for row,c in enumerate(['default','redBlock']):
  for col,target in enumerate(['block_xy','angle_sincos','agent_xy']):
   ax=axs[row,col]
   for m in MODELS:
    rr=[r for r in curves if r['model']==m and r['color']==c and r['target']==target];ax.plot(range(8),[r['normalized_mse_vs_constant'] for r in rr],'o-',ms=3,label=m)
   ax.axhline(1,c='k',ls='--',lw=1);ax.set_xticks(range(8),map(str,KS));ax.set_title(c+' / '+target);ax.set_ylabel('MSE / train-constant MSE');ax.set_xlabel('Train/default state PCs (full=384D)');ax.grid(alpha=.2);ax.set_yscale('log')
 axs[0,0].legend(fontsize=7);fig.suptitle('Grouped 3-fold train CV; no red fitting, no per-axis whitening');fig.savefig(out/'P2_topk_physical.png',dpi=190);fig.savefig(out/'P2_topk_physical.pdf');plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained')
 for ax,c in zip(axs,['default','redBlock']):
  for m in MODELS:
   rr=[r for r in actions if r['model']==m and r['color']==c];ax.plot(range(8),[r['mse_vs_train_constant'] for r in rr],'o-',label=m)
  ax.axhline(1,c='k',ls='--');ax.set_xticks(range(8),map(str,KS));ax.set_title(c);ax.set_ylabel('Action MSE / train-constant MSE');ax.grid(alpha=.2);ax.legend(fontsize=7)
 fig.suptitle('Observed latent change -> action readout; NOT inverse-head or causal accuracy');fig.savefig(out/'P2_topk_action.png',dpi=190);plt.close(fig)
 fig,ax=plt.subplots(figsize=(10,4),layout='constrained');bottom=np.zeros(len(MODELS))
 for key in ['color_mean_fraction','state_mean_fraction','interaction_fraction']:
  vals=np.array([next(r for r in content if r['model']==m and r['split']=='val' and r['colors']=='default_red')[key] for m in MODELS]);ax.bar(MODELS,vals,bottom=bottom,label=key);bottom+=vals
 ax.set_ylabel('Fraction of centered paired-color variance');ax.legend(fontsize=8);ax.set_title('Held-out default/red decomposition; state-index signal is not necessarily physics');fig.savefig(out/'P2_variance_partition.png',dpi=190);plt.close(fig)
 save(ROOT/'P2_status.json',dict(state='complete',time=time.time()))
if __name__=='__main__':main()
