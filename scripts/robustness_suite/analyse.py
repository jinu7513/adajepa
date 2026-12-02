"""All16 frozen representation analysis in default/red/SNP1/SNP5/realL."""
import argparse,fcntl,json,time,sys
from pathlib import Path
import numpy as np,torch,hydra
from omegaconf import OmegaConf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plan import load_model
from scripts.factorial16 import OUT,sha256
from scripts.adaptation_gain import save
from scripts.diagnose_c7_contact import ContactEnv,phases
from scripts.transition_geometry.remeasure import render_exact_pose
from scripts.probe_transition_subspaces import REPLAYS,analyse,fit_ridge,predict_ridge
import scripts.probe_transition_subspaces as original
from planning.image_corruption import corrupt_frames
from datasets.pusht_dset import ACTION_MEAN,ACTION_STD,PROPRIO_MEAN,PROPRIO_STD
DEST=OUT/'robustness_suite_20261201/analysis'
ORDER=['C4','C5','C6','C7','D4','D5','D6','D7','C0','D0','C2','D2','C3','D3','C1','D1']
CONDITIONS=['default','redBlock','snp1','snp5','L']

def make_l_replays():
 d=DEST/'L_replays';d.mkdir(parents=True,exist_ok=True)
 for path in sorted(REPLAYS.glob('val_*.npz')):
  target=d/path.name
  if target.exists():continue
  tr=dict(np.load(path));env=ContactEnv(with_velocity=True);env.update_env({'shape':'L'});env.pair_contacts=0;env.pair_impulse=0.
  _,s=env.prepare(20261201+int(tr['episode']),tr['states'][0]);states=[s];contact=[];impulse=[];gaps=[env.gap()]
  for a in tr['actions']:
   _,s,c,i,g=env.measured_step(a);states.append(s);contact.append(c);impulse.append(i);gaps.append(g)
  env.close();np.savez_compressed(target,episode=tr['episode'],start=tr['start'],states=np.asarray(states),actions=tr['actions'],contact=np.asarray(contact),impulse=np.asarray(impulse),gaps=np.asarray(gaps))
 save(d/'protocol.json',dict(source={p.name:sha256(p) for p in REPLAYS.glob('val_*.npz')},shape='real L',seed='20261201+episode',initial='stored T first state supplied to L reset; new physical replay',warning='L trajectories and labels differ from T. No same-state T/L invariance claim. This is a diagnostic replay bank, not the50 deployment goal tasks.'))
 return d

def images(trace,condition):
 env=ContactEnv(with_velocity=True);env.update_env({'shape':'L' if condition=='L' else 'T','color':'Red' if condition=='redBlock' else '#778899'});env.pair_contacts=0;env.pair_impulse=0.
 sampled=trace['states'][::5];env.prepare(1,sampled[0]);rgb=np.stack([render_exact_pose(env,s) for s in sampled]);env.close()
 if condition.startswith('snp'):rgb=corrupt_frames(rgb,condition,seed=(20261126+int(trace['episode'])*100003)%(2**32))
 return rgb

@torch.no_grad()
def encode(model,transform,trace,condition,device):
 rgb=images(trace,condition);frames=transform(torch.tensor(rgb).permute(0,3,1,2).float()/255);state=torch.as_tensor(trace['states'][::5],dtype=torch.float32)
 proprio=(torch.cat([state[:,:2],state[:,5:7]],-1)-PROPRIO_MEAN)/PROPRIO_STD
 actions=((torch.as_tensor(trace['actions'],dtype=torch.float32)-ACTION_MEAN)/ACTION_STD).reshape(1,-1,10)
 obs=dict(visual=frames[None],proprio=proprio[None]);padded=torch.cat([actions,torch.zeros_like(actions[:,:1])],1)
 z=model.encode({k:v.to(device) for k,v in obs.items()},padded.to(device)).detach();contact=trace['contact'].reshape(-1,5).any(1)
 return dict(z=z,features=model.visual_only(z)[0].mean(1).cpu(),state=state,actions=actions,contact=contact,phase=phases(contact))

def figures(name,train,val,bases,result,dest):
 fig,axes=plt.subplots(2,5,figsize=(19,8),layout='constrained');curves=result['colors'];scores={};titles={}
 for row,(key,basis,mean) in enumerate([('z',bases['state_pca_basis'],bases['state_mean']),('observed_delta',bases['observed_transition_pca_basis'],train['observed_delta'].mean(0))]):
  singular=np.linalg.svd(train[key]-train[key].mean(0),compute_uv=False);power=singular**2;total=power.sum();fraction2=0 if total<=1e-20 else power[:2].sum()/total;fraction3=0 if total<=1e-20 else power[:3].sum()/total
  projected={c:(v[key]-mean)@basis[:,:3] for c,v in val.items()};scores[key]=projected
  allpoints=np.concatenate(list(projected.values()));lo=allpoints.min(0);hi=allpoints.max(0);pad=np.maximum((hi-lo)*.05,1e-7)
  titles[key]=float(fraction3)
  for col,c in enumerate(CONDITIONS):
   ax=axes[row,col];v=projected[c];angle=np.rad2deg(val[c]['physical_state'][:,2])%360
   ax.scatter(v[:,0],v[:,1],c=angle,cmap='hsv',vmin=0,vmax=360,s=9,alpha=.7);ax.set_xlim(lo[0]-pad[0],hi[0]+pad[0]);ax.set_ylim(lo[1]-pad[1],hi[1]+pad[1]);ax.set_aspect('equal',adjustable='box');ax.set_title(f'{c} / {key}\nPC1+2 {fraction2:.1%} train variance');ax.set_xlabel('PC1');ax.set_ylabel('PC2')
 fig.suptitle(f'{name}: train/default PCA; held-out data colored by block angle (0–360deg). L has different physics.',fontsize=13)
 for ext in ['png','pdf']:fig.savefig(dest/f'pca_conditions.{ext}',dpi=150)
 plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
 for c,data in curves.items():
  x=[r['k'] for r in data['curves']];axes[0].plot(x,[r['R_observed'] for r in data['curves']],label=c);axes[1].plot(x,[r['predicted_delta_readout']['block_displacement_rmse_px'] for r in data['curves']],label=c);axes[2].plot(x,[r['predicted_action_readout']['r2'] for r in data['curves']],label=c)
 for ax,title in zip(axes,['Raw observed transition energy in state PCs','Predicted block movement RMSE(px)','Predicted action readout R²']):ax.set_xscale('log',base=2);ax.set_title(title);ax.set_xlabel('k');ax.legend(fontsize=8)
 fig.savefig(dest/'topk_probes.png',dpi=150);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
 for ax,key in zip(axes,['state','observed_transition','predicted_transition']):
  for c,v in curves.items():
   singular=np.array(v['ranks'][key]['centered']['singular_values']);power=singular**2;total=power.sum()
   if total>1e-20:ax.semilogy(np.arange(1,len(power)+1),np.maximum(power/total,1e-18),label=c)
  ax.set_title(key+' centered spectrum');ax.set_xlabel('PC');ax.set_ylabel('Fraction of variance');ax.legend(fontsize=8)
 fig.savefig(dest/'spectra.png',dpi=150);plt.close(fig)
 # Optional3D offline HTML, static figures remain available if dependency absent.
 sys.path.insert(0,'/tmp/adajepa-pca3d-deps')
 import plotly.graph_objects as go
 from plotly.subplots import make_subplots
 from plotly.offline import get_plotlyjs
 lib=DEST/'plotly.min.js'
 if not lib.exists():lib.write_text(get_plotlyjs())
 fig=make_subplots(rows=2,cols=5,specs=[[{'type':'scene'}]*5]*2,subplot_titles=[f'{c}: {k}' for k in ['state','observed transition'] for c in CONDITIONS])
 for row,key in enumerate(['z','observed_delta'],1):
  points=np.concatenate(list(scores[key].values()));lo=points.min(0);hi=points.max(0);pad=np.maximum((hi-lo)*.05,1e-7)
  for col,c in enumerate(CONDITIONS,1):
   s=scores[key][c];angle=np.rad2deg(val[c]['physical_state'][:,2])%360
   fig.add_trace(go.Scatter3d(x=s[:,0],y=s[:,1],z=s[:,2],mode='markers',marker=dict(size=2,color=angle,colorscale='HSV',cmin=0,cmax=360,showscale=col==5),name=c,showlegend=False),row=row,col=col)
   num=(row-1)*5+col;scene='scene'+(str(num) if num>1 else '')
   fig.update_layout(**{scene:dict(aspectmode='data',xaxis=dict(title='PC1',range=[lo[0]-pad[0],hi[0]+pad[0]]),yaxis=dict(title='PC2',range=[lo[1]-pad[1],hi[1]+pad[1]]),zaxis=dict(title='PC3',range=[lo[2]-pad[2],hi[2]+pad[2]]))})
 fig.update_layout(height=900,width=1900,title=f'{name}: shared train/default axes across conditions; state PC1–3 {titles["z"]:.1%}, delta PC1–3 {titles["observed_delta"]:.1%}. Color=block angle; L is a different physical replay.')
 fig.write_html(dest/'pca_conditions_3d.html',include_plotlyjs='../plotly.min.js')

def extended_metrics(train,val,ldir):
 def push(data,folder,split):
  bank={int(np.load(p)['episode']):np.load(p)['states'] for p in folder.glob(split+'_*.npz')}
  return np.array([bank[int(e)][(int(t)+1)*5,:2]-bank[int(e)][int(t)*5,:2] for e,t in zip(data['episode'],data['transition'])])
 train_push=push(train,REPLAYS,'train');fit=fit_ridge(train['observed_delta'],train_push);records={}
 def cosine(x,y):
  norm=np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1);ok=norm>1e-10
  return dict(mean=None if not ok.any() else float(((x*y).sum(1)[ok]/norm[ok]).mean()),valid=int(ok.sum()),total=len(ok))
 for c,v in val.items():
  truth=push(v,ldir if c=='L' else REPLAYS,'val');pred=predict_ridge(v['predicted_delta'],fit);obs=predict_ridge(v['observed_delta'],fit)
  row=dict(pusher_predicted_rmse=float(np.sqrt(np.square(pred-truth).sum(1).mean())),pusher_observed_rmse=float(np.sqrt(np.square(obs-truth).sum(1).mean())),latent_error_over_persistence=None)
  energy=float(np.square(v['observed_delta']).sum());row['latent_error_over_persistence']=None if energy<=1e-20 else float(np.square(v['predicted_delta']-v['observed_delta']).sum()/energy)
  if c!='L':
   row['paired_state_cosine']=cosine(val['default']['z'],v['z']);row['paired_observed_transition_cosine']=cosine(val['default']['observed_delta'],v['observed_delta']);row['paired_predicted_transition_cosine']=cosine(val['default']['predicted_delta'],v['predicted_delta'])
  records[c]=row
 # Descriptive cross-condition PCA alignment on validation only. These bases
 # never replace the clean-train axes used by any probe or energy curve.
 for key in ['z','observed_delta','predicted_delta']:
  decomposed={}
  for c,v in val.items():
   _,s,vt=np.linalg.svd((v[key]-v[key].mean(0)).astype(np.float64),full_matrices=False)
   rank=int(np.sum(s>max(1e-10,float(s[0])*1e-6)))
   decomposed[c]=(vt.T,rank)
  base,rank0=decomposed['default']
  for c in ['redBlock','snp1','snp5']:
   other,rank1=decomposed[c];angles=[]
   for k in [1,4,8,16,32,64,128]:
    if k>min(rank0,rank1):continue
    cos=np.clip(np.linalg.svd(base[:,:k].T@other[:,:k],compute_uv=False),0,1)
    angles.append(dict(k=k,principal_angles_deg=np.rad2deg(np.arccos(cos)).tolist(),mean_squared_cosine=float(np.square(cos).mean())))
   records[c].setdefault('descriptive_validation_subspace_alignment',{})[key]=dict(default_numerical_rank=rank0,condition_numerical_rank=rank1,curves=angles)
 return records

def report():
 lines=['# All16 appearance/noise/shape representation analysis','','Frozen epoch5; corrected pose-rendering with shape reindexing, no simulation tick during rendering. Fits use default T train only. SNP uses same corruption implementation as deployment, fixed per-episode diagnostic seeds. This is a diagnostic replay protocol, not closed-loop planning. L has different physical labels; never interpret its displacement as a pure appearance shift.','', '| Model | Condition | State erank | Observed erank | Predicted erank | Block RMSE(px) | Rotation MAE(deg) |','|---|---|---:|---:|---:|---:|---:|'];complete=[]
 for name in ORDER:
  p=DEST/name/'results.json'
  if not p.exists():continue
  a=json.loads(p.read_text())['analysis'];complete.append(name)
  for c,v in a['colors'].items():
   rk=v['ranks'];last=v['curves'][-1]['predicted_delta_readout'];values=[name,c]+[f"{rk[k]['centered']['erank_covariance']:.2f}" for k in ['state','observed_transition','predicted_transition']]+[f"{last['block_displacement_rmse_px']:.2f}",f"{last['block_rotation_mae_deg']:.2f}"];lines.append('| '+' | '.join(values)+' |')
 lines+=['','Completed models: '+', '.join(complete),'Pending: '+', '.join(m for m in ORDER if m not in complete),'','Rank must be read with absolute variance/energy: collapsed models can have meaningless finite entropy rank. Nearby windows are correlated; no frame-wise significance claim. Noise can increase rank through nuisance variance. PCA2D/3D does not establish information preservation.','']
 DEST.mkdir(parents=True,exist_ok=True);(DEST/'report.md').write_text('\n'.join(lines))

def main():
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');a=p.parse_args();DEST.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
 with (DEST/'.worker.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);original.encode_trace=encode;ldir=make_l_replays()
  # Check actual image content before any model inference.
  tr=dict(np.load(sorted(REPLAYS.glob('val_*.npz'))[0]));clean=images(tr,'default');red=images(tr,'redBlock');noisy=images(tr,'snp5');assert not np.array_equal(clean,red);assert not np.array_equal(clean,noisy);assert np.array_equal(noisy,images(tr,'snp5'))
  save(DEST/'protocol.json',dict(version='all16-robustness-analysis-v1',conditions=CONDITIONS,models=ORDER,seed=20261126,pca_and_probe_fit='864 train/default-T windows;48 trajectories',validation='270 windows per condition;15 trajectories',L='actual L replay; different physics and labels',adaptive=False,renderer='direct pose assignment+reindex; no physics tick',source_hash=sha256(Path(__file__)),replay_hash={p.name:sha256(p) for p in REPLAYS.glob('*.npz')}))
  for name in (['C7'] if a.smoke else ORDER):
   dest=DEST/(name+'_smoke' if a.smoke else name);dest.mkdir(exist_ok=True)
   if (dest/'complete.json').exists():continue
   save(DEST/'status.json',dict(state='running',model=name,smoke=a.smoke,updated_unix=time.time()));print('Starting',name,flush=True)
   cp=OUT/name/'checkpoints/model_5.pth';selection=json.loads((OUT/name/'selection.json').read_text());assert sha256(cp)==selection['checkpoint_metrics']['5']['sha256']
   cfg=OmegaConf.load(OUT/name/'hydra.yaml');model=load_model(cp,cfg,int(cfg.num_action_repeat),torch.device('cpu'));model.eval();transform=hydra.utils.instantiate(cfg.env.dataset.transform)
   cached=OUT/'transition_geometry_followup/20261201_v2/exact_pose_probes_v4'/name
   f=dict(np.load(cached/'features.npz')) if (cached/'features.npz').exists() else None
   if f is not None:
    meta=json.loads((cached/'features_identity.json').read_text());assert meta['checkpoint_sha256']==sha256(cp);assert meta['renderer']=='exact-pose-probe-v4'
    train={k[6:]:v for k,v in f.items() if k.startswith('train_')}
   else:train=original.extract(model,transform,sorted(REPLAYS.glob('train_*.npz')),'default','cpu')
   val={}
   for c in CONDITIONS:
    paths=sorted((ldir if c=='L' else REPLAYS).glob('val_*.npz'))
    if a.smoke:paths=paths[:1]
    if f is not None and c in ['default','redBlock'] and not a.smoke:val[c]={k[len(c)+1:]:v for k,v in f.items() if k.startswith(c+'_')}
    else:val[c]=original.extract(model,transform,paths,c,'cpu')
    for v in val[c].values():
     if np.issubdtype(v.dtype,np.number):assert np.isfinite(v).all()
   for c in ['redBlock','snp1','snp5']:
    for k in ['episode','transition','physical_delta','physical_state','actions','contact']:assert np.array_equal(val['default'][k],val[c][k])
   np.savez_compressed(dest/'features.npz',**{'train_'+k:v for k,v in train.items()},**{c+'_'+k:v for c,x in val.items() for k,v in x.items()})
   analysis,bases=analyse(train,val);save(dest/'extended_metrics.json',extended_metrics(train,val,ldir));np.savez_compressed(dest/'pca.npz',**bases)
   save(dest/'results.json',dict(id=name,checkpoint_sha256=sha256(cp),original_gate_passed=selection['selected_epoch']==5,analysis=analysis,smoke=a.smoke));figures(name,train,val,bases,analysis,dest)
   save(dest/'complete.json',dict(checkpoint_sha256=sha256(cp),conditions=CONDITIONS,smoke=a.smoke,updated_unix=time.time()));del model;report()
   if a.smoke:save(DEST/'smoke_result.json',dict(state='complete',model=name,conditions=CONDITIONS,windows_per_condition=18));return
  save(DEST/'status.json',dict(state='complete',models=ORDER,updated_unix=time.time()))
if __name__=='__main__':
 try:main()
 except Exception as e:
  if not isinstance(e,BlockingIOError):save(DEST/'status.json',dict(state='failed',error=repr(e)))
  raise
