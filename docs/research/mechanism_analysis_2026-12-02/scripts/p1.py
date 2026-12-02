"""Extend audited counterfactual bank with native endpoint costs and oracle repair."""
import os,json,time,gc,sys,csv,hashlib,platform,subprocess
from pathlib import Path
import numpy as np,torch,hydra
from scipy.stats import spearmanr,kendalltau
from omegaconf import OmegaConf
from scripts.factorial16 import OUT,sha256
from scripts.transition_geometry.counterfactual import tensor_obs,validate_bank_arrays
from planning.objectives import create_objective_fn
from env.pusht.pusht_wrapper import PushTWrapper
from datasets.pusht_dset import ACTION_MEAN,ACTION_STD
from plan import load_model
ROOT=Path(__file__).resolve().parent;MODELS=['S0','C0','C5','C6','C7','D7','S7'];DEVICE='cuda:2';torch.set_num_threads(2)
def save(p,x):
 p=Path(p);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False));q.replace(p)
def csvwrite(p,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with open(p,'w') as f:w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def wrap(x):return (x+np.pi)%(2*np.pi)-np.pi
def weighted(d):
 v=d['visual'].detach().cpu().numpy().reshape(len(d['visual']),-1).astype(float);p=d['proprio'].detach().cpu().numpy().reshape(len(d['proprio']),-1).astype(float)
 return np.c_[v/np.sqrt(v.shape[1]),p/np.sqrt(p.shape[1])],v.shape[1]
def native_cost(x,g,nv):
 def dic(a):return {'visual':torch.as_tensor(a[:,:nv]*np.sqrt(nv))[:,None,:],'proprio':torch.as_tensor(a[:,nv:]*np.sqrt(a.shape[1]-nv))[:,None,:]}
 return create_objective_fn(1,2,'staged')(dic(x),dic(g),step=0).numpy()
def repairs(p,y):
 pc=p.mean(0);yc=y.mean(0);return {'P':p,'C':p-(pc-yc),'R':pc+(y-yc),'E':y}
def errors(p,y):
 u=y-y.mean(0);v=p-p.mean(0);den=float(np.mean(np.sum(u*u,1)));total=float(np.mean(np.sum((p-y)**2,1)));center=float(np.sum((p.mean(0)-y.mean(0))**2));response=float(np.mean(np.sum((v-u)**2,1)));assert np.isclose(total,center+response,rtol=1e-7,atol=1e-9)
 norm=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1);valid=norm>1e-10
 return dict(total_error=total,center_error=center,response_error=response,center_fraction=None if total<=1e-20 else center/total,response_fidelity=None if den<=1e-20 else response/den,observed_response_energy=den,predicted_response_energy=float(np.mean(np.sum(v*v,1))),amplitude_ratio=None if den<=1e-20 else float(np.sqrt(np.mean(np.sum(v*v,1))/den)),response_cosine=None if not valid.any() else float(np.mean(np.sum(u*v,1)[valid]/norm[valid])),valid_cosines=int(valid.sum()))
def rank_metrics(cost,t,success,dist):
 order=np.argsort(cost,kind='stable');oracle=np.argsort(t,kind='stable');i,j=np.triu_indices(len(t),1);true=t[i]-t[j];pred=cost[i]-cost[j];ok=abs(true)>1e-10;defined=np.ptp(cost)>1e-12 and np.ptp(t)>1e-12
 r=dict(candidates=len(t),spearman=float(spearmanr(cost,t).statistic) if defined else None,kendall=float(kendalltau(cost,t).statistic) if defined else None,regret=float(t[order[0]]-t.min()),selected_physical_cost=float(t[order[0]]),selected_state_dist=float(dist[order[0]]),selected_success=bool(success[order[0]]),oracle_success=bool(success.any()),oracle_physical_cost=float(t.min()),physical_cost_range=float(np.ptp(t)),unique_physical_costs=len(np.unique(np.round(t,10))),pairwise_agreement=None if not ok.any() else float(np.mean(np.where(abs(pred[ok])<=1e-12,.5,(np.sign(pred[ok])==np.sign(true[ok])).astype(float)))),non_tied_physical_pairs=int(ok.sum()),chosen_index=int(order[0]))
 ties=np.isclose(cost,cost.min(),atol=1e-12,rtol=0);r.update(minimum_cost_ties=int(ties.sum()),tie_uniform_expected_regret=float(t[ties].mean()-t.min()),tie_uniform_expected_success=float(success[ties].mean()))
 for k in [5,10]:
  kk=min(k,len(t));r.update({f'top{k}_mean_cost':float(t[order[:kk]].mean()),f'top{k}_regret':float(t[order[:kk]].mean()-t[oracle[:kk]].mean()),f'top{k}_success_fraction':float(success[order[:kk]].mean()),f'top{k}_overlap':len(set(order[:kk])&set(oracle[:kk]))/kk})
 return r
@torch.no_grad()
def infer(model,cfg,b,color):
 n=len(b['actions']);ci=['default','redBlock'].index(color);transform=hydra.utils.instantiate(cfg.env.dataset.transform)
 def obs(im,s):return {k:v.to(DEVICE) for k,v in tensor_obs(im,s,transform).items()}
 history=obs(b['history'][:,:,ci],b['history_states']);future=obs(b['future'][:,ci,None],b['end'][:,None]);goal=obs(np.broadcast_to(b['goal_image'][ci],(n,1,*b['goal_image'][ci].shape)).copy(),np.broadcast_to(b['goal_state'],(n,1,7)).copy())
 raw=np.concatenate([np.broadcast_to(b['history_actions'],(n,2,10)),b['actions'].reshape(n,-1,10)],1);act=((torch.tensor(raw,device=DEVICE,dtype=torch.float32).reshape(n,-1,2)-ACTION_MEAN.to(DEVICE))/ACTION_STD.to(DEVICE)).reshape(n,-1,10)
 full,_=model.rollout(history,act);pd={k:v[:,-1:] for k,v in full.items()};yd=model.encode_obs(future);gd=model.encode_obs(goal);sd={k:v[:,-1:] for k,v in model.encode_obs(history).items()}
 p,nv=weighted(pd);y,_=weighted(yd);g,_=weighted(gd);source,_=weighted(sd)
 exact=create_objective_fn(1,2,'staged')(full,gd,step=0).cpu().numpy();assert np.allclose(native_cost(p,g,nv),exact,rtol=1e-5,atol=1e-5)
 zero=act.clone();zero[:,2:]=(-ACTION_MEAN/ACTION_STD).repeat(5).to(DEVICE);zf,_=model.rollout(history,zero);z,_=weighted({k:v[:,-1:] for k,v in zf.items()})
 return dict(p=p,y=y,g=g,source=source,no_action=z,nv=np.array(nv),native_P=exact)
def postprocess():
 ladder=[];oracle=[];decomp=[];cross=[];manifest=json.loads((ROOT/'analysis_manifest.json').read_text())
 for name in MODELS:
  for h in [1,3]:
   for path in sorted((OUT/f'transition_geometry_followup/20261201_v2/full_h{h}/bank').glob('start_*.npz')):
    bfile=np.load(path);b={k:bfile[k] for k in ['start','end','goal_state','contact','gap','previous_contact']};bfile.close();meta=json.loads(path.with_suffix('.json').read_text());pos=np.linalg.norm(b['end'][:,:4]-b['goal_state'][:4],axis=1);ang=abs(wrap(b['end'][:,4]-b['goal_state'][4]));t=(pos/20)**2+(ang/(np.pi/9))**2
    evals=[PushTWrapper.eval_state(None,b['goal_state'],s) for s in b['end']];success=np.array([e['success'] for e in evals]);dist=np.array([e['state_dist'] for e in evals]);assert np.array_equal(success,(pos<20)&(ang<np.pi/9));both={}
    for color in ['default','redBlock']:
     cache=ROOT/'cache'/f'{name}_h{h}_{path.stem}_{color}.npz'
     if not cache.exists():continue
     a=dict(np.load(cache));both[color]=a;nv=int(a['nv']);p=a['p'];y=a['y'];g=a['g'];rep=repairs(p,y);costs={k:native_cost(v,g,nv) for k,v in rep.items()};costs['copy']=native_cost(a['source'],g,nv);costs['no_action']=native_cost(a['no_action'],g,nv)
     base=dict(model=name,horizon=h,color=color,start=path.stem,episode=meta['episode'],start_phase='contact' if meta['previous_contact'] else 'near' if meta['actual_start_gap']<20 else 'free',contact_branches=int(b['contact'].any(1).sum()))
     for comp,sl in [('native_weighted',slice(None)),('visual',slice(0,nv)),('proprio',slice(nv,None))]:
      er=errors(p[:,sl],y[:,sl]);copy=float(np.mean(np.sum((a['source'][:,sl]-y[:,sl])**2,1)));tv=float(np.var(y[:,sl],axis=0).sum());decomp.append(base|dict(component=comp,**er,copy_error=copy,prediction_over_copy=None if copy<=1e-20 else er['total_error']/copy,target_variance=tv,prediction_over_target_variance=None if tv<=1e-20 else er['total_error']/tv))
     for pool,mask in [('all32',np.ones(len(t),bool)),('exclude_exact_goal',t>1e-10),('contact',b['contact'].any(1)),('no_contact',~b['contact'].any(1))]:
      if mask.sum()<2:continue
      for label,cost in costs.items():
       record=base|dict(pool=pool,method=label,**rank_metrics(cost[mask],t[mask],success[mask],dist[mask]));record['chosen_candidate_id']=int(np.where(mask)[0][record['chosen_index']]);record['P_E_spearman']=float(spearmanr(costs['P'][mask],costs['E'][mask]).statistic) if np.ptp(costs['P'][mask])>1e-12 and np.ptp(costs['E'][mask])>1e-12 else None
       (ladder if label in ['P','E','copy','no_action'] else oracle).append(record)
     np.savez_compressed(ROOT/'cache'/f'{name}_h{h}_{path.stem}_{color}_costs.npz',T=t,success=success,state_dist=dist,**costs)
    if len(both)==2:
     for kind in ['y','p']:
      x=both['default'][kind][:,:int(both['default']['nv'])];z=both['redBlock'][kind][:,:int(both['redBlock']['nv'])];x-=x.mean(0);z-=z.mean(0);den=.5*(np.sum(x*x)+np.sum(z*z));norm=np.linalg.norm(x,axis=1)*np.linalg.norm(z,axis=1);ok=norm>1e-10
      cross.append(dict(model=name,horizon=h,start=path.stem,kind=kind,color_response_fidelity=None if den<1e-20 else float(np.sum((x-z)**2)/den),paired_cosine=None if not ok.any() else float(np.mean(np.sum(x*z,1)[ok]/norm[ok])),valid=int(ok.sum())))
 csvwrite(ROOT/'P1_cost_ladder.csv',ladder);csvwrite(ROOT/'P1_oracle_repair.csv',oracle);csvwrite(ROOT/'P1_error_decomposition.csv',decomp);csvwrite(ROOT/'P2_cross_appearance_effect.csv',cross)
 save(ROOT/'p1_rows.json',{'ladder':ladder,'oracle':oracle,'decomposition':decomp,'cross_appearance':cross})
def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--postprocess',action='store_true');args=ap.parse_args()
 if args.postprocess:postprocess();return
 (ROOT/'cache').mkdir(exist_ok=True)
 manifest={'created':time.time(),'source_git':subprocess.check_output(['git','rev-parse','HEAD'],cwd='/home/jinwoo/adajepa-two-track').decode().strip(),'device':DEVICE,'torch':torch.__version__,'python':platform.python_version(),'models':MODELS,'training_seed':0,'bootstrap_seed':20261209,'samples':'15 independent starts x32 candidates x2 horizons x2colors','native_objective':{'alpha':1,'base':2,'mode':'staged','step':0},'physical_proxy':'Squared combined XY norm/20 plus squared wrapped block angle/(pi/9); derived, not native scalar cost; actual eval success and state_dist also reported','repairs':'NON-DEPLOYABLE true-mean/true-response repairs in native-cost weighted full visual+proprio endpoint space; action channels excluded','scripts':{},'checkpoints':{},'banks':{}}
 for f in ['models/visual_world_model.py','planning/objectives.py','planning/cem.py','env/pusht/pusht_wrapper.py','scripts/transition_geometry/counterfactual.py','scripts/transition_geometry/remeasure.py']:
  p=Path('/home/jinwoo/adajepa-two-track')/f;manifest['scripts'][str(p)]=sha256(p)
 manifest['scripts'][str(Path(__file__))]=sha256(Path(__file__))
 for name in (MODELS[:1] if args.smoke else MODELS):
  run=OUT/'same_window_controls'/name if name.startswith('S') else OUT/name;cp=run/'checkpoints/model_5.pth';cfg=OmegaConf.load(run/'hydra.yaml');expected=json.loads((run/'selection.json').read_text())['checkpoint_metrics']['5']['sha256'];assert sha256(cp)==expected
  manifest['checkpoints'][name]={'path':str(cp),'sha256':expected,'config_sha256':sha256(run/'hydra.yaml'),'config':OmegaConf.to_container(cfg,resolve=True)};model=None
  for h in ([1] if args.smoke else [1,3]):
   bankdir=OUT/f'transition_geometry_followup/20261201_v2/full_h{h}/bank';assert json.loads((bankdir/'contract.json').read_text())['version']=='live-shape-color-v2'
   paths=sorted(bankdir.glob('start_*.npz'))[:1 if args.smoke else 15]
   for path in paths:
    meta=json.loads(path.with_suffix('.json').read_text());digest=sha256(path);assert digest==meta['bank_sha256'];manifest['banks'][str(path)]=digest;b=None
    for c in ['default','redBlock']:
     cache=ROOT/'cache'/f'{name}_h{h}_{path.stem}_{c}.npz'
     if cache.exists():continue
     if model is None:model=load_model(cp,cfg,int(cfg.num_action_repeat),torch.device(DEVICE));model.eval()
     if b is None:b=dict(np.load(path));validate_bank_arrays(b,32,h)
     a=infer(model,cfg,b,c);assert all(np.isfinite(v).all() for v in a.values());np.savez_compressed(cache,**a)
   print(name,'H',h,'done',flush=True)
  del model;gc.collect();torch.cuda.empty_cache();save(ROOT/'analysis_manifest.json',manifest)
 if not args.smoke:postprocess()
 save(ROOT/('smoke_status.json' if args.smoke else 'P1_status.json'),{'state':'complete','smoke':args.smoke,'time':time.time()})
if __name__=='__main__':main()
