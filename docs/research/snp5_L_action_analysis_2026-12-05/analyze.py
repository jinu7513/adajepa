"""SNP5/L joint H1 response/readout/oracle/native decisions, from new CPU caches."""
from pathlib import Path
import csv,json,hashlib,importlib.util
import numpy as np
import torch
R=Path(__file__).resolve().parent
PRIVATE=Path('/home/jinwoo/adajepa-visual-robustness/reports/snp5_L_action_20261205')
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
F=module('factorial_old',R.parent/'anchor_response_factorial_2026-12-04/build.py');P=F.previous
MODELS=['D7','S7','C7'];CONDS=['snp5','L'];REGIMES=['default256','mixed256']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,rows):
 with (R/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def fidelity(y,p):
 ny=np.linalg.norm(y,axis=1);np_=np.linalg.norm(p,axis=1);ok=(ny>1e-10)&(np_>1e-10);ey=np.mean(np.sum(y*y,1));ep=np.mean(np.sum(p*p,1));assert ey>1e-12
 return dict(cosine=float(np.mean(np.sum(y[ok]*p[ok],1)/ny[ok]/np_[ok])) if ok.any() else None,actual_rms=float(np.sqrt(ey)),predicted_rms=float(np.sqrt(ep)),amplitude_ratio=float(np.sqrt(ep/ey)),response_nse=float(np.mean(np.sum((p-y)**2,1))/ey),valid_cosines=int(ok.sum()))
def main():
 torch.set_num_threads(2);assert (PRIVATE/'COMPLETE.json').exists()
 sources=json.loads((R.parent/'color_wasserstein_2026-12-02/manifest.json').read_text())['sources'];oldmanifest=json.loads((R.parent/'physical_action_response_2026-12-04/manifest.json').read_text())
 states=torch.load(P.STATE,map_location='cpu',weights_only=False).numpy();assert sha(P.STATE)==oldmanifest['source_hashes'][str(P.STATE)]
 hashes={str(P.STATE):sha(P.STATE)};banks={};audit=[]
 for c in CONDS:
  for s in range(15):
   path=PRIVATE/'bank'/c/f'start_{s:03d}.npz';meta=json.loads(path.with_suffix('.json').read_text());assert sha(path)==meta['sha256'];hashes[str(path)]=meta['sha256']
   with np.load(path) as z:b={k:z[k].copy() for k in ['end','goal_state','contact','previous_contact','start','full_start','actions','history_actions','history_states']}
   with np.load(meta['source_T_bank']) as z:
    for k in ['actions','history_actions']:assert np.array_equal(b[k],z[k])
    if c=='snp5':
     for k in ['end','goal_state','start','full_start','history_states','contact']:assert np.array_equal(b[k],z[k])
    same_history=np.array_equal(b['history_states'],z['history_states'])
   b['precontact']=bool(b['previous_contact'][0]);b['pair_contact']=b['contact'][1:].any(1)|b['contact'][0].any();banks[c,s]=b
   end=b['end'];g=b['goal_state'];reachable=bool(np.any((np.sum((end[:,:4]-g[:4])**2,1)<400)&(abs(P.wrap(end[:,4]-g[4]))<np.pi/9)))
   audit.append(dict(condition=c,start=s,episode=meta['episode'],precontact=b['precontact'],reachable=reachable,contact_candidates=int(b['contact'].any(1).sum()),no_contact_pairs=int((~b['pair_contact']).sum()),T_history_same=bool(same_history),T_actions_same=True))
 assign=np.arange(256)%3;np.random.default_rng(20261252).shuffle(assign)
 perm_rng=np.random.default_rng(20261204);permutations=[np.argsort(perm_rng.random((999,32)),axis=1) for _ in range(15)];nulls={}
 action=[];physical=[];ranks=[];native=[];pairs=[];negative=[];check={'decomposition_count':0,'D_max_regret':0.}
 for m in MODELS:
  src=sources[m];assert sha(src['path'])==src['sha256'];hashes[src['path']]=src['sha256']
  with np.load(src['path']) as z:
   ids=z['train_default_pairs'];raw=states[ids[:,0],ids[:,1]+10];assert np.allclose(raw[:,2:5],z['train_default_state']);xs=[z[f'train_{c}_z'].astype(float) for c in ['default','blue','green']]
  scale=max(float(np.sqrt(np.mean((xs[0]-xs[0].mean(0))**2))),1e-6)
  fits={reg:P.ridge(xs[0] if reg=='default256' else np.stack(xs,1)[np.arange(256),assign],P.labels(raw),scale) for reg in REGIMES}
  for c in CONDS:
   for s in range(15):
    b=banks[c,s];path=PRIVATE/'cache'/f'{m}_h1_start_{s:03d}_{c}.npz';meta=json.loads(path.with_suffix('.json').read_text());assert sha(path)==meta['sha256'];hashes[str(path)]=meta['sha256']
    assert meta['checkpoint_sha256']==oldmanifest['checkpoints'][m]['sha256']
    assert meta['config_sha256']==oldmanifest['checkpoints'][m]['config_sha256']
    with np.load(path) as z:
     assert int(z['nv'])==384;y=z['y'][:,:384]*np.sqrt(384);p=z['p'][:,:384]*np.sqrt(384)
     vis=np.sum((z['p'][:,:384]-z['g'][:,:384])**2,1);prop=np.sum((z['p'][:,384:]-z['g'][:,384:])**2,1);assert np.allclose(vis+prop,z['native_P'],rtol=1e-10,atol=1e-10)
    for method,yy,pp in [('reference0',y[1:]-y[0],p[1:]-p[0]),('candidate_centered',y-y.mean(0),p-p.mean(0))]:action.append(dict(model=m,condition=c,start=s,method=method,**fidelity(yy,pp)))
    yc=y-y.mean(0);pc=p-p.mean(0);ey=np.mean(np.sum(yc*yc,1));ep=np.mean(np.sum(pc*pc,1));gram=pc@yc.T
    nulls.setdefault((m,c),[]).append((ey+ep-2*gram[permutations[s],np.arange(32)].mean(1))/ey)
    x=b['end'][:,:5].astype(float);g=b['goal_state'][:5];tc=F.cost(x,g);truth=P.labels(x);tr=truth[1:]-truth[0];ta=P.wrap(x[1:,4]-x[0,4])
    for obj,t in tc.items():
     for method,score in [('native_visual',vis),('native_proprio',prop),('native_full',vis+prop)]:native.append(dict(model=m,condition=c,start=s,objective=obj,method=method,top1=F.regret(score,t,1),top5=F.regret(score,t,5)))
    for reg,decode in fits.items():
     da=decode(y);dp=decode(p);ar=da[1:]-da[0];pr=dp[1:]-dp[0];ap=F.pose(da);pp=F.pose(dp);aa=P.wrap(ap[1:,4]-ap[0,4]);pa=P.wrap(pp[1:,4]-pp[0,4])
     for stratum,mask in [('all',np.ones(31,bool)),('pair_future_contact',b['pair_contact']),('pair_no_future_contact',~b['pair_contact'])]:
      if not mask.any():continue
      base=dict(model=m,condition=c,readout=reg,start=s,precontact=b['precontact'],stratum=stratum,n=int(mask.sum()))
      for target,sl in [('agent_xy',slice(0,2)),('block_xy',slice(2,4)),('block_sincos',slice(4,6))]:physical.append(dict(**base,target=target,**P.decompose(tr[mask,sl],ar[mask,sl],pr[mask,sl])));check['decomposition_count']+=1
      ae=P.wrap(aa[mask]-ta[mask]);pe=P.wrap(pa[mask]-ta[mask]);ee=P.wrap(pa[mask]-aa[mask]);unit=(180/np.pi)**2
      physical.append(dict(**base,target='block_angle_deg',true_energy=float(np.mean(ta[mask]**2)*unit),readout_mse=float(np.mean(ae*ae)*unit),predictor_increment_mse=float(np.mean(ee*ee)*unit),cross_term='',total_mse=float(np.mean(pe*pe)*unit)))
     hs=F.hybrids(x,pp);cs={cell:F.cost(v,g) for cell,v in hs.items()}
     ac=F.cost(ap,g)
     for obj,t in tc.items():
      base=dict(model=m,condition=c,readout=reg,start=s,objective=obj,precontact=b['precontact'])
      for cell in 'ABCD':
       score=cs[cell][obj];r1=F.regret(score,t,1);r5=F.regret(score,t,5)
       if cell=='D':check['D_max_regret']=max(check['D_max_regret'],abs(r1),abs(r5));assert abs(r1)<1e-8 and abs(r5)<1e-8
       ranks.append(dict(**base,cell=cell,top1=r1,top5=r5))
      ranks.append(dict(**base,cell='actual_latent_readout',top1=F.regret(ac[obj],t,1),top5=F.regret(ac[obj],t,5)))
      pairs.append(dict(**base,**F.pairwise_parts({k:cs[k][obj] for k in 'ABCD'},t)))
     nc=np.r_[False,~b['pair_contact']]
     if nc.any():
      assert np.allclose(x[nc,2:4],x[0,2:4],atol=1e-6,rtol=0);neutral=pp.copy();neutral[nc,2:4]=pp[0,2:4];zc=F.cost(neutral,g);false=pp[nc,2:4]-pp[0,2:4];toward=g[2:4]-x[0,2:4];norm=np.linalg.norm(toward)
      for obj in ['block_xy','block_pose','combined']:
       t=tc[obj];negative.append(dict(model=m,condition=c,readout=reg,start=s,objective=obj,n=int(nc.sum()),false_block_rms=float(np.sqrt(np.mean(np.sum(false*false,1)))),fraction_toward_goal=float(np.mean(false@toward>0)) if norm>1e-10 else '',top5_A=F.regret(cs['A'][obj],t,5),top5_neutral=F.regret(zc[obj],t,5)))
 write('action_response_per_start.csv',action);write('physical_response_per_start.csv',physical);write('factorial_per_start.csv',ranks);write('native_ranking_per_start.csv',native);write('pairwise_cost_decomposition.csv',pairs);write('no_contact_per_start.csv',negative);write('bank_audit.csv',audit)
 boot=np.random.default_rng(20261207).integers(0,15,(10000,15));rng=np.random.default_rng(20261210)
 def est(v,root=False):
  v=np.asarray(v,float);f=np.sqrt if root else lambda x:x
  if len(v)==1:return dict(mean=float(f(v.mean())),ci_low=None,ci_high=None)
  ix=boot if len(v)==15 else rng.integers(0,len(v),(10000,len(v)));lo,hi=np.quantile(f(v[ix].mean(1)),[.025,.975]);return dict(mean=float(f(v.mean())),ci_low=float(lo),ci_high=float(hi))
 action_summary=[];phys_summary=[];rank_summary=[];contrasts=[];native_summary=[]
 for m in MODELS:
  for c in CONDS:
   for method in ['reference0','candidate_centered']:
    sub=[x for x in action if x['model']==m and x['condition']==c and x['method']==method]
    for key in ['cosine','actual_rms','predicted_rms','amplitude_ratio','response_nse']:action_summary.append(dict(model=m,condition=c,method=method,metric=key,**est([x[key] for x in sub])))
   for obj in ['agent','block_xy','block_pose','combined']:
    for method in ['native_visual','native_proprio','native_full']:
     rr=[x for x in native if x['model']==m and x['condition']==c and x['objective']==obj and x['method']==method];native_summary.append(dict(model=m,condition=c,objective=obj,method=method,**est([x['top5'] for x in rr])))
   for reg in REGIMES:
    for group in ['all','precontact','pre_noncontact','pair_future_contact','pair_no_future_contact']:
     rr=[x for x in physical if x['model']==m and x['condition']==c and x['readout']==reg and x['stratum']==(group if group.startswith('pair_') else 'all') and (group not in ['precontact','pre_noncontact'] or x['precontact']==(group=='precontact'))]
     for target in ['agent_xy','block_xy','block_sincos','block_angle_deg']:
      ss=[x for x in rr if x['target']==target]
      if not ss:continue
      base=dict(model=m,condition=c,readout=reg,group=group,target=target,starts=len(ss),pairs=sum(x['n'] for x in ss))
      for key in ['true_energy','readout_mse','predictor_increment_mse','total_mse']:phys_summary.append(dict(**base,metric=key.replace('true_energy','true_rms').replace('_mse','_rmse'),**est([x[key] for x in ss],True)))
    for obj in ['agent','block_xy','block_pose','combined']:
     for metric in ['top1','top5']:
      vals={}
      for cell in ['A','B','C','D','actual_latent_readout']:
       ss=[x for x in ranks if x['model']==m and x['condition']==c and x['readout']==reg and x['objective']==obj and x['cell']==cell];assert [x['start'] for x in ss]==list(range(15));vals[cell]=np.array([x[metric] for x in ss]);rank_summary.append(dict(model=m,condition=c,readout=reg,objective=obj,metric=metric,cell=cell,**est(vals[cell])))
      for label,v in [('anchor_gain_A_B',vals['A']-vals['B']),('response_gain_A_C',vals['A']-vals['C']),('interaction_A_B_C_D',vals['A']-vals['B']-vals['C']+vals['D'])]:contrasts.append(dict(model=m,condition=c,readout=reg,objective=obj,metric=metric,contrast=label,**est(v)))
 shuffle=[]
 for (m,c),draws in nulls.items():
  rr=[x for x in action if x['model']==m and x['condition']==c and x['method']=='candidate_centered'];obs=np.mean([x['response_nse'] for x in rr]);nd=np.mean(draws,axis=0)
  shuffle.append(dict(model=m,condition=c,paired_centered_nse=float(obs),expected_shuffled_nse=float(np.mean([1+x['amplitude_ratio']**2 for x in rr])),sampled_shuffled_nse=float(nd.mean()),monte_carlo_lower_tail=float((1+np.sum(nd<=obs))/1000),draws=999))
 write('action_shuffle.csv',shuffle)
 write('action_response_summary.csv',action_summary);write('physical_response_summary.csv',phys_summary);write('factorial_summary.csv',rank_summary);write('paired_contrasts.csv',contrasts);write('native_ranking_summary.csv',native_summary)
 # Public metadata only: no weights, pixels or private latent arrays.
 live_snapshot=json.loads((PRIVATE/'live_sources_during_run.json').read_text())
 for path,digest in live_snapshot['hashes'].items():assert sha(path)==digest
 extraction={m:json.loads((PRIVATE/f'extraction_{m}.json').read_text()) for m in MODELS}
 save=dict(live_sources_snapshot=live_snapshot,source_hashes=hashes,checkpoint_and_precision=extraction,checks=check,bootstrap_seed=20261207,conditions=CONDS,models=MODELS,horizon=1,candidates=32,starts=15,readouts='same default256/mixed256; TRAIN only; fixed alpha1',noise='snp5 common random masks across candidate futures; identical history per start; one realization',L='real L physics, exact prefix replay; new shape-specific history and15control goal; actions/sourceepisodes matched to T',script_sha256=sha(__file__),extract_sha256=sha(R/'extract.py'),previous_factorial_code_sha256=sha(R.parent/'anchor_response_factorial_2026-12-04/build.py'),previous_readout_code_sha256=sha(R.parent/'physical_action_response_2026-12-04/build.py'),private_completion=json.loads((PRIVATE/'COMPLETE.json').read_text()))
 (R/'manifest.json').write_text(json.dumps(save,indent=2)+'\n');print(json.dumps(check))
if __name__=='__main__':main()
