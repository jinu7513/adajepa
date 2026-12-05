"""Cached joint model oracle-anchor/response factorial; no new inference."""
from pathlib import Path
import sys,csv,json,hashlib
import numpy as np
import torch
R=Path(__file__).resolve().parent
import importlib.util
spec=importlib.util.spec_from_file_location('physical_previous',R.parent/'physical_action_response_2026-12-04/build.py')
previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
labels,ridge,wrap,regret=previous.labels,previous.ridge,previous.wrap,previous.regret
STATE,OLD,MODELS,COLORS,REGIMES=previous.STATE,previous.OLD,previous.MODELS,previous.COLORS,previous.REGIMES
BANKROOT=Path('/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16/transition_geometry_followup/20261201_v2')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,rows):
 with (R/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def pose(decoded):return np.c_[decoded[:,:4],np.arctan2(decoded[:,4],decoded[:,5])]
def cost(x,g):
 agent=np.sum((x[:,:2]-g[:2])**2,axis=1)/400
 block=np.sum((x[:,2:4]-g[2:4])**2,axis=1)/400
 bp=block+(wrap(x[:,4]-g[4])/(np.pi/9))**2
 return dict(agent=agent,block_xy=block,block_pose=bp,combined=agent+bp)
def hybrids(x,p):
 r=x-x[0];r[:,4]=wrap(r[:,4]);q=p-p[0];q[:,4]=wrap(q[:,4])
 out=dict(A=p.copy(),B=x[0]+q,C=p[0]+r,D=x.copy())
 for k in out:out[k][:,4]=wrap(out[k][:,4])
 return out

def elite(cost,k=1):
 tol=1e-10*max(1.,np.max(abs(cost)));thr=np.sort(cost)[k-1]
 below=cost<thr-tol;tie=abs(cost-thr)<=tol;w=below.astype(float);w[tie]=(k-below.sum())/tie.sum();assert np.isclose(w.sum(),k)
 return w/k

def pairwise_parts(scores,true):
 w=elite(scores['A']);v=elite(true)
 gap=lambda c:float(w@c-v@c)
 g={k:gap(s) for k,s in scores.items()}
 out=dict(true_gap=g['D'],predicted_gap=g['A'],anchor_contribution=g['C']-g['D'],response_contribution=g['B']-g['D'],interaction_contribution=g['A']-g['B']-g['C']+g['D'],anchor_repaired_gap=g['B'],response_repaired_gap=g['C'],selected_ties=int(np.count_nonzero(w)),oracle_ties=int(np.count_nonzero(v)))
 assert np.isclose(g['A']-g['D'],sum(out[k] for k in ['anchor_contribution','response_contribution','interaction_contribution']),rtol=1e-9,atol=1e-8)
 ii,jj=np.triu_indices(len(true),1);d=true[ii]-true[jj];p=scores['A'][ii]-scores['A'][jj];tol=1e-10*max(1.,np.max(abs(true)));valid=abs(d)>tol
 if valid.any():
  inv=d[valid]*p[valid]<0;ties=abs(p[valid])<=1e-10*max(1.,np.max(abs(scores['A'])));out.update(strict_pairs=int(valid.sum()),pairwise_disagreement=float(np.mean(np.where(ties,.5,inv))),strict_inversion_fraction=float(np.mean(inv&~ties)))
 else:out.update(strict_pairs=0,pairwise_disagreement='',strict_inversion_fraction='')
 return out

def main():
 torch.set_num_threads(2)
 oldmanifest=json.loads((R.parent/'subspace_geometry_followup_2026-12-02/subspace_manifest.json').read_text())
 prior=json.loads((R.parent/'physical_action_response_2026-12-04/manifest.json').read_text())
 sources=json.loads((R.parent/'color_wasserstein_2026-12-02/manifest.json').read_text())['sources']
 states=torch.load(STATE,map_location='cpu',weights_only=False).numpy();hashes={str(STATE):sha(STATE)};assert hashes[str(STATE)]==prior['source_hashes'][str(STATE)]
 banks={};audit=[]
 for h in [1,3]:
  for s in range(15):
   path=BANKROOT/f'full_h{h}/bank/start_{s:03d}.npz';digest=sha(path);assert digest==oldmanifest['hashes'][str(path)];hashes[str(path)]=digest
   with np.load(path) as z:b={k:z[k].copy() for k in ['end','goal_state','contact','previous_contact','actions','history_actions','history_states','start','full_start']}
   meta=json.loads(path.with_suffix('.json').read_text());assert meta['bank_sha256']==digest
   for k in ['start','full_start','history_states']:assert np.array_equal(b[k],np.broadcast_to(b[k][0],b[k].shape))
   if h==3:
    for k in ['start','full_start','history_states','history_actions','goal_state']:assert np.array_equal(b[k],banks[1,s][k])
    assert np.allclose(b['end'][0,:5],b['goal_state'][:5]);prefix=int(np.sum(np.all(b['actions'][:,:5]==banks[1,s]['actions'],axis=(1,2))))
   else:prefix=32
   banks[h,s]=b
   for pool,idx in [('all32',np.arange(32))]+([('goal_excluded31',np.arange(1,32))] if h==3 else []):
    e=b['end'][idx];g=b['goal_state'];reachable=bool(np.any((np.sum((e[:,:4]-g[:4])**2,1)<400)&(abs(wrap(e[:,4]-g[4]))<np.pi/9)))
    audit.append(dict(horizon=h,start=s,episode=meta['episode'],pool=pool,reachable=reachable,h1_action_prefix_matches=prefix,precontact=bool(b['previous_contact'][0])))
 assign=np.arange(256)%3;np.random.default_rng(20261252).shuffle(assign)
 rows=[];pairs=[];negative=[];anchor=[];checks={'H1_A_max_regret_difference':0.,'xy_pairwise_algebra_max_difference':0.,'oracle_D_max_regret':0.}
 priorrows=list(csv.DictReader((R.parent/'physical_action_response_2026-12-04/ranking_per_start.csv').open()))
 prioridx={(x['model'],x['color'],x['readout'],int(x['start']),x['objective']):x for x in priorrows if x['method']=='decoded_predicted'}
 for m in MODELS:
  src=sources[m];assert sha(src['path'])==src['sha256'];hashes[src['path']]=src['sha256']
  with np.load(src['path']) as z:
   ids=z['train_default_pairs'];raw=states[ids[:,0],ids[:,1]+10];assert np.allclose(raw[:,2:5],z['train_default_state'])
   xs=[z[f'train_{c}_z'].astype(float) for c in ['default','blue','green']]
  scale=max(float(np.sqrt(np.mean((xs[0]-xs[0].mean(0))**2))),1e-6)
  fits={reg:ridge(xs[0] if reg=='default256' else np.stack(xs,1)[np.arange(256),assign],labels(raw),scale) for reg in REGIMES}
  for h in [1,3]:
   for c in COLORS:
    for s in range(15):
     b=banks[h,s];x=b['end'][:,:5].astype(float);g=b['goal_state'][:5];truth=cost(x,g)
     path=OLD/f'{m}_h{h}_start_{s:03d}_{c}.npz';digest=sha(path);assert digest==oldmanifest['hashes'][str(path)];hashes[str(path)]=digest
     with np.load(path) as z:assert int(z['nv'])==384;latent=z['p'][:,:384]*np.sqrt(384)
     for reg,decode in fits.items():
      decoded=decode(latent);legacy_costs=previous.scores(decoded,b['goal_state']);legacy_truth=previous.scores(labels(b['end']),b['goal_state']);p=pose(decoded);hs=hybrids(x,p);cs={k:cost(v,g) for k,v in hs.items()}
      for sl,obj in [(slice(0,2),'agent'),(slice(2,4),'block_xy')]:
       r=x[:,sl]-x[0,sl];q=p[:,sl]-p[0,sl];e=q-r;aa=p[0,sl]-x[0,sl]
       # Candidate-pair anchor and interaction terms; common offsets cancel.
       for derived,expected in [(cs['C'][obj]-cs['D'][obj],2*(r@aa)/400),(cs['A'][obj]-cs['B'][obj]-cs['C'][obj]+cs['D'][obj],2*(e@aa)/400)]:
        err=float(np.max(abs((derived-derived[0])-(expected-expected[0]))));checks['xy_pairwise_algebra_max_difference']=max(checks['xy_pairwise_algebra_max_difference'],err);assert err<1e-7
       anchor.append(dict(model=m,color=c,horizon=h,readout=reg,start=s,target=obj,anchor_error=float(np.linalg.norm(aa)),true_anchor_goal_distance=float(np.linalg.norm(x[0,sl]-g[sl])),pred_anchor_goal_distance=float(np.linalg.norm(p[0,sl]-g[sl])),response_rmse=float(np.sqrt(np.mean(np.sum(e[1:]**2,1))))))
      nc=~b['contact'].any(1)&(~b['contact'][0].any());nc[0]=False
      if nc.any():
       assert np.allclose(x[nc,2:4],x[0,2:4],atol=1e-6,rtol=0)
       neutral=p.copy();neutral[nc,2:4]=p[0,2:4];neutralcost=cost(neutral,g)
       false=p[nc,2:4]-p[0,2:4];toward=g[2:4]-x[0,2:4];norm=np.linalg.norm(toward)
       project=false@toward/norm if norm>1e-10 else None
       favor=cs['A']['block_xy'][0]-cs['A']['block_xy'][nc]
      for pool,idx in [('all32',np.arange(32))]+([('goal_excluded31',np.arange(1,32))] if h==3 else []):
       base=dict(model=m,color=c,horizon=h,readout=reg,start=s,pool=pool,precontact=bool(b['previous_contact'][0]))
       for obj,tall in truth.items():
        t=tall[idx];score={k:cs[k][obj][idx] for k in cs}
        for cell,sc in score.items():
         r1=regret(sc,t,1);r5=regret(sc,t,5)
         if cell=='D':checks['oracle_D_max_regret']=max(checks['oracle_D_max_regret'],abs(r1),abs(r5));assert abs(r1)<1e-8 and abs(r5)<1e-8
         if h==1 and cell=='A':
          old=prioridx[m,c,reg,s,obj];dif=max(abs(r1-float(old['top1_regret'])),abs(r5-float(old['top5_regret'])));checks['H1_A_max_regret_difference']=max(checks['H1_A_max_regret_difference'],dif);assert dif<1e-4,(m,c,reg,s,obj,dif)
          for kk in [1,5]:
           assert np.isclose(regret(legacy_costs[obj],legacy_truth[obj],kk),float(old[f'top{kk}_regret']),atol=1e-8,rtol=0)
           assert np.allclose(elite(sc,kk),elite(legacy_costs[obj],kk),atol=1e-8,rtol=0)
         ce=sc-t;rows.append(dict(**base,objective=obj,cell=cell,top1=r1,top5=r5,mean_cost_error=float(ce.mean()),centered_cost_rmse=float(np.sqrt(np.mean((ce-ce.mean())**2))),cost_rmse=float(np.sqrt(np.mean(ce*ce)))))
        pairs.append(dict(**base,objective=obj,**pairwise_parts(score,t)))
        if nc.any() and obj in ['block_xy','block_pose','combined']:
         ac=score['A'];zc=neutralcost[obj][idx];mask=nc[idx]
         negative.append(dict(**base,objective=obj,no_contact_pairs=int(nc.sum()),false_block_rms=float(np.sqrt(np.mean(np.sum(false*false,1)))),mean_true_goal_projection='' if project is None else float(project.mean()),fraction_toward_true_goal='' if project is None else float(np.mean(project>0)),fraction_apparent_improvement=float(np.mean(favor>1e-10)),mean_apparent_improvement=float(favor.mean()),selected_no_contact_top1_A=float(elite(ac)@mask),selected_no_contact_top1_neutral=float(elite(zc)@mask),selected_no_contact_top5_A=float(elite(ac,5)@mask),selected_no_contact_top5_neutral=float(elite(zc,5)@mask),regret_top1_A=regret(ac,t,1),regret_top1_neutral=regret(zc,t,1),regret_top5_A=regret(ac,t,5),regret_top5_neutral=regret(zc,t,5)))
 write('factorial_per_start.csv',rows);write('pairwise_cost_decomposition.csv',pairs);write('no_contact_per_start.csv',negative);write('anchor_response_sizes.csv',anchor);write('bank_audit.csv',audit)
 # Equal-start paired estimates, same resampling indexes for all cells/contrasts.
 boot=np.random.default_rng(20261207).integers(0,15,(10000,15));summary=[];contrasts=[]
 def estimate(v):
  v=np.asarray(v);lo,hi=np.quantile(v[boot].mean(1),[.025,.975]);return dict(mean=float(v.mean()),ci_low=float(lo),ci_high=float(hi))
 keys=sorted(set((x['model'],x['color'],x['horizon'],x['readout'],x['pool'],x['objective']) for x in rows))
 lookup={(x['model'],x['color'],x['horizon'],x['readout'],x['pool'],x['objective'],x['cell'],x['start']):x for x in rows}
 for key in keys:
  base=dict(zip(['model','color','horizon','readout','pool','objective'],key))
  for metric in ['top1','top5','centered_cost_rmse']:
   vals={cell:np.array([lookup[(*key,cell,s)][metric] for s in range(15)]) for cell in 'ABCD'}
   for cell,v in vals.items():summary.append(dict(**base,metric=metric,cell=cell,**estimate(v)))
   for label,v in [('anchor_gain_A_minus_B',vals['A']-vals['B']),('response_gain_A_minus_C',vals['A']-vals['C']),('interaction_A_B_C_D',vals['A']-vals['B']-vals['C']+vals['D'])]:contrasts.append(dict(**base,metric=metric,contrast=label,**estimate(v)))
   if base['readout']=='mixed256':
    oldkey=(*key[:3],'default256',*key[4:])
    for cell in 'ABCD':contrasts.append(dict(**base,metric=metric,contrast=f'mixed_minus_default_{cell}',**estimate(vals[cell]-np.array([lookup[(*oldkey,cell,s)][metric] for s in range(15)]))))
 write('factorial_summary.csv',summary);write('paired_contrasts.csv',contrasts)
 (R/'manifest.json').write_text(json.dumps(dict(branch='research/paper-b-predictor-compatible',entry_head='e47107dc13656557d61dcfd406584f44f7619c01',source_hashes=hashes,checks=checks,checkpoints=oldmanifest['checkpoints'],readout='Exact prior default256/mixed256; fixedalpha1; sameTRAINstates; no red tuning',horizon='H1all32 primary; H3goal_excluded31 primary andall32 sensitivity; same starts/goals, actionprefix counts in bank_audit',reference='recorded0; H3trueanchor equalsgoal; actualzeroaction unavailable',bootstrap_seed=20261207,script_sha256=sha(__file__),readout_code_sha256=sha(R.parent/'physical_action_response_2026-12-04/build.py'),oracle_warning='B/C/D and no-contact neutralization use actual outcomes; A rescoring uses true goal; no deployment',compute='cache-only CPU2threads'),indent=2)+'\n')
 print(json.dumps(checks,indent=2))
if __name__=='__main__':main()
