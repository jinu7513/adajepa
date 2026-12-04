"""Existing joint H1 bank: physical readout decomposition and diagnostic ranking."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
import torch
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
OLD=Path('/home/jinwoo/adajepa-visual-robustness/reports/mechanism_analysis_20261202_v1/cache')
BANK=Path('/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16/transition_geometry_followup/20261201_v2/full_h1/bank')
STATE=Path('/home/jinwoo/adajepa-experiments/data_full/pusht_noise/train/states.pth')
MODELS=['D7','S7','C7'];COLORS=['default','redBlock'];REGIMES=['default256','mixed256']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,rows):
 with (R/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def wrap(x):return np.arctan2(np.sin(x),np.cos(x))
def labels(s):return np.c_[s[:,:2],s[:,2:4],np.sin(s[:,4]),np.cos(s[:,4])]
def angle(x):return np.arctan2(x[:,4],x[:,5])
def ridge(x,y,scale):
 mu=x.mean(0);ym=y.mean(0);xx=(x-mu)/scale;w=np.linalg.solve(xx.T@xx+np.eye(384),xx.T@(y-ym))
 return lambda z:(z-mu)/scale@w+ym

def decompose(t,a,p):
 b=a-t;e=p-a;total=p-t
 energy=lambda x:float(np.mean(np.sum(x*x,axis=1)))
 out=dict(true_energy=energy(t),readout_mse=energy(b),predictor_increment_mse=energy(e),cross_term=float(2*np.mean(np.sum(b*e,axis=1))),total_mse=energy(total))
 assert np.isclose(out['total_mse'],out['readout_mse']+out['predictor_increment_mse']+out['cross_term'],rtol=1e-8,atol=1e-8)
 return out

def scores(v,goal):
 agent=np.sum((v[:,:2]-goal[:2])**2,axis=1)/400
 block=np.sum((v[:,2:4]-goal[2:4])**2,axis=1)/400
 pose=block+(wrap(angle(v)-goal[4])/(np.pi/9))**2
 return dict(agent=agent,block_xy=block,block_pose=pose,combined=agent+pose)
def regret(cost,true,k):
 threshold=np.sort(cost)[k-1];tol=1e-10*max(1.,np.max(abs(cost)))
 below=cost<threshold-tol;ties=abs(cost-threshold)<=tol
 w=below.astype(float);w[ties]=(k-below.sum())/ties.sum();assert np.isclose(w.sum(),k)
 return float(np.dot(w,true)/k-np.sort(true)[:k].mean())

def main():
 torch.set_num_threads(2)
 prev=json.loads((R.parent/'action_relative_response_2026-12-04/manifest.json').read_text());src=json.loads((R.parent/'color_wasserstein_2026-12-02/manifest.json').read_text())['sources']
 states=torch.load(STATE,map_location='cpu',weights_only=False).numpy();hashes={str(STATE):sha(STATE)}
 banks=[]
 for s in range(15):
  path=BANK/f'start_{s:03d}.npz';digest=sha(path);assert digest==prev['source_hashes'][str(path)];hashes[str(path)]=digest
  with np.load(path) as z:b={k:z[k].copy() for k in ['end','goal_state','contact','previous_contact']}
  b['precontact']=bool(b['previous_contact'][0]);b['pair_contact']=b['contact'][1:].any(1)|b['contact'][0].any()
  banks.append(b)
 assign=np.arange(256)%3;np.random.default_rng(20261252).shuffle(assign)
 metrics=[];ranks=[];provenance={};reference=None;validation={'decompositions':0,'native_cost_max_abs_difference':0.}
 for m in MODELS:
  p=Path(src[m]['path']);assert sha(p)==src[m]['sha256'];hashes[str(p)]=sha(p)
  with np.load(p) as z:
   ids=z['train_default_pairs'];assert len(ids)==256
   if reference is None:reference=ids.copy()
   assert np.array_equal(reference,ids)
   raw=states[ids[:,0],ids[:,1]+10];assert np.allclose(raw[:,2:5],z['train_default_state'])
   xs=[z[f'train_{c}_z'].astype(float) for c in ['default','blue','green']]
   for c in ['blue','green']:assert np.array_equal(ids,z[f'train_{c}_pairs']) and np.array_equal(z['train_default_state'],z[f'train_{c}_state'])
  y=labels(raw);scale=max(float(np.sqrt(np.mean((xs[0]-xs[0].mean(0))**2))),1e-6)
  fits={reg:ridge(xs[0] if reg=='default256' else np.stack(xs,1)[np.arange(256),assign],y,scale) for reg in REGIMES}
  provenance[m]=dict(source=src[m],scale=scale,train_trajectories=int(len(np.unique(ids[:,0]))),color_assignment_counts=np.bincount(assign).tolist())
  for c in COLORS:
   for s,b in enumerate(banks):
    path=OLD/f'{m}_h1_start_{s:03d}_{c}.npz';digest=sha(path);assert digest==prev['source_hashes'][str(path)];hashes[str(path)]=digest
    with np.load(path) as z:
     actual=z['y'][:,:384]*np.sqrt(384);pred=z['p'][:,:384]*np.sqrt(384)
     vis=np.sum((z['p'][:,:384]-z['g'][:,:384])**2,axis=1);prop=np.sum((z['p'][:,384:]-z['g'][:,384:])**2,axis=1)
     discrepancy=float(np.max(abs(vis+prop-z['native_P'])));validation['native_cost_max_abs_difference']=max(validation['native_cost_max_abs_difference'],discrepancy)
     assert np.allclose(vis+prop,z['native_P'],rtol=1e-5,atol=1e-5)
    truth=labels(b['end']);true_rel=truth[1:]-truth[0];true_angle=wrap(b['end'][1:,4]-b['end'][0,4]);truecost=scores(truth,b['goal_state'])
    dist=np.sum((b['end'][:,:4]-b['goal_state'][:4])**2,axis=1);reachable=bool(np.any((dist<400)&(abs(wrap(b['end'][:,4]-b['goal_state'][4]))<np.pi/9)))
    for reg,decode in fits.items():
     da,dp=decode(actual),decode(pred);arel=da[1:]-da[0];prel=dp[1:]-dp[0]
     aangle=wrap(angle(da)[1:]-angle(da)[0]);pangle=wrap(angle(dp)[1:]-angle(dp)[0])
     for stratum,mask in [('all',np.ones(31,dtype=bool)),('pair_future_contact',b['pair_contact']),('pair_no_future_contact',~b['pair_contact'])]:
      if not mask.any():continue
      base=dict(model=m,color=c,readout=reg,start=s,precontact=b['precontact'],stratum=stratum,n=int(mask.sum()))
      for target,sl in [('agent_xy',slice(0,2)),('block_xy',slice(2,4)),('block_sincos',slice(4,6))]:
       out=decompose(true_rel[mask,sl],arel[mask,sl],prel[mask,sl]);validation['decompositions']+=1
       metrics.append(dict(**base,target=target,**out))
      # Circular error does not admit the Euclidean additive decomposition.
      aa=wrap(aangle[mask]-true_angle[mask]);pp=wrap(pangle[mask]-true_angle[mask]);ee=wrap(pangle[mask]-aangle[mask]);unit=(180/np.pi)**2
      metrics.append(dict(**base,target='block_angle_deg',true_energy=float(np.mean(true_angle[mask]**2)*unit),readout_mse=float(np.mean(aa*aa)*unit),predictor_increment_mse=float(np.mean(ee*ee)*unit),cross_term='',total_mse=float(np.mean(pp*pp)*unit)))
     ac,pc=scores(da,b['goal_state']),scores(dp,b['goal_state'])
     for objective,t in truecost.items():
      for method,score in [('decoded_actual',ac[objective]),('decoded_predicted',pc[objective]),('native_visual',vis),('native_proprio',prop),('native_full',vis+prop)]:
       ranks.append(dict(model=m,color=c,readout=reg,start=s,precontact=b['precontact'],objective=objective,method=method,top1_regret=regret(score,t,1),top5_regret=regret(score,t,5),physical_cost_range=float(np.ptp(t)),any_reachable_candidate=reachable))
 write('response_per_start.csv',metrics);write('ranking_per_start.csv',ranks)
 # Start is the unit of uncertainty; each start contributes its within-stratum mean.
 summary=[];ranking=[];rng=np.random.default_rng(20261206)
 def ci(values,root=False):
  a=np.asarray(values,float);boot=rng.integers(0,len(a),(10000,len(a)));f=np.sqrt if root else lambda x:x
  lo,hi=np.quantile(f(a[boot].mean(1)),[.025,.975]);return float(f(a.mean())),float(lo),float(hi)
 for m in MODELS:
  for c in COLORS:
   for reg in REGIMES:
    for group in ['all','precontact','pre_noncontact','pair_future_contact','pair_no_future_contact']:
     rr=[x for x in metrics if x['model']==m and x['color']==c and x['readout']==reg and x['stratum']==(group if group.startswith('pair_') else 'all') and (group not in ['precontact','pre_noncontact'] or x['precontact']==(group=='precontact'))]
     for target in ['agent_xy','block_xy','block_sincos','block_angle_deg']:
      sub=[x for x in rr if x['target']==target]
      if not sub:continue
      out=dict(model=m,color=c,readout=reg,group=group,target=target,starts=len(sub),candidate_pairs=sum(x['n'] for x in sub))
      for field in ['true_energy','readout_mse','predictor_increment_mse','total_mse']:
       avg,lo,hi=ci([x[field] for x in sub],True);key=field.replace('_mse','_rmse').replace('true_energy','true_rms');out.update({key:avg,key+'_lo':lo,key+'_hi':hi})
      out['cross_term_mean']='' if target=='block_angle_deg' else float(np.mean([x['cross_term'] for x in sub]))
      den=np.mean([x['true_energy'] for x in sub]);out['readout_nse']=float(np.mean([x['readout_mse'] for x in sub])/den) if den>1e-12 else '';out['total_nse']=float(np.mean([x['total_mse'] for x in sub])/den) if den>1e-12 else '';summary.append(out)
    for group in ['all','precontact','pre_noncontact']:
     for obj in ['agent','block_xy','block_pose','combined']:
      for method in ['decoded_actual','decoded_predicted','native_visual','native_proprio','native_full']:
       sub=[x for x in ranks if x['model']==m and x['color']==c and x['readout']==reg and x['objective']==obj and x['method']==method and (group=='all' or x['precontact']==(group=='precontact'))]
       avg,lo,hi=ci([x['top5_regret'] for x in sub]);ranking.append(dict(model=m,color=c,readout=reg,group=group,objective=obj,method=method,starts=len(sub),top1_mean=float(np.mean([x['top1_regret'] for x in sub])),top5_mean=avg,top5_lo=lo,top5_hi=hi))
 write('response_summary.csv',summary);write('ranking_summary.csv',ranking)
 links=[]
 for m in MODELS:
  for c in COLORS:
   for reg in REGIMES:
    for target,obj in [('agent_xy','agent'),('block_xy','block_xy'),('block_angle_deg','block_pose')]:
     rr=[x for x in metrics if x['model']==m and x['color']==c and x['readout']==reg and x['stratum']=='all' and x['target']==target];assert [x['start'] for x in rr]==list(range(15))
     for method in ['decoded_predicted','native_full']:
      rank=[x for x in ranks if x['model']==m and x['color']==c and x['readout']==reg and x['objective']==obj and x['method']==method];assert [x['start'] for x in rank]==list(range(15))
      for field in ['readout_mse','predictor_increment_mse','total_mse']:
       rho=float(spearmanr([x[field] for x in rr],[x['top5_regret'] for x in rank]).statistic);links.append(dict(model=m,color=c,readout=reg,target=target,method=method,error=field,spearman=rho,starts=15))
 write('error_regret_association.csv',links)
 (R/'manifest.json').write_text(json.dumps(dict(source_hashes=hashes,models=provenance,checkpoints=prev['checkpoints'],validation=validation,readouts='fixedalpha1 full384D; primarydefault256 and matched-state mixed256; TRAINonly',label_index='train states[episode,frame+10]; validate blockXYtheta against cache',scope='Existing joint H1 visual output analysis; native predictor retains proprio; true physical goal for diagnostic rescoring',regimes='Precontact defined before branching; pair future contact is descriptive outcome stratum',bootstrap_seed=20261206,script_sha256=sha(__file__)),indent=2)+'\n')
 fig,axs=plt.subplots(1,3,figsize=(13,4))
 for ax,target,title in zip(axs,['agent_xy','block_xy','block_angle_deg'],['Agent response RMSE (px)','Block response RMSE (px)','Block-angle response RMSE (deg)']):
  for off,field,label,color in [(-.17,'readout_rmse','Actual latent readout','#4c78a8'),(.17,'total_rmse','Predicted latent readout','#e58c31')]:
   vals=[next(x[field] for x in summary if x['model']==m and x['color']=='redBlock' and x['readout']=='default256' and x['group']=='all' and x['target']==target) for m in MODELS];ax.bar(np.arange(3)+off,vals,.32,label=label,color=color)
  ax.set_xticks(range(3),MODELS);ax.set_title(title);ax.legend(fontsize=8)
 fig.suptitle('Red H1 action-relative physical readout | fixed TRAIN/default probe\nActual-latent readout error is not a lower bound; signed cancellation matters',fontsize=12);fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(R/f'physical_response.{ext}',dpi=140,bbox_inches='tight')
 plt.close(fig)
 print(json.dumps([x for x in summary if x['color']=='redBlock' and x['readout']=='default256' and x['group']=='all'],indent=2))
if __name__=='__main__':main()
