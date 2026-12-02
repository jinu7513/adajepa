"""Reuse existing candidate metrics; add missing strata and physical component diagnostics."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np,pandas as pd,torch
R=Path(__file__).resolve().parent;OLD=R.parent/'subspace_geometry_followup_20261202';P=R.parent/'mechanism_analysis_20261202_v1';sys.path.insert(0,str(OLD));from metrics import elite_weights,wrap
from calibration_analysis import fit,predict,select,sha,save
MODELS=['D7','S7','C7'];O=Path('/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16');VARIANTS=['full_native','full_visual','proprio_only','actual_native']
def main():
 torch.set_num_threads(2);t=time.time();old=json.loads((OLD/'subspace_manifest.json').read_text());pm=json.loads((P/'P2_manifest.json').read_text());quality=pd.read_csv(OLD/'projection_candidate_quality.csv');quality=quality[(quality.model.isin(MODELS))&(quality.stage=='3A')&(quality.k==384)&(quality.variant.isin(VARIANTS))&(((quality.horizon==1)&(quality.pool=='all32'))|((quality.horizon==3)&(quality.pool=='goal_excluded31')))];assert not quality.duplicated(['model','horizon','color','start','variant']).any();src={str(OLD/'projection_candidate_quality.csv'):sha(OLD/'projection_candidate_quality.csv')};banks={}
 for h in [1,3]:
  for start in range(15):
   p=O/f'transition_geometry_followup/20261201_v2/full_h{h}/bank/start_{start:03d}.npz';assert sha(p)==old['hashes'][str(p)];banks[h,start]=dict(np.load(p));src[str(p)]=sha(p)
 # Existing P2 full384 endpoint readouts, reconstructed with published alpha, no retuning.
 states={}
 for path,digest in pm['data'].items():assert sha(path)==digest;states[Path(path).parent.name]=torch.load(path,map_location='cpu',weights_only=False).numpy();src[path]=digest
 probes=pd.read_csv(P/'P2_topk_physical.csv');componentrows=[];response=[];agent=[];agentcv={};parity=0.
 for m in MODELS:
  path=pm['sources'][m]['path'];assert sha(path)==pm['sources'][m]['sha256'];a=dict(np.load(path));src[path]=sha(path);tp=a['train_default_pairs'];vp=a['val_default_pairs'];tr=states['train'][tp[:,0],tp[:,1]+10];tsnext=states['train'][tp[:,0],tp[:,1]+15];val=states['val'][vp[:,0],vp[:,1]+10];valnext=states['val'][vp[:,0],vp[:,1]+15];y=np.c_[tr[:,2:4],np.sin(tr[:,4]),np.cos(tr[:,4]),tr[:,:2]].astype(float);z=a['train_default_z'].astype(float);alpha=float(probes.query('model==@m & k=="full"').alpha.iloc[0]);statefit=fit(z,y,alpha)
  # Missing agent displacement readout; same TRAIN/default cohort and grouped CV.
  dx=(a['train_default_next']-a['train_default_z']).astype(float);target=(tsnext[:,:2]-tr[:,:2]).astype(float);ac,sc=select(dx,target,tp[:,0],20261244,{'agent_xy':[0,1]});f=fit(dx,target,ac['agent_xy']);agentcv[m]={'alpha':ac['agent_xy'],'cv':sc,'train_pairs':tp.tolist(),'validation_pairs':vp.tolist(),'seed':20261244}
  for c in ['default','redBlock']:
   vdx=(a['val_'+c+'_next']-a['val_'+c+'_z']).astype(float);pred=predict(vdx,f);err=np.sum((pred-(valnext[:,:2]-val[:,:2]))**2,1);base=np.sum((valnext[:,:2]-val[:,:2]-target.mean(0))**2,1)
   for i,(ep,st) in enumerate(vp):agent.append(dict(model=m,color=c,trajectory=int(ep),window_start=int(st),squared_error=err[i],constant_squared_error=base[i]))
  for h in [1,3]:
   for c in ['default','redBlock']:
    for start in range(15):
     path=P/'cache'/f'{m}_h{h}_start_{start:03d}_{c}.npz';assert sha(path)==old['hashes'][str(path)];a0=dict(np.load(path));src[str(path)]=sha(path);b=banks[h,start];end=b['end'];goal=b['goal_state'];costs={'agent_translation':np.sum((end[:,:2]-goal[:2])**2,1)/400,'block_translation':np.sum((end[:,2:4]-goal[2:4])**2,1)/400,'block_rotation':(wrap(end[:,4]-goal[4])/(np.pi/9))**2};physical=sum(costs.values());mask=np.arange(32)!=0 if h==3 else np.ones(32,bool);p,y0,g=a0['p'],a0['y'],a0['g'];scores={'full_native':np.sum((p-g)**2,1),'full_visual':np.sum((p[:,:384]-g[:,:384])**2,1),'proprio_only':np.sum((p[:,384:]-g[:,384:])**2,1),'actual_native':np.sum((y0-g)**2,1)};q=quality[(quality.model==m)&(quality.horizon==h)&(quality.color==c)&(quality.start==start)];assert len(q)==4;phase=q.phase.iloc[0];feasible=bool(q.feasible.iloc[0])
     for v,score in scores.items():
      w=elite_weights(score[mask],5);reg=float(w@physical[mask]-np.sort(physical[mask])[:5].mean());ref=float(q[q.variant==v].top5_regret.iloc[0]);parity=max(parity,abs(reg-ref));assert abs(reg-ref)<1e-4
      componentrows.append(dict(model=m,horizon=h,color=c,start=start,phase=phase,feasible=feasible,variant=v,**{k:float(w@val[mask]) for k,val in costs.items()}))
     # Auxiliary decoder: distinguish encoded-real endpoint information from predicted endpoint.
     truth=np.c_[end[:,2:4],np.sin(end[:,4]),np.cos(end[:,4]),end[:,:2]]
     for source,z0 in [('encoded_actual',y0[:,:384]*np.sqrt(384)),('predicted',p[:,:384]*np.sqrt(384))]:
      decoded=predict(z0,statefit)
      for name,ids in [('agent_translation',[4,5]),('block_translation',[0,1]),('block_rotation_sincos',[2,3])]:
       dy=truth[:,ids]-truth[:,ids].mean(0);dp=decoded[:,ids]-decoded[:,ids].mean(0);en=float(np.mean(np.sum(dy*dy,1)));error=float(np.mean(np.sum((dp-dy)**2,1)));response.append(dict(model=m,horizon=h,color=c,start=start,phase=phase,source=source,target=name,actual_energy=en,decoded_response_mse=error,decoded_response_nse=error/en if en>1e-8 else np.nan,response_present=en>1e-8,units='px' if name!='block_rotation_sincos' else 'sincos',candidates=32))
 pd.DataFrame(componentrows).to_csv(R/'selected_physical_components.csv',index=False);pd.DataFrame(response).to_csv(R/'decoded_candidate_responses.csv',index=False);pd.DataFrame(agent).to_csv(R/'agent_delta_errors.csv',index=False)
 # New summary only; original per-start results stay in their existing file.
 boot={};summaries=[];contrast=[]
 for h in [1,3]:
  for c in ['default','redBlock']:
   base=quality[(quality.horizon==h)&(quality.color==c)];ref=base[(base.model=='C7')&(base.variant=='full_native')];strata={'all':ref.start.to_numpy(),'reachable':ref[ref.feasible==1].start.to_numpy(),'unreachable':ref[ref.feasible==0].start.to_numpy()}
   for ph in ref.phase.unique():strata['phase_'+ph]=ref[ref.phase==ph].start.to_numpy()
   for label,ids in strata.items():
    if not len(ids):continue
    ids=sorted(map(int,ids));key=tuple(ids)
    if key not in boot:boot[key]=np.random.default_rng(20261243).integers(len(ids),size=(10000,len(ids)))
    draw=boot[key]
    for (model,v),a in base[base.start.isin(ids)].groupby(['model','variant']):
     a=a.sort_values('start');assert a.start.tolist()==ids
     for metric in ['top5_regret','top5_success','top5_agent_cost','top5_block_cost']:
      ar=a[metric].to_numpy();lo,hi=np.percentile(ar[draw].mean(1),[2.5,97.5]);summaries.append(dict(model=model,horizon=h,color=c,stratum=label,variant=v,metric=metric,mean=ar.mean(),low=lo,high=hi,independent_starts=len(ids),start_ids=json.dumps(ids),source='existing projection_candidate_quality stage3A k384 primary pool'))
    for v in VARIANTS:
     a=base[(base.model=='S7')&(base.variant==v)&base.start.isin(ids)].sort_values('start').top5_regret.to_numpy();b=base[(base.model=='C7')&(base.variant==v)&base.start.isin(ids)].sort_values('start').top5_regret.to_numpy();delta=a-b;lo,hi=np.percentile(delta[draw].mean(1),[2.5,97.5]);contrast.append(dict(horizon=h,color=c,stratum=label,variant=v,S7_minus_C7_regret=delta.mean(),low=lo,high=hi,independent_starts=len(ids)))
 pd.DataFrame(summaries).to_csv(R/'candidate_strata_summary.csv',index=False);pd.DataFrame(contrast).to_csv(R/'paired_candidate_contrasts.csv',index=False);save(R/'cached_diagnostics_manifest.json',dict(sources=src,checkpoints={m:old['checkpoints'][m] for m in MODELS},native_primary_regret_parity_max_abs=parity,agent_delta_readout=agentcv,code_sha256=sha(__file__),elapsed_seconds=time.time()-t,bootstrap_seed=20261243,bootstrap_draws=10000,native_metric_preserved=True,physical_decoder='Reconstructed existing256TRAIN/default P2 full384 endpoint decoder; all32candidate-centered responses. H3 applies a state readout at a later endpoint; decoded physics is auxiliary, not independent of readout transfer.',no_gpu=True));print('COMPLETE',round(time.time()-t,1),flush=True)
if __name__=='__main__':main()
