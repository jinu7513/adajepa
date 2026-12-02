"""CPU-only frozen-cache subspace analysis. No training, deployment, or altered rollout."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
from pathlib import Path
import json,hashlib,csv,gzip,shutil,time
import numpy as np
import pandas as pd
from metrics import basis,project,energy,ratio,overlap,gap,fidelity,quality,wrap
R=Path(__file__).resolve().parent;OLD=R.parent/'mechanism_analysis_20261202_v1'
O=Path('/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16')
MODELS=['C4','C5','C6','C7','D6','D7','S0','C0','S7'];KS=[4,8,16,32,64,128];SEEDS=[20261221,20261222,20261223]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else float(x)))
def cache(m,h,s,c):return (OLD/'p3_candidates' if m in ['C4','D6'] else OLD)/'cache'/f'{m}_h{h}_start_{s:03d}_{c}.npz'
def mean_sq(x):return np.mean(x*x,axis=1)
def write(name,rows):
 df=pd.DataFrame(rows);df.to_csv(R/name,index=False,lineterminator='\n');return df

def main():
 begin=time.time();sources=json.loads((OLD/'P2_manifest.json').read_text())['sources'];sources.update(json.loads((R/'missing_features_manifest.json').read_text()))
 folds=[a.tolist() for a in np.array_split(np.random.default_rng(20261220).permutation(15),3)]
 manifest={'public_commit':'ac96a64eabaed51f98ecdf4141f23338362229b9','device':'cpu','models':MODELS,'k':KS,'fold_seed':20261220,'fold_test_start_ids':folds,'random_seeds':SEEDS,'bootstrap_seed':20261224,'bootstrap_draws':10000,'sources':sources,'hashes':{},'samples':'256 train/default states; 15 independent validation starts x32 candidates x2 horizons x2 colors','basis':'state centered train/default; effect centered per start, default-only grouped3fold10fit/5test, equal start weighting; fit response distribution32 candidates','visual':'unscale cached visual by sqrt384; one384Dvisual token; keep10D native proprio weighted separately','rank':'covariance entropy exp(-sum q log q), relative eigenvalue cutoff1e-10 and absolute1e-20; gaps normalized adjacent eigenvalue separation','H3_primary':'exclude T<=1e-10 (candidate0); all32 calibration','uncertainty':'bootstrap15starts conditional on fitted crossfit bases; does not refit bases; exploratory/unadjusted','intervention':'H1 only, z+projection(p-z); original goal and predicted proprio unchanged; H3 metric projection only','random_energy_match':'scale random projected increment by per-start RMS norm ratio to state top/tail increment; no true outcomes used; not orthogonal after scaling','code_sha256':{p.name:sha(p) for p in R.glob('*.py')}}
 # Validate and retain small physical arrays, never decompress render arrays unnecessarily.
 banks={};physical=[]
 for h in [1,3]:
  bd=O/f'transition_geometry_followup/20261201_v2/full_h{h}/bank'
  assert json.loads((bd/'contract.json').read_text())['version']=='live-shape-color-v2'
  episodes=[]
  for s in range(15):
   p=bd/f'start_{s:03d}.npz';meta=json.loads(p.with_suffix('.json').read_text());assert sha(p)==meta['bank_sha256'];manifest['hashes'][str(p)]=sha(p)
   with np.load(p) as a:b={k:a[k] for k in ['end','start','goal_state','contact','gap','previous_contact','full_start','actions','history_actions','history_states']}
   assert b['end'].shape==(32,7) and np.allclose(b['start'],b['start'][0]) and np.allclose(b['history_states'],b['history_states'][0])
   assert np.isfinite(b['full_start']).all();episodes.append(meta['episode']);angle=wrap(b['end'][:,4]-b['goal_state'][4]);agent=((b['end'][:,:2]-b['goal_state'][:2])**2).sum(1)/400
   block=((b['end'][:,2:4]-b['goal_state'][2:4])**2).sum(1)/400+(angle/(np.pi/9))**2;t=agent+block
   success=(np.sum((b['end'][:,:4]-b['goal_state'][:4])**2,1)<400)&(abs(angle)<np.pi/9)
   if h==3:assert np.where(t<=1e-10)[0].tolist()==[0]
   b.update(T=t,success=success,agent=agent,block=block,phase='contact' if meta['previous_contact'] else 'near' if meta['actual_start_gap']<20 else 'free',episode=meta['episode'])
   banks[h,s]=b
   physical.append({'horizon':h,'start':s,'episode':meta['episode'],'phase':b['phase'],'successful_all32':int(success.sum()),'successful_goal_excluded':int(success[t>1e-10].sum()),'contact_branches':int(b['contact'].any(1).sum()),'agent_response_energy_px2':energy(b['end'][:,:2]-b['end'][:,:2].mean(0)),'block_response_energy_px2':energy(b['end'][:,2:4]-b['end'][:,2:4].mean(0)),'block_rotation_response_variance':float(np.var(wrap(b['end'][:,4]-b['start'][:,4])))})
  assert len(set(episodes))==15
  if h==3:
   for s in range(15):
    for k in ['start','full_start','goal_state','history_states','history_actions']:assert np.array_equal(banks[1,s][k],banks[3,s][k])
 write('physical_bank_signal.csv',physical)
 rows=[];spectra=[];costrows=[];choices=[];cross=[];physicalerrors=[];parity={'error':0.,'goal':0.,'native':0.,'full_increment':0.,'orthogonality':0.};basispacked={}
 reference=np.load(sources['C6']['path'])['train_default_pairs'];rnd={seed:np.linalg.qr(np.random.default_rng(seed).normal(size=(384,128)))[0] for seed in SEEDS}
 for m in MODELS:
  sp=Path(sources[m]['path']);assert sha(sp)==sources[m]['sha256'];f=np.load(sp);assert np.array_equal(f['train_default_pairs'],reference);state=basis(f['train_default_z']);f.close()
  run=O/'same_window_controls'/m if m.startswith('S') else O/m
  cp=run/'checkpoints/model_5.pth';digest=sha(cp);assert digest==json.loads((run/'selection.json').read_text())['checkpoint_metrics']['5']['sha256'];manifest.setdefault('checkpoints',{})[m]={'path':str(cp),'sha256':digest,'config_sha256':sha(run/'hydra.yaml')}
  basispacked[m+'_state']=state['u'][:,:128];spectra.append({'model':m,'horizon':0,'fold':-1,'kind':'state','rank':state['rank'],'erank':state['erank'],'variance':state['variance'],'eigenvalues':state['w'].tolist(),'feature_mean_norm':float(np.linalg.norm(state['mean']))})
  # Auxiliary block physical readout: fixed alpha1, common RMS on corrected864 train/default states.
  # This is an analysis probe, not a learned world model. Same frozen linear map used for all interventions.
  fp=O/f'robustness_suite_20261201/analysis/{m}/features.npz';probe=None
  if fp.exists():
   with np.load(fp) as ff:
    x=ff['train_z'].astype(float);y=ff['train_physical_state'];target=np.c_[y[:,:2],np.sin(y[:,2]),np.cos(y[:,2])]
   mu=x.mean(0);scale=max(np.sqrt(np.mean((x-mu)**2)),1e-6);xx=(x-mu)/scale;bias=target.mean(0);coef=np.linalg.solve(xx.T@xx+np.eye(384),xx.T@(target-bias));probe=(mu,scale,bias,coef)
   manifest.setdefault('physical_probe_sources',{})[m]={'path':str(fp),'sha256':sha(fp),'cohort':'864 windows48traintrajectoriesdefault; fixedridgealpha1; commonRMS; blockXY+sin/cosangle; no validation tuning'}
  for h in [1,3]:
   data={}
   for c in ['default','redBlock']:
    data[c]=[]
    for s in range(15):
     cp0=cache(m,h,s,c);a=dict(np.load(cp0));assert int(a['nv'])==384 and a['p'].shape==(32,394);manifest['hashes'][str(cp0)]=sha(cp0)
     # Retain native cached proprio, unscale visual only.
     data[c].append({**{k:a[k][:,:384]*np.sqrt(384) for k in ['p','y','g','source']},'prop':np.sum((a['p'][:,384:]-a['g'][:,384:])**2,1),'actual_prop':np.sum((a['y'][:,384:]-a['g'][:,384:])**2,1),'native':a['native_P']})
   for s in range(15):
    d,r=data['default'][s],data['redBlock'][s]
    for kind in ['y','p']:
     x=d[kind];y=r[kind];v=x-x.mean(0);w=y-y.mean(0);ff=fidelity(w,v)
     cross.append({'model':m,'horizon':h,'start':s,'kind':kind,'color_offset_energy':float(np.sum((x.mean(0)-y.mean(0))**2)),'color_relative_effect_error':ratio(energy(w-v),.5*(energy(w)+energy(v))),'paired_effect_cosine':ff['response_cosine'],'valid_cosines':ff['valid_cosines']})
   for fold,held in enumerate(folds):
    fit=[s for s in range(15) if s not in held];effect={}
    for kind,key in [('actual','y'),('pred','p')]:
     x=np.concatenate([data['default'][s][key]-data['default'][s][key].mean(0) for s in fit]);effect[kind]=basis(x,False);b=effect[kind]
     spectra.append({'model':m,'horizon':h,'fold':fold,'kind':kind,'rank':b['rank'],'erank':b['erank'],'variance':b['variance'],'eigenvalues':b['w'].tolist()});basispacked[f'{m}_h{h}_f{fold}_{kind}']=b['u'][:,:128]
    for c in ['default','redBlock']:
     for s in held:
      a=data[c][s];p,y,g,z=[a[k] for k in ['p','y','g','source']];b=banks[h,s];dy=y-y.mean(0);dp=p-p.mean(0);fid=fidelity(p,y);delta=p-z;err=p-y;pg=p-g;yg=y-g
      base={'model':m,'horizon':h,'color':c,'start':s,'fold':fold,'phase':b['phase']}
      native=mean_sq(pg)+a['prop'];parity['native']=max(parity['native'],float(np.max(abs(native-a['native']))));assert np.allclose(native,a['native'],rtol=1e-5,atol=1e-5)
      fullerr=energy(err)/384;copyerr=energy(z-y)/384
      for k in KS:
       u=state['u'][:,:k];parity['orthogonality']=max(parity['orthogonality'],float(np.max(abs(u.T@u-np.eye(k)))))
       caps={}
       for kind,bb in [('state',state),*effect.items()]:
        uk=bb['u'][:,:min(k,bb['rank'])];caps[f'actual_in_{kind}']=ratio(energy(dy@uk),energy(dy));caps[f'pred_in_{kind}']=ratio(energy(dp@uk),energy(dp));caps[f'{kind}_rank']=bb['rank'];caps[f'{kind}_erank']=bb['erank'];caps[f'{kind}_gap']=gap(bb,k)
       rows.append(base|{'k':k,**caps,'state_variance_fraction':ratio(state['w'][:k].sum(),state['variance']),'overlap_state_actual':overlap(state,effect['actual'],k),'overlap_state_pred':overlap(state,effect['pred'],k),'overlap_actual_pred':overlap(effect['actual'],effect['pred'],k),**fid,'prediction_mse':fullerr,'prediction_over_copy':ratio(fullerr,copyerr),'prediction_over_target_variance':ratio(fullerr,energy(dy)/384)})
      pools=[('all32',np.ones(32,bool))]+([('goal_excluded31',b['T']>1e-10)] if h==3 else [])
      def score(stage,variant,k,seed,cost):
       for pool,mask in pools:
        choices.append(base|{'stage':stage,'variant':variant,'k':k,'seed':seed,'pool':pool,**quality(cost[mask],b['T'][mask],b['success'][mask],b['agent'][mask],b['block'][mask])})
      for v,cost in [('full_native',native),('full_visual',mean_sq(pg)),('proprio_only',a['prop']),('actual_native',mean_sq(yg)+a['actual_prop'])]:score('3A',v,384,0,cost)
      def intervene(v,k,seed,q,matching='not_applicable',scale=1.):
       pe=z+q;visual=mean_sq(pe-g);score('3B',v+'_native',k,seed,visual+a['prop']);score('3B',v+'_visual',k,seed,visual)
       mse=energy(pe-y)/384;erow=base|{'stage':'3B','variant':v,'k':k,'seed':seed,'mse':mse,'over_copy':ratio(mse,copyerr),'increment_kept_energy':energy(q),'increment_removed_energy':energy(delta-q),'action_effect_kept_energy':energy(q-q.mean(0)),'action_effect_removed_energy':energy((delta-q)-(delta-q).mean(0)),'matching':matching,'scale':scale}
       costrows.append(erow)
       if probe is not None:
        mu,sc,bias,coef=probe;yp=(pe-mu)/sc@coef+bias;truth=b['end'];xy=((yp[:,:2]-truth[:,2:4])**2).sum(1);ang=abs(wrap(np.arctan2(yp[:,2],yp[:,3])-truth[:,4]));physicalerrors.append(base|{'variant':v,'k':k,'seed':seed,'block_xy_mse_px2':float(xy.mean()),'block_angle_mae_deg':float(np.degrees(ang).mean()),'cohort':'864train_default_alpha1','n':32})
      if h==1:
       parity['full_increment']=max(parity['full_increment'],float(np.max(abs(z+delta-p))));intervene('full',384,0,delta);intervene('copy',0,0,np.zeros_like(delta))
       score('3B','proprio_only',0,0,a['prop'])
      for k in KS:
       u=state['u'][:,:k];te=project(err,u);tg=project(pg,u);ty=project(yg,u);topdelta=project(delta,u);taildelta=delta-topdelta
       parity['error']=max(parity['error'],abs(energy(err)-energy(te)-energy(err-te)))
       parity['goal']=max(parity['goal'],float(np.max(abs(mean_sq(pg)-mean_sq(tg)-mean_sq(pg-tg)))))
       costrows.append(base|{'stage':'3A','variant':'state_metric','k':k,'seed':0,'prediction_full_mse':fullerr,'prediction_top_mse':energy(te)/384,'prediction_tail_mse':energy(err-te)/384,'predicted_visual_goal_full':float(mean_sq(pg).mean()),'predicted_visual_goal_top':float(mean_sq(tg).mean()),'predicted_visual_goal_tail':float(mean_sq(pg-tg).mean()),'predicted_proprio_goal':float(a['prop'].mean()),'actual_visual_goal_full':float(mean_sq(yg).mean()),'actual_visual_goal_top':float(mean_sq(ty).mean()),'actual_visual_goal_tail':float(mean_sq(yg-ty).mean()),'actual_proprio_goal':float(a['actual_prop'].mean())})
       for v,vc in [('top',mean_sq(tg)),('tail',mean_sq(pg-tg))]:
        score('3A',v+'_visual',k,0,vc);score('3A',v+'_native',k,0,vc+a['prop'])
       if h==1:intervene('top',k,0,topdelta);intervene('tail',k,0,taildelta)
       for seed in SEEDS:
        ru=rnd[seed][:,:k];rp=project(pg,ru);rd=project(delta,ru)
        for v,vc in [('random_top',mean_sq(rp)),('random_tail',mean_sq(pg-rp))]:score('3A',v+'_native',k,seed,vc+a['prop'])
        if h==1:
         for v,q,target in [('random_top',rd,topdelta),('random_tail',delta-rd,taildelta)]:
          intervene(v,k,seed,q)
          e=energy(q);targete=energy(target)
          if e>1e-20:sc=np.sqrt(targete/e);intervene(v+'_energy_matched',k,seed,q*sc,'exact_per_start_increment_energy',float(sc))
          else:costrows.append(base|{'stage':'3B','variant':v+'_energy_matched','k':k,'seed':seed,'matching':'unsupported_zero_random_energy'})
   print(m,'H',h,'done',round(time.time()-begin,1),flush=True)
  # end horizons
 save(R/'subspace_spectra.json',spectra);np.savez_compressed(R/'bases_private.npz',**basispacked)
 write('subspace_energy_overlap.csv',rows);write('projection_error_cost.csv',costrows);write('cross_color_response.csv',cross);write('intervention_physical_probe.csv',physicalerrors)
 qdf=write('projection_candidate_quality.csv',choices)
 with open(R/'projection_candidate_quality.csv','rb') as src,gzip.open(R/'projection_candidate_quality.csv.gz','wb') as dst:shutil.copyfileobj(src,dst)
 save(R/'validation.json',{'parity_max_absolute_error':parity,'physical_bank_hashes_verified':30,'cached_endpoint_hashes':540,'state_cohort_equal':True,'random_basis_seeds':SEEDS,'full_replay_render_validation_reused':str(OLD/'artifact_validation.json'),'n':15,'h1_feasible':sum(any(banks[1,s]['success']) for s in range(15)),'h3_goal_excluded_feasible':sum(any(banks[3,s]['success'][1:]) for s in range(15))})
 manifest['duration_seconds']=time.time()-begin;save(R/'subspace_manifest.json',manifest)
 print('COMPLETE',time.time()-begin,flush=True)
if __name__=='__main__':main()
