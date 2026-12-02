"""CPU head/tail metric selection with held-out starts and fixed proprio controls."""
from pathlib import Path
import sys,json,hashlib,itertools,time
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent;OLD=R.parent/'subspace_geometry_followup_20261202';P1=R.parent/'mechanism_analysis_20261202_v1';sys.path.insert(0,str(OLD))
from metrics import elite_weights,wrap
O=Path('/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16');KS=[4,8,16,32,64,128];ALPHAS=np.arange(9)/8;BASES=['state','actual','pred'];WAYS=['visual_only','raw_native','calibrated_native'];MODELS=['C4','C5','C6','C7','D6','D7','S0','C0','S7'];COLORS=['default','redBlock'];HORIZONS=[3,1];NAMES=['top5_regret','top5_success','top1_regret','top5_agent_cost','top5_block_cost']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,default=lambda z:float(z)))
def stats(cost,b,mask):
 cost=cost[mask];t=b['T'][mask];w=elite_weights(cost,5);w1=elite_weights(cost,1)
 return np.array([w@t-np.sort(t)[:5].mean(),w@b['success'][mask],w1@t-t.min(),w@b['agent'][mask],w@b['block'][mask]])
def weighted_score(top,tail,prop,alpha,fit_top,fit_tail,way):
 if way=='visual_only':return 2*alpha*top+2*(1-alpha)*tail,2.
 if way=='raw_native':return 2*alpha*top+2*(1-alpha)*tail+prop,2.
 den=alpha*fit_top+(1-alpha)*fit_tail
 if den<=1e-20:return np.full_like(top,np.nan),np.nan
 gain=(fit_top+fit_tail)/den;return gain*(alpha*top+(1-alpha)*tail)+prop,gain

def choose(losses,configs,fit):
 mean=losses[:,fit].mean(1);best=np.min(mean);ix=np.where(np.isclose(mean,best,atol=1e-10,rtol=0))[0]
 # Deterministic preference for native weight, state basis and k16 when objectives tie.
 return min(ix,key=lambda i:(abs(configs[i][2]-.5),configs[i][0]!=0,abs(KS[configs[i][1]]-16),i))

def main():
 start=time.time();old=json.loads((OLD/'subspace_manifest.json').read_text());folds=old['fold_test_start_ids'];bs=np.load(OLD/'bases_private.npz');banks={};manifest={'source_manifest':str(OLD/'subspace_manifest.json'),'source_sha256':sha(OLD/'subspace_manifest.json'),'basis_sha256':sha(OLD/'bases_private.npz'),'k':KS,'alpha_head':ALPHAS.tolist(),'bases':BASES,'models':MODELS,'folds':folds,'selection_color':'default only','selection_horizon':3,'selection_metric':'mean top5 physical proxy regret','bootstrap_seed':20261228,'bootstrap_draws':10000,'code_sha256':sha(__file__),'hashes':{}}
 for h in HORIZONS:
  for s in range(15):
   path=O/f'transition_geometry_followup/20261201_v2/full_h{h}/bank/start_{s:03d}.npz';assert sha(path)==old['hashes'][str(path)]
   with np.load(path) as a:
    end=a['end'];goal=a['goal_state'];agent=np.sum((end[:,:2]-goal[:2])**2,1)/400;block=np.sum((end[:,2:4]-goal[2:4])**2,1)/400+(wrap(end[:,4]-goal[4])/(np.pi/9))**2;t=agent+block;success=(np.sum((end[:,:4]-goal[:4])**2,1)<400)&(abs(wrap(end[:,4]-goal[4]))<np.pi/9)
   banks[h,s]={'T':t,'agent':agent,'block':block,'success':success,'mask':t>1e-10 if h==3 else np.ones(32,bool)}
   if h==3:assert np.where(~banks[h,s]['mask'])[0].tolist()==[0]
 configs=list(itertools.product(range(3),range(6),range(9)));configs=[(b,k,float(ALPHAS[a])) for b,k,a in configs];cfgindex={(b,k,a):i for i,(b,k,a) in enumerate(configs)};anchor=cfgindex[0,2,.5]
 boot=np.random.default_rng(20261228).integers(15,size=(10000,15));gridrows=[];selections=[];selectedrows=[];bands=[];calibrations=[];baseline_rows=[];parity=0.;summaries=[]
 for m in MODELS:
  data={}
  for h in HORIZONS:
   for c in COLORS:
    for s in range(15):
     p=(P1/'p3_candidates' if m in ['C4','D6'] else P1)/'cache'/f'{m}_h{h}_start_{s:03d}_{c}.npz';assert sha(p)==old['hashes'][str(p)];manifest['hashes'][str(p)]=sha(p)
     with np.load(p) as a:
      nv=int(a['nv']);assert nv==384;p0,y,g=[a[k][:,:384]*np.sqrt(384) for k in ['p','y','g']];prop=np.sum((a['p'][:,384:]-a['g'][:,384:])**2,1);native=a['native_P']
     data[h,c,s]={'pg':p0-g,'y':y,'p':p0,'prop':prop,'visual':np.mean((p0-g)**2,1),'native':native}
  # Scores include fit starts for selection; public grid contains held-out starts only.
  oof=np.full((3,2,2,len(configs),15,5),np.nan);policyvals={};gainvals={}
  for fi,held in enumerate(folds):
   fit=np.array([s for s in range(15) if s not in held]);vals=np.zeros((3,2,2,len(configs),15,5));gains={}
   for bi,kind in enumerate(BASES):
    u=bs[m+'_state'] if kind=='state' else bs[f'{m}_h3_f{fi}_{kind}'];projections={}
    for h in HORIZONS:
     for c in COLORS:
      for s in range(15):
       a=data[h,c,s];powers=np.cumsum((a['pg']@u)**2,axis=1)/384;projections[h,c,s]=powers
    for ki,k in enumerate(KS):
     fit_top=np.mean([projections[3,'default',s][banks[3,s]['mask'],k-1].mean() for s in fit]);fit_total=np.mean([data[3,'default',s]['visual'][banks[3,s]['mask']].mean() for s in fit]);fit_tail=max(0.,fit_total-fit_top)
     for alpha in ALPHAS:
      ix=cfgindex[bi,ki,float(alpha)]
      for wi,way in enumerate(WAYS):
       _,gain=weighted_score(np.array([fit_top]),np.array([fit_tail]),np.zeros(1),alpha,fit_top,fit_tail,way);gains[wi,ix]=gain
       calibrations.append(dict(model=m,fold=fi,basis=kind,k=k,head_dimension_fraction=k/384,alpha_head=alpha,way=way,gain=gain,fit_top_mean=fit_top,fit_tail_mean=fit_tail))
       for hi,h in enumerate(HORIZONS):
        for ci,c in enumerate(COLORS):
         for s in range(15):
          a=data[h,c,s];top=projections[h,c,s][:,k-1];tail=np.maximum(0.,a['visual']-top);cost,_=weighted_score(top,tail,a['prop'],alpha,fit_top,fit_tail,way)
          if alpha==.5 and way!='visual_only':parity=max(parity,float(np.max(abs(cost-a['native']))))
          vals[wi,hi,ci,ix,s]=stats(cost,banks[h,s],banks[h,s]['mask'])
     # OOF band fidelity/appearance energies, never inverse-map cross-model axes.
     for h in HORIZONS:
      for c in COLORS:
       for s in held:
        a=data[h,c,s];dy=a['y']-a['y'].mean(0);dp=a['p']-a['p'].mean(0);err=dp-dy;other=data[h,'default',s];shift=a['y']-other['y'];shift=shift-shift.mean(0)
        den=np.mean(np.sum(dy**2,1));predenergy=np.mean(np.sum(dp**2,1));error=np.mean(np.sum(err**2,1));ce=np.mean(np.sum(shift**2,1))
        for band in ['head','tail']:
         def part(x):
          e=np.mean(np.sum((x@u[:,:k])**2,1));return e if band=='head' else max(0.,np.mean(np.sum(x*x,1))-e)
         actual=part(dy);pe=part(dp);ee=part(err);cc=part(shift)
         bands.append(dict(model=m,fold=fi,horizon=h,color=c,start=s,basis=kind,k=k,band=band,actual_response_energy=actual,actual_fraction=actual/den if den>1e-20 else np.nan,predicted_response_energy=pe,response_error=ee,response_error_over_actual=ee/actual if actual>1e-20 else np.nan,color_effect_deformation_energy=cc,color_deformation_over_actual=cc/actual if actual>1e-20 else np.nan))
   oof[:,:,:,:,held,:]=vals[:,:,:,:,held,:]
   # Baselines and selected uniform-gain control use same default fit starts.
   uniform=np.zeros((7,2,2,15,5));gamma=[0.,.25,.5,1.,2.,4.,16.]
   for gi,g in enumerate(gamma):
    for hi,h in enumerate(HORIZONS):
     for ci,c in enumerate(COLORS):
      for s in range(15):
       a=data[h,c,s];uniform[gi,hi,ci,s]=stats(g*a['visual']+a['prop'],banks[h,s],banks[h,s]['mask'])
   gu=int(np.argmin(uniform[:,0,0,fit,0].mean(1)))
   for wi,way in enumerate(WAYS):
    ix=choose(vals[wi,0,0,:,:,0],configs,fit);delta=vals[wi,0,0,ix,fit,0]-vals[wi,0,0,anchor,fit,0];guard=ix if delta.mean()<-delta.std(ddof=1)/np.sqrt(len(fit)) else anchor
    for rule,j in [('erm',ix),('guard1se',guard)]:
     bi,ki,alpha=configs[j];selections.append(dict(model=m,fold=fi,way=way,rule=rule,basis=BASES[bi],k=KS[ki],alpha_head=alpha,tail_to_head_ratio=(1-alpha)/alpha if alpha else 'infinite',gain=gains[wi,j],fit_top5_regret=float(vals[wi,0,0,j,fit,0].mean()),fit_baseline_regret=float(vals[wi,0,0,anchor,fit,0].mean()),fit_start_ids=fit.tolist(),held_out_start_ids=held))
     for hi,h in enumerate(HORIZONS):
      for ci,c in enumerate(COLORS):
       for s in held:
        selectedrows.append(dict(model=m,fold=fi,way=way,rule=rule,horizon=h,color=c,start=s,**dict(zip(NAMES,vals[wi,hi,ci,j,s])),baseline_top5_regret=float(vals[wi,hi,ci,anchor,s,0]),baseline_top5_success=float(vals[wi,hi,ci,anchor,s,1]),uniform_gain=float(gamma[gu]),uniform_gain_top5_regret=float(uniform[gu,hi,ci,s,0])))
   print(m,'fold',fi,'done',round(time.time()-start,1),flush=True)
  assert np.isfinite(oof).all()
  for wi,way in enumerate(WAYS):
   for hi,h in enumerate(HORIZONS):
    for ci,c in enumerate(COLORS):
     for j,(bi,ki,alpha) in enumerate(configs):
      a=oof[wi,hi,ci,j];gridrows.append(dict(model=m,way=way,horizon=h,color=c,basis=BASES[bi],k=KS[ki],head_dimension_fraction=KS[ki]/384,alpha_head=alpha,**dict(zip(NAMES,a.mean(0)))))
  np.savez_compressed(R/f'{m}_oof_private.npz',scores=oof,configs=np.array(configs))
 for name,rows in [('grid_summary.csv',gridrows),('selected_parameters.csv',selections),('selected_per_start.csv',selectedrows),('band_signals.csv',bands),('calibration.csv',calibrations)]:pd.DataFrame(rows).to_csv(R/name,index=False,lineterminator='\n')
 df=pd.DataFrame(selectedrows)
 for keys,a in df.groupby(['model','way','rule','horizon','color']):
  a=a.sort_values('start');assert len(a)==15
  for metric in ['top5_regret','top5_success','top1_regret','top5_agent_cost','top5_block_cost']:
   arr=a[metric].to_numpy();ci=np.percentile(arr[boot].mean(1),[2.5,97.5]);row=dict(zip(['model','way','rule','horizon','color'],keys))|dict(metric=metric,mean=float(arr.mean()),low=float(ci[0]),high=float(ci[1]))
   if metric in ['top5_regret','top5_success']:
    delta=arr-a['baseline_'+metric].to_numpy();low,high=np.percentile(delta[boot].mean(1),[2.5,97.5]);row.update(change_from_full=float(delta.mean()),change_low=float(low),change_high=float(high))
   if metric=='top5_regret':row['uniform_gain_control_mean']=float(a.uniform_gain_top5_regret.mean())
   summaries.append(row)
 pd.DataFrame(summaries).to_csv(R/'selection_summary.csv',index=False,lineterminator='\n');manifest['elapsed_seconds']=time.time()-start;manifest['native_parity_max_abs']=parity;assert parity<1e-5;save(R/'manifest.json',manifest);print('COMPLETE',time.time()-start,flush=True)
if __name__=='__main__':main()
