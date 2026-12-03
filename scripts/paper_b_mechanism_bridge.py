"""CPU-only original-predictor candidate bridge; separate from frozen fresh fits."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='2'
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from paper_b_frozen_mechanism import sha,csvwrite,dump

def agreement(x,y):
    i,j=np.triu_indices(len(x),1);dx=x[i]-x[j];dy=y[i]-y[j]
    tx=1e-10*max(1,np.max(abs(x)));ty=1e-10*max(1,np.max(abs(y)));valid=abs(dy)>ty
    if not valid.any():return float('nan')
    score=np.where(abs(dx)<=tx,.5,(np.sign(dx)==np.sign(dy)).astype(float))
    return score[valid].mean()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--analysis-root',type=Path,required=True);p.add_argument('--factorial-root',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    public=Path(__file__).resolve().parents[1]/'docs/research/subspace_geometry_followup_2026-12-02';sys.path.insert(0,str(public));from metrics import elite_weights,fidelity,wrap
    old=json.loads((public/'subspace_manifest.json').read_text());models=['D7','S7','C7','S0','C6','D6','C4','C5'];cache_root=a.analysis_root/'reports/mechanism_analysis_20261202_v1';files={};rows=[];responses=[];cross=[];per_action=[];maxparity=0.
    if a.dry_run:print(json.dumps(dict(models=models,starts=15,candidates=32,horizons=[1,3],gpu=False,fresh_predictors=False,D0_bank='absent; retained in baseline references only')));return
    for h in [1,3]:
        for start in range(15):
            path=a.factorial_root/f'transition_geometry_followup/20261201_v2/full_h{h}/bank/start_{start:03d}.npz';assert sha(path)==old['hashes'][str(path)];files[str(path)]=sha(path)
            with np.load(path) as src:b={k:src[k] for k in ['end','start','goal_state','contact']}
            meta=json.loads(path.with_suffix('.json').read_text());phase='contact' if meta['previous_contact'] else 'near' if meta['actual_start_gap']<20 else 'free'
            end=b['end'];goal=b['goal_state'];angle=wrap(end[:,4]-goal[4]);physical=np.sum((end[:,:4]-goal[:4])**2,1)/400+(angle/(np.pi/9))**2
            success=(np.sum((end[:,:4]-goal[:4])**2,1)<400)&(abs(angle)<np.pi/9);mask=np.arange(32)>0 if h==3 else np.ones(32,bool)
            if h==3:assert np.flatnonzero(physical<=1e-10).tolist()==[0]
            for model in models:
                colors={}
                for color in ['default','redBlock']:
                    root=cache_root/'p3_candidates' if model in ['C4','D6'] else cache_root
                    path=root/'cache'/f'{model}_h{h}_start_{start:03d}_{color}.npz';assert sha(path)==old['hashes'][str(path)];files[str(path)]=sha(path);z=dict(np.load(path));colors[color]=z
                    ident=dict(model=model,horizon=h,start=start,color=color,phase=phase,episode=meta['episode'],feasible=bool(success[mask].any()))
                    pred,real,g=[z[k].astype(float) for k in ['p','y','g']];costs={}
                    for path_name,ix in [('native',slice(None)),('visual',slice(0,384)),('proprio',slice(384,None))]:
                        pp=np.sum((pred[:,ix]-g[:,ix])**2,1);rr=np.sum((real[:,ix]-g[:,ix])**2,1)
                        if path_name=='native':
                            maxparity=max(maxparity,float(np.max(abs(pp-z['native_P']))));np.testing.assert_allclose(pp,z['native_P'],atol=1e-5,rtol=1e-5)
                        for kind,cost in [('predicted',pp),('realized',rr)]:
                            w=elite_weights(cost[mask],5);reg=float(w@physical[mask]-np.sort(physical[mask])[:5].mean())
                            rows.append(ident|dict(pathway=path_name,source=kind,pool='goal_excluded31' if h==3 else 'all32',top5_regret=reg,top5_success=float(w@success[mask]),agreement_with_physics=agreement(cost[mask],physical[mask]),predicted_realized_agreement=agreement(pp[mask],rr[mask])))
                    # Native visual scaling cancels ratios and cosines. Actual energy is in visual-MSE coordinates.
                    py=pred[:,:384]-pred[:,:384].mean(0);yy=real[:,:384]-real[:,:384].mean(0)
                    for label,sub in [('all',np.ones(32,bool)),('contact',b['contact'].any(1)),('no_contact',~b['contact'].any(1))]:
                        if not sub.any():continue
                        x=py[sub];y=yy[sub];nx=np.linalg.norm(x,axis=1);ny=np.linalg.norm(y,axis=1);threshold=max(1e-10,1e-8*np.sqrt(max(np.mean(nx*nx),np.mean(ny*ny))));valid=(nx>threshold)&(ny>threshold)
                        responses.append(ident|dict(stratum=label,candidates=int(sub.sum()),actual_energy=float(np.mean(np.sum(y*y,1))),predicted_energy=float(np.mean(np.sum(x*x,1))),error_energy=float(np.mean(np.sum((x-y)**2,1))),valid_cosines=int(valid.sum()),cosine_norm_threshold=threshold,response_cosine=float(np.mean(np.sum(x[valid]*y[valid],1)/(nx[valid]*ny[valid]))) if valid.any() else None,amplitude_ratio=float(np.sqrt(np.sum(x*x)/np.sum(y*y))) if np.sum(y*y)>1e-20 else None,response_nse=float(np.sum((x-y)**2)/np.sum(y*y)) if np.sum(y*y)>1e-20 else None,center='all32 candidate mean, retained for strata'))
                    nx=np.linalg.norm(py,axis=1);ny=np.linalg.norm(yy,axis=1);eps=max(1e-10,1e-8*np.sqrt(max(np.mean(nx*nx),np.mean(ny*ny))))
                    for action in range(32):
                        valid=nx[action]>eps and ny[action]>eps
                        per_action.append(ident|dict(candidate=action,contact=bool(b['contact'][action].any()),actual_norm=ny[action],predicted_norm=nx[action],cosine=float(py[action]@yy[action]/(nx[action]*ny[action])) if valid else None,amplitude_ratio=float(nx[action]/ny[action]) if ny[action]>eps else None,valid_cosine=bool(valid),threshold=eps,block_translation_px=float(np.linalg.norm(end[action,2:4]-b['start'][action,2:4])),block_rotation_rad=float(wrap(end[action,4]-b['start'][action,4]))))
                for kind in ['p','y']:
                    d=colors['default'][kind][:,:384].astype(float);r=colors['redBlock'][kind][:,:384].astype(float);f=fidelity(r,d)
                    cross.append(dict(model=model,horizon=h,start=start,kind=kind,paired_response_cosine=f['response_cosine'],paired_response_nse=f['response_nrmse2'],translation_energy=np.sum((d.mean(0)-r.mean(0))**2)))
    csvwrite(a.output_root/'per_action_response.csv',per_action);csvwrite(a.output_root/'planning_bridge.csv',rows);csvwrite(a.output_root/'original_action_response.csv',responses);csvwrite(a.output_root/'cross_color_response.csv',cross)
    summaries=[];rng=np.random.default_rng(20261262);draw=rng.integers(15,size=(2000,15))
    for model in models:
        for h in [1,3]:
            for c in ['default','redBlock']:
                for pathway in ['native','visual','proprio']:
                    sub=[r for r in rows if r['model']==model and r['horizon']==h and r['color']==c and r['pathway']==pathway]
                    d={k:np.array([r['top5_regret'] for r in sub if r['source']==k]) for k in ['predicted','realized']};assert all(len(v)==15 for v in d.values())
                    for name,v in [('predicted_regret',d['predicted']),('realized_regret',d['realized']),('predicted_minus_realized',d['predicted']-d['realized'])]:
                        lo,hi=np.percentile(v[draw].mean(1),[2.5,97.5]);summaries.append(dict(model=model,horizon=h,color=c,pathway=pathway,metric=name,mean=v.mean(),ci_low=lo,ci_high=hi,starts=15))
    csvwrite(a.output_root/'bridge_summary.csv',summaries)
    # Keep source subspace-overlap estimates as separate metrics; no recomputation of equivalent interventions.
    selected=[]
    with (public/'geometry_summary.csv').open() as f:
        for r in csv.DictReader(f):
            if r['model'] in models and r['k']=='16':selected.append(r)
    csvwrite(a.output_root/'reused_geometry_k16.csv',selected)
    dump(a.output_root/'bridge_manifest.json',dict(script_sha256=sha(__file__),metric_source_sha256=sha(public/'metrics.py'),subspace_manifest_sha256=sha(public/'subspace_manifest.json'),geometry_summary_sha256=sha(public/'geometry_summary.csv'),files=files,checkpoint_identities={m:old['checkpoints'][m] for m in models},native_cost_parity_max_abs=maxparity,bootstrap_seed=20261262,bootstrap_draws=2000,D0_candidate_bank='not available in audited cache; no substitution',fresh_predictor_bank='missing; original predictors only',physical_score='sum agent/block XY squared distances /400 + wrapped block-angle squared /(pi/9)^2',contact='actual contact at any physical step of candidate branch; descriptive, not source-state randomized strata'))
if __name__=='__main__':main()
