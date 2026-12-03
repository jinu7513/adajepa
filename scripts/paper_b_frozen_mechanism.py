"""Frozen-predictor error allocation on audited caches. Never uses CUDA or trains."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,csv,hashlib,json,time,sys
from pathlib import Path
import numpy as np
KS=[4,8,16,32,64,128]
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def dump(path,x):Path(path).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def csvwrite(path,rows):
    with Path(path).open('w') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def paired(a,b):
    for key in ['pairs','states','actions']:np.testing.assert_array_equal(a[key],b[key])
    np.testing.assert_array_equal(a['z'][...,384:],b['z'][...,384:])
def pca(x):
    x=x-x.mean(0);v,u=np.linalg.eigh(x.T@x/len(x));u=u[:,::-1];v=np.maximum(v[::-1],0)
    np.testing.assert_allclose(u.T@u,np.eye(x.shape[1]),atol=1e-10)
    return u,v

def physical_terms(error,actual,truth,probe):
    w=probe['coef'][:,2:4].T/float(probe['scale'])
    floor=(actual-probe['mean'])/float(probe['scale'])@probe['coef'][:,2:4]+probe['bias'][2:4]-truth
    we=error@w.T
    return {'weighted_sq':np.sum(we**2,1),'floor_sq':np.sum(floor**2,1),'cross':2*np.sum(we*floor,1),'physical_sq':np.sum((we+floor)**2,1)},w

def ratio(a,b):return float(a/b) if b>1e-20 else None

def audit(args):
    root=args.input_root;cm=json.loads((root/'cache_manifest.json').read_text());marker=json.loads((root/'cache_complete.json').read_text())
    assert marker['manifest_sha256']==sha(root/'cache_manifest.json')
    rows=[];files={};reference={};split_members={}
    for encoder in ['C6','C7']:
        cp=cm['encoder_checkpoints'][encoder];assert sha(cp['path'])==cp['sha256']
        for split,colors in [('train',['default','blue','green']),('val',['default','blue','green','redBlock'])]:
            for color in colors:
                p=root/'cache'/f'{encoder}_{split}_{color}.npz';digest=sha(p);assert digest==cm['files'][str(p)]
                files[str(p)]=digest
                a=dict(np.load(p));assert np.isfinite(a['z']).all()
                if split not in reference:reference[split]=a
                paired(a,reference[split]);split_members[split]={'windows':len(a['pairs']),'trajectories':len(np.unique(a['pairs'][:,0])),'pairs_sha256':hashlib.sha256(a['pairs'].tobytes()).hexdigest()}
        train=reference['train'] if encoder=='C6' else dict(np.load(root/'cache'/f'{encoder}_train_default.npz'))
        probe=dict(np.load(root/'cache'/f'{encoder}_physical_probe.npz'))
        x=train['z'][:,3,:384].astype(float);state=train['states'][:,3];y=np.c_[state[:,:4],np.sin(state[:,4]),np.cos(state[:,4])]
        mu=x.mean(0);scale=max(np.sqrt(np.mean((x-mu)**2)),1e-6);xx=(x-mu)/scale
        coef=np.linalg.solve(xx.T@xx+np.eye(384),xx.T@(y-y.mean(0)))
        np.testing.assert_allclose(probe['mean'],mu,atol=1e-10);np.testing.assert_allclose(probe['coef'],coef,atol=1e-8)
        files[str(root/'cache'/f'{encoder}_physical_probe.npz')]=sha(root/'cache'/f'{encoder}_physical_probe.npz')
        for mode in ['direct','residual']:
            for seed in range(3):
                fit=root/'fits'/f'{encoder}_{mode}_seed{seed}';done=json.loads((fit/'complete.json').read_text());protocol=json.loads((fit/'protocol.json').read_text())
                assert done['steps']==10000 and done['state']=='complete' and sha(fit/'checkpoint_latest.pt')==done['checkpoint_sha256']
                assert protocol['cache_manifest_sha256']==sha(root/'cache_manifest.json')
                rows.append(dict(encoder=encoder,mode=mode,seed=seed,encoder_checkpoint=cp['path'],encoder_sha256=cp['sha256'],predictor_checkpoint=str(fit/'predictor_step10000.pt'),predictor_sha256=sha(fit/'predictor_step10000.pt'),completion_sha256=sha(fit/'complete.json'),initial_hash=done['initial_predictor_hash'],schedule_hash=done['batch_schedule_digest'],readout_sha256=files[str(root/'cache'/f'{encoder}_physical_probe.npz')],metrics_sha256=sha(fit/'metrics.json'),protocol_sha256=sha(fit/'protocol.json'),code_sha256=protocol['code_sha256'],steps=10000,history=3,frameskip=5,horizon=1,readout_split='TRAIN/default',red_role='evaluation only',cache_endpoints='actual only; predictions reconstructed separately'))
    for seed in range(3):
        rr=[r for r in rows if r['seed']==seed];assert len({r['initial_hash'] for r in rr})==len({r['schedule_hash'] for r in rr})==1
    args.output_root.mkdir(parents=True,exist_ok=True);csvwrite(args.output_root/'provenance.csv',rows)
    manifest=dict(cache_manifest_sha256=sha(root/'cache_manifest.json'),cache_protocol=cm,files=files,splits=split_members,script_sha256=sha(__file__),source_root=str(args.source_root),source_vit_sha256=sha(args.source_root/'models/vit.py'),fit_rows=rows,checks={'paired_inputs':'passed','readout_reconstruction':'passed','same_seed_initialization_and_schedule':'passed'},prediction_endpoint_cache='not present in original fits',cpu_limit_seconds=args.max_seconds)
    dump(args.output_root/'audit.json',manifest)
    return rows,manifest

def infer(args,rows):
    import torch,hydra
    from omegaconf import OmegaConf
    sys.path.insert(0,str(args.source_root));torch.set_num_threads(2);torch.set_num_interop_threads(2)
    args.private_root.mkdir(parents=True,exist_ok=True);started=time.monotonic();records=[];pilot=None
    for row in rows:
        cfg=OmegaConf.load(Path(row['encoder_checkpoint']).parents[1]/'hydra.yaml')
        net=hydra.utils.instantiate(cfg.predictor,num_patches=1,num_frames=3,dim=404).cpu().eval()
        payload=torch.load(row['predictor_checkpoint'],map_location='cpu',weights_only=False);assert payload['step']==10000
        net.load_state_dict(payload['predictor']);net.requires_grad_(False)
        for color in ['default','redBlock']:
            key=f"{row['encoder']}_{row['mode']}_seed{row['seed']}_{color}"
            dest=args.private_root/(key+'.npz');meta=dest.with_suffix('.json')
            identity=dict(predictor_sha256=row['predictor_sha256'],input_sha256=sha(args.input_root/'cache'/f"{row['encoder']}_val_{color}.npz"),precision='CPU float32',code_sha256=sha(__file__))
            if dest.exists():
                old=json.loads(meta.read_text());assert old['identity']==identity and old['sha256']==sha(dest);records.append(old);continue
            a=dict(np.load(args.input_root/'cache'/f"{row['encoder']}_val_{color}.npz"));z=torch.from_numpy(a['z']).float();pred=[];wrong=[]
            with torch.inference_mode():
                for i in range(0,len(z),64):
                    if time.monotonic()-started>args.max_seconds:raise RuntimeError('CPU inference wall limit reached; partial new outputs preserved')
                    t=time.monotonic();x=z[i:i+64,:3];p=net(x)
                    if row['mode']=='residual':p=torch.cat([p[...,:394]+x[...,:394],p[...,394:]],-1)
                    pred.append(p[...,:394].numpy())
                    # Original negative control: roll last-slot action across the entire val cohort.
                    w=x.clone();ix=(torch.arange(i,min(i+64,len(z)))+1)%len(z);w[:,-1,394:]=z[ix,2,394:];q=net(w)
                    if row['mode']=='residual':q=torch.cat([q[...,:394]+w[...,:394],q[...,394:]],-1)
                    wrong.append(q[:,-1,:394].numpy())
                    if pilot is None:
                        pilot=time.monotonic()-t;estimate=pilot*(1024/64)*24
                        dump(args.output_root/'cpu_pilot.json',dict(seconds_64_two_forwards=pilot,estimated_total_inference_seconds=estimate,limit_seconds=args.max_seconds,threads=2,precision='float32',device='cpu'))
                        print('CPU pilot',pilot,'projected seconds',estimate,flush=True)
                        if estimate>args.max_seconds:raise RuntimeError('Pilot projects beyond authorized 900s; no full inference')
            np.savez_compressed(dest,pred=np.concatenate(pred),shuffled=np.concatenate(wrong),pairs=a['pairs'])
            item=dict(identity=identity,path=str(dest),sha256=sha(dest));dump(meta,item);records.append(item)
            print(key,'cached',round(time.monotonic()-started,1),flush=True)
        del net,payload
    dump(args.output_root/'inference_manifest.json',dict(records=records,elapsed_seconds=time.monotonic()-started,torch_version=torch.__version__,device='cpu',threads=2,precision='float32'))

def analyze(args,rows):
    summaries=[];bands=[];pcs=[];svds=[];parity=[];contrasts=[];slots=[];private={};bases={}
    for encoder in ['C6','C7']:
        train=np.load(args.input_root/'cache'/f'{encoder}_train_default.npz');u,power=pca(train['z'][:,3,:384].astype(float));bases[encoder]=dict(power=power.tolist())
        probe=dict(np.load(args.input_root/'cache'/f'{encoder}_physical_probe.npz'))
        for color in ['default','redBlock']:
            a=dict(np.load(args.input_root/'cache'/f'{encoder}_val_{color}.npz'));actual=a['z'][:,3,:384].astype(float);cur=a['z'][:,2,:384].astype(float);delta=actual-cur;copy=np.sum(delta**2,1);truth=a['states'][:,3,2:4]
            ep=a['pairs'][:,0];episodes=np.unique(ep);rng=np.random.default_rng(20261261);boot=[np.concatenate([np.flatnonzero(ep==e) for e in rng.choice(episodes,len(episodes),replace=True)]) for _ in range(2000)]
            motion=a['states'][:,3,2:4]-a['states'][:,2,2:4];angle=a['states'][:,3,4]-a['states'][:,2,4];angle=np.arctan2(np.sin(angle),np.cos(angle));moving=(np.linalg.norm(motion,axis=1)>=2)|(np.abs(angle)>=.02)
            masks={'all':np.ones(len(ep),bool),'moving':moving,'near_stationary':~moving}
            data={}
            for row in [r for r in rows if r['encoder']==encoder]:
                key=f"{encoder}_{row['mode']}_seed{row['seed']}_{color}";p=dict(np.load(args.private_root/(key+'.npz')));np.testing.assert_array_equal(p['pairs'],a['pairs'])
                pred=p['pred'][:,-1,:384].astype(float);error=pred-actual;e2=np.sum(error**2,1);terms,w=physical_terms(error,actual,truth,probe)
                np.testing.assert_allclose(terms['physical_sq'],terms['floor_sq']+terms['weighted_sq']+terms['cross'],rtol=1e-10,atol=1e-8)
                _,s,vt=np.linalg.svd(w,full_matrices=False);sensitive=(error@vt.T)**2*s*s;np.testing.assert_allclose(sensitive.sum(1),terms['weighted_sq'],rtol=1e-10,atol=1e-8)
                e_pc=(error@u)**2;d_pc=(delta@u)**2;np.testing.assert_allclose(e_pc.sum(1),e2,rtol=1e-10,atol=1e-10)
                ident=dict(encoder=encoder,mode=row['mode'],seed=row['seed'],color=color,horizon=1)
                hist=json.loads((args.input_root/'fits'/f"{encoder}_{row['mode']}_seed{row['seed']}"/'metrics.json').read_text());ref=next(r for r in hist if r['step']==10000 and r['color']==color)
                now={'visual_over_copy':e2.mean()/copy.mean(),'block_xy_rmse_px':np.sqrt(terms['physical_sq'].mean()),'shuffled_visual_over_copy':np.mean(np.sum((p['shuffled'][:,:384]-actual)**2,1))/copy.mean()}
                for metric,value in now.items():parity.append(ident|dict(metric=metric,cpu_fp32=value,original_cuda_bf16=ref[metric],absolute_difference=value-ref[metric],relative_difference=(value-ref[metric])/ref[metric]))
                for label,mask in masks.items():
                    assert mask.any()
                    summaries.append(ident|dict(stratum=label,windows=int(mask.sum()),trajectories=len(np.unique(ep[mask])),latent_squared_norm=e2[mask].mean(),latent_coordinate_mse=e2[mask].mean()/384,copy_squared_norm=copy[mask].mean(),prediction_over_copy=ratio(e2[mask].mean(),copy[mask].mean()),weighted_mse=terms['weighted_sq'][mask].mean(),weighted_rmse=np.sqrt(terms['weighted_sq'][mask].mean()),floor_mse=terms['floor_sq'][mask].mean(),floor_rmse=np.sqrt(terms['floor_sq'][mask].mean()),cross_term=terms['cross'][mask].mean(),physical_mse=terms['physical_sq'][mask].mean(),physical_rmse=np.sqrt(terms['physical_sq'][mask].mean()),shuffled_over_copy=ratio(np.mean(np.sum((p['shuffled'][mask,:384]-actual[mask])**2,1)),copy[mask].mean())))
                data[row['mode'],row['seed']]={'latent_sq':e2,'copy_sq':copy,**terms}
                for k in KS:
                    head=e_pc[:,:k].sum(1);tail=e_pc[:,k:].sum(1);dh=d_pc[:,:k].sum(1);dt=d_pc[:,k:].sum(1)
                    np.testing.assert_allclose(head+tail,e2,rtol=1e-10,atol=1e-10)
                    for band,en,den in [('head',head,dh),('tail',tail,dt)]:
                        bands.append(ident|dict(k=k,band=band,error_squared_norm=en.mean(),copy_squared_norm=den.mean(),error_fraction=ratio(en.sum(),e2.sum()),transition_fraction=ratio(den.sum(),copy.sum()),prediction_over_copy=ratio(en.sum(),den.sum()),denominator_defined=bool(den.sum()>1e-20),state_variance_fraction=power[:k].sum()/power.sum()))
                        data[row['mode'],row['seed']][f'{band}{k}_sq']=en
                for j in range(384):pcs.append(ident|dict(pc=j+1,error_energy=e_pc[:,j].mean(),transition_energy=d_pc[:,j].mean(),train_variance=power[j],prediction_over_copy=ratio(e_pc[:,j].sum(),d_pc[:,j].sum())))
                for j in range(2):svds.append(ident|dict(direction=j+1,singular_value=s[j],latent_error_along_direction=np.mean((error@vt[j])**2),weighted_error_energy=sensitive[:,j].mean()))
                for slot in range(3):
                    es=p['pred'][:,slot,:384].astype(float)-a['z'][:,slot+1,:384];ts,_=physical_terms(es,a['z'][:,slot+1,:384],a['states'][:,slot+1,2:4],probe)
                    slots.append(ident|dict(teacher_forced_slot=slot,latent_squared_norm=np.mean(np.sum(es**2,1)),weighted_mse=ts['weighted_sq'].mean(),physical_mse=ts['physical_sq'].mean(),readout_note='same TRAIN endpoint decoder; earlier slots are descriptive distribution shifts'))
                private[key+'__error']=error;private[key+'__pairs']=ep
            for seed in range(3):
                d=data['direct',seed];r=data['residual',seed]
                for metric in d:
                    diff=r[metric]-d[metric];bs=np.array([diff[ix].mean() for ix in boot]);lo,hi=np.percentile(bs,[2.5,97.5]);contrasts.append(dict(encoder=encoder,seed=seed,color=color,horizon=1,metric=metric,direct=d[metric].mean(),residual=r[metric].mean(),difference=diff.mean(),ci_low=lo,ci_high=hi,trajectories=len(episodes),bootstrap='paired trajectory; conditional on fixed fitted models'))
    for name,values in [('results',summaries),('head_tail',bands),('per_pc',pcs),('sensitive_directions',svds),('precision_parity',parity),('paired_contrasts',contrasts),('teacher_forced_slots',slots)]:csvwrite(args.output_root/(name+'.csv'),values)
    dump(args.output_root/'pca_spectra.json',bases);np.savez_compressed(args.private_root/'errors_private.npz',**private)
    dump(args.output_root/'analysis_checks.json',dict(pca_orthogonality='passed',head_tail_additivity='passed',svd_weighted_additivity='passed',physical_cross_term_identity='passed',paired_identifiers='passed',max_precision_relative_difference=max(abs(r['relative_difference']) for r in parity),bootstrap_draws=2000,bootstrap_seed=20261261,errors_sha256=sha(args.private_root/'errors_private.npz')))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-root',type=Path,required=True,help='Existing frozen_predictor_2x2 directory')
    p.add_argument('--source-root',type=Path,required=True,help='Audited live PushT source for predictor architecture')
    p.add_argument('--output-root',type=Path,required=True,help='New lightweight evidence directory')
    p.add_argument('--private-root',type=Path,required=True,help='Separate predictions/errors directory outside Git')
    p.add_argument('--dry-run',action='store_true',help='Read-only inventory and resource estimate; writes nothing')
    p.add_argument('--stage',choices=['audit','infer','analyze','all'],default='audit')
    p.add_argument('--max-seconds',type=float,default=900,help='Authorized CPU inference wall limit (cannot exceed900)')
    args=p.parse_args();assert 0<args.max_seconds<=900
    if args.dry_run:
        print(json.dumps(dict(fits=len(list((args.input_root/'fits').glob('*/complete.json'))),validation_conditions=24,windows_per_condition=1024,prediction_slots=3,cpu_threads=2,gpu=False,training=False,max_inference_seconds=args.max_seconds,missing_original_artifacts=['per-window predicted endpoints','fresh-predictor matched counterfactual action banks'],output=str(args.output_root),private=str(args.private_root),estimate='64-window pilot gates full run; checkpoints loaded one at a time, under2GiB anticipated working memory'),indent=2));return
    if args.stage in ['audit','all']:rows,_=audit(args)
    else:rows=json.loads((args.output_root/'audit.json').read_text())['fit_rows']
    if args.stage in ['infer','all']:infer(args,rows)
    if args.stage in ['analyze','all']:analyze(args,rows)
if __name__=='__main__':main()
