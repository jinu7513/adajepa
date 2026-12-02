"""Wait for owned remeasurement jobs, re-decode cached outputs, export handoff."""
import argparse,json,time,shutil,zipfile
from pathlib import Path
import numpy as np
from scripts.adaptation_gain import save
from scripts.factorial16 import OUT,sha256
from scripts.probe_transition_subspaces import fit_ridge,predict_ridge
from scripts.transition_geometry.analyse import csvwrite
from scripts.transition_geometry.effect_analysis import main as effect_analysis

def wait(p,status):
    while True:
        s=json.loads(p.read_text()) if p.exists() else {}
        if s.get('state')=='complete':return
        if s.get('state')=='failed':raise RuntimeError(f'{p}: {s}')
        save(status,dict(state='pending',waiting_for=str(p),upstream=s));time.sleep(30)

def main():
    p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True);p.add_argument('--feature-dir',default='exact_pose_probes');p.add_argument('--tag',default='v3');a=p.parse_args();root=a.dest;features=root/a.feature_dir;status=root/f'handoff_status_{a.tag}.json'
    wait(features/'status.json',status);wait(root/'queue_status.json',status)
    save(status,dict(state='running',stage='correcting_physical_readouts'))
    for horizon in [1,3]:
        source=root/f'full_h{horizon}';dest=root/f'full_h{horizon}_readout_{a.tag}';dest.mkdir(exist_ok=True);(dest/'raw').mkdir(exist_ok=True)
        if not (dest/'bank').exists():(dest/'bank').symlink_to((source/'bank').resolve(),target_is_directory=True)
        metrics=json.loads((source/'metrics.json').read_text());fits={}
        for name in ['C4','C5','C6','C7','D7']:
            f=np.load(features/name/'features.npz');fits[name]=fit_ridge(f['train_observed_delta'],f['train_physical_delta'])
        for f in sorted((source/'raw').glob('*.npz')):
            name,tail=f.stem.split('_start_');start='start_'+tail.split('_')[0];color=tail.split('_',1)[1];d=dict(np.load(f))
            for origin in ['observed','predicted']:d['decoded_'+origin]=predict_ridge(d[origin+'_delta'],fits[name])
            np.savez_compressed(dest/'raw'/f.name,**d)
            r=next(r for r in metrics['records'] if r['id']==name and r['start']==start and r['color']==color)
            e=d['decoded_predicted']-d['physical_delta'];r['predicted_block_rmse']=float(np.sqrt(np.square(e[:,:2]).sum(1).mean()));r['rotation_mae']=float(np.abs(np.arctan2(np.sin(e[:,2]),np.cos(e[:,2]))).mean()*180/np.pi)
        save(dest/'metrics.json',metrics);csvwrite(dest/'effect_metrics.csv',metrics['records']);csvwrite(dest/'ranking.csv',metrics['ranking'])
        save(dest/'provenance.json',dict(source=str(source),readout_features={n:sha256(features/n/'features.npz') for n in fits},fit='exact-pose train/default only; ridge1 common RMS; H1 readout transferred to H3',prediction_recomputed=False,ranking_changed=False))
        effect_analysis(dest,features)
    lines=['# GPT research handoff — corrected remeasurement','','Only the new color-bug counterfactual v1 results are invalidated. Earlier deployment cells remain separate. Exact-pose feature cache replaces legacy state-stepping renders for these six-model diagnostics.','',
           '| Model | Color | State rank | Observed rank | Predicted rank | R16 | Predicted movement RMSE | Legacy RMSE |','|---|---|---:|---:|---:|---:|---:|---:|']
    for name in ['C4','C5','C6','C7','D6','D7']:
        new=json.loads((features/name/'results.json').read_text());old=json.loads((OUT/'transition_subspaces'/name/'results.json').read_text())
        for color in ['default','redBlock']:
            c=new['analysis']['colors'][color];r=c['ranks'];last=c['curves'][-1];r16=next(x for x in c['curves'] if x['k']==16)['R_observed'];oldrmse=old['analysis']['colors'][color]['curves'][-1]['predicted_delta_readout']['block_displacement_rmse_px']
            vals=[name,color]+[f"{r[k]['centered']['erank_covariance']:.3f}" for k in ['state','observed_transition','predicted_transition']]+[f'{r16:.4f}',f"{last['predicted_delta_readout']['block_displacement_rmse_px']:.3f}",f'{oldrmse:.3f}'];lines.append('| '+' | '.join(vals)+' |')
    lines+=['','## Counterfactual evidence','', '15 independent validation trajectories ×32 candidate action sequences,5 primary models, default/red, H1/H3. Live colored shapes and unchanged physics verified. Physical readouts refit using exact-pose train/default cache, saved in the versioned corrected-readout directories. H3 physical decoding remains an H1-readout transfer diagnostic. Latent fidelity, physical oracle outcomes and ranking do not depend on the physical readout. No fresh training seeds. No causal mediation claim.','']
    for h in [1,3]:
        ss=json.loads((root/f'full_h{h}'/'summary.json').read_text());lines += [f'### H{h} action-effect fidelity (lower is better)','', '| Model | Color | Ratio of sums | Cluster95% interval |','|---|---|---:|---|']
        for m in ss['metrics']:lines.append(f"| {m['id']} | {m['color']} | {m['fidelity_ratio_of_sums']} | {m['low']} – {m['high']} |")
    lines+=['','## Current deployment scope','',(OUT/'c4567_shape_noise/report.md').read_text(),'','## Remaining uncertainty','','D4/D5 and S controls follow original workers; inclusion is not implied by completion of this six-model report. Replication, corrected contact-event/reconstruction-specific analyses, long-horizon MPC attribution and P4/P5 remain separate. Training and gate metadata were not changed. P0/P1 original paired task statistics are in20261201_v1; only its counterfactual color analysis is invalid.','']
    hand=root/f'gpt_handoff_{a.tag}';hand.mkdir(exist_ok=True);(hand/'report.md').write_text('\n'.join(lines));(hand/'report.txt').write_text('\n'.join(lines))
    save(hand/'snapshot.json',dict(feature_protocol=json.loads((features/'protocol.json').read_text()),deployment=json.loads((OUT/'deployment_all16/results.json').read_text()),worker_status={str(p.relative_to(OUT)):json.loads(p.read_text()) for p in OUT.glob('*/status.json')}))
    for h in [1,3]:
        for f in (root/f'full_h{h}_readout_{a.tag}').glob('*.csv'):shutil.copy2(f,hand/(f'H{h}_'+f.name))
    with zipfile.ZipFile(root/f'gpt_handoff_{a.tag}.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in hand.iterdir():z.write(f,'gpt_handoff/'+f.name)
    save(status,dict(state='complete',report=str(hand/'report.md'),archive=str(root/f'gpt_handoff_{a.tag}.zip'),updated_unix=time.time()))
if __name__=='__main__':
    try:main()
    except Exception as e:
        import sys
        d=Path(sys.argv[sys.argv.index('--dest')+1]);save(d/'handoff_status.json',dict(state='failed',error=repr(e)));raise
