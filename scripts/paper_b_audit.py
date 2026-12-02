from pathlib import Path
import json,hashlib,csv,datetime,subprocess
from zoneinfo import ZoneInfo
R=Path('/home/jinwoo/adajepa-paper-b/docs/research/paper_b_predictor_compatible');O=Path('/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16');Q=Path('/home/jinwoo/adajepa-visual-robustness/long_training_20261202');M=Path('/home/jinwoo/adajepa-point-maze');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows=[];sources={}
for p in [O/'manifest.json',O/'same_window_controls/manifest.json',Q/'medium_jobs.json',Q/'separation_jobs.json',Q/'dashboard.json',M/'preparation/READY.json']:
 sources[str(p)]=sha(p)
for row in json.loads((O/'manifest.json').read_text())+json.loads((O/'same_window_controls/manifest.json').read_text()):
 if row['id'] not in ['D0','S0','C0','D6','C6','D7','S7','C7']:continue
 cp=Path(row['output'])/'checkpoints/model_5.pth';rows.append(dict(environment='PushT',model=row['id'],state='checkpoint_available' if cp.exists() else 'missing',checkpoint=str(cp),sha256=sha(cp) if cp.exists() else None,epoch=5,seed=row['seed'],protocol=row))
for name in ['D0','D7','S0','S7','C0','C7']:
 run=M/'outputs/epochs20'/name;status=json.loads((Q/'jobs'/('medium_'+name)/'status.json').read_text()) if (Q/'jobs'/('medium_'+name)/'status.json').exists() else {'state':'queued'}
 # Never hash the actively overwritten model_latest checkpoint as an immutable model.
 cps=[p for p in (run/'checkpoints').glob('*.pth') if p.name!='model_latest.pth'];rows.append(dict(environment='Medium',model=name,state=status['state'],seed=0,planned_epochs=20,stable_checkpoints=[{'path':str(p),'sha256':sha(p)} for p in cps],latest_mutable_checkpoint_exists=(run/'checkpoints/model_latest.pth').exists(),status=status))
s6=[str(p) for p in O.rglob('model_5.pth') if 'S6' in p.parts];rows.append(dict(environment='PushT',model='S6',state='ready_waiting_for_idle_gpu',existing_checkpoint_search=s6,manifest=json.loads((O/'paper_b_s6_seed0/manifest.json').read_text())))
fits=[]
for p in (O/'frozen_predictor_2x2_20261202/fits').glob('*/complete.json'):
 if 'pilot' in str(p):continue
 metrics=p.parent/'metrics.json';sources[str(p)]=sha(p);sources[str(metrics)]=sha(metrics)
 for a in json.loads(metrics.read_text()):
  if a['step']==10000 and a['color'] in ['default','redBlock']:fits.append({'fit':p.parent.name,**a})
(R/'audit_manifest.json').write_text(json.dumps(dict(time=datetime.datetime.now(ZoneInfo('America/New_York')).isoformat(),machine=subprocess.check_output(['hostname'],text=True).strip(),base_commit='b382b044e1288e3da70497e12dae257bce391282',models=rows,sources=sources,frozen_final_metrics=fits,medium_completed20=sum(any(Path(y['path']).name=='model_20.pth' for y in x.get('stable_checkpoints',[])) for x in rows if x['environment']=='Medium'),note='Mutable latest checkpoints are not final evaluations; source hashes describe this audit snapshot.'),indent=2))
with (R/'frozen_predictor_final.csv').open('w') as f:
 keys=['fit','color','step','visual_over_copy','shuffled_visual_over_copy','block_xy_rmse_px'];w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(fits)
print('Audit models',len(rows),'completed predictor fits',len(fits)//2,'S6 existing',s6)
