"""Register the authorized bounded2x2 protocol; never starts training itself."""
import argparse,json,os,sys
from pathlib import Path
from scripts.factorial16 import ROOT,OUT,DATA

def jobs(queue):
 dest=OUT/'frozen_predictor_2x2_20261202';base=[sys.executable,'-u','-m','scripts.frozen_predictor_study'];env={'PYTHONPATH':str(ROOT),'DATASET_DIR':str(DATA.parent)}
 result=[dict(id='separation_cache',family='separation',priority=-2,command=base+['cache'],cwd=str(ROOT),completion=str(dest/'cache_complete.json'),completion_kind='json',env=env,depends=[])]
 result.append(dict(id='separation_pilot100',family='separation',priority=-1,command=base+['train','--encoder','C6','--mode','direct','--seed','0','--steps','100','--pilot'],cwd=str(ROOT),completion=str(dest/'pilot/C6_direct_seed0/complete.json'),completion_kind='json',env=env,depends=['separation_cache']))
 for seed in range(3):
  for i,(enc,mode) in enumerate([('C6','direct'),('C6','residual'),('C7','direct'),('C7','residual')]):
   result.append(dict(id=f'separation_{enc}_{mode}_seed{seed}',family='separation',priority=seed*4+i,command=base+['train','--encoder',enc,'--mode',mode,'--seed',str(seed),'--steps','10000'],cwd=str(ROOT),completion=str(dest/f'fits/{enc}_{mode}_seed{seed}/complete.json'),completion_kind='json',env=env,depends=['separation_pilot100']))
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--queue-root',type=Path,required=True);a=p.parse_args();a.queue_root.mkdir(parents=True,exist_ok=True);path=a.queue_root/'separation_jobs.json';planned=jobs(a.queue_root)
 if path.exists():
  if json.loads(path.read_text())!=planned:raise RuntimeError('Existing job registration differs; inspect before migrating or changing budget')
 else:path.write_text(json.dumps(planned,indent=2))
 print('Registered14 jobs: frozen cache,100-update pilot,12fits x10,000updates')
