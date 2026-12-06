"""Write reviewable fit/evaluation matrices; no GPU, training or queue registration."""
from pathlib import Path
import json,csv,argparse
a=argparse.ArgumentParser();a.add_argument('--state',choices=['proposed_not_registered','registered_in_bounded_serial_study'],default='registered_in_bounded_serial_study');state=a.parse_args().state
P=Path(__file__).resolve().parent
rows=[];evals=[]
for n in [1024,4096,8192]:
 for encoder in ['S7','C7']:
  for mode in ['direct','residual']:
   for seed in [0,1,2]:
    name=f'{encoder}_{mode}_seed{seed}_n{n}'
    rows.append(dict(id=name,encoder=encoder,encoder_training_seed=0,encoder_epoch=5,predictor_mode=mode,predictor_seed=seed,train_windows=n,steps=10000,batch=32,schedule_seed=20261206,color_schedule='same-window default/blue/green',scope='core' if n==8192 else 'data-efficiency extension',state=state))
    if n==8192:
     for color in ['default','redBlock']:evals.append(dict(fit=name,color=color,evaluation_seed=100,tasks=50,predictor_step=10000,adaptation_steps=0,state=state))
for name,rr in [('training_matrix.csv',rows),('deployment_matrix.csv',evals)]:
 with (P/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n');w.writeheader();w.writerows(rr)
assert len(rows)==36 and len(evals)==24
print('36 fit rows,24 deployment rows; state:',state)
