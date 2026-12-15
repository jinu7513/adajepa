from pathlib import Path
import json,hashlib
Q=Path(__file__).resolve().parent
B=Path.home()/'adajepa-two-track/two_track_outputs/seed0_a5500/factorial16'
old=B/'joint_training_seeds_20261205'
J=B/'joint_training_seeds_20261214'
def read(p):return json.loads(p.read_text())
models='C6 D6 C4 D4 C5 D5 C0 S0 C2 D2 C3 D3 C1 D1'.split()
done=['C7','D7','D0','S7']
assert set(models+done)=={r['id'] for x in (B,B/'same_window_controls') for r in read(x/'manifest.json')}
for m in done:
 for i in [1,2]:
  d=old/f'seed{i}'/m
  assert read(d/'complete.json')['checkpoints']['5']['sha256']==hashlib.sha256((d/'checkpoints/model_5.pth').read_bytes()).hexdigest()
s=(old/'runner.py').read_text()
for a,b in [('Eight authorized','28 authorized'),('joint_training_seeds_20261205',J.name),("('D0','D7','S7','C7')",repr(tuple(models))),('long_training_20261202',Q.name),('December5 user request: D0/D7/S7/C7','December14 user request: remaining 14 PushT models'),('for s in SEEDS for m in MODELS','for group in (MODELS[:6],MODELS[6:]) for s in SEEDS for m in group'),('After previously registered deployment priorities','Dedicated GPU1/2 queue'),('pusht-joint-training-seeds-v1','pusht-joint-training-seeds-20261214')]:
 assert a in s,a
 s=s.replace(a,b)
(J/'runner.py').open('x').write(s)
worker=(Path.home()/'adajepa-point-maze/scripts/long_training_queue.py').read_text().replace('long_training_20261202',Q.name).replace("choices=[0,1,2]","choices=[1,2]").replace("WANDB_MODE='offline',**job.get('env',{}))","WANDB_MODE='offline');env.update(job.get('env',{}))")
assert 'env.update(' in worker
(Q/'worker.py').open('x').write(worker)
