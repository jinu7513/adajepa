from v3 import *
import torch,skip,gate
from types import SimpleNamespace
from collections import Counter
from omegaconf import OmegaConf as OC
import offsets
offsets.banks()
for j in range(15):
 _,_,_,g,s=offsets.data('C7',0,'joint',3,j,1)
 np.testing.assert_allclose(offsets.ends[3,j][0],s[0],atol=2e-4)
assert read(Y/'skip_test.json')['native']==sha(L/'models/visual_world_model.py') and read(Y/'skip_test.json')['patch']==sha(Y/'skip.py')
assert read(Y/'diagnostic_test.json')['diagnostic']==sha(Y/'diagnostics.py')
for kind in ['direct','residual']:
 for dim in (0,1):
  z=torch.randn(2,3,4,9,requires_grad=True);p=torch.nn.Linear(9,9)
  wm=SimpleNamespace(predictor=p,forward_mode=kind,concat_dim=dim,action_dim=2,proprio_dim=2)
  v=[]
  for flag in (False,True):
   skip.install(flag);wm.block_visual_skip=flag
   out=skip.VWorldModel.predict(wm,z)
   v.append([out,*torch.autograd.grad(out.sum(),[z,*p.parameters()])])
  for k in [0,2,3]:assert torch.equal(v[0][k],v[1][k])
  delta=torch.zeros_like(z)
  if kind=='residual':
   if dim:delta[...,:5]=1
   else:delta[:,:,:-2]=1
  torch.testing.assert_close(v[0][1]-v[1][1],delta)
a=rows('gradient_contrasts.csv');full=[r for r in a if r['layer']=='all']
assert len(full)==8 and all(float(r['relative'])<1e-4 for r in full) and read('synthetic.json')['passed']
assert len(rows('initialization.csv'))==33*36
assert len(rows('gradient_pairs.csv'))==72
assert len(rows('actions.csv'))==1836 and len(rows('perturb.csv'))==5940
assert len(rows('violet.csv'))==45
assert len(rows('decisions.csv'))==4050 and len(rows('start0.csv'))==270
assert len(rows('adam.csv'))==50
assert len(rows('deployment_cells.csv'))==50*len(rows('deployment_summary.csv'))
assert all(r['frameskip']=='5' and r['staged']=='staged' for r in rows('deployment_summary.csv'))
for m,base in zip(['D7','S7','C7'],[1.179,.431,1.248]):
 r=next(r for r in rows('tracking_mean.csv') if r['model']==m and r['basis']=='full' and r['bank']=='H1' and r['metric']=='E/A')
 assert abs(float(r['mean'])-base)<.00051
for i in [1,2]:
 r=next(x for x in read(T/'protocol.json')['rows'] if x['id']=='C0' and x['seed']==i)
 assert r['epochs']==5 and r['batch_size']==32 and r['appearance']=='cross_window' and r['initialization_sha256']==read('source.json')['source'] and r['forward']=='direct'
 assert r['inverse_weight']==r['sigreg_weight']==0
assert list(gate.colors.values())[:3]==['#778899','#003D99','#006B3C']
assert len(list(D.glob('palette_correct_*.json')))>=36
for p in D.glob('palette_correct_*.json'):
 for r in read(p):
  a=next(x for x in rows('learning_curves.csv') if x['model']==r['model'] and x['epoch']==str(r['epoch']) and x['color']==r['color'])
  assert float(a['state'])==r['state']
assert len(list(U.glob('configs/*.yaml')))==4
for p in U.glob('*.py'):compile(p.read_text(),str(p),'exec')
save('validation.json',dict(synthetic_FP64=read('synthetic.json'),joint_relative_limit=1e-4,max_relative=max(float(r['relative']) for r in full),direct_and_residual_concat=[0,1],skip=read(Y/'skip_test.json'),diagnostics=read(Y/'diagnostic_test.json')['passed'],identity_cells=len(full),paired_actions=32,clusters=15,bootstrap=10000,episode_clusters=48,heldout='#823EB5',palette=list(gate.colors.values())[:3],corrected='Initial generic Blue and Green pose renders excluded, regenerated with audited hex values',passed=True,limitations=['No new GPU training or deployment','C0 replication awaits verified cells','Adam virtual CPU FP32, native production BF16','Pilot +11 has stored optimizer, separate from production','Historical source palette and forward mode unknown','Sampling endpoint C distribution matches but draws differ','No full small fits, reverse cycle or CEM intervention'],files={p.name:sha(p) for p in sorted(U.iterdir()) if p.suffix in ['.py','.csv','.png']}))
print('Checks passed')
