from design import *
import torch
f=V/'batch0.pt'
episodes=list(map(int,torch.load(f,weights_only=True)[4]))
train=[int(np.load(p)['episode']) for p in sorted((B/'C7/contact_diagnostics/replays').glob('train_*.npz'))]
assert len(episodes)==32 and not set(episodes)&set(train[:8]+train[32:])
for k,h in read(here.parent/'attenuation_20261228_0707/audit.json')['inputs'].items():assert sha(W/'attenuation_0707'/k)==h
for q in ['S7','C7']:
 for s in [0,100,300]:
  a,b=[read(p/'observations'/(q+'-ref')/f'{s}.json') for p in (K,O/'continuation'/(q+'-ref')/'prefix')]
  assert all(a[k]==b[k] for k in ['weights','rng','gpu_rng','action_hash','proprio_hash','history','target','probe'])
assert len({read(K/'observations'/m/'0.json')['weights'] for m in ['S7-ref','C7-ref','S7-SG','C7-SG']})==1
save(here/'independent.json',dict(batch=sha(f),palette=train[:8],block_test=train[32:],training_batch=episodes,prefix=True))
