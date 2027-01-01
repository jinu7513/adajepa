from summary01 import *
from paint import rgb
from PIL import Image
for m,i,s in cells:
 k=modes[s]
 logs,data=reference(m,i,k)
 f=root(m,i,k)
 records=list(map(json.loads,(f/'per_iter_logs.json').read_text().splitlines()))
 assert len(records)==len(rows(f/'adajepa_losses.csv'))
 for j,t in enumerate(data):
  b=[v for v in records if v['sample_idx']==j]
  assert t['success']==int(b[-1]['success'])
  assert len(b)==t['replans']
  assert np.isfinite(logs[j]).all()
for s in ('jump','ramp'):
 for t in [25,26,30,50,75]:
  assert (np.asarray(Image.open(jdir/f'{s}_{t}.png'))==rgb(s,t)).all(-1).any()
print('Historical trace and switch checks passed.')
