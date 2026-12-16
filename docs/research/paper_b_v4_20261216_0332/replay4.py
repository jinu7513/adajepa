"""Optional isolated CPU replay of only the first 11 cached batches. Does not enter a queue."""
from instrument import *
import instrument as io
from types import SimpleNamespace
assert sys.argv[1] in ('C6','S6')
m=sys.argv[1]
g=prior();os.chdir(F)
src=(Y/'gradient.py').read_text()
exec('probe=torch.stack'+src.split('probe=torch.stack')[1].split('def make')[0],g)
exec('def step('+src.split('def step(')[1].split('marks=[')[0],g)
assert not torch.cuda.is_available()
net,inv,opts=g['make'](m)
io.K=K/'short_replay'
trainer=SimpleNamespace(factorial_inverse_head=inv,encoder_optimizer=opts[0],predictor_optimizer=opts[1],action_encoder_optimizer=opts[2],factorial_inverse_optimizer=opts[3])
for t in range(11):
 assert (V/f'batch{t}.pt').exists()
 trainer.optimizer_steps=t
 if '--execute' in sys.argv:
  io.capture(trainer,net,m,'before')
  r=g['step'](m,t,net,inv,opts,True)
  save(io.K/f'{m}_batch{t}.json',r)
if '--execute' in sys.argv:
 trainer.optimizer_steps=11;io.capture(trainer,net,m,'before')
else:print('Dry run only',m)
