from instrument import *
import instrument as io
g=prior();os.chdir(F);net,_,_=g['make']('C7')
models=['C6','S6','C7','S7']
def measure_file(model,p,t,pilot=False):
 dest=K/f'curve_{model}_{t}.json'
 sig=ident([sha(p),sha(F/'instrument.py'),sha(D/'palette_v3.pt')])
 if not dest.exists() or read(dest)['input']!=sig:
  ck=torch.load(p,map_location='cpu',weights_only=False)
  if pilot:net.load_state_dict(ck['net'])
  else:
   if t:assert ck['optimizer_steps']==t
   net.encoder.load_state_dict(ck['encoder'].state_dict())
  save(dest,dict(model=model,step=t,input=sig,checkpoint=sha(p),**io.measure(net)))
 return read(dest)
a=[measure_file('shared',g['src'],0)]
for m in models:
 if (V/f'{m}.pt').exists():a.append(measure_file(m+'pilot',V/f'{m}.pt',11,True))
 for e in [1,3,5]:
  p=folder(m)/f'checkpoints/model_{e}.pth'
  if p.exists():a.append(measure_file(m,p,61929*e))
 print(m)
for r in rows(U/'learning_curves.csv'):
 if r['model'] in models and r['color']=='palette' and r['seed']=='0':
  x=next(i for i in a if i['checkpoint']==r['checkpoint'])
  print(r['model'],x['F'],r['fraction'])
for p in (K/'observations').glob('*/*.json'):a.append(read(p))
tab('matched_curves.csv',[dict(seed=0,**r) for r in a],'H6')
tab('pilot_two_frame.csv',[dict(F=float(r['app'])/float(r['total']),**r) for r in rows(Y/'gradient.csv') if r['model'] in models],'H6','previously observed')
