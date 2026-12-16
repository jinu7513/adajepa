"""Merge only actual measurements. Never impute missing early states."""
from instrument import *
import instrument as io
modes=['C7-SG','S7-SG','C7-ref','S7-ref']
records={(p['model'],p['step']):p for p in map(read,K.glob('curve_*.json'))}
for name in modes:
 for p in (K/'observations'/name).glob('*.json'):
  r=read(p);records[name,r['step']]=r
 for p in (K/'retained'/name).glob('*.pth'):
  assert sha(p)==read(p.with_suffix('.json'))['hash']
  if 'g' not in globals():
   g=prior();os.chdir(F);net,_,_=g['make']('C7')
  ck=torch.load(p,weights_only=False,map_location='cpu')
  t=int(ck['optimizer_steps'])
  if (name,t) not in records:
   net.encoder.load_state_dict(ck['encoder'].state_dict())
   records[name,t]=dict(model=name,step=t,checkpoint=sha(p),**io.measure(net))
  del ck
req=[];effects=[];old=[]
for m in modes:
 for p in (V/'fits'/m/'diag').glob('*.json'):old.append(dict(run=m,**read(p)))
if old:tab('native_two_frame.csv',old,'H6','new intervention')
for t in sorted(io.marks):
 d={}
 for m in modes+['C6','S6','C7','S7']:
  if (m,t) in records:continue
  if m.endswith('ref') and t>300:reason='Outside 300-update budget'
  elif m in modes:reason='Awaiting existing queue or unsaved by pinned trainer'
  elif t==0:reason='Shared source listed separately'
  elif t==11:reason='Only CPU pilot available'
  else:reason='No saved historical checkpoint at snapshot'
  req.append(dict(model=m,step=t,reason=reason))
 for s in 'CS':
  ref=s+'7'+('-ref' if t<=300 else '')
  if (ref,t) in records and (s+'7-SG',t) in records:
   a,b=records[s+'7-SG',t],records[ref,t]
   d['D_'+s]=a['F']-b['F']
   for k in ['app','state','transition','action']:d[s+'_'+k]=a[k]-b[k]
 if d:
  if 'D_C' in d and 'D_S' in d:d['D_pair']=d['D_C']-d['D_S']
  effects.append(dict(step=t,seed=0,**d))
tab('missing_points.csv',req,'H6','availability')
if effects:tab('sg_contrasts.csv',effects,'H6','new intervention')
write('matched_curves.csv',[dict(claim='H6',scope='new intervention' if m in modes else 'retrospective',seed=0,**r) for (m,t),r in sorted(records.items())])
