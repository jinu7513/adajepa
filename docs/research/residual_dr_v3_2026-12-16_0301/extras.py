from v3 import *
from collections import defaultdict
def average(a,k):return np.mean([float(x[k]) for x in a])
out=[]
for c in ['default','redBlock']:
 for g in 'DC':
  for k in ['04','15','26','37']:
   a=[r for r in rows('factorial.csv') if r['model'] in [g+j for j in k] and r['color']==c]
   for r in a:out.append(dict(contrast=k,**r,eligible_conditional=r['success'] if r['gate']=='pass' else 'NA',failed_gate=int(r['gate']=='failed')))
write('sigreg.csv',out)
out=[]
for g,k in itertools.product('DC','01234567'):
 a=[r for r in rows('gates.csv') if r['model']==g+k and r['training_seed']=='0']
 for c in ['default','redBlock']:
  group=[r for r in rows('deployment_summary.csv') if r['model']==g+k and r['color']==c]
  eligible=[r for r in group if r['gate']=='pass']
  out.append(dict(model=g+k,color=c,n=len(group),failure_rate=sum(r['gate']=='failed' for r in group)/len(group),success=average(group,'percent'),eligible_n=len(eligible),eligible_success=average(eligible,'percent') if eligible else 'NA'))
write('gate_sensitivity.csv',out)
a=rows('initialization.csv');out=[]
for channel,coord,pair in itertools.product(['visual','proprio'],['raw','state_centered'],['S','C']):
 r=[x for x in a if x['mode']=='train' and x['channel']==channel and x['coordinate']==coord and (x['source']==x['target'])==(pair=='S')]
 d={k:average(r,k) for k in ['direct','residual','copy','f2','z2','dot']}
 out.append(dict(channel=channel,coordinate=coord,pair=pair,**d,Qd=d['direct']/d['copy'] if d['copy'] else 'NA',Qr=d['residual']/d['copy'] if d['copy'] else 'NA'))
write('initial_pooled.csv',out)
write('pilot_steps.csv',[dict(**r,actual_pre_step=r['step'],actual_post_step=int(r['step'])+1) for r in rows(Y/'gradient.csv')])
write('sweep_endpoints.csv',rows(N/'sweep.csv'))
r=read('manifest.json');r['final_scripts']={p.name:sha(p) for p in U.glob('*.py')};r['palette']=sha(D/'palette_v3.pt')
r['bank']={str(p):sha(p) for p in (B/'transition_geometry_followup/20261201_v2/full_h1/bank').glob('*.json')}
r['checkpoint_scope']='epoch 3 and 5 available at audit, separately hashed in configs.csv'
r['pilot_meta']=read(Y/'pilot.json')
r['historical_gate']='Training-color validation rank and feature variance both ≥0.5 of released baseline. Fixed epoch 5.'
save('manifest.json',r)
