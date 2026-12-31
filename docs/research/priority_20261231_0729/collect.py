from grad31 import *
from report import build
from collections import Counter
import tempfile
def collect():
 p0=[];u=[];g=[];status=[]
 for m,t in targets():
  f=work/f'grad_{m}_{t}.json'
  status.append(dict(model=m,step=t,complete=f.exists()))
  if not f.exists():continue
  a=read(f);assert a['source']==sha(loc(m,0,t))
  assert len(a['projections'])==12 and len(a['updates'])==8
  for r in a['projections']+a['updates']:
   assert all(np.isfinite(v) for v in r.values() if isinstance(v,float))
   r['hash']=a['source']
  p0.extend(a['projections']);u.extend(a['updates'])
  for r,s in zip(a['updates'][::2],a['updates'][1::2]):
   meta={k:r[k] for k in ['model','step','kind','regime','batch','n','hash']}
   assert all(s[k]==v for k,v in meta.items()) and (r['skip'],s['skip'])==('ON','SG')
   v=[z for z in a['projections'] if z['kind']==r['kind'] and z['regime']==r['regime']]
   g.append(dict(**meta,**{'P_'+z['quantity']:z['projection'] for z in v},**{'ON_minus_SG_'+k:r[k]-s[k] for k in ['app_relative','state_relative','F_change','block_change']}))
 for k,r in [('gradient_inventory',status),('projections',p0),('virtual_updates',u),('virtual_difference',g)]:
  if r:write(here/(k+'.csv'),r)
 q=read(queue);assert len(q)==len(set(r['id'] for r in q))
 jobs=[]
 for j in q:
  d=O/'jobs'/j['id']
  state=next((k for k in ['done','failed','active'] if (d/(k+'.json')).exists()),'reserved')
  jobs.append(dict(id=j['id'],status=state,gpu=read(d/'active.json').get('gpu',0) if state=='active' else ''))
 write(here/'queue.csv',jobs)
 with tempfile.TemporaryDirectory(dir=work) as tmp:
  z=Path(tmp);build(z)
  for k in ['cells','outcomes','contrasts','summary','discordance','reconciliation']:put(here/f'deployment_{k}.csv',(z/(k+'.csv')).read_text())
  h=read(z/'validation.json');save(here/'deployment_validation.json',h)
  source=here.parent/'attenuation_20261228_0707'
  probes=[t for t in rows(source/'probes.csv') if t['color'] in ['Default','Red','0','4','8','12'] and t['target'] in ['block_delta','block_xy'] and t['mode'] in ('within','transfer')]
  write(here/'offline_block.csv',probes)
  met={(r['model'],r['seed'],r['color']):r for r in rows(source/'metrics_by_seed.csv')}
  join=rows(here/'deployment_join.csv')
  for r in join:
   row=met[r['model'],r['seed'],r['color']]
   r.update({k:row[k] for k in ['B','n','R_sum','P_sum','A0_sum','E0_sum','L_sum']})
   for src in ['observed','predicted']:
    r[src+'_block_delta_rmse']=next((t['rmse'] for t in probes if all(t[k]==r[k] for k in ['model','seed','color']) and t['target']=='block_delta' and t['group']=='contact' and t['mode']=='transfer' and t['source']==src),None)
   cell=[t for t in rows(z/'cells.csv') if all(t[k]==r[k] for k in ['model','seed','color'])]
   if cell:r.update(status='reference' if cell[0]['source']=='reference' else 'completed',count=cell[0]['count'],percent=cell[0]['percent'])
  assert sum(r['status']=='completed' for r in join)==h['completed']
  write(here/'deployment_join.csv',join)
 health=rows(here/'health.csv');n=len(rows(here/'rank.csv'))//2
 assert len(health)==n*3*6*3*2 and len(rows(here/'adaptation_tasks.csv'))==900
 save(here/'checks.json',dict(health_models=n,trajectory=len(rows(here/'trajectory.csv')),gradients=len(g)//4,available_gradient_cases=len(status),queue=sha(queue),states=dict(Counter(j['status'] for j in jobs)),original_queue_unchanged=sha(queue)==read(here/'repair.json')['queue'],skip=read(M/'skip_test.json')['passed'],four36=h['completed'],paired_tasks=900))
if __name__=='__main__':collect()
