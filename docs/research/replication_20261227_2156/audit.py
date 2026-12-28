from common27 import *
import protocol as p
lockplan();p.preflight()
ev=p.ev
cells=rows(N/'cells.csv');tests=[]
for m in ['S4','S5','S6','S7','C4','C5','C6','C7','S7-SG','C7-SG']:
 for c in p.colors:
  if '-' in m:
   j=next(j for j in read(E/'queue.json')['jobs'] if j['model']==m and j['color']==c)
   x=p.validate(m,c,Path(j['path']),j['checkpoint'])
  else:
   r=next(r for r in cells if (r['model'],r['seed'],r['color'])==(m,'0',c))
   x=ev.verify(m,0,c,Path(r['source']))
  tests.append(dict(model=m,color=c,count=int(x.sum()),percent=int(2*x.sum())))
assert [r['percent'] for r in tests if r['color']=='redBlock']==[36,46,50,76,40,58,36,84,40,2]
assert [r['percent'] for r in tests if r['color']=='default'][4:8]==[50,64,70,90]
a={r['metric']:float(r['value']) for r in rows(X/'decision_summary.csv') if r['model']=='S7' and r['seed']=='0' and r['value']}
np.testing.assert_allclose([a['obs_native_Adec'],a['obs_visual_Adec']],[.08022,.11922],atol=.00001)
z=read(X/'decision_validation.json')
s=read(Y/'skip_test.json');assert s['passed'] and s['patch']==sha(Y/'skip.py') and s['native']==sha(L/'models/visual_world_model.py')
for m in ['Cycle','P23']:
 assert not any(r['model']==m for r in cells)
 assert not any(j['model']==m and j['kind'] in p.colors for q in [N/'manifest.json',V/'review.json'] for j in read(q)['jobs'])
 assert any(j['model']==m and j['kind']=='fit' and j['state']=='verified' for j in read(V/'review.json')['jobs'])
 assert read(V/f'{m}_0.json')['checkpoint']==sha(path(m)/'checkpoints/model_5.pth')
write(M/'anchors.csv',tests)
save(M/'audit.json',dict(time=stamp(),plan=sha(M/'PLAN.md'),native=a['obs_native_Adec'],visual=a['obs_visual_Adec'],skip=s,cohort=ident(ev.tasks),validation=sha(X/'decision_validation.json'),palette=sha(X/'colors.csv'),cost=sha(L/'planning/objectives.py'),status='passed'))
