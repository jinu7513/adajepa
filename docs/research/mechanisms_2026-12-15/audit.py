from local15 import *
import eval15 as ev
import tempfile
with tempfile.TemporaryDirectory(dir=V) as d:
 os.chdir(d);results=ev.inventory()
 assert not read('rejected.json')
 cells=rows('cells.csv');ids=rows('tasks.csv')
 assert ids==rows(N/'tasks.csv')
 os.chdir(Y)
old=rows(R/'residual_collapse_recovery_2026-12-07/deployment.csv')
for r in old:
 key=r['model'],0,r['color']
 assert len(results[key])==50 and int(results[key].sum()/100)==int(r['successes']),key
 if r['path'] and Path(r['path']).exists():
  np.testing.assert_equal(results[key],100*ev.verify(*key,Path(r['path'])))
for r in rows(R/'pusht_2026-12-15/joint_deployment_20261214/cells.csv'):
 assert r['eval']=='100' and round(results[r['model'],int(r['train']),r['color']].sum()/100)==int(r['success'])
records=[]
for row in cells:
 m,i,c=row['model'],int(row['seed']),row['color']
 if c not in ev.base.COLORS:continue
 y=results[m,i,c]/100
 row.update(n=len(y),success=int(y.sum()),gate='pass' if row['gate']=='5' else 'failed' if not row['gate'] else 'unassessed',outcome_bits=''.join(str(int(v)) for v in y),epoch=5,evaluation_seed=100,adaptation='ON')
 records.append(row)
write('on.csv',records);write('tasks.csv',ids)
