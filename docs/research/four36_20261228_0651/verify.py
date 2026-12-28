from report import *
from check import historical
import tempfile
def verify():
 historical()
 with tempfile.TemporaryDirectory(dir=O) as tmp:
  d=Path(tmp);y,s,o,h=build(d)
  for f in d.iterdir():
   if f.suffix=='.csv':assert rows(f)==rows(home/f.name),f
  assert read(d/'validation.json')==read(home/'validation.json')
  for a,v in refs.items():
   raw=record(a,Path(v['source']),True)
   original=[x for x in rows(home/'references.csv') if (x['model'],int(x['seed']),x['color'])==(a[0],a[1],labels[int(a[2]=='redBlock')])]
   assert original==[{k:str(w) for k,w in x.items()} for x in raw]
  for v in rows(home/'summary.csv'):
   ii=groups.get(v['group']) or [int(v['group'])]
   ks=labels[2:] if v['term']=='four' else [v['term']]
   raw=np.array([[y[v['model'],i,k] for k in ks] for i in ii])
   assert np.isclose(raw.mean()*100,float(v['estimate']))
   if len(ii)>1:assert np.isclose(raw.mean((1,2)).std(ddof=1)*100,float(v['seed_sd']))
  for v in rows(home/'discordance.csv'):
   assert sum(int(v[k]) for k in ['both_success','both_fail','first_only','second_only'])==50
   assert int(v['change'])==2*(int(v['second_only'])-int(v['first_only']))
  for a,x in zip(matrix,read(manifest)['matrix']):
   assert x['key']==ident([x['checkpoint'],a[1],a[2],palette[a[2]],phys,ev.tasks,read(manifest)['pins'],cfg(*a),100])
  if '--complete' in sys.argv:
   assert len(y)==54 and read(d/'validation.json')['complete']
   assert len({(t['source'],t['task_key']) for t in rows(d/'outcomes.csv')})==1800
  print('validated cells',len(y)-18,'of 36')
if __name__=='__main__':verify()
