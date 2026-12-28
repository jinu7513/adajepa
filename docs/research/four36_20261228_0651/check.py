from study import *
from concurrent.futures import ThreadPoolExecutor
def resolve(a):
 x=subprocess.check_output(cmd(*a)+['--cfg','job'],cwd=L,env=dict(p.n.env,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),text=True)
 assert yaml.safe_load(x)==cfg(*a),a
 print(a)
 return ident(cfg(*a))
def historical():
 p.preflight();lockplan();r=frozen()
 assert ev.physical['redBlock']==phys and sorted(k for k,v in collections.Counter(ev.episodes).items() if v==2)==[1592,1871]
 assert {int(x['id']):x['hex'] for x in rows(X/'colors.csv') if x['preselect']=='1'}==palette
 F0=R/'pusht_2026-12-15/joint_deployment_20261214'
 f,g=rows(F0/'outcomes.csv'),rows(N/'outcomes.csv')
 assert len(refs)==18
 for (m,i,c),v in refs.items():
  d=Path(v['source']);a=d/'.hydra/config.yaml'
  assert sha(a)==v['config'] and load(a)==cfg(m,i,c),(a,[k for k in load(a) if load(a)[k]!=cfg(m,i,c).get(k)])
  assert sha(cp(m,i))==v['checkpoint'] and v['physical']==phys
  y=ev.verify(m,i,c,d).tolist()
  s=[x for x in g if (x['model'],int(x['seed']),x['color'])==(m,i,c)]
  assert len(s)==len(y)==50 and all(all(int(x[k])==b for k,b in t.items()) for x,t in zip(s,ev.tasks))
  assert y==[int(x['success']) for x in s]
  assert dict(enumerate(y))=={int(x['task']):int(x['success']) for x in f if (x['model'],int(x['train']),x['color'],x['eval'])==(m,i,c,'100')}
  assert sum(y)==int(next(x['success'] for x in rows(F0/'cells.csv') if (x['model'],int(x['train']),x['color'])==(m,i,c)))
  if c=='redBlock':assert 2*sum(y)==dict(D7=[4,12,8],S7=[76,76,80],C7=[84,72,80])[m][i]
 assert len(set(v['checkpoint'] for v in refs.values()))==9
 for a,x in zip(matrix,r['matrix']):
  assert x['id']==name(*a) and x['command']==cmd(*a) and x['config']==cfg(*a)
  if x['priority']==0:
   m,i,k=a;t=pilots[hue(k)];v=read(t/'preflight.json')
   j,=[j for j in read(queue) if j['id']==name(*a)]
   assert (j['model'],j['seed'],j['argv'][1:])==(m,0,[str(t/'run.py'),m,str(k)])
   assert v['tasks']==r['tasks'] and v['checkpoint'][m]==x['checkpoint'] and cmd(*a) in v['commands']
   for z,h in j['pins'].items():assert sha(z)==h,z
if __name__=='__main__':
 with ThreadPoolExecutor(3) as pool:
  fut=list(pool.submit(resolve,a) for a in matrix)
  historical()
  save(home/'configs.json',{name(*a):f.result() for a,f in zip(matrix,fut)})
