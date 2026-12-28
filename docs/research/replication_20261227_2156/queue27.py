from common27 import *
def job(m,i,k,cmd=None,files=(),gate=False):
 a=dict(id=f'{m}_{i}_{k}',model=m,seed=i,kind=k)
 if cmd:a.update(argv=cmd,pins={str(p):sha(p) for p in files},gate=gate)
 return a
def add(jobs):
 f=O/'queue.json';old=read(f) if f.exists() else []
 seen={j['id']:j for j in old}
 for j in jobs:
  if j['id'] in seen:assert seen[j['id']]==j;continue
  old.append(j)
 save(f,old);write(M/'reservations.csv',[{k:j[k] for k in ['id','model','seed','kind']} for j in old])
if __name__=='__main__':
 lockplan();assert read(M/'audit.json')['status']=='passed'
 add([job(m,0,c) for m in ['Cycle','P23'] for c in ['default','redBlock']])
