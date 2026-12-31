from base31 import *
conditions=['S7','C7','S7-SG','C7-SG','S7-late','C7-late']
fits=[(m,i) for m in conditions+['S6','C6'] for i in range(1 if 'late' in m else 2 if 'SG' in m else 3)]
steps=[0,100,300,1000,3000]+[61929*i for i in range(1,6)]
def loc(m,i,s):
 if s>=61929:return path(m,i)/f'checkpoints/model_{s//61929}.pth'
 tag=m if '-' in m else m+'-ref'
 if 'late' in m:
  tag=m[:2]+'-ref'
  return O/'continuation'/tag/('prefix' if s<300 else 'late')/'observations'/tag/f'{s}.pt'
 return K/'observations'/tag/f'{s}.pt'
def cases():
 return [(m,i,s) for m,i in fits for s in (steps if not i and m in conditions else [309645]) if loc(m,i,s).exists()]
def bankdata(j):
 f=bank/f'start_{j:03}.npz';assert sha(f)==read(X/'bank.json')[f.name]
 return dict(np.load(f))
def dst(m,i,s):return work/f'latent_{m}_{i}_{s}.npz'
def panel(m,i,j):
 name=f'panel_{m}_{i}_{j}.npz'
 f=H/name if any((r['model'],r['seed'],r['status'])==(m,str(i),'verified') for r in rows(X/'panel_audit.csv')) else O/name
 if f.exists():
  tag=read(f.with_suffix('.json'));assert tag['hash']==sha(f) and tag['scene']==read(H/f'scene{j}.json')['hash']
  return f,tag
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
if __name__=='__main__':
 for a in cases():
  if not dst(*a).exists():print(*a)
