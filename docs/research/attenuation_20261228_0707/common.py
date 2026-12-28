from pathlib import Path
import sys
out=Path(__file__).resolve().parent
deploy=out.parent/'four36_20261228_0651'
sys.path.insert(0,str(deploy))
from study import *
from scipy.stats import rankdata
from scipy.spatial.distance import pdist
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
cache=W/'attenuation_0707';cache.mkdir(exist_ok=True)
C=['Default','Red',*map(str,range(16))]
ids=[0,1,*range(5,21)]
sc=[0,1,*range(9,25)]
fits=list(itertools.product(models,range(3)))
train=sorted((B/'C7/contact_diagnostics/replays').glob('train_*.npz'))
def bf(j):return bank/f'start_{j:03}.npz'
def panel(m,i,j):return H/f'panel_{m}_{i}_{j}.npz'
def loadpanel(m,i,j):
 with np.load(panel(m,i,j)) as z:return z['y'][ids].astype(float),z['g'][ids].astype(float)
def banks(j):
 with np.load(bf(j)) as z:return {k:z[k] for k in ['start','end','goal_state','contact','actions','history_states']}
def arrhash(x):return hashlib.sha256(x.tobytes()).hexdigest()
def div(a,b):
 return np.divide(a,b,out=np.full(np.broadcast(a,b).shape,np.nan),where=np.asarray(b)!=0)
def corr(a,b):
 x,y=map(lambda z:ctr(rankdata(z,axis=-1)[...,None])[...,0],(a,b))
 return div((x*y).sum(-1),np.sqrt(sq(x)*sq(y)))
def key(m,i,k):return dict(model=m,seed=i,color=C[k])
def locked():
 v=read(out/'provenance.json');assert sha(out/'provenance.json')==(out/'lock.sha256').read_text().strip() and sha(out/'PLAN.md')==v['plan']
 return v
parents=[int(np.load(read(bf(j).with_suffix('.json'))['source'])['episode']) for j in range(15)]
assert len(set(parents))==15
draw=np.vstack([np.ones(15)/15,weights(parents)])
def interval(x):
 lo,hi=np.nanpercentile(x[1:],[2.5,97.5]);return dict(value=x[0],lo=lo,hi=hi,valid=int(np.isfinite(x[1:]).sum()))
def summarize(dic,path):
 a=[]
 for (m,c,t),v in dic.items():
  assert len(v)==3
  for i,x in enumerate(v):a.append(dict(model=m,color=c,metric=t,seed=i,**interval(x)))
  a.append(dict(model=m,color=c,metric=t,seed='mean',sd=np.std(np.array(v)[:,0],ddof=1),**interval(np.mean(v,0))))
 write(out/path,a)
