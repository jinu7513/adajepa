from local15 import *
import features,fcntl
lock=open(V/'repeat6.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
g={}
exec((N/'mechanism.py').read_text().split('\nfor m,i in gate.models')[0],g)
for m in ['C6','D6']:
 i=1
 assert read(folder(m,i)/'selection.json')['selected_epoch']==5
 features.encode(m,i,'cpu')
 ep,x,t=g['val'](m,i)
 g['eps']=np.unique(ep)
 assert np.array_equal(ep,np.repeat(g['eps'],18)) and x.shape==(864,384)
 r2=sq(ctr(x.astype(float))).mean()
 key=dict(model=m,seed=i,mode='joint')
 g['measure'](key,t.reshape(2,3,15,18,384),r2)
 a,b=g['candidates'](m,i,'joint')
 g['measure'](key,a,r2,b)
 write('repeat6.csv',g['stats'])
 write('repeat6_starts.csv',g['raw'])
