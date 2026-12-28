from health import *
a=[];b=[]
for m in ('S7','C7','S7-SG','C7-SG'):
 p=(V if '-' in m else E)/f'{m}_0.npz';meta=read(p.with_suffix('.json'))
 assert meta['checkpoint']==sha(path(m)/'checkpoints/model_5.pth') and meta['cache']==sha(p)
 u,v=health(m,0,np.load(p));a+=u;b+=v
write(M/'health.csv',a);write(M/'probes.csv',b)
