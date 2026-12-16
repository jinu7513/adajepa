from cache4 import *
import resource
b,r=original(0);m='C7';net,tr=model(m)
start=time.time();y,p=predict(net,tr,b,b['history'][0,:,0],b['future'][:,0])
np.testing.assert_allclose([y,p],source(m)['1_0_0'][1:],atol=.002)
save('profile.json',dict(model=m,candidates=32,seconds=time.time()-start,peak_KiB=resource.getrusage(0).ru_maxrss,threads=1,reference=r['bank_sha256']))
