from base4 import *
g=prior();os.chdir(F)
out=[]
for c in g['colors']:
 p=g['data']._paired_path(0,c)
 arr=g['VideoReader'](str(p),num_threads=1).get_batch([0,5,10,15])
 x=arr.numpy() if hasattr(arr,'numpy') else arr.asnumpy()
 nominal=np.array(read('color_controls.json')['paints'][c]['rgb'])
 target=np.minimum(np.round(1.2*nominal),255)
 diff=np.linalg.norm(x.astype(float)-target,axis=-1)
 assert (diff<=10).sum()>100
 out.append(dict(color=c,file_sha=sha(p),shape=list(x.shape),nominal=nominal.tolist(),bright=target.tolist(),within10=int((diff<=10).sum()),median=np.median(x[diff<=10],axis=0).tolist()))
save('decoded_pixels.json',dict(claim='H4/B2',episode=0,frames=[0,5,10,15],out=out))
