from base import *
def main():
 out=[]
 for m,i in cases0:
  if not (store/f'probes_{m}_{i}.csv').exists():continue
  for d in [Z,O]:
   f=d/f'{m}_{i}.npz'
   if not f.exists():continue
   tag=read(f.with_suffix('.json'));assert tag['checkpoint']==read(selection(m,i))['checkpoint_metrics']['5']['sha256'] and tag['cache']==sha(f)
   z=np.load(f)
   if 'tr' not in z:continue
   for c in ['train',*p.colors]:
    q=np.load(store/f'{m}_{i}_{c}.npz');a=q['z']
    if c=='train':pairs={'train_z':(a,z['tr'])}
    else:
     np.testing.assert_array_equal(z['ep'],q['episode'])
     pairs=dict(zip(['z','next_z','predicted'],zip([a,q['next_z'],a+q['predicted_delta']],z[c])))
    for k,(x,y) in pairs.items():
     err=abs(x.astype(float)-y.astype(float))
     out.append(dict(model=m,seed=i,color=c,component=k,reference=str(f),rows=x.shape[0],max_abs=err.max(),rmse=np.sqrt((err**2).mean()),within_original_bound=np.allclose(x,y,atol=.002,rtol=1e-7)))
 write(I/'parity.csv',out)
if __name__=='__main__':main()
