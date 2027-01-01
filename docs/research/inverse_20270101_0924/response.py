from base import *
import hashlib
def calc():
 pre=read(M/'block2_preflight.json')
 assert pre['passed'] and pre['dry'] and pre['observed']==pre['expected']==20*16*15*32
 assert sha(X/'colors.csv')==pre['pins'][str(X/'colors.csv')]
 residual=rows(M/'block2_residuals.csv')
 assert len([r for r in residual if r['stage']=='current' and r['passed']=='True'])==600
 sources=[];out=[];starts=[]
 anchors={(t['model'],int(t['seed'])) for t in rows(X/'panel_audit.csv') if t['status']=='verified'}
 for j in range(15):
  f=bank/f'start_{j:03}.npz';meta=read(f.with_suffix('.json'))
  assert sha(f)==read(X/'bank.json')[f.name]==meta['bank_sha256']
  assert sha(meta['source'])==meta['source_sha256']
  a=np.load(f)['actions'];assert a.shape==(32,5,2) and len(np.unique(a,axis=0))==32
  scene=read(H/f'scene{j}.json')
  assert [str(x[0]) for x in scene['conditions'][9:]]==list(map(str,range(16)))
  starts.append(dict(start=j,episode=meta['episode'],sha256=meta['bank_sha256'],actions=hashlib.sha256(a.tobytes()).hexdigest(),scene=scene['hash']))
 assert len(set(x['episode'] for x in starts))==15
 write(I/'starts.csv',starts)
 for m,i in cases0:
  if not selection(m,i).exists():continue
  h=read(selection(m,i))['checkpoint_metrics']['5']['sha256']
  base=H if (m,i) in anchors else O/'ref28' if (m,i) in [('C4',0),('C5',0)] else O
  supplemental=(m in ['D4','D5'] and i==0)
  if supplemental:base=store
  has=(base/f'panel_{m}_{i}_0.npz').exists()
  if m[0]=='D' and i and base==O:
   extension=M/f'extra_{m}_{i}_preflight.json'
   has=extension.exists() and read(extension)['passed']
   if has:assert not read(extension)['failures']
  if m[0]=='S' and i and m in ['S4','S5']:
   extra=M/f'extra_{m}_{i}_preflight.json'
   if not extra.exists() or not read(extra)['passed']:continue
   pins=read(extra)['pins']
  else:pins=pre['pins']
  if not has:
   assert m[0]=='D'
   f=Z/f'{m}_{i}.npz' if i==0 else store/f'bank_{m}_{i}.npz'
   tag=read(f.with_suffix('.json'));assert tag['checkpoint']==h and sha(f)==tag.get('cache',tag.get('hash'))
   z=np.load(f)
  for j in range(15):
   if has:
    f=base/f'panel_{m}_{i}_{j}.npz';tag=read(f.with_suffix('.json'))
    assert tag['hash']==sha(f) and tag['scene']==starts[j]['scene'] and tag['checkpoint']==h
    if m[0]!='D':assert pins[str(f)]==tag['hash']
    elif supplemental:assert tag['code']==sha(I/'single_panel.py') and max(tag['errors'])<=.002
    elif base==O:assert read(extension)['pins'][str(f)]==tag['hash']
    y=np.load(f)['y'];assert y.shape==(21,2,32,394)
   else:y=np.array([z[f'1_{j}_{k}'][1:] for k in [0,1]]) if not i else z['y'][j]
   sources.append(dict(model=m,seed=i,start=j,path=str(f),hash=tag.get('cache',tag.get('hash')),checkpoint=h,anchor_max=max(tag.get('errors',[]),default='')))
   for k,col in [(0,'Default'),(1,'Red')]+([(5+u,str(u)) for u in range(16)] if has else []):
    r,pred=ctr(y[k,:,:,:384].astype(float))
    en,loss,pow0=[sq(v).sum() for v in (r,pred-r,pred)]
    assert en>0 and np.isfinite([loss,pow0]).all()
    out.append(dict(model=m,seed=i,color=col,start=j,episode=starts[j]['episode'],n=32,loss=loss,signal=en,predicted=pow0))
  print(m,i)
  if m[0]!='D':
   orig=rows(O/f'metric_{m}_{i}.csv')
   for row in out[-270:]:
    ref=next(x for x in orig if x['color']==row['color'] and int(x['start'])==row['start'])
    np.testing.assert_allclose([row['signal'],row['loss']],[float(ref['R']),float(ref['loss'])],rtol=1e-8)
 write(I/'response_by_start.csv',out);write(I/'bank_sources.csv',sources)
if __name__=='__main__':calc()
