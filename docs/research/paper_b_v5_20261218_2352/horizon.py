from decision import *
out=[]
for m in ['S7','C7','D7']:
 root=K if m=='C7' else H
 vals=[]
 for j in range(15):
  p=root/f'H5_{m}_{j}.npz'
  if not p.with_suffix('.json').exists():break
  assert sha(p)==read(p.with_suffix('.json'))['hash']
  z=np.load(p);block,_=physical(z)
  g=np.array([z[f'goal{c}'] for c in range(2)],float)
  y,pred=[np.stack([z[f'{t}{c}'][:,-1] for c in range(2)]).astype(float) for t in ['y','z']]
  def cost(x):return sq(x[:,:,:384]-g[:,None,:384])/384+sq(x[:,:,384:]-g[:,None,384:])/10
  d,r=ctr(y[:,:,:384]);v,u=ctr(pred[:,:,:384])
  original=cost(pred)[1];sub=pred.copy();sub[1,:,:384]=v+pred[1,:,:384].mean(0)
  alt=cost(sub)[1];a,b=best(original),best(alt)
  vals.append(dict(model=m,start=j,actual=energy(r-d),error=energy(u-v-r+d),response=energy(u-r),swap=energy(v-r),red=energy(r),switch=int(not np.array_equal(a,b)),block_delta=block[b].mean()-block[a].mean(),**diff(*cost(y))))
 if len(vals)==15:out+=vals
if out:
 write(X/'five_starts.csv',out);summ=[]
 for m in sorted(set(r['model'] for r in out)):
  def ar(k):return np.array([r[k] for r in out if r['model']==m])
  for key,a,b in [('tracking','error','actual'),('response','response','red'),('swap','swap','red'),('Adec','num','den'),('switch','switch',None),('block_delta','block_delta',None)]:
   summ.append(dict(model=m,metric=key,**summary(ar(a),ar(b) if b else None)))
 write(X/'five_summary.csv',summ)
