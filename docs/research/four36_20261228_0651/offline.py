from study import *
review=R/'pointmaze_replication_20261228_0235/color_review'
def offline():
 pins=read(M/'block2_preflight.json')['pins']
 for f in M.glob("extra_D7_*_preflight.json"):pins.update(read(f)["pins"])
 for file,h in read(X/'bank.json').items():
  if file.startswith('start_'):assert sha(bank/file)==pins[str(bank/file)]==h
 reviewrows={(r['model'],int(r['seed']),r['color']):r for r in rows(review/'energy.csv')}
 frozenrows={(r['model'],int(r['seed']),r['color'],r['metric']):r for r in rows(M/'runs.csv')}
 out=[]
 for m,i in itertools.product(models,range(3)):
  h=refs[m,i,'redBlock']['checkpoint'];assert pins[str(cp(m,i))]==h
  sums=np.zeros((21,6));raw=rows(O/f'metric_{m}_{i}.csv')
  for j in range(15):
   f,=[Path(x) for x in pins if x.endswith(f'/panel_{m}_{i}_{j}.npz')]
   tag=read(f.with_suffix('.json'))
   assert sha(f)==pins[str(f)]==tag['hash'] and tag['checkpoint']==h and tag['scene']==pins[str(H/f'scene{j}.npz')]
   with np.load(f) as a:z,y=ctr(a['y'][...,:384].astype(float)).transpose(1,0,2,3)
   e=lambda x:sq(x).sum(1)
   delta=z-z[0]
   sums+=np.stack([e(z),e(delta),e(y-y[0]-delta),e(y-z),e(-y[0]-delta),e(y-y[0])],1)
  D0=sums[0,0]
  for c in ['Default','Red',*map(str,palette)]:
   k=['Default','Red','Violet','Blue','Green',*map(str,range(16))].index(c)
   rr=[r for r in raw if r['color']==c];assert {int(x['start']) for x in rr}==set(range(15)) and len(rr)==15
   b=sum(32*float(r['B']) for r in rr)
   energy,a,err,loss,remove,pred=sums[k]
   u=dict(model=m,seed=i,color=c,checkpoint=h,bank='PushT H1 '+sha(X/'bank.json'),radius_sum=b,actual_sum=energy,default_sum=D0,appearance_sum=a,error_sum=err,response_error_sum=loss,removed_error_sum=remove,predicted_offset_sum=pred,action_energy=energy/b,default_energy=D0/b,relative_energy=energy/D0,U_D=a/D0,tracking=err/a if a else None,response=loss/energy,zero_difference=1 if a else None,remove_response_tracking=remove/a if a else None,zero_response_NSE=1)
   for key in ['U_D','tracking','response']:
    if u[key]!=None:np.testing.assert_allclose(u[key],float(frozenrows[m,i,c,key]['value']),rtol=1e-10,atol=1e-12)
   if c!='Default':
    v=reviewrows[m,i,c]
    np.testing.assert_allclose(np.array([D0,energy,loss,a,err])/b,[float(v[t]) for t in ('D','R','loss','sumA','sumE')],rtol=1e-10)
   out.append(u)
 write(home/'h1.csv',out)
if __name__=='__main__':offline()
