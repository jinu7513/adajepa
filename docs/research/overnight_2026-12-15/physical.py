from common15 import *
import offsets as a
a.banks()
legacy=[r for r in rows(A/'decisions.csv') if r['mode']!='joint' and r['h']=='1' and r['color']=='1' and r['goal']=='15']
write('legacy.csv',legacy)
ref={(r['model'],r['mode'],int(r['seed']),int(r['start'])):r for r in legacy}
costs=[];trace=[];out=[];banks={}
for j in range(15):
 f=B/f'transition_geometry_followup/20261201_v2/full_h1/bank/start_{j:03}.npz'
 with np.load(f) as b:
  s=b['end'].astype(float);g=b['goal_state'].astype(float);actions=b['actions']
 assert len(np.unique(actions,axis=0))==32
 pc=a.physical(s,g);block=pc['block'];ang=np.arctan2(np.sin(s[:,4]-g[4]),np.cos(s[:,4]-g[4]))
 np.testing.assert_allclose(block,sq(s[:,2:4]-g[2:4])/400+(ang/(np.pi/9))**2)
 for k in range(32):costs.append(dict(start=j,id=k,actions=json.dumps(actions[k].tolist()),xy2=400*pc['pos'][k],rad=ang[k],cost=block[k],state=str(s[k]),goal=str(g),bank=sha(f)))
 for m in ['D7','S7','C7']:
  path=(a.F if m!='D7' else a.D)/'candidate_cache'/f'{m}_h1_start_{j:03}_redBlock.npz'
  with np.load(path) as v:
   np.testing.assert_array_equal(v['end'],s);np.testing.assert_array_equal(v['goal_state'],g)
   np.testing.assert_array_equal(a.physical(v['end'].astype(float),v['goal_state'].astype(float))['block'],block)
  for mode,i in itertools.product(['direct','residual'],range(3)):
   x,y,p,G,gs=a.data(m,i,mode,1,j,1);np.testing.assert_array_equal(gs[0],g)
   goal=G[0];true=a.cost(y,goal);e=p[:,:384]-y[:,:384]
   ids=dict(model=m,mode=mode,init=i,start=j)
   for repair,v in dict(base=p[:,:384],mean=ctr(p[:,:384])+y[:,:384].mean(0),response=ctr(y[:,:384])+p[:,:384].mean(0),visual=y[:,:384],full=y[:,:384]).items():
    vis=sq(v-goal[:384])/384;pro=sq((y if repair=='full' else p)[:,384:]-goal[384:])/10
    for key,c in dict(native=vis+pro,visual=vis,proprio=pro).items():
     ix=np.flatnonzero(c==c.min());reg=block[ix].mean()-block.min()
     if repair=='base' and key=='native':
      base=reg;np.testing.assert_allclose(reg,float(ref[m,mode,i,j]['block']),atol=1e-9)
     if j==0 and repair=='base':
      for k in range(32):trace.append(dict(**ids,modality=key,id=k,pred=c[k],oracle=true[k],block=block[k],selected=int(k in ix)))
     out.append(dict(**ids,repair=repair,modality=key,chosen=' '.join(map(str,ix)),ties=len(ix),physical_best=block.argmin(),block=reg,delta=reg-base,native_regret=(true[ix].mean()-true.min())/np.ptp(true),common=sq(e.mean(0)),response=sq(ctr(e)).mean()))
write('physical_costs.csv',costs);write('trace0.csv',trace);write('physical.csv',out)
w=weights(range(15));agg=[]
for key,group in itertools.groupby(sorted(out,key=lambda r:tuple(r[k] for k in ('model','mode','repair','modality'))),lambda r:tuple(r[k] for k in ('model','mode','repair','modality'))):
 rs=list(group);d=dict(zip(('model','mode','repair','modality'),key))
 for k in ['block','delta','native_regret','common','response']:
  x=np.array([r[k] for r in rs]).reshape(15,3);d[k]=x.mean();d[k+'_lo'],d[k+'_hi']=ci(w@x.mean(1))
 agg.append(d)
 if key[2:]==('base','native'):print(key,d['block'])
write('harmonized.csv',agg)
