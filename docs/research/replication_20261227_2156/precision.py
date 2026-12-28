from common27 import *
import protocol as p,torch,collections
from scipy.stats import spearmanr
lockplan()
exec('def xyz'+(F/'paints.py').read_text().split('def xyz',1)[1].split('base=dict')[0])
colors=rows(X/'colors.csv');paired=[r for r in rows(X/'color_paired.csv') if r['seed']=='all']
assert [int(r['color']) for r in paired[:-1]]==[int(r['id']) for r in colors]==list(range(16))
a=paired.pop();np.testing.assert_allclose([float(a[k]) for k in ('delta','lo','hi')],[.322,.278,.360],atol=.0005)
assert sum(float(r['S7_NSE'])<1 for r in paired)==14
v=lab([list(bytes.fromhex(r['hex'][1:])) for r in colors]);d=dist(v[:,None],lab([[119,136,153],[0,61,153],[0,107,60],[65,105,225]]))
out=[]
for key in ['S7_NSE','delta']:
 for name,x in zip(['TRAIN','agent','Y'],[d[:,:3].min(1),d[:,3],np.array([float(r['Y']) for r in colors])]):
  y=np.array([float(r[key]) for r in paired]);loo=[spearmanr(np.delete(x,j),np.delete(y,j))[0] for j in range(16)]
  out.append(dict(metric=key,x=name,rho=spearmanr(x,y)[0],min=min(loo),max=max(loo)))
write(M/'descriptors.csv',out)
np.testing.assert_allclose([r['rho'] for r in out],[.335,-.112,-.226,-.121,.085,-.162],atol=.00051)
ev=p.ev;s=p.pickle.load(open(ev.base.TARGETS,'rb'))['segments']
sets=[];tasks=[]
for seed in range(100,105):
 ids=ev.base.task_indices(len(s),seed)
 t=[dict(task=k,segment_index=j,episode=int(s[j]['ep_idx']),offset=int(s[j]['offset']),rollout_and_planner_seed=seed*k+1) for k,j in enumerate(ids)]
 if seed==100:assert t==ev.tasks
 sets.append(t);tasks.extend([dict(seed=seed,**r) for r in t])
write(M/'p2_tasks.csv',tasks)
train=torch.load(Path.home()/'adajepa-experiments/data_full/pusht_noise/train/states.pth',map_location='cpu',weights_only=False).float().numpy()
# Check exact state matches anywhere within training episodes and verify entire sequence.
lookup=collections.defaultdict(list)
for j,r in enumerate(s):lookup[tuple(r['states'][0])].append(j)
hits=[]
for i,row in enumerate(train):
 for k in np.flatnonzero(np.isin(row[:,0],[x[0] for x in lookup])):
  for j in lookup.get(tuple(row[k]),[]):
   if np.array_equal(row[k:k+26],s[j]['states']):hits.append((j,i,int(k)))
print('overlap',len(hits),flush=True)
def mat(key):
 ar=[{r[key] for r in t} for t in sets]
 return [[len(a&b) for a in ar] for b in ar]
u,idx,sizes=np.unique([r['episode'] for r in tasks],return_inverse=True,return_counts=True)
n=len(idx);g=len(u);rng=np.random.default_rng(1215)
meta=dict(timestamp=stamp(),sampler=sha(ev.base.TARGETS),pool=len(s),unique_pool_episodes=len(set(int(t['ep_idx']) for t in s)),exclusions='none within packaged T pool',train_exact_matches=len(hits),parent='ep_idx only, upstream genealogy not certified',pairs=n,unique_segments=len({t['segment_index'] for t in tasks}),unique_states_actions=len({ident([s[t['segment_index']][k].tobytes() for k in ['states','actions']]) for t in tasks}),episodes=g,episode_overlap=mat('episode'),task_overlap=mat('segment_index'),sizes=dict(collections.Counter(sizes.tolist())),max_share=max(sizes)/n,plan=sha(M/'PLAN.md'),tasks=sha(M/'p2_tasks.csv'),model='shared draw mixture per PLAN, normal cluster sandwich planning, no pilot',primary='Red S7 seed 0 OFF, replacement minus native, seed 100 reused, target half width .05, no optional stopping')
out=[]
for q,rho,delta in itertools.product([.1,.15,.2],[0,.25,.5,1],[0,-.05,.05]):
 def draw(length):
  a=rng.random((500,length))
  return (a<(q+delta)/2).astype(float)-((a>=(q+delta)/2)&(a<q))
 vals=[]
 for _ in range(20):
  x=np.where(rng.random((500,n))<np.sqrt(rho),draw(g)[:,idx],draw(n))
  avg=x.mean(1);se=np.sqrt(g/(g-1)*np.square((x-avg[:,None])@np.eye(g)[idx]).sum(1))/n
  vals.extend(zip(avg,se))
 a,b=np.array(vals).T
 out.append(dict(discordance=q,ICC=rho,true_delta=delta,reps=len(a),coverage95=np.mean(abs(a-delta)<=1.959964*b),median_width95=np.median(3.919928*b),coverage90=np.mean(abs(a-delta)<=1.644854*b),tost=np.mean(abs(a)+1.644854*b<.05)))
write(M/'precision.csv',out)
assert any(r['true_delta']==0 and r['tost']<.8 for r in out)
meta.update(design='estimation only',simulation=sha(M/'precision.csv'))
f=M/'p2_design.json'
overlap=read(B/"eval_overlap_audit.json")["results"][0]
assert not overlap["exact_26_frame_matches"]
save(M/"overlap.json",dict(pool=overlap,sampled=[t for t in tasks if t["segment_index"] in overlap["shared_initial_state_segments"]],retention="Keep all prespecified pairs and cluster by ep_idx"))
if not f.exists():save(f,meta)
else:assert all(read(f)[k]==v for k,v in meta.items() if k not in ['timestamp','sizes'])
