from v3 import *
import features as f,torch,inspect
from scripts.transition_geometry import counterfactual as cf
from datasets.pusht_dset import ACTION_MEAN,ACTION_STD
torch.set_num_threads(2)
g=vars(cf).copy()
exec(inspect.getsource(cf.render_pair).replace("'Red'","'#823EB5'"),g)
exec(inspect.getsource(cf.branch),g)
def bank(j):
 p=f.bank/f'start_{j:03}.npz';r=read(p.with_suffix('.json'));assert sha(p)==r['bank_sha256']
 return dict(np.load(p)),r
def violet(j):
 k=D/f'violet{j}.npz'
 if not k.exists():
  b,r=bank(j);t=dict(np.load(r['source']));assert sha(r['source'])==r['source_sha256']
  im=[]
  for i,a in enumerate(b['actions']):
   o=g['branch'](t,r['origin_control'],a,r['seed'])
   for key in ['history_states','end','full_start']:np.testing.assert_array_equal(o[key],b[key][i])
   for key in ['history','future']:np.testing.assert_array_equal(o[key][...,0,:,:,:],b[key][i,...,0,:,:,:])
   im.append(o['future'][1])
  np.savez(D/'violettmp.npz',history=o['history'][:,1],future=np.stack(im));(D/'violettmp.npz').replace(k)
 return dict(np.load(k))
if sys.argv[-1]=='render':
 for j in range(15):violet(j);print(j,flush=True)
 sys.exit()
out=[];rowsvio=[]
models=['S7','C7','D7','C4','C5','C6','D4','D5','D6']
for m in models:
 vmode=sys.argv[-1]=='violet'
 if vmode and not m.endswith('7'):continue
 k=D/f'pert_{m}_{vmode}.json'
 if not k.exists():
  cfg=f.a.OmegaConf.load(folder(m)/'hydra.yaml');net=f.a.load_model(cp(m),cfg,1,torch.device('cpu')).eval()
  tr=f.a.hydra.utils.instantiate(cfg.env.dataset.transform)
  path=(W/'action_offset_cache14' if m.endswith('7') else Z)/f'{m}_0.npz'
  bas=np.load(D/f'basis_{m}.npz');ref=np.load(path);results=[]
  rad=float(next(r['radius'] for r in rows(N/'mechanism.csv') if r['model']==m and r['seed']=='0' and r['mode']=='joint'))
  def encode(v,h,a):
   return net.encode(cf.tensor_obs(v,h,tr),a)[:,:,0]
  def predict(x):
   return net.predict(x[:,:,None])[:,-1,0,:394].double().numpy()
  for j in range(15):
   b,r=bank(j);other=violet(j) if vmode else None
   raw=np.concatenate([np.broadcast_to(b['history_actions'],(32,2,10)),b['actions'].reshape(32,1,10)],1)
   act=((torch.tensor(raw,dtype=torch.float32).reshape(32,-1,2)-ACTION_MEAN)/ACTION_STD).reshape(32,3,10)
   for c in ([2] if vmode else [0,1]):
    im=other['history'][None] if vmode else b['history'][:1,:,c]
    z=encode(im,b['history_states'][:1],act[:1])[:,:,:394].expand(32,-1,-1)
    X=torch.cat([z,net.encode_act(act)],-1)
    pred=predict(X)
    if vmode:
     y=encode(other['future'][:,None],b['end'][:,None],torch.zeros(32,1,10))[:,0,:384].double().numpy()
     _,yd,pd=ref[f'1_{j}_0'].astype(float)[:,:,:384]
     d=ctr(y-yd);v=ctr(pred[:,:384]-pd)
     en=lambda x:sq(x).mean()/rad**2
     results.append(dict(model=m,seed=0,start=j,A=en(d),P=en(v),E=en(v-d),native=en(ctr(pred[:,:384]-y)),power=en(ctr(y))))
     continue
    _,y,old=ref[f'1_{j}_{c}'].astype(float);np.testing.assert_allclose(pred,old,atol=.002)
    goal=ref[f'goal{j}_{c}'][0].astype(float)
    cost=lambda q:sq(q[:,:384]-goal[:384])/384+sq(q[:,384:]-goal[384:])/10
    truth=cost(y)
    def score(p,space,scale,draw):
     err=ctr(p[:,:384]-y[:,:384]);sel=cost(p)==cost(p).min()
     results.append(dict(model=m,seed=0,color=c,start=j,space=space,scale=scale,draw=draw,response_change=sq(ctr(p[:,:384]-pred[:,:384])).mean()/rad**2,error=sq(err).mean()/rad**2,regret=(truth[sel].mean()-truth.min())/np.ptp(truth)))
    score(pred,'zero',0,0)
    stash=D/f'history_{m}_{j}_{c}.npy';np.save(stash,X[0,:,:384].numpy())
    for idx,basis in enumerate(bas['bases'][:5]):
     centered=X[0,:,:384].numpy()-bas['mean'];u=(centered@basis)@basis.T
     u=torch.tensor(u*rad/np.sqrt(sq(u).mean()),dtype=X.dtype)
     for scale in [-.05,-.01,.01,.05]:
      x=X.clone();x[:,:,:384]+=scale*u
      assert torch.equal(x[:,:,384:],X[:,:,384:])
      score(predict(x),['readout','PCA'][idx] if idx<2 else 'random',scale,idx)
  if not vmode:
   for j in range(15):
    for c in [0,1]:
     b,r=bank(j);raw=np.concatenate([np.broadcast_to(b['history_actions'],(32,2,10)),b['actions'].reshape(32,1,10)],1)
     act=((torch.tensor(raw,dtype=torch.float32).reshape(32,-1,2)-ACTION_MEAN)/ACTION_STD).reshape(32,3,10)
     z=encode(b['history'][:1,:,c],b['history_states'][:1],act[:1])[:,:,:394].expand(32,-1,-1)
     X=torch.cat([z,net.encode_act(act)],-1);pred=predict(X)
     _,y,old=ref[f'1_{j}_{c}'].astype(float);goal=ref[f'goal{j}_{c}'][0].astype(float);truth=cost(y)
     X[:,:,:384]=torch.from_numpy(np.load(D/f'history_{m}_{(j+1)%15}_{c}.npy'))
     score(predict(X),'other_history',1,0)
  save(k,results)
 out+=read(k);write('violet.csv' if vmode else 'perturb.csv',out);print(m,flush=True)
