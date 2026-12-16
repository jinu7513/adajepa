from base4 import *
def original(j):
 p=bank/f'start_{j:03}.npz';meta=read(p.with_suffix('.json'))
 assert sha(p)==meta['bank_sha256']
 return dict(np.load(p)),meta
def source(m):
 p=(W/'action_offset_cache14' if m.endswith('7') else Z)/f'{m}_0.npz'
 assert sha(p)==(read(p.parent/'files.json')[str(p)] if m.endswith('7') else read(p.with_suffix('.json'))['cache'])
 return np.load(p)
def radius(m):
 import gate
 p,k=gate.cache(m,0,'train')
 with np.load(p) as z:r=sq(ctr(z[k+'z'].astype(float))).mean()
 assert np.isclose(r,float(next(x['radius2'] for x in rows(N/'mechanism.csv') if x['model']==m and x['seed']=='0' and x['mode']=='joint')))
 return r
def predict(net,tr,b,history,end):
 import torch
 from scripts.transition_geometry.counterfactual import tensor_obs
 from datasets.pusht_dset import ACTION_MEAN,ACTION_STD
 n=len(b['actions'])
 act=np.concatenate([np.broadcast_to(b['history_actions'],(n,2,10)),b['actions'].reshape(n,1,10)],1)
 act=((torch.tensor(act,dtype=torch.float32).reshape(n,-1,2)-ACTION_MEAN)/ACTION_STD).reshape(n,3,10)
 x=net.encode(tensor_obs(history[None],b['history_states'][:1],tr),act[:1])[:,:,0,:394].expand(n,-1,-1)
 pred=net.predict(torch.cat([x,net.encode_act(act)],-1)[:,:,None])[:,-1,0,:394]
 y=torch.cat([net.encode(tensor_obs(end[i:i+8,None],b['end'][i:i+8,None],tr),torch.zeros(len(end[i:i+8]),1,10))[:,0,0,:394] for i in range(0,n,8)])
 return y.numpy(),pred.numpy()
def model(m):
 import features as f,torch
 cfg=f.a.OmegaConf.load(folder(m)/'hydra.yaml')
 assert sha(cp(m))==read(folder(m)/'selection.json')['checkpoint_metrics']['5']['sha256']
 return f.a.load_model(cp(m),cfg,1,torch.device('cpu')).eval(),f.a.hydra.utils.instantiate(cfg.env.dataset.transform)
