"""Frozen C6/C7 visual encoder x fresh Direct/Residual predictor, shared frozen paths.
December2 explicitly authorized training. Bounded common cohort, no new world-model
encoder updates, no MPC. Cached representations make frozen-target identity auditable.
"""
import argparse,copy,gc,hashlib,json,os,time
from pathlib import Path
import numpy as np,torch,hydra
from torch.utils.data import Dataset,DataLoader
from omegaconf import OmegaConf
from scripts.factorial16 import OUT,DATA,SOURCE,sha256
from datasets.pusht_dset import FixedColorPushTDataset,ACTION_MEAN,ACTION_STD
from plan import load_model
DEST=OUT/'frozen_predictor_2x2_20261202';COLORS=['default','blue','green'];NTRAIN=8192;NVAL=1024;STEPS=10000

def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2));q.replace(p)
def state_hash(module):
 h=hashlib.sha256()
 for k,v in sorted(module.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def plans(ds,n,seed):
 rng=np.random.default_rng(seed);valid=np.where(np.asarray(ds.seq_lengths)>=20)[0];eps=rng.choice(valid,n,replace=n>len(valid));return [(int(e),int(rng.integers(int(ds.seq_lengths[e])-19))) for e in eps]
class Windows(Dataset):
 def __init__(self,ds,items):self.ds=ds;self.items=items
 def __len__(self):return len(self.items)
 def __getitem__(self,i):
  ep,start=self.items[i];o,_,s,_=self.ds.get_frames(ep,list(range(start,start+20,5)));return o,self.ds.actions[ep,start:start+20].reshape(4,10),s

def predictor_output(net,x,mode):
 raw=net(x)
 if mode=='residual':return torch.cat([raw[...,:394]+x[...,:394],raw[...,394:]],-1)
 if mode!='direct':raise ValueError(mode)
 return raw

def fresh(cfg,seed,device):
 torch.manual_seed(seed);net=hydra.utils.instantiate(cfg.predictor,num_patches=1,num_frames=3,dim=404).to(device)
 return net

def cache():
 DEST.mkdir(exist_ok=True);(DEST/'cache').mkdir(exist_ok=True);device=torch.device('cuda:0');torch.set_num_threads(2)
 cfg0=OmegaConf.load(OUT/'C0/hydra.yaml');common=torch.load(SOURCE,map_location='cpu',weights_only=False)
 act=common['action_encoder'].to(device).eval();prop=common['proprio_encoder'].to(device).eval();del common
 for mod in [act,prop]:mod.requires_grad_(False)
 shared={'action':state_hash(act),'proprio':state_hash(prop)}
 manifest={'protocol':'frozen-visual-encoder-common-reference-action-proprio-v1','train_windows':NTRAIN,'validation_windows':NVAL,'training_colors':COLORS,'validation_colors':COLORS+['redBlock'],'training_schedule':'cross-window: per update choose source and different target color uniformly; same schedule across all four cells within an initialization seed','source_reference':str(SOURCE),'source_sha256':sha256(SOURCE),'shared_module_hashes':shared,'encoder_checkpoints':{},'files':{},'sampling_seeds':{'train':20261230,'val':20261231},'prediction_slots':'3 teacher-forced history slots predict following3 targets; main evaluation is final next state','units':'visual384,sharedproprio10,sharedaction10; original normalized5x2actionchunks','scope':'8192physical windows are a bounded new training cohort, not a full repeat of original joint training','code_sha256':sha256(__file__),'started':time.time()}
 for name in ['C6','C7']:
  cp=OUT/name/'checkpoints/model_5.pth';cfg=OmegaConf.load(OUT/name/'hydra.yaml');assert sha256(cp)==json.loads((OUT/name/'selection.json').read_text())['checkpoint_metrics']['5']['sha256']
  assert OmegaConf.to_container(cfg.predictor)==OmegaConf.to_container(OmegaConf.load(OUT/'C6/hydra.yaml').predictor)
  model=load_model(cp,cfg,1,device);model.action_encoder=act;model.proprio_encoder=prop;model.predictor=None;model.requires_grad_(False);model.eval();before=state_hash(model.encoder)
  assert model.concat_dim==1 and model.action_dim==10 and model.proprio_dim==10
  manifest['encoder_checkpoints'][name]={'path':str(cp),'sha256':sha256(cp),'encoder_state_hash':before,'config_sha256':sha256(OUT/name/'hydra.yaml')}
  for split,n,colors in [('train',NTRAIN,COLORS),('val',NVAL,COLORS+['redBlock'])]:
   reference=None
   for color in colors:
    p=DEST/'cache'/f'{name}_{split}_{color}.npz';ident=p.with_suffix('.json')
    expected=dict(encoder=name,checkpoint_sha256=sha256(cp),shared=shared,split=split,color=color,n=n,seed=20261230 if split=='train' else 20261231)
    if p.exists():
     old=json.loads(ident.read_text());assert old['identity']==expected and old['sha256']==sha256(p)
    else:
     ds=FixedColorPushTDataset(data_path=str(DATA/split),color_domain=color,transform=hydra.utils.instantiate(cfg0.env.dataset.transform));items=plans(ds,n,expected['seed']);zs=[];states=[];actions=[]
     with torch.no_grad():
      for batch,(obs,action,state) in enumerate(DataLoader(Windows(ds,items),batch_size=32,num_workers=4,pin_memory=True)):
       obs={k:v.to(device,non_blocking=True) for k,v in obs.items()};action=action.to(device,non_blocking=True);z=model.encode(obs,action)
       assert z.shape[1:]==(4,1,404) and not z.requires_grad and torch.isfinite(z).all()
       zs.append(z[:,:,0].cpu().numpy());states.append(state.numpy());actions.append(action.cpu().numpy())
       if batch%32==0:save(DEST/'cache_status.json',dict(state='running',encoder=name,split=split,color=color,windows=min((batch+1)*32,n),total=n,updated=time.time()))
     np.savez(p,z=np.concatenate(zs),states=np.concatenate(states),actions=np.concatenate(actions),pairs=np.array(items));save(ident,dict(identity=expected,sha256=sha256(p)))
     del ds,zs;gc.collect()
    with np.load(p) as a:
     if reference is None:reference=a['pairs']
     else:assert np.array_equal(reference,a['pairs'])
    manifest['files'][str(p)]=sha256(p);print(name,split,color,'ready',flush=True)
  assert state_hash(model.encoder)==before and state_hash(act)==shared['action'] and state_hash(prop)==shared['proprio']
  # Fixed default-only physical readout on the same training cohort. No red tuning.
  a=np.load(DEST/'cache'/f'{name}_train_default.npz');x=a['z'][:,3,:384].astype(float);s=a['states'][:,3];t=np.c_[s[:,:4],np.sin(s[:,4]),np.cos(s[:,4])];mu=x.mean(0);scale=float(max(np.sqrt(np.mean((x-mu)**2)),1e-6));xx=(x-mu)/scale;bias=t.mean(0);coef=np.linalg.solve(xx.T@xx+np.eye(384),xx.T@(t-bias));np.savez(DEST/'cache'/f'{name}_physical_probe.npz',mean=mu,scale=scale,bias=bias,coef=coef)
  del model;gc.collect();torch.cuda.empty_cache()
 # Common input paths must be bit-identical across encoder and appearance conditions.
 for split,colors in [('train',COLORS),('val',COLORS+['redBlock'])]:
  reference=np.load(DEST/'cache'/f'C6_{split}_default.npz')
  for name in ['C6','C7']:
   for c in colors:
    a=np.load(DEST/'cache'/f'{name}_{split}_{c}.npz');assert np.array_equal(a['pairs'],reference['pairs']) and np.array_equal(a['states'],reference['states']);assert np.array_equal(a['z'][...,384:],reference['z'][...,384:])
 with torch.no_grad():zero=act((-ACTION_MEAN/ACTION_STD).repeat(5).to(device)[None,None]).cpu().numpy()
 np.save(DEST/'cache/zero_action_embedding.npy',zero)
 save(DEST/'cache_manifest.json',manifest);save(DEST/'cache_complete.json',dict(state='complete',elapsed_seconds=time.time()-manifest['started'],shared_paths_verified=True,frozen_parameters_unchanged=True,manifest_sha256=sha256(DEST/'cache_manifest.json')))

@torch.no_grad()
def evaluate(net,mode,vals,probe,device,step):
 net.eval();rows=[];mu,scale,bias,coef=[probe[k] for k in ['mean','scale','bias','coef']]
 for c,a in vals.items():
  z=a['tensor'];preds=[];shuffle=[]
  for i in range(0,len(z),128):
   x=z[i:i+128,:3]
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16):p=predictor_output(net,x,mode)[:,-1,:394]
   preds.append(p.float().cpu().numpy());wrong=x.clone();indices=(torch.arange(i,min(i+128,len(z)),device=device)+1)%len(z);wrong[:,-1,394:]=z[indices,2,394:]
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16):p=predictor_output(net,wrong,mode)[:,-1,:394]
   shuffle.append(p.float().cpu().numpy())
  p=np.concatenate(preds);wrong=np.concatenate(shuffle);y=a['z'][:,3,:394];cur=a['z'][:,2,:394];mse=float(np.mean((p[:,:384]-y[:,:384])**2));copy=float(np.mean((cur[:,:384]-y[:,:384])**2));tv=float(np.var(y[:,:384],axis=0).mean());yp=(p[:,:384]-mu)/scale@coef+bias;truth=a['states'][:,3];ang=np.arctan2(yp[:,4],yp[:,5])-truth[:,4];angle=np.arctan2(np.sin(ang),np.cos(ang))
  rows.append(dict(step=step,color=c,windows=len(z),trajectories=len(np.unique(a['pairs'][:,0])),visual_mse=mse,visual_over_copy=mse/max(copy,1e-20),visual_over_target_variance=mse/max(tv,1e-20),proprio_mse=float(np.mean((p[:,384:]-y[:,384:])**2)),shuffled_visual_over_copy=float(np.mean((wrong[:,:384]-y[:,:384])**2))/max(copy,1e-20),action_output_change_over_copy=float(np.mean((wrong[:,:384]-p[:,:384])**2))/max(copy,1e-20),agent_xy_rmse_px=float(np.sqrt(np.mean(np.sum((yp[:,:2]-truth[:,:2])**2,1)))),block_xy_rmse_px=float(np.sqrt(np.mean(np.sum((yp[:,2:4]-truth[:,2:4])**2,1)))),block_angle_mae_deg=float(np.mean(abs(angle))*180/np.pi)))
 net.train();return rows

def train(name,mode,seed,steps=STEPS,pilot=False):
 device=torch.device('cuda:0');torch.set_num_threads(2);m=json.loads((DEST/'cache_manifest.json').read_text());assert json.loads((DEST/'cache_complete.json').read_text())['state']=='complete'
 cfg=OmegaConf.load(OUT/name/'hydra.yaml');run=DEST/('pilot' if pilot else 'fits')/f'{name}_{mode}_seed{seed}';run.mkdir(parents=True,exist_ok=True);net=fresh(cfg,seed,device);initial_hash=state_hash(net)
 data=[];checks={}
 for c in COLORS:
  p=DEST/'cache'/f'{name}_train_{c}.npz';assert sha256(p)==m['files'][str(p)];checks[str(p)]=sha256(p);data.append(np.load(p)['z'])
 train_data=torch.tensor(np.stack(data),device=device);assert not train_data.requires_grad
 vals={}
 for c in COLORS+['redBlock']:
  p=DEST/'cache'/f'{name}_val_{c}.npz';assert sha256(p)==m['files'][str(p)];a=dict(np.load(p));a['tensor']=torch.tensor(a['z'],device=device);vals[c]=a
 probe=dict(np.load(DEST/'cache'/f'{name}_physical_probe.npz'));opt=torch.optim.AdamW(net.parameters(),lr=5e-4);rng=np.random.default_rng(20270101+seed);start_step=0;history=[];ckpt=run/'checkpoint_latest.pt'
 protocol=dict(encoder=name,mode=mode,seed=seed,steps=steps,batch_size=32,optimizer='AdamW lr5e-4 wd0.01 (native default)',mixed_precision='bf16',loss='native mean squared error over394 visual+proprio coordinates and3next-state slots; action outputs excluded',initial_predictor_hash=initial_hash,trainable_parameters=sum(p.numel() for p in net.parameters()),trainable_scope='fresh predictor only; encoder and common input paths absent from optimizer and represented by immutable cache',cache_manifest_sha256=sha256(DEST/'cache_manifest.json'),code_sha256=sha256(__file__),training_schedule=m['training_schedule'])
 if ckpt.exists():
  a=torch.load(ckpt,map_location=device,weights_only=False);assert a['protocol']==protocol;net.load_state_dict(a['predictor']);opt.load_state_dict(a['optimizer']);rng.bit_generator.state=a['numpy_rng'];torch.set_rng_state(a['torch_rng'].cpu());torch.cuda.set_rng_state(a['cuda_rng'].cpu());start_step=a['step'];history=json.loads((run/'metrics.json').read_text())
 else:history=evaluate(net,mode,vals,probe,device,0)
 save(run/'protocol.json',protocol);net.train();start=time.time();losses=[];sample_hash=hashlib.sha256();t100=None
 for step in range(start_step+1,steps+1):
  idx=rng.integers(NTRAIN,size=32);src=rng.integers(3,size=32);target=(src+rng.integers(1,3,size=32))%3;sample_hash.update(np.stack([idx,src,target]).tobytes())
  ix=torch.tensor(idx,device=device);sc=torch.tensor(src,device=device);tc=torch.tensor(target,device=device);x=train_data[sc,ix,:3];y=train_data[tc,ix,1:,:394];opt.zero_grad(set_to_none=True)
  with torch.autocast(device_type='cuda',dtype=torch.bfloat16):pred=predictor_output(net,x,mode)[...,:394];loss=torch.mean((pred.float()-y.float())**2)
  if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
  loss.backward()
  if step==start_step+1:assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
  opt.step();losses.append(float(loss.detach()))
  if step==100:t100=time.time()-start
  if step in sorted(set([100,1000,5000,steps])):
   history+=evaluate(net,mode,vals,probe,device,step);save(run/'metrics.json',history)
   payload=dict(predictor=net.state_dict(),optimizer=opt.state_dict(),step=step,protocol=protocol,numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state());tmp=run/'checkpoint.tmp';torch.save(payload,tmp);tmp.replace(ckpt)
   torch.save(dict(predictor=net.state_dict(),step=step,protocol=protocol),run/f'predictor_step{step}.pt')
   if step==100:save(run/'pilot_gate.json',dict(state='passed',steps=100,finite_loss=True,frozen_by_cached_targets=True,trainable_scope='predictor only',seconds_first100_including_startup_eval=t100,projected_update_hours_per_fit=(t100/100*steps/3600),mean_loss_last100=float(np.mean(losses[-100:]))))
  if step%100==0:save(run/'status.json',dict(state='training',step=step,total_steps=steps,mean_loss_last100=float(np.mean(losses[-100:])),elapsed_seconds=time.time()-start,updated=time.time()));print(name,mode,seed,step,losses[-1],flush=True)
 for path,digest in checks.items():assert sha256(path)==digest
 save(run/'complete.json',dict(state='complete',steps=steps,initial_predictor_hash=initial_hash,batch_schedule_digest=sample_hash.hexdigest(),resumed_from=start_step,elapsed_seconds=time.time()-start,frozen_cache_unchanged=True,checkpoint_sha256=sha256(ckpt)))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('task',choices=['cache','train']);p.add_argument('--encoder',choices=['C6','C7']);p.add_argument('--mode',choices=['direct','residual']);p.add_argument('--seed',type=int,default=0);p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--pilot',action='store_true');a=p.parse_args()
 if a.task=='cache':cache()
 else:
  if not a.encoder or not a.mode:p.error('encoder and mode required')
  train(a.encoder,a.mode,a.seed,a.steps,a.pilot)
