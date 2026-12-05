"""Audited CPU-only H1 SNP5/real-L bank and original-joint endpoint extraction."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ.setdefault('SDL_VIDEODRIVER','dummy')
from pathlib import Path
import argparse,hashlib,json,time,sys
import numpy as np
import torch,hydra
from omegaconf import OmegaConf
LIVE=Path('/home/jinwoo/adajepa-two-track');sys.path.insert(0,str(LIVE))
from scripts.diagnose_c7_contact import ContactEnv
from scripts.transition_geometry.counterfactual import tensor_obs
from planning.image_corruption import corrupt_frames
from datasets.pusht_dset import ACTION_MEAN,ACTION_STD
from plan import load_model
R=Path(__file__).resolve().parent
PRIVATE=Path('/home/jinwoo/adajepa-visual-robustness/reports/snp5_L_action_20261205')
O=LIVE/'two_track_outputs/seed0_a5500/factorial16'
TBANK=O/'transition_geometry_followup/20261201_v2/full_h1/bank'
OLD=Path('/home/jinwoo/adajepa-visual-robustness/reports/mechanism_analysis_20261202_v1/cache')
MODELS=['S7','C7','D7']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,a):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(a,indent=2)+'\n');q.replace(p)
def snapshot(env):return np.array([*env.agent.position,*env.agent.velocity,env.agent.angle,env.agent.angular_velocity,*env.block.position,*env.block.velocity,env.block.angle,env.block.angular_velocity])
def render(env):
 before=snapshot(env);im=env._render_frame('rgb_array').copy();assert np.array_equal(before,snapshot(env));return im

def lbranch(trace,t,actions,seed):
 env=ContactEnv(with_velocity=True);env.update_env({'shape':'L','color':'#778899'});env.pair_contacts=0;env.pair_impulse=0.
 _,state=env.prepare(seed,trace['states'][0]);ims=[];ss=[]
 for j in range(t+1):
  if j in [t-10,t-5,t]:ims.append(render(env));ss.append(state.copy())
  if j<t:_,state,*_=env.measured_step(trace['actions'][j])
 start=state.copy();full=snapshot(env);previous=bool(env.pair_contacts);contact=[]
 for a in actions:
  _,state,c,*_=env.measured_step(a);contact.append(c)
 out=dict(history=np.stack(ims),history_states=np.stack(ss),start=start,full_start=full,end=state.copy(),future=render(env),contact=np.array(contact),previous_contact=np.array(previous))
 env.close();return out

def bank(c,s):
 dest=PRIVATE/'bank'/c/f'start_{s:03d}.npz';meta_path=dest.with_suffix('.json')
 if dest.exists():
  assert meta_path.exists(),'Partial bank retained; inspect manually'
  assert sha(dest)==json.loads(meta_path.read_text())['sha256'];return dest
 path=TBANK/f'start_{s:03d}.npz';meta=json.loads(path.with_suffix('.json').read_text());assert sha(path)==meta['bank_sha256']
 with np.load(path) as a:b={k:a[k].copy() for k in a.files}
 started=time.time()
 if c=='snp5':
  seed=20261205+s*100003
  hist=corrupt_frames(b['history'][0,:,0],'snp5',seed=seed)
  future=np.stack([corrupt_frames(x,'snp5',seed=seed+1) for x in b['future'][:,0]])
  goal=corrupt_frames(b['goal_image'][0],'snp5',seed=seed+2)
  assert np.any(hist!=b['history'][0,:,0]);assert np.array_equal(hist,corrupt_frames(b['history'][0,:,0],'snp5',seed=seed))
  # Same spatial corruption mask across candidate endpoints.
  mask0=corrupt_frames(np.full_like(b['future'][0,0],127),'snp5',seed=seed+1)
  assert all(np.array_equal(mask0,corrupt_frames(np.full_like(x,127),'snp5',seed=seed+1)) for x in b['future'][:,0])
  out={k:b[k] for k in ['history_states','start','full_start','end','contact','previous_contact','actions','history_actions','goal_state']}
  out.update(history=np.broadcast_to(hist,(32,*hist.shape)).copy(),future=future,goal_image=goal)
 else:
  source=Path(meta['source']);assert sha(source)==meta['source_sha256'];tr=dict(np.load(source));t=meta['origin_control'];seed=meta['seed']
  branches=[lbranch(tr,t,a,seed) for a in b['actions']];repeat=lbranch(tr,t,b['actions'][0],seed)
  for k in ['end','future','full_start','history','history_states']:assert np.array_equal(repeat[k],branches[0][k]),k
  for bb in branches:
   for k in ['full_start','history','history_states']:assert np.array_equal(bb[k],branches[0][k]),k
  goal=lbranch(tr,t,tr['actions'][t:t+15],seed)
  out={k:np.stack([bb[k] for bb in branches]) for k in branches[0]};out.update(actions=b['actions'],history_actions=b['history_actions'],goal_state=goal['end'],goal_image=goal['future'])
  assert not np.array_equal(out['history'],b['history'][:,:,0]),'L did not change image'
 assert out['actions'].shape==(32,5,2)
 for k in ['history','history_states','full_start']:assert np.array_equal(out[k],np.broadcast_to(out[k][0],out[k].shape)),k
 assert np.isfinite(out['end']).all()
 dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,**out)
 save(meta_path,dict(sha256=sha(dest),source_T_bank=str(path),source_T_sha256=meta['bank_sha256'],episode=meta['episode'],origin_control=meta['origin_control'],condition=c,elapsed_seconds=time.time()-started,seed=seed,deterministic_reference_repeat=True if c=='L' else 'not_applicable',noise='shared history and candidate-future masks; independent goal mask' if c=='snp5' else 'none',goal='recorded15control continuation in condition physics'))
 print('bank',c,s,'seconds',round(time.time()-started,2),flush=True);return dest

def weighted(d):
 v=d['visual'].detach().cpu().numpy().reshape(len(d['visual']),-1).astype(float);p=d['proprio'].detach().cpu().numpy().reshape(len(d['proprio']),-1).astype(float)
 assert v.shape[1]==384;return np.c_[v/np.sqrt(384),p/np.sqrt(p.shape[1])]

@torch.inference_mode()
def infer(model,transform,b,validate=False):
 assert not getattr(model.predictor,'uses_transition_film',False)
 hist=tensor_obs(b['history'][:1],b['history_states'][:1],transform)
 raw=np.concatenate([np.broadcast_to(b['history_actions'],(32,2,10)),b['actions'].reshape(32,1,10)],1)
 act=((torch.tensor(raw,dtype=torch.float32).reshape(32,-1,2)-ACTION_MEAN)/ACTION_STD).reshape(32,3,10)
 initial=model.encode(hist,act[:1]);z=model.replace_actions_from_z(initial.expand(32,-1,-1,-1).clone(),act)
 forecast=model.predict(z)[:,-1:];pd,_=model.separate_emb(forecast);p=weighted(pd)
 sd,_=model.separate_emb(initial[:,-1:]);source=np.repeat(weighted(sd),32,axis=0)
 zero=act[:1].clone();zero[:,-1]=(-ACTION_MEAN/ACTION_STD).repeat(5)
 zz=model.replace_actions_from_z(initial.clone(),zero);zp,_=model.separate_emb(model.predict(zz)[:,-1:]);no_action=np.repeat(weighted(zp),32,axis=0)
 target=[]
 for i in range(0,32,8):
  obs=tensor_obs(b['future'][i:i+8,None],b['end'][i:i+8,None],transform);target.append(weighted(model.encode_obs(obs)))
 y=np.concatenate(target)
 go=tensor_obs(b['goal_image'][None,None],b['goal_state'][None,None],transform);g=np.repeat(weighted(model.encode_obs(go)),32,axis=0)
 check={}
 if validate:
  obs={k:v.expand(4,*v.shape[1:]).clone() for k,v in hist.items()};full,_=model.rollout(obs,act[:4]);native=weighted({k:v[:,-1:] for k,v in full.items()});err=float(np.max(abs(native-p[:4])))
  assert np.allclose(native,p[:4],rtol=1e-5,atol=1e-5),err;check['native_rollout_max_abs_difference']=err
 assert np.max(np.ptp(p,axis=0))>0 and np.array_equal(source,np.broadcast_to(source[0],source.shape))
 return dict(p=p,y=y,g=g,source=source,no_action=no_action,nv=np.array(384),native_P=np.sum((p-g)**2,axis=1)),check

def extract_model(m,starts,conditions,pilot=False):
 before=time.time();old=json.loads((R.parent/'action_relative_response_2026-12-04/manifest.json').read_text())['checkpoints'][m];cp=Path(old['path']);run=cp.parents[1]
 assert sha(cp)==old['sha256'];cfg=OmegaConf.load(run/'hydra.yaml');model=load_model(cp,cfg,int(cfg.num_action_repeat),torch.device('cpu')).eval();transform=hydra.utils.instantiate(cfg.env.dataset.transform)
 # Fixed clean calibration start; compare native rollout and historical cache.
 with np.load(TBANK/'start_000.npz') as a:clean={k:a[k].copy() for k in a.files}
 clean['history']=clean['history'][:,:,0];clean['future']=clean['future'][:,0];clean['goal_image']=clean['goal_image'][0]
 calibration,check=infer(model,transform,clean,True)
 with np.load(OLD/f'{m}_h1_start_000_default.npz') as a:
  for k in ['p','y','g','source','no_action']:
   difference=float(np.max(abs(a[k]-calibration[k])));check['historical_'+k+'_max_abs_difference']=difference
   relative=float(np.linalg.norm(a[k]-calibration[k])/max(np.linalg.norm(a[k]),1e-12));check['historical_'+k+'_relative_l2_difference']=relative
   assert difference<2e-4 and relative<1e-3,(m,k,difference,relative)
 count=0;celltimes=[]
 for c in conditions:
  for s in starts:
   dest=PRIVATE/'cache'/f'{m}_h1_start_{s:03d}_{c}.npz';meta_path=dest.with_suffix('.json')
   if dest.exists():assert sha(dest)==json.loads(meta_path.read_text())['sha256'];continue
   bp=bank(c,s);b=dict(np.load(bp));t=time.time();result,validation=infer(model,transform,b,validate=(s==0));celltimes.append(time.time()-t)
   assert all(np.isfinite(x).all() for x in result.values());dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,**result)
   save(meta_path,dict(sha256=sha(dest),bank=str(bp),bank_sha256=sha(bp),checkpoint=str(cp),checkpoint_sha256=old['sha256'],config_sha256=sha(run/'hydra.yaml'),model=m,condition=c,start=s,elapsed_seconds=celltimes[-1],validation=validation,device='cpu',threads=2));count+=1
   print('cache',m,c,s,'seconds',round(celltimes[-1],2),flush=True)
 assert sha(cp)==old['sha256'];save(PRIVATE/('pilot_'+m+'.json' if pilot else 'extraction_'+m+'.json'),dict(model=m,checkpoint=old,calibration=check,cells_created=count,cell_seconds=celltimes,elapsed_seconds=time.time()-before,script_sha256=sha(__file__)))
 return time.time()-before

def main():
 p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--models',nargs='+',default=MODELS);args=p.parse_args();torch.set_num_threads(2);PRIVATE.mkdir(parents=True,exist_ok=True)
 for m in args.models:extract_model(m,range(1 if args.pilot else 15),['snp5','L'],args.pilot)
 if not args.pilot:
  assert len(list((PRIVATE/'cache').glob('*.npz')))==90
  save(PRIVATE/'COMPLETE.json',dict(models=MODELS,conditions=['snp5','L'],starts=15,candidates=32,checkpoint_epoch=5,joint_seed=0,device='cpu',threads=2,script_sha256=sha(__file__)))
if __name__=='__main__':main()
