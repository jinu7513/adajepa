"""Native deterministic prefix, two-update continuation parity and conditional branch."""
from common27 import *
import instrument as observer
import torch,random
mode=sys.argv.pop(1);label=sys.argv[1]
assert mode in ['prefix','resume','late'] and label in ['C7-ref','S7-ref']
assert os.environ.get('ADAJEPA_QUEUE_OWNS_GPU')=='1'
private=O/'continuation'/label
dest27=private/mode if mode!='late' else path(label[:2]+'-late')
observer.K=private/mode
assert not (dest27/'checkpoints/model_5.pth').exists()
if mode!='prefix':
 source=private/'prefix/restart.pth'
 assert sha(source)==read(private/'prefix/ready.json')['restart']
 if mode=='late':assert read(private/'resume/parity.json')['passed']
 dst=dest27/'checkpoints/model_latest.pth';dst.parent.mkdir(parents=True,exist_ok=True)
 assert not dst.exists();shutil.copyfile(source,dst)
def signature27(t,net):
 def rec(x):
  if torch.is_tensor(x):return observer.fingerprint(x)
  if isinstance(x,dict):return {str(k):rec(v) for k,v in x.items()}
  if isinstance(x,(tuple,list)):return [rec(z) for z in x]
  return x
 return ident(rec([net.state_dict(),t.factorial_inverse_head.state_dict(),*[getattr(t,k+'_optimizer').state_dict() for k in ('encoder','factorial_inverse','predictor','action_encoder')],torch.get_rng_state(),torch.cuda.get_rng_state(),random.getstate(),np.random.get_state()[1].tobytes(),t.optimizer_steps]))
def before27(t,net,loss,obs,act):
 step=t.optimizer_steps
 observer.capture(t,net,label,'before',loss,obs,act)
 if step in [0,100,300]:
  a=read(observer.K/'observations'/label/f'{step}.json')
  b=read(private.parents[1].parent/'paper_b_v4_0332/observations'/label/f'{step}.json')
  for k in ('weights','history','target','action_hash','proprio_hash','rng','gpu_rng','probe'):
   assert a[k]==b[k],(k,step,a[k],b[k])
 if step in [300,301] and (mode!='late' or step==300):
  digest=ident([signature27(t,net)]+[observer.fingerprint(x) for x in [obs['visual'],obs['visual_target'],obs['proprio'],act]])
  save(dest27/f'before{step}.json',digest)
  if mode!='prefix':assert digest==read(private/f'prefix/before{step}.json')
 if step==300 and mode=='late':save(dest27/'switch.json',dict(first_modified_update=301,verified=True))
def after27(t,net,i,loss,obs,act):
 observer.capture(t,net,label,'after',loss,obs,act)
 if mode=='prefix' and t.optimizer_steps==300:
  assert t.accelerator.scaler is None and i+1==300
  t.save_ckpt(partial_batch=i+1);shutil.copyfile(dest27/'checkpoints/model_latest.pth',dest27/'restart.pth')
 if mode!='late' and t.optimizer_steps in (301,302):
  sig=signature27(t,net);file=f'after{t.optimizer_steps}.json'
  save(dest27/file,sig)
  if mode=='resume':assert sig==read(private/'prefix'/file)
  if t.optimizer_steps==302:
   if mode=='prefix':save(dest27/'ready.json',dict(restart=sha(dest27/'restart.pth')))
   else:save(dest27/'parity.json',dict(passed=True,checked=[301,302]))
   raise SystemExit(0)
src27=(Y/'train_follow.py').read_text().replace("dest=V/'fits'/m","dest=dest27;reference=False")
for token,code in [('            net._capture_source=',"            net.block_visual_skip=(mode=='late' and self.optimizer_steps>=300)"),('            if net._capture_source:\n                record=',"            before27(self,net,loss_components,obs,act)"),('            if record is not None:\n                rr=',"            after27(self,net,i,loss_components,obs,act)")]:
 assert src27.count(token)==1
 src27=src27.replace(token,code+'\n'+token)
exec(compile(src27,str(Y/'train_follow.py'),'exec'),globals())
