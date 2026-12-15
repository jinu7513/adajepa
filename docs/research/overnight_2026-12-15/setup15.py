from pair15 import *
import runner,yaml
fits=['S6','P50','S5','S4','P25','P75']
def spec(m):
 r=read(B/'same_window_controls/manifest.json')[1].copy()
 mask=7 if m.startswith('P') else int(m[1])
 r.update(id=m,output=str(folder(m)),forward='residual' if mask&1 else 'direct',inverse=bool(mask&2),inverse_weight=.1 if mask&2 else 0.,epochs=5,checkpoint_epochs=[3,5])
 args=runner.command(r);args[1:2]=[str(N/'train15.py'),m]
 return dict(row=r,p=levels.get(m,0),args=args)
def normalized(d):
 import copy
 d=copy.deepcopy(d)
 for k in ['saved_folder','wandb_run_id','wandb_run_name','gpu_batch_size','effective_batch_size']:d.pop(k,None)
 return d
def config(m):return yaml.safe_load((folder(m)/'hydra.yaml').read_text())
def expected(m):
 d=normalized(config('S7'));r=spec(m)['row'];d['model']['forward_mode']=r['forward'];d['training']['factorial_inverse_weight']=r['inverse_weight'];return d
if __name__=='__main__':
 import torch
 d=normalized(config('C7'));t=d['training'];assert t['epochs']==10 and t['checkpoint_epochs'][:2]==[3,5]
 t.update(epochs=5,checkpoint_epochs=[3,5],color_pair_mode='same_window_random')
 d['env']['dataset']['color_pair_mode']='same_window_random'
 assert d==normalized(config('S7'))
 assert read(folder('C7')/'optimizer_groups.json')['optimizer_groups']==read(folder('S7')/'optimizer_groups.json')['optimizer_groups']
 refs={}
 for m in ['S7','C7']:
  base=folder(m);audit=read(base/'data_sampling_audit.json')
  assert audit['unique_windows']==audit['window_count']==1981721
  assert audit['optimizer_steps_per_complete_epoch']==61929
  for e in [3,5]:
   p=base/f'checkpoints/model_{e}.pth';info=runner.validate_checkpoint(p,e)
   if e==5:assert info['sha256']==read(base/'selection.json')['checkpoint_metrics'][str(e)]['sha256']
   assert info['optimizer_steps']==e*61929
   refs[f'{m}_{e}']=info
 pins=read(T/'protocol.json')['pinned_files']
 for k,v in pins.items():assert sha(k)==v,k
 raw={m:spec(m) for m in fits}
 for m,v in raw.items():
  print('compose',m,flush=True)
  res=subprocess.check_output(v['args']+['--cfg','job','--resolve'],cwd=L,env=dict(os.environ,DATASET_DIR=str(Path(v['row']['data_root']).parent),WANDB_MODE='offline'),text=True)
  res=res[res.index('ckpt_base_path:'):];put(N/'configs'/f'{m}.yaml',res)
  cfg=normalized(yaml.safe_load(res))
  assert cfg==expected(m),[(k,v,expected(m).get(k)) for k,v in cfg.items() if expected(m).get(k)!=v]
 save('resolved.json',dict(fits=raw,refs=refs,pins=pins,train_script=sha('train15.py'),pair_script=sha('pair15.py'),native=sha(L/'train.py')))
