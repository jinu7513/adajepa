from local15 import *
import runner,yaml
from setup15 import normalized,expected
names=['C7-SG','S7-SG','C7-ref','S7-ref','P23','Cycle']
def config(m):
 ref='C7' if m.startswith('C') else 'S7'
 row=read(B/'same_window_controls/manifest.json')[1].copy()
 row.update(id=m,output=str(V/'fits'/m),appearance='cross_window' if ref=='C7' else 'same_window_random')
 args=runner.command(row);args[1:2]=[str(Y/'train_follow.py'),m]
 law={'Cycle':'legacy_C_source_then_cycle','P23':'independent_uniform'}.get(m,row['appearance'])
 return dict(name=m,source=ref,training_seed=0,block_visual_skip=m.endswith('-SG'),target_detached=True,law=law,epochs=5,max_steps=300 if m.endswith('-ref') else 309645,init=row['initialization_sha256'],command=args)
if __name__=='__main__':
 configs={}
 for m in names:
  job=config(m);print('checking',m,flush=True)
  raw=subprocess.check_output(job['command']+['--cfg','job','--resolve'],text=True,cwd=L,env=dict(os.environ,DATASET_DIR=str(H/'adajepa-experiments/data_full')))
  raw=raw[raw.index('ckpt_base_path:'):]
  d=normalized(yaml.safe_load(raw));expected_cfg=expected('P50')
  if job['source']=='C7':expected_cfg['training']['color_pair_mode']=expected_cfg['env']['dataset']['color_pair_mode']='cross_window_random'
  assert d==expected_cfg
  put(Y/'configs'/f'{m}.yaml',raw);configs[m]=job
 save('fit_specs.json',configs)
