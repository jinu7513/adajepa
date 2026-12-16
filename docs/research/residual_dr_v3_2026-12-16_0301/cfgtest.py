from deferred import *
import yaml
for m in ['C1-small','C5-small','C7-small','C7-small-SG']:
 raw=subprocess.check_output(fit(m)+['--cfg','job','--resolve'],text=True,cwd=L,env=dict(os.environ,DATASET_DIR=str(H/'adajepa-experiments/data_full')))
 raw=raw[raw.index('ckpt_base_path:'):];v=yaml.safe_load(raw)
 assert v['training']['color_pair_mode']=='cross_window_random' and v['training']['epochs']==5 and v['model']['forward_mode']=='residual'
 assert v['training']['factorial_inverse_weight']==(.1 if m.startswith('C7') else 0) and v['training']['factorial_sigreg_weight']==(0 if m.startswith('C1') else .01)
 put(U/'configs'/f'{m}.yaml',raw)
