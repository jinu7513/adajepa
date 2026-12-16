from base4 import *
import yaml
for m,j in read(Y/'fit_specs.json').items():
 if not m.endswith(('-ref','-SG')):continue
 c=j['command'].copy();c[1]=str(F/'launcher_v4.py')
 r=subprocess.check_output(c+['--cfg','job','--resolve'],cwd=L,env=dict(os.environ,DATASET_DIR=str(H/'adajepa-experiments/data_full')),text=True)
 assert yaml.safe_load(r[r.index('ckpt_base_path:'):])==yaml.safe_load((Y/'configs'/f'{m}.yaml').read_text())
 save(K/f'{m}.spec.json',dict(command=c,max_steps=j['max_steps'],launcher=sha(F/'launcher_v4.py'),observer=sha(F/'instrument.py'),old=sha(Y/'train_follow.py')))
 print(m,flush=True)
