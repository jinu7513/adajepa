from env5 import *
import yaml,shlex
check();jobs={}
for i in [1,2]:
 for m in ['C7','S7']:
  k=f'{m}-SG_{i}'
  orig=read(folder(m,i)/'execution.json')['command']
  args=[orig[0],str(X/'fit5.py'),m+'-SG',str(i),*orig[2:]]
  args=[a if not a.startswith('hydra.run.dir=') else 'hydra.run.dir='+str(H/'fits'/k) for a in args]
  args=[a.replace('factorial16-'+m+'-','factorial16-'+m+'-SG-') for a in args]
  env=dict(os.environ,DATASET_DIR=str(Path.home()/'adajepa-experiments/data_full'))
  text=subprocess.check_output(args+['--cfg','job','--resolve'],cwd=L,env=env,text=True)
  cfg=yaml.safe_load(text[text.index('ckpt_base_path:'):]);on=yaml.safe_load((folder(m,i)/'hydra.yaml').read_text())
  assert cfg['training']['seed']==i and cfg['model']['forward_mode']=='residual'
  for a in ['seed','epochs','initial_checkpoint','color_pair_mode','factorial_inverse_weight','factorial_sigreg_weight']:assert cfg['training'][a]==on['training'][a]
  jobs[k]=dict(argv=args,config=ident(cfg),reference=sha(folder(m,i)/'execution.json'),state='prepared only')
  print(k)
save(H/'proposals.json',jobs)
write(X/'proposals.csv',[dict(id=k,command=shlex.join(j['argv']),config=j['config'],reference=j['reference'],state=j['state']) for k,j in jobs.items()])
