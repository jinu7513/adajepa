from shared import *
import eval15 as ev, yaml, pickle
os.chdir(N)
import worker15 as n
colors=['default','redBlock']
old={(r['model'],r['color']):r for r in rows(N/'cells.csv') if r['seed']=='0' and r['model'] in models[:2] and r['color'] in colors}
assert len(old)==4
reference=yaml.safe_load((Path(old['C7','default']['source'])/'.hydra/config.yaml').read_text())
def config(m,c):
 return dict(reference,ckpt_base_path=str(run(m)),env_kwargs_override=None if c=='default' else {'color':'Red' if c=='redBlock' else '#823EB5'})
def command(m,c,p):
 cmd=ev.base.command(str(run(m)),c if c in colors else 'redBlock',100,p)
 if c=='violet':cmd[cmd.index('env_kwargs_override={color: Red}')]='env_kwargs_override={color: "#823EB5"}'
 return cmd
def preflight():
 assert n.released()
 for path,h in ev.proto['pins'].items():
  if not path.startswith(str(B)+'/') or path.endswith(('runner.py','.pkl')):assert sha(path)==h,path
 assert len(ev.tasks)==50 and len(set(ev.episodes))==48
 with Path(ev.base.TARGETS).open('rb') as f:s=pickle.load(f)['segments']
 for i,(t,k) in enumerate(zip(ev.tasks,ev.base.task_indices(len(s),100),strict=True)):
  assert (t['task'],t['segment_index'],t['episode'],t['offset'],t['rollout_and_planner_seed'])==(i,k,s[k]['ep_idx'],s[k]['offset'],100*i+1)
 assert ev.physical['redBlock']==ev.physical['default']
def validate(m,c,p,h):
 assert sha(ck(m))==h
 assert yaml.safe_load((p/'.hydra/config.yaml').read_text())==config(m,c)
 assert ev.base.physical_targets(p/'plan_targets.pkl')==ev.physical['default']
 if (m,c) in old:
  row=old[m,c]
  assert h==row['checkpoint'] and sha(p/'.hydra/config.yaml')==row['config']
  x=ev.verify(m,0,c,p)
  assert np.isclose(x.mean()*100,float(row['percent']))
 else:
  job=read(p/'job.json')
  assert job['checkpoint']==h and job['cmd']==command(m,c,p)
  x=np.array(list(ev.base.terminal_outcomes(p).values()),int)
 assert x.shape==(50,)
 return x
def reservations():
 return [dict(model=m,color=c,training_seed=0,epoch=5,eval_seed=100,stage=stage,id=ident([m,c,0,5,100,ev.tasks,config(m,c)])) for stage,ms,cs in [('primary',models[2:],colors),('secondary',models,['violet'])] for m in ms for c in cs]
if __name__=='__main__':
 preflight()
 for (m,c),r in old.items():print(m,c,validate(m,c,Path(r['source']),r['checkpoint']).sum())
 for c in colors+['violet']:
  m='C7-SG'
  out=subprocess.check_output(command(m,c,E/'dry')+['--cfg','job'],cwd=L,env=dict(n.env,CUDA_VISIBLE_DEVICES=''),text=True)
  d=yaml.safe_load(out)
  assert d==config(m,c),[(k,v,config(m,c).get(k)) for k,v in d.items() if v!=config(m,c).get(k)]
  print('resolved',c)
