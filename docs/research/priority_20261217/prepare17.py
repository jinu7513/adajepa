from paths17 import *
import yaml,copy
sys.path.insert(0,str(T))
import runner as native
base=load(old/'protocol.json')
assert digest(T/'protocol.json')==digest(old/'protocol.json')
s=load(old/'resolved.json')
orig=s['fits']['S6']
rows=[]
jobs=load(old/manifest.name)
def cfg(cmd):
 res=subprocess.check_output(cmd+['--cfg','job','--resolve'],text=True,cwd=L,env=dict(os.environ,DATASET_DIR=str(Path(orig['row']['data_root']).parent)))
 return yaml.safe_load(res[res.index('ckpt_base_path:'):])
c=cfg(orig['args'])
for i in (1,2):
 r=dict(orig['row'],seed=i,output=str(T/f'seed{i}'/'S6'));rows.append(r)
 cmd=native.command(r)
 assert cmd[3:]==[a.replace('training.seed=0',f'training.seed={i}').replace('S6-seed0',f'S6-seed{i}').replace(orig['row']['output'],r['output']) for a in orig['args'][4:]]
 x=cfg(cmd)
 assert x['training']['seed']==i
 assert x['env']['dataset']['color_seed']==i; x['env']['dataset']['color_seed']=0
 x['training']['seed']=0;x['wandb_run_name']=c['wandb_run_name']
 assert x==c,[(k,c[k],x[k]) for k in c if x[k]!=c[k]]
 j=copy.deepcopy(jobs[0]);cid=jid('S6',i)
 j.update(id=cid,command=[P,'-u',str(G/'s6.py'),cid],completion=r['output']+'/complete.json',authorization='December 17 S6 joint repeats, exact seed-0 training settings, separate evaluation')
 jobs.append(j)
spec=dict(rows=rows,runner_sha256=base['runner_sha256'],pinned_files={**base['pinned_files'],**s['pins']},adapter=digest(G/'s6.py'),seed0=digest(Z/'fits/S6/hydra.yaml'),config_test='Both resolved configs match after seed and run name')
native.immutable(A17/'s6_protocol.json',spec)
lanes=[['1_S6','2_S6','2_C6','1_C5','2_C4','2_C5'],['1_C0','2_C0','2_D6','1_D5','2_D4','2_D5']]
idx={j['id']:j for j in jobs}; assert len(idx)==len(jobs)==30
out=jobs[:4];assert [j['id'][-4:] for j in out]==['1_C6','1_D6','1_C4','1_D4']
for pair in zip(*lanes):
 for gpu,q in enumerate(pair,1):
  j=idx['pusht_joint_seed'+q];j['lane']=gpu;out.append(j)
out.extend(j for j in jobs if j not in out)
for i,j in enumerate(out):j['priority']=200+i
assert len(out)==len(idx) and len(set(j['completion'] for j in out))==30
native.immutable(A17/'joint.json',out)
print('Prepared joint queue',len(out))
