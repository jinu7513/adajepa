from common27 import *
import protocol as p,yaml,platform,socket,importlib.metadata as md
lockplan()
def maze():
 a=Path.home()/'adajepa-point-maze';data=Path.home()/'adajepa-experiments/data_full/point_maze_medium'
 b=a/'eval_outputs/paper_b_deployment_20261206';proto=read(b/'protocol.json')
 phy=read(data/'physics_audit.json');assert phy['distinct_colors'] and phy['no_physics_step_render']
 for k,h in read(data/'manifest.json')['source_hashes'].items():
  if (data/k).exists():assert sha(data/k)==h
 exec('def terminal'+(b/'runner.py').read_text().split('def terminal')[1].split('def prepare')[0],globals())
 out=[]
 for m in ['D7','S7','C7']:
  d=a/'outputs/epochs20'/m;h=sha(d/'checkpoints/model_20.pth');c=yaml.safe_load((d/'hydra.yaml').read_text())
  assert c['model']['forward_mode']=='residual' and c['training']['seed']==0 and c['training']['factorial_inverse_weight']==.1 and c['training']['factorial_sigreg_weight']==.01
  for color in p.colors:
   z=b/m/color;t=read(z/'complete.json')
   assert t['checkpoint_sha256']==h and t['protocol_sha256']==sha(b/'protocol.json') and t['successes']==terminal(z) and read(z/'targets_verified.json')['state']=='passed'
   out.append(dict(model=m,color=color,pairing=c['training']['color_pair_mode'],**{k:v for k,v in t.items() if k not in ('color','model')}))
 write(M/'maze.csv',out)
 save(M/'maze_validation.json',dict(physical=phy,targets=sha(b/'targets.json'),training='historical, separate 20 epoch recipe',harness=sha(b/'runner.py')))
def inventory():
 if not (M/'runtime.json').exists():
  save(M/'runtime.json',dict(time=stamp(),python=platform.python_version(),host=socket.gethostname(),versions={k:md.version(k) for k in ['torch','numpy','scipy','hydra-core','accelerate','pygame','pymunk']},dirty=(O/'dirty').read_text(),initial=(O/'live').read_text()[:1150],devices=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,driver_version,memory.used,utilization.gpu','--format=csv'],text=True),free_bytes=shutil.disk_usage(O).free))
 allruns=[];tasks=[];cells=rows(N/'cells.csv')
 for m in ['D4','D5','D6','D7','S4','S5','S6','S7','C4','C5','C6','C7','C7-SG','S7-SG','C7-late','S7-late','Cycle','P23','P50']:
  for i in range(2 if m.endswith('SG') else 1 if m.endswith('late') or m.startswith('P') or m=='Cycle' else 3):
   d=path(m,i);ck=d/'checkpoints/model_5.pth'
   h=sha(ck) if ck.exists() else ''
   cfg=yaml.safe_load((d/'hydra.yaml').read_text()) if h else {}
   train=cfg.get('training',{});src=train.get('initial_checkpoint')
   if src and src not in source:source[src]=sha(src)
   gate=read(d/'selection.json').get('selected_epoch') if (d/'selection.json').exists() else None
   key=dict(model=m,seed=i,intervention='delayed' if m.endswith('late') else 'SG' if m.endswith('SG') else 'ON',epoch=5,source=source.get(src,''),checkpoint=h,protocol=train.get('color_pair_mode',''),forward=cfg.get('model',{}).get('forward_mode',''),palette=cfg.get('env',{}).get('dataset',{}).get('color_domains'),gate_epoch=gate,config=sha(d/'hydra.yaml') if h else '')
   for c in p.colors:
    t=next((r for r in cells if (m,str(i),c)==(r['model'],r['seed'],r['color'])),None)
    root=O/'jobs'/f'{m}_{i}_{c}';x=None;status='missing'
    if t:
     assert t['checkpoint']==h
     x=p.ev.verify(m,i,c,Path(t['source']));status='reused'
    elif not i and m.endswith('SG'):
     x=[int(v['success']) for v in rows(D/'tasks.csv') if v['model']==m and v['color']==c and v['checkpoint']==h];status='reused'
    elif (root/'done.json').exists():
     x=[int(v['success']) for v in rows(root/'tasks.csv') if v['checkpoint']==h];status='complete'
    elif (root/'failed.json').exists():status='failed'
    elif (root/'active.json').exists():status='started'
    if x is not None:
     assert len(x)==50
     tasks.extend([dict(model=m,seed=i,color=c,checkpoint=h,**a,success=int(v)) for a,v in zip(p.ev.tasks,x)])
    allruns.append(dict(**key,bank='matched50',horizon=25,eval_seed=100,adapt='ON',color=c,status=status,count=sum(x) if x is not None else ''))
   old=next((v['status'] for v in rows(X/'panel_audit.csv') if v['model']==m and v['seed']==str(i)),'missing')
   allruns.append(dict(**key,bank='V5x15x32',horizon=1,adapt='OFF',color='panel',status='verified' if (O/f'metric_{m}_{i}.csv').exists() else old,historical=old))
 write(M/'manifest.csv',allruns);write(M/'tasks.csv',tasks)
source={}
if __name__=='__main__':
 if not (M/'maze.csv').exists():maze()
 inventory()
