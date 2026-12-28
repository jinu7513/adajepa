from queue27 import *
import protocol as p
from omegaconf import OmegaConf as oc
os.environ['DATASET_DIR']=p.n.env['DATASET_DIR']
def config(f):
 a=oc.to_container(oc.load(f),resolve=True)
 for k in ['effective_batch_size','gpu_batch_size']:assert a.pop(k,32)==32
 a.pop('wandb_run_id',None)
 for k in ['saved_folder','wandb_run_name']:a.pop(k,None)
 return a
def fit(m,i,cmd,gate=False):
 return job(m,i,'fit',cmd,[L/'train.py',L/'datasets/pusht_dset.py',L/'models/visual_world_model.py',Path(cmd[1]),Y/'skip.py',F/'instrument.py',Y/'train_follow.py',Y/'diagnostics.py',Y/'laws.py',M/'skip_test.json',Path(next(x.split('=',1)[1] for x in cmd if x.startswith('training.initial_checkpoint=')))],gate)
def evals(m,i):return [job(m,i,c) for c in p.colors if not any((m,str(i),c)==(r['model'],r['seed'],r['color']) for r in rows(N/'cells.csv'))]
def panel(m,i,arg=None):return job(m,i,'panel',[sys.executable,str(M/'gate27.py'),*([arg] if arg else [m,str(i)])],[M/'gate27.py',X/'colors.csv',N/'features.py'])
def selection(m,i):return job(m,i,'selection',[sys.executable,str(M/'select27.py'),m,str(i)],[M/'select27.py',L/'scripts/select_factorial16.py'])
def tail():
 tasks=[job('S7',0,'pairedOFF',[sys.executable,str(M/'intervention.py')],[M/'intervention.py',M/'paired27.py',M/'p2_design.json',M/'p2_tasks.csv',M/'render_check.json',L/'plan.py',L/'planning/cem.py',L/'planning/objectives.py',Y/'off_plan.py',path('S7')/'checkpoints/model_5.pth'])]
 for i in [1,2]:
  for m in ['D4','D5','D6']:tasks.extend([panel(m,i),*evals(m,i)])
 return tasks
def block1():
 lockplan();assert read(M/'skip_test.json')['passed']
 tasks=[panel('bank',0,'primary'),panel('ancillary',0,'extra')]
 fits=[];late=[];tests=[]
 for x in 'CS':
  m=x+'7-SG'
  a=config(O/(m+'.yaml'));b=config(path(m[:2],1)/'hydra.yaml')
  assert a==b,{k:(a.get(k),b.get(k)) for k in set(a)|set(b) if a.get(k)!=b.get(k)}
  cmd=read(H/'proposals.json')[m+'_1']['argv']
  fits.extend([fit(m,1,cmd),selection(m,1),panel(m,1),*evals(m,1)])
  m=x+'7-late';label=x+'7-ref'
  for phase in ['prefix','resume','late']:
   dest=O/'continuation'/label/phase if phase!='late' else path(m)
   cmd=[sys.executable,str(M/'delayed.py'),phase,label,*read(K/f'{label}.spec.json')['command'][3:-1],'hydra.run.dir='+str(dest)]
   j=fit(m,0,cmd)
   if phase!='late':
    j.update(id=m+'_0_'+phase,kind=phase);tests.append(j)
   else:late.extend([j,selection(m,0),panel(m,0),*evals(m,0)])
 tasks+=[job('ON',1,'diagnostics',[sys.executable,str(M/'auxiliary.py')],[M/'auxiliary.py',N/'features.py'])]+tests+fits+late
 for i in (1,2):
  for m in ('C4','C5'):tasks+=evals(m,i)
 tasks.append(job('block2',0,'check',[sys.executable,str(M/'schedule.py'),'block2'],[M/'schedule.py',M/'gate27.py']))
 return tasks
def block2():
 from gate27 import verify
 verify();tasks=[]
 for i in (1,2):
  for m in ['S4','S5']:
   cmd=read(Z/'fits'/m/'job15.json')['spec']['args']
   cmd=[cmd[0],str(L/'train.py')]+[x.replace('seed=0',f'seed={i}').replace('seed0',f'seed{i}').replace(str(path(m)),str(path(m,i))) for x in cmd[3:]]
   assert not path(m,i).exists()
   tasks.extend([fit(m,i,cmd,True),selection(m,i),panel(m,i),*evals(m,i)])
 verify();add(tasks+tail())
if __name__=='__main__':
 if sys.argv[1]=='block2':
  try:block2()
  except Exception:
   add(tail());raise
 else:
  tasks=block1()
  if sys.argv[1]=='prepare':save(O/'handover.json',tasks);write(M/'handover.csv',[{k:j[k] for k in ('id','kind','model','seed')} for j in tasks])
  else:assert tasks==read(O/'handover.json');add(tasks)
