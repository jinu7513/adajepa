from local15 import *
import contextlib,fcntl,re,traceback,off,runner,yaml
from status15 import UUID,stamp,Counter
from setup15 import normalized
P=sys.executable
M=V/'review.json'
env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,CUDA_DEVICE_ORDER='PCI_BUS_ID',WANDB_MODE='offline',ADAJEPA_QUEUE_OWNS_GPU='1',DATASET_DIR=str(H/'adajepa-experiments/data_full'))
def command(m,i,c,out):
 a=off.ev.base.command(str(folder(m,i)),c,100,out);a[1]=str(Y/'off_plan.py')
 return ['planner.adapt.steps=0' if k.startswith('planner.adapt.steps=') else 'planner.adapt.lr=0.0' if k.startswith('planner.adapt.lr=') else k for k in a]
def design():
 fits=read('fit_specs.json')
 pins={str(p):sha(p) for p in [Y/x for x in ['skip.py','laws.py','diagnostics.py','train_follow.py','fit_specs.json','probe.json','off_plan.py','endpoint.py']]+[N/'pair15.py',N/'resolved.json',N/'mapping.py']+list(Y.glob('configs/*.yaml'))}
 a=[]
 def add(m,k,spec,i=0,state='queued'):
  a.append(dict(model=m,kind=k,seed=i,id=ident([spec,k,i]),state=state,attempts=0))
 def fit(m):
  add(m,'fit',fits[m])
  if not m.endswith('-ref'):add(m,'offline',fits[m])
 for m in ['C7-SG','S7-SG','C7-ref','S7-ref','P23']:fit(m)
 seen={(r['model'],int(r['seed']),r['color']):r for r in rows('off.csv')}
 for i,m,c in itertools.product(range(3),['D7','S7','C7'],off.ev.base.COLORS):
  h=off.ev.checkpoint(m,i);r=seen.get((m,i,c))
  if r:assert h==r['checkpoint']
  add(m,c,[h,command(m,i,c,V/'placeholder'),off.ev.physical[c]],i,'verified' if r else 'queued')
  a[-1].update(checkpoint=h,result='verified reuse' if r else '')
 fit('Cycle')
 assert len(set(j['id'] for j in a))==len(a)==28
 return dict(pins=pins,jobs=a)
def lock(stack,p):
 f=stack.enter_context(p.open('a'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f.fileno()
def free():
 def smi(q):return subprocess.check_output(['nvidia-smi','-i','0',q,'--format=csv,noheader,nounits'],text=True).strip()
 uid,used,util=map(str.strip,smi('--query-gpu=uuid,memory.used,utilization.gpu').split(','))
 return uid==UUID and not smi('--query-compute-apps=pid') and int(used)<1024 and int(util)<10
def update(state):
 Q.update(pid=os.getpid(),state=state,updated=stamp());save(M,Q)
 old=read(N/'manifest.json')
 def line(a):return ' · '.join(k+' '+str(n) for k,n in Counter(j['state'] for j in a).items())
 a=Q['jobs']
 t=['# Paper B 추가 실험',Q['updated']+' · PID '+str(os.getpid())+' · '+state,'기존 GPU 0 큐 '+line(old['jobs']),'추가 작업 '+line(a),'학습 4회, 단기 재현 2회, OFF 18셀 중 기존 6셀 재사용. 추가 예상 약 96시간, 여유 공간 15 GiB 이상 유지.','첫 배치는 diag/000000.json의 실제 업데이트 확인 후 표시합니다.','|작업|종류|seed|ID|상태|첫 배치|로그 또는 결과|','|---|---|---|---|---|---|---|']
 for j in a:
  m=j['model'];p=V/'fits'/m/'diag/000000.json'
  first=read(p)['batch'][:12] if j['kind']=='fit' and p.exists() else '—'
  t.append('|'+ '|'.join(map(str,[m,j['kind'],j['seed'],j['id'][:12],j['state'],first,j.get('log',j.get('result',''))]))+'|')
 put('MORNING.md','\n\n'.join(t[:6])+'\n\n'+'\n'.join(t[6:])+'\n')
 write('jobs.csv',[{k:j.get(k,'') for k in ['id','kind','model','seed','state','attempts','checkpoint','log','child']} for j in a])
def execute(j,fds):
 m,k,i=j['model'],j['kind'],j['seed'];d=V/'fits'/m;en=env.copy()
 for p,h in Q['pins'].items():assert sha(p)==h,p
 if k=='fit':
  for p,h in read(N/'resolved.json')['pins'].items():assert sha(p)==h,p
  for x in ['diagnostic','skip','law']:assert read(x+'_test.json')['passed']
  assert sha(V/'probe.pt')==read('probe.json')['sha']
  spec=read('fit_specs.json')[m];cmd=spec['command']
  assert ident([spec,k,i])==j['id']
  d.mkdir(parents=True,exist_ok=True);marker=d/'review_job.json'
  assert marker.exists() or not any(d.iterdir())
  runner.immutable(marker,dict(id=j['id'],spec=spec))
  latest=d/'checkpoints/model_latest.pth'
  if latest.exists():
   import torch
   z=torch.load(latest,map_location='cpu',weights_only=False)
   assert z['rng_state'] and z['encoder_optimizer'] and z['predictor_optimizer'] and 0<z['optimizer_steps']<=spec['max_steps']
   if z['optimizer_steps']==spec['max_steps']:cmd=None
   del z
 elif k=='offline':
  cmd=[P,str(Y/'endpoint.py'),m];j['checkpoint']=sha(d/'checkpoints/model_5.pth')
 else:
  assert sha(cp(m,i))==j['checkpoint']
  for p,h in off.ev.proto['pins'].items():
   if not p.startswith(str(B)+'/') or p.endswith(('runner.py','.pkl')):assert sha(p)==h,p
  root=V/'off'/j['id'];out=root/'attempt1'
  cmd=command(m,i,k,out);en.update(PB_OUT=str(out),PB_CP=j['checkpoint'])
  if out.exists():cmd=None
  else:out.mkdir(parents=True);save(out/'job.json',dict(**j,command=cmd))
 if cmd:
  assert shutil.disk_usage(V).free>15*1024**3 and free()
  with open(j['log'],'a') as log:
   subprocess.run([P,str(N/'mapping.py'),UUID],env=en,check=True,stdout=log,stderr=log)
   assert free() and read(N/'manifest.json')['state']=='queue_ended'
   proc=subprocess.Popen(cmd,cwd=L,env=en,stdout=log,stderr=log,pass_fds=tuple(fds))
   j.update(child=proc.pid,command=cmd);update('running')
   while proc.poll() is None:
    try:proc.wait(timeout=45)
    except subprocess.TimeoutExpired:update('running')
   if proc.returncode:raise RuntimeError(f'rc={proc.returncode}')
 if k=='fit':
  import torch,laws,diagnostics
  assert normalized(yaml.safe_load((d/'hydra.yaml').read_text()))==normalized(yaml.safe_load((Y/'configs'/f'{m}.yaml').read_text()))
  for s in diagnostics.marks:
   if s<=spec['max_steps']:assert read(d/f'diag/{s:06}.json')['step']==s
  if m.endswith('-ref'):
   z=torch.load(latest,map_location='cpu',weights_only=False)
   assert z['optimizer_steps']==300 and z['rng_state'] and z['encoder_optimizer']
  else:
   for e in [3,5]:assert runner.validate_checkpoint(d/f'checkpoints/model_{e}.pth',e)['optimizer_steps']==61929*e
   write(f'pairs_{m}.csv',laws.audit(m,d))
  j['checkpoint']=sha(latest)
 elif k=='offline':
  assert len(rows(f'endpoint_{m}.csv'))==2 and read(V/f'{m}_0.json')['checkpoint']==j['checkpoint']
 else:
  assert len(off.verify(m,i,k,out))==50 and sha(cp(m,i))==j['checkpoint']
  save(out/'verified.json',dict(model=m,seed=i,color=k));off.run()
def main():
 global Q
 with contextlib.ExitStack() as owner:
  own=lock(owner,V/'.reviewer.lock')
  Q=read(M) if M.exists() else design()
  for j in Q['jobs']:
   if j['state']=='running':j['state']='queued' if j['attempts']<2 else 'blocked'
  while True:
   j=next((x for x in Q['jobs'] if x['state']=='queued'),None)
   if not j:break
   if read(N/'manifest.json')['state']!='queue_ended':
    update('waiting_overnight');time.sleep(60);continue
   if j['kind']=='offline' and not any(x['model']==j['model'] and x['state']=='verified' and x['kind']=='fit' for x in Q['jobs']):
    j.update(state='blocked',result='fit not verified');continue
   with contextlib.ExitStack() as stack:
    try:
     fds=[own]+[lock(stack,p) for p in [Z/'.worker.lock',B/'.shared-eval-gpu0.lock',B/'.worker-gpu0.lock']]
     if not free():raise BlockingIOError()
    except (BlockingIOError,subprocess.SubprocessError):
     stack.close();update('waiting_gpu');time.sleep(60);continue
    j.update(state='running',attempts=j['attempts']+1,log=str(Y/'logs'/f"{j['id'][:12]}.{j['attempts']+1}.log"))
    update('admitted')
    try:execute(j,fds);j.update(state='verified',result='checked')
    except Exception:
     msg=traceback.format_exc();print(msg,flush=True)
     again=j['attempts']<2 and j['kind'] in ('fit','offline') and re.search('temporar|timeout|timed out|resource busy|input/output|rc=-9',msg,re.I)
     j.update(state='queued' if again else 'blocked',result=msg[-550:])
    update('checked')
  update('ended')
if __name__=='__main__':main()
