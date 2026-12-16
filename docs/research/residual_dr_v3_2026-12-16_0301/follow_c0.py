"""Follow the existing evaluated cohort. Exit after the replication is recorded."""
from v3 import *
import fcntl
lock=open(D/'follow.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
ref='refs/heads/research/paper-b-predictor-compatible'
remote='https://github.com/jinu7513/adajepa.git'
def git(*a):return subprocess.check_output(['git',*a],text=True,timeout=120).strip()
def result(check_only=False):
 if not all((m,str(i),c) in {(r['model'],r['seed'],r['color']) for r in rows(N/'cells.csv')} for m in ['C0','D0','C7','D7'] for i in [1,2] for c in ['default','redBlock']):return False
 if check_only:print("cohort available for verification");return True
 pending=D/'replication_commit.json'
 files=['replication.csv','replication_tasks.csv','REPLICATION.md']
 assert git('symbolic-ref','HEAD')==ref and not git('diff','--cached','--name-only')
 head=git('rev-parse','HEAD');observed=git('ls-remote',remote,ref).split()[0]
 if not pending.exists():
  assert head==observed
  for p,h in read(D/'follow_pins.json').items():assert sha(p)==h
  import tempfile
  with tempfile.TemporaryDirectory(dir=D) as tmp:
   os.chdir(tmp)
   exec((U/'deploy3.py').read_text(),dict(globals()))
   a=rows('interactions.csv');d=rows('deployment_cells.csv')
   os.chdir(U)
  sel=[r for r in a if r['regimes']=='CD' and r['pair']=='07' and r['scope']=='replication' and r['color'] in ['default','redBlock','specificity']]
  assert len(sel)==3 and all(not r['missing'] for r in sel)
  table=[r for r in d if r['model'] in ['C0','C7','D0','D7'] and r['training_seed'] in ['1','2'] and r['color'] in ['default','redBlock']]
  assert len(table)==800
  write(files[0],sel);write(files[1],table)
  put(files[2],'# C0 replication · seeds 1 and 2\n\n'+'\n\n'.join(f"{r['color']}  {float(r['I']):+.2f} pp [{float(r['lo']):+.2f}, {float(r['hi']):+.2f}] {r['decision']}" for r in sel)+'\n')
  git('add','-f','--',*files);git('-c','user.name=Codex','-c','user.email=codex@openai.com','commit','--only','-m','Record pre-specified C0 replication on matched seeds','--',*files)
  head=git('rev-parse','HEAD')
  assert git('rev-parse','HEAD^')==observed
  save(pending,dict(base=observed,commit=head))
 r=read(pending);assert head==r['commit']
 if head!=observed:
  assert observed==r['base']
  git('push',remote,head+':'+ref)
 assert git('ls-remote',remote,ref).split()[0]==head
 return True
if __name__=='__main__':
 while True:
  try:
   if result('--check' in sys.argv):break
  except Exception as e:os.chdir(U);print(type(e).__name__,str(e)[:240],flush=True)
  if '--check' in sys.argv:print('waiting for both complete cohorts');break
  time.sleep(300)
